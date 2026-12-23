"""Non-destructive illustration backfill for already-ingested/translated BookIR databases.

Restores missing illustrations from the original source EPUB, digital PDF, or scanned PDF
into `<workspace>/.book_build/<slug>/assets/` and inserts `node_type="image"` IRNodes at
their original reading positions WITHOUT modifying any existing `translated_text` or entities.
"""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

import pdfplumber
import pypdfium2 as pdfium
from pydantic import BaseModel

from folio.core.db import BookDB
from folio.core.ir import IRNode
from folio.ingest.digital_pdf import _extract_digital_pdf_page_images
from folio.ingest.epub_in import ingest_epub
from folio.ingest.ocr import RawOCRBox
from folio.ingest.pages import resolve_target_pages
from folio.ingest.scan_pdf import (
    CropSpec,
    detect_and_extract_scan_illustrations,
    pil_to_cv_gray,
    preprocess_scan_page,
    render_pdf_page_pil,
)

_NORM_RE = re.compile(r"\s+")


class BackfillResult(BaseModel):
    """Summary returned after non-destructively backfilling illustrations into BookIR."""

    book_id: str
    slug: str
    source_format: str
    images_found: int
    images_inserted: int
    images_skipped_existing: int
    preserved_translations: int
    assets_dir: str


def _norm_anchor(text: str) -> str:
    return _NORM_RE.sub("", text).strip()[:80]


def _find_best_insert_index(
    existing_nodes: list[IRNode],
    *,
    chapter_idx: int,
    prev_text: str,
    next_text: str,
    relative_ratio: float,
) -> int:
    """Locate the best insertion index inside `existing_nodes` preserving reading order."""
    ch_positions = [
        i
        for i, n in enumerate(existing_nodes)
        if not n.is_stripped and n.chapter_idx == chapter_idx and n.node_type != "footnote_def"
    ]
    if not ch_positions:
        # Fallback: append before stripped nodes
        active_end = max(
            (i + 1 for i, n in enumerate(existing_nodes) if not n.is_stripped),
            default=len(existing_nodes),
        )
        return active_end

    p_norm = _norm_anchor(prev_text)
    if p_norm and len(p_norm) >= 6:
        for pos in ch_positions:
            cand = _norm_anchor(existing_nodes[pos].text)
            if cand and (p_norm in cand or cand in p_norm):
                return pos + 1

    n_norm = _norm_anchor(next_text)
    if n_norm and len(n_norm) >= 6:
        for pos in ch_positions:
            cand = _norm_anchor(existing_nodes[pos].text)
            if cand and (n_norm in cand or cand in n_norm):
                return pos

    # Fallback: proportional slot inside the matching chapter
    rel_idx = min(len(ch_positions) - 1, max(0, int(round(relative_ratio * len(ch_positions)))))
    return ch_positions[rel_idx] + 1


def _find_pdf_insert_index(
    existing_nodes: list[IRNode],
    *,
    page_num: int,
    segment_idx: int | None = None,
) -> tuple[int, int, str, str]:
    """Locate insertion point and `(chapter_idx, chapter_id, chapter_title)` for a PDF page."""
    matches = [
        i
        for i, n in enumerate(existing_nodes)
        if not n.is_stripped
        and n.node_type != "footnote_def"
        and int(n.rich_data.get("page_num") or -1) == page_num
        and (
            segment_idx is None
            or n.rich_data.get("segment_idx") is None
            or int(n.rich_data.get("segment_idx")) == segment_idx
        )
    ]
    if matches:
        anchor_pos = matches[-1]
        anchor = existing_nodes[anchor_pos]
        return anchor_pos + 1, anchor.chapter_idx, anchor.chapter_id, anchor.chapter_title

    # Fallback: nearest earlier page_num
    best_pos = -1
    best_page = -1
    for i, n in enumerate(existing_nodes):
        if n.is_stripped or n.node_type == "footnote_def":
            continue
        p = int(n.rich_data.get("page_num") or -1)
        if 0 < p <= page_num and p >= best_page:
            best_page = p
            best_pos = i
    if best_pos >= 0:
        anchor = existing_nodes[best_pos]
        return best_pos + 1, anchor.chapter_idx, anchor.chapter_id, anchor.chapter_title

    first_active = next((n for n in existing_nodes if not n.is_stripped), None)
    if first_active is not None:
        return 0, first_active.chapter_idx, first_active.chapter_id, first_active.chapter_title
    return 0, 1, "ch001", ""


def backfill_illustrations(
    db: BookDB,
    book_id: str,
    *,
    source_path: Path | str | None = None,
    assets_dir: Path | None = None,
    crop_spec: CropSpec | None = None,
    page_ranges: str | None = None,
    exclude_pages: str | None = None,
    dpi: int | None = None,
) -> BackfillResult:
    """Re-extract illustrations from source EPUB/PDF into BookIR while preserving translations."""
    book = db.get_book(book_id)
    if book is None:
        raise ValueError(f"Book not found: {book_id}")

    src = Path(source_path or book.source_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Source book file not found: {src}")

    bdir = db.path.parent
    resolved_assets = assets_dir or (bdir / "assets")
    resolved_assets.mkdir(parents=True, exist_ok=True)

    existing_all = db.list_ir_nodes(book_id, include_stripped=True)
    preserved_translations = sum(1 for n in existing_all if n.translated_text is not None)
    existing_img_srcs = {
        str(n.rich_data.get("image_src") or "")
        for n in existing_all
        if not n.is_stripped and n.node_type == "image"
    }
    existing_ids = {n.node_id for n in existing_all}

    def _next_unique_id(prefix: str) -> str:
        idx = 1
        while f"{prefix}_img_{idx:04d}" in existing_ids:
            idx += 1
        nid = f"{prefix}_img_{idx:04d}"
        existing_ids.add(nid)
        return nid

    working = [n.model_copy(deep=True) for n in existing_all]
    found = 0
    inserted = 0
    skipped = 0

    ext = src.suffix.lower()
    if ext == ".epub" or book.source_format == "epub":
        with tempfile.TemporaryDirectory(prefix="folio_backfill_") as tmpdir:
            tmp_db_path = Path(tmpdir) / "tmp.sqlite"
            with BookDB(tmp_db_path) as tmp_db:
                fresh = ingest_epub(
                    src,
                    tmp_db,
                    book_slug=book.slug,
                    assets_dir=resolved_assets,
                )
                fresh_active = tmp_db.list_ir_nodes(fresh.book.book_id, include_stripped=False)
                if fresh.book.cover_path and not book.cover_path:
                    book.cover_path = fresh.book.cover_path
                    db.upsert_book(book)

        # Group fresh nodes by chapter so we can anchor every image cleanly
        fresh_by_ch: dict[int, list[IRNode]] = {}
        for n in fresh_active:
            if n.node_type != "footnote_def":
                fresh_by_ch.setdefault(n.chapter_idx, []).append(n)

        for ch_idx, ch_nodes in sorted(fresh_by_ch.items()):
            total_in_ch = max(len(ch_nodes), 1)
            for pos, node in enumerate(ch_nodes):
                if node.node_type != "image":
                    continue
                found += 1
                img_src = str(node.rich_data.get("image_src") or "")
                if not img_src or img_src in existing_img_srcs:
                    skipped += 1
                    continue
                prev_txt = next(
                    (
                        ch_nodes[k].text
                        for k in range(pos - 1, -1, -1)
                        if ch_nodes[k].node_type != "image" and ch_nodes[k].text.strip()
                    ),
                    "",
                )
                next_txt = next(
                    (
                        ch_nodes[k].text
                        for k in range(pos + 1, len(ch_nodes))
                        if ch_nodes[k].node_type != "image" and ch_nodes[k].text.strip()
                    ),
                    "",
                )
                ins_idx = _find_best_insert_index(
                    working,
                    chapter_idx=ch_idx,
                    prev_text=prev_txt,
                    next_text=next_txt,
                    relative_ratio=pos / total_in_ch,
                )
                ref_node = None
                if ins_idx < len(working) and working[ins_idx].chapter_idx == ch_idx:
                    ref_node = working[ins_idx]
                elif ins_idx > 0 and working[ins_idx - 1].chapter_idx == ch_idx:
                    ref_node = working[ins_idx - 1]
                ch_id = ref_node.chapter_id if ref_node else f"ch{ch_idx:03d}"
                ch_title = ref_node.chapter_title if ref_node else node.chapter_title
                new_node = IRNode(
                    node_id=_next_unique_id(ch_id),
                    book_id=book_id,
                    chapter_idx=ref_node.chapter_idx if ref_node else ch_idx,
                    chapter_id=ch_id,
                    chapter_title=ch_title,
                    seq=0,
                    node_type="image",
                    text=node.text,
                    rich_data=dict(node.rich_data),
                    source_file=node.source_file,
                    status="ingested",
                )
                working.insert(ins_idx, new_node)
                existing_img_srcs.add(img_src)
                inserted += 1

    elif ext == ".pdf" and book.source_format == "pdf_digital":
        eff_dpi = int(dpi) if dpi is not None else 200
        with pdfplumber.open(src) as pdf:
            targets = resolve_target_pages(
                len(pdf.pages),
                page_ranges=page_ranges,
                exclude_pages=exclude_pages,
            )
            extracted_map = _extract_digital_pdf_page_images(
                src, pdf, targets, assets_dir=resolved_assets, dpi=eff_dpi
            )
        for page_num in sorted(extracted_map):
            for im in extracted_map[page_num]:
                found += 1
                img_src = str(im["image_src"])
                if img_src in existing_img_srcs:
                    skipped += 1
                    continue
                ins_idx, ch_idx, ch_id, ch_title = _find_pdf_insert_index(
                    working, page_num=page_num
                )
                new_node = IRNode(
                    node_id=_next_unique_id(ch_id),
                    book_id=book_id,
                    chapter_idx=ch_idx,
                    chapter_id=ch_id,
                    chapter_title=ch_title,
                    seq=0,
                    node_type="image",
                    text="",
                    rich_data={
                        "image_src": img_src,
                        "image_alt": "",
                        "page_num": page_num,
                        "bbox": im["bbox"],
                    },
                    source_file=f"page_{page_num:04d}",
                    status="ingested",
                )
                working.insert(ins_idx, new_node)
                existing_img_srcs.add(img_src)
                inserted += 1

    elif ext == ".pdf":
        # Scanned PDF backfill: match OCR DPI and prefer per-segment boxes from ocr_pages.jsonl
        eff_scan_dpi = int(dpi) if dpi is not None else int(book.metadata.get("dpi") or 300)
        spec_path = bdir / "crop_spec.json"
        spec = crop_spec or (
            CropSpec.from_json_file(spec_path) if spec_path.is_file() else CropSpec()
        )
        blocks_by_page_seg: dict[tuple[int, int], list[RawOCRBox]] = {}
        ocr_jsonl = bdir / "ocr_pages.jsonl"
        if ocr_jsonl.is_file():
            for raw_ln in ocr_jsonl.read_text(encoding="utf-8").splitlines():
                raw_ln = raw_ln.strip()
                if not raw_ln:
                    continue
                try:
                    rec = json.loads(raw_ln)
                    pnum = int(rec["page_num"])
                    for seg in rec.get("segments", []):
                        sidx = int(seg.get("segment_idx", 1))
                        seg_list = blocks_by_page_seg.setdefault((pnum, sidx), [])
                        for b in seg.get("boxes", []):
                            bb = b.get("bbox") or []
                            if len(bb) >= 4:
                                bbox_tuple = (
                                    float(bb[0]),
                                    float(bb[1]),
                                    float(bb[2]),
                                    float(bb[3]),
                                )
                                seg_list.append(
                                    RawOCRBox(
                                        bbox=bbox_tuple,
                                        text=str(b.get("text") or ""),
                                        confidence=float(b.get("confidence", 1.0)),
                                    )
                                )
                except (ValueError, KeyError, TypeError):
                    continue

        ocr_blocks = db.list_ocr_blocks(book_id)
        blocks_by_page: dict[int, list[RawOCRBox]] = {}
        for blk in ocr_blocks:
            if len(blk.bbox) >= 4:
                blocks_by_page.setdefault(blk.page_num, []).append(
                    RawOCRBox(
                        bbox=(blk.bbox[0], blk.bbox[1], blk.bbox[2], blk.bbox[3]),
                        text=blk.raw_text,
                        confidence=blk.confidence,
                    )
                )

        pdf_doc = pdfium.PdfDocument(str(src))
        try:
            total_pages = len(pdf_doc)
            if page_ranges or exclude_pages:
                targets = resolve_target_pages(
                    total_pages, page_ranges=page_ranges, exclude_pages=exclude_pages
                )
            elif blocks_by_page:
                targets = sorted(p - 1 for p in blocks_by_page if 1 <= p <= total_pages)
            else:
                targets = list(range(total_pages))

            for p_idx in targets:
                page_num = p_idx + 1
                page_spec, _ = spec.resolve_for_page(page_num, total_pages=total_pages)
                pil = render_pdf_page_pil(pdf_doc, p_idx, dpi=eff_scan_dpi)
                gray = pil_to_cv_gray(pil)
                segments = preprocess_scan_page(gray, crop_spec=page_spec)
                for seg_idx, seg_img in enumerate(segments, start=1):
                    seg_boxes = blocks_by_page_seg.get(
                        (page_num, seg_idx),
                        blocks_by_page.get(page_num, []) if len(segments) == 1 else [],
                    )
                    ills = detect_and_extract_scan_illustrations(
                        seg_img,
                        seg_boxes,
                        assets_dir=resolved_assets,
                        page_num=page_num,
                        segment_idx=seg_idx,
                    )
                    for ill in ills:
                        found += 1
                        img_src = str(ill["image_src"])
                        if img_src in existing_img_srcs:
                            skipped += 1
                            continue
                        ins_idx, ch_idx, ch_id, ch_title = _find_pdf_insert_index(
                            working, page_num=page_num, segment_idx=seg_idx
                        )
                        new_node = IRNode(
                            node_id=_next_unique_id(ch_id),
                            book_id=book_id,
                            chapter_idx=ch_idx,
                            chapter_id=ch_id,
                            chapter_title=ch_title,
                            seq=0,
                            node_type="image",
                            text=str(ill.get("caption") or ""),
                            rich_data={
                                "image_src": img_src,
                                "image_alt": str(ill.get("caption") or ""),
                                "page_num": page_num,
                                "segment_idx": seg_idx,
                                "bbox": ill.get("bbox") or [],
                            },
                            source_file=f"page_{page_num:04d}_seg_{seg_idx:02d}",
                            status="ingested",
                        )
                        working.insert(ins_idx, new_node)
                        existing_img_srcs.add(img_src)
                        inserted += 1
        finally:
            pdf_doc.close()
    else:
        raise ValueError(f"Unsupported source format for illustration backfill: {src}")

    if inserted > 0:
        active_part = [n for n in working if not n.is_stripped]
        stripped_part = [n for n in working if n.is_stripped]
        resequenced: list[IRNode] = []
        for idx, n in enumerate([*active_part, *stripped_part], start=1):
            resequenced.append(n.model_copy(update={"seq": idx}))
        db.replace_ir_nodes(book_id, resequenced)

    return BackfillResult(
        book_id=book_id,
        slug=book.slug,
        source_format=book.source_format,
        images_found=found,
        images_inserted=inserted,
        images_skipped_existing=skipped,
        preserved_translations=preserved_translations,
        assets_dir=str(resolved_assets),
    )
