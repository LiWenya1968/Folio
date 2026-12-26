"""Digital PDF input adapter (`pdfplumber`, MIT) into SQLite BookIR.

Features:
  - Text-layer quality assessment (garbled char ratio & character density) to flag
    pure-scan or pseudo-text PDFs for automatic handoff to `scan_pdf.py`.
  - Header/footer y-coordinate clustering + monotonic page-number noise stripping.
  - Character-level superscript footnote detection (upward baseline shift + smaller size).
  - Bottom-of-page / chapter-end footnote matching with strict per-chapter monotonic
    sequence & 1:1 closure verification.
"""

from __future__ import annotations

import hashlib
import re
import statistics
import uuid
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pdfplumber
import pypdfium2 as pdfium
from pydantic import BaseModel, Field

from folio.core.db import BookDB
from folio.core.ir import BookRecord, FootnoteRef, IRNode
from folio.ingest.epub_in import slugify_title
from folio.ingest.pages import resolve_target_pages

_CID_TOKEN_RE = re.compile(r"\(cid:\d+\)")
_PAGE_NUM_RE = re.compile(
    r"^(?:[-—–·\s]*(\d{1,5})[-—–·\s]*|第\s*(\d{1,5})\s*页|p\.?\s*(\d{1,5}))$",
    re.IGNORECASE,
)
_FOOTNOTE_DEF_RE = re.compile(r"^\s*(?:\[(\d{1,3})\]\s*|(\d{1,3})\s*[.、)）:])\s*(.+)$")
_SUPERSCRIPT_LABEL_RE = re.compile(r"^\[?(\d{1,3})\]?$")


class TextLayerQuality(BaseModel):
    """Diagnostic metrics deciding digital PDF extraction vs. scan/OCR pipeline handoff."""

    total_pages: int
    sampled_pages: int
    total_chars: int
    chars_per_page: float
    garbled_chars: int
    garbled_ratio: float
    needs_scan_pipeline: bool
    reason: str


class FootnoteClosureIssue(BaseModel):
    """Mismatch or ordering issue in per-chapter footnote references vs. definitions."""

    chapter_idx: int
    code: str
    message: str


class FootnoteClosureReport(BaseModel):
    """Per-chapter monotonic sequence and 1:1 footnote closure summary."""

    ok: bool
    chapters_checked: int
    total_refs: int
    total_defs: int
    issues: list[FootnoteClosureIssue] = Field(default_factory=list)


class DigitalPDFIngestResult(BaseModel):
    """Result returned by `ingest_digital_pdf`."""

    status: Literal["ingested", "fallback_to_scan"]
    needs_scan_pipeline: bool
    quality: TextLayerQuality
    book: BookRecord | None = None
    chapters: int = 0
    active_nodes: int = 0
    stripped_nodes: int = 0
    footnotes: int = 0
    images_extracted: int = 0
    footnote_closure: FootnoteClosureReport | None = None


@dataclass
class _CharGlyph:
    text: str
    x0: float
    x1: float
    top: float
    bottom: float
    size: float


@dataclass
class _VisualLine:
    page_num: int
    page_height: float
    chars: list[_CharGlyph]
    x0: float
    x1: float
    top: float
    bottom: float
    median_size: float
    raw_text: str = ""
    body_text: str = ""
    footnote_refs: list[FootnoteRef] = field(default_factory=list)

    @property
    def y_center_norm(self) -> float:
        if self.page_height <= 0:
            return 0.0
        return ((self.top + self.bottom) / 2.0) / self.page_height


def _is_garbled_char(ch: str) -> bool:
    if not ch:
        return False
    code = ord(ch)
    if ch == "\ufffd":
        return True
    # Private Use Area glyphs often indicate broken ToUnicode CMap
    if 0xE000 <= code <= 0xF8FF:
        return True
    # Non-whitespace ASCII control chars
    return code < 32 and ch not in "\t\n\r"


def assess_pdf_text_quality(
    pdf: pdfplumber.PDF,
    *,
    max_sample_pages: int = 20,
    min_chars_per_page: float = 25.0,
    max_garbled_ratio: float = 0.15,
    target_indices: Sequence[int] | None = None,
) -> TextLayerQuality:
    """Inspect character density and garbled-glyph rate to detect scanned / pseudo-text PDFs."""
    total_pages = len(pdf.pages)
    pool = (
        [i for i in target_indices if 0 <= i < total_pages]
        if target_indices is not None
        else list(range(total_pages))
    )
    if not pool:
        return TextLayerQuality(
            total_pages=total_pages,
            sampled_pages=0,
            total_chars=0,
            chars_per_page=0.0,
            garbled_chars=0,
            garbled_ratio=1.0,
            needs_scan_pipeline=True,
            reason="empty_pdf",
        )

    if len(pool) <= max_sample_pages:
        indices = list(pool)
    else:
        step = (len(pool) - 1) / max(max_sample_pages - 1, 1)
        indices = sorted({pool[round(i * step)] for i in range(max_sample_pages)})

    total_chars = 0
    garbled_chars = 0
    page_char_counts: list[int] = []

    for idx in indices:
        page = pdf.pages[idx]
        chars = page.chars or []
        page_chars = 0
        for c in chars:
            t = str(c.get("text") or "")
            if not t.strip():
                continue
            if _CID_TOKEN_RE.match(t):
                total_chars += 1
                page_chars += 1
                garbled_chars += 1
                continue
            for ch in t:
                if ch.isspace():
                    continue
                total_chars += 1
                page_chars += 1
                if _is_garbled_char(ch):
                    garbled_chars += 1
        page_char_counts.append(page_chars)

    sampled = len(indices)
    chars_per_page = total_chars / max(sampled, 1)
    garbled_ratio = garbled_chars / max(total_chars, 1) if total_chars > 0 else 1.0
    populated_pages = sum(1 for c in page_char_counts if c >= min_chars_per_page)
    populated_ratio = populated_pages / max(sampled, 1)

    if total_chars == 0 or chars_per_page < min_chars_per_page:
        return TextLayerQuality(
            total_pages=total_pages,
            sampled_pages=sampled,
            total_chars=total_chars,
            chars_per_page=round(chars_per_page, 2),
            garbled_chars=garbled_chars,
            garbled_ratio=round(garbled_ratio, 4),
            needs_scan_pipeline=True,
            reason="empty_or_low_density_text_layer",
        )

    if sampled >= 3 and populated_ratio < 0.30:
        return TextLayerQuality(
            total_pages=total_pages,
            sampled_pages=sampled,
            total_chars=total_chars,
            chars_per_page=round(chars_per_page, 2),
            garbled_chars=garbled_chars,
            garbled_ratio=round(garbled_ratio, 4),
            needs_scan_pipeline=True,
            reason="sparse_text_layer_pages",
        )

    if garbled_ratio > max_garbled_ratio:
        return TextLayerQuality(
            total_pages=total_pages,
            sampled_pages=sampled,
            total_chars=total_chars,
            chars_per_page=round(chars_per_page, 2),
            garbled_chars=garbled_chars,
            garbled_ratio=round(garbled_ratio, 4),
            needs_scan_pipeline=True,
            reason="high_garbled_char_rate",
        )

    return TextLayerQuality(
        total_pages=total_pages,
        sampled_pages=sampled,
        total_chars=total_chars,
        chars_per_page=round(chars_per_page, 2),
        garbled_chars=garbled_chars,
        garbled_ratio=round(garbled_ratio, 4),
        needs_scan_pipeline=False,
        reason="digital_text_ok",
    )


def _group_chars_into_lines(
    raw_chars: Sequence[dict[str, Any]],
    *,
    page_num: int,
    page_height: float,
) -> list[_VisualLine]:
    """Cluster character dicts into visual horizontal lines while keeping superscripts attached."""
    glyphs: list[_CharGlyph] = []
    for c in raw_chars:
        text = str(c.get("text") or "")
        if not text:
            continue
        size = float(c.get("size") or (float(c["bottom"]) - float(c["top"])))
        glyphs.append(
            _CharGlyph(
                text=text,
                x0=float(c["x0"]),
                x1=float(c["x1"]),
                top=float(c["top"]),
                bottom=float(c["bottom"]),
                size=max(size, 1.0),
            )
        )
    if not glyphs:
        return []

    # Sort primarily by vertical midpoint, then left-to-right
    glyphs.sort(key=lambda g: ((g.top + g.bottom) / 2.0, g.x0))

    clusters: list[list[_CharGlyph]] = []
    cluster_bounds: list[tuple[float, float]] = []  # (min_top, max_bottom)
    cluster_ref_sizes: list[float] = []

    for g in glyphs:
        g_mid = (g.top + g.bottom) / 2.0
        placed = False
        best_idx = -1
        best_dist = 1e9
        for idx, (c_top, c_bot) in enumerate(cluster_bounds):
            c_h = max(c_bot - c_top, 6.0)
            c_mid = (c_top + c_bot) / 2.0
            c_ref = cluster_ref_sizes[idx]
            is_sup_glyph = g.size < 0.80 * c_ref
            is_sup_cluster = c_ref < 0.80 * g.size
            if is_sup_glyph:
                # Allow raised superscripts (up to 0.45 * line height above line top)
                # to attach to their parent body line without merging adjacent body lines.
                expanded_top = c_top - 0.45 * max(c_h, c_ref)
                expanded_bot = c_bot + 0.25 * max(c_h, c_ref)
                fits = expanded_top <= g_mid <= expanded_bot
            elif is_sup_cluster:
                # Incoming body glyph arrived after a raised superscript (sorted earlier by y):
                # absorb the superscript into the body line band.
                fits = (g.top - 0.45 * g.size) <= c_mid <= (g.bottom + 0.25 * g.size)
            else:
                # Strict vertical overlap for body-sized glyphs prevents tight-leading
                # scanned/ABBYY PDFs from interleaving adjacent lines.
                tol = 0.12 * min(c_h, g.size)
                fits = (
                    (c_top - tol) <= g_mid <= (c_bot + tol)
                    and abs(g_mid - c_mid) <= 0.55 * min(c_h, g.size)
                )
            if fits:
                dist = abs(g_mid - c_mid)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
                    placed = True
        if placed:
            clusters[best_idx].append(g)
            c_top, c_bot = cluster_bounds[best_idx]
            c_ref = cluster_ref_sizes[best_idx]
            # Keep body bounds anchored on larger glyphs so superscripts don't drift the band
            if c_ref < 0.80 * g.size:
                cluster_bounds[best_idx] = (g.top, g.bottom)
                cluster_ref_sizes[best_idx] = g.size
            elif g.size >= 0.85 * c_ref:
                cluster_bounds[best_idx] = (min(c_top, g.top), max(c_bot, g.bottom))
                cluster_ref_sizes[best_idx] = max(c_ref, g.size)
        else:
            clusters.append([g])
            cluster_bounds.append((g.top, g.bottom))
            cluster_ref_sizes.append(g.size)

    lines: list[_VisualLine] = []
    for cl in clusters:
        cl.sort(key=lambda g: g.x0)
        sizes = [g.size for g in cl if g.text.strip()]
        med_size = statistics.median(sizes) if sizes else 10.0
        raw_text = _join_glyphs_text(cl)
        if not raw_text.strip():
            continue
        lines.append(
            _VisualLine(
                page_num=page_num,
                page_height=page_height,
                chars=cl,
                x0=min(g.x0 for g in cl),
                x1=max(g.x1 for g in cl),
                top=min(g.top for g in cl),
                bottom=max(g.bottom for g in cl),
                median_size=med_size,
                raw_text=raw_text.strip(),
            )
        )

    lines.sort(key=lambda ln: (ln.top, ln.x0))
    return lines


def _join_glyphs_text(glyphs: Sequence[_CharGlyph]) -> str:
    """Reconstruct text from ordered glyphs, inserting single spaces across wide gaps."""
    if not glyphs:
        return ""
    parts: list[str] = [glyphs[0].text]
    for prev, curr in zip(glyphs, glyphs[1:], strict=False):
        gap = curr.x0 - prev.x1
        ref_size = min(prev.size, curr.size)
        if gap > ref_size * 0.28 and not prev.text.endswith(" ") and not curr.text.startswith(" "):
            parts.append(" ")
        parts.append(curr.text)
    return "".join(parts).replace("\ufffe", "").replace("\xad", "")


def _extract_page_num_value(text: str) -> int | None:
    m = _PAGE_NUM_RE.match(text.strip())
    if not m:
        return None
    for grp in m.groups():
        if grp is not None:
            return int(grp)
    return None


def _normalize_header_pattern(text: str) -> str:
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", text.strip())).lower()


def _detect_header_footer_noise(
    pages_lines: list[list[_VisualLine]],
    *,
    margin_ratio: float = 0.12,
    body_font_size: float | None = None,
) -> set[tuple[int, int]]:
    """Identify `(page_num, line_idx)` lines that belong to running headers or page numbers.

    Combines y-coordinate clustering in top/bottom margin bands with monotonic page-number
    sequence checks and cross-page repeated header/footer pattern detection.
    """
    noise_keys: set[tuple[int, int]] = set()
    pattern_counts: Counter[tuple[str, int, str]] = Counter()
    # Record candidate margin lines: (band, y_bucket, page_num, line_idx, text, pnum_val)
    candidates: list[tuple[str, int, int, int, str, int | None]] = []

    for page_lines in pages_lines:
        for l_idx, ln in enumerate(page_lines):
            if body_font_size is not None and ln.median_size >= body_font_size * 1.15:
                continue
            y_norm = ln.y_center_norm
            band: str | None = None
            if y_norm <= margin_ratio:
                band = "top"
            elif y_norm >= 1.0 - margin_ratio:
                band = "bottom"
            if band is None:
                continue
            y_bucket = round(y_norm * 50)  # 2% vertical buckets
            pnum_val = _extract_page_num_value(ln.raw_text)
            norm_pat = _normalize_header_pattern(ln.raw_text)
            pattern_counts[(band, y_bucket, norm_pat)] += 1
            candidates.append((band, y_bucket, ln.page_num, l_idx, ln.raw_text, pnum_val))

    # Group page-number candidates by (band, y_bucket) and verify increasing progression
    pnum_clusters: dict[tuple[str, int], list[tuple[int, int, int]]] = defaultdict(list)
    for band, y_bucket, page_num, l_idx, text, pnum_val in candidates:
        if pnum_val is not None:
            pnum_clusters[(band, y_bucket)].append((page_num, l_idx, pnum_val))
        else:
            norm_pat = _normalize_header_pattern(text)
            if pattern_counts[(band, y_bucket, norm_pat)] >= 2:
                noise_keys.add((page_num, l_idx))

    for entries in pnum_clusters.values():
        entries.sort(key=lambda item: item[0])
        if len(entries) == 1:
            # Isolated pure page number sitting in top/bottom margin band
            page_num, l_idx, _ = entries[0]
            noise_keys.add((page_num, l_idx))
            continue
        # Check monotonic non-decreasing page number sequence across pages
        vals = [e[2] for e in entries]
        is_monotonic = all(b > a for a, b in zip(vals, vals[1:], strict=False))
        if is_monotonic:
            for page_num, l_idx, _ in entries:
                noise_keys.add((page_num, l_idx))

    return noise_keys


def _extract_line_superscript_refs(
    line: _VisualLine,
    *,
    body_font_size: float,
    chapter_id: str,
    ref_counter: list[int],
) -> tuple[str, list[FootnoteRef]]:
    """Detect inline superscript footnote refs by smaller font size + upward baseline shift."""
    non_space = [g for g in line.chars if g.text.strip()]
    if not non_space:
        return "", []

    # Anchor baseline on normal-sized glyphs in this line
    main_glyphs = [g for g in non_space if g.size >= line.median_size * 0.88]
    if not main_glyphs:
        main_glyphs = non_space
    line_baseline = statistics.median(g.bottom for g in main_glyphs)
    line_size = max(statistics.median(g.size for g in main_glyphs), body_font_size * 0.85)

    def _is_sup_char(g: _CharGlyph) -> bool:
        if not g.text.strip():
            return False
        smaller = g.size <= line_size * 0.85
        raised = (line_baseline - g.bottom) >= line_size * 0.12
        return smaller and raised

    out_parts: list[str] = []
    refs: list[FootnoteRef] = []
    i = 0
    n = len(line.chars)

    while i < n:
        g = line.chars[i]
        if _is_sup_char(g):
            # Collect contiguous superscript run
            j = i
            run_chars: list[_CharGlyph] = []
            while j < n and (
                _is_sup_char(line.chars[j])
                or (
                    not line.chars[j].text.strip()
                    and j + 1 < n
                    and _is_sup_char(line.chars[j + 1])
                )
            ):
                run_chars.append(line.chars[j])
                j += 1
            run_text = "".join(c.text for c in run_chars).strip()
            m_lbl = _SUPERSCRIPT_LABEL_RE.match(run_text)
            if m_lbl:
                label = m_lbl.group(1)
                ref_counter[0] += 1
                offset = len("".join(out_parts))
                refs.append(
                    FootnoteRef(
                        ref_id=f"{chapter_id}_fnref_{ref_counter[0]}",
                        target_id=f"{chapter_id}_fn_{label}",
                        label=label,
                        offset=offset,
                    )
                )
                i = j
                continue
        # Normal character: preserve inter-glyph word spacing (including after stripped superscript)
        if out_parts and i > 0:
            prev = line.chars[i - 1]
            gap = g.x0 - prev.x1
            threshold = g.size * 0.24 if _is_sup_char(prev) else min(prev.size, g.size) * 0.28
            if (
                gap > threshold
                and not out_parts[-1].endswith(" ")
                and not g.text.startswith(" ")
            ):
                out_parts.append(" ")
        out_parts.append(g.text)
        i += 1

    raw_body = "".join(out_parts)
    leading_trim = len(raw_body) - len(raw_body.lstrip())
    body = raw_body.strip()
    if leading_trim > 0:
        for r in refs:
            r.offset = max(0, min(len(body), r.offset - leading_trim))
    else:
        for r in refs:
            r.offset = max(0, min(len(body), r.offset))

    return body, refs


def _is_footnote_def_line(
    line: _VisualLine,
    *,
    body_font_size: float,
    in_footnote_zone: bool,
) -> tuple[str, str] | None:
    """Detect bottom-of-page / chapter-end footnote definitions (`1. Note text...`)."""
    m = _FOOTNOTE_DEF_RE.match(line.raw_text)
    if not m:
        return None
    label = m.group(1) or m.group(2)
    note_text = m.group(3).strip()
    smaller_font = line.median_size <= body_font_size * 0.94
    lower_region = line.y_center_norm >= 0.58
    if (in_footnote_zone and smaller_font) or (smaller_font and lower_region):
        return label, note_text
    return None


def validate_chapter_footnote_closure(
    chapter_refs: dict[int, list[int]],
    chapter_defs: dict[int, list[int]],
) -> FootnoteClosureReport:
    """Check monotonic increasing sequence and 1:1 closure of footnotes per chapter."""
    issues: list[FootnoteClosureIssue] = []
    all_chapters = sorted(set(chapter_refs.keys()) | set(chapter_defs.keys()))
    total_refs = sum(len(v) for v in chapter_refs.values())
    total_defs = sum(len(v) for v in chapter_defs.values())

    for ch_idx in all_chapters:
        refs = chapter_refs.get(ch_idx, [])
        defs = chapter_defs.get(ch_idx, [])

        # Check strictly monotonic increasing sequence in inline refs
        for prev, curr in zip(refs, refs[1:], strict=False):
            if curr <= prev:
                issues.append(
                    FootnoteClosureIssue(
                        chapter_idx=ch_idx,
                        code="FOOTNOTE_NON_MONOTONIC",
                        message=(
                            f"Chapter {ch_idx} footnote ref sequence is not strictly increasing: "
                            f"{prev} -> {curr}"
                        ),
                    )
                )

        # Check 1:1 closure between refs and defs
        ref_set = set(refs)
        def_set = set(defs)
        missing_defs = sorted(ref_set - def_set)
        orphan_defs = sorted(def_set - ref_set)
        if missing_defs:
            issues.append(
                FootnoteClosureIssue(
                    chapter_idx=ch_idx,
                    code="FOOTNOTE_MISSING_DEF",
                    message=f"Chapter {ch_idx} footnote ref(s) missing definitions: {missing_defs}",
                )
            )
        if orphan_defs:
            issues.append(
                FootnoteClosureIssue(
                    chapter_idx=ch_idx,
                    code="FOOTNOTE_ORPHAN_DEF",
                    message=(
                        f"Chapter {ch_idx} orphan footnote definition(s) without ref: "
                        f"{orphan_defs}"
                    ),
                )
            )

    return FootnoteClosureReport(
        ok=not issues,
        chapters_checked=len(all_chapters),
        total_refs=total_refs,
        total_defs=total_defs,
        issues=issues,
    )


def _extract_digital_pdf_page_images(
    src_path: Path,
    pdf: pdfplumber.PDF,
    target_indices: Sequence[int],
    *,
    assets_dir: Path,
    dpi: int = 200,
    min_pt: float = 48.0,
) -> dict[int, list[dict[str, Any]]]:
    """Extract embedded figures from target digital PDF pages, filtering tiny/repeating logos."""
    # Collect candidate bboxes per 1-based page_num
    raw_by_page: dict[int, list[tuple[float, float, float, float, float, float]]] = {}
    for idx in target_indices:
        page = pdf.pages[idx]
        p_w = float(page.width or 1.0)
        p_h = float(page.height or 1.0)
        cands: list[tuple[float, float, float, float, float, float]] = []
        for img_meta in page.images or []:
            x0 = max(0.0, float(img_meta.get("x0", 0.0)))
            x1 = min(p_w, float(img_meta.get("x1", 0.0)))
            top = max(0.0, float(img_meta.get("top", 0.0)))
            bottom = min(p_h, float(img_meta.get("bottom", 0.0)))
            bw = x1 - x0
            bh = bottom - top
            if bw < min_pt or bh < min_pt:
                continue
            aspect = max(bw / max(bh, 1.0), bh / max(bw, 1.0))
            if aspect > 12.0:
                continue
            cands.append((x0, top, x1, bottom, p_w, p_h))
        if cands:
            cands.sort(key=lambda t: (t[1], t[0]))
            raw_by_page[idx + 1] = cands

    if not raw_by_page:
        return {}

    # Render only pages with candidate images via pypdfium2 (Apache-2.0/BSD) and hash crops
    cropped_entries: list[tuple[int, float, tuple[float, float, float, float], bytes, str]] = []
    hash_page_counts: Counter[str] = Counter()
    doc = pdfium.PdfDocument(str(src_path))
    scale = dpi / 72.0
    try:
        for page_num in sorted(raw_by_page):
            page_obj = doc[page_num - 1]
            try:
                bitmap = page_obj.render(scale=scale)
                try:
                    pil_img = bitmap.to_pil().convert("RGB")
                finally:
                    bitmap.close()
            finally:
                page_obj.close()
            iw, ih = pil_img.size
            seen_on_page: set[str] = set()
            for x0, top, x1, bottom, p_w, p_h in raw_by_page[page_num]:
                px0 = max(0, min(iw - 1, int(round((x0 / p_w) * iw))))
                py0 = max(0, min(ih - 1, int(round((top / p_h) * ih))))
                px1 = max(px0 + 1, min(iw, int(round((x1 / p_w) * iw))))
                py1 = max(py0 + 1, min(ih, int(round((bottom / p_h) * ih))))
                crop = pil_img.crop((px0, py0, px1, py1))
                thumb_bytes = crop.resize((16, 16)).tobytes()
                img_hash = hashlib.sha1(thumb_bytes).hexdigest()[:12]
                if img_hash not in seen_on_page:
                    seen_on_page.add(img_hash)
                    hash_page_counts[img_hash] += 1
                from io import BytesIO

                buf = BytesIO()
                crop.save(buf, format="PNG")
                cropped_entries.append(
                    (page_num, top, (x0, top, x1, bottom), buf.getvalue(), img_hash)
                )
    finally:
        doc.close()

    total_pages_checked = max(len(target_indices), 1)
    repeated_hashes = {
        h
        for h, cnt in hash_page_counts.items()
        if total_pages_checked >= 5 and cnt / total_pages_checked >= 0.40
    }

    assets_dir.mkdir(parents=True, exist_ok=True)
    result: dict[int, list[dict[str, Any]]] = defaultdict(list)
    per_page_idx: Counter[int] = Counter()
    for page_num, top, bbox, png_bytes, img_hash in cropped_entries:
        if img_hash in repeated_hashes:
            continue
        per_page_idx[page_num] += 1
        fname = f"pdf_p{page_num:04d}_img{per_page_idx[page_num]:02d}.png"
        (assets_dir / fname).write_bytes(png_bytes)
        result[page_num].append(
            {
                "top": top,
                "bbox": [round(v, 2) for v in bbox],
                "image_src": fname,
            }
        )
    return dict(result)


def ingest_digital_pdf(
    pdf_path: Path | str,
    db: BookDB,
    *,
    book_slug: str | None = None,
    assets_dir: Path | None = None,
    extract_images: bool = True,
    page_indices: Sequence[int] | None = None,
    page_ranges: str | None = None,
    exclude_pages: str | None = None,
    min_chars_per_page: float = 25.0,
    max_garbled_ratio: float = 0.15,
    header_footer_margin_ratio: float = 0.12,
) -> DigitalPDFIngestResult:
    """Ingest a digital-text PDF into SQLite BookIR via `pdfplumber`.

    If text-layer quality fails (scanned or pseudo-text PDF), returns
    `status='fallback_to_scan'` with `needs_scan_pipeline=True` without polluting `ir_nodes`.
    """
    src_path = Path(pdf_path).resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"PDF not found: {src_path}")

    with pdfplumber.open(src_path) as pdf:
        target_indices = resolve_target_pages(
            len(pdf.pages),
            page_indices=page_indices,
            page_ranges=page_ranges,
            exclude_pages=exclude_pages,
        )
        quality = assess_pdf_text_quality(
            pdf,
            min_chars_per_page=min_chars_per_page,
            max_garbled_ratio=max_garbled_ratio,
            target_indices=target_indices,
        )
        if quality.needs_scan_pipeline:
            return DigitalPDFIngestResult(
                status="fallback_to_scan",
                needs_scan_pipeline=True,
                quality=quality,
            )

        meta = pdf.metadata or {}
        title = str(meta.get("Title") or src_path.stem).strip() or src_path.stem
        author = str(meta.get("Author") or "").strip()
        slug = book_slug or slugify_title(title, fallback=slugify_title(src_path.stem))
        book_id = hashlib.sha1(f"{slug}:{src_path.name}".encode()).hexdigest()[:16]
        identifier = f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, str(src_path))}"

        # 1. Extract visual lines (and optional illustrations) for target pages
        page_images_map: dict[int, list[dict[str, Any]]] = (
            _extract_digital_pdf_page_images(
                src_path, pdf, target_indices, assets_dir=assets_dir
            )
            if (assets_dir is not None and extract_images)
            else {}
        )

        pages_lines: list[list[_VisualLine]] = []
        all_char_sizes: list[float] = []
        for idx0 in target_indices:
            p_num = idx0 + 1
            page = pdf.pages[idx0]
            chars = page.chars or []
            for c in chars:
                if str(c.get("text") or "").strip():
                    all_char_sizes.append(float(c.get("size") or 10.0))
            p_lines = _group_chars_into_lines(
                chars, page_num=p_num, page_height=float(page.height)
            )
            pages_lines.append(p_lines)

        body_font_size = statistics.median(all_char_sizes) if all_char_sizes else 10.0

        # 2. Strip header/footer running text and monotonic page numbers
        noise_keys = _detect_header_footer_noise(
            pages_lines,
            margin_ratio=header_footer_margin_ratio,
            body_font_size=body_font_size,
        )

        # 3. Classify headings, body paragraphs (with superscript refs), and footnote defs
        nodes: list[IRNode] = []
        seq = 0
        chapter_idx = 1
        chapter_id = f"ch{chapter_idx:03d}"
        chapter_title = title
        chapter_node_count = 0
        ref_counter = [0]

        chapter_ref_nums: dict[int, list[int]] = defaultdict(list)
        chapter_def_nums: dict[int, list[int]] = defaultdict(list)
        seen_ch_ref_labels: Counter[tuple[str, str]] = Counter()
        pending_fn_defs: list[tuple[int, str, str, str, int]] = []
        # tuple: (chapter_idx, chapter_id, chapter_title, label, text, page_num) -> stored cleanly

        for p_idx_pos, page_lines in enumerate(pages_lines):
            cur_page_num = target_indices[p_idx_pos] + 1
            pending_imgs = list(page_images_map.get(cur_page_num, []))
            img_cursor = 0

            in_fn_zone = False
            for l_idx, ln in enumerate(page_lines):
                if (ln.page_num, l_idx) in noise_keys:
                    seq += 1
                    nodes.append(
                        IRNode(
                            node_id=f"strip_{seq:04d}",
                            book_id=book_id,
                            chapter_idx=chapter_idx,
                            chapter_id=chapter_id,
                            chapter_title=chapter_title,
                            seq=seq,
                            node_type="paragraph",
                            text=ln.raw_text,
                            rich_data={"page_num": ln.page_num},
                            source_file=f"page_{ln.page_num:04d}",
                            is_stripped=True,
                            strip_reason="header_footer_noise",
                            status="stripped",
                        )
                    )
                    continue

                fn_match = _is_footnote_def_line(
                    ln, body_font_size=body_font_size, in_footnote_zone=in_fn_zone
                )
                if fn_match is not None:
                    in_fn_zone = True
                    fn_label, fn_text = fn_match
                    chapter_def_nums[chapter_idx].append(int(fn_label))
                    pending_fn_defs.append(
                        (chapter_idx, chapter_id, chapter_title, fn_label, fn_text, ln.page_num)  # type: ignore[arg-type]
                    )
                    continue

                # In footnote zone, append smaller continuation lines to previous footnote def
                if in_fn_zone and pending_fn_defs and ln.median_size <= body_font_size * 0.94:
                    prev_ch, prev_cid, prev_ct, prev_lbl, prev_txt, prev_pg = pending_fn_defs[-1]  # type: ignore[misc]
                    if prev_ch == chapter_idx and prev_pg == ln.page_num:
                        pending_fn_defs[-1] = (
                            prev_ch,
                            prev_cid,
                            prev_ct,
                            prev_lbl,
                            f"{prev_txt} {ln.raw_text}".strip(),
                            prev_pg,
                        )  # type: ignore[assignment]
                        continue
                in_fn_zone = False

                while (
                    img_cursor < len(pending_imgs)
                    and float(pending_imgs[img_cursor]["top"]) <= ln.top
                ):
                    im = pending_imgs[img_cursor]
                    img_cursor += 1
                    seq += 1
                    chapter_node_count += 1
                    nodes.append(
                        IRNode(
                            node_id=f"{chapter_id}_n{chapter_node_count:04d}",
                            book_id=book_id,
                            chapter_idx=chapter_idx,
                            chapter_id=chapter_id,
                            chapter_title=chapter_title,
                            seq=seq,
                            node_type="image",
                            text="",
                            rich_data={
                                "image_src": im["image_src"],
                                "image_alt": "",
                                "page_num": cur_page_num,
                                "bbox": im["bbox"],
                            },
                            source_file=f"page_{cur_page_num:04d}",
                        )
                    )

                # Chapter heading detection (significantly larger font than body)
                is_heading = ln.median_size >= body_font_size * 1.22 and len(ln.raw_text) <= 80
                if is_heading:
                    # Merge consecutive wrapped title lines into the same chapter heading
                    if (
                        chapter_node_count == 1
                        and nodes
                        and nodes[-1].node_type == "heading"
                        and nodes[-1].chapter_idx == chapter_idx
                    ):
                        combined_title = f"{nodes[-1].text} {ln.raw_text}".strip()
                        nodes[-1].text = combined_title
                        nodes[-1].chapter_title = combined_title
                        chapter_title = combined_title
                        continue

                    if chapter_node_count > 0:
                        chapter_idx += 1
                        chapter_id = f"ch{chapter_idx:03d}"
                        chapter_node_count = 0
                        ref_counter = [0]

                    chapter_title = ln.raw_text
                    seq += 1
                    chapter_node_count += 1
                    nodes.append(
                        IRNode(
                            node_id=f"{chapter_id}_n{chapter_node_count:04d}",
                            book_id=book_id,
                            chapter_idx=chapter_idx,
                            chapter_id=chapter_id,
                            chapter_title=chapter_title,
                            seq=seq,
                            node_type="heading",
                            level=1,
                            text=ln.raw_text,
                            rich_data={
                                "page_num": ln.page_num,
                                "font_size": round(ln.median_size, 2),
                            },
                            source_file=f"page_{ln.page_num:04d}",
                        )
                    )
                    continue

                body_text, fn_refs = _extract_line_superscript_refs(
                    ln,
                    body_font_size=body_font_size,
                    chapter_id=chapter_id,
                    ref_counter=ref_counter,
                )
                if not body_text and not fn_refs:
                    continue

                for r in fn_refs:
                    chapter_ref_nums[chapter_idx].append(int(r.label))
                    seen_ch_ref_labels[(chapter_id, r.label)] += 1
                    ref_occ = seen_ch_ref_labels[(chapter_id, r.label)]
                    if ref_occ > 1:
                        r.target_id = f"{chapter_id}_fn_{r.label}_occ{ref_occ}"

                rich: dict[str, Any] = {
                    "page_num": ln.page_num,
                    "font_size": round(ln.median_size, 2),
                }
                if fn_refs:
                    rich["footnote_refs"] = [r.model_dump() for r in fn_refs]

                seq += 1
                chapter_node_count += 1
                nodes.append(
                    IRNode(
                        node_id=f"{chapter_id}_n{chapter_node_count:04d}",
                        book_id=book_id,
                        chapter_idx=chapter_idx,
                        chapter_id=chapter_id,
                        chapter_title=chapter_title,
                        seq=seq,
                        node_type="paragraph",
                        text=body_text,
                        rich_data=rich,
                        source_file=f"page_{ln.page_num:04d}",
                    )
                )

            while img_cursor < len(pending_imgs):
                im = pending_imgs[img_cursor]
                img_cursor += 1
                seq += 1
                chapter_node_count += 1
                nodes.append(
                    IRNode(
                        node_id=f"{chapter_id}_n{chapter_node_count:04d}",
                        book_id=book_id,
                        chapter_idx=chapter_idx,
                        chapter_id=chapter_id,
                        chapter_title=chapter_title,
                        seq=seq,
                        node_type="image",
                        text="",
                        rich_data={
                            "image_src": im["image_src"],
                            "image_alt": "",
                            "page_num": cur_page_num,
                            "bbox": im["bbox"],
                        },
                        source_file=f"page_{cur_page_num:04d}",
                    )
                )

        # Emit collected footnote definitions (disambiguate restarting per-page labels)
        seen_fndef_ids: Counter[tuple[str, str]] = Counter()
        for ch_i, ch_id, ch_title, fn_label, fn_text, fn_page in pending_fn_defs:  # type: ignore[misc]
            seq += 1
            seen_fndef_ids[(ch_id, fn_label)] += 1
            occ = seen_fndef_ids[(ch_id, fn_label)]
            node_id = (
                f"{ch_id}_fndef_{fn_label}"
                if occ == 1
                else f"{ch_id}_p{fn_page}_fndef_{fn_label}_{occ}"
            )
            target_id = (
                f"{ch_id}_fn_{fn_label}"
                if occ == 1
                else f"{ch_id}_fn_{fn_label}_occ{occ}"
            )
            nodes.append(
                IRNode(
                    node_id=node_id,
                    book_id=book_id,
                    chapter_idx=ch_i,
                    chapter_id=ch_id,
                    chapter_title=ch_title,
                    seq=seq,
                    node_type="footnote_def",
                    text=fn_text,
                    rich_data={
                        "footnote_target_id": target_id,
                        "label": fn_label,
                        "page_num": fn_page,
                    },
                    source_file=f"page_{fn_page:04d}",
                )
            )

        closure = validate_chapter_footnote_closure(chapter_ref_nums, chapter_def_nums)

        book = BookRecord(
            book_id=book_id,
            slug=slug,
            title=title,
            author=author,
            language="zh",
            identifier=identifier,
            source_path=str(src_path),
            source_format="pdf_digital",
            metadata={
                "text_quality": quality.model_dump(),
                "body_font_size": round(body_font_size, 2),
                "footnote_closure": closure.model_dump(),
            },
        )
        db.upsert_book(book)
        db.replace_ir_nodes(book_id, nodes)

        active_count = sum(1 for n in nodes if not n.is_stripped)
        stripped_count = sum(1 for n in nodes if n.is_stripped)
        fn_count = sum(1 for n in nodes if not n.is_stripped and n.node_type == "footnote_def")
        img_count = sum(1 for n in nodes if not n.is_stripped and n.node_type == "image")

        return DigitalPDFIngestResult(
            status="ingested",
            needs_scan_pipeline=False,
            quality=quality,
            book=book,
            chapters=chapter_idx,
            active_nodes=active_count,
            stripped_nodes=stripped_count,
            footnotes=fn_count,
            images_extracted=img_count,
            footnote_closure=closure,
        )
