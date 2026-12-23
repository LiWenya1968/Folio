"""Tests for Milestone 3: digital PDF, scan PDF CV geometry, PP-OCRv6, and cleaning patches."""

from __future__ import annotations

from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest
from PIL import Image

from folio.core.config import OCRConfig
from folio.core.db import BookDB
from folio.core.ir import BookRecord, IRNode
from folio.ingest import (
    CropBox,
    CropSpec,
    OCRWeightPolicyError,
    PPOCRv6WeightsSpec,
    RapidOCRLiteEngine,
    RawOCRBox,
    deskew_image,
    detect_clean_candidates,
    ensure_ppocrv6_weights,
    fetch_ocr_fallback_queue,
    ingest_digital_pdf,
    ingest_scan_pdf,
    light_degray_suppress_bleedthrough,
    postprocess_vertical_ocr_boxes,
    preview_crop,
    sample_pdf_pages,
    split_double_spread,
    split_two_tier_by_white_band,
    validate_chapter_footnote_closure,
    validate_ocr_weights_config,
)
from folio.xray.batches import commit_batch, fetch_batch

# ---------------------------------------------------------------------------
# Pure-Python minimal PDF 1.4 generator for exact coordinate / superscript tests
# ---------------------------------------------------------------------------


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_minimal_digital_pdf(path: Path, page_streams: list[str]) -> Path:
    """Create a valid PDF 1.4 with standard Helvetica font and exact text operators."""
    objects: list[bytes] = []
    # 1: Catalog, 2: Pages, 3: Helvetica font
    num_pages = len(page_streams)
    page_obj_ids = [4 + i * 2 for i in range(num_pages)]
    kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_ids)

    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [ {kids_str} ] /Count {num_pages} >>".encode("ascii"))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for i, stream_str in enumerate(page_streams):
        page_id = 4 + i * 2
        content_id = page_id + 1
        stream_bytes = stream_str.encode("latin-1")
        page_dict = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
        ).encode("ascii")
        content_dict = (
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream"
        )
        objects.append(page_dict)
        objects.append(content_dict)

    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj_num, obj_bytes in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        buf.extend(obj_bytes)
        buf.extend(b"\nendobj\n")

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    buf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    path.write_bytes(bytes(buf))
    return path


def _text_op(x: float, y: float, size: float, text: str) -> str:
    return f"BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm ({_pdf_escape(text)}) Tj ET"


def _build_image_only_pdf(path: Path, pages: list[Image.Image]) -> Path:
    pages[0].save(
        path,
        format="PDF",
        resolution=150.0,
        save_all=True,
        append_images=pages[1:],
    )
    return path


# ---------------------------------------------------------------------------
# 1. Digital PDF Adapter Tests (denoising, superscript footnotes, scan handoff)
# ---------------------------------------------------------------------------


def test_digital_pdf_strips_headers_page_nums_and_closes_superscript_footnotes(
    tmp_path: Path,
) -> None:
    # Page 1: running header (y=800), heading (16pt), body line with raised 7pt superscript "1",
    # bottom footnote def (9pt), bottom page number "1" (y=36)
    p1 = "\n".join(
        [
            _text_op(200, 800, 9, "THE CULT OF THE DUCE"),
            _text_op(72, 700, 16, "Chapter 1 Political Rituals"),
            _text_op(72, 650, 11, "Mussolini consolidated power in Rome after 1922."),
            _text_op(325, 655, 7, "1"),
            _text_op(72, 625, 11, "Public ceremonies blended patriotism with obedience."),
            _text_op(72, 130, 9, "1. State Archives of Rome, Box 14, folio 22."),
            _text_op(290, 36, 9, "1"),
        ]
    )
    # Page 2: same running header, body line with raised 7pt superscript "2",
    # bottom footnote def (9pt), bottom page number "2" (y=36)
    p2 = "\n".join(
        [
            _text_op(200, 800, 9, "THE CULT OF THE DUCE"),
            _text_op(72, 680, 11, "Newspaper propaganda amplified the leader image nationwide."),
            _text_op(382, 685, 7, "2"),
            _text_op(72, 130, 9, "2. Il Popolo d'Italia, October 1925, p. 3."),
            _text_op(290, 36, 9, "2"),
        ]
    )

    pdf_path = _build_minimal_digital_pdf(tmp_path / "digital_sample.pdf", [p1, p2])
    db_path = tmp_path / ".book_build" / "digital" / "book.sqlite"

    with BookDB(db_path) as db:
        res = ingest_digital_pdf(pdf_path, db, book_slug="digital")
        assert res.status == "ingested"
        assert res.needs_scan_pipeline is False
        assert res.quality.needs_scan_pipeline is False
        assert res.footnotes == 2
        assert res.stripped_nodes >= 4  # 2 running headers + 2 monotonic page numbers
        assert res.footnote_closure is not None
        assert res.footnote_closure.ok is True
        assert res.footnote_closure.total_refs == 2
        assert res.footnote_closure.total_defs == 2

        active_nodes = db.list_ir_nodes(res.book.book_id, include_stripped=False)  # type: ignore[union-attr]
        active_texts = [n.text for n in active_nodes]
        assert not any(t == "THE CULT OF THE DUCE" for t in active_texts)
        assert not any(t in {"1", "2"} for t in active_texts)

        ref_nodes = [n for n in active_nodes if n.footnote_refs()]
        assert len(ref_nodes) == 2
        assert [r.label for n in ref_nodes for r in n.footnote_refs()] == ["1", "2"]


def test_digital_pdf_detects_scanned_pdf_and_flags_fallback(tmp_path: Path) -> None:
    blank_page = Image.new("RGB", (600, 800), color=(250, 250, 250))
    scan_pdf = _build_image_only_pdf(tmp_path / "scanned_only.pdf", [blank_page, blank_page])
    db_path = tmp_path / ".book_build" / "scan_check" / "book.sqlite"

    with BookDB(db_path) as db:
        res = ingest_digital_pdf(scan_pdf, db, book_slug="scan_check")
        assert res.status == "fallback_to_scan"
        assert res.needs_scan_pipeline is True
        assert res.quality.needs_scan_pipeline is True
        assert db.list_books() == []


def test_digital_pdf_detects_scanned_pdf_with_single_metadata_trailer_page(
    tmp_path: Path,
) -> None:
    # 19 empty scanned pages + 1 dense metadata trailer page (e.g. Anna's Archive DuXiu PDF)
    trailer = "\n".join(
        _text_op(72, 760 - i * 18, 10, f"Document metadata line {i}: " + "x" * 60)
        for i in range(15)
    )
    pages = ["" for _ in range(19)] + [trailer]
    pdf_path = _build_minimal_digital_pdf(tmp_path / "scan_with_trailer.pdf", pages)
    db_path = tmp_path / ".book_build" / "scan_trailer" / "book.sqlite"

    with BookDB(db_path) as db:
        res = ingest_digital_pdf(pdf_path, db, book_slug="scan_trailer")
        assert res.status == "fallback_to_scan"
        assert res.needs_scan_pipeline is True
        assert res.quality.needs_scan_pipeline is True
        assert res.quality.reason == "sparse_text_layer_pages"
        assert db.list_books() == []


def test_normalize_rapidocr_v3_output_object() -> None:
    from types import SimpleNamespace

    from folio.ingest.ocr import _normalize_rapidocr_output

    v3_obj = SimpleNamespace(
        boxes=np.array(
            [
                [[10, 20], [50, 20], [50, 120], [10, 120]],
                [[60, 25], [95, 25], [95, 130], [60, 130]],
            ],
            dtype=np.float32,
        ),
        txts=("春の風邪", "女の教室"),
        scores=(0.96, 0.89),
    )
    boxes = _normalize_rapidocr_output(v3_obj)
    assert len(boxes) == 2
    assert boxes[0].text == "春の風邪"
    assert boxes[0].bbox == (10.0, 20.0, 50.0, 120.0)
    assert boxes[1].text == "女の教室"
    assert abs(boxes[1].confidence - 0.89) < 1e-6


def test_footnote_closure_validator_catches_order_and_missing_def() -> None:
    bad = validate_chapter_footnote_closure({1: [1, 3, 2]}, {1: [1, 2]})
    assert not bad.ok
    codes = {i.code for i in bad.issues}
    assert "FOOTNOTE_NON_MONOTONIC" in codes
    assert "FOOTNOTE_MISSING_DEF" in codes


# ---------------------------------------------------------------------------
# 2. Scan PDF OpenCV Geometry Tests (double-spread, two-tier, de-gray, deskew)
# ---------------------------------------------------------------------------


def test_split_double_spread_gutter_and_reading_order() -> None:
    # Synthesize 800x500 spread: left page text (x=80..330), dark spine shadow (x=398..402),
    # right page text (x=470..720), with distinct marker intensities so we can verify order.
    spread = np.full((500, 800), 250, dtype=np.uint8)
    spread[80:420, 80:330] = 60  # Left page ink block (darker)
    spread[80:420, 470:720] = 120  # Right page ink block (medium)
    spread[:, 398:403] = 40  # Dark binding spine crease at x=400

    rtl_pages, split_x = split_double_spread(spread, reading_order="rtl")
    assert 390 <= split_x <= 410
    assert len(rtl_pages) == 2
    # RTL: first page must be the right page (mean ink ~120, brighter than left ~60)
    assert float(np.mean(rtl_pages[0][80:420, 70:250])) > float(
        np.mean(rtl_pages[1][80:420, 80:250])
    )

    ltr_pages, _ = split_double_spread(spread, reading_order="ltr")
    # LTR: first page is left page
    assert float(np.mean(ltr_pages[0][80:420, 80:250])) < float(
        np.mean(ltr_pages[1][80:420, 70:250])
    )


def test_split_two_tier_by_white_band() -> None:
    # Synthesize 600x400 上下二段组 page:
    # Upper tier ink rows y=40..270, clean white separator band y=275..325, lower tier y=330..560
    page = np.full((600, 400), 252, dtype=np.uint8)
    for y in range(40, 270, 18):
        page[y : y + 8, 40:360] = 35
    for y in range(330, 560, 18):
        page[y : y + 8, 40:360] = 35

    tiers, split_y = split_two_tier_by_white_band(page)
    assert split_y is not None
    assert 275 <= split_y <= 325
    assert len(tiers) == 2
    # Both upper and lower tiers contain real text ink
    assert int(np.sum(tiers[0] < 100)) > 1000
    assert int(np.sum(tiers[1] < 100)) > 1000


def test_light_degray_suppresses_bleedthrough_without_destructive_binarization() -> None:
    # Grayish aged paper (bg=210), reverse-side bleed-through (intensity=185),
    # and anti-aliased foreground strokes spanning gray levels 25..110.
    img = np.full((300, 300), 210, dtype=np.uint8)
    img[40:90, 40:260] = 185  # Faint reverse-side bleed-through
    img[140:180, 50:250] = 30  # Core ink stroke
    img[138:140, 50:250] = 95  # Anti-aliased edge gray
    img[180:182, 50:250] = 95

    cleaned = light_degray_suppress_bleedthrough(img)
    # Paper background and faint bleed-through lifted cleanly near white
    assert float(np.mean(cleaned[10:30, 10:30])) >= 245.0
    assert float(np.mean(cleaned[50:80, 60:240])) >= 235.0
    # Foreground strokes stay dark and retain intermediate grayscale edge values (NOT binary!)
    assert float(np.mean(cleaned[150:170, 60:240])) <= 70.0
    edge_gray = float(np.mean(cleaned[138:140, 60:240]))
    assert 80.0 <= edge_gray <= 180.0
    assert len(np.unique(cleaned)) >= 3


def test_deskew_image_recovers_small_rotation() -> None:
    # Draw crisp horizontal text rules on a 500x500 canvas and rotate by +4 degrees
    canvas = np.full((500, 500), 255, dtype=np.uint8)
    for y in range(100, 400, 30):
        cv2.line(canvas, (80, y), (420, y), 20, thickness=4)
    rot_m = cv2.getRotationMatrix2D((250.0, 250.0), 4.0, 1.0)
    skewed = cv2.warpAffine(canvas, rot_m, (500, 500), borderValue=255)

    deskewed, est_angle = deskew_image(skewed, max_angle=10.0)
    assert abs(abs(est_angle) - 4.0) <= 1.2
    assert deskewed.shape == skewed.shape


def test_scan_sample_and_preview_crop_draw_red_boxes(tmp_path: Path) -> None:
    pages = [Image.new("RGB", (400, 600), color=(245, 245, 245)) for _ in range(12)]
    pdf_path = _build_image_only_pdf(tmp_path / "scan12.pdf", pages)

    samples = sample_pdf_pages(pdf_path, tmp_path / "samples", num_samples=6, dpi=72)
    assert len(samples) == 6
    assert samples[0].page_num == 1
    assert samples[-1].page_num == 12
    assert all(Path(s.image_path).is_file() for s in samples)

    spec = CropSpec(
        content_boxes=[
            CropBox(x0=0.52, y0=0.1, x1=0.95, y1=0.9, label="right"),
            CropBox(x0=0.05, y0=0.1, x1=0.48, y1=0.9, label="left"),
        ]
    )
    previews = preview_crop(
        pdf_path, spec, tmp_path / "previews", page_indices=[0], dpi=72, save_crops=True
    )
    assert len(previews) == 1
    assert previews[0].is_file()
    # Verify red bounding box pixels (#e02424 -> R>200, G<60, B<60) were drawn on preview image
    arr = np.array(Image.open(previews[0]).convert("RGB"))
    red_pixels = np.sum((arr[:, :, 0] > 200) & (arr[:, :, 1] < 60) & (arr[:, :, 2] < 60))
    assert int(red_pixels) > 200
    assert (tmp_path / "previews" / "crop_p0001_box1.png").is_file()
    assert (tmp_path / "previews" / "crop_p0001_box2.png").is_file()


# ---------------------------------------------------------------------------
# 3. OCR License Policy, Vertical Furigana + RTL Sorting, Low-Confidence Queue
# ---------------------------------------------------------------------------


def test_ocr_weight_policy_rejects_models_lite_and_downloads_ppocrv6_medium(
    tmp_path: Path,
) -> None:
    # Must strictly reject RapidOCRLite's `models/lite` (modified OpenRAIL-M)
    bad_spec = PPOCRv6WeightsSpec(
        weights_dir=tmp_path / "models" / "lite",
        det_path=tmp_path / "models" / "lite" / "det.onnx",
        rec_path=tmp_path / "models" / "lite" / "rec.onnx",
        cls_path=tmp_path / "models" / "lite" / "cls.onnx",
        keys_path=tmp_path / "models" / "lite" / "keys.txt",
    )
    with pytest.raises(OCRWeightPolicyError):
        validate_ocr_weights_config(bad_spec)

    # Valid Apache-2.0 PP-OCRv6 medium cache download via mock httpx transport
    downloads = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        downloads["count"] += 1
        return httpx.Response(200, content=b"fake-apache2-onnx-bytes")

    good_spec = PPOCRv6WeightsSpec.from_config(
        OCRConfig(weights_dir=str(tmp_path / "cache" / "ppocrv6_medium"))
    )
    ensure_ppocrv6_weights(good_spec, transport=httpx.MockTransport(handler))
    assert downloads["count"] == 4
    assert good_spec.det_path.is_file()
    assert good_spec.rec_path.is_file()

    # Second call uses cached weights with 0 downloads
    ensure_ppocrv6_weights(good_spec, transport=httpx.MockTransport(handler))
    assert downloads["count"] == 4


def test_vertical_furigana_filter_and_rtl_column_ordering() -> None:
    # 3 vertical body columns (width=40, W_med=40):
    #   Col 1 (rightmost, x=300..340): "右一上" (y=20..120), "右一下" (y=140..240)
    #   Col 2 (middle,    x=200..240): "中一上" (y=30..130), "中一下" (y=150..250)
    #   Col 3 (leftmost,  x=100..140): "左一上" (y=25..125)
    # Two narrow furigana boxes (width=14 < 0.55*40=22) immediately to the right of Col 1 & Col 2
    shuffled_boxes = [
        RawOCRBox(bbox=(100, 25, 140, 125), text="左一上", confidence=0.95),
        RawOCRBox(bbox=(342, 30, 356, 110), text="ふりがな1", confidence=0.88),
        RawOCRBox(bbox=(200, 150, 240, 250), text="中一下", confidence=0.94),
        RawOCRBox(bbox=(300, 140, 340, 240), text="右一下", confidence=0.96),
        RawOCRBox(bbox=(242, 40, 256, 120), text="ふりがな2", confidence=0.85),
        RawOCRBox(bbox=(300, 20, 340, 120), text="右一上", confidence=0.97),
        RawOCRBox(bbox=(200, 30, 240, 130), text="中一上", confidence=0.93),
    ]

    result = postprocess_vertical_ocr_boxes(shuffled_boxes, furigana_width_ratio=0.55)
    assert result.column_count == 3
    assert [b.text for b in result.stripped_furigana] == ["ふりがな1", "ふりがな2"]
    assert [b.text for b in result.ordered_boxes] == [
        "右一上",
        "右一下",
        "中一上",
        "中一下",
        "左一上",
    ]


def test_scan_pdf_ingest_queues_low_confidence_lines_for_vlm_fix(tmp_path: Path) -> None:
    page = Image.new("RGB", (400, 600), color=(248, 248, 248))
    pdf_path = _build_image_only_pdf(tmp_path / "vert_scan.pdf", [page])
    db_path = tmp_path / ".book_build" / "vert_scan" / "book.sqlite"

    def mock_ocr_backend(_: np.ndarray) -> list[RawOCRBox]:
        return [
            RawOCRBox(bbox=(240, 30, 280, 180), text="高置信度正文行。", confidence=0.95),
            RawOCRBox(bbox=(160, 30, 200, 180), text="模糊待复核残字", confidence=0.61),
            RawOCRBox(bbox=(282, 40, 294, 140), text="ルビ", confidence=0.88),
        ]

    engine = RapidOCRLiteEngine(
        config=OCRConfig(
            dpi=72,
            confidence_threshold=0.78,
            weights_dir=str(tmp_path / "weights" / "ppocrv6_medium"),
        ),
        backend=mock_ocr_backend,
    )

    with BookDB(db_path) as db:
        res = ingest_scan_pdf(
            pdf_path,
            db,
            ocr_engine=engine,
            crop_spec=CropSpec(vertical_text=True, header_cut_ratio=0.0, footer_cut_ratio=0.0),
            book_slug="vert_scan",
        )
        assert res.total_ocr_blocks == 2  # furigana stripped, 2 body lines persisted
        assert res.needs_vlm_fix_count == 1
        assert res.draft_ir_nodes == 2

        queue = fetch_ocr_fallback_queue(db, res.book.book_id, crops_dir=Path(res.crops_dir))
        assert queue["slot"] == "ocr_fallback"
        assert queue["total_available"] == 1
        item = queue["items"][0]
        assert item["raw_text"] == "模糊待复核残字"
        assert item["confidence"] < 0.78
        assert Path(item["crop_image_path"]).is_file()


# ---------------------------------------------------------------------------
# 4. Cleaning Patch Protocol (`clean_patch`) & Zero-Tampering Diff Guardrail
# ---------------------------------------------------------------------------


def test_clean_patch_protocol_seams_noise_and_zero_tampering_diff(tmp_path: Path) -> None:
    db_path = tmp_path / ".book_build" / "clean_demo" / "book.sqlite"
    with BookDB(db_path) as db:
        book_id = "bk_clean"
        db.upsert_book(
            BookRecord(
                book_id=book_id,
                slug="clean_demo",
                title="Clean Demo",
                source_path="demo.pdf",
                source_format="pdf_scan",
            )
        )
        db.upsert_ir_nodes(
            [
                IRNode(
                    node_id="n1",
                    book_id=book_id,
                    chapter_idx=1,
                    chapter_id="ch001",
                    seq=1,
                    text="墨索里尼政权通过广场仪式",
                    rich_data={"page_num": 1, "segment_idx": 1},
                    source_file="page_0001_seg_01",
                ),
                IRNode(
                    node_id="n2",
                    book_id=book_id,
                    chapter_idx=1,
                    chapter_id="ch001",
                    seq=2,
                    text="- 12 -",
                    rich_data={"page_num": 2, "segment_idx": 1},
                    source_file="page_0002_seg_01",
                ),
                IRNode(
                    node_id="n3",
                    book_id=book_id,
                    chapter_idx=1,
                    chapter_id="ch001",
                    seq=3,
                    text="塑造了广泛的群众狂热。另一段由此开始。",
                    rich_data={"page_num": 2, "segment_idx": 1},
                    source_file="page_0002_seg_01",
                ),
            ]
        )

        cands = detect_clean_candidates(db.list_ir_nodes(book_id))
        assert any(c.kind == "suspected_noise" and c.node_ids == ["n2"] for c in cands)

        batch = fetch_batch(db, book_id, "clean_patch")
        assert batch["slot"] == "clean_patch"
        assert len(batch["items"]) >= 2

        # Illicit text-rewriting payload must be rejected immediately
        with pytest.raises(ValueError, match="forbids rewriting"):
            commit_batch(
                db,
                book_id,
                "clean_patch",
                {"patches": [], "rewritten_texts": {"n1": "篡改文本"}},
            )

        # Structured DROP_NOISE + MERGE + SPLIT passes zero-tampering Diff & updates SQLite
        res = commit_batch(
            db,
            book_id,
            "clean_patch",
            {
                "patches": [
                    {"op": "DROP_NOISE", "node_ids": ["n2"], "reason": "page_number"},
                    {"op": "MERGE", "node_ids": ["n1", "n3"], "reason": "cross_page_seam"},
                    {"op": "SPLIT", "node_ids": ["n1"], "split_at": 24, "reason": "new_paragraph"},
                ]
            },
            model_used="gemini-2.5-flash",
            effort_used="medium",
        )
        assert res["patches_applied"] == 3
        assert res["dropped_noise_count"] == 1
        assert res["validation"]["ok"] is True

        active = db.list_ir_nodes(book_id, include_stripped=False)
        assert len(active) == 2
        assert active[0].text.replace("\n", "") == "墨索里尼政权通过广场仪式塑造了广泛的群众狂热。"
        assert active[1].text == "另一段由此开始。"
        assert all(n.model_used == "gemini-2.5-flash" and n.effort_used == "medium" for n in active)

        stripped = [n for n in db.list_ir_nodes(book_id, include_stripped=True) if n.is_stripped]
        assert len(stripped) == 1
        assert stripped[0].text == "- 12 -"
