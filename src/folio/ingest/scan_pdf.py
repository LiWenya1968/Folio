"""Scanned & irregular-layout PDF adapter (`pypdfium2` + `OpenCV` + `Pillow`).

Features:
  - 300 DPI rasterization via `pypdfium2` (Apache-2.0 / BSD).
  - `sample_pdf_pages`: uniform 5–10 page sampling for layout scouting.
  - `preview_crop`: draw numbered red bounding boxes from `crop_spec.json` via `Pillow`.
  - Deterministic OpenCV preprocessing pipeline:
      double-spread split -> Hough/projection deskew -> light de-graying & bleed-through
      suppression (preserving continuous grayscale strokes) -> horizontal white-band
      two-tier split -> header & page-number band cropping.
"""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import json
import math
import uuid
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from folio.core.config import FolioConfig, OCRConfig
from folio.core.db import BookDB
from folio.core.ir import BookRecord, IRNode
from folio.ingest.epub_in import slugify_title
from folio.ingest.ocr import (
    RapidOCRLiteEngine,
    RawOCRBox,
    ensure_ppocrv6_weights,
    postprocess_vertical_ocr_boxes,
)
from folio.ingest.pages import page_num_in_ranges, parse_page_range_spec, resolve_target_pages
from folio.ingest.structure import reconstruct_ocr_structure


class CropBox(BaseModel):
    """Normalized `[x0, y0, x1, y1]` crop box in `0.0..1.0` page coordinates."""

    x0: float = Field(ge=0.0, le=1.0)
    y0: float = Field(ge=0.0, le=1.0)
    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    label: str = ""


class CropZone(BaseModel):
    """Per-page-range layout override inside a multi-layout book (`crop_spec.json`)."""

    name: str = ""
    pages: str
    kind: Literal["body", "afterword", "frontmatter", "appendix", "toc"] = "body"
    split_spread: bool | None = None
    gutter_x_ratio: float | None = Field(default=None, ge=0.2, le=0.8)
    two_tier: bool | None = None
    vertical_text: bool | None = None
    reading_order: Literal["rtl", "ltr"] | None = None
    header_cut_ratio: float | None = Field(default=None, ge=0.0, le=0.25)
    footer_cut_ratio: float | None = Field(default=None, ge=0.0, le=0.25)
    content_boxes: list[CropBox] | None = None
    extract_images: bool | None = None


class CropSpec(BaseModel):
    """Layout scouting crop specification (`crop_spec.json`), with optional multi-zone rules."""

    split_spread: bool = False
    gutter_x_ratio: float | None = Field(default=None, ge=0.2, le=0.8)
    two_tier: bool = False
    vertical_text: bool = True
    reading_order: Literal["rtl", "ltr"] = "rtl"
    header_cut_ratio: float = Field(default=0.06, ge=0.0, le=0.25)
    footer_cut_ratio: float = Field(default=0.06, ge=0.0, le=0.25)
    content_boxes: list[CropBox] = Field(default_factory=list)
    extract_images: bool = True
    zones: list[CropZone] = Field(default_factory=list)

    @classmethod
    def from_json_file(cls, path: Path | str) -> CropSpec:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(raw)

    def resolve_for_page(
        self,
        page_num: int,
        *,
        total_pages: int | None = None,
    ) -> tuple[CropSpec, str]:
        """Return `(effective_crop_spec, zone_kind)` for 1-based `page_num`."""
        for zone in self.zones:
            if page_num_in_ranges(page_num, zone.pages, total_pages=total_pages):
                overrides: dict[str, Any] = {"zones": []}
                for field_name in (
                    "split_spread",
                    "gutter_x_ratio",
                    "two_tier",
                    "vertical_text",
                    "reading_order",
                    "header_cut_ratio",
                    "footer_cut_ratio",
                    "content_boxes",
                    "extract_images",
                ):
                    val = getattr(zone, field_name)
                    if val is not None:
                        overrides[field_name] = val
                return self.model_copy(update=overrides), zone.kind
        return self.model_copy(update={"zones": []}), "body"

    def fingerprint(self) -> str:
        """Deterministic hash of this crop specification for OCR resume invalidation."""
        payload = json.dumps(self.model_dump(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


class SamplePageInfo(BaseModel):
    """Metadata for a single uniformly sampled scouting page."""

    page_num: int
    image_path: str
    width: int
    height: int


class ScanPDFIngestResult(BaseModel):
    """Summary returned after ingesting a scanned PDF into SQLite BookIR."""

    book: BookRecord
    pages_processed: int
    pages_resumed: int = 0
    segments_processed: int
    total_ocr_blocks: int
    needs_vlm_fix_count: int
    draft_ir_nodes: int
    chapters: int = 1
    illustrations_extracted: int = 0
    crops_dir: str
    ocr_jsonl_path: str = ""
    skeleton_path: str = ""


# ---------------------------------------------------------------------------
# 1. pypdfium2 Rasterization, Uniform Sampling, and Pillow Visual Crop Preview
# ---------------------------------------------------------------------------


def render_pdf_page_pil(pdf: pdfium.PdfDocument, page_index: int, *, dpi: int = 300) -> Image.Image:
    """Render a single 0-indexed PDF page to a PIL RGB image at `dpi` via `pypdfium2`."""
    scale = dpi / 72.0
    page = pdf[page_index]
    try:
        bitmap = page.render(scale=scale)
        try:
            pil_img = bitmap.to_pil().convert("RGB")
        finally:
            bitmap.close()
    finally:
        page.close()
    return pil_img


def pil_to_cv_gray(img: Image.Image) -> np.ndarray:
    """Convert a PIL image to an 8-bit grayscale OpenCV numpy array."""
    return np.array(img.convert("L"), dtype=np.uint8)


def sample_pdf_pages(
    pdf_path: Path | str,
    output_dir: Path | str,
    *,
    num_samples: int = 8,
    dpi: int = 150,
    page_indices: Sequence[int] | None = None,
    page_ranges: str | None = None,
    exclude_pages: str | None = None,
) -> list[SamplePageInfo]:
    """Uniformly sample pages across a scanned PDF (or selected page range) for `layout_scout`."""
    src = Path(pdf_path).resolve()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pdf = pdfium.PdfDocument(str(src))
    try:
        total = len(pdf)
        if total == 0:
            return []
        pool = resolve_target_pages(
            total,
            page_indices=page_indices,
            page_ranges=page_ranges,
            exclude_pages=exclude_pages,
        )
        if not pool:
            return []
        target = max(1, min(num_samples, len(pool)))
        if len(pool) <= target:
            indices = pool
        else:
            step = (len(pool) - 1) / max(target - 1, 1)
            indices = sorted({pool[round(i * step)] for i in range(target)})

        samples: list[SamplePageInfo] = []
        for idx in indices:
            pil = render_pdf_page_pil(pdf, idx, dpi=dpi)
            out_path = out_dir / f"sample_p{idx + 1:04d}.png"
            pil.save(out_path)
            samples.append(
                SamplePageInfo(
                    page_num=idx + 1,
                    image_path=str(out_path),
                    width=pil.width,
                    height=pil.height,
                )
            )
        return samples
    finally:
        pdf.close()


def _resolve_preview_boxes(spec: CropSpec) -> list[CropBox]:
    if spec.content_boxes:
        return list(spec.content_boxes)
    top = spec.header_cut_ratio
    bot = 1.0 - spec.footer_cut_ratio
    if spec.split_spread:
        gx = spec.gutter_x_ratio if spec.gutter_x_ratio is not None else 0.5
        right_box = CropBox(x0=gx, y0=top, x1=0.98, y1=bot, label="right")
        left_box = CropBox(x0=0.02, y0=top, x1=gx, y1=bot, label="left")
        return [right_box, left_box] if spec.reading_order == "rtl" else [left_box, right_box]
    if spec.two_tier:
        mid = (top + bot) / 2.0
        return [
            CropBox(x0=0.02, y0=top, x1=0.98, y1=mid, label="upper"),
            CropBox(x0=0.02, y0=mid, x1=0.98, y1=bot, label="lower"),
        ]
    return [CropBox(x0=0.02, y0=top, x1=0.98, y1=bot, label="body")]


def preview_crop(
    pdf_path: Path | str,
    crop_spec: CropSpec | Path | str,
    output_dir: Path | str,
    *,
    page_indices: Sequence[int] | None = None,
    page_ranges: str | None = None,
    exclude_pages: str | None = None,
    dpi: int = 150,
    save_crops: bool = True,
) -> list[Path]:
    """Render pages, draw numbered red boxes from per-page `crop_spec`, and save QA PNGs."""
    src = Path(pdf_path).resolve()
    spec = (
        crop_spec
        if isinstance(crop_spec, CropSpec)
        else CropSpec.from_json_file(crop_spec)
    )
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pdf = pdfium.PdfDocument(str(src))
    written: list[Path] = []
    try:
        total = len(pdf)
        if total == 0:
            return []
        if page_indices is not None or (page_ranges and page_ranges.strip()):
            targets = resolve_target_pages(
                total,
                page_indices=page_indices,
                page_ranges=page_ranges,
                exclude_pages=exclude_pages,
            )
        else:
            pool = resolve_target_pages(total, exclude_pages=exclude_pages)
            if not pool:
                return []
            default_picks = {pool[0], pool[len(pool) // 2], pool[-1]}
            # Ensure every layout zone gets at least one visual QA preview page
            for zone in spec.zones:
                z_pages = sorted(
                    p for p in parse_page_range_spec(zone.pages, total_pages=total) if p in pool
                )
                if z_pages:
                    default_picks.add(z_pages[len(z_pages) // 2])
            targets = sorted(default_picks)

        for idx in targets:
            page_spec, _ = spec.resolve_for_page(idx + 1, total_pages=total)
            boxes = _resolve_preview_boxes(page_spec)
            pil = render_pdf_page_pil(pdf, idx, dpi=dpi)
            annotated = pil.copy()
            draw = ImageDraw.Draw(annotated)
            w, h = pil.size
            line_w = max(3, int(min(w, h) * 0.004))

            for box_num, box in enumerate(boxes, start=1):
                x0 = int(round(box.x0 * w))
                y0 = int(round(box.y0 * h))
                x1 = int(round(box.x1 * w))
                y1 = int(round(box.y1 * h))
                draw.rectangle([x0, y0, x1, y1], outline=(224, 36, 36), width=line_w)
                badge_w = max(28, line_w * 8)
                badge_h = max(22, line_w * 6)
                draw.rectangle([x0, y0, x0 + badge_w, y0 + badge_h], fill=(224, 36, 36))
                draw.text((x0 + 6, y0 + 3), str(box_num), fill=(255, 255, 255))

                if save_crops and x1 > x0 and y1 > y0:
                    crop_path = out_dir / f"crop_p{idx + 1:04d}_box{box_num}.png"
                    pil.crop((x0, y0, x1, y1)).save(crop_path)

            preview_path = out_dir / f"preview_p{idx + 1:04d}.png"
            annotated.save(preview_path)
            written.append(preview_path)
    finally:
        pdf.close()

    return written


# ---------------------------------------------------------------------------
# 2. Deterministic OpenCV Preprocessing Pipeline
# ---------------------------------------------------------------------------


def _ensure_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def detect_gutter_x(
    img: np.ndarray,
    *,
    search_band: tuple[float, float] = (0.40, 0.60),
) -> int:
    """Locate the book binding gutter x-coordinate inside `search_band`.

    Handles both:
      - Dark binding shadow/spine lines spanning full page height.
      - Bright white margin valleys separating left and right page text blocks.
    """
    gray = _ensure_gray(img)
    h, w = gray.shape
    x_start = max(1, int(w * search_band[0]))
    x_end = min(w - 1, int(w * search_band[1]))
    band = gray[:, x_start:x_end]

    # 1. Check for a continuous dark vertical binding shadow crease (spans > 65% of height)
    very_dark_frac = np.mean(band < 140, axis=0)
    dark_spine_cols = np.where(very_dark_frac > 0.65)[0]
    if len(dark_spine_cols) > 0:
        return int(x_start + round(float(np.mean(dark_spine_cols))))

    # 2. Otherwise find the widest contiguous near-white blank column valley
    ink_density = np.mean(band < 210, axis=0)
    is_white = ink_density <= 0.015

    best_run_len = 0
    best_run_mid = -1
    run_start = -1
    for idx, white in enumerate(is_white):
        if white and run_start == -1:
            run_start = idx
        elif not white and run_start != -1:
            run_len = idx - run_start
            if run_len > best_run_len:
                best_run_len = run_len
                best_run_mid = run_start + run_len // 2
            run_start = -1
    if run_start != -1:
        run_len = len(is_white) - run_start
        if run_len > best_run_len:
            best_run_len = run_len
            best_run_mid = run_start + run_len // 2

    if best_run_len >= 4 and best_run_mid >= 0:
        return int(x_start + best_run_mid)

    # 3. Fallback: column with minimum ink density nearest center
    min_density = float(np.min(ink_density))
    near_min = np.where(ink_density <= min_density + 0.005)[0]
    center_rel = (x_end - x_start) / 2.0
    best_rel = int(near_min[int(np.argmin(np.abs(near_min - center_rel)))])
    return int(x_start + best_rel)


def split_double_spread(
    img: np.ndarray,
    *,
    gutter_x_ratio: float | None = None,
    search_band: tuple[float, float] = (0.40, 0.60),
    reading_order: Literal["rtl", "ltr"] = "rtl",
) -> tuple[list[np.ndarray], int]:
    """Split a double-page scan along its binding gutter, returning `(pages, split_x)`."""
    w = img.shape[1]
    split_x = (
        int(round(w * gutter_x_ratio))
        if gutter_x_ratio is not None
        else detect_gutter_x(img, search_band=search_band)
    )
    split_x = max(1, min(w - 1, split_x))
    left_page = img[:, :split_x].copy()
    right_page = img[:, split_x:].copy()
    pages = [right_page, left_page] if reading_order == "rtl" else [left_page, right_page]
    return pages, split_x


def deskew_image(
    img: np.ndarray,
    *,
    max_angle: float = 10.0,
) -> tuple[np.ndarray, float]:
    """Estimate skew angle (Hough lines + projection variance) and rotate with white fill."""
    gray = _ensure_gray(img)
    h, w = gray.shape

    # 1. Hough line angle candidates (both horizontal and vertical strokes)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    min_len = max(25, int(min(h, w) * 0.08))
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=40,
        minLineLength=min_len,
        maxLineGap=10,
    )

    angles: list[float] = []
    if lines is not None:
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            dx = float(x2 - x1)
            dy = float(y2 - y1)
            if abs(dx) < 1e-6 and abs(dy) < 1e-6:
                continue
            deg = math.degrees(math.atan2(dy, dx))
            if -max_angle <= deg <= max_angle:
                angles.append(deg)
            elif abs(abs(deg) - 90.0) <= max_angle:
                # Near-vertical line: deviation from 90 deg
                vert_skew = deg - 90.0 if deg > 0 else deg + 90.0
                if -max_angle <= vert_skew <= max_angle:
                    angles.append(vert_skew)

    if angles:
        est_angle = float(np.median(angles))
    else:
        # 2. Fallback: coarse projection-profile variance maximization
        inv = (255 - gray).astype(np.float32)
        small_w = min(w, 400)
        scale = small_w / max(w, 1)
        small = cv2.resize(inv, (small_w, max(1, int(h * scale))))
        sh, sw = small.shape
        center = (sw / 2.0, sh / 2.0)
        best_score = -1.0
        est_angle = 0.0
        for deg in np.linspace(-max_angle, max_angle, 41):
            rot_m = cv2.getRotationMatrix2D(center, float(deg), 1.0)
            rotated = cv2.warpAffine(small, rot_m, (sw, sh), borderValue=0)
            h_var = float(np.var(np.sum(rotated, axis=1)))
            v_var = float(np.var(np.sum(rotated, axis=0)))
            score = max(h_var, v_var)
            if score > best_score:
                best_score = score
                est_angle = float(deg)

    if abs(est_angle) < 0.15:
        return img.copy(), 0.0

    center_full = (w / 2.0, h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center_full, est_angle, 1.0)
    border_val = 255 if img.ndim == 2 else (255, 255, 255)
    deskewed = cv2.warpAffine(
        img,
        rot_mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )
    return deskewed, round(est_angle, 3)


def light_degray_suppress_bleedthrough(
    img: np.ndarray,
    *,
    bg_blur_ksize: int = 51,
    bleed_white_cutoff: float = 215.0,
) -> np.ndarray:
    """Flat-field illumination normalization + soft bleed-through suppression.

    Pushes grayish paper cast and faint reverse-side bleed-through smoothly toward white
    while preserving continuous grayscale ink stroke anti-aliasing (NO destructive binarization).
    """
    gray = _ensure_gray(img)
    h, w = gray.shape

    # Estimate smooth paper background on a downscaled copy so bold strokes/titles never collapse bg
    scale_down = min(1.0, 200.0 / max(h, w, 1))
    sw = max(16, int(round(w * scale_down)))
    sh = max(16, int(round(h * scale_down)))
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)

    close_k = max(5, min(21, (min(sh, sw) // 6) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    closed_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)

    blur_k = max(5, min(bg_blur_ksize, (min(sh, sw) // 2) | 1))
    if blur_k % 2 == 0:
        blur_k += 1
    bg_small = cv2.GaussianBlur(closed_small, (blur_k, blur_k), 0)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    # Floor background by paper-level 75th percentile so large dark blocks stay dark
    paper_floor = float(np.percentile(gray, 75))
    bg = np.maximum(bg, max(paper_floor, 1.0))

    norm = np.clip((gray.astype(np.float32) / bg) * 255.0, 0.0, 255.0)

    # Soft highlight lift: linearly stretch [0..bleed_white_cutoff] -> [0..255],
    # suppressing faint reverse-side bleed-through while keeping continuous grayscale strokes.
    scale = 255.0 / max(bleed_white_cutoff, 1.0)
    lifted = np.clip(norm * scale, 0.0, 255.0)
    return lifted.astype(np.uint8)


def split_two_tier_by_white_band(
    img: np.ndarray,
    *,
    search_band: tuple[float, float] = (0.35, 0.65),
    min_band_height_ratio: float = 0.015,
    ink_threshold: int = 225,
    max_white_ink_density: float = 0.01,
) -> tuple[list[np.ndarray], int | None]:
    """Detect horizontal white separator band (上下二段组) via projection and split physically."""
    gray = _ensure_gray(img)
    h, _ = gray.shape
    y_start = max(1, int(h * search_band[0]))
    y_end = min(h - 1, int(h * search_band[1]))
    band = gray[y_start:y_end, :]

    row_ink = np.mean(band < ink_threshold, axis=1)
    is_white = row_ink <= max_white_ink_density

    min_band_px = max(6, int(round(h * min_band_height_ratio)))
    best_len = 0
    best_mid = -1
    run_start = -1

    for idx, white in enumerate(is_white):
        if white and run_start == -1:
            run_start = idx
        elif not white and run_start != -1:
            rlen = idx - run_start
            if rlen > best_len:
                best_len = rlen
                best_mid = run_start + rlen // 2
            run_start = -1
    if run_start != -1:
        rlen = len(is_white) - run_start
        if rlen > best_len:
            best_len = rlen
            best_mid = run_start + rlen // 2

    if best_len >= min_band_px and best_mid >= 0:
        split_y = int(y_start + best_mid)
        upper_ink = float(np.mean(gray[:split_y, :] < ink_threshold))
        lower_ink = float(np.mean(gray[split_y:, :] < ink_threshold))
        if upper_ink > 0.003 and lower_ink > 0.003:
            upper = img[:split_y, :].copy()
            lower = img[split_y:, :].copy()
            return [upper, lower], split_y

    return [img.copy()], None


def crop_header_footer_bands(
    img: np.ndarray,
    *,
    header_cut_ratio: float = 0.06,
    footer_cut_ratio: float = 0.06,
) -> np.ndarray:
    """Crop running header and page-number bands from top and bottom margins."""
    h = img.shape[0]
    y0 = max(0, int(round(h * header_cut_ratio)))
    y1 = min(h, int(round(h * (1.0 - footer_cut_ratio))))
    if y1 <= y0 + 8:
        return img.copy()
    return img[y0:y1, :].copy()


def preprocess_scan_page(
    img: np.ndarray,
    *,
    crop_spec: CropSpec | None = None,
) -> list[np.ndarray]:
    """Run full deterministic CV pipeline on one rendered scan page, returning ordered segments."""
    spec = crop_spec or CropSpec()

    if spec.content_boxes:
        h, w = img.shape[:2]
        segments: list[np.ndarray] = []
        for box in spec.content_boxes:
            x0 = max(0, min(w - 1, int(round(box.x0 * w))))
            y0 = max(0, min(h - 1, int(round(box.y0 * h))))
            x1 = max(x0 + 1, min(w, int(round(box.x1 * w))))
            y1 = max(y0 + 1, min(h, int(round(box.y1 * h))))
            region = img[y0:y1, x0:x1].copy()
            deskewed, _ = deskew_image(region)
            cleaned = light_degray_suppress_bleedthrough(deskewed)
            if spec.two_tier and len(spec.content_boxes) == 1:
                tiers, _ = split_two_tier_by_white_band(cleaned)
                segments.extend(tiers)
            else:
                segments.append(cleaned)
        return segments

    if spec.split_spread:
        # Normalize aged/yellowed paper background before gutter detection so white-valley
        # gutters are detected reliably while dark spine creases remain preserved.
        pre_cleaned = light_degray_suppress_bleedthrough(img)
        pages, _ = split_double_spread(
            pre_cleaned,
            gutter_x_ratio=spec.gutter_x_ratio,
            reading_order=spec.reading_order,
        )
    else:
        pages = [img.copy()]

    segments = []
    for page in pages:
        deskewed, _ = deskew_image(page)
        cleaned = page if spec.split_spread else light_degray_suppress_bleedthrough(deskewed)
        if spec.split_spread:
            cleaned = deskewed
        cropped = crop_header_footer_bands(
            cleaned,
            header_cut_ratio=spec.header_cut_ratio,
            footer_cut_ratio=spec.footer_cut_ratio,
        )
        if spec.two_tier:
            tiers, _ = split_two_tier_by_white_band(cropped)
            segments.extend(tiers)
        else:
            segments.append(cropped)

    return segments


# ---------------------------------------------------------------------------
# 2b. Deterministic OpenCV Illustration Detection on Scanned Segments
# ---------------------------------------------------------------------------


def detect_and_extract_scan_illustrations(
    seg_img: np.ndarray,
    ocr_boxes: Sequence[RawOCRBox],
    *,
    assets_dir: Path,
    page_num: int,
    segment_idx: int,
    min_area_ratio: float = 0.06,
    min_side_px: int = 80,
) -> list[dict[str, Any]]:
    """Detect non-text illustration/photo/drawing regions via OpenCV and save PNG crops."""
    gray = _ensure_gray(seg_img)
    h, w = gray.shape
    if h < min_side_px or w < min_side_px:
        return []

    seg_area = float(h * w)
    # Build foreground ink/tone mask relative to paper luminance
    paper_level = float(np.percentile(gray, 85))
    ink_thresh = max(40.0, min(220.0, paper_level - 28.0))
    fg = (gray < ink_thresh).astype(np.uint8) * 255

    # Erase detected OCR text boxes so text columns are excluded from illustration regions
    pad = max(4, int(min(h, w) * 0.008))
    for box in ocr_boxes:
        x0 = max(0, int(box.x0) - pad)
        y0 = max(0, int(box.y0) - pad)
        x1 = min(w, int(box.x1) + pad)
        y1 = min(h, int(box.y1) + pad)
        if x1 > x0 and y1 > y0:
            fg[y0:y1, x0:x1] = 0

    if int(np.count_nonzero(fg)) < int(seg_area * 0.008):
        return []

    # Morphologically close halftone/line-art strokes into cohesive figure regions
    close_k = max(7, min(31, (int(min(h, w) * 0.03) | 1)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_k, close_k))
    closed = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    candidates: list[tuple[int, int, int, int]] = []

    for lbl in range(1, num_labels):
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if bw < min_side_px or bh < min_side_px:
            continue
        box_area = float(bw * bh)
        if box_area < seg_area * min_area_ratio:
            continue
        aspect = max(bw / max(bh, 1), bh / max(bw, 1))
        if aspect > 8.5:
            # Skip thin page rules or narrow dark scan border strips
            continue

        # Verify genuine non-flat illustration density & tone variation inside bbox
        patch_fg = fg[by : by + bh, bx : bx + bw]
        ink_density = float(np.mean(patch_fg > 0))
        patch_std = float(np.std(gray[by : by + bh, bx : bx + bw]))
        if ink_density < 0.05 or patch_std < 8.0:
            continue

        # Reject thin outer-edge binding shadow strips touching border with very low width/height
        touches_edge = bx <= 2 or by <= 2 or (bx + bw) >= w - 2 or (by + bh) >= h - 2
        if touches_edge and min(bw / w, bh / h) < 0.08:
            continue

        candidates.append((bx, by, bx + bw, by + bh))

    if not candidates:
        return []

    # Sort and merge overlapping candidate boxes
    candidates.sort(key=lambda b: (b[1], b[0]))
    merged: list[list[int]] = []
    for x0, y0, x1, y1 in candidates:
        did_merge = False
        for m in merged:
            if not (x1 < m[0] - 8 or x0 > m[2] + 8 or y1 < m[1] - 8 or y0 > m[3] + 8):
                m[0] = min(m[0], x0)
                m[1] = min(m[1], y0)
                m[2] = max(m[2], x1)
                m[3] = max(m[3], y1)
                did_merge = True
                break
        if not did_merge:
            merged.append([x0, y0, x1, y1])

    assets_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[dict[str, Any]] = []
    margin = max(4, int(min(h, w) * 0.006))

    for idx, (x0, y0, x1, y1) in enumerate(merged, start=1):
        cx0 = max(0, x0 - margin)
        cy0 = max(0, y0 - margin)
        cx1 = min(w, x1 + margin)
        cy1 = min(h, y1 + margin)
        crop = seg_img[cy0:cy1, cx0:cx1]
        filename = f"scan_p{page_num:04d}_s{segment_idx:02d}_img{idx:02d}.png"
        out_path = assets_dir / filename
        if crop.ndim == 2:
            Image.fromarray(crop, mode="L").save(out_path)
        else:
            Image.fromarray(crop[:, :, ::-1], mode="RGB").save(out_path)
        extracted.append(
            {
                "bbox": [float(cx0), float(cy0), float(cx1), float(cy1)],
                "image_src": filename,
                "caption": "",
            }
        )
    return extracted


# ---------------------------------------------------------------------------
# 3. Multiprocess Worker + Page-Level JSONL Resume + End-to-End Scan Ingestion
# ---------------------------------------------------------------------------

_WORKER_STATE: dict[str, Any] = {}


def _cleanup_scan_ocr_worker() -> None:
    pdf_handle = _WORKER_STATE.pop("pdf", None)
    if pdf_handle is not None:
        with contextlib.suppress(Exception):
            pdf_handle.close()


def _init_scan_ocr_worker(
    pdf_path_str: str,
    ocr_cfg_dict: dict[str, Any],
    crop_spec_dict: dict[str, Any],
    crops_dir_str: str,
    assets_dir_str: str,
    book_id: str,
) -> None:
    """Initialize per-process `pypdfium2` handle and `RapidOCRLiteEngine` once per worker."""
    ocr_cfg = OCRConfig.model_validate(ocr_cfg_dict)
    _WORKER_STATE["pdf"] = pdfium.PdfDocument(pdf_path_str)
    _WORKER_STATE["total_pages"] = len(_WORKER_STATE["pdf"])
    _WORKER_STATE["ocr_cfg"] = ocr_cfg
    _WORKER_STATE["crop_spec"] = CropSpec.model_validate(crop_spec_dict)
    _WORKER_STATE["engine"] = RapidOCRLiteEngine(config=ocr_cfg)
    _WORKER_STATE["crops_dir"] = Path(crops_dir_str)
    _WORKER_STATE["assets_dir"] = Path(assets_dir_str)
    _WORKER_STATE["book_id"] = book_id
    atexit.register(_cleanup_scan_ocr_worker)


def _process_single_scan_page(
    pdf: pdfium.PdfDocument,
    p_idx: int,
    *,
    total_pages: int,
    engine: RapidOCRLiteEngine,
    root_spec: CropSpec,
    ocr_cfg: OCRConfig,
    crops_dir: Path,
    assets_dir: Path,
    book_id: str,
) -> dict[str, Any]:
    """Rasterize, preprocess, OCR, crop low-conf lines, and detect illustrations for one page."""
    from folio.ingest.ocr import crop_box_slice

    page_num = p_idx + 1
    page_spec, zone_kind = root_spec.resolve_for_page(page_num, total_pages=total_pages)
    pil = render_pdf_page_pil(pdf, p_idx, dpi=ocr_cfg.dpi)
    gray = pil_to_cv_gray(pil)
    segments = preprocess_scan_page(gray, crop_spec=page_spec)

    seg_records: list[dict[str, Any]] = []
    page_seq = 1
    do_extract_images = bool(ocr_cfg.extract_images and page_spec.extract_images)

    for seg_idx, seg_img in enumerate(segments, start=1):
        seg_h, seg_w = seg_img.shape[:2]
        raw_boxes = engine.recognize(seg_img)
        if page_spec.vertical_text:
            post = postprocess_vertical_ocr_boxes(
                raw_boxes,
                furigana_width_ratio=ocr_cfg.furigana_width_ratio,
            )
            ordered_boxes = post.ordered_boxes
            med_w = post.median_width
            furi_cnt = len(post.stripped_furigana)
        else:
            ordered_boxes = sorted(raw_boxes, key=lambda b: (b.y0, b.x0))
            med_w = 0.0
            furi_cnt = 0

        illustrations = (
            detect_and_extract_scan_illustrations(
                seg_img,
                raw_boxes,
                assets_dir=assets_dir,
                page_num=page_num,
                segment_idx=seg_idx,
            )
            if do_extract_images
            else []
        )

        box_dicts: list[dict[str, Any]] = []
        for offset, box in enumerate(ordered_boxes):
            seq = page_seq + offset
            raw_id = f"{book_id}:p{page_num}:s{seg_idx}:{seq}"
            digest = hashlib.sha1(raw_id.encode()).hexdigest()[:6]
            block_id = f"ocr_p{page_num:04d}_s{seg_idx:02d}_{seq:04d}_{digest}"
            needs_fix = box.confidence < ocr_cfg.confidence_threshold
            if needs_fix:
                crop_box_slice(seg_img, box.bbox, crops_dir / f"{block_id}.png")
            box_dicts.append(
                {
                    "block_id": block_id,
                    "seq": seq,
                    "bbox": [round(float(v), 2) for v in box.bbox],
                    "text": box.text.strip(),
                    "confidence": round(float(box.confidence), 4),
                    "status": "needs_vlm_fix" if needs_fix else "ok",
                }
            )
        page_seq += len(box_dicts)
        seg_records.append(
            {
                "segment_idx": seg_idx,
                "width": int(seg_w),
                "height": int(seg_h),
                "median_width": round(float(med_w), 2),
                "furigana_stripped": furi_cnt,
                "boxes": box_dicts,
                "illustrations": illustrations,
            }
        )

    return {
        "page_idx": p_idx,
        "page_num": page_num,
        "kind": zone_kind,
        "vertical_text": bool(page_spec.vertical_text),
        "spec_hash": page_spec.fingerprint(),
        "dpi": int(ocr_cfg.dpi),
        "segments": seg_records,
    }


def _run_scan_page_worker(p_idx: int) -> dict[str, Any]:
    return _process_single_scan_page(
        _WORKER_STATE["pdf"],
        p_idx,
        total_pages=_WORKER_STATE["total_pages"],
        engine=_WORKER_STATE["engine"],
        root_spec=_WORKER_STATE["crop_spec"],
        ocr_cfg=_WORKER_STATE["ocr_cfg"],
        crops_dir=_WORKER_STATE["crops_dir"],
        assets_dir=_WORKER_STATE["assets_dir"],
        book_id=_WORKER_STATE["book_id"],
    )


def _load_ocr_jsonl(path: Path) -> dict[int, dict[str, Any]]:
    """Load completed per-page OCR records keyed by 1-based `page_num`."""
    records: dict[int, dict[str, Any]] = {}
    if not path.is_file():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            pnum = int(rec["page_num"])
            records[pnum] = rec
        except (ValueError, KeyError, TypeError):
            continue
    return records


def _persist_page_record_ocr_blocks(
    db: BookDB,
    *,
    book_id: str,
    page_record: dict[str, Any],
    model_used: str = "pp-ocrv6-medium",
    effort_used: str = "local",
) -> tuple[int, int]:
    """Persist one page record's `ocr_blocks` into SQLite and return `(total, needs_fix)`."""
    from folio.core.ir import OCRBlock

    page_num = int(page_record["page_num"])
    db.delete_ocr_blocks_for_pages(book_id, [page_num])
    blocks: list[OCRBlock] = []
    needs_fix = 0
    seq_cursor = 0
    for seg in page_record.get("segments", []):
        seg_idx = int(seg.get("segment_idx", 1))
        for b in seg.get("boxes", []):
            seq_cursor += 1
            seq = int(b.get("seq") or seq_cursor)
            bid = str(b.get("block_id") or "")
            if not bid:
                raw_id = f"{book_id}:p{page_num}:s{seg_idx}:{seq}"
                digest = hashlib.sha1(raw_id.encode()).hexdigest()[:6]
                bid = f"ocr_p{page_num:04d}_s{seg_idx:02d}_{seq:04d}_{digest}"
                b["block_id"] = bid
            status = str(b.get("status") or "ok")
            if status == "needs_vlm_fix":
                needs_fix += 1
            blocks.append(
                OCRBlock(
                    block_id=bid,
                    book_id=book_id,
                    page_num=page_num,
                    seq=seq,
                    bbox=[float(v) for v in (b.get("bbox") or [])],
                    raw_text=str(b.get("text") or ""),
                    confidence=float(b.get("confidence", 1.0)),
                    status=status,
                    model_used=model_used,
                    effort_used=effort_used,
                )
            )
    if blocks:
        db.upsert_ocr_blocks(blocks)
    return len(blocks), needs_fix


def reconstruct_book_from_ocr_jsonl(
    db: BookDB,
    book_id: str,
    ocr_jsonl_path: Path | str,
    *,
    skeleton_path: Path | str | None = None,
    default_vertical: bool = True,
) -> tuple[int, int, int, str]:
    """Re-run deterministic geometric reconstruction from `ocr_pages.jsonl` into `ir_nodes`."""
    book = db.get_book(book_id)
    if book is None:
        raise ValueError(f"Book not found: {book_id}")
    records_map = _load_ocr_jsonl(Path(ocr_jsonl_path))
    ordered_records = [records_map[k] for k in sorted(records_map)]
    skeleton, nodes = reconstruct_ocr_structure(
        ordered_records,
        book_id=book_id,
        book_title=book.title,
        default_vertical=default_vertical,
    )
    db.replace_ir_nodes(book_id, nodes)
    skel_target = Path(skeleton_path) if skeleton_path else (db.path.parent / "skeleton.json")
    skeleton.write_json(skel_target)
    return skeleton.total_sections, len(nodes), skeleton.total_images, str(skel_target)


def ingest_scan_pdf(
    pdf_path: Path | str,
    db: BookDB,
    *,
    ocr_engine: RapidOCRLiteEngine,
    crop_spec: CropSpec | None = None,
    config: FolioConfig | None = None,
    book_slug: str | None = None,
    crops_dir: Path | None = None,
    assets_dir: Path | None = None,
    page_indices: Sequence[int] | None = None,
    page_ranges: str | None = None,
    exclude_pages: str | None = None,
    replace_scope: bool = False,
    resume: bool | None = None,
    workers: int | None = None,
    reconstruct_structure: bool | None = None,
    extract_images: bool | None = None,
) -> ScanPDFIngestResult:
    """Rasterize scanned PDF, run zoned CV + multiprocess resumable OCR, and build BookIR."""
    src_path = Path(pdf_path).resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"PDF not found: {src_path}")

    ocr_cfg = (config.ocr if config is not None else ocr_engine.config).model_copy(deep=True)
    if workers is not None:
        ocr_cfg.workers = workers
    if resume is not None:
        ocr_cfg.resume = resume
    if reconstruct_structure is not None:
        ocr_cfg.reconstruct_structure = reconstruct_structure
    if extract_images is not None:
        ocr_cfg.extract_images = extract_images

    spec = crop_spec or CropSpec()

    slug = book_slug or slugify_title(src_path.stem)
    existing_book = db.get_book_by_slug(slug)
    book_id = (
        existing_book.book_id
        if existing_book is not None
        else hashlib.sha1(f"{slug}:{src_path.name}".encode()).hexdigest()[:16]
    )
    identifier = (
        existing_book.identifier
        if existing_book is not None and existing_book.identifier
        else f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, str(src_path))}"
    )
    bdir = db.path.parent
    resolved_crops_dir = crops_dir or (bdir / "vlm_crops")
    resolved_crops_dir.mkdir(parents=True, exist_ok=True)
    resolved_assets_dir = assets_dir or (bdir / "assets")
    resolved_assets_dir.mkdir(parents=True, exist_ok=True)
    ocr_jsonl_path = bdir / "ocr_pages.jsonl"

    meta = dict(existing_book.metadata) if existing_book is not None else {}
    meta["crop_spec"] = spec.model_dump()
    meta["dpi"] = ocr_cfg.dpi
    if page_ranges is not None or exclude_pages is not None:
        meta["page_scope"] = {
            "page_ranges": page_ranges or "",
            "exclude_pages": exclude_pages or "",
        }

    book = BookRecord(
        book_id=book_id,
        slug=slug,
        title=existing_book.title if existing_book is not None else src_path.stem,
        author=existing_book.author if existing_book is not None else "",
        language=existing_book.language if existing_book is not None else "zh",
        identifier=identifier,
        source_path=str(src_path),
        source_format="pdf_scan",
        cover_path=existing_book.cover_path if existing_book is not None else None,
        metadata=meta,
    )
    db.upsert_book(book)

    pdf = pdfium.PdfDocument(str(src_path))
    try:
        total_pages = len(pdf)
        targets = resolve_target_pages(
            total_pages,
            page_indices=page_indices,
            page_ranges=page_ranges,
            exclude_pages=exclude_pages,
        )
        if not targets:
            raise ValueError(
                "Target page selection resolved to 0 pages; refusing to run OCR or replace scope."
            )

        # Resume cache: load already-completed pages with matching per-page spec_hash & dpi
        existing_jsonl = _load_ocr_jsonl(ocr_jsonl_path) if ocr_cfg.resume else {}
        cached_records: dict[int, dict[str, Any]] = {}
        pending_indices: list[int] = []
        for p_idx in targets:
            page_num = p_idx + 1
            page_spec, _ = spec.resolve_for_page(page_num, total_pages=total_pages)
            expected_hash = page_spec.fingerprint()
            cached = existing_jsonl.get(page_num)
            if (
                ocr_cfg.resume
                and cached is not None
                and cached.get("spec_hash") == expected_hash
                and int(cached.get("dpi", -1)) == int(ocr_cfg.dpi)
            ):
                cached_records[page_num] = cached
            else:
                pending_indices.append(p_idx)

        pages_resumed = len(cached_records)
        new_records: dict[int, dict[str, Any]] = {}

        effective_workers, _ = RapidOCRLiteEngine.resolve_worker_threads(ocr_cfg)
        use_pool = (
            ocr_engine._backend is None
            and effective_workers > 1
            and len(pending_indices) > 1
        )

        if pending_indices:
            # Ensure any interrupted trailing line ends with newline before appending
            if ocr_jsonl_path.is_file() and ocr_jsonl_path.stat().st_size > 0:
                with ocr_jsonl_path.open("rb+") as rfh:
                    rfh.seek(-1, 2)
                    if rfh.read(1) != b"\n":
                        rfh.write(b"\n")

            if use_pool:
                # Pre-download weights once in the main process to avoid Windows spawn races
                ensure_ppocrv6_weights(
                    ocr_engine.weights,
                    transport=ocr_engine._transport,
                    require_cls=bool(ocr_cfg.use_cls),
                )
                pdf.close()
                pdf = None  # type: ignore[assignment]
                with (
                    ocr_jsonl_path.open("a", encoding="utf-8") as jfh,
                    ProcessPoolExecutor(
                        max_workers=effective_workers,
                        initializer=_init_scan_ocr_worker,
                        initargs=(
                            str(src_path),
                            ocr_cfg.model_dump(),
                            spec.model_dump(),
                            str(resolved_crops_dir),
                            str(resolved_assets_dir),
                            book_id,
                        ),
                    ) as pool,
                ):
                    futures = [pool.submit(_run_scan_page_worker, idx) for idx in pending_indices]
                    for fut in as_completed(futures):
                        rec = fut.result()
                        pnum = int(rec["page_num"])
                        new_records[pnum] = rec
                        _persist_page_record_ocr_blocks(db, book_id=book_id, page_record=rec)
                        jfh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        jfh.flush()
            else:
                with ocr_jsonl_path.open("a", encoding="utf-8") as jfh:
                    for p_idx in pending_indices:
                        rec = _process_single_scan_page(
                            pdf,
                            p_idx,
                            total_pages=total_pages,
                            engine=ocr_engine,
                            root_spec=spec,
                            ocr_cfg=ocr_cfg,
                            crops_dir=resolved_crops_dir,
                            assets_dir=resolved_assets_dir,
                            book_id=book_id,
                        )
                        pnum = int(rec["page_num"])
                        new_records[pnum] = rec
                        _persist_page_record_ocr_blocks(db, book_id=book_id, page_record=rec)
                        jfh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        jfh.flush()
    finally:
        if pdf is not None:
            pdf.close()

    # Combine cached + newly processed records for target pages, preserving order
    target_page_nums = {p_idx + 1 for p_idx in targets}
    page_records_for_targets: list[dict[str, Any]] = []
    for p_idx in targets:
        pnum = p_idx + 1
        rec = new_records.get(pnum) or cached_records.get(pnum)
        if rec is not None:
            page_records_for_targets.append(rec)

    # Prune out-of-scope pages when explicitly replacing anthology scope
    if replace_scope:
        existing_blocks = db.list_ocr_blocks(book_id)
        out_of_scope_pages = sorted(
            {b.page_num for b in existing_blocks if b.page_num not in target_page_nums}
        )
        if out_of_scope_pages:
            db.delete_ocr_blocks_for_pages(book_id, out_of_scope_pages)

    # Compact ocr_pages.jsonl to keep latest record per page_num cleanly sorted
    merged_jsonl = dict(existing_jsonl)
    if replace_scope:
        merged_jsonl = {k: v for k, v in merged_jsonl.items() if k in target_page_nums}
    merged_jsonl.update(new_records)
    if merged_jsonl:
        with ocr_jsonl_path.open("w", encoding="utf-8") as jfh:
            for pnum in sorted(merged_jsonl):
                jfh.write(json.dumps(merged_jsonl[pnum], ensure_ascii=False) + "\n")

    # Compute summary counters across target pages
    total_blocks = 0
    needs_fix_count = 0
    segments_processed = 0
    illustrations_extracted = 0
    for rec in page_records_for_targets:
        for seg in rec.get("segments", []):
            segments_processed += 1
            illustrations_extracted += len(seg.get("illustrations") or [])
            for b in seg.get("boxes", []):
                total_blocks += 1
                if b.get("status") == "needs_vlm_fix":
                    needs_fix_count += 1

    # Reconstruct structured IRNodes (or emit flat line nodes if reconstruct_structure=False)
    skeleton_path_str = ""
    chapters_count = 1
    is_partial_subset = (
        not replace_scope
        and (page_indices is not None or bool(page_ranges and page_ranges.strip()))
    )

    if ocr_cfg.reconstruct_structure:
        all_records_for_build = (
            [merged_jsonl[k] for k in sorted(merged_jsonl)]
            if not replace_scope and merged_jsonl
            else page_records_for_targets
        )
        skeleton, built_nodes = reconstruct_ocr_structure(
            all_records_for_build,
            book_id=book_id,
            book_title=book.title,
            default_vertical=spec.vertical_text,
        )
        skel_file = bdir / "skeleton.json"
        skeleton.write_json(skel_file)
        skeleton_path_str = str(skel_file)
        chapters_count = max(1, skeleton.total_sections)
        db.replace_ir_nodes(book_id, built_nodes)
        draft_nodes_count = len(built_nodes)
    else:
        draft_nodes: list[IRNode] = []
        node_seq = 0
        for rec in page_records_for_targets:
            page_num = int(rec["page_num"])
            for seg in rec.get("segments", []):
                seg_idx = int(seg.get("segment_idx", 1))
                for b in seg.get("boxes", []):
                    txt = str(b.get("text") or "").strip()
                    if not txt:
                        continue
                    node_seq += 1
                    bid = str(b.get("block_id") or "")
                    draft_nodes.append(
                        IRNode(
                            node_id=f"ch001_n{node_seq:04d}",
                            book_id=book_id,
                            chapter_idx=1,
                            chapter_id="ch001",
                            chapter_title=book.title,
                            seq=node_seq,
                            node_type="paragraph",
                            text=txt,
                            rich_data={
                                "page_num": page_num,
                                "segment_idx": seg_idx,
                                "ocr_block_id": bid,
                                "ocr_block_ids": [bid] if bid else [],
                                "bbox": b.get("bbox") or [],
                                "confidence": float(b.get("confidence", 1.0)),
                            },
                            source_file=f"page_{page_num:04d}_seg_{seg_idx:02d}",
                            status="ingested",
                            model_used="pp-ocrv6-medium",
                            effort_used="local",
                        )
                    )
                for ill in seg.get("illustrations") or []:
                    src_img = str(ill.get("image_src") or "")
                    if not src_img:
                        continue
                    node_seq += 1
                    draft_nodes.append(
                        IRNode(
                            node_id=f"ch001_n{node_seq:04d}",
                            book_id=book_id,
                            chapter_idx=1,
                            chapter_id="ch001",
                            chapter_title=book.title,
                            seq=node_seq,
                            node_type="image",
                            text=str(ill.get("caption") or ""),
                            rich_data={
                                "image_src": src_img,
                                "image_alt": str(ill.get("caption") or ""),
                                "page_num": page_num,
                                "segment_idx": seg_idx,
                                "bbox": ill.get("bbox") or [],
                            },
                            source_file=f"page_{page_num:04d}_seg_{seg_idx:02d}",
                            status="ingested",
                            model_used="pp-ocrv6-medium",
                            effort_used="local",
                        )
                    )
        if is_partial_subset:
            existing_kept = [
                n
                for n in db.list_ir_nodes(book_id, include_stripped=True)
                if n.rich_data.get("page_num") not in target_page_nums
            ]
            combined = existing_kept + draft_nodes
            combined.sort(
                key=lambda n: (
                    int(n.rich_data.get("page_num", 0)),
                    int(n.rich_data.get("segment_idx", 0)),
                    n.seq,
                )
            )
            renumbered = [
                n.model_copy(update={"node_id": f"ch001_n{idx:04d}", "seq": idx})
                for idx, n in enumerate(combined, start=1)
            ]
            db.replace_ir_nodes(book_id, renumbered)
            draft_nodes_count = len(draft_nodes)
        else:
            db.replace_ir_nodes(book_id, draft_nodes)
            draft_nodes_count = len(draft_nodes)

    return ScanPDFIngestResult(
        book=book,
        pages_processed=len(targets),
        pages_resumed=pages_resumed,
        segments_processed=segments_processed,
        total_ocr_blocks=total_blocks,
        needs_vlm_fix_count=needs_fix_count,
        draft_ir_nodes=draft_nodes_count,
        chapters=chapters_count,
        illustrations_extracted=illustrations_extracted,
        crops_dir=str(resolved_crops_dir),
        ocr_jsonl_path=str(ocr_jsonl_path),
        skeleton_path=skeleton_path_str,
    )
