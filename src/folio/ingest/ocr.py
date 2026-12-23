"""Built-in local OCR wrapper (`RapidOCRLite` + Apache-2.0 PP-OCRv6 medium) & vertical geometry.

License red line (`AGENTS.md` §2):
  - Strictly loads ONLY Paddle official Apache-2.0 `PP-OCRv6 medium` ONNX weights from the
    OS user cache directory (`platformdirs.user_cache_dir("folio")/models/ppocrv6_medium`).
  - Explicitly forbids loading `RapidOCRLite`'s bundled `models/lite` (modified OpenRAIL-M).
"""

from __future__ import annotations

import hashlib
import os
import statistics
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from folio.core.config import OCRConfig, default_cache_dir
from folio.core.db import BookDB
from folio.core.ir import OCRBlock

OFFICIAL_PPOCRV6_MEDIUM_URLS: dict[str, str] = {
    "det.onnx": (
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/"
        "onnx/PP-OCRv6/det/PP-OCRv6_det_medium.onnx"
    ),
    "rec.onnx": (
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/"
        "onnx/PP-OCRv6/rec/PP-OCRv6_rec_medium.onnx"
    ),
    "cls.onnx": (
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/"
        "onnx/PP-OCRv4/cls/ch_ppocr_mobile_v2.0_cls_mobile.onnx"
    ),
    "keys.txt": (
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/"
        "paddle/PP-OCRv6/rec/PP-OCRv6_rec_medium/ppocrv6_dict.txt"
    ),
}

_FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "models/lite",
    "models\\lite",
    "openrail",
    "ppocr_lite",
    "ocr_lite",
)


class OCRWeightPolicyError(ValueError):
    """Raised when OCR weight configuration violates the Apache-2.0 PP-OCRv6 medium policy."""


class RawOCRBox(BaseModel):
    """Single OCR detection + recognition box in segment pixel coordinates."""

    bbox: tuple[float, float, float, float]  # (x0, y0, x1, y1)
    text: str
    confidence: float = Field(ge=0.0, le=1.0)

    @property
    def x0(self) -> float:
        return self.bbox[0]

    @property
    def y0(self) -> float:
        return self.bbox[1]

    @property
    def x1(self) -> float:
        return self.bbox[2]

    @property
    def y1(self) -> float:
        return self.bbox[3]

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def x_center(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def y_center(self) -> float:
        return (self.y0 + self.y1) / 2.0


class VerticalPostprocessResult(BaseModel):
    """Result of vertical furigana filtering + right-to-left column ordering."""

    ordered_boxes: list[RawOCRBox]
    stripped_furigana: list[RawOCRBox]
    median_width: float
    column_count: int


class PPOCRv6WeightsSpec(BaseModel):
    """Validated file locations and license metadata for official Apache-2.0 PP-OCRv6 medium."""

    weights_dir: Path
    det_path: Path
    rec_path: Path
    cls_path: Path
    keys_path: Path
    model_family: str = "PP-OCRv6-medium"
    license_id: str = "Apache-2.0"

    @classmethod
    def from_config(cls, config: OCRConfig | None = None) -> PPOCRv6WeightsSpec:
        cfg = config or OCRConfig()
        base = (
            Path(cfg.weights_dir)
            if cfg.weights_dir
            else default_cache_dir() / "models" / "ppocrv6_medium"
        )
        return cls(
            weights_dir=base,
            det_path=base / "det.onnx",
            rec_path=base / "rec.onnx",
            cls_path=base / "cls.onnx",
            keys_path=base / "keys.txt",
            model_family=cfg.model_family,
            license_id=cfg.expected_license,
        )


def validate_ocr_weights_config(spec: PPOCRv6WeightsSpec) -> None:
    """Enforce Apache-2.0 PP-OCRv6 medium policy at startup; forbid `models/lite`."""
    if spec.license_id.strip().lower() != "apache-2.0":
        raise OCRWeightPolicyError(
            f"OCR weights license must be 'Apache-2.0', got {spec.license_id!r}"
        )
    if "pp-ocrv6" not in spec.model_family.lower() or "medium" not in spec.model_family.lower():
        raise OCRWeightPolicyError(
            f"OCR model family must be official 'PP-OCRv6-medium', got {spec.model_family!r}"
        )

    for label, path in (
        ("weights_dir", spec.weights_dir),
        ("det_path", spec.det_path),
        ("rec_path", spec.rec_path),
        ("cls_path", spec.cls_path),
        ("keys_path", spec.keys_path),
    ):
        candidates = [str(path)]
        try:
            resolved = str(path.resolve())
            if resolved not in candidates:
                candidates.append(resolved)
        except OSError:
            pass
        for cand in candidates:
            norm = cand.replace("\\", "/").lower()
            for bad in _FORBIDDEN_PATH_TOKENS:
                bad_norm = bad.replace("\\", "/")
                if bad_norm in norm:
                    raise OCRWeightPolicyError(
                        f"Forbidden OCR weight path ({label}={cand}): "
                        "RapidOCRLite bundled `models/lite` (OpenRAIL-M) is strictly prohibited."
                    )


def ensure_ppocrv6_weights(
    spec: PPOCRv6WeightsSpec,
    *,
    urls: dict[str, str] | None = None,
    expected_sha256: dict[str, str] | None = None,
    transport: httpx.BaseTransport | None = None,
    timeout_sec: float = 300.0,
    require_cls: bool = True,
) -> PPOCRv6WeightsSpec:
    """Validate weight policy and download missing Apache-2.0 PP-OCRv6 medium files on demand."""
    validate_ocr_weights_config(spec)
    spec.weights_dir.mkdir(parents=True, exist_ok=True)
    source_urls = urls or OFFICIAL_PPOCRV6_MEDIUM_URLS

    targets = [
        ("det.onnx", spec.det_path),
        ("rec.onnx", spec.rec_path),
        ("keys.txt", spec.keys_path),
    ]
    if require_cls:
        targets.insert(2, ("cls.onnx", spec.cls_path))
    missing = [(name, path) for name, path in targets if not path.is_file()]
    if not missing:
        return spec

    with httpx.Client(
        timeout=timeout_sec,
        transport=transport,
        follow_redirects=True,
    ) as client:
        for name, target_path in missing:
            url = source_urls.get(name)
            if not url:
                raise OCRWeightPolicyError(f"No download URL configured for weight file {name!r}")
            tmp_path = target_path.with_name(f"{target_path.name}.{os.getpid()}.part")
            hasher = hashlib.sha256()
            written = 0
            try:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    with tmp_path.open("wb") as fh:
                        for chunk in resp.iter_bytes():
                            if chunk:
                                fh.write(chunk)
                                hasher.update(chunk)
                                written += len(chunk)
                if written == 0:
                    raise OCRWeightPolicyError(f"Downloaded weight file {name!r} is empty")
                if expected_sha256 and name in expected_sha256:
                    actual_hex = hasher.hexdigest().lower()
                    want_hex = expected_sha256[name].strip().lower()
                    if actual_hex != want_hex:
                        raise OCRWeightPolicyError(
                            f"SHA-256 mismatch for {name!r}: expected {want_hex}, got {actual_hex}"
                        )
                tmp_path.replace(target_path)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise

    return spec


def _normalize_rapidocr_output(raw_result: Any) -> list[RawOCRBox]:
    """Normalize RapidOCR v3 `RapidOCROutput` or legacy tuple/list outputs into `RawOCRBox`es."""
    boxes: list[RawOCRBox] = []
    if raw_result is None:
        return boxes

    # RapidOCR >= 3.x returns a `RapidOCROutput` dataclass with `.boxes`, `.txts`, `.scores`
    if (
        hasattr(raw_result, "boxes")
        and hasattr(raw_result, "txts")
        and hasattr(raw_result, "scores")
    ):
        raw_boxes = raw_result.boxes
        txts = raw_result.txts
        scores = raw_result.scores
        if raw_boxes is None or txts is None or scores is None:
            return boxes
        for quad, text, score in zip(raw_boxes, txts, scores, strict=False):
            xs = [float(pt[0]) for pt in quad]
            ys = [float(pt[1]) for pt in quad]
            boxes.append(
                RawOCRBox(
                    bbox=(min(xs), min(ys), max(xs), max(ys)),
                    text=str(text),
                    confidence=max(0.0, min(1.0, float(score))),
                )
            )
        return boxes

    if not raw_result:
        return boxes
    # Legacy RapidOCR returns (result_list, elapse) or list of [quad, text, score]
    items = raw_result[0] if isinstance(raw_result, tuple) else raw_result
    if not items:
        return boxes
    for item in items:
        if isinstance(item, RawOCRBox):
            boxes.append(item)
            continue
        if isinstance(item, (list, tuple)) and len(item) >= 3:
            quad, text, score = item[0], str(item[1]), float(item[2])
            xs = [float(pt[0]) for pt in quad]
            ys = [float(pt[1]) for pt in quad]
            boxes.append(
                RawOCRBox(
                    bbox=(min(xs), min(ys), max(xs), max(ys)),
                    text=text,
                    confidence=max(0.0, min(1.0, score)),
                )
            )
    return boxes


class RapidOCRLiteEngine:
    """License-guarded OCR wrapper loading official Apache-2.0 PP-OCRv6 medium ONNX weights."""

    def __init__(
        self,
        *,
        config: OCRConfig | None = None,
        weights_spec: PPOCRv6WeightsSpec | None = None,
        backend: Callable[[np.ndarray], list[RawOCRBox]] | None = None,
        auto_download: bool = False,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.config = config or OCRConfig()
        self.weights = weights_spec or PPOCRv6WeightsSpec.from_config(self.config)
        # Always enforce Apache-2.0 PP-OCRv6 medium policy on initialization
        validate_ocr_weights_config(self.weights)
        self._backend = backend
        self._runtime: Any = None
        self._transport = transport
        if auto_download and backend is None:
            ensure_ppocrv6_weights(
                self.weights,
                transport=transport,
                require_cls=bool(self.config.use_cls),
            )

    @staticmethod
    def resolve_worker_threads(config: OCRConfig) -> tuple[int, int]:
        """Compute `(workers, intra_op_num_threads)` preventing CPU oversubscription."""
        cpu_count = os.cpu_count() or 2
        workers = (
            config.workers
            if config.workers > 0
            else min(4, max(1, cpu_count // 2))
        )
        intra_threads = (
            config.intra_op_num_threads
            if config.intra_op_num_threads > 0
            else max(1, cpu_count // max(workers, 1))
        )
        return workers, intra_threads

    def build_rapidocr_params(self) -> dict[str, Any]:
        """Build performance-tuned ONNX Runtime parameters for RapidOCR v3."""
        from rapidocr import (  # type: ignore[import-not-found]
            EngineType,
            ModelType,
            OCRVersion,
        )

        _, intra_threads = self.resolve_worker_threads(self.config)
        use_cls = bool(self.config.use_cls)
        params: dict[str, Any] = {
            "Global.text_score": 0.0,
            "Global.use_cls": use_cls,
            "EngineConfig.onnxruntime.enable_cpu_mem_arena": bool(
                self.config.enable_cpu_mem_arena
            ),
            "EngineConfig.onnxruntime.intra_op_num_threads": intra_threads,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            "Det.engine_type": EngineType.ONNXRUNTIME,
            "Det.ocr_version": OCRVersion.PPOCRV6,
            "Det.model_type": ModelType.MEDIUM,
            "Det.model_path": str(self.weights.det_path),
            "Rec.engine_type": EngineType.ONNXRUNTIME,
            "Rec.ocr_version": OCRVersion.PPOCRV6,
            "Rec.model_type": ModelType.MEDIUM,
            "Rec.model_path": str(self.weights.rec_path),
            "Rec.rec_keys_path": str(self.weights.keys_path),
        }
        if use_cls:
            params["Cls.engine_type"] = EngineType.ONNXRUNTIME
            params["Cls.model_path"] = str(self.weights.cls_path)
        return params

    def _load_runtime(self) -> Any:
        if self._runtime is not None:
            return self._runtime
        validate_ocr_weights_config(self.weights)
        ensure_ppocrv6_weights(
            self.weights,
            transport=self._transport,
            require_cls=bool(self.config.use_cls),
        )

        # Try RapidOCRLite first only when all explicit PP-OCRv6 medium paths exist (including
        # cls.onnx when cls is enabled); otherwise prefer RapidOCR v3 with explicit PP-OCRv6
        # medium params so bundled `models/lite` can NEVER be loaded as a fallback.
        try:
            from rapidocr_lite import RapidOCRLite  # type: ignore[import-not-found]

            lite_kwargs: dict[str, Any] = {
                "det_model_path": str(self.weights.det_path),
                "rec_model_path": str(self.weights.rec_path),
                "rec_keys_path": str(self.weights.keys_path),
            }
            if self.config.use_cls and self.weights.cls_path.is_file():
                lite_kwargs["cls_model_path"] = str(self.weights.cls_path)
            else:
                lite_kwargs["use_cls"] = False
            self._runtime = RapidOCRLite(**lite_kwargs)
            return self._runtime
        except (ImportError, TypeError):
            pass

        try:
            from rapidocr import RapidOCR  # type: ignore[import-not-found]

            self._runtime = RapidOCR(params=self.build_rapidocr_params())
            return self._runtime
        except ImportError as exc:
            raise RuntimeError(
                "Neither `rapidocr_lite` nor `rapidocr` runtime is installed. "
                "Install RapidOCRLite/RapidOCR (with explicit PP-OCRv6 medium weights) "
                "or inject a `backend` callable."
            ) from exc

    def recognize(self, image: np.ndarray) -> list[RawOCRBox]:
        """Run OCR on a preprocessed numpy image and return raw OCR boxes."""
        if self._backend is not None:
            return list(self._backend(image))
        runtime = self._load_runtime()
        return _normalize_rapidocr_output(runtime(image))


def postprocess_vertical_ocr_boxes(
    boxes: Sequence[RawOCRBox],
    *,
    furigana_width_ratio: float = 0.55,
    column_tol_ratio: float = 0.55,
) -> VerticalPostprocessResult:
    """Apply vertical CJK geometry post-processing:

    1. Compute median box width `W_med`.
    2. Strip ruby/furigana boxes whose width `< furigana_width_ratio * W_med` AND that sit
       immediately to the right of a vertically overlapping body column box.
    3. Cluster remaining body boxes by `x_center` from right to left, sorting boxes inside
       each column by `y_top` from top to bottom.
    """
    valid = [b for b in boxes if b.text.strip() and b.width > 0 and b.height > 0]
    if not valid:
        return VerticalPostprocessResult(
            ordered_boxes=[],
            stripped_furigana=[],
            median_width=0.0,
            column_count=0,
        )

    sorted_widths = sorted(b.width for b in valid)
    raw_med = float(statistics.median(sorted_widths))
    if len(sorted_widths) >= 3:
        upper_med = float(statistics.median(sorted_widths[len(sorted_widths) // 2 :]))
        # Guard against dense furigana outnumbering body boxes and collapsing W_med
        w_med = upper_med if raw_med < furigana_width_ratio * upper_med else raw_med
    else:
        w_med = raw_med
    furi_max_w = furigana_width_ratio * w_med

    wide_boxes = [b for b in valid if b.width >= furi_max_w]

    body_boxes: list[RawOCRBox] = []
    furigana_boxes: list[RawOCRBox] = []

    for box in valid:
        is_narrow = box.width < furi_max_w
        if is_narrow and wide_boxes:
            # Protect narrow body glyphs (e.g. punctuation or thin CJK strokes) that already align
            # directly inside an established body column.
            aligned_with_body_col = any(
                abs(box.x_center - other.x_center) <= 0.30 * w_med for other in wide_boxes
            )
            if aligned_with_body_col:
                body_boxes.append(box)
                continue
            attached_right = False
            for host in wide_boxes:
                # Require vertical overlap with host body box
                y_overlap = min(box.y1, host.y1) - max(box.y0, host.y0)
                if y_overlap <= 0:
                    continue
                # Immediately to the right of host body column (allowing DBNet unclip overlap)
                gap = box.x0 - host.x1
                if box.x_center > host.x_center and (-0.45 * w_med <= gap <= 0.45 * w_med):
                    attached_right = True
                    break
            if attached_right:
                furigana_boxes.append(box)
                continue
        body_boxes.append(box)

    if not body_boxes:
        return VerticalPostprocessResult(
            ordered_boxes=[],
            stripped_furigana=furigana_boxes,
            median_width=round(w_med, 2),
            column_count=0,
        )

    # Cluster body boxes into vertical columns from right to left by `x_center`
    col_tol = max(column_tol_ratio * w_med, 4.0)
    sorted_rtl = sorted(body_boxes, key=lambda b: (-b.x_center, b.y0))

    columns: list[list[RawOCRBox]] = []
    col_centers: list[float] = []

    for box in sorted_rtl:
        placed = False
        best_idx = -1
        best_dist = 1e9
        for idx, mean_x in enumerate(col_centers):
            dist = abs(box.x_center - mean_x)
            if dist <= col_tol and dist < best_dist:
                best_dist = dist
                best_idx = idx
                placed = True
        if placed:
            columns[best_idx].append(box)
            col_centers[best_idx] = statistics.mean(b.x_center for b in columns[best_idx])
        else:
            columns.append([box])
            col_centers.append(box.x_center)

    # Sort columns strictly right-to-left, and boxes within each column top-to-bottom (`y0`)
    indexed_cols = sorted(
        zip(col_centers, columns, strict=True),
        key=lambda pair: -pair[0],
    )
    ordered: list[RawOCRBox] = []
    for _, col_boxes in indexed_cols:
        col_boxes.sort(key=lambda b: (b.y0, -b.x_center))
        ordered.extend(col_boxes)

    return VerticalPostprocessResult(
        ordered_boxes=ordered,
        stripped_furigana=furigana_boxes,
        median_width=round(w_med, 2),
        column_count=len(indexed_cols),
    )


def crop_box_slice(
    image: np.ndarray,
    bbox: tuple[float, float, float, float],
    output_path: Path,
    *,
    pad_px: int = 4,
) -> Path:
    """Crop a single low-confidence line from `image` and save as PNG for `ocr_fallback`."""
    h, w = image.shape[:2]
    x0 = max(0, int(bbox[0]) - pad_px)
    y0 = max(0, int(bbox[1]) - pad_px)
    x1 = min(w, int(bbox[2]) + pad_px)
    y1 = min(h, int(bbox[3]) + pad_px)
    if x1 <= x0:
        x1 = min(w, x0 + 1)
    if y1 <= y0:
        y1 = min(h, y0 + 1)

    crop = image[y0:y1, x0:x1]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if crop.ndim == 2:
        pil = Image.fromarray(crop, mode="L")
    else:
        # OpenCV arrays are BGR; convert to RGB for Pillow
        pil = Image.fromarray(crop[:, :, ::-1], mode="RGB")
    pil.save(output_path)
    return output_path


def persist_ocr_segment_blocks(
    db: BookDB,
    *,
    book_id: str,
    page_num: int,
    segment_idx: int,
    source_image: np.ndarray,
    ordered_boxes: Sequence[RawOCRBox],
    crops_dir: Path,
    confidence_threshold: float = 0.78,
    seq_start: int = 1,
    model_used: str = "pp-ocrv6-medium",
    effort_used: str = "local",
) -> tuple[list[OCRBlock], dict[str, Path]]:
    """Persist ordered OCR boxes into `ocr_blocks`, cropping low-confidence lines for VLM review."""
    blocks: list[OCRBlock] = []
    crop_paths: dict[str, Path] = {}

    for offset, box in enumerate(ordered_boxes):
        seq = seq_start + offset
        raw_id = f"{book_id}:p{page_num}:s{segment_idx}:{seq}"
        digest = hashlib.sha1(raw_id.encode()).hexdigest()[:6]
        block_id = f"ocr_p{page_num:04d}_s{segment_idx:02d}_{seq:04d}_{digest}"
        needs_fix = box.confidence < confidence_threshold
        status = "needs_vlm_fix" if needs_fix else "ok"

        if needs_fix:
            crop_file = crops_dir / f"{block_id}.png"
            crop_box_slice(source_image, box.bbox, crop_file)
            crop_paths[block_id] = crop_file

        blocks.append(
            OCRBlock(
                block_id=block_id,
                book_id=book_id,
                page_num=page_num,
                seq=seq,
                bbox=[round(v, 2) for v in box.bbox],
                raw_text=box.text.strip(),
                confidence=round(box.confidence, 4),
                status=status,
                model_used=model_used,
                effort_used=effort_used,
            )
        )

    db.upsert_ocr_blocks(blocks)
    return blocks, crop_paths


def fetch_ocr_fallback_queue(
    db: BookDB,
    book_id: str,
    *,
    crops_dir: Path | None = None,
    batch_size: int = 20,
) -> dict[str, Any]:
    """Claim low-confidence `needs_vlm_fix` OCR blocks for the `ocr_fallback` VLM slot."""
    flagged = [b for b in db.list_ocr_blocks(book_id) if b.status == "needs_vlm_fix"]
    slice_blocks = flagged[:batch_size]
    items = []
    for blk in slice_blocks:
        crop_path = str(crops_dir / f"{blk.block_id}.png") if crops_dir is not None else ""
        items.append(
            {
                "block_id": blk.block_id,
                "page_num": blk.page_num,
                "seq": blk.seq,
                "bbox": blk.bbox,
                "raw_text": blk.raw_text,
                "confidence": blk.confidence,
                "crop_image_path": crop_path,
            }
        )
    return {
        "book_id": book_id,
        "task_type": "ocr_fallback",
        "slot": "ocr_fallback",
        "total_available": len(flagged),
        "items": items,
    }
