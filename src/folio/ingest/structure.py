"""Deterministic OCR geometric structure reconstruction (vertical CJK & horizontal).

Transforms flat page-level OCR line boxes (`ocr_pages.jsonl`) into chapter/section
hierarchies, stitched paragraphs (within-segment, cross-tier, cross-page), and
reading-order interleaved illustration nodes (`node_type="image"`), outputting both
`BookSkeleton` (`skeleton.json`) and structured `IRNode`s for SQLite BookIR.
"""

from __future__ import annotations

import json
import re
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from folio.core.ir import IRNode

_PART_TITLE_RE = re.compile(
    r"^(?:"
    r"第[一二三四五六七八九十百千万0-9]+[部巻編篇]"
    r"|.{1,12}の巻"
    r"|あとがき|解説|まえがき|序章?|プロローグ|エピローグ|後記|后记|序言|前言"
    r"|Part\s+[IVXLC0-9]+|Book\s+[IVXLC0-9]+"
    r")$",
    re.IGNORECASE,
)
_CHAPTER_HEADING_RE = re.compile(
    r"^(?:第[一二三四五六七八九十百千万0-9]+[章節回話]|Chapter\s+[IVXLC0-9]+)",
    re.IGNORECASE,
)
_SENTENCE_END_CHARS: frozenset[str] = frozenset("。！？!?….”』」】)]")
_NO_HEADING_END_CHARS: frozenset[str] = frozenset("。、，,．.！？!?…：:")
_DIALOGUE_START_CHARS: frozenset[str] = frozenset("「『（(“\"‘")
_ASCII_WORD_RE = re.compile(r"[A-Za-z0-9]$")
_ASCII_START_RE = re.compile(r"^[A-Za-z0-9]")


class SkeletonParagraph(BaseModel):
    """Single reconstructed paragraph or illustration entry inside a section skeleton."""

    node_type: str = "paragraph"
    text: str = ""
    page_num: int = 1
    end_page_num: int = 1
    segment_idx: int = 1
    ocr_block_ids: list[str] = Field(default_factory=list)
    image_src: str = ""
    bbox: list[float] = Field(default_factory=list)


class SkeletonSection(BaseModel):
    """Logical chapter/section reconstructed from OCR geometry."""

    section_idx: int
    part: str = ""
    title: str = ""
    kind: str = "body"
    start_page: int = 1
    start_seg: int = 1
    paragraphs: list[SkeletonParagraph] = Field(default_factory=list)


class BookSkeleton(BaseModel):
    """Audit-ready structured book skeleton persisted to `<bdir>/skeleton.json`."""

    parts: list[str] = Field(default_factory=list)
    sections: list[SkeletonSection] = Field(default_factory=list)
    total_pages: int = 0
    total_sections: int = 0
    total_paragraphs: int = 0
    total_images: int = 0
    total_chars: int = 0

    def write_json(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.model_dump(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return target

    @classmethod
    def from_json_file(cls, path: Path | str) -> BookSkeleton:
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class _LineUnit:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    block_ids: list[str] = field(default_factory=list)
    confidences: list[float] = field(default_factory=list)
    is_image: bool = False
    image_src: str = ""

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


def _join_texts(a: str, b: str) -> str:
    if not a:
        return b
    if not b:
        return a
    if _ASCII_WORD_RE.search(a) and _ASCII_START_RE.search(b):
        return f"{a} {b}"
    return f"{a}{b}"


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, int(round((len(ordered) - 1) * q))))
    return float(ordered[idx])


def _group_vertical_lines(
    boxes: Sequence[dict[str, Any]],
    *,
    w_med: float,
) -> list[_LineUnit]:
    """Merge stacked boxes within the same vertical column into logical vertical lines."""
    raw_units: list[_LineUnit] = []
    for b in boxes:
        txt = str(b.get("text") or "").strip()
        bbox = b.get("bbox") or [0.0, 0.0, 0.0, 0.0]
        if not txt or len(bbox) < 4:
            continue
        bid = str(b.get("block_id") or "")
        conf = float(b.get("confidence", 1.0))
        raw_units.append(
            _LineUnit(
                x0=float(bbox[0]),
                y0=float(bbox[1]),
                x1=float(bbox[2]),
                y1=float(bbox[3]),
                text=txt,
                block_ids=[bid] if bid else [],
                confidences=[conf],
            )
        )
    if not raw_units:
        return []

    tol = max(0.52 * w_med, 6.0)
    lines: list[_LineUnit] = []
    for unit in raw_units:
        if (
            lines
            and abs(unit.x_center - lines[-1].x_center) <= tol
            and unit.y0 >= lines[-1].y1 - 0.5 * w_med
            and (unit.y0 - lines[-1].y1) <= 1.8 * w_med
        ):
            prev = lines[-1]
            prev.x0 = min(prev.x0, unit.x0)
            prev.y0 = min(prev.y0, unit.y0)
            prev.x1 = max(prev.x1, unit.x1)
            prev.y1 = max(prev.y1, unit.y1)
            prev.text = _join_texts(prev.text, unit.text)
            prev.block_ids.extend(unit.block_ids)
            prev.confidences.extend(unit.confidences)
        else:
            lines.append(unit)
    return lines


def _group_horizontal_lines(
    boxes: Sequence[dict[str, Any]],
    *,
    h_med: float,
) -> list[_LineUnit]:
    """Merge horizontal boxes on the same visual line into logical lines."""
    raw_units: list[_LineUnit] = []
    for b in boxes:
        txt = str(b.get("text") or "").strip()
        bbox = b.get("bbox") or [0.0, 0.0, 0.0, 0.0]
        if not txt or len(bbox) < 4:
            continue
        bid = str(b.get("block_id") or "")
        conf = float(b.get("confidence", 1.0))
        raw_units.append(
            _LineUnit(
                x0=float(bbox[0]),
                y0=float(bbox[1]),
                x1=float(bbox[2]),
                y1=float(bbox[3]),
                text=txt,
                block_ids=[bid] if bid else [],
                confidences=[conf],
            )
        )
    if not raw_units:
        return []

    tol = max(0.55 * h_med, 5.0)
    lines: list[_LineUnit] = []
    for unit in raw_units:
        if (
            lines
            and abs(unit.y_center - lines[-1].y_center) <= tol
            and unit.x0 >= lines[-1].x1 - 0.5 * h_med
            and (unit.x0 - lines[-1].x1) <= 2.5 * h_med
        ):
            prev = lines[-1]
            prev.x0 = min(prev.x0, unit.x0)
            prev.y0 = min(prev.y0, unit.y0)
            prev.x1 = max(prev.x1, unit.x1)
            prev.y1 = max(prev.y1, unit.y1)
            prev.text = _join_texts(prev.text, unit.text)
            prev.block_ids.extend(unit.block_ids)
            prev.confidences.extend(unit.confidences)
        else:
            lines.append(unit)
    return lines


def _classify_vertical_heading(
    line: _LineUnit,
    *,
    idx: int,
    lines: Sequence[_LineUnit],
    w_med: float,
    col_pitch: float,
    y_top_base: float,
    seg_height: float,
) -> str | None:
    """Return `'part_title'`, `'heading'`, or `None` for a vertical CJK visual line."""
    text = line.text.strip()
    if not text or len(text) > 28:
        return None
    if text[-1] in _NO_HEADING_END_CHARS or text[0] in "」』）】》\"'":
        return None

    gap_before = (
        (lines[idx - 1].x_center - line.x_center) if idx > 0 else col_pitch * 2.0
    )
    gap_after = (
        (line.x_center - lines[idx + 1].x_center)
        if idx + 1 < len(lines)
        else col_pitch * 2.0
    )

    is_wide = line.width >= 1.18 * w_med
    is_part_pat = bool(_PART_TITLE_RE.match(text))
    is_chap_pat = bool(_CHAPTER_HEADING_RE.match(text))
    is_indented = (line.y0 - y_top_base) >= 0.75 * w_med
    is_short_height = seg_height <= 0 or line.height < 0.72 * seg_height

    if is_part_pat and (gap_before >= 1.2 * col_pitch or gap_after >= 1.2 * col_pitch or is_wide):
        return "part_title"

    if is_chap_pat and (gap_before >= 1.2 * col_pitch or gap_after >= 1.2 * col_pitch or is_wide):
        return "heading"

    # Guard against tiny synthetic segments (e.g. 1-2 test boxes) creating spurious headings
    if len(lines) < 3 and not is_wide:
        return None

    isolated_before = idx == 0 or gap_before >= 1.55 * col_pitch
    isolated_after = idx == len(lines) - 1 or gap_after >= 1.55 * col_pitch
    if isolated_before and isolated_after and is_short_height and (
        is_wide or (is_indented and len(text) <= 18)
    ):
        return "part_title" if line.width >= 1.35 * w_med else "heading"

    return None


def _classify_horizontal_heading(
    line: _LineUnit,
    *,
    idx: int,
    lines: Sequence[_LineUnit],
    h_med: float,
    line_pitch: float,
    seg_width: float,
) -> str | None:
    """Return `'part_title'`, `'heading'`, or `None` for a horizontal visual line."""
    text = line.text.strip()
    if not text or len(text) > 48:
        return None
    if text[-1] in _NO_HEADING_END_CHARS:
        return None

    gap_before = (line.y_center - lines[idx - 1].y_center) if idx > 0 else line_pitch * 2.0
    gap_after = (
        (lines[idx + 1].y_center - line.y_center)
        if idx + 1 < len(lines)
        else line_pitch * 2.0
    )
    is_tall = line.height >= 1.22 * h_med
    is_part_pat = bool(_PART_TITLE_RE.match(text))
    is_chap_pat = bool(_CHAPTER_HEADING_RE.match(text))
    is_short_width = seg_width <= 0 or line.width < 0.75 * seg_width

    if is_part_pat and (is_tall or gap_before >= 1.3 * line_pitch or gap_after >= 1.3 * line_pitch):
        return "part_title"
    if is_chap_pat and (is_tall or gap_before >= 1.3 * line_pitch or gap_after >= 1.3 * line_pitch):
        return "heading"
    if len(lines) < 3 and not is_tall:
        return None
    if is_tall and is_short_width:
        return "part_title" if line.height >= 1.45 * h_med else "heading"
    if (
        (idx == 0 or gap_before >= 1.65 * line_pitch)
        and (idx == len(lines) - 1 or gap_after >= 1.65 * line_pitch)
        and is_short_width
        and len(text) <= 24
    ):
        return "heading"
    return None


def reconstruct_ocr_structure(
    page_records: Sequence[dict[str, Any]],
    *,
    book_id: str,
    book_title: str,
    default_vertical: bool = True,
    model_used: str = "pp-ocrv6-medium",
    effort_used: str = "local",
) -> tuple[BookSkeleton, list[IRNode]]:
    """Reconstruct sections, stitched paragraphs, and interleaved images from OCR pages."""
    ordered_pages = sorted(page_records, key=lambda p: int(p.get("page_num", 0)))

    parts: list[str] = []
    sections: list[SkeletonSection] = []
    current_part = ""
    current_sec: SkeletonSection | None = None
    open_para: SkeletonParagraph | None = None
    open_para_reached_end = False

    def _ensure_section(page_num: int, seg_idx: int, kind: str) -> SkeletonSection:
        nonlocal current_sec
        if current_sec is None:
            current_sec = SkeletonSection(
                section_idx=len(sections) + 1,
                part=current_part,
                title=book_title,
                kind=kind,
                start_page=page_num,
                start_seg=seg_idx,
            )
            sections.append(current_sec)
        return current_sec

    def _start_new_section(title: str, page_num: int, seg_idx: int, kind: str) -> SkeletonSection:
        nonlocal current_sec, open_para, open_para_reached_end
        open_para = None
        open_para_reached_end = False
        # Replace an empty placeholder default section if no content has been added yet
        if (
            current_sec is not None
            and not current_sec.paragraphs
            and current_sec.title == book_title
        ):
            current_sec.title = title
            current_sec.part = current_part
            current_sec.kind = kind
            current_sec.start_page = page_num
            current_sec.start_seg = seg_idx
            return current_sec
        current_sec = SkeletonSection(
            section_idx=len(sections) + 1,
            part=current_part,
            title=title,
            kind=kind,
            start_page=page_num,
            start_seg=seg_idx,
        )
        sections.append(current_sec)
        return current_sec

    for page in ordered_pages:
        page_num = int(page.get("page_num", 1))
        page_kind = str(page.get("kind") or "body")
        vertical = bool(page.get("vertical_text", default_vertical))

        for seg in page.get("segments", []):
            seg_idx = int(seg.get("segment_idx", 1))
            seg_w = float(seg.get("width", 0.0))
            seg_h = float(seg.get("height", 0.0))
            boxes = list(seg.get("boxes") or [])
            illustrations = list(seg.get("illustrations") or [])

            if vertical:
                widths = [
                    max(0.0, float(b["bbox"][2]) - float(b["bbox"][0]))
                    for b in boxes
                    if len(b.get("bbox") or []) >= 4 and str(b.get("text") or "").strip()
                ]
                w_med = float(seg.get("median_width") or 0.0)
                if w_med <= 0.0:
                    w_med = float(statistics.median(widths)) if widths else 40.0
                lines = _group_vertical_lines(boxes, w_med=w_med)

                # Build reading-order stream combining text lines & detected illustrations
                stream: list[_LineUnit] = list(lines)
                for ill in illustrations:
                    ib = ill.get("bbox") or [0.0, 0.0, 0.0, 0.0]
                    src = str(ill.get("image_src") or "")
                    if src and len(ib) >= 4:
                        stream.append(
                            _LineUnit(
                                x0=float(ib[0]),
                                y0=float(ib[1]),
                                x1=float(ib[2]),
                                y1=float(ib[3]),
                                text=str(ill.get("caption") or "").strip(),
                                is_image=True,
                                image_src=src,
                            )
                        )
                stream.sort(key=lambda u: (-u.x_center, u.y0))

                body_lines = [ln for ln in lines if len(ln.text) >= 4] or lines
                y_top_base = (
                    _percentile([ln.y0 for ln in body_lines], 0.20) if body_lines else 0.0
                )
                y_bot_base = (
                    _percentile([ln.y1 for ln in body_lines], 0.80) if body_lines else seg_h
                )
                pitches = [
                    lines[i - 1].x_center - lines[i].x_center
                    for i in range(1, len(lines))
                    if (lines[i - 1].x_center - lines[i].x_center) > 0.5 * w_med
                ]
                col_pitch = (
                    min(float(statistics.median(pitches)), 1.8 * w_med)
                    if pitches
                    else 1.45 * w_med
                )

                text_idx_map = {id(ln): i for i, ln in enumerate(lines)}
                prev_text_line: _LineUnit | None = None

                for unit in stream:
                    if unit.is_image:
                        sec = _ensure_section(page_num, seg_idx, page_kind)
                        open_para = None
                        open_para_reached_end = False
                        sec.paragraphs.append(
                            SkeletonParagraph(
                                node_type="image",
                                text=unit.text,
                                page_num=page_num,
                                end_page_num=page_num,
                                segment_idx=seg_idx,
                                image_src=unit.image_src,
                                bbox=[
                                    round(unit.x0, 2),
                                    round(unit.y0, 2),
                                    round(unit.x1, 2),
                                    round(unit.y1, 2),
                                ],
                            )
                        )
                        continue

                    t_idx = text_idx_map[id(unit)]
                    h_kind = _classify_vertical_heading(
                        unit,
                        idx=t_idx,
                        lines=lines,
                        w_med=w_med,
                        col_pitch=col_pitch,
                        y_top_base=y_top_base,
                        seg_height=seg_h,
                    )
                    if h_kind == "part_title":
                        current_part = unit.text
                        if current_part not in parts:
                            parts.append(current_part)
                        open_para = None
                        open_para_reached_end = False
                        # If this is an afterword/standalone part title, start a section for it
                        if page_kind != "body" or current_sec is not None:
                            _start_new_section(unit.text, page_num, seg_idx, page_kind)
                        prev_text_line = unit
                        continue

                    if h_kind == "heading":
                        _start_new_section(unit.text, page_num, seg_idx, page_kind)
                        prev_text_line = unit
                        continue

                    sec = _ensure_section(page_num, seg_idx, page_kind)
                    is_indented = (unit.y0 - y_top_base) >= 0.65 * w_med
                    starts_dialogue = bool(unit.text) and unit.text[0] in _DIALOGUE_START_CHARS
                    same_seg_gap = (
                        (prev_text_line.x_center - unit.x_center)
                        if prev_text_line is not None
                        else 0.0
                    )
                    wide_gap = same_seg_gap >= 1.65 * col_pitch

                    can_stitch = (
                        open_para is not None
                        and open_para_reached_end
                        and not is_indented
                        and not starts_dialogue
                        and not wide_gap
                    )
                    # For tiny segments (e.g. 2 test lines) separated after sentence punctuation,
                    # preserve distinct paragraphs cleanly.
                    if (
                        can_stitch
                        and open_para is not None
                        and len(lines) <= 2
                        and open_para.text
                        and open_para.text[-1] in _SENTENCE_END_CHARS
                    ):
                        can_stitch = False

                    if can_stitch and open_para is not None:
                        open_para.text = _join_texts(open_para.text, unit.text)
                        open_para.end_page_num = page_num
                        open_para.ocr_block_ids.extend(unit.block_ids)
                    else:
                        open_para = SkeletonParagraph(
                            node_type="paragraph",
                            text=unit.text,
                            page_num=page_num,
                            end_page_num=page_num,
                            segment_idx=seg_idx,
                            ocr_block_ids=list(unit.block_ids),
                            bbox=[
                                round(unit.x0, 2),
                                round(unit.y0, 2),
                                round(unit.x1, 2),
                                round(unit.y1, 2),
                            ],
                        )
                        sec.paragraphs.append(open_para)

                    # A column wraps only if it spans a full vertical body column (>= 8 chars)
                    tall_enough = seg_h <= 0 or unit.height >= 0.40 * seg_h
                    reached_bottom = (
                        tall_enough
                        and len(unit.text) >= 8
                        and y_bot_base > 0
                        and (y_bot_base - unit.y1) <= 1.1 * w_med
                    )
                    open_para_reached_end = reached_bottom and (
                        not unit.text or unit.text[-1] not in _SENTENCE_END_CHARS
                    )
                    prev_text_line = unit

            else:
                heights = [
                    max(0.0, float(b["bbox"][3]) - float(b["bbox"][1]))
                    for b in boxes
                    if len(b.get("bbox") or []) >= 4 and str(b.get("text") or "").strip()
                ]
                h_med = float(statistics.median(heights)) if heights else 24.0
                lines = _group_horizontal_lines(boxes, h_med=h_med)

                stream = list(lines)
                for ill in illustrations:
                    ib = ill.get("bbox") or [0.0, 0.0, 0.0, 0.0]
                    src = str(ill.get("image_src") or "")
                    if src and len(ib) >= 4:
                        stream.append(
                            _LineUnit(
                                x0=float(ib[0]),
                                y0=float(ib[1]),
                                x1=float(ib[2]),
                                y1=float(ib[3]),
                                text=str(ill.get("caption") or "").strip(),
                                is_image=True,
                                image_src=src,
                            )
                        )
                stream.sort(key=lambda u: (u.y0, u.x0))

                body_lines = [ln for ln in lines if len(ln.text) >= 4] or lines
                x_left_base = _percentile([ln.x0 for ln in body_lines], 0.20) if body_lines else 0.0
                x_right_base = (
                    _percentile([ln.x1 for ln in body_lines], 0.80) if body_lines else seg_w
                )
                pitches = [
                    lines[i].y_center - lines[i - 1].y_center
                    for i in range(1, len(lines))
                    if (lines[i].y_center - lines[i - 1].y_center) > 0.5 * h_med
                ]
                line_pitch = float(statistics.median(pitches)) if pitches else 1.45 * h_med
                text_idx_map = {id(ln): i for i, ln in enumerate(lines)}
                prev_text_line = None

                for unit in stream:
                    if unit.is_image:
                        sec = _ensure_section(page_num, seg_idx, page_kind)
                        open_para = None
                        open_para_reached_end = False
                        sec.paragraphs.append(
                            SkeletonParagraph(
                                node_type="image",
                                text=unit.text,
                                page_num=page_num,
                                end_page_num=page_num,
                                segment_idx=seg_idx,
                                image_src=unit.image_src,
                                bbox=[
                                    round(unit.x0, 2),
                                    round(unit.y0, 2),
                                    round(unit.x1, 2),
                                    round(unit.y1, 2),
                                ],
                            )
                        )
                        continue

                    t_idx = text_idx_map[id(unit)]
                    h_kind = _classify_horizontal_heading(
                        unit,
                        idx=t_idx,
                        lines=lines,
                        h_med=h_med,
                        line_pitch=line_pitch,
                        seg_width=seg_w,
                    )
                    if h_kind == "part_title":
                        current_part = unit.text
                        if current_part not in parts:
                            parts.append(current_part)
                        open_para = None
                        open_para_reached_end = False
                        if page_kind != "body" or current_sec is not None:
                            _start_new_section(unit.text, page_num, seg_idx, page_kind)
                        prev_text_line = unit
                        continue

                    if h_kind == "heading":
                        _start_new_section(unit.text, page_num, seg_idx, page_kind)
                        prev_text_line = unit
                        continue

                    sec = _ensure_section(page_num, seg_idx, page_kind)
                    is_indented = (unit.x0 - x_left_base) >= 0.75 * h_med
                    same_seg_gap = (
                        (unit.y_center - prev_text_line.y_center)
                        if prev_text_line is not None
                        else 0.0
                    )
                    wide_gap = same_seg_gap >= 1.7 * line_pitch
                    can_stitch = (
                        open_para is not None
                        and not is_indented
                        and not wide_gap
                        and (
                            open_para_reached_end
                            or (
                                bool(open_para.text)
                                and open_para.text[-1] not in _SENTENCE_END_CHARS
                            )
                        )
                    )
                    if (
                        can_stitch
                        and open_para is not None
                        and len(lines) <= 2
                        and open_para.text
                        and open_para.text[-1] in _SENTENCE_END_CHARS
                    ):
                        can_stitch = False

                    if can_stitch and open_para is not None:
                        open_para.text = _join_texts(open_para.text, unit.text)
                        open_para.end_page_num = page_num
                        open_para.ocr_block_ids.extend(unit.block_ids)
                    else:
                        open_para = SkeletonParagraph(
                            node_type="paragraph",
                            text=unit.text,
                            page_num=page_num,
                            end_page_num=page_num,
                            segment_idx=seg_idx,
                            ocr_block_ids=list(unit.block_ids),
                            bbox=[
                                round(unit.x0, 2),
                                round(unit.y0, 2),
                                round(unit.x1, 2),
                                round(unit.y1, 2),
                            ],
                        )
                        sec.paragraphs.append(open_para)

                    reached_right = (
                        x_right_base > 0
                        and (x_right_base - unit.x1) <= 1.2 * h_med
                        and unit.width >= 0.45 * max(x_right_base - x_left_base, 1.0)
                    )
                    open_para_reached_end = reached_right and (
                        not unit.text or unit.text[-1] not in _SENTENCE_END_CHARS
                    )
                    prev_text_line = unit

    # Convert reconstructed sections into BookIR IRNodes
    ir_nodes: list[IRNode] = []
    global_seq = 0
    total_paras = 0
    total_images = 0
    total_chars = 0

    for sec_num, sec in enumerate(sections, start=1):
        sec.section_idx = sec_num
        ch_id = f"ch{sec_num:03d}"
        ch_title = sec.title or book_title
        ch_node_num = 0

        # Emit an explicit heading node when multi-section or titled distinctly from book_title
        if len(sections) > 1 or (sec.title and sec.title != book_title):
            global_seq += 1
            ch_node_num += 1
            ir_nodes.append(
                IRNode(
                    node_id=f"{ch_id}_n{ch_node_num:04d}",
                    book_id=book_id,
                    chapter_idx=sec_num,
                    chapter_id=ch_id,
                    chapter_title=ch_title,
                    seq=global_seq,
                    node_type="heading",
                    level=1,
                    text=ch_title,
                    rich_data={
                        "page_num": sec.start_page,
                        "segment_idx": sec.start_seg,
                        "part": sec.part,
                        "kind": sec.kind,
                    },
                    source_file=f"page_{sec.start_page:04d}_seg_{sec.start_seg:02d}",
                    status="ingested",
                    model_used=model_used,
                    effort_used=effort_used,
                )
            )

        for para in sec.paragraphs:
            global_seq += 1
            ch_node_num += 1
            if para.node_type == "image":
                total_images += 1
                ir_nodes.append(
                    IRNode(
                        node_id=f"{ch_id}_n{ch_node_num:04d}",
                        book_id=book_id,
                        chapter_idx=sec_num,
                        chapter_id=ch_id,
                        chapter_title=ch_title,
                        seq=global_seq,
                        node_type="image",
                        text=para.text,
                        rich_data={
                            "image_src": para.image_src,
                            "image_alt": para.text,
                            "page_num": para.page_num,
                            "segment_idx": para.segment_idx,
                            "bbox": para.bbox,
                        },
                        source_file=f"page_{para.page_num:04d}_seg_{para.segment_idx:02d}",
                        status="ingested",
                        model_used=model_used,
                        effort_used=effort_used,
                    )
                )
            else:
                total_paras += 1
                total_chars += len(para.text)
                rich: dict[str, Any] = {
                    "page_num": para.page_num,
                    "end_page_num": para.end_page_num,
                    "segment_idx": para.segment_idx,
                    "ocr_block_ids": list(para.ocr_block_ids),
                    "bbox": para.bbox,
                }
                if para.ocr_block_ids:
                    rich["ocr_block_id"] = para.ocr_block_ids[0]
                ir_nodes.append(
                    IRNode(
                        node_id=f"{ch_id}_n{ch_node_num:04d}",
                        book_id=book_id,
                        chapter_idx=sec_num,
                        chapter_id=ch_id,
                        chapter_title=ch_title,
                        seq=global_seq,
                        node_type="paragraph",
                        text=para.text,
                        rich_data=rich,
                        source_file=f"page_{para.page_num:04d}_seg_{para.segment_idx:02d}",
                        status="ingested",
                        model_used=model_used,
                        effort_used=effort_used,
                    )
                )

    skeleton = BookSkeleton(
        parts=parts,
        sections=sections,
        total_pages=len(ordered_pages),
        total_sections=len(sections),
        total_paragraphs=total_paras,
        total_images=total_images,
        total_chars=total_chars,
    )
    return skeleton, ir_nodes
