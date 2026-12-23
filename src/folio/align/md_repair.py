"""Align an ordered scanned-PDF BookIR skeleton against a misordered Markdown translation.

Enables the high-frequency practical workflow:
  1. Reconstruct an ordered source skeleton from a scanned PDF (`skeleton.json` + `ir_nodes`).
  2. Deterministically align each section against an existing (potentially misordered) Chinese
     Markdown translation to produce `section_alignment.json` with safe sliding windows.
  3. Dispatch per-section repair batches (`fetch_repair_batch` / `commit_repair_batch`) so a
     subagent reorders/reuses existing translations and fills gaps under strict anchor closure.
  4. Persist audit snapshots under `<bdir>/repaired_sections/` and write `translated_text` into
     SQLite BookIR for direct EPUB 3 compilation.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from folio.core.db import BookDB
from folio.core.ir import IRNode
from folio.core.validators import GuardrailViolationError, validate_translation_batch

_HAN_DIGIT_RE = re.compile(r"[\u4e00-\u9fff0-9A-Za-z]")
_MD_HEADING_RE = re.compile(r"^\s*#{1,6}\s+")


class SectionAlignment(BaseModel):
    """Windowed alignment between one BookIR chapter/section and an existing Markdown file."""

    section_idx: int
    chapter_idx: int
    part: str = ""
    title_source: str = ""
    kind: str = "body"
    source_para_count: int = 0
    source_chars: int = 0
    md_start: int = 0
    md_end: int = 0
    win_start: int = 0
    win_end: int = 0
    anchor_score: float = 0.0
    md_first_sample: str = ""


class AlignmentPlan(BaseModel):
    """Full-book alignment manifest persisted to `<bdir>/section_alignment.json`."""

    md_source_path: str
    md_total_lines: int
    sections: list[SectionAlignment] = Field(default_factory=list)

    def write_json(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.model_dump(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return target

    @classmethod
    def from_json_file(cls, path: Path | str) -> AlignmentPlan:
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


def parse_markdown_lines(md_path: Path | str) -> list[str]:
    """Read non-empty content lines from a Markdown translation file."""
    src = Path(md_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Markdown translation file not found: {src}")
    lines: list[str] = []
    for raw in src.read_text(encoding="utf-8").splitlines():
        cleaned = _MD_HEADING_RE.sub("", raw).strip()
        if cleaned and not set(cleaned) <= {"-", "=", "*", "_", " "}:
            lines.append(cleaned)
    return lines


def _han_bag(text: str) -> set[str]:
    return set(_HAN_DIGIT_RE.findall(text))


def _window_overlap_score(src_sample: str, md_lines: list[str], start: int, span: int = 6) -> float:
    src_chars = _han_bag(src_sample)
    if not src_chars or not md_lines or start >= len(md_lines):
        return 0.0
    end = min(len(md_lines), start + max(1, span))
    cand_chars = _han_bag("".join(md_lines[start:end]))
    if not cand_chars:
        return 0.0
    win_score = len(src_chars & cand_chars) / max(len(src_chars), 1)
    # Strongly prefer anchors whose leading 1-2 lines actually open the section
    # rather than matching 4 lines early just because the chapter falls inside `span`.
    lead_end = min(len(md_lines), start + 2)
    lead_chars = _han_bag("".join(md_lines[start:lead_end]))
    lead_score = len(src_chars & lead_chars) / max(len(src_chars), 1) if lead_chars else 0.0
    return round(0.65 * lead_score + 0.35 * win_score, 4)


def prepare_md_alignment(
    db: BookDB,
    book_id: str,
    md_path: Path | str,
    *,
    output_path: Path | str | None = None,
    window_margin: int = 15,
) -> AlignmentPlan:
    """Compute monotonic section-to-Markdown alignment windows (`section_alignment.json`)."""
    book = db.get_book(book_id)
    if book is None:
        raise ValueError(f"Book not found: {book_id}")

    src_md = Path(md_path).resolve()
    md_lines = parse_markdown_lines(src_md)
    total_md = len(md_lines)

    active_nodes = [
        n
        for n in db.list_ir_nodes(book_id, include_stripped=False)
        if n.node_type
        in {"heading", "paragraph", "blockquote", "list_item", "footnote_def", "image"}
        and n.text.strip()
    ]
    by_ch: dict[int, list[IRNode]] = defaultdict(list)
    for n in active_nodes:
        by_ch[n.chapter_idx].append(n)

    ordered_chs = sorted(by_ch.keys())
    total_src_chars = sum(sum(len(n.text) for n in by_ch[c]) for c in ordered_chs)

    # First pass: proportional expected starts + local Kanji/Hanzi/title anchor refinement
    starts: list[int] = []
    scores: list[float] = []
    cum_chars = 0
    prev_start = 0

    for sec_i, ch_idx in enumerate(ordered_chs):
        ch_nodes = by_ch[ch_idx]
        ch_chars = sum(len(n.text) for n in ch_nodes)
        expected = (
            int(round((cum_chars / max(total_src_chars, 1)) * total_md))
            if total_md > 0
            else 0
        )
        sample_text = "".join(n.text for n in ch_nodes[:4])[:220]
        if total_md == 0:
            best_pos = 0
            best_score = 0.0
        else:
            if sec_i == 0:
                best_pos = 0
                best_score = _window_overlap_score(sample_text, md_lines, 0)
            else:
                radius = max(25, int(total_md * 0.08))
                lo = max(prev_start, expected - radius)
                hi = min(max(total_md - 1, 0), expected + radius)
                best_pos = min(max(expected, prev_start), max(total_md - 1, 0))
                best_score = -1.0
                for pos in range(lo, hi + 1):
                    sc = _window_overlap_score(sample_text, md_lines, pos)
                    # Gentle proximity preference so tie-breaks stay near proportional position
                    dist_penalty = abs(pos - expected) / max(radius * 4.0, 1.0) * 0.05
                    adj = sc - dist_penalty
                    if adj > best_score:
                        best_score = adj
                        best_pos = pos
                best_score = max(0.0, _window_overlap_score(sample_text, md_lines, best_pos))

            # Non-monotonic global fallback: if local window overlap is poor (< 0.35),
            # search the full Markdown file so genuinely reordered or missing-chapter
            # translations still align to their actual passage.
            if best_score < 0.35:
                global_pos = best_pos
                global_score = best_score
                for pos in range(0, total_md):
                    sc = _window_overlap_score(sample_text, md_lines, pos)
                    if sc > global_score:
                        global_score = sc
                        global_pos = pos
                if global_score >= 0.45 and global_score > best_score + 0.15:
                    best_pos = global_pos
                    best_score = global_score

        starts.append(best_pos)
        scores.append(best_score)
        if best_pos >= prev_start:
            prev_start = best_pos
        cum_chars += ch_chars

    sections: list[SectionAlignment] = []
    sorted_unique_starts = sorted(set(starts))
    for idx, ch_idx in enumerate(ordered_chs):
        ch_nodes = by_ch[ch_idx]
        first_node = ch_nodes[0]
        md_s = starts[idx]
        if idx + 1 < len(starts) and starts[idx + 1] > md_s:
            md_e = starts[idx + 1]
        else:
            # For non-monotonic reordered sections, end at next higher section anchor or EOF
            next_higher = next((s for s in sorted_unique_starts if s > md_s), total_md)
            md_e = next_higher
        if md_e < md_s:
            md_e = md_s
        win_s = max(0, md_s - window_margin)
        win_e = min(total_md, max(md_e, md_s + 1) + window_margin)
        sections.append(
            SectionAlignment(
                section_idx=idx + 1,
                chapter_idx=ch_idx,
                part=str(first_node.rich_data.get("part") or ""),
                title_source=first_node.chapter_title or first_node.text[:40],
                kind=str(first_node.rich_data.get("kind") or "body"),
                source_para_count=len(ch_nodes),
                source_chars=sum(len(n.text) for n in ch_nodes),
                md_start=md_s,
                md_end=md_e,
                win_start=win_s,
                win_end=win_e,
                anchor_score=scores[idx],
                md_first_sample=md_lines[md_s][:120] if 0 <= md_s < total_md else "",
            )
        )

    plan = AlignmentPlan(
        md_source_path=str(src_md),
        md_total_lines=total_md,
        sections=sections,
    )
    target_path = Path(output_path) if output_path else (db.path.parent / "section_alignment.json")
    plan.write_json(target_path)

    meta = dict(book.metadata)
    meta["md_alignment_path"] = str(target_path)
    meta["md_source_path"] = str(src_md)
    book.metadata = meta
    db.upsert_book(book)
    return plan


def fetch_repair_batch(
    db: BookDB,
    book_id: str,
    *,
    chapter_idx: int | None = None,
    include_translated: bool = False,
    offset: int = 0,
    batch_size: int = 80,
) -> dict[str, Any]:
    """Claim one section's ordered source nodes + candidate Markdown window for repair."""
    book = db.get_book(book_id)
    if book is None:
        raise ValueError(f"Book not found: {book_id}")

    align_path_str = book.metadata.get("md_alignment_path") or str(
        db.path.parent / "section_alignment.json"
    )
    align_path = Path(align_path_str)
    if not align_path.is_file():
        raise FileNotFoundError(
            f"section_alignment.json not found at {align_path}; run `folio align prepare` first."
        )
    plan = AlignmentPlan.from_json_file(align_path)
    md_lines = parse_markdown_lines(plan.md_source_path)

    translatable_types = {
        "heading",
        "paragraph",
        "blockquote",
        "list_item",
        "footnote_def",
        "image",
    }
    all_nodes = [
        n
        for n in db.list_ir_nodes(book_id, include_stripped=False, chapter_idx=chapter_idx)
        if n.node_type in translatable_types and n.text.strip()
    ]
    pending = (
        all_nodes if include_translated else [n for n in all_nodes if n.translated_text is None]
    )
    if not pending:
        return {
            "batch_id": "batch_repair_empty",
            "book_id": book_id,
            "task_type": "repair_translation",
            "slot": "translate",
            "total_available": 0,
            "anchor_map": {},
            "items": [],
            "md_window": [],
            "section_alignment": None,
        }

    target_ch = chapter_idx if chapter_idx is not None else pending[0].chapter_idx
    ch_nodes = [n for n in pending if n.chapter_idx == target_ch][offset : offset + batch_size]

    anchor_map: dict[str, str] = {}
    items: list[dict[str, Any]] = []
    for idx, node in enumerate(ch_nodes, start=1):
        anchor = f"P{idx:04d}"
        anchor_map[anchor] = node.node_id
        items.append(
            {
                "anchor": anchor,
                "node_id": node.node_id,
                "chapter_idx": node.chapter_idx,
                "node_type": node.node_type,
                "text": node.text,
            }
        )

    sec_align = next((s for s in plan.sections if s.chapter_idx == target_ch), None)
    md_window: list[dict[str, Any]] = []
    if sec_align is not None:
        for line_idx in range(sec_align.win_start, min(sec_align.win_end, len(md_lines))):
            md_window.append({"line_idx": line_idx, "text": md_lines[line_idx]})

    digest = hashlib.sha1(
        f"{book_id}:repair_translation:{target_ch}:{','.join(anchor_map.values())}".encode()
    ).hexdigest()[:12]
    return {
        "batch_id": f"batch_repair_translation_{digest}",
        "book_id": book_id,
        "task_type": "repair_translation",
        "slot": "translate",
        "chapter_idx": target_ch,
        "total_available": len(pending),
        "anchor_map": anchor_map,
        "items": items,
        "md_window": md_window,
        "section_alignment": sec_align.model_dump() if sec_align else None,
    }


def commit_repair_batch(
    db: BookDB,
    book_id: str,
    payload: dict[str, Any],
    *,
    model_used: str = "",
    effort_used: str = "",
    enforce_glossary: bool = True,
) -> dict[str, Any]:
    """Validate anchor closure for repaired translations, archive snapshot, and update BookIR."""
    raw_translations = payload.get("translations")
    anchor_map = payload.get("anchor_map")
    by_anchor = payload.get("translations_by_anchor")
    expected_ids = payload.get("expected_node_ids")

    if (
        raw_translations is None
        and isinstance(by_anchor, dict)
        and isinstance(anchor_map, dict)
    ):
        resolved: dict[str, str] = {}
        for anchor, text in by_anchor.items():
            if not isinstance(text, str):
                raise ValueError(f"Repaired text for anchor {anchor!r} must be a string")
            nid = anchor_map.get(anchor)
            resolved[str(nid) if nid is not None else f"__unknown_anchor__:{anchor}"] = text
        raw_translations = resolved
        if expected_ids is None:
            expected_ids = list(anchor_map.values())

    if (
        not isinstance(raw_translations, dict)
        or not isinstance(expected_ids, list)
        or not expected_ids
    ):
        raise ValueError(
            "repair_translation payload must contain 'anchor_map' + 'translations_by_anchor' "
            "(or 'translations' + 'expected_node_ids')"
        )

    input_nodes: list[IRNode] = []
    for nid in expected_ids:
        node = db.get_ir_node(str(nid))
        if node is None or node.book_id != book_id:
            raise ValueError(f"Unknown node_id in repair_translation batch: {nid}")
        input_nodes.append(node)

    locked_entities = db.list_entities(book_id, locked=True) if enforce_glossary else []
    report = validate_translation_batch(input_nodes, raw_translations, locked_entities)
    if not report.ok:
        raise GuardrailViolationError(
            "Repaired translation batch failed deterministic validation: "
            + "; ".join(i.message for i in report.errors),
            report=report,
        )

    db.update_node_translations(
        raw_translations,
        model_used=model_used,
        effort_used=effort_used,
    )

    # Archive per-chapter audit snapshot under `<bdir>/repaired_sections/`, merging prior batches
    ch_idx = input_nodes[0].chapter_idx
    snap_dir = db.path.parent / "repaired_sections"
    snap_dir.mkdir(parents=True, exist_ok=True)
    snap_file = snap_dir / f"ch_{ch_idx:03d}.json"
    merged_translations: dict[str, str] = {}
    if snap_file.is_file():
        try:
            prev_snap = json.loads(snap_file.read_text(encoding="utf-8"))
            if isinstance(prev_snap, dict) and isinstance(prev_snap.get("translations"), dict):
                merged_translations.update(
                    {str(k): str(v) for k, v in prev_snap["translations"].items()}
                )
        except (OSError, ValueError):
            pass
    merged_translations.update(raw_translations)
    snap_file.write_text(
        json.dumps(
            {
                "chapter_idx": ch_idx,
                "chapter_title": input_nodes[0].chapter_title,
                "model_used": model_used,
                "effort_used": effort_used,
                "translations": merged_translations,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "task_type": "repair_translation",
        "repaired_nodes": len(raw_translations),
        "snapshot_path": str(snap_file),
        "validation": report.model_dump(),
    }


def apply_repaired_sections_dir(
    db: BookDB,
    book_id: str,
    repaired_dir: Path | str,
    *,
    model_used: str = "md_repair",
    effort_used: str = "import",
) -> dict[str, Any]:
    """Import JSON snapshots in `repaired_sections/` directly into `ir_nodes.translated_text`."""
    rdir = Path(repaired_dir).resolve()
    if not rdir.is_dir():
        raise FileNotFoundError(f"Repaired sections directory not found: {rdir}")

    applied = 0
    files_loaded = 0
    for json_file in sorted(rdir.glob("*.json")):
        data = json.loads(json_file.read_text(encoding="utf-8"))
        translations = data.get("translations")
        if not isinstance(translations, dict) or not translations:
            continue
        valid_updates: dict[str, str] = {}
        for nid, txt in translations.items():
            node = db.get_ir_node(str(nid))
            if node is not None and node.book_id == book_id and isinstance(txt, str):
                valid_updates[str(nid)] = txt
        if valid_updates:
            db.update_node_translations(
                valid_updates,
                model_used=str(data.get("model_used") or model_used),
                effort_used=str(data.get("effort_used") or effort_used),
            )
            applied += len(valid_updates)
            files_loaded += 1

    return {"files_loaded": files_loaded, "applied_nodes": applied}
