"""Cleaning patch protocol (`clean_patch`) with mandatory zero-tampering Diff guardrail.

Identifies cross-page / cross-segment seams and suspected header/footer noise, then exposes
`fetch_clean_batch` / `commit_clean_batch` (also unified with `fetch_batch` / `commit_batch`).
Cleaning models emit ONLY structured patches (`MERGE` / `SPLIT` / `DROP_NOISE` / `LINK_FOOTNOTE`)
and never rewrite body text; every commit must pass `validators.validate_zero_tampering_diff`
before touching `ir_nodes`.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel

from folio.core.db import BookDB
from folio.core.ir import CleanPatch, IRNode, ValidationIssue, ValidationReport
from folio.core.validators import (
    GuardrailViolationError,
    apply_clean_patches,
    validate_zero_tampering_diff,
)

_SENTENCE_END_CHARS: frozenset[str] = frozenset("。！？!?….”』」】)]")
_NOISE_PAGE_RE = re.compile(
    r"^(?:[-—–·\s]*\d{1,5}[-—–·\s]*|第\s*\d{1,5}\s*页|p\.?\s*\d{1,5})$",
    re.I,
)
_FOOTNOTE_START_RE = re.compile(r"^\s*\[?\d{1,3}\]?\s*[.、)）:]\s*\S+")


class CleanCandidate(BaseModel):
    """Suspected seam, noise, or unlinked footnote candidate flagged for `clean_patch`."""

    kind: Literal["cross_page_seam", "cross_segment_seam", "suspected_noise", "suspected_footnote"]
    node_ids: list[str]
    reason: str


def detect_clean_candidates(nodes: Sequence[IRNode]) -> list[CleanCandidate]:
    """Identify cross-page/segment seams, suspected noise, and unlinked footnote candidates."""
    candidates: list[CleanCandidate] = []
    active = [n for n in nodes if not n.is_stripped and n.text.strip()]

    for idx, node in enumerate(active):
        text = node.text.strip()

        # 1. Suspected isolated page-number / short running-header noise
        if _NOISE_PAGE_RE.match(text):
            candidates.append(
                CleanCandidate(
                    kind="suspected_noise",
                    node_ids=[node.node_id],
                    reason=f"isolated_page_number_pattern:{text}",
                )
            )
        elif _FOOTNOTE_START_RE.match(text) and node.node_type != "footnote_def":
            candidates.append(
                CleanCandidate(
                    kind="suspected_footnote",
                    node_ids=[node.node_id],
                    reason="footnote_prefix_pattern",
                )
            )

        # 2. Cross-page / cross-segment broken paragraph seams
        if idx + 1 < len(active):
            nxt = active[idx + 1]
            if node.chapter_idx != nxt.chapter_idx:
                continue
            if node.node_type != "paragraph" or nxt.node_type != "paragraph":
                continue

            prev_page = node.rich_data.get("page_num")
            next_page = nxt.rich_data.get("page_num")
            prev_seg = node.rich_data.get("segment_idx")
            next_seg = nxt.rich_data.get("segment_idx")

            ends_cleanly = bool(text) and text[-1] in _SENTENCE_END_CHARS
            if not ends_cleanly:
                if prev_page is not None and next_page is not None and prev_page != next_page:
                    candidates.append(
                        CleanCandidate(
                            kind="cross_page_seam",
                            node_ids=[node.node_id, nxt.node_id],
                            reason=f"page_{prev_page}_to_{next_page}_incomplete_sentence",
                        )
                    )
                elif (
                    prev_seg is not None and next_seg is not None and prev_seg != next_seg
                ) or (node.source_file and nxt.source_file and node.source_file != nxt.source_file):
                    candidates.append(
                        CleanCandidate(
                            kind="cross_segment_seam",
                            node_ids=[node.node_id, nxt.node_id],
                            reason="cross_segment_incomplete_sentence",
                        )
                    )

    return candidates


def fetch_clean_batch(
    db: BookDB,
    book_id: str,
    *,
    batch_size: int = 30,
    chapter_idx: int | None = None,
    offset: int = 0,
) -> dict[str, Any]:
    """Claim a micro-batch of seams & suspected noise nodes for the `clean_patch` slot."""
    book = db.get_book(book_id)
    if book is None:
        raise ValueError(f"Book not found: {book_id}")

    active_nodes = [
        n
        for n in db.list_ir_nodes(book_id, include_stripped=False, chapter_idx=chapter_idx)
        if n.status != "cleaned" and n.text.strip()
    ]
    candidates = detect_clean_candidates(active_nodes)

    # Collect node IDs involved in candidates (plus immediate context neighbors), preserving order
    focus_ids: set[str] = set()
    for cand in candidates:
        focus_ids.update(cand.node_ids)

    focused = [n for n in active_nodes if n.node_id in focus_ids] if focus_ids else active_nodes

    slice_nodes = focused[offset : offset + batch_size]
    slice_id_set = {n.node_id for n in slice_nodes}
    slice_candidates = [
        c.model_dump() for c in candidates if any(nid in slice_id_set for nid in c.node_ids)
    ]

    items = [
        {
            "node_id": n.node_id,
            "chapter_idx": n.chapter_idx,
            "node_type": n.node_type,
            "source_file": n.source_file,
            "page_num": n.rich_data.get("page_num"),
            "segment_idx": n.rich_data.get("segment_idx"),
            "text": n.text,
        }
        for n in slice_nodes
    ]
    digest = hashlib.sha1(
        f"{book_id}:clean_patch:{','.join(i['node_id'] for i in items)}".encode()
    ).hexdigest()[:12]

    return {
        "batch_id": f"batch_clean_patch_{digest}",
        "book_id": book_id,
        "task_type": "clean_patch",
        "slot": "clean_patch",
        "total_available": len(focused),
        "candidates": slice_candidates,
        "items": items,
    }


def commit_clean_batch(
    db: BookDB,
    book_id: str,
    payload: dict[str, Any],
    *,
    model_used: str = "",
    effort_used: str = "",
) -> dict[str, Any]:
    """Validate and apply structured cleaning patches with mandatory zero-tampering Diff check.

    Rejects any payload that attempts to rewrite body text or fails character-level Diff
    before mutating `ir_nodes` in SQLite.
    """
    book = db.get_book(book_id)
    if book is None:
        raise ValueError(f"Book not found: {book_id}")

    raw_patches = payload.get("patches")
    if not isinstance(raw_patches, list):
        raise ValueError("clean_patch payload must contain a 'patches' list")

    # Reject illicit direct text rewrites if a caller/model tries to pass rewritten strings
    if "rewritten_texts" in payload or "texts" in payload:
        raise ValueError(
            "clean_patch protocol forbids rewriting body text; emit only structured patches."
        )

    patches = [CleanPatch.model_validate(p) for p in raw_patches]

    all_nodes = db.list_ir_nodes(book_id, include_stripped=True)
    active_nodes = [n for n in all_nodes if not n.is_stripped]
    stripped_nodes = [n for n in all_nodes if n.is_stripped]

    # Enforce deterministic DROP_NOISE eligibility: prevent models from silently deleting real body
    # paragraphs under the guise of DROP_NOISE while still allowing short headers/page numbers.
    suspected_noise_ids = {
        nid
        for cand in detect_clean_candidates(active_nodes)
        if cand.kind == "suspected_noise"
        for nid in cand.node_ids
    }
    active_by_id = {n.node_id: n for n in active_nodes}
    known_fn_targets = {
        str(n.rich_data.get("footnote_target_id") or n.source_anchor or n.node_id)
        for n in active_nodes
        if n.node_type == "footnote_def"
    }
    known_fn_targets.update(n.node_id for n in active_nodes if n.node_type == "footnote_def")

    drop_issues: list[ValidationIssue] = []
    for p in patches:
        if p.op == "DROP_NOISE":
            for nid in dict.fromkeys(p.node_ids):
                node = active_by_id.get(nid)
                if node is None:
                    raise ValueError(f"DROP_NOISE patch references unknown node_id: {nid}")
                txt = node.text.strip()
                is_short_header_or_noise = (
                    len(txt) <= 40
                    and node.node_type != "footnote_def"
                    and not any(ch in txt for ch in "。！？!?;；")
                    and len(txt.split()) <= 8
                )
                if nid not in suspected_noise_ids and not is_short_header_or_noise:
                    drop_issues.append(
                        ValidationIssue(
                            code="DROP_NOISE_BODY_REJECTED",
                            message=(
                                f"DROP_NOISE refused on body node {nid!r} (len={len(txt)}): "
                                "only short running headers or page-number noise may be dropped."
                            ),
                            location=nid,
                        )
                    )
        elif (
            p.op == "LINK_FOOTNOTE"
            and known_fn_targets
            and p.footnote_target_id not in known_fn_targets
        ):
                drop_issues.append(
                    ValidationIssue(
                        code="UNKNOWN_FOOTNOTE_TARGET",
                        message=(
                            f"LINK_FOOTNOTE target {p.footnote_target_id!r} does not match "
                            "any footnote_def node in this book."
                        ),
                        location=p.node_ids[0],
                    )
                )
    if drop_issues:
        rep = ValidationReport(ok=False, issues=drop_issues, stats={})
        raise GuardrailViolationError(
            "Cleaning patch rejected by DROP_NOISE/LINK_FOOTNOTE safety gate: "
            + "; ".join(i.message for i in drop_issues),
            report=rep,
        )

    # Collect unique indices of original nodes dropped by DROP_NOISE for order-exact Diff validation
    original_idx_by_id = {n.node_id: idx for idx, n in enumerate(active_nodes)}
    dropped_indices: list[int] = []
    seen_drop_idx: set[int] = set()
    for p in patches:
        if p.op == "DROP_NOISE":
            for nid in p.node_ids:
                idx = original_idx_by_id.get(nid)
                if idx is not None and idx not in seen_drop_idx:
                    seen_drop_idx.add(idx)
                    dropped_indices.append(idx)

    # Apply structured patches on a working copy
    patched_active, dropped_noise = apply_clean_patches(active_nodes, patches)

    # Mandatory deterministic zero-tampering character-level Diff gate
    diff_report = validate_zero_tampering_diff(
        [n.text for n in active_nodes],
        [n.text for n in patched_active],
        dropped_noise=dropped_noise,
        dropped_indices=dropped_indices if len(dropped_indices) == len(dropped_noise) else None,
    )
    if not diff_report.ok:
        raise GuardrailViolationError(
            "Cleaning patch failed zero-tampering character Diff: "
            + "; ".join(i.message for i in diff_report.errors),
            report=diff_report,
        )

    # Identify dropped nodes so they stay archived in `ir_nodes` with `is_stripped=True`
    dropped_ids: set[str] = set()
    drop_reasons: dict[str, str] = {}
    for p in patches:
        if p.op == "DROP_NOISE":
            for nid in p.node_ids:
                dropped_ids.add(nid)
                drop_reasons[nid] = p.reason or "clean_patch_drop_noise"

    affected_ids: set[str] = set()
    for p in patches:
        affected_ids.update(p.node_ids)
    reviewed_ids = {str(nid) for nid in (payload.get("reviewed_node_ids") or [])}
    affected_ids.update(reviewed_ids)

    newly_stripped: list[IRNode] = []
    for n in active_nodes:
        if n.node_id in dropped_ids:
            archived = n.model_copy(deep=True)
            archived.is_stripped = True
            archived.strip_reason = drop_reasons[n.node_id]
            archived.status = "stripped"
            archived.model_used = model_used
            archived.effort_used = effort_used
            newly_stripped.append(archived)

    # Re-sequence patched active nodes cleanly and stamp provenance on touched nodes
    final_active: list[IRNode] = []
    for seq_num, n in enumerate(patched_active, start=1):
        upd = n.model_copy(deep=True)
        upd.seq = seq_num
        base_id = re.sub(r"_b\d*$", "", upd.node_id)
        if upd.node_id in affected_ids or base_id in affected_ids:
            upd.status = "cleaned"
            upd.model_used = model_used
            upd.effort_used = effort_used
        final_active.append(upd)

    # Offset stripped node seqs after active nodes to keep monotonic ordering clean
    all_stripped = [*stripped_nodes, *newly_stripped]
    base_strip_seq = len(final_active)
    for idx, sn in enumerate(all_stripped, start=1):
        sn.seq = base_strip_seq + idx

    # Atomic single-transaction replace in SQLite BookIR
    db.replace_ir_nodes(book_id, [*final_active, *all_stripped])

    return {
        "task_type": "clean_patch",
        "patches_applied": len(patches),
        "dropped_noise_count": len(dropped_noise),
        "active_nodes_after": len(final_active),
        "validation": diff_report.model_dump(),
    }
