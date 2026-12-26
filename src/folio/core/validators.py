"""Deterministic guardrails and EPUB 3 structural/DOM validators for folio."""

from __future__ import annotations

import posixpath
import re
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urldefrag

from lxml import etree

from folio.core.ir import (
    CleanPatch,
    EntityRecord,
    IRNode,
    ValidationIssue,
    ValidationReport,
)

XHTML_NS = "http://www.w3.org/1999/xhtml"
EPUB_NS = "http://www.idpf.org/2007/ops"
OPF_NS = "http://www.idpf.org/2007/opf"
CONTAINER_NS = "urn:oasis:names:tc:opendocument:xmlns:container"

EPUB_TYPE_ATTR = f"{{{EPUB_NS}}}type"

FONT_EXTENSIONS: frozenset[str] = frozenset({".ttf", ".otf", ".woff", ".woff2", ".eot"})

TOC_TITLE_RE = re.compile(
    r"^(?:总\s*目\s*录|目\s*录|目\s*次|table\s+of\s+contents|contents|sommaire|inhalt|índice)$",
    re.IGNORECASE,
)

# Matches print-book TOC lines like "第一章 序言 .......... 12" or "Chapter 1 ...... 5"
DOT_LEADER_LINE_RE = re.compile(
    r"^(.+?)\s*(?:[\.·…•_]{3,}|(?:\.\s){3,}|[—\-]{3,})\s*([ivxlcdm]+|\d{1,5})\s*$",
    re.IGNORECASE,
)

# Matches lines with wide ideographic/tab gap + trailing page number: "15　跨撒哈拉商路的兴衰　241"
SPACED_PAGE_LINE_RE = re.compile(
    r"^(.{2,}?)(?:\u3000+|\t+|\s{3,})(\d{1,4})\s*$",
)

BARE_PAGE_NUM_RE = re.compile(r"^\d{1,4}$")

WHITESPACE_RE = re.compile(r"\s+")

# Literal escape residue that LLMs sometimes double-escape into JSON/text (`\n`, `\r`, `\t`, `/n`).
# The `/n` branch avoids matching URLs or file paths like `/nav`, `http://host/n`, or `a/n`.
LITERAL_ESCAPE_RE = re.compile(r"(?:\\[nrt]|(?<![A-Za-z0-9_/:.-])/n(?![A-Za-z0-9_/]))")

# Leaked translation micro-batch anchor IDs (`[P0001]`, `[P0012]`)
ANCHOR_LEAK_RE = re.compile(r"\[P\d{4}\]")

# Residual OCR footnote-bleed bracket notes or stray OCR footnote asterisks glued to CJK text
OCR_BLEED_NOTE_RE = re.compile(
    r"(?:〔\s*(?:原书残注|原注|另注|接前|接上注|下接|原文模糊|原文印迹模糊)[^〕]{0,120}〕"
    r"|（\s*(?:原书残注|原注\s*\d*[：:]|接脚注|接上注|下接原注)[^）]{0,120}）)"
)
STRAY_CJK_ASTERISK_RE = re.compile(
    r"(?<=[\u4e00-\u9fff》」”）])\*+(?=[，。；：、？！\u4e00-\u9fff《「“（\s]|$)"
)
CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
TRAILING_FN_NUM_RE = re.compile(r"(?:\[\d+\]|\d+)$")
TRAILING_BACKLINK_RE = re.compile(r"(?:\s*[↩↑←]\s*|返回正文\s*)+$")
BARE_CJK_END_RE = re.compile(r"[\u4e00-\u9fff]$")
CONTINUATION_START_RE = re.compile(r"^[\u4e00-\u9fff，。；：、”』」》）]")

DEFAULT_MAX_ZIP_XML_BYTES = 20 * 1024 * 1024  # 20 MB per XML/XHTML/CSS entry
DEFAULT_MAX_ZIP_ASSET_BYTES = 50 * 1024 * 1024  # 50 MB per binary image entry
DEFAULT_MAX_ZIP_TOTAL_BYTES = 512 * 1024 * 1024  # 512 MB total uncompressed read budget


class ZipBombError(ValueError):
    """Raised when a ZIP/EPUB archive exceeds safe uncompressed size limits."""


class ZipReadBudget:
    """Track cumulative decompressed bytes read from an untrusted ZIP archive."""

    def __init__(self, max_total_bytes: int = DEFAULT_MAX_ZIP_TOTAL_BYTES) -> None:
        self.max_total_bytes = max_total_bytes
        self.total_read = 0


def safe_zip_read(
    zf: zipfile.ZipFile,
    member_name: str,
    *,
    max_bytes: int = DEFAULT_MAX_ZIP_XML_BYTES,
    budget: ZipReadBudget | None = None,
) -> bytes:
    """Read a ZIP member with hard per-entry and cumulative Zip-Bomb size limits."""
    info = zf.getinfo(member_name)
    if info.file_size > max_bytes:
        raise ZipBombError(
            f"ZIP entry {member_name!r} exceeds size limit "
            f"({info.file_size} > {max_bytes} bytes)"
        )
    if budget is not None and budget.total_read + info.file_size > budget.max_total_bytes:
        raise ZipBombError(
            f"ZIP archive total decompressed size exceeds limit ({budget.max_total_bytes} bytes)"
        )
    chunks: list[bytes] = []
    entry_read = 0
    with zf.open(info, "r") as stream:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            entry_read += len(chunk)
            if entry_read > max_bytes:
                raise ZipBombError(
                    f"ZIP entry {member_name!r} actual decompressed stream exceeds "
                    f"limit ({max_bytes} bytes)"
                )
            if budget is not None:
                budget.total_read += len(chunk)
                if budget.total_read > budget.max_total_bytes:
                    raise ZipBombError(
                        f"ZIP archive actual decompressed stream exceeds "
                        f"limit ({budget.max_total_bytes} bytes)"
                    )
            chunks.append(chunk)
    return b"".join(chunks)


class GuardrailViolationError(ValueError):
    """Raised when a deterministic guardrail rejects a stage output."""

    def __init__(self, message: str, report: ValidationReport) -> None:
        super().__init__(message)
        self.report = report


# ---------------------------------------------------------------------------
# 1. Zero-tampering cleaning patch application & char-level Diff
# ---------------------------------------------------------------------------


def apply_clean_patches(
    nodes: Sequence[IRNode],
    patches: Sequence[CleanPatch],
) -> tuple[list[IRNode], list[str]]:
    """Apply structured non-rewriting patches (`MERGE`/`SPLIT`/`DROP_NOISE`/`LINK_FOOTNOTE`).

    Returns `(patched_active_nodes, dropped_noise_texts)`.
    """
    working: list[IRNode] = [node.model_copy(deep=True) for node in nodes]
    dropped_noise: list[str] = []

    for patch in patches:
        if patch.op == "DROP_NOISE":
            existing_ids = {n.node_id for n in working}
            unknown_ids = [nid for nid in patch.node_ids if nid not in existing_ids]
            if unknown_ids:
                raise ValueError(f"DROP_NOISE patch references unknown node_id(s): {unknown_ids}")
            target_set = set(patch.node_ids)
            next_working: list[IRNode] = []
            for node in working:
                if node.node_id in target_set:
                    dropped_noise.append(node.text)
                else:
                    next_working.append(node)
            working = next_working

        elif patch.op == "MERGE":
            if len(patch.node_ids) < 2:
                raise ValueError("MERGE patch requires at least 2 node_ids")
            if len(set(patch.node_ids)) != len(patch.node_ids):
                raise ValueError(f"MERGE patch contains duplicate node_id(s): {patch.node_ids}")
            idx_map = {n.node_id: idx for idx, n in enumerate(working)}
            indices = [idx_map[nid] for nid in patch.node_ids if nid in idx_map]
            if len(indices) != len(patch.node_ids):
                raise ValueError(f"MERGE patch references unknown node_id(s): {patch.node_ids}")
            first_idx = indices[0]
            merged_node = working[first_idx].model_copy(deep=True)
            merged_node.translated_text = None
            merged_refs: list[dict[str, Any]] = []
            merged_spans: list[dict[str, Any]] = []
            merged_links: list[str] = []
            parts: list[str] = []
            offset_acc = 0
            for pos_i, wi in enumerate(indices):
                src = working[wi]
                if pos_i > 0:
                    offset_acc += 1  # account for joining "\n"
                for ref in src.rich_data.get("footnote_refs", []):
                    r_copy = dict(ref)
                    r_copy["offset"] = int(r_copy.get("offset", 0)) + offset_acc
                    merged_refs.append(r_copy)
                for sp in src.rich_data.get("spans", []):
                    s_copy = dict(sp)
                    s_copy["start"] = int(s_copy.get("start", 0)) + offset_acc
                    s_copy["end"] = int(s_copy.get("end", 0)) + offset_acc
                    merged_spans.append(s_copy)
                for lnk in src.rich_data.get("linked_footnotes", []):
                    if lnk not in merged_links:
                        merged_links.append(lnk)
                parts.append(src.text)
                offset_acc += len(src.text)
            merged_node.text = "\n".join(parts)
            if merged_refs:
                merged_node.rich_data["footnote_refs"] = merged_refs
            if merged_spans:
                merged_node.rich_data["spans"] = merged_spans
            if merged_links:
                merged_node.rich_data["linked_footnotes"] = merged_links
            remove_set = set(indices[1:])
            working[first_idx] = merged_node
            working = [n for i, n in enumerate(working) if i not in remove_set]

        elif patch.op == "SPLIT":
            if len(patch.node_ids) != 1 or patch.split_at is None:
                raise ValueError("SPLIT patch requires 1 node_id and split_at offset")
            target_id = patch.node_ids[0]
            existing_ids = {n.node_id for n in working}
            next_working = []
            found = False
            for node in working:
                if node.node_id == target_id:
                    found = True
                    pos = patch.split_at
                    if pos <= 0 or pos >= len(node.text):
                        raise ValueError(
                            f"SPLIT offset {pos} out of bounds for {target_id} "
                            f"(len={len(node.text)})"
                        )
                    left = node.model_copy(deep=True)
                    right = node.model_copy(deep=True)
                    left.translated_text = None
                    right.translated_text = None
                    left.text = node.text[:pos]
                    cand_id = f"{node.node_id}_b"
                    suffix_num = 2
                    while cand_id in existing_ids:
                        cand_id = f"{node.node_id}_b{suffix_num}"
                        suffix_num += 1
                    existing_ids.add(cand_id)
                    right.node_id = cand_id
                    right.text = node.text[pos:]

                    # Partition and rebase footnote_refs & inline spans across the split point
                    if "footnote_refs" in node.rich_data:
                        l_refs, r_refs = [], []
                        for ref in node.rich_data["footnote_refs"]:
                            off = int(ref.get("offset", 0))
                            if off <= pos:
                                l_refs.append(dict(ref))
                            else:
                                rc = dict(ref)
                                rc["offset"] = off - pos
                                r_refs.append(rc)
                        left.rich_data["footnote_refs"] = l_refs
                        right.rich_data["footnote_refs"] = r_refs

                    if "spans" in node.rich_data:
                        l_spans, r_spans = [], []
                        for sp in node.rich_data["spans"]:
                            s0 = int(sp.get("start", 0))
                            e0 = int(sp.get("end", 0))
                            if s0 < pos:
                                l_spans.append({"start": s0, "end": min(e0, pos), "tag": sp["tag"]})
                            if e0 > pos:
                                r_spans.append(
                                    {
                                        "start": max(0, s0 - pos),
                                        "end": e0 - pos,
                                        "tag": sp["tag"],
                                    }
                                )
                        left.rich_data["spans"] = l_spans
                        right.rich_data["spans"] = r_spans

                    next_working.extend([left, right])
                else:
                    next_working.append(node)
            if not found:
                raise ValueError(f"SPLIT patch references unknown node_id: {target_id}")
            working = next_working

        elif patch.op == "LINK_FOOTNOTE":
            if len(patch.node_ids) != 1 or not patch.footnote_target_id:
                raise ValueError("LINK_FOOTNOTE requires 1 node_id and footnote_target_id")
            target_id = patch.node_ids[0]
            linked = False
            for node in working:
                if node.node_id == target_id:
                    links = list(node.rich_data.get("linked_footnotes", []))
                    if patch.footnote_target_id not in links:
                        links.append(patch.footnote_target_id)
                    node.rich_data["linked_footnotes"] = links
                    linked = True
                    break
            if not linked:
                raise ValueError(f"LINK_FOOTNOTE patch references unknown node_id: {target_id}")

    return working, dropped_noise


def _strip_ws(text: str) -> str:
    return WHITESPACE_RE.sub("", text)


def validate_zero_tampering_diff(
    before_texts: Sequence[str],
    after_texts: Sequence[str],
    *,
    dropped_noise: Sequence[str] = (),
    dropped_indices: Sequence[int] | None = None,
) -> ValidationReport:
    """Enforce zero character-level tampering across cleaning patches.

    Ignoring whitespace/newlines and explicitly dropped noise segments, the exact
    character sequence of `before_texts` and `after_texts` must be identical.
    """
    issues: list[ValidationIssue] = []

    if dropped_indices is not None:
        drop_idx_set = set(dropped_indices)
        expected_remaining = [
            seg for idx, seg in enumerate(before_texts) if idx not in drop_idx_set
        ]
    else:
        expected_remaining = list(before_texts)
        for noise in dropped_noise:
            noise_norm = _strip_ws(noise)
            if not noise_norm:
                continue
            removed = False
            for idx, segment in enumerate(expected_remaining):
                if _strip_ws(segment) == noise_norm:
                    expected_remaining.pop(idx)
                    removed = True
                    break
            if not removed:
                issues.append(
                    ValidationIssue(
                        code="UNKNOWN_DROPPED_NOISE",
                        message=(
                            f"Declared dropped noise not found as an exact segment: {noise[:40]!r}"
                        ),
                    )
                )

    before_norm = _strip_ws("".join(expected_remaining))
    after_norm = _strip_ws("".join(after_texts))

    if before_norm != after_norm:
        min_len = min(len(before_norm), len(after_norm))
        diff_pos = min_len
        for idx in range(min_len):
            if before_norm[idx] != after_norm[idx]:
                diff_pos = idx
                break
        before_ctx = before_norm[max(0, diff_pos - 15) : diff_pos + 25]
        after_ctx = after_norm[max(0, diff_pos - 15) : diff_pos + 25]
        issues.append(
            ValidationIssue(
                code="CHAR_TAMPERING",
                message=(
                    f"Non-whitespace character diff detected at offset {diff_pos}: "
                    f"before={before_ctx!r} vs after={after_ctx!r}"
                ),
                location=f"char:{diff_pos}",
            )
        )

    return ValidationReport(
        ok=not issues,
        issues=issues,
        stats={
            "before_chars": len(before_norm),
            "after_chars": len(after_norm),
            "dropped_noise_count": len(dropped_noise),
        },
    )


# ---------------------------------------------------------------------------
# 2. Translation anti-truncation & locked entity adherence
# ---------------------------------------------------------------------------


_LATIN_WORD_CLASS = r"A-Za-z0-9_\u00C0-\u024F\u1E00-\u1EFF"
_LATIN_WORD_CHAR_RE = re.compile(rf"[{_LATIN_WORD_CLASS}]")
_MIDDOT_NORM_RE = re.compile(r"[·•・‧]")
_FN_PLACEHOLDER_RE = re.compile(r"\[\[FN:([^\]]+)\]\]")


def normalize_middots(text: str) -> str:
    """Normalize common CJK/Latin transliteration middle-dot variants to U+00B7."""
    return _MIDDOT_NORM_RE.sub("·", text)


def trigger_matches_text(trigger: str, text: str) -> re.Match[str] | None:
    """Match Latin/Unicode-word triggers with Latin letter boundaries, CJK triggers verbatim."""
    if not trigger:
        return None
    has_latin = bool(_LATIN_WORD_CHAR_RE.search(trigger))
    if has_latin:
        left_bound = (
            rf"(?<![{_LATIN_WORD_CLASS}])" if _LATIN_WORD_CHAR_RE.match(trigger[0]) else ""
        )
        right_bound = (
            rf"(?![{_LATIN_WORD_CLASS}])" if _LATIN_WORD_CHAR_RE.match(trigger[-1]) else ""
        )
        pattern = f"{left_bound}{re.escape(trigger)}{right_bound}"
        return re.search(pattern, text, re.IGNORECASE)
    idx = text.find(trigger)
    if idx < 0:
        return None
    return re.search(re.escape(trigger), text)


def entity_matches_text(ent: EntityRecord, text: str) -> str | None:
    """Return the first surface trigger of `ent` found in `text`, or None."""
    triggers = [t.strip() for t in [ent.source_name, *ent.aliases] if t and t.strip()]
    if not triggers and ent.canonical_name.strip():
        triggers = [ent.canonical_name.strip()]
    # Prefer longest trigger first so full names match before bare surnames
    triggers.sort(key=len, reverse=True)
    for trigger in triggers:
        if trigger_matches_text(trigger, text) is not None:
            return trigger
    return None


def validate_translation_batch(
    input_nodes: Sequence[IRNode],
    translated_by_id: dict[str, str],
    locked_entities: Sequence[EntityRecord] = (),
) -> ValidationReport:
    """Validate translation batch completeness (`node_id` match) and locked term adherence."""
    issues: list[ValidationIssue] = []
    expected_ids = {n.node_id for n in input_nodes}
    actual_ids = set(translated_by_id.keys())

    missing = sorted(expected_ids - actual_ids)
    extra = sorted(actual_ids - expected_ids)
    if missing:
        issues.append(
            ValidationIssue(
                code="TRANSLATION_MISSING_NODE",
                message=f"Missing translated node_id(s): {missing}",
            )
        )
    if extra:
        issues.append(
            ValidationIssue(
                code="TRANSLATION_EXTRA_NODE",
                message=f"Unexpected translated node_id(s): {extra}",
            )
        )

    active_locked = [e for e in locked_entities if e.locked]
    term_checks = 0
    term_hits = 0

    for node in input_nodes:
        if node.node_id not in translated_by_id:
            continue
        out_text = translated_by_id[node.node_id]
        if node.text.strip() and not out_text.strip():
            issues.append(
                ValidationIssue(
                    code="TRANSLATION_EMPTY_NODE",
                    message=f"Empty translation returned for non-empty node {node.node_id}",
                    location=node.node_id,
                )
            )
            continue

        src_text = node.text
        out_norm = normalize_middots(out_text)

        # Reject literal escape leaks (`\n`, `\r`, `\t`, stray `/n`) unless present in source
        esc_match = LITERAL_ESCAPE_RE.search(out_text)
        if esc_match is not None and LITERAL_ESCAPE_RE.search(src_text) is None:
            issues.append(
                ValidationIssue(
                    code="TRANSLATION_LITERAL_ESCAPE",
                    message=(
                        f"Node {node.node_id} contains literal escape residue "
                        f"{esc_match.group(0)!r}; use ' / ' to separate inline verse lines "
                        "(or real newlines for multi-paragraph notes) instead of literal "
                        "'\\n' or '/n'"
                    ),
                    location=node.node_id,
                )
            )

        # Reject leaked micro-batch anchor tags (`[P0001]`) unless present in source
        anchor_match = ANCHOR_LEAK_RE.search(out_text)
        if anchor_match is not None and ANCHOR_LEAK_RE.search(src_text) is None:
            issues.append(
                ValidationIssue(
                    code="TRANSLATION_ANCHOR_LEAK",
                    message=(
                        f"Node {node.node_id} leaked batch anchor marker {anchor_match.group(0)!r} "
                        "into translated text"
                    ),
                    location=node.node_id,
                )
            )

        # Enforce footnote placeholder preservation when input carries `[[FN:<label>]]` markers
        src_fn_markers = [m.group(1).strip() for m in _FN_PLACEHOLDER_RE.finditer(src_text)]
        if src_fn_markers:
            out_fn_markers = [m.group(1).strip() for m in _FN_PLACEHOLDER_RE.finditer(out_text)]
            missing_markers = [lbl for lbl in src_fn_markers if lbl not in out_fn_markers]
            if missing_markers:
                issues.append(
                    ValidationIssue(
                        code="TRANSLATION_MISSING_FOOTNOTE_PLACEHOLDER",
                        message=(
                            f"Node {node.node_id} dropped footnote placeholder(s): "
                            f"{[f'[[FN:{lbl}]]' for lbl in missing_markers]}"
                        ),
                        location=node.node_id,
                    )
                )

        for ent in active_locked:
            matched_trigger = entity_matches_text(ent, src_text)
            if matched_trigger is not None:
                term_checks += 1
                if normalize_middots(ent.canonical_name) in out_norm:
                    term_hits += 1
                else:
                    issues.append(
                        ValidationIssue(
                            code="LOCKED_TERM_VIOLATION",
                            message=(
                                f"Node {node.node_id} mentions locked entity {matched_trigger!r}, "
                                f"expected canonical translation {ent.canonical_name!r}"
                            ),
                            location=node.node_id,
                        )
                    )

    return ValidationReport(
        ok=not issues,
        issues=issues,
        stats={
            "expected_nodes": len(expected_ids),
            "actual_nodes": len(actual_ids),
            "locked_term_checks": term_checks,
            "locked_term_hits": term_hits,
        },
    )


# ---------------------------------------------------------------------------
# 3. Dead TOC detection (shared by epub_in and EPUB validator)
# ---------------------------------------------------------------------------


def extract_dead_toc_titles(lines: Sequence[str]) -> list[str]:
    """Extract clean chapter titles from a dead print-book TOC page for proofing."""
    titles: list[str] = []
    seen: set[str] = set()
    for raw in lines:
        line = raw.strip()
        if not line or TOC_TITLE_RE.match(line) or BARE_PAGE_NUM_RE.match(line):
            continue
        m_dot = DOT_LEADER_LINE_RE.match(line)
        if m_dot:
            candidate = m_dot.group(1).strip()
        else:
            m_sp = SPACED_PAGE_LINE_RE.match(line)
            if m_sp:
                candidate = m_sp.group(1).strip()
            else:
                candidate = re.sub(r"[\s\u3000]+\d{1,4}$", "", line).strip()
        candidate = re.sub(r"\s+", " ", candidate).strip(" ·.…—-")
        if len(candidate) >= 2 and candidate not in seen:
            seen.add(candidate)
            titles.append(candidate)
    return titles


def detect_dead_toc(
    *,
    doc_title: str,
    headings: Sequence[str],
    lines: Sequence[str],
    valid_internal_links: int,
    total_entry_blocks: int,
) -> tuple[bool, str, list[str]]:
    """Detect whether a front-matter document is an unclickable print-book dead TOC.

    Criteria:
      1. Heading or document title matches TOC keywords AND valid link ratio < 80%.
      2. Contains >= 3 consecutive (or dense) "title + dot-leader + page number" lines.
    """
    non_empty = [ln.strip() for ln in lines if ln.strip()]

    # Criterion 2: Consecutive "title + dot leaders + page number" lines
    max_consecutive_dot = 0
    current_run = 0
    total_dot_lines = 0
    for ln in non_empty:
        if DOT_LEADER_LINE_RE.match(ln):
            total_dot_lines += 1
            current_run += 1
            max_consecutive_dot = max(max_consecutive_dot, current_run)
        else:
            current_run = 0

    if max_consecutive_dot >= 3 or (
        total_dot_lines >= 3 and total_dot_lines / max(len(non_empty), 1) >= 0.4
    ):
        return (
            True,
            f"dot_leader_toc(lines={total_dot_lines},consecutive={max_consecutive_dot})",
            extract_dead_toc_titles(non_empty),
        )

    # Criterion 1: TOC heading/title with < 80% valid internal links
    title_candidates = [doc_title.strip(), *[h.strip() for h in headings[:2]]]
    is_toc_title = any(TOC_TITLE_RE.match(t) for t in title_candidates if t)
    if is_toc_title:
        entry_count = max(total_entry_blocks, len(non_empty) - len(headings[:1]), 0)
        if entry_count == 0:
            return False, "", []
        link_ratio = valid_internal_links / entry_count
        if link_ratio < 0.80:
            return (
                True,
                f"unlinked_toc(valid_links={valid_internal_links},entries={entry_count},ratio={link_ratio:.2f})",
                extract_dead_toc_titles(non_empty),
            )

    return False, "", []


# ---------------------------------------------------------------------------
# 4. Full EPUB 3 validator (DOM, anchors, nav uniqueness, dead TOC, zero fonts)
# ---------------------------------------------------------------------------


def _local_tag(elem: etree._Element) -> str:
    tag = elem.tag
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _has_class(elem: etree._Element, cls_name: str) -> bool:
    raw = elem.get("class") or ""
    return cls_name in raw.split()


def _has_epub_type(elem: etree._Element, token: str) -> bool:
    raw = elem.get(EPUB_TYPE_ATTR) or ""
    return token in raw.split()


def _resolve_zip_href(current_zip_path: str, href: str) -> tuple[str, str]:
    """Resolve a relative href from `current_zip_path` into `(zip_path, fragment)`."""
    path_part, fragment = urldefrag(href)
    path_part = unquote(path_part)
    fragment = unquote(fragment)
    if not path_part:
        return current_zip_path, fragment
    base_dir = posixpath.dirname(current_zip_path)
    joined = posixpath.normpath(posixpath.join(base_dir, path_part))
    return joined.lstrip("./").lstrip("/"), fragment


def _validate_css(css_path: str, css_text: str, issues: list[ValidationIssue]) -> None:
    if re.search(r"@font-face\b", css_text, re.IGNORECASE):
        issues.append(
            ValidationIssue(
                code="CSS_EMBEDDED_FONT",
                message=f"@font-face rule found in {css_path}; fonts must not be embedded",
                location=css_path,
            )
        )
    # Check CSS rules for dual-theme (day & night mode) safety:
    # - `.fn-btn`: allows the high-contrast dual-theme capsule (white border + black/dark bg +
    #   white text) OR `currentColor`/`inherit`; rejects unsafe single-theme light/hardcoded styles.
    # - `.xray-btn`: inline dashed highlight must strictly use `currentColor`/`inherit`.
    color_pat = re.compile(
        r"(?:^|;)\s*(?:color|border-color|background|background-color|border)\s*:\s*[^;]*(?:#[0-9a-f]{3,8}\b|rgba?\(|hsla?\(|\b(?:black|white)\b)",
        re.IGNORECASE,
    )
    white_color_pat = re.compile(
        r"(?:^|;)\s*color\s*:\s*(?:#fff(?:fff)?\b|white\b)", re.IGNORECASE
    )
    dark_bg_pat = re.compile(
        r"(?:^|;)\s*background(?:-color)?\s*:\s*(?:#000(?:000)?\b|#111(?:111)?\b|#1[0-9a-f]{5}\b|#0[0-9a-f]{5}\b|black\b)",
        re.IGNORECASE,
    )
    white_border_pat = re.compile(
        r"(?:^|;)\s*border(?:-color)?\s*:[^;]*(?:#fff(?:fff)?\b|white\b)", re.IGNORECASE
    )
    for selector in (".fn-btn", ".xray-btn"):
        for match in re.finditer(
            rf"{re.escape(selector)}[^{{]*\{{([^}}]*)\}}",
            css_text,
            re.IGNORECASE | re.DOTALL,
        ):
            block = match.group(1)
            if not color_pat.search(block):
                continue
            if selector == ".fn-btn" and (
                white_color_pat.search(block)
                and dark_bg_pat.search(block)
                and white_border_pat.search(block)
            ):
                continue
            issues.append(
                ValidationIssue(
                    code="CSS_HARDCODED_COLOR",
                    message=(
                        f"{selector} in {css_path} uses unsafe hardcoded color "
                        "(use dual-theme white-border/black-bg/white-text for .fn-btn "
                        "or currentColor/inherit)"
                    ),
                    location=css_path,
                )
            )


def validate_epub(
    epub_path: Path | str,
    *,
    expect_inline_toc: bool = False,
) -> ValidationReport:
    """Run all deterministic EPUB 3 structural, DOM, anchor, and dead-TOC checks."""
    path = Path(epub_path)
    issues: list[ValidationIssue] = []
    stats: dict[str, Any] = {
        "xhtml_files": 0,
        "fn_buttons": 0,
        "xray_buttons": 0,
        "footnotes": 0,
        "internal_links": 0,
        "broken_links": 0,
        "nav_manifest_count": 0,
        "nav_spine_count": 0,
        "images_in_manifest": 0,
        "image_elements": 0,
        "literal_escapes": 0,
        "raw_newlines": 0,
        "broken_paragraphs": 0,
        "giant_paragraphs": 0,
        "ocr_bleeds": 0,
        "footnote_clusters": 0,
        "unbalanced_quotes": 0,
    }

    if not path.is_file():
        issues.append(
            ValidationIssue(code="FILE_NOT_FOUND", message=f"EPUB file not found: {path}")
        )
        return ValidationReport(ok=False, issues=issues, stats=stats)

    parser = etree.XMLParser(recover=False, resolve_entities=False, no_network=True)
    budget = ZipReadBudget()

    try:
        zf = zipfile.ZipFile(path, "r")
    except (zipfile.BadZipFile, OSError) as exc:
        issues.append(
            ValidationIssue(
                code="INVALID_ZIP",
                message=f"Invalid or corrupted EPUB ZIP archive: {exc}",
            )
        )
        return ValidationReport(ok=False, issues=issues, stats=stats)

    try:
        with zf:
            infos = zf.infolist()
            names = [info.filename for info in infos]
            name_set = set(names)

            # 1. mimetype check
            if not infos or infos[0].filename != "mimetype":
                issues.append(
                    ValidationIssue(
                        code="MIMETYPE_ORDER",
                        message="First ZIP entry must be 'mimetype'",
                    )
                )
            else:
                if infos[0].compress_type != zipfile.ZIP_STORED:
                    issues.append(
                        ValidationIssue(
                            code="MIMETYPE_COMPRESSED",
                            message="'mimetype' must be stored uncompressed (ZIP_STORED)",
                        )
                    )
                mimetype_bytes = safe_zip_read(zf, "mimetype", max_bytes=1024, budget=budget)
                if mimetype_bytes != b"application/epub+zip":
                    issues.append(
                        ValidationIssue(
                            code="MIMETYPE_CONTENT",
                            message="'mimetype' must contain exact bytes 'application/epub+zip'",
                        )
                    )

            # 2. Zero embedded font files
            for name in names:
                ext = posixpath.splitext(name.lower())[1]
                if ext in FONT_EXTENSIONS:
                    issues.append(
                        ValidationIssue(
                            code="EMBEDDED_FONT_FILE",
                            message=f"Embedded font file forbidden: {name}",
                            location=name,
                        )
                    )

            # 3. container.xml -> OPF
            if "META-INF/container.xml" not in name_set:
                issues.append(
                    ValidationIssue(
                        code="MISSING_CONTAINER",
                        message="Missing META-INF/container.xml",
                    )
                )
                return ValidationReport(ok=False, issues=issues, stats=stats)

            try:
                container_root = etree.fromstring(
                    safe_zip_read(zf, "META-INF/container.xml", budget=budget),
                    parser=parser,
                )
            except etree.XMLSyntaxError as exc:
                issues.append(
                    ValidationIssue(
                        code="INVALID_XML",
                        message=f"Invalid container.xml: {exc}",
                        location="META-INF/container.xml",
                    )
                )
                return ValidationReport(ok=False, issues=issues, stats=stats)

            rootfile = container_root.find(f".//{{{CONTAINER_NS}}}rootfile")
            if rootfile is None or not rootfile.get("full-path"):
                issues.append(
                    ValidationIssue(
                        code="MISSING_ROOTFILE",
                        message="container.xml does not declare an OPF rootfile",
                        location="META-INF/container.xml",
                    )
                )
                return ValidationReport(ok=False, issues=issues, stats=stats)

            opf_path = rootfile.get("full-path", "").lstrip("/")
            if opf_path not in name_set:
                issues.append(
                    ValidationIssue(
                        code="MISSING_OPF",
                        message=f"OPF file declared in container.xml does not exist: {opf_path}",
                        location=opf_path,
                    )
                )
                return ValidationReport(ok=False, issues=issues, stats=stats)

            try:
                opf_root = etree.fromstring(
                    safe_zip_read(zf, opf_path, budget=budget),
                    parser=parser,
                )
            except etree.XMLSyntaxError as exc:
                issues.append(
                    ValidationIssue(
                        code="INVALID_OPF_XML",
                        message=f"Invalid OPF XML: {exc}",
                        location=opf_path,
                    )
                )
                return ValidationReport(ok=False, issues=issues, stats=stats)

            if opf_root.get("version") != "3.0":
                issues.append(
                    ValidationIssue(
                        code="NOT_EPUB3",
                        message=f"OPF version must be '3.0', got {opf_root.get('version')!r}",
                        location=opf_path,
                    )
                )

            # 4. Manifest & nav.xhtml uniqueness
            manifest_items: dict[str, dict[str, str]] = {}
            nav_ids: list[str] = []
            xhtml_paths: list[str] = []
            css_paths: list[str] = []

            for item in opf_root.findall(f".//{{{OPF_NS}}}manifest/{{{OPF_NS}}}item"):
                item_id = item.get("id", "")
                href = item.get("href", "")
                media_type = item.get("media-type", "")
                props = (item.get("properties") or "").split()
                zip_href, _ = _resolve_zip_href(opf_path, href)

                manifest_items[item_id] = {
                    "href": zip_href,
                    "media_type": media_type,
                    "properties": " ".join(props),
                }
                if zip_href not in name_set:
                    issues.append(
                        ValidationIssue(
                            code="MISSING_MANIFEST_ASSET",
                            message=f"Manifest item {item_id!r} points to missing file {zip_href}",
                            location=opf_path,
                        )
                    )
                if media_type.startswith("font/") or "font" in media_type.lower():
                    issues.append(
                        ValidationIssue(
                            code="EMBEDDED_FONT_MANIFEST",
                            message=(
                                f"Font media-type forbidden in manifest: "
                                f"{item_id} ({media_type})"
                            ),
                            location=opf_path,
                        )
                    )
                if "nav" in props:
                    nav_ids.append(item_id)
                if media_type == "application/xhtml+xml":
                    xhtml_paths.append(zip_href)
                elif media_type == "text/css":
                    css_paths.append(zip_href)
                elif media_type.startswith("image/"):
                    stats["images_in_manifest"] += 1

            stats["nav_manifest_count"] = len(nav_ids)
            if len(nav_ids) != 1:
                issues.append(
                    ValidationIssue(
                        code="NAV_UNIQUENESS",
                        message=(
                            "Manifest must contain exactly 1 properties='nav' document, "
                            f"found {len(nav_ids)}"
                        ),
                        location=opf_path,
                    )
                )

            # Spine check
            spine_idrefs = [
                ref.get("idref", "")
                for ref in opf_root.findall(f".//{{{OPF_NS}}}spine/{{{OPF_NS}}}itemref")
            ]
            nav_spine_count = sum(1 for ref in spine_idrefs if ref in nav_ids)
            stats["nav_spine_count"] = nav_spine_count
            expected_nav_spine = 1 if expect_inline_toc else 0
            if nav_spine_count != expected_nav_spine:
                issues.append(
                    ValidationIssue(
                        code="NAV_SPINE_POLICY",
                        message=(
                            f"nav.xhtml spine count is {nav_spine_count}, "
                            f"expected {expected_nav_spine} "
                            f"(expect_inline_toc={expect_inline_toc})"
                        ),
                        location=opf_path,
                    )
                )

            # Validate CSS files
            for css_path in css_paths:
                if css_path in name_set:
                    css_text = safe_zip_read(zf, css_path, budget=budget).decode(
                        "utf-8", errors="replace"
                    )
                    _validate_css(css_path, css_text, issues)

            # 5. Parse all XHTML files, gather IDs, check DOM rules
            parsed_docs: dict[str, etree._Element] = {}
            ids_by_file: dict[str, set[str]] = {}
            # Track footnote/xray refs and aside targets for bidirectional closure
            noteref_targets: list[
                tuple[str, str, str, str]
            ] = []  # (src_file, ref_id, tgt_file, tgt_id)
            aside_backlinks: dict[tuple[str, str], list[tuple[str, str]]] = {}

            for xhtml_path in xhtml_paths:
                if xhtml_path not in name_set:
                    continue
                try:
                    doc = etree.fromstring(
                        safe_zip_read(zf, xhtml_path, budget=budget),
                        parser=parser,
                    )
                except etree.XMLSyntaxError as exc:
                    issues.append(
                        ValidationIssue(
                            code="INVALID_XHTML",
                            message=f"Invalid XHTML syntax in {xhtml_path}: {exc}",
                            location=xhtml_path,
                        )
                    )
                    continue

                stats["xhtml_files"] += 1
                parsed_docs[xhtml_path] = doc
                file_ids: set[str] = set()
                for elem in doc.iter():
                    elem_id = elem.get("id")
                    if elem_id:
                        if elem_id in file_ids:
                            issues.append(
                                ValidationIssue(
                                    code="DUPLICATE_ID",
                                    message=f"Duplicate id={elem_id!r} in {xhtml_path}",
                                    location=f"{xhtml_path}#{elem_id}",
                                )
                            )
                        file_ids.add(elem_id)

                    tag = _local_tag(elem)

                    # Forbid <button>
                    if tag == "button":
                        issues.append(
                            ValidationIssue(
                                code="FORBIDDEN_BUTTON",
                                message=f"Forbidden <button> element in {xhtml_path}",
                                location=xhtml_path,
                            )
                        )

                    # Forbid <sup> wrapping any noteref/link/footnote button
                    if tag == "sup":
                        has_ref_child = any(
                            _local_tag(ch) == "a"
                            or _has_class(ch, "fn-btn")
                            or _has_class(ch, "xray-btn")
                            or _has_epub_type(ch, "noteref")
                            for ch in elem.iter()
                            if ch is not elem
                        )
                        if has_ref_child:
                            issues.append(
                                ValidationIssue(
                                    code="FORBIDDEN_SUP_NOTEREF",
                                    message=(
                                        "<sup> must not wrap footnote/X-Ray links "
                                        f"in {xhtml_path}"
                                    ),
                                    location=xhtml_path,
                                )
                            )

                    # Validate .fn-btn and .xray-btn pill links
                    is_fn_btn = _has_class(elem, "fn-btn")
                    is_xray_btn = _has_class(elem, "xray-btn")
                    if is_fn_btn or is_xray_btn:
                        if is_fn_btn:
                            stats["fn_buttons"] += 1
                        if is_xray_btn:
                            stats["xray_buttons"] += 1

                        if tag != "a":
                            issues.append(
                                ValidationIssue(
                                    code="NOTEREF_TAG",
                                    message=(
                                        f".fn-btn/.xray-btn must be <a>, got <{tag}> "
                                        f"in {xhtml_path}"
                                    ),
                                    location=xhtml_path,
                                )
                            )
                        if not _has_epub_type(elem, "noteref"):
                            issues.append(
                                ValidationIssue(
                                    code="MISSING_EPUB_TYPE_NOTEREF",
                                    message=(
                                        "Missing epub:type='noteref' on pill button "
                                        f"in {xhtml_path}"
                                    ),
                                    location=f"{xhtml_path}#{elem.get('id', '')}",
                                )
                            )
                        if elem.get("role") != "doc-noteref":
                            issues.append(
                                ValidationIssue(
                                    code="MISSING_ROLE_DOC_NOTEREF",
                                    message=(
                                        f"Missing role='doc-noteref' on pill button in {xhtml_path}"
                                    ),
                                    location=f"{xhtml_path}#{elem.get('id', '')}",
                                )
                            )
                        # Check ancestor is not <sup>
                        parent = elem.getparent()
                        while parent is not None:
                            if _local_tag(parent) == "sup":
                                issues.append(
                                    ValidationIssue(
                                        code="SUP_WRAPS_PILL",
                                        message=f"Pill button wrapped in <sup> in {xhtml_path}",
                                        location=f"{xhtml_path}#{elem.get('id', '')}",
                                    )
                                )
                                break
                            parent = parent.getparent()

                        href = elem.get("href") or ""
                        ref_id = elem.get("id") or ""
                        if not ref_id:
                            issues.append(
                                ValidationIssue(
                                    code="NOTEREF_MISSING_ID",
                                    message=f"Noteref pill button missing id in {xhtml_path}",
                                    location=xhtml_path,
                                )
                            )
                        if href:
                            tgt_file, tgt_frag = _resolve_zip_href(xhtml_path, href)
                            noteref_targets.append((xhtml_path, ref_id, tgt_file, tgt_frag))
                        else:
                            issues.append(
                                ValidationIssue(
                                    code="NOTEREF_MISSING_HREF",
                                    message=f"Noteref pill button missing href in {xhtml_path}",
                                    location=f"{xhtml_path}#{ref_id}",
                                )
                            )

                    # Validate <aside epub:type="footnote">
                    if tag == "aside" and _has_epub_type(elem, "footnote"):
                        stats["footnotes"] += 1
                        aside_id = elem.get("id") or ""
                        if not aside_id:
                            issues.append(
                                ValidationIssue(
                                    code="FOOTNOTE_MISSING_ID",
                                    message=(
                                        "<aside epub:type='footnote'> missing id "
                                        f"in {xhtml_path}"
                                    ),
                                    location=xhtml_path,
                                )
                            )
                        back_links: list[tuple[str, str]] = []
                        for a_elem in elem.iter():
                            if _local_tag(a_elem) == "a" and a_elem.get("href"):
                                bf, bfrag = _resolve_zip_href(xhtml_path, a_elem.get("href", ""))
                                back_links.append((bf, bfrag))
                        if not back_links:
                            issues.append(
                                ValidationIssue(
                                    code="FOOTNOTE_MISSING_BACKLINK",
                                    message=(
                                        f"<aside id={aside_id!r} epub:type='footnote'> missing "
                                        f"back-jump link in {xhtml_path}"
                                    ),
                                    location=f"{xhtml_path}#{aside_id}",
                                )
                            )
                        if aside_id:
                            aside_backlinks[(xhtml_path, aside_id)] = back_links

                ids_by_file[xhtml_path] = file_ids

            # 6. Check all internal links and image references across all XHTML documents
            manifest_href_set = {info["href"] for info in manifest_items.values()}
            for xhtml_path, doc in parsed_docs.items():
                for elem in doc.iter():
                    el_tag = _local_tag(elem)
                    if el_tag == "img":
                        stats["image_elements"] += 1
                        src_attr = (elem.get("src") or "").strip()
                        if src_attr and not src_attr.startswith(("http://", "https://", "data:")):
                            img_zip, _ = _resolve_zip_href(xhtml_path, src_attr)
                            if img_zip not in name_set or img_zip not in manifest_href_set:
                                stats["broken_links"] += 1
                                issues.append(
                                    ValidationIssue(
                                        code="BROKEN_IMAGE_LINK",
                                        message=(
                                            f"Broken image in {xhtml_path}: {img_zip!r} "
                                            "missing from EPUB archive or manifest "
                                            f"(src={src_attr!r})"
                                        ),
                                        location=xhtml_path,
                                    )
                                )
                        continue
                    if el_tag != "a":
                        continue
                    href = (elem.get("href") or "").strip()
                    if not href or href.startswith(("http://", "https://", "mailto:", "tel:")):
                        continue
                    stats["internal_links"] += 1
                    tgt_file, tgt_frag = _resolve_zip_href(xhtml_path, href)
                    if tgt_file not in name_set:
                        stats["broken_links"] += 1
                        issues.append(
                            ValidationIssue(
                                code="BROKEN_LINK_FILE",
                                message=(
                                    f"Broken link in {xhtml_path}: target file {tgt_file!r} "
                                    f"not found (href={href!r})"
                                ),
                                location=xhtml_path,
                            )
                        )
                        continue
                    if (
                        tgt_frag
                        and tgt_file in ids_by_file
                        and tgt_frag not in ids_by_file[tgt_file]
                    ):
                        stats["broken_links"] += 1
                        issues.append(
                            ValidationIssue(
                                code="BROKEN_LINK_ANCHOR",
                                message=(
                                    f"Broken anchor in {xhtml_path}: #{tgt_frag} "
                                    f"not found in {tgt_file}"
                                ),
                                location=xhtml_path,
                            )
                        )

            # 7. Bidirectional anchor closure check (noteref <-> aside footnote)
            for src_file, ref_id, tgt_file, tgt_frag in noteref_targets:
                target_key = (tgt_file, tgt_frag)
                if target_key not in aside_backlinks:
                    issues.append(
                        ValidationIssue(
                            code="NOTEREF_TARGET_NOT_FOOTNOTE",
                            message=(
                                f"Noteref {src_file}#{ref_id} points to {tgt_file}#{tgt_frag}, "
                                "which is not an <aside epub:type='footnote'>"
                            ),
                            location=f"{src_file}#{ref_id}",
                        )
                    )
                    continue
                if ref_id and (src_file, ref_id) not in aside_backlinks[target_key]:
                    issues.append(
                        ValidationIssue(
                            code="UNCLOSED_BIDIRECTIONAL_ANCHOR",
                            message=(
                                f"Footnote {tgt_file}#{tgt_frag} does not contain a back-link "
                                f"returning to {src_file}#{ref_id}"
                            ),
                            location=f"{tgt_file}#{tgt_frag}",
                        )
                    )

            # 8. Dead TOC residue check on front 15% of spine documents (excluding nav & xray index)
            nav_hrefs = {manifest_items[nid]["href"] for nid in nav_ids if nid in manifest_items}
            spine_content_hrefs = [
                manifest_items[ref]["href"]
                for ref in spine_idrefs
                if ref in manifest_items
                and manifest_items[ref]["media_type"] == "application/xhtml+xml"
                and manifest_items[ref]["href"] not in nav_hrefs
            ]
            front_count = (
                max(1, int(len(spine_content_hrefs) * 0.15 + 0.9999)) if spine_content_hrefs else 0
            )
            for front_href in spine_content_hrefs[:front_count]:
                doc = parsed_docs.get(front_href)
                if doc is None:
                    continue
                body = doc.find(f".//{{{XHTML_NS}}}body")
                if body is None:
                    continue
                if _has_epub_type(body, "index") or front_href.endswith("xray_index.xhtml"):
                    continue
                title_el = doc.find(f".//{{{XHTML_NS}}}title")
                doc_title = "".join(title_el.itertext()).strip() if title_el is not None else ""
                headings = [
                    "".join(el.itertext()).strip()
                    for el in body.iter()
                    if _local_tag(el) in {"h1", "h2", "h3"}
                ]
                lines = [
                    "".join(el.itertext()).strip()
                    for el in body.iter()
                    if _local_tag(el) in {"p", "li", "div", "h1", "h2", "h3"}
                    and not any(_local_tag(ch) in {"p", "li", "div"} for ch in el)
                ]
                valid_links = 0
                for a_el in body.iter():
                    if _local_tag(a_el) != "a" or not a_el.get("href"):
                        continue
                    tf, tfrag = _resolve_zip_href(front_href, a_el.get("href", ""))
                    if tf in name_set and (not tfrag or tfrag in ids_by_file.get(tf, set())):
                        valid_links += 1
                entry_blocks = sum(
                    1
                    for el in body.iter()
                    if _local_tag(el) in {"p", "li"} and "".join(el.itertext()).strip()
                )
                is_dead, reason, _ = detect_dead_toc(
                    doc_title=doc_title,
                    headings=headings,
                    lines=lines,
                    valid_internal_links=valid_links,
                    total_entry_blocks=entry_blocks,
                )
                if is_dead:
                    issues.append(
                        ValidationIssue(
                            code="DEAD_TOC_RESIDUE",
                            message=(
                                f"Residual print-book dead TOC detected in "
                                f"{front_href}: {reason}"
                            ),
                            location=front_href,
                        )
                    )

            # 9. Non-epubcheck content, newline, segmentation, and footnote hygiene audit
            _audit_epub_content_hygiene(
                parsed_docs=parsed_docs,
                spine_content_hrefs=spine_content_hrefs,
                issues=issues,
                stats=stats,
            )
    except ZipBombError as exc:
        issues.append(
            ValidationIssue(
                code="ZIP_BOMB_LIMIT_EXCEEDED",
                message=str(exc),
            )
        )
        return ValidationReport(ok=False, issues=issues, stats=stats)

    return ValidationReport(
        ok=not any(i.severity == "error" for i in issues),
        issues=issues,
        stats=stats,
    )


def _strip_fn_button_text(el: etree._Element) -> str:
    """Extract text from a block element excluding `.fn-btn` capsule labels."""
    parts: list[str] = []

    def _walk(node: etree._Element) -> None:
        if _local_tag(node) == "a" and _has_class(node, "fn-btn"):
            if node.tail:
                parts.append(node.tail)
            return
        if node.text:
            parts.append(node.text)
        for child in node:
            _walk(child)
        if node.tail and node is not el:
            parts.append(node.tail)

    _walk(el)
    return "".join(parts)


def _has_trailing_footnote_cluster(el: etree._Element, min_cluster: int = 3) -> int:
    """Count consecutive `.fn-btn` anchors clustered at the end of `el` with no text between."""
    children = list(el)
    if len(children) < min_cluster:
        return 0
    count = 0
    for child in reversed(children):
        if _local_tag(child) == "a" and _has_class(child, "fn-btn"):
            if count > 0 and (child.tail or "").strip():
                break
            count += 1
        else:
            break
    return count if count >= min_cluster else 0


def _audit_epub_content_hygiene(
    *,
    parsed_docs: dict[str, etree._Element],
    spine_content_hrefs: Sequence[str],
    issues: list[ValidationIssue],
    stats: dict[str, Any],
) -> None:
    """Check reading-quality issues invisible to epubcheck (escapes, breaks, segmentation)."""
    for href in spine_content_hrefs:
        doc = parsed_docs.get(href)
        if doc is None:
            continue
        body = doc.find(f".//{{{XHTML_NS}}}body")
        if body is None:
            continue
        if _has_epub_type(body, "index") or href.endswith("xray_index.xhtml"):
            continue

        body_paras: list[tuple[etree._Element, str]] = []
        footnote_blocks: list[tuple[str, etree._Element, str]] = []

        for elem in body.iter():
            tag = _local_tag(elem)
            if tag == "aside" and _has_epub_type(elem, "footnote"):
                aid = elem.get("id") or ""
                p_children = [c for c in elem if _local_tag(c) == "p"]
                if p_children:
                    for p_el in p_children:
                        raw_t = "".join(p_el.itertext())
                        footnote_blocks.append((aid, p_el, raw_t))
                else:
                    footnote_blocks.append((aid, elem, "".join(elem.itertext())))
                continue

            if tag == "p":
                # Skip <p> inside footnote <aside> (audited in footnote_blocks)
                parent = elem.getparent()
                in_aside = False
                while parent is not None:
                    if _local_tag(parent) == "aside":
                        in_aside = True
                        break
                    parent = parent.getparent()
                if not in_aside:
                    body_paras.append((elem, _strip_fn_button_text(elem)))

        # Audit all text blocks (body paragraphs + footnotes) for escapes, raw newlines, OCR bleeds
        all_blocks: list[tuple[str, str, etree._Element, str]] = [
            ("body", f"{href}#p{idx + 1}", el, txt) for idx, (el, txt) in enumerate(body_paras)
        ] + [
            ("footnote", f"{href}#{aid}" if aid else href, el, txt)
            for aid, el, txt in footnote_blocks
        ]

        for kind, loc, el, raw_txt in all_blocks:
            stripped = raw_txt.strip()
            if not stripped:
                continue

            # 1. Hard error: literal `\n`, `\r`, `\t`, or stray `/n` visible to readers
            esc = LITERAL_ESCAPE_RE.search(stripped)
            if esc is not None:
                stats["literal_escapes"] += 1
                issues.append(
                    ValidationIssue(
                        code="LITERAL_ESCAPE_RESIDUE",
                        severity="error",
                        message=(
                            f"Visible literal escape {esc.group(0)!r} in {kind} block "
                            f"(sample={stripped[:60]!r})"
                        ),
                        location=loc,
                    )
                )

            # 2. Warning: unconverted multi-line raw `\n` inside `<p>` (collapses to space in HTML)
            if "\n" in stripped and not any(_local_tag(ch) == "br" for ch in el.iter()):
                non_empty_lines = [ln for ln in stripped.splitlines() if ln.strip()]
                if len(non_empty_lines) > 1:
                    stats["raw_newlines"] += 1
                    issues.append(
                        ValidationIssue(
                            code="RAW_NEWLINE_IN_BLOCK",
                            severity="warning",
                            message=(
                                f"Raw multi-line newline ({len(non_empty_lines)} lines) inside "
                                f"{kind} <p> without <br/>; HTML will collapse line breaks"
                            ),
                            location=loc,
                        )
                    )

            # 3. Warning: OCR footnote bleed notes or stray inline OCR asterisks
            bleed = OCR_BLEED_NOTE_RE.search(stripped)
            ast_hit = STRAY_CJK_ASTERISK_RE.search(stripped)
            if bleed is not None or ast_hit is not None:
                stats["ocr_bleeds"] += 1
                sample_txt = bleed.group(0)[:60] if bleed is not None else stripped[:60]
                issues.append(
                    ValidationIssue(
                        code="OCR_BLEED_RESIDUE",
                        severity="warning",
                        message=f"Residual OCR/footnote bleed artifact in {kind}: {sample_txt!r}",
                        location=loc,
                    )
                )

        # 4. Body-specific checks: giant paragraphs, footnote clusters, broken splits, quotes
        body_clean = [TRAILING_FN_NUM_RE.sub("", txt.strip()).strip() for _, txt in body_paras]
        for idx, ((el, _), text) in enumerate(zip(body_paras, body_clean, strict=False)):
            loc = f"{href}#p{idx + 1}"
            if not text:
                continue

            cjk_len = len(CJK_CHAR_RE.findall(text))
            if cjk_len >= 1200 or len(text) >= 4000:
                stats["giant_paragraphs"] += 1
                issues.append(
                    ValidationIssue(
                        code="GIANT_PARAGRAPH",
                        severity="warning",
                        message=(
                            f"Over-merged wall-of-text paragraph ({len(text)} chars, "
                            f"{cjk_len} CJK) harms mobile readability"
                        ),
                        location=loc,
                    )
                )

            cluster_n = _has_trailing_footnote_cluster(el, min_cluster=3)
            if cluster_n:
                stats["footnote_clusters"] += 1
                issues.append(
                    ValidationIssue(
                        code="FOOTNOTE_CLUSTER",
                        severity="warning",
                        message=(
                            f"{cluster_n} footnote capsules stacked consecutively at end of "
                            "paragraph; consider relocating refs closer to annotated clauses"
                        ),
                        location=loc,
                    )
                )

            # Unbalanced quotes / brackets (allowing multi-paragraph opening quotes)
            open_q = text.count("“")
            close_q = text.count("”")
            next_text = body_clean[idx + 1] if idx + 1 < len(body_clean) else ""
            is_multi_para_quote_open = (open_q == close_q + 1) and next_text.startswith("“")
            if open_q != close_q and not is_multi_para_quote_open:
                stats["unbalanced_quotes"] += 1
                issues.append(
                    ValidationIssue(
                        code="UNBALANCED_QUOTES",
                        severity="warning",
                        message=(
                            f"Unbalanced double quotes in paragraph (“={open_q}, ”={close_q}; "
                            f"sample={text[:50]!r})"
                        ),
                        location=loc,
                    )
                )

            # Mid-sentence / mid-quote broken paragraph split
            if idx + 1 < len(body_clean) and next_text:
                next_open_q = next_text.count("“")
                next_close_q = next_text.count("”")
                mid_quote_break = (
                    open_q > close_q
                    and not next_text.startswith("“")
                    and next_close_q > next_open_q
                )
                bare_cjk_split = (
                    len(text) >= 12
                    and BARE_CJK_END_RE.search(text) is not None
                    and CONTINUATION_START_RE.search(next_text) is not None
                    and (
                        len(text) >= 24
                        or len(next_text) >= 24
                        or any(p in text for p in ("，", "。", "：", "“", "”"))
                    )
                )
                if mid_quote_break or bare_cjk_split:
                    stats["broken_paragraphs"] += 1
                    issues.append(
                        ValidationIssue(
                            code="BROKEN_PARAGRAPH_SPLIT",
                            severity="warning",
                            message=(
                                f"Likely mid-sentence paragraph break between p{idx + 1} "
                                f"(...{text[-22:]!r}) and p{idx + 2} ({next_text[:22]!r}...)"
                            ),
                            location=loc,
                        )
                    )

        # 5. Footnote unbalanced quote check
        for aid, _, raw_txt in footnote_blocks:
            clean_fn = TRAILING_BACKLINK_RE.sub("", raw_txt.strip()).strip()
            if not clean_fn:
                continue
            open_q = clean_fn.count("“")
            close_q = clean_fn.count("”")
            if open_q != close_q:
                stats["unbalanced_quotes"] += 1
                issues.append(
                    ValidationIssue(
                        code="UNBALANCED_QUOTES",
                        severity="warning",
                        message=(
                            f"Unbalanced double quotes in footnote (“={open_q}, ”={close_q}; "
                            f"sample={clean_fn[:50]!r})"
                        ),
                        location=f"{href}#{aid}" if aid else href,
                    )
                )
