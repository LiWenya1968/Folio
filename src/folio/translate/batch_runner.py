"""Chapter-scoped micro-batch translation runner with dynamic term locking and halving retry."""

from __future__ import annotations

import re
import time
from collections import defaultdict
from collections.abc import Sequence

from pydantic import BaseModel, Field

from folio.core.config import ConfigError, FolioConfig
from folio.core.db import BookDB
from folio.core.ir import EntityRecord, IRNode
from folio.core.llm_router import LLMMessage, LLMRouter, LLMRouterError
from folio.core.validators import (
    GuardrailViolationError,
    ValidationIssue,
    ValidationReport,
    entity_matches_text,
)
from folio.xray.batches import commit_batch, fetch_batch

_ANCHOR_LINE_RE = re.compile(r"^\s*\[(P\d{4,})\]\s*[:：]?\s*(.*)$")
_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*|\s*```\s*$", re.MULTILINE)


class BatchFailureDetail(BaseModel):
    """Structured record of nodes marked `failed` after exhausting halving retries."""

    node_ids: list[str]
    chapter_idx: int
    reason: str
    error_codes: list[str] = Field(default_factory=list)


class TranslateRunReport(BaseModel):
    """Summary returned after running headless terminology-locked translation."""

    book_id: str
    model_used: str
    effort_used: str
    chapters_processed: list[int] = Field(default_factory=list)
    initial_batches: int = 0
    llm_calls: int = 0
    retry_splits: int = 0
    translated_nodes: int = 0
    failed_nodes: int = 0
    failed_details: list[BatchFailureDetail] = Field(default_factory=list)


def chunk_chapter_nodes(
    nodes: Sequence[IRNode],
    *,
    min_chars: int = 1500,
    max_chars: int = 2500,
) -> list[list[IRNode]]:
    """Slice one chapter's nodes into micro-batches targeting `min_chars..max_chars` characters.

    A single paragraph exceeding `max_chars` is emitted in its own 1-node batch without truncation.
    """
    if not nodes:
        return []

    batches: list[list[IRNode]] = []
    current: list[IRNode] = []
    current_chars = 0

    for node in nodes:
        n_len = len(node.text)
        if current and current_chars + n_len > max_chars and (
            current_chars >= min_chars or current_chars > 0
        ):
            batches.append(current)
            current = [node]
            current_chars = n_len
            continue
        current.append(node)
        current_chars += n_len

    if current:
        batches.append(current)

    return batches


def match_locked_entities(
    nodes: Sequence[IRNode],
    locked_entities: Sequence[EntityRecord],
) -> list[EntityRecord]:
    """Return ONLY the locked entities whose triggers actually appear in `nodes`."""
    combined = "\n".join(n.text for n in nodes)
    matched: list[EntityRecord] = []
    for ent in locked_entities:
        if not ent.locked:
            continue
        if entity_matches_text(ent, combined) is not None:
            matched.append(ent)
    return matched


class _FatalAuthAbort(RuntimeError):
    """Internal control-flow signal to halt all remaining chunks on 401/403 auth errors."""


def _render_source_with_fn_markers(node: IRNode) -> str:
    """Insert `[[FN:<label>]]` markers at footnote offsets when translating nodes with refs."""
    refs = node.footnote_refs()
    if not refs:
        return node.text
    text = node.text
    for ref in sorted(refs, key=lambda r: r.offset, reverse=True):
        pos = max(0, min(len(text), ref.offset))
        text = f"{text[:pos]}[[FN:{ref.label}]]{text[pos:]}"
    return text


def build_translation_messages(
    nodes: Sequence[IRNode],
    matched_entities: Sequence[EntityRecord],
    *,
    source_lang: str = "en",
    target_lang: str = "zh",
    retry_hint: str = "",
) -> tuple[list[LLMMessage], dict[str, str]]:
    """Build anchored `[P0001]` translation messages with dynamically injected locked terms."""
    anchor_map: dict[str, str] = {}
    body_lines: list[str] = []
    has_footnotes = False

    for idx, node in enumerate(nodes, start=1):
        anchor = f"P{idx:04d}"
        anchor_map[anchor] = node.node_id
        if node.footnote_refs():
            has_footnotes = True
        body_lines.append(f"[{anchor}] {_render_source_with_fn_markers(node)}")

    system_lines = [
        f"You are a scholarly humanities translator ({source_lang} -> {target_lang}).",
        "Strict output contract:",
        (
            "1. Preserve every paragraph anchor tag `[P0001]`, `[P0002]`, ... "
            "verbatim at the start of its translated paragraph."
        ),
        (
            "2. Output EXACTLY the same set of anchors as the input: "
            "never omit, merge, split, or invent anchors."
        ),
        "3. Do not add commentary, preambles, or markdown fences outside the anchored paragraphs.",
    ]

    if has_footnotes:
        system_lines.append(
            "4. Preserve every inline footnote marker like `[[FN:1]]` verbatim at the "
            "corresponding semantic position in the translated text."
        )

    if matched_entities:
        step_num = 5 if has_footnotes else 4
        system_lines.append(
            f"{step_num}. MANDATORY LOCKED TERMINOLOGY "
            "(100% verbatim compliance required; never alter these target names):"
        )
        for ent in matched_entities:
            triggers = [t for t in [ent.source_name, *ent.aliases] if t and t.strip()]
            src_label = " / ".join(dict.fromkeys(triggers)) if triggers else ent.canonical_name
            system_lines.append(f"   - {src_label} => {ent.canonical_name}")

    if retry_hint:
        system_lines.append(f"Previous attempt was rejected: {retry_hint}")

    user_content = "\n\n".join(body_lines)
    messages = [
        LLMMessage(role="system", content="\n".join(system_lines)),
        LLMMessage(role="user", content=user_content),
    ]
    return messages, anchor_map


def parse_anchored_translations(raw_text: str) -> dict[str, str]:
    """Parse `[P0001] ...` anchored translation output into `{anchor: translated_text}`.

    Duplicate anchors emit a `__duplicate_anchor__:<anchor>` sentinel so downstream
    guardrails reject corrupted/repeated outputs instead of silently overwriting earlier text.
    """
    cleaned = _FENCE_RE.sub("", raw_text).strip()
    if not cleaned:
        return {}

    parsed: dict[str, list[str]] = {}
    duplicates: list[str] = []
    current_anchor: str | None = None

    for line in cleaned.splitlines():
        match = _ANCHOR_LINE_RE.match(line)
        if match:
            anchor = match.group(1)
            first_text = match.group(2).strip()
            if anchor in parsed:
                duplicates.append(anchor)
                current_anchor = None
                continue
            current_anchor = anchor
            parsed[anchor] = [first_text] if first_text else []
        elif current_anchor is not None:
            stripped = line.strip()
            if stripped:
                parsed[current_anchor].append(stripped)

    result = {anchor: "\n".join(parts).strip() for anchor, parts in parsed.items()}
    for dup in duplicates:
        result[f"__duplicate_anchor__:{dup}"] = ""
    return result


def _translate_chunk_recursive(
    *,
    db: BookDB,
    book_id: str,
    nodes: list[IRNode],
    locked_entities: Sequence[EntityRecord],
    router: LLMRouter,
    model_name: str,
    effort_name: str,
    source_lang: str,
    target_lang: str,
    max_retries: int,
    report: TranslateRunReport,
    retry_depth: int = 0,
    retry_hint: str = "",
    retry_backoff_sec: float = 0.5,
) -> None:
    """Translate a node chunk; halve and retry up to `max_retries` on validation failure."""
    matched = match_locked_entities(nodes, locked_entities)
    messages, anchor_map = build_translation_messages(
        nodes,
        matched,
        source_lang=source_lang,
        target_lang=target_lang,
        retry_hint=retry_hint,
    )

    report.llm_calls += 1
    try:
        llm_resp = router.complete(messages, model=model_name, effort=effort_name)
    except LLMRouterError as exc:
        err_report = ValidationReport(
            ok=False,
            issues=[ValidationIssue(code="LLM_HTTP_ERROR", message=str(exc))],
        )
        is_fatal_auth = exc.status_code in {401, 403}
        is_non_retryable = exc.status_code in {400, 401, 403, 404}
        if is_non_retryable:
            _mark_chunk_failed(
                db=db,
                nodes=nodes,
                model_name=model_name,
                effort_name=effort_name,
                report=report,
                exc=GuardrailViolationError(str(exc), err_report),
            )
            if is_fatal_auth:
                raise _FatalAuthAbort(str(exc)) from exc
            return

        # Transient HTTP 429 / 5xx / timeout: retry SAME chunk with exponential backoff
        # WITHOUT halving (halving on 429/5xx would multiply rate-limit traffic).
        if retry_depth < max_retries:
            if retry_backoff_sec > 0:
                time.sleep(min(retry_backoff_sec * (2**retry_depth), 8.0))
            _translate_chunk_recursive(
                db=db,
                book_id=book_id,
                nodes=nodes,
                locked_entities=locked_entities,
                router=router,
                model_name=model_name,
                effort_name=effort_name,
                source_lang=source_lang,
                target_lang=target_lang,
                max_retries=max_retries,
                report=report,
                retry_depth=retry_depth + 1,
                retry_hint=retry_hint,
                retry_backoff_sec=retry_backoff_sec,
            )
            return

        _mark_chunk_failed(
            db=db,
            nodes=nodes,
            model_name=model_name,
            effort_name=effort_name,
            report=report,
            exc=GuardrailViolationError(str(exc), err_report),
        )
        return

    by_anchor = parse_anchored_translations(llm_resp.text)

    try:
        commit_batch(
            db,
            book_id,
            "translate",
            {
                "anchor_map": anchor_map,
                "translations_by_anchor": by_anchor,
            },
            model_used=model_name,
            effort_used=effort_name,
            enforce_glossary=bool(locked_entities),
        )
        report.translated_nodes += len(nodes)
    except GuardrailViolationError as exc:
        _handle_chunk_failure(
            db=db,
            book_id=book_id,
            nodes=nodes,
            locked_entities=locked_entities,
            router=router,
            model_name=model_name,
            effort_name=effort_name,
            source_lang=source_lang,
            target_lang=target_lang,
            max_retries=max_retries,
            report=report,
            retry_depth=retry_depth,
            exc=exc,
            retry_backoff_sec=retry_backoff_sec,
        )


def _mark_chunk_failed(
    *,
    db: BookDB,
    nodes: list[IRNode],
    model_name: str,
    effort_name: str,
    report: TranslateRunReport,
    exc: GuardrailViolationError,
) -> None:
    """Mark affected nodes as `failed`, preserving prior provenance on re-translation failures."""
    failed_ids = [n.node_id for n in nodes]
    untranslated_ids = [n.node_id for n in nodes if n.translated_text is None]
    already_translated_ids = [n.node_id for n in nodes if n.translated_text is not None]
    if untranslated_ids:
        db.mark_nodes_status(
            untranslated_ids,
            status="failed",
            model_used=model_name,
            effort_used=effort_name,
        )
    if already_translated_ids:
        db.mark_nodes_status(already_translated_ids, status="failed")
    report.failed_nodes += len(failed_ids)
    report.failed_details.append(
        BatchFailureDetail(
            node_ids=failed_ids,
            chapter_idx=nodes[0].chapter_idx,
            reason=str(exc),
            error_codes=sorted({i.code for i in exc.report.errors}),
        )
    )


def _handle_chunk_failure(
    *,
    db: BookDB,
    book_id: str,
    nodes: list[IRNode],
    locked_entities: Sequence[EntityRecord],
    router: LLMRouter,
    model_name: str,
    effort_name: str,
    source_lang: str,
    target_lang: str,
    max_retries: int,
    report: TranslateRunReport,
    retry_depth: int,
    exc: GuardrailViolationError,
    retry_backoff_sec: float = 0.5,
) -> None:
    if retry_depth < max_retries:
        hint = "; ".join(i.message for i in exc.report.errors[:3])
        if len(nodes) > 1:
            report.retry_splits += 1
            mid = len(nodes) // 2
            left = nodes[:mid]
            right = nodes[mid:]
            _translate_chunk_recursive(
                db=db,
                book_id=book_id,
                nodes=left,
                locked_entities=locked_entities,
                router=router,
                model_name=model_name,
                effort_name=effort_name,
                source_lang=source_lang,
                target_lang=target_lang,
                max_retries=max_retries,
                report=report,
                retry_depth=retry_depth + 1,
                retry_hint=hint,
                retry_backoff_sec=retry_backoff_sec,
            )
            _translate_chunk_recursive(
                db=db,
                book_id=book_id,
                nodes=right,
                locked_entities=locked_entities,
                router=router,
                model_name=model_name,
                effort_name=effort_name,
                source_lang=source_lang,
                target_lang=target_lang,
                max_retries=max_retries,
                report=report,
                retry_depth=retry_depth + 1,
                retry_hint=hint,
                retry_backoff_sec=retry_backoff_sec,
            )
        else:
            _translate_chunk_recursive(
                db=db,
                book_id=book_id,
                nodes=nodes,
                locked_entities=locked_entities,
                router=router,
                model_name=model_name,
                effort_name=effort_name,
                source_lang=source_lang,
                target_lang=target_lang,
                max_retries=max_retries,
                report=report,
                retry_depth=retry_depth + 1,
                retry_hint=hint,
                retry_backoff_sec=retry_backoff_sec,
            )
        return

    _mark_chunk_failed(
        db=db,
        nodes=nodes,
        model_name=model_name,
        effort_name=effort_name,
        report=report,
        exc=exc,
    )


def run_translation(
    db: BookDB,
    book_id: str,
    config: FolioConfig,
    router: LLMRouter,
    *,
    chapter: int | None = None,
    only_failed: bool = False,
    force_rerun: bool | None = None,
    min_batch_chars: int | None = None,
    max_batch_chars: int | None = None,
    max_retries: int | None = None,
    retry_backoff_sec: float = 0.5,
) -> TranslateRunReport:
    """Execute chapter-scoped terminology-locked translation via shared batch protocol.

    - Default (`chapter=None, only_failed=False`): translates all untranslated active nodes.
    - `--only-failed`: translates only nodes currently marked `status='failed'`.
    - `--chapter <n>` (with `only_failed=False`): defaults `force_rerun=True` so upgrading a
      chapter's model re-translates that chapter and updates provenance without touching others.
    """
    route = config.slots.translate
    if not route.enabled or not route.model or not route.effort:
        raise ConfigError("Translation slot 'translate' is disabled ('off'); enable it to run.")

    min_c = min_batch_chars if min_batch_chars is not None else config.translate.min_batch_chars
    max_c = max_batch_chars if max_batch_chars is not None else config.translate.max_batch_chars
    retries = max_retries if max_retries is not None else config.translate.max_retries
    include_translated = (
        force_rerun if force_rerun is not None else (chapter is not None and not only_failed)
    )

    # Claim candidate nodes through shared `fetch_batch` protocol
    claimed = fetch_batch(
        db,
        book_id,
        "translate",
        batch_size=100_000,
        chapter_idx=chapter,
        only_failed=only_failed,
        include_translated=include_translated,
        enforce_glossary=config.translate.glossary_enabled,
    )
    claimed_ids = [item["node_id"] for item in claimed["items"]]
    nodes_by_id = {n.node_id: n for n in db.list_ir_nodes(book_id, include_stripped=False)}
    target_nodes = [nodes_by_id[nid] for nid in claimed_ids if nid in nodes_by_id]

    locked_entities = (
        db.list_entities(book_id, locked=True) if config.translate.glossary_enabled else []
    )

    by_chapter: dict[int, list[IRNode]] = defaultdict(list)
    for node in target_nodes:
        by_chapter[node.chapter_idx].append(node)

    report = TranslateRunReport(
        book_id=book_id,
        model_used=route.model,
        effort_used=route.effort,
    )

    try:
        for ch_idx in sorted(by_chapter.keys()):
            report.chapters_processed.append(ch_idx)
            chunks = chunk_chapter_nodes(
                by_chapter[ch_idx],
                min_chars=min_c,
                max_chars=max_c,
            )
            report.initial_batches += len(chunks)
            for chunk in chunks:
                _translate_chunk_recursive(
                    db=db,
                    book_id=book_id,
                    nodes=chunk,
                    locked_entities=locked_entities,
                    router=router,
                    model_name=route.model,
                    effort_name=route.effort,
                    source_lang=config.translate.source_lang,
                    target_lang=config.translate.target_lang,
                    max_retries=retries,
                    report=report,
                    retry_backoff_sec=retry_backoff_sec,
                )
    except _FatalAuthAbort:
        # Stop immediately across all remaining chapters/chunks on 401/403 auth errors
        pass

    return report
