"""Micro-batch claim (`fetch_batch`) and commit (`commit_batch`) API for Agent/LLM routing."""

from __future__ import annotations

import hashlib
from typing import Any, Literal

from folio.align.md_repair import commit_repair_batch, fetch_repair_batch
from folio.core.db import BookDB
from folio.core.ir import (
    EntityContextSample,
    EntityOccurrence,
    EntityRecord,
)
from folio.core.validators import (
    GuardrailViolationError,
    entity_matches_text,
    trigger_matches_text,
    validate_translation_batch,
)
from folio.ingest.cleaner import commit_clean_batch, fetch_clean_batch
from folio.xray.disambiguate import disambiguate_book_entities, extract_surname_key
from folio.xray.notability import is_common_knowledge_entity

BatchTaskType = Literal[
    "clean_patch",
    "entity_extract",
    "entity_arbiter",
    "xray_cards",
    "translate",
    "repair_translation",
]


def _make_batch_id(book_id: str, task_type: str, keys: list[str]) -> str:
    digest = hashlib.sha1(f"{book_id}:{task_type}:{','.join(keys)}".encode()).hexdigest()[:12]
    return f"batch_{task_type}_{digest}"


def _build_snippet(text: str, needle: str, radius: int = 45) -> str:
    idx = text.find(needle)
    if idx < 0:
        return text[: radius * 2]
    start = max(0, idx - radius)
    end = min(len(text), idx + len(needle) + radius)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(text) else ""
    return f"{prefix}{text[start:end]}{suffix}"


def _collect_document_context_samples(
    ent: EntityRecord,
    ordered_nodes: list[Any],
    *,
    spoiler_free: bool,
    max_debut_snippets: int = 4,
    max_full_snippets: int = 6,
) -> tuple[list[dict[str, Any]], int | None, list[int], list[str]]:
    """Gather spoiler-aware in-document context snippets and debut-safe aliases.

    - `spoiler_free=True`: strictly limits returned snippets, aliases, and appearance_chapters
      to the entity's debut chapter so downstream card drafting cannot leak later twists.
    - `spoiler_free=False`: samples chronologically across the full book to help untangle
      fragmented timelines, aliases, and character relationships.
    """
    pinned_surface_by_node: dict[str, str] = {}
    for occ in ent.occurrences:
        pinned_surface_by_node.setdefault(occ.node_id, occ.surface)

    surface_forms = sorted(
        [f for f in ent.all_surface_forms() if len(f) >= 2],
        key=len,
        reverse=True,
    )
    hits: list[tuple[int, str, str]] = []  # (chapter_idx, node_id, snippet)
    seen_nodes: set[str] = set()
    for node in ordered_nodes:
        txt = node.active_text
        if not txt.strip():
            continue
        surface = pinned_surface_by_node.get(node.node_id)
        if not surface:
            for form in surface_forms:
                m = trigger_matches_text(form, txt)
                if m is not None:
                    surface = txt[m.start() : m.end()]
                    break
            if not surface:
                continue
        if node.node_id in seen_nodes:
            continue
        seen_nodes.add(node.node_id)
        hits.append((node.chapter_idx, node.node_id, _build_snippet(txt, surface, radius=80)))

    chapter_candidates: set[int] = {ch for ch, _, _ in hits}
    chapter_candidates.update(o.chapter_idx for o in ent.occurrences if o.chapter_idx > 0)
    if not chapter_candidates:
        chapter_candidates.update(c.chapter_idx for c in ent.context_samples if c.chapter_idx > 0)
    appearance_chapters = sorted(chapter_candidates)
    first_ch = appearance_chapters[0] if appearance_chapters else None

    # Compute spoiler-safe aliases (only aliases actually revealed in the debut chapter)
    if spoiler_free and first_ch is not None:
        debut_blob = "\n".join(
            n.active_text for n in ordered_nodes if n.chapter_idx == first_ch and n.active_text
        )
        debut_occ_surfaces = {
            o.surface.strip() for o in ent.occurrences if o.chapter_idx == first_ch and o.surface
        }
        safe_aliases = [
            a
            for a in ent.aliases
            if a.strip()
            and (
                a.strip() in debut_occ_surfaces
                or (debut_blob and trigger_matches_text(a.strip(), debut_blob) is not None)
            )
        ]
    else:
        safe_aliases = list(ent.aliases)

    exposed_chapters = (
        [first_ch] if (spoiler_free and first_ch is not None) else appearance_chapters
    )

    if not hits:
        fallback = list(ent.context_samples)
        if spoiler_free and first_ch is not None:
            fallback = [c for c in fallback if c.chapter_idx == first_ch]
        limit = max_debut_snippets if spoiler_free else max_full_snippets
        return (
            [c.model_dump() for c in fallback[:limit]],
            first_ch,
            exposed_chapters,
            safe_aliases,
        )

    if spoiler_free and first_ch is not None:
        selected = [h for h in hits if h[0] == first_ch][:max_debut_snippets]
    else:
        if len(hits) <= max_full_snippets:
            selected = hits
        else:
            # Spread across earliest, middle, and latest mentions (prefer distinct chapters)
            by_ch: list[tuple[int, str, str]] = []
            seen_ch: set[int] = set()
            for h in hits:
                if h[0] not in seen_ch:
                    by_ch.append(h)
                    seen_ch.add(h[0])
            pool = by_ch if len(by_ch) >= max_full_snippets else hits
            step = (len(pool) - 1) / float(max_full_snippets - 1)
            idxs = [round(i * step) for i in range(max_full_snippets)]
            selected = [pool[i] for i in dict.fromkeys(idxs)]

    snippets = [
        {"node_id": nid, "chapter_idx": ch, "snippet": snip}
        for ch, nid, snip in selected
    ]
    return snippets, first_ch, exposed_chapters, safe_aliases


def fetch_batch(
    db: BookDB,
    book_id: str,
    task_type: BatchTaskType,
    *,
    batch_size: int = 20,
    chapter_idx: int | None = None,
    offset: int = 0,
    only_failed: bool = False,
    include_translated: bool = False,
    min_chars: int | None = None,
    max_chars: int | None = None,
    enforce_glossary: bool = True,
    skip_common_entities: bool = True,
    common_sitelinks_threshold: int = 80,
    xray_mode: str = "wikidata",
    spoiler_free: bool = True,
) -> dict[str, Any]:
    """Claim a bounded micro-batch of work from SQLite for an external Agent or LLM router."""
    book = db.get_book(book_id)
    if book is None:
        raise ValueError(f"Book not found: {book_id}")

    if task_type == "clean_patch":
        return fetch_clean_batch(
            db,
            book_id,
            batch_size=batch_size,
            chapter_idx=chapter_idx,
            offset=offset,
        )

    if task_type == "entity_extract":
        nodes = [
            n
            for n in db.list_ir_nodes(book_id, include_stripped=False, chapter_idx=chapter_idx)
            if n.node_type in {"paragraph", "blockquote", "list_item", "heading"} and n.text.strip()
        ]
        slice_nodes = nodes[offset : offset + batch_size]
        items = [
            {
                "node_id": n.node_id,
                "chapter_idx": n.chapter_idx,
                "chapter_title": n.chapter_title,
                "node_type": n.node_type,
                "text": n.active_text,
            }
            for n in slice_nodes
        ]
        return {
            "batch_id": _make_batch_id(book_id, task_type, [i["node_id"] for i in items]),
            "book_id": book_id,
            "task_type": task_type,
            "slot": "entity_extract",
            "xray_mode": xray_mode,
            "spoiler_free": spoiler_free,
            "total_available": len(nodes),
            "items": items,
        }

    if task_type == "entity_arbiter":
        conflicted = db.list_entities(book_id, needs_arbitration=True)
        grouped: dict[str, list[dict[str, Any]]] = {}
        for ent in conflicted:
            gid = ent.conflict_group or f"single:{ent.entity_id}"
            grouped.setdefault(gid, []).append(
                {
                    "entity_id": ent.entity_id,
                    "canonical_name": ent.canonical_name,
                    "source_name": ent.source_name,
                    "aliases": ent.aliases,
                    "surname_key": ent.surname_key,
                    "context_samples": [c.model_dump() for c in ent.context_samples],
                    "occurrences": [o.model_dump() for o in ent.occurrences],
                }
            )
        group_keys = sorted(grouped.keys())[offset : offset + batch_size]
        items = [{"conflict_group": gk, "candidates": grouped[gk]} for gk in group_keys]
        return {
            "batch_id": _make_batch_id(book_id, task_type, group_keys),
            "book_id": book_id,
            "task_type": task_type,
            "slot": "entity_arbiter",
            "total_available": len(grouped),
            "items": items,
        }

    if task_type == "xray_cards":
        is_doc_mode = xray_mode == "document"
        entities = [
            e
            for e in db.list_entities(book_id)
            if not e.needs_arbitration
            and not e.skip_xray
            and (
                is_doc_mode
                or not (
                    skip_common_entities
                    and is_common_knowledge_entity(
                        e,
                        book_title=book.title,
                        sitelinks_threshold=common_sitelinks_threshold,
                    )
                )
            )
            and not e.summary.strip()
        ]
        slice_ents = entities[offset : offset + batch_size]
        ordered_nodes = (
            [
                n
                for n in db.list_ir_nodes(book_id, include_stripped=False)
                if n.node_type in {"paragraph", "blockquote", "list_item", "heading"}
            ]
            if is_doc_mode
            else []
        )
        items = []
        for e in slice_ents:
            if is_doc_mode:
                samples, first_ch, app_chs, safe_aliases = _collect_document_context_samples(
                    e, ordered_nodes, spoiler_free=spoiler_free
                )
            else:
                samples = [c.model_dump() for c in e.context_samples[:3]]
                app_chs = sorted({o.chapter_idx for o in e.occurrences})
                first_ch = app_chs[0] if app_chs else None
                safe_aliases = list(e.aliases)
            items.append(
                {
                    "entity_id": e.entity_id,
                    "canonical_name": e.canonical_name,
                    "source_name": e.source_name,
                    "aliases": safe_aliases,
                    "entity_type": e.entity_type,
                    "wikidata_qid": "" if is_doc_mode else e.wikidata_qid,
                    "lifespan": "" if is_doc_mode else e.lifespan,
                    "disambiguation_note": (
                        "" if (is_doc_mode and spoiler_free) else e.disambiguation_note
                    ),
                    "first_chapter_idx": first_ch,
                    "appearance_chapters": app_chs,
                    "context_samples": samples,
                }
            )
        return {
            "batch_id": _make_batch_id(book_id, task_type, [i["entity_id"] for i in items]),
            "book_id": book_id,
            "task_type": task_type,
            "slot": "xray_cards",
            "xray_mode": xray_mode,
            "spoiler_free": spoiler_free,
            "context_scope": (
                ("debut_only" if spoiler_free else "full_book") if is_doc_mode else "standard"
            ),
            "total_available": len(entities),
            "items": items,
        }

    if task_type == "repair_translation":
        return fetch_repair_batch(
            db,
            book_id,
            chapter_idx=chapter_idx,
            include_translated=include_translated,
            offset=offset,
            batch_size=batch_size,
        )

    if task_type == "translate":
        translatable_types = {
            "heading",
            "paragraph",
            "blockquote",
            "list_item",
            "footnote_def",
            "image",
        }
        all_chapter_nodes = [
            n
            for n in db.list_ir_nodes(book_id, include_stripped=False, chapter_idx=chapter_idx)
            if n.node_type in translatable_types and n.text.strip()
        ]
        if only_failed:
            nodes = [n for n in all_chapter_nodes if n.status == "failed"]
        elif include_translated:
            nodes = all_chapter_nodes
        else:
            nodes = [n for n in all_chapter_nodes if n.translated_text is None]

        remaining = nodes[offset:]
        if max_chars is not None and remaining:
            slice_nodes = []
            acc_chars = 0
            target_ch = remaining[0].chapter_idx
            floor_chars = min_chars if min_chars is not None else 0
            for node in remaining:
                if node.chapter_idx != target_ch:
                    break
                n_len = len(node.text)
                if (
                    slice_nodes
                    and acc_chars + n_len > max_chars
                    and (acc_chars >= floor_chars or acc_chars > 0)
                ):
                    break
                slice_nodes.append(node)
                acc_chars += n_len
                if len(slice_nodes) >= batch_size:
                    break
        else:
            slice_nodes = remaining[:batch_size]

        locked_ents = db.list_entities(book_id, locked=True) if enforce_glossary else []
        combined_text = "\n".join(n.text for n in slice_nodes)
        matched_locked = [
            e for e in locked_ents if entity_matches_text(e, combined_text) is not None
        ]

        anchor_map: dict[str, str] = {}
        items = []
        for idx, n in enumerate(slice_nodes, start=1):
            anchor = f"P{idx:04d}"
            anchor_map[anchor] = n.node_id
            items.append(
                {
                    "anchor": anchor,
                    "node_id": n.node_id,
                    "chapter_idx": n.chapter_idx,
                    "node_type": n.node_type,
                    "text": n.text,
                }
            )
        glossary = [
            {
                "entity_id": e.entity_id,
                "source_name": e.source_name,
                "aliases": e.aliases,
                "canonical_name": e.canonical_name,
            }
            for e in matched_locked
        ]
        return {
            "batch_id": _make_batch_id(book_id, task_type, [i["node_id"] for i in items]),
            "book_id": book_id,
            "task_type": task_type,
            "slot": "translate",
            "total_available": len(nodes),
            "char_count": sum(len(n.text) for n in slice_nodes),
            "anchor_map": anchor_map,
            "glossary": glossary,
            "items": items,
        }

    raise ValueError(f"Unsupported batch task_type: {task_type!r}")


def commit_batch(
    db: BookDB,
    book_id: str,
    task_type: BatchTaskType,
    payload: dict[str, Any],
    *,
    model_used: str = "",
    effort_used: str = "",
    enforce_glossary: bool = True,
) -> dict[str, Any]:
    """Validate and commit a completed micro-batch payload back to SQLite BookIR."""
    book = db.get_book(book_id)
    if book is None:
        raise ValueError(f"Book not found: {book_id}")

    if task_type == "clean_patch":
        return commit_clean_batch(
            db,
            book_id,
            payload,
            model_used=model_used,
            effort_used=effort_used,
        )

    if task_type == "entity_extract":
        raw_entities = payload.get("entities")
        if not isinstance(raw_entities, list):
            raise ValueError("entity_extract payload must contain an 'entities' list")

        nodes_by_id = {n.node_id: n for n in db.list_ir_nodes(book_id, include_stripped=False)}
        existing_map = {e.entity_id: e for e in db.list_entities(book_id)}
        to_upsert_map: dict[str, EntityRecord] = {}

        for item in raw_entities:
            canonical = str(item["canonical_name"]).strip()
            source_name = str(item.get("source_name") or "").strip()
            entity_type = item.get("entity_type") or "person"
            raw_key = f"{book_id}:{canonical.lower()}:{source_name.lower()}".encode()
            eid = str(
                item.get("entity_id") or f"ent_{hashlib.sha1(raw_key).hexdigest()[:10]}"
            )
            prev = to_upsert_map.get(eid) or existing_map.get(eid)

            aliases = list(prev.aliases) if prev else []
            for a in item.get("aliases") or []:
                s = str(a).strip()
                if s and s not in aliases:
                    aliases.append(s)

            occurrences = list(prev.occurrences) if prev else []
            samples = list(prev.context_samples) if prev else []
            seen_occ = {(o.node_id, o.surface) for o in occurrences}

            for raw_occ in item.get("occurrences") or []:
                nid = str(raw_occ["node_id"])
                surface = str(raw_occ.get("surface") or canonical).strip()
                node = nodes_by_id.get(nid)
                ch_idx = int(raw_occ.get("chapter_idx", node.chapter_idx if node else 0))
                if (nid, surface) not in seen_occ:
                    seen_occ.add((nid, surface))
                    occurrences.append(
                        EntityOccurrence(node_id=nid, chapter_idx=ch_idx, surface=surface)
                    )
                    if node is not None and len(samples) < 5:
                        samples.append(
                            EntityContextSample(
                                node_id=nid,
                                chapter_idx=ch_idx,
                                snippet=_build_snippet(node.active_text, surface),
                            )
                        )

            for raw_sample in item.get("context_samples") or []:
                samples.append(EntityContextSample.model_validate(raw_sample))

            # Never overwrite a locked entity's curated canonical name
            final_canonical = prev.canonical_name if (prev and prev.locked) else canonical
            final_source = (
                prev.source_name if (prev and prev.locked and prev.source_name) else source_name
            )
            surname_key = str(item.get("surname_key") or "").strip() or extract_surname_key(
                final_canonical, source_name=final_source, entity_type=entity_type
            )

            raw_skip_xray = item.get("skip_xray")
            skip_xray = (
                bool(raw_skip_xray)
                if raw_skip_xray is not None
                else (prev.skip_xray if prev else False)
            )
            to_upsert_map[eid] = EntityRecord(
                entity_id=eid,
                book_id=book_id,
                canonical_name=final_canonical,
                source_name=final_source,
                aliases=aliases,
                entity_type=entity_type,
                surname_key=surname_key,
                conflict_group=prev.conflict_group if prev else "",
                needs_arbitration=prev.needs_arbitration if prev else False,
                locked=prev.locked if prev else False,
                skip_xray=skip_xray,
                sitelinks_count=prev.sitelinks_count if prev else 0,
                wikidata_qid=str(
                    item.get("wikidata_qid") or (prev.wikidata_qid if prev else "")
                ),
                lifespan=str(item.get("lifespan") or (prev.lifespan if prev else "")),
                summary=str(item.get("summary") or (prev.summary if prev else "")),
                context_samples=samples[:8],
                disambiguation_note=str(
                    item.get("disambiguation_note")
                    or (prev.disambiguation_note if prev else "")
                ),
                occurrences=occurrences,
                status=prev.status if prev else "extracted",
                model_used=model_used,
                effort_used=effort_used,
            )

        to_upsert = list(to_upsert_map.values())
        db.upsert_entities(to_upsert)
        clustered, conflicts = disambiguate_book_entities(db, book_id)
        return {
            "task_type": task_type,
            "committed_entities": len(to_upsert),
            "total_entities": len(clustered),
            "conflict_groups": conflicts,
        }

    if task_type == "entity_arbiter":
        resolutions = payload.get("resolutions")
        if not isinstance(resolutions, list):
            raise ValueError("entity_arbiter payload must contain a 'resolutions' list")
        updated_count = 0
        for res in resolutions:
            eid = str(res["entity_id"])
            ent = db.get_entity(eid)
            if ent is None or ent.book_id != book_id:
                raise ValueError(f"Unknown entity_id in arbitration commit: {eid}")
            if "canonical_name" in res and str(res["canonical_name"]).strip():
                ent.canonical_name = str(res["canonical_name"]).strip()
            if "source_name" in res:
                ent.source_name = str(res["source_name"]).strip()
            if "aliases" in res and isinstance(res["aliases"], list):
                ent.aliases = [str(a).strip() for a in res["aliases"] if str(a).strip()]
            if "disambiguation_note" in res:
                ent.disambiguation_note = str(res["disambiguation_note"]).strip()
            if "summary" in res and str(res["summary"]).strip():
                ent.summary = str(res["summary"]).strip()
            if "wikidata_qid" in res:
                ent.wikidata_qid = str(res["wikidata_qid"]).strip()
            if "lifespan" in res:
                ent.lifespan = str(res["lifespan"]).strip()
            if "occurrences" in res and isinstance(res["occurrences"], list):
                ent.occurrences = [EntityOccurrence.model_validate(o) for o in res["occurrences"]]
            ent.needs_arbitration = False
            if res.get("locked"):
                ent.locked = True
                ent.status = "locked"
            else:
                ent.status = "resolved"
            ent.model_used = model_used
            ent.effort_used = effort_used
            db.upsert_entities([ent])
            updated_count += 1
        return {"task_type": task_type, "resolved_entities": updated_count}

    if task_type == "xray_cards":
        cards = payload.get("cards")
        if not isinstance(cards, list):
            raise ValueError("xray_cards payload must contain a 'cards' list")
        updated_count = 0
        for card in cards:
            eid = str(card["entity_id"])
            ent = db.get_entity(eid)
            if ent is None or ent.book_id != book_id:
                raise ValueError(f"Unknown entity_id in xray_cards commit: {eid}")
            if "summary" in card:
                ent.summary = str(card["summary"]).strip()
            if "lifespan" in card and str(card["lifespan"]).strip():
                ent.lifespan = str(card["lifespan"]).strip()
            if "wikidata_qid" in card and str(card["wikidata_qid"]).strip():
                ent.wikidata_qid = str(card["wikidata_qid"]).strip()
            ent.model_used = model_used
            ent.effort_used = effort_used
            db.upsert_entities([ent])
            updated_count += 1
        return {"task_type": task_type, "updated_cards": updated_count}

    if task_type == "repair_translation":
        return commit_repair_batch(
            db,
            book_id,
            payload,
            model_used=model_used,
            effort_used=effort_used,
            enforce_glossary=enforce_glossary,
        )

    if task_type == "translate":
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
                    raise ValueError(
                        f"Translation for anchor {anchor!r} must be a string, "
                        f"got {type(text).__name__}"
                    )
                nid = anchor_map.get(anchor)
                resolved[str(nid) if nid is not None else f"__unknown_anchor__:{anchor}"] = text
            raw_translations = resolved
            if expected_ids is None:
                expected_ids = list(anchor_map.values())

        if not isinstance(raw_translations, dict):
            raise ValueError(
                "translate payload must contain 'translations' {node_id: text} "
                "or 'anchor_map' + 'translations_by_anchor'"
            )
        for nid_k, val_v in raw_translations.items():
            if not isinstance(val_v, str):
                raise ValueError(
                    f"Translation for node_id {nid_k!r} must be a string, "
                    f"got {type(val_v).__name__}"
                )
        if not isinstance(expected_ids, list) or not expected_ids:
            raise ValueError(
                "translate payload must include non-empty 'expected_node_ids' or 'anchor_map' "
                "to enforce anti-truncation closure"
            )
        node_ids_to_check = list(expected_ids)
        input_nodes = []
        for nid in node_ids_to_check:
            node = db.get_ir_node(str(nid))
            if node is None or node.book_id != book_id:
                raise ValueError(f"Unknown node_id in translation batch: {nid}")
            input_nodes.append(node)

        locked_entities = db.list_entities(book_id, locked=True) if enforce_glossary else []
        report = validate_translation_batch(input_nodes, raw_translations, locked_entities)
        if not report.ok:
            raise GuardrailViolationError(
                "Translation batch failed deterministic validation (shrink batch and retry): "
                + "; ".join(i.message for i in report.errors),
                report=report,
            )

        db.update_node_translations(
            raw_translations,
            model_used=model_used,
            effort_used=effort_used,
        )
        return {
            "task_type": task_type,
            "translated_nodes": len(raw_translations),
            "validation": report.model_dump(),
        }

    raise ValueError(f"Unsupported batch task_type: {task_type!r}")
