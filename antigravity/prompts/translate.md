# Task Template: `translate`

## Objective
1. **Standard Translation (`task_type="translate"`)**: Translate chapter micro-batches (including non-empty illustration captions) with 100% paragraph anchor preservation and 100% adherence to locked terminology.
2. **Existing Markdown Repair (`task_type="repair_translation"`)**: Align and reorder an existing (potentially misordered) Chinese Markdown translation against the ordered scanned-PDF source skeleton, reusing accurate passages and filling any omitted paragraphs under strict anchor closure.

## Hard Guardrails
1. For standard translation, claim batches via `book_fetch_batch(slug, task_type="translate", chapter_idx=..., max_chars=2500)`.
   For Markdown repair (after `folio align prepare`), claim one section at a time via `book_fetch_batch(slug, task_type="repair_translation", chapter_idx=...)` which returns ordered source `items[]` plus candidate `md_window[]`.
2. Output a translation for EVERY item preserving exact anchor IDs (`P0001`, `P0002`, ...): zero omissions, zero merges, zero extra anchors.
3. For every locked term in `glossary` (if any), use its exact `canonical_name` verbatim wherever its trigger appears in the source paragraph.
4. Submit via `book_commit_batch(slug, task_type="translate" | "repair_translation", payload={"anchor_map": ..., "translations_by_anchor": {...}}, model_used=..., effort_used=...)`.
5. If `book_commit_batch` returns `ok: false` (truncation or `LOCKED_TERM_VIOLATION`), inspect `report.issues`, halve the failing batch, and retry (up to 2 splits). Never skip failed paragraphs silently.
