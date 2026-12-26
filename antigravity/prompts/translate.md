# Task Template: `translate`

## Objective
1. **Standard Translation (`task_type="translate"`)**: Translate chapter micro-batches (including non-empty illustration captions) with 100% paragraph anchor preservation and 100% adherence to locked terminology.
2. **Existing Markdown Repair (`task_type="repair_translation"`)**: Align and reorder an existing (potentially misordered) Chinese Markdown translation against the ordered scanned-PDF source skeleton, reusing accurate passages and filling any omitted paragraphs under strict anchor closure.

## Hard Guardrails
1. For standard translation, claim batches via `book_fetch_batch(slug, task_type="translate", chapter_idx=..., max_chars=...)` (use the configured `translate.max_batch_chars`; default `2500` suits CJK, while Latin/European scripts such as French/English/German benefit from `6000–8000`).
   For Markdown repair (after `folio align prepare`), claim one section at a time via `book_fetch_batch(slug, task_type="repair_translation", chapter_idx=...)` which returns ordered source `items[]` plus candidate `md_window[]`.
2. Output a translation for EVERY item preserving exact anchor IDs (`P0001`, `P0002`, ...): zero omissions, zero merges, zero extra anchors.
3. For every locked term in `glossary` (if any), use its exact `canonical_name` verbatim wherever its trigger appears in the source paragraph.
4. **Formatting, Escaping & Verse Hygiene** (enforced by `validate_translation_batch`):
   - **NEVER** double-escape newlines or emit visible literal `\n`, `/n`, `\r`, `\t`, Markdown (`**`, `` ` ``), or `[P0001]` anchors in translated strings.
   - For poetry, couplets, songs, and epigrams (especially inside footnotes or inline prose quotes), separate verse lines clearly with **` / `** (e.g. `诗句一 / 诗句二 / 诗句三`) so lines never collapse into an unreadable block of text and never leak literal `\n` or bloat compact footnote popups. For multi-paragraph footnotes, separate prose paragraphs with genuine blank lines (`\n\n`), which `folio` compiles into clean `<p>` blocks (and genuine single `\n` into `<br/>` when explicit multi-line layout is required).
   - Silently strip stray OCR footnote markers (e.g. unlinked `*`, `^`, `'`) and keep recurring non-locked titles, currencies, and year numeral formats consistent across chapters.
   - Preserve every `[[FN:<label>]]` footnote placeholder verbatim when present in source text.
5. Submit via `book_commit_batch(slug, task_type="translate" | "repair_translation", payload={"anchor_map": ..., "translations_by_anchor": {...}}, model_used=..., effort_used=...)`.
6. If `book_commit_batch` returns `ok: false` (truncation, `TRANSLATION_LITERAL_ESCAPE`, or `LOCKED_TERM_VIOLATION`), inspect `report.issues`, fix or halve the failing batch, and retry (up to 2 splits). Never skip failed paragraphs silently.
