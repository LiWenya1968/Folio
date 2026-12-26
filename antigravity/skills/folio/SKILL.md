---
name: folio
description: >-
  Orchestrate the end-to-end humanities ebook compilation pipeline (EPUB, digital PDF,
  or scanned PDF -> SQLite BookIR -> Wikidata X-Ray & terminology-locked translation ->
  touch-friendly EPUB 3). Use whenever the user wants to convert, repair, translate,
  or enrich a book with X-Ray popups using folio.
---

# folio Master Orchestrator Skill

Follow this deterministic workflow whenever compiling, repairing, or translating a book with `folio`.

## Step 0: Resolve Active Routing Configuration
1. Run `folio config resolve` (via `run_command`) to obtain the merged configuration (`preset`, `features`, the 7 `slots`, `ocr`, `emit`, `xray`, `translate`).
   - Two independent feature switches are completely decoupled from model presets (`eco` / `balanced` / `max`):
     - `translate.glossary_enabled` (default `true`): controls terminology locking (entity extraction, Wikidata grounding, same-surname disambiguation, and locked-term translation).
     - `xray.enabled` (default `false`): optional toggle for reader-facing `xray_cards`, inline `.xray-btn` popups, and back-of-book `xray_index.xhtml`. Supports two modes via `xray.mode`:
       - `"wikidata"` (default): queries Wikidata for humanities/history works and skips household names.
       - `"document"`: strictly in-document X-Ray for original fiction / messy manuscripts — automatically skips Wikidata and household-name filtering, drafts cards strictly from book text (`xray.spoiler_free = true` debut-only vs `false` full-book synthesis), and builds a multi-chapter appearance index with aliases.
2. Map each enabled slot's `model:effort` route to the matching decoupled subagent in `agents/`:
   - `off` → **Skip this slot completely.**
   - `gemini-4-helium` (or Fast/Flash) `low` / `minimal` / `none` → `tier-helium-low` (pass `Model="Gemini Helium (Low)"` when available in `invoke_subagent`)
   - `gemini-4-helium` (or Fast/Flash) `medium` → `tier-helium-medium` (pass `Model="Gemini Helium (Medium)"`)
   - `gemini-4-helium` (or Fast/Flash) `high` / `extra` → `tier-helium-high` (pass `Model="Gemini Helium (High)"` or `"Gemini Helium (XHigh)"` for `extra`)
   - `gemini-4-neon` / `gemini-4-carbon` / Claude `medium` or `low` → `tier-neon-medium`
   - `gemini-4-neon` / `gemini-4-carbon` / Claude `high` or `extra` or `max` → `tier-neon-high`
3. Pair every subagent invocation with the corresponding model-independent task template from `prompts/<slot>.md`. Never duplicate heavy batch text or bulk PNGs into the main coordinator context.

## Step 1: Initialize & Ingest (`book_init_and_sample`)
1. Call `book_init_and_sample(source_path, workspace, page_ranges=..., exclude_pages=...)` via the `folio` MCP server.
   - For multi-work anthologies, pass 1-based `page_ranges` (e.g. `"15-120,201-210"`) and/or `exclude_pages`; the scope is persisted in `BookIR` and inherited by preview/OCR stages.
   - **EPUB**: Dead print-book TOCs and duplicate inline TOCs are stripped; footnotes, chapters, and all illustrations (`<img>`, `<figure>`, `<svg><image>`, full-page plates) land in `book.sqlite` and `assets/`.
   - **Digital PDF**: Text-layer quality is checked; running headers, monotonic page numbers, superscript footnotes (1:1 closed), and embedded illustrations are extracted.
   - **Scanned / Pseudo-Text PDF** (`needs_scan_pipeline: true`): Uniform sample PNGs are rendered within the selected page scope for visual layout scouting.

## Step 2: Scanned PDF Multi-Zone Layout, Fast OCR & Reconstruction (Only if `needs_scan_pipeline: true`)
1. Delegate `layout_scout` slot (with `prompts/layout_scout.md`) to inspect sampled PNGs and call `book_preview_crop`.
   - **Vision batching rule**: Never send >8–10 images to one vision subagent call; for wider anthology scouting (e.g. 24–40 pages), split into parallel batches of ≤8 images and require per-page visual evidence so the subagent always reads every PNG.
   - When a book mixes layouts (e.g. two-tier body + single-tier afterword), encode per-range overrides in `crop_spec.zones[]`.
2. Delegate `ocr_fallback` vision subagent (`prompts/ocr_fallback.md` Part A) to autonomously verify numbered red-box preview PNGs across all zones before launching full OCR.
3. Call `book_run_crop_and_ocr(slug, workspace, replace_scope=...)` to run zoned OpenCV preprocessing, multiprocess CPU-tuned Apache-2.0 `PP-OCRv6 medium` (`use_cls=False`, `enable_cpu_mem_arena=True`), page-level `ocr_pages.jsonl` resume checkpointing, scan illustration cropping, and deterministic geometric chapter/paragraph reconstruction (`skeleton.json`).
4. If `needs_vlm_fix_count > 0` and `ocr_fallback` slot is enabled, delegate `ocr_fallback` subagent (`prompts/ocr_fallback.md` Part B) to fix flagged low-confidence slices.

## Step 3: Zero-Tampering Cleaning Patches (If `clean_patch` enabled)
1. Delegate `clean_patch` slot (`prompts/clean_patch.md`) via `book_fetch_batch` / `book_commit_batch`.
2. Only structured patches (`MERGE`/`SPLIT`/`DROP_NOISE`/`LINK_FOOTNOTE`) are accepted; `validators.py` enforces zero non-whitespace character tampering.

## Step 4: Entity Extraction, Grounding & Optional X-Ray Cards
1. Check `features.entity_pipeline_enabled` (`translate.glossary_enabled || xray.enabled`):
   - If `false`, **skip Step 4 completely** and proceed directly to Step 5 (MCP `book_fetch_batch` / `book_ground_entities` will also short-circuit with `skipped: true`).
2. Otherwise: delegate `entity_extract` → call `book_ground_entities` (automatically skips Wikidata when `xray.mode == "document"`) → delegate `entity_arbiter` if `needs_arbitration > 0` → call `book_export_review` for zero-token human locking in **Folio**.
3. Delegate `xray_cards` **ONLY if `xray.enabled` is `true`** (and `slots.xray_cards` is not `off`). In `document` mode, `book_fetch_batch(task_type="xray_cards")` automatically scopes context snippets by `xray.spoiler_free`. When `xray.enabled` is `false` (default), skip `xray_cards` completely.

## Step 5: Terminology-Locked Translation OR Existing Markdown Repair
- **Standard translation**: Delegate `translate` slot (`prompts/translate.md`) via `book_fetch_batch(task_type="translate")` / `book_commit_batch` (or headless `folio run translate <slug>`). Locked terminology is enforced when `translate.glossary_enabled` is `true`; pass `--no-glossary` or set `translate.glossary_enabled = false` for free translation without entity locking. For Latin/European source languages (e.g. `fr`/`en`/`de`), set `translate.source_lang` and `xray.source_lang` accordingly and raise `translate.max_batch_chars` to `6000–8000` to avoid tiny over-fragmented batches. Image captions are translated automatically alongside body paragraphs.
- **Reuse & repair misordered Markdown translation**: Run `folio align prepare <slug> <existing.md> --workspace .` to generate `section_alignment.json`, then delegate `translate` slot using `book_fetch_batch(task_type="repair_translation")` / `book_commit_batch(task_type="repair_translation")` section-by-section to reorder/reuse old translations and fill gaps under anchor closure.

## Step 6: Compile & Validate Touch-Friendly EPUB 3 (`book_build_epub`)
1. If restoring missing illustrations into an already-translated book, run `folio illustrations backfill <slug> --workspace .` first (preserves all `translated_text`).
2. Call `book_build_epub(slug, workspace, xray=..., xray_mode=...)` to compile standard horizontal EPUB 3 (zero embedded fonts, dual-theme `.fn-btn`, `<br/>`/multi-`<p>` newline preservation in body and footnotes, optional `.xray-btn` & index only when `xray.enabled` is `true` or `xray=True`, preserved `<figure>` illustrations, unique `nav.xhtml` excluded from spine unless `--inline-toc`).
3. Confirm `validation.ok === true` and `broken_links === 0`, and review any non-`epubcheck` hygiene warnings in `validation.issues` (`LITERAL_ESCAPE_RESIDUE`, `RAW_NEWLINE_IN_BLOCK`, `BROKEN_PARAGRAPH_SPLIT`, `GIANT_PARAGRAPH`, `OCR_BLEED_RESIDUE`, `FOOTNOTE_CLUSTER`, `UNBALANCED_QUOTES`) before proceeding. Note: if any tool returns `dev_warning`, remind the user to restart the `folio` MCP server after editable source edits.

## Step 7: Simulated Reader QA & Visual Acceptance (`book_run_reader_qa`)
1. Call `book_run_reader_qa(slug_or_epub, workspace)` (or CLI `folio qa run <slug> --workspace .`) to run the full permissive-licensed QA suite (`validate_epub()` + local `epubcheck` + headless Playwright + `foliate-js` across mobile `390×844` and tablet `768×1024`):
   - Audits opening/cover, stratified TOC jumps (front/middle/back), continuous page-turn geometry (overflow, blank pages, broken/clipped images, zero dead-TOC residue), real `.fn-btn` & `.xray-btn` popup clicks + backlinks, day/sepia/night themes + `1.35x` font stress test, and X-Ray index backlinks.
   - Artifacts land in `<workspace>/.book_build/<slug>/qa/` (`qa_report.json`, `qa_report.md`, `screenshots/`).
2. For visual acceptance, delegate each `visual_batches` item (**≤8 PNGs per batch**) to a compute-tier vision subagent (using the resolved `ocr_fallback` / `layout_scout` tier, defaulting to `tier-helium-medium`) paired with `prompts/reader_qa.md`.
3. Merge batch results and call `book_commit_qa_review(slug_or_epub, visual_review, workspace, model_used=..., effort_used=...)` to finalize `<workspace>/.book_build/<slug>/qa/qa_report.md`.
