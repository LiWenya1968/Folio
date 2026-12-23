# Task Template: `ocr_fallback`

## Objective
1. Visually verify scanned PDF red-box crop preview PNGs (`preview_paths`) produced by `layout_scout` across every layout zone, refining `crop_spec` (including `zones[]`) via `book_preview_crop` until gutter splits, two-tier bands, and header/footer cuts cleanly enclose body text without clipping characters.
2. Review low-confidence (`< 0.78`) OCR line image slices flagged `needs_vlm_fix` and restore accurate text without altering surrounding lines.

## Hard Vision Mandate
- **You ARE the dedicated vision subagent.** Main-coordinator image-hygiene rules do **NOT** apply to you.
- You **MUST** call `read_file` on every assigned preview PNG or `crop_image_path` (at most 8–10 preview PNGs or 15 small line slices per batch). NEVER skip reading images or guess characters from context alone.

## Procedure
### Part A: Autonomous Crop & Layout Verification (when `preview_paths` are provided)
1. Call `read_file` on every red-box preview PNG directly.
2. Report observed box fit for each preview (whether any body glyph is clipped, whether running headers/page numbers are excluded, and whether spread gutters / two-tier splits / afterword single-tier zones align cleanly).
3. If any margin or zone needs adjustment, call `book_preview_crop(slug, workspace, crop_spec=...)` with corrected parameters and re-check (at most 2 rounds). Once verified, approve and report ready for `book_run_crop_and_ocr`.

### Part B: Low-Confidence OCR Slice Restoration
1. Call `book_fetch_batch(slug, task_type="ocr_fallback", batch_size=15)` to claim flagged blocks.
2. Call `read_file` on each block's `crop_image_path` alongside its `raw_text` and `confidence`.
3. Transcribe the exact printed characters shown in the crop slice. Do NOT modernize spelling, translate, or paraphrase.
4. Submit corrections via `book_commit_batch(slug, task_type="ocr_fallback", payload={"fixes": [{"block_id": "...", "text": "..."}]}, model_used=..., effort_used=...)`.
5. Repeat until `total_available == 0`.
