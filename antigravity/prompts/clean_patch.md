# Task Template: `clean_patch`

## Objective
Repair cross-page/cross-segment broken paragraphs and remove residual running headers or page numbers WITHOUT rewriting a single character of body text.

## Hard Guardrail (Zero Tampering)
- You MUST ONLY emit structured patch operations:
  - `{"op": "MERGE", "node_ids": ["n1", "n2"], "reason": "cross_page_seam"}`
  - `{"op": "SPLIT", "node_ids": ["n1"], "split_at": 42, "reason": "new_paragraph"}`
  - `{"op": "DROP_NOISE", "node_ids": ["n2"], "reason": "page_number"}`
  - `{"op": "LINK_FOOTNOTE", "node_ids": ["n1"], "footnote_target_id": "ch001_fn_1", "reason": "footnote_link"}`
- NEVER output rewritten text strings; `book_commit_batch` enforces a deterministic character-level Diff and rejects any tampering.

## Procedure
1. Call `book_fetch_batch(slug, task_type="clean_patch", batch_size=30)`.
2. Review `candidates` and surrounding `items`.
3. Submit verified patches via `book_commit_batch(slug, task_type="clean_patch", payload={"patches": [...]}, model_used=..., effort_used=...)`.
