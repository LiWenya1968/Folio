# Task Template: `entity_arbiter`

## Objective
Arbitrate flagged same-surname / same-name entity conflict groups (`needs_arbitration = true`) using surrounding context snippets and historical knowledge.

## Procedure
1. Call `book_fetch_batch(slug, task_type="entity_arbiter", batch_size=10)`.
2. For each `conflict_group` (e.g., `surname:凯塔`):
   - Inspect every candidate's `context_samples`, `aliases`, `source_name`, and `occurrences`.
   - Confirm whether candidates are distinct historical figures or duplicates.
   - Assign unambiguous `canonical_name`, clear `disambiguation_note`, accurate `wikidata_qid`/`lifespan` if known, and pin bare-surname `occurrences` strictly to the correct entity's `node_id`.
3. Submit via `book_commit_batch(slug, task_type="entity_arbiter", payload={"resolutions": [...]}, model_used=..., effort_used=...)`.
4. Notify the coordinator to open `book_export_review` so the user can perform final locking in the side-pane workbench.
