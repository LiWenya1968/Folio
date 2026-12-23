# Task Template: `entity_extract`

## Objective
Extract characters/figures, places, organizations/factions, key terms/lore, works, and events from active `ir_nodes` for grounding, glossary locking, and optional X-Ray curation.

## Procedure
1. Call `book_fetch_batch(slug, task_type="entity_extract", batch_size=25, chapter_idx=...)`. Check `xray_mode` in the returned payload (`"wikidata"` vs `"document"`).
2. For each notable entity mentioned in `items`:
   - Provide `canonical_name`, `source_name` (if foreign/original name is known or visible; leave empty for monolingual original fiction), `aliases` (include nicknames, titles, honorifics, and short names used in the text!), `entity_type` (`person`|`place`|`org`|`term`|`work`|`event`), `skip_xray` (`true`/`false`), and exact `occurrences: [{"node_id": "...", "chapter_idx": N, "surface": "..."}]`.
   - **Mode A (`xray_mode == "wikidata"`, humanities / history / non-fiction)**:
     - **Skip common-knowledge / household-name X-Ray popups**: For universally known figures, countries, capitals, or the book's own title protagonist (e.g. Mansa Musa / 曼萨·穆萨, Napoleon, Caesar, Egypt, Sahara), set `skip_xray: true` (extract them ONLY if needed for translation term locking, never for elementary-school-level X-Ray explanations). Keep lesser-known figures (e.g. Suleyman Keita / 苏莱曼·凯塔, Ahmad Baba / 艾哈迈德·巴巴) with `skip_xray: false`.
   - **Mode B (`xray_mode == "document"`, original fiction / messy manuscripts)**:
     - Treat the book itself as the **sole source of truth** (never assume real-world Wikipedia personas).
     - Set `skip_xray: false` for all recurring characters, factions/organizations (`org`), key locations (`place`), and custom lore/items/abilities/concepts (`term`) so readers can untangle messy or non-linear plots.
     - Capture every nickname, epithet, title, or shortened name under `aliases` so later reappearances link back to the same entry.
   - Keep distinct people with the same surname or similar names as separate candidate entries so downstream disambiguation can flag their conflict group accurately.
3. Submit via `book_commit_batch(slug, task_type="entity_extract", payload={"entities": [...]}, model_used=..., effort_used=...)`.
4. After all chapters are extracted, notify the coordinator to run `book_ground_entities`.
