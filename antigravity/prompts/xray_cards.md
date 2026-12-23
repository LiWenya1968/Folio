# Task Template: `xray_cards`

## Objective
Draft concise X-Ray popup blurbs (`summary`) for resolved entities that lack a summary, strictly obeying the active `xray_mode` (`"wikidata"` vs `"document"`) and `spoiler_free` setting.

## Procedure
1. Call `book_fetch_batch(slug, task_type="xray_cards", batch_size=20)`. Inspect `xray_mode`, `spoiler_free`, and `context_scope` in the returned payload.
2. Draft a concise 1–2 sentence Chinese blurb (35–85 characters) for each item:
   - **When `xray_mode == "wikidata"`**: Ground the blurb in `context_samples`, `disambiguation_note`, and verified historical context. Include `lifespan` when historically established. Avoid speculation or trivial textbook facts.
   - **When `xray_mode == "document"` (original fiction / messy manuscripts)**:
     - Rely **STRICTLY** on the provided `context_samples`, `aliases`, and `disambiguation_note` from the book itself — **NEVER** invent external lore or pull real-world Wikipedia biographies. Leave `lifespan` empty unless explicitly stated in the story.
     - **If `spoiler_free == true` (`context_scope == "debut_only"`)**: Summarize ONLY the character/faction/term's identity, role, and immediate context as revealed at their debut. Do **NOT** hint at or spoil later twists, betrayals, or endings.
     - **If `spoiler_free == false` (`context_scope == "full_book"`)**: Synthesize across all provided multi-chapter snippets to clearly explain relationships, faction affiliations, nicknames, and narrative role so readers can follow tangled or non-linear storylines.
3. Submit via `book_commit_batch(slug, task_type="xray_cards", payload={"cards": [{"entity_id": "...", "summary": "...", "lifespan": "..."}]}, model_used=..., effort_used=...)`.
