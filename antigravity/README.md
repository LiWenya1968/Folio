# Folio Antigravity Plugin

Permissively licensed (MIT) humanities ebook compiler plugin for Google Antigravity.

## Included Components
- **MCP Server (`mcp_config.json`)**: FastMCP stdio server exposing 10 coarse-grained model tools (including `book_run_reader_qa` & `book_commit_qa_review`), 6 zero-token `visibility: ["app"]` UI tools, and 3 self-contained MCP Apps views (`settings.html`, `workbench.html`, `status_card.html`).
- **Compute-Tier Subagents (`agents/`)**: 5 decoupled `tier-*` subagents (`tier-helium-low`, `tier-helium-medium`, `tier-helium-high`, `tier-neon-medium`, `tier-neon-high`).
- **Task Prompt Templates (`prompts/`)**: 8 model-independent instructions (7 `folio.toml` pipeline slots + `reader_qa.md` picky-reader visual QA).
- **Orchestration Skill (`skills/folio/SKILL.md`)**: Reads `folio config resolve` and dispatches active slots to matching subagents.
