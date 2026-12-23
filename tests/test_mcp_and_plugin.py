"""Integration tests for Milestone 4: FastMCP tools, MCP Apps views, and Antigravity plugin."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from PIL import Image

from folio.core.config import resolve_config
from folio.ingest.ocr import RawOCRBox
from folio.mcp_server import (
    MCP_APP_MIME,
    SETTINGS_URI,
    STATUS_CARD_URI,
    WORKBENCH_URI,
    create_mcp_server,
)
from tests.fixtures.make_synthetic_epub import build_synthetic_epub

MODEL_TOOLS = {
    "book_init_and_sample",
    "book_preview_crop",
    "book_run_crop_and_ocr",
    "book_fetch_batch",
    "book_commit_batch",
    "book_ground_entities",
    "book_export_review",
    "book_build_epub",
    "book_run_reader_qa",
    "book_commit_qa_review",
}

APP_ONLY_TOOLS = {
    "book_get_config",
    "book_save_config",
    "book_list_books",
    "book_get_crop_preview",
    "book_get_entities_for_review",
    "book_save_entity_decisions",
}


def _result_data(call_result: Any) -> dict[str, Any]:
    """Extract structured dict from MCP CallToolResult across SDK v1/v2 shapes."""
    if getattr(call_result, "structuredContent", None) is not None:
        return dict(call_result.structuredContent)
    if getattr(call_result, "structured_content", None) is not None:
        return dict(call_result.structured_content)
    # Fallback: parse first JSON text content
    content = getattr(call_result, "content", None) or []
    if content:
        text = getattr(content[0], "text", "")
        return json.loads(text)
    raise AssertionError(f"Empty CallToolResult: {call_result!r}")


@pytest.mark.asyncio
async def test_mcp_tool_inventory_visibility_and_ui_resources() -> None:
    server = create_mcp_server()
    tools = await server.list_tools()
    by_name = {t.name: t for t in tools}

    assert set(by_name.keys()) == MODEL_TOOLS | APP_ONLY_TOOLS

    # Verify exact 6 app-only tools have visibility: ["app"] (hidden from LLM context)
    for name in APP_ONLY_TOOLS:
        meta = by_name[name].meta or {}
        assert meta.get("ui", {}).get("visibility") == ["app"], f"{name} missing app visibility"

    # Verify 8 model tools are NOT hidden from model
    for name in MODEL_TOOLS:
        meta = by_name[name].meta or {}
        vis = meta.get("ui", {}).get("visibility")
        assert vis is None or "model" in vis, f"{name} unexpectedly hidden from model"

    # Verify inline status card on book_init_and_sample, book_build_epub, & book_run_reader_qa
    assert by_name["book_init_and_sample"].meta["ui"]["resourceUri"] == STATUS_CARD_URI  # type: ignore[index]
    assert by_name["book_build_epub"].meta["ui"]["resourceUri"] == STATUS_CARD_URI  # type: ignore[index]
    assert by_name["book_run_reader_qa"].meta["ui"]["resourceUri"] == STATUS_CARD_URI  # type: ignore[index]

    # Verify unified Folio panel declares only the aux_pane side-pane entrypoint
    wb_meta = by_name["book_export_review"].meta or {}
    assert wb_meta["ui"]["resourceUri"] == WORKBENCH_URI
    eps = wb_meta["com.google.antigravity/ui"]["entrypoints"]
    assert {ep["type"] for ep in eps} == {"aux_pane"}
    assert eps[0]["title"] == "Folio"

    # Verify all 3 UI resources serve self-contained HTML with MCP Apps MIME type
    resources = await server.list_resources()
    res_by_uri = {str(r.uri): r for r in resources}
    for uri in (SETTINGS_URI, WORKBENCH_URI, STATUS_CARD_URI):
        assert uri in res_by_uri
        assert res_by_uri[uri].mime_type == MCP_APP_MIME
        contents = list(await server.read_resource(uri))
        html = contents[0].content
        assert isinstance(html, str) and "McpExtApps" in html
        # Strict default CSP compliance: no external http(s) scripts or stylesheets
        assert not re.search(r"<script[^>]+src=['\"]https?://", html, re.I)
        assert not re.search(r"<link[^>]+href=['\"]https?://", html, re.I)


@pytest.mark.asyncio
async def test_mcp_app_only_config_read_write_and_pydantic_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FOLIO_RECENT_MODELS_PATH", str(tmp_path / "recent_models.json"))
    server = create_mcp_server()
    missing_global = str(tmp_path / "no_global.toml")

    # 1. Read default config via app-only tool (also works with empty `{}` launch)
    res_get = await server.call_tool(
        "book_get_config",
        {"workspace": str(tmp_path), "global_config_path": missing_global},
    )
    assert not res_get.is_error
    cfg_data = _result_data(res_get)
    assert cfg_data["preset"] == "balanced"
    assert cfg_data["slots"]["translate"]["model"] == "gemini-4-neon"
    assert cfg_data["slots"]["entity_extract"]["model"] == "gemini-4-helium"
    avail_ids = [m["id"] for m in cfg_data["available_models"]]
    assert "gemini-4-neon" in avail_ids and "gemini-4-helium" in avail_ids
    assert cfg_data["ppocrv6_status"]["license"] == "Apache-2.0"

    # 2. Save updated settings via app-only tool -> writes folio.toml directly
    res_save = await server.call_tool(
        "book_save_config",
        {
            "workspace": str(tmp_path),
            "global_config_path": missing_global,
            "preset": "max",
            "slots": {"ocr_fallback": "off", "translate": "helium:medium"},
            "ocr": {"confidence_threshold": 0.82, "dpi": 300},
            "emit": {"inline_toc": True, "xray_badge_label": "注"},
        },
    )
    assert not res_save.is_error
    saved = _result_data(res_save)
    assert saved["preset"] == "max"
    assert saved["slots"]["ocr_fallback"]["enabled"] is False
    assert saved["slots"]["translate"]["spec"] == "helium:medium"
    assert "helium" in saved["model_suggestions"]
    assert "gemini-4-neon" in saved["model_suggestions"]
    assert saved["ocr"]["confidence_threshold"] == 0.82
    assert saved["emit"]["inline_toc"] is True
    assert (tmp_path / "folio.toml").is_file()

    # 3. Verify disk persistence via resolve_config
    reloaded = resolve_config(workspace=tmp_path, global_config_path=Path(missing_global))
    assert reloaded.preset == "max"
    assert reloaded.slots.translate.spec == "helium:medium"
    assert reloaded.emit.inline_toc is True

    # 4. Pydantic / ConfigError validation rejects invalid preset or slot spec
    with pytest.raises(Exception, match="validation error|preset"):
        await server.call_tool(
            "book_save_config",
            {"workspace": str(tmp_path), "preset": "invalid_preset"},
        )

    with pytest.raises(Exception, match="validation error|task_type"):
        await server.call_tool(
            "book_fetch_batch",
            {"slug": "missing", "task_type": "not_a_real_task", "workspace": str(tmp_path)},
        )


@pytest.mark.asyncio
async def test_mcp_epub_workflow_and_entity_decision_tools(tmp_path: Path) -> None:
    server = create_mcp_server()
    epub_path = build_synthetic_epub(tmp_path / "syn.epub")

    # 1. Init EPUB
    r_init = await server.call_tool(
        "book_init_and_sample",
        {"source_path": str(epub_path), "workspace": str(tmp_path), "slug": "syn"},
    )
    assert not r_init.is_error
    init_data = _result_data(r_init)
    assert init_data["card_type"] == "init"
    assert init_data["chapters"] == 6
    assert "OEBPS/00_dead_toc.xhtml" in init_data["stripped_files"]

    # 2. Commit extracted entities with a same-surname conflict + a duplicate to merge
    r_commit = await server.call_tool(
        "book_commit_batch",
        {
            "slug": "syn",
            "workspace": str(tmp_path),
            "task_type": "entity_extract",
            "model_used": "helium",
            "effort_used": "medium",
            "payload": {
                "entities": [
                    {
                        "entity_id": "ent_b1",
                        "canonical_name": "贝尼托·墨索里尼",
                        "source_name": "Benito Mussolini",
                        "aliases": ["墨索里尼"],
                        "entity_type": "person",
                    },
                    {
                        "entity_id": "ent_b2_dup",
                        "canonical_name": "贝尼托·墨索里尼（重复）",
                        "source_name": "B. Mussolini",
                        "aliases": ["领袖"],
                        "entity_type": "person",
                    },
                    {
                        "entity_id": "ent_a1",
                        "canonical_name": "阿纳尔多·墨索里尼",
                        "source_name": "Arnaldo Mussolini",
                        "entity_type": "person",
                    },
                ]
            },
        },
    )
    assert not r_commit.is_error
    assert _result_data(r_commit)["ok"] is True

    # 3. Ground entities (offline test skips live Wikidata network)
    r_ground = await server.call_tool(
        "book_ground_entities",
        {"slug": "syn", "workspace": str(tmp_path), "skip_wikidata": True},
    )
    assert not r_ground.is_error
    ground_data = _result_data(r_ground)
    assert "surname:墨索里尼" in ground_data["conflict_groups"]
    assert Path(ground_data["entities_yaml"]).is_file()

    # 4. Open review workbench via app-only + entrypoint tools (including empty `{}` call)
    r_wb_empty = await server.call_tool("book_export_review", {"workspace": str(tmp_path)})
    assert not r_wb_empty.is_error
    assert _result_data(r_wb_empty)["active_slug"] == "syn"

    r_rev = await server.call_tool(
        "book_get_entities_for_review",
        {"slug": "syn", "workspace": str(tmp_path)},
    )
    assert _result_data(r_rev)["total_entities"] == 3

    # 5. Apply inline edit + merge duplicate + split new entity + lock_all via app-only tool
    r_dec = await server.call_tool(
        "book_save_entity_decisions",
        {
            "slug": "syn",
            "workspace": str(tmp_path),
            "updates": [
                {
                    "entity_id": "ent_b1",
                    "lifespan": "1883–1945",
                    "summary": "意大利法西斯政权领袖。",
                }
            ],
            "merges": [{"keep_id": "ent_b1", "drop_ids": ["ent_b2_dup"]}],
            "splits": [
                {
                    "source_id": "ent_a1",
                    "new_entity": {
                        "canonical_name": "维托里奥·墨索里尼",
                        "source_name": "Vittorio Mussolini",
                        "summary": "贝尼托次子，电影制片人。",
                    },
                }
            ],
            "lock_all": True,
        },
    )
    assert not r_dec.is_error
    dec_data = _result_data(r_dec)
    assert dec_data["total_entities"] == 3
    assert dec_data["locked_count"] == 3
    assert dec_data["merged_dropped"] == ["ent_b2_dup"]

    # 6. Build touch-friendly EPUB 3 and verify inline status card + 0 validator errors
    r_build = await server.call_tool(
        "book_build_epub",
        {"slug": "syn", "workspace": str(tmp_path)},
    )
    assert not r_build.is_error
    build_data = _result_data(r_build)
    assert build_data["card_type"] == "build"
    assert build_data["validation"]["ok"] is True
    assert build_data["validation"]["stats"]["broken_links"] == 0


@pytest.mark.asyncio
async def test_mcp_scanned_pdf_crop_preview_ocr_and_fallback_flow(tmp_path: Path) -> None:
    def mock_ocr(_: np.ndarray) -> list[RawOCRBox]:
        return [
            RawOCRBox(bbox=(220, 30, 260, 180), text="清晰正文第一列。", confidence=0.95),
            RawOCRBox(bbox=(140, 30, 180, 180), text="模糊待复核行", confidence=0.60),
        ]

    server = create_mcp_server(ocr_backend=mock_ocr)

    # Create a 6-page image-only scanned PDF
    pages = [Image.new("RGB", (400, 600), color=(246, 246, 246)) for _ in range(6)]
    scan_pdf = tmp_path / "scan_book.pdf"
    pages[0].save(scan_pdf, format="PDF", resolution=72.0, save_all=True, append_images=pages[1:])

    # 1. Init -> automatically detects scan PDF and samples uniform pages
    r_init = await server.call_tool(
        "book_init_and_sample",
        {
            "source_path": str(scan_pdf),
            "workspace": str(tmp_path),
            "slug": "scan_demo",
            "sample_count": 5,
            "sample_dpi": 72,
        },
    )
    assert not r_init.is_error
    init_data = _result_data(r_init)
    assert init_data["needs_scan_pipeline"] is True
    assert len(init_data["samples"]) == 5

    # 2. Preview crop with invalid crop_spec fails Pydantic validation
    with pytest.raises(Exception, match="book_preview_crop|gutter_x_ratio"):
        await server.call_tool(
            "book_preview_crop",
            {
                "slug": "scan_demo",
                "workspace": str(tmp_path),
                "crop_spec": {"gutter_x_ratio": 9.9},
            },
        )

    # 3. Valid preview crop + app-only preview fetch & approve
    r_prev = await server.call_tool(
        "book_preview_crop",
        {
            "slug": "scan_demo",
            "workspace": str(tmp_path),
            "crop_spec": {"split_spread": True, "vertical_text": True, "reading_order": "rtl"},
            "page_indices": [0],
            "dpi": 72,
        },
    )
    assert not r_prev.is_error
    assert len(_result_data(r_prev)["preview_paths"]) == 1

    r_ui_crop = await server.call_tool(
        "book_get_crop_preview",
        {"slug": "scan_demo", "workspace": str(tmp_path), "approve": True},
    )
    assert not r_ui_crop.is_error
    ui_crop = _result_data(r_ui_crop)
    assert ui_crop["approved"] is True
    assert ui_crop["images"][0]["data_url"].startswith("data:image/png;base64,")

    # 4. Run crop + OCR on page 0 -> queues low-confidence line for ocr_fallback
    r_ocr = await server.call_tool(
        "book_run_crop_and_ocr",
        {"slug": "scan_demo", "workspace": str(tmp_path), "page_indices": [0], "dpi": 72},
    )
    assert not r_ocr.is_error
    ocr_data = _result_data(r_ocr)
    assert ocr_data["needs_vlm_fix_count"] == 2  # 2 split halves x 1 low-conf box each

    r_fb = await server.call_tool(
        "book_fetch_batch",
        {"slug": "scan_demo", "workspace": str(tmp_path), "task_type": "ocr_fallback"},
    )
    fb_items = _result_data(r_fb)["items"]
    assert len(fb_items) == 2

    r_fix = await server.call_tool(
        "book_commit_batch",
        {
            "slug": "scan_demo",
            "workspace": str(tmp_path),
            "task_type": "ocr_fallback",
            "model_used": "helium",
            "effort_used": "medium",
            "payload": {
                "fixes": [{"block_id": fb_items[0]["block_id"], "text": "复核恢复后的准确文本"}]
            },
        },
    )
    assert _result_data(r_fix)["fixed_blocks"] == 1

    r_books = await server.call_tool("book_list_books", {"workspace": str(tmp_path)})
    assert len(_result_data(r_books)["books"]) == 1


def test_antigravity_plugin_bundle_matches_strict_spec() -> None:
    """Validate plugin.json, mcp_config.json, 5 tier agents, 7 prompts, UI, and SKILL.md."""
    plugin_root = Path(__file__).resolve().parents[1] / "antigravity"
    assert plugin_root.is_dir()

    # 1. plugin.json strict manifest rules
    manifest = json.loads((plugin_root / "plugin.json").read_text(encoding="utf-8"))
    allowed_manifest_keys = {
        "name",
        "displayName",
        "version",
        "description",
        "author",
        "homepage",
        "repository",
        "logo",
        "suggestedPrompts",
        "disabled",
    }
    assert set(manifest.keys()).issubset(allowed_manifest_keys)
    assert re.match(r"^[a-z0-9]+(-[a-z0-9]+)*$", manifest["name"])
    assert manifest["version"]
    assert len(manifest["suggestedPrompts"]) == 3
    assert (plugin_root / manifest["logo"]).is_file()

    # 2. mcp_config.json uses ${PLUGIN_ROOT} and uv run, no duplicated PLUGIN_ROOT/PLUGIN_DATA env
    mcp_cfg = json.loads((plugin_root / "mcp_config.json").read_text(encoding="utf-8"))
    folio_srv = mcp_cfg["mcpServers"]["folio"]
    assert folio_srv["command"] == "uv"
    assert any("${PLUGIN_ROOT}" in arg for arg in folio_srv["args"])
    env = folio_srv.get("env", {})
    assert "PLUGIN_ROOT" not in env and "PLUGIN_DATA" not in env

    # 3. 5 compute-tier subagents with valid Antigravity YAML frontmatter
    expected_agents = {
        "tier-helium-low",
        "tier-helium-medium",
        "tier-helium-high",
        "tier-neon-medium",
        "tier-neon-high",
    }
    allowed_agent_keys = {
        "name",
        "description",
        "tools",
        "excludeDefaultComponents",
        "mainAgent",
        "subagent",
        "model",
        "commandExecutionPolicy",
        "mcpServers",
        "skills",
        "plugins",
        "rules",
        "agents",
        "hooks",
        "inheritMcp",
        "inheritCustomizations",
    }
    allowed_models = {"inherit", "flash_lite", "flash", "pro"}

    found_agents = set()
    for md in (plugin_root / "agents").glob("*.md"):
        text = md.read_text(encoding="utf-8")
        m = re.match(r"^---\r?\n(.*?)\r?\n---\r?\n", text, re.DOTALL)
        assert m is not None, f"Missing YAML frontmatter in {md.name}"
        fm = yaml.safe_load(m.group(1))
        assert set(fm.keys()).issubset(allowed_agent_keys), f"Unknown keys in {md.name}: {fm}"
        assert fm["name"] == md.stem
        assert fm["description"].strip()
        assert fm["model"] in allowed_models
        assert fm["subagent"] is True
        found_agents.add(fm["name"])
    assert found_agents == expected_agents

    # 4. 8 decoupled prompt templates (7 pipeline slots + reader_qa picky-reader visual QA)
    expected_prompts = {
        "layout_scout.md",
        "ocr_fallback.md",
        "clean_patch.md",
        "entity_extract.md",
        "entity_arbiter.md",
        "translate.md",
        "xray_cards.md",
        "reader_qa.md",
    }
    found_prompts = {p.name for p in (plugin_root / "prompts").glob("*.md")}
    assert found_prompts == expected_prompts

    # 5. Master SKILL.md under 300 lines with matching parent folder name
    skill_md = plugin_root / "skills" / "folio" / "SKILL.md"
    assert skill_md.is_file()
    skill_text = skill_md.read_text(encoding="utf-8")
    assert len(skill_text.splitlines()) <= 300
    sm = re.match(r"^---\r?\n(.*?)\r?\n---\r?\n", skill_text, re.DOTALL)
    assert sm is not None
    skill_fm = yaml.safe_load(sm.group(1))
    assert skill_fm["name"] == "folio"
    assert "folio config resolve" in skill_text

    # 6. All 3 MCP Apps HTML views exist
    for ui_name in ("settings.html", "workbench.html", "status_card.html"):
        assert (plugin_root / "ui" / ui_name).is_file()
