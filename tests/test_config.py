"""Tests for layered configuration, presets, 7-slot routing, and `folio config resolve`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from folio.cli import app
from folio.core.config import (
    PRESET_SLOTS,
    SLOT_NAMES,
    ConfigError,
    parse_slot_spec,
    resolve_config,
)

runner = CliRunner()


def test_presets_cover_all_seven_slots() -> None:
    assert len(SLOT_NAMES) == 7
    assert tuple(PRESET_SLOTS.keys()) == ("eco", "balanced", "max")
    for preset_name in ("eco", "balanced", "max"):
        cfg = resolve_config(
            workspace=Path("."),
            global_config_path=Path("/nonexistent/global.toml"),
            preset=preset_name,  # type: ignore[arg-type]
        )
        assert cfg.preset == preset_name
        assert cfg.translate.glossary_enabled is True
        assert cfg.xray.enabled is False
        assert cfg.entity_pipeline_enabled is True
        assert cfg.xray_cards_enabled is False
        for slot in SLOT_NAMES:
            assert cfg.slots.get(slot).spec == PRESET_SLOTS[preset_name][slot]


def test_two_level_feature_toggles_and_removed_fiction_preset(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Invalid preset"):
        resolve_config(
            workspace=tmp_path,
            global_config_path=tmp_path / "missing.toml",
            preset="fiction",  # type: ignore[arg-type]
        )

    # Shorthand CLI overrides: xray=true / glossary=false
    cfg_both_off = resolve_config(
        workspace=tmp_path,
        global_config_path=tmp_path / "missing.toml",
        overrides=["glossary=false", "xray=false"],
    )
    assert cfg_both_off.translate.glossary_enabled is False
    assert cfg_both_off.xray.enabled is False
    assert cfg_both_off.entity_pipeline_enabled is False
    assert cfg_both_off.effective_slot_active("entity_extract") is False
    assert cfg_both_off.effective_slot_active("entity_arbiter") is False
    assert cfg_both_off.effective_slot_active("xray_cards") is False
    assert cfg_both_off.effective_slot_active("translate") is True

    cfg_xray_only = resolve_config(
        workspace=tmp_path,
        global_config_path=tmp_path / "missing.toml",
        overrides=["glossary=false", "xray=true"],
    )
    assert cfg_xray_only.translate.glossary_enabled is False
    assert cfg_xray_only.xray.enabled is True
    assert cfg_xray_only.entity_pipeline_enabled is True
    assert cfg_xray_only.effective_slot_active("entity_extract") is True
    assert cfg_xray_only.effective_slot_active("xray_cards") is True
    payload = cfg_xray_only.to_resolved_payload()
    assert payload["features"] == {
        "glossary_enabled": False,
        "xray_enabled": True,
        "xray_mode": "wikidata",
        "xray_spoiler_free": True,
        "entity_pipeline_enabled": True,
        "xray_index_active": True,
    }

    cfg_doc = resolve_config(
        workspace=tmp_path,
        global_config_path=tmp_path / "missing.toml",
        overrides=["xray=true", "xray_mode=document", "xray.spoiler_free=false"],
    )
    assert cfg_doc.xray.mode == "document"
    assert cfg_doc.xray.spoiler_free is False
    assert cfg_doc.to_resolved_payload()["features"]["xray_mode"] == "document"
    assert cfg_doc.to_resolved_payload()["features"]["xray_spoiler_free"] is False


def test_layered_precedence_global_workspace_cli(tmp_path: Path) -> None:
    global_cfg = tmp_path / "global_config.toml"
    global_cfg.write_text(
        """
preset = "eco"

[slots]
translate = "claude-sonnet-4:medium"
xray_cards = "off"

[xray]
reappear_chapter_gap = 4
""",
        encoding="utf-8",
    )

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "folio.toml").write_text(
        """
[slots]
translate = "gemini-2.5-pro:high"
entity_arbiter = "gemini-2.5-pro:max"

[emit]
inline_toc = true
""",
        encoding="utf-8",
    )

    cfg = resolve_config(
        workspace=ws,
        global_config_path=global_cfg,
        overrides=[
            "entity_arbiter=claude-opus-4:high",
            "ocr_fallback=off",
            "emit.inline_toc=false",
        ],
    )

    assert cfg.preset == "eco"
    # Workspace overrode global
    assert cfg.slots.translate.spec == "gemini-2.5-pro:high"
    # Global overrode eco default
    assert cfg.slots.xray_cards.enabled is False
    assert cfg.slots.xray_cards.spec == "off"
    # CLI overrode workspace & defaults
    assert cfg.slots.entity_arbiter.spec == "claude-opus-4:high"
    assert cfg.slots.ocr_fallback.spec == "off"
    assert cfg.emit.inline_toc is False
    assert cfg.xray.reappear_chapter_gap == 4
    assert len(cfg.layers_loaded) == 4


def test_slot_spec_validation_errors() -> None:
    with pytest.raises(ConfigError):
        parse_slot_spec("gemini-2.5-pro")  # missing :effort
    with pytest.raises(ConfigError):
        parse_slot_spec("gemini-2.5-pro:ultra")  # unknown effort
    with pytest.raises(ConfigError):
        parse_slot_spec(":high")  # missing model


def test_cli_config_resolve_outputs_json(tmp_path: Path) -> None:
    res = runner.invoke(
        app,
        [
            "config",
            "resolve",
            "--workspace",
            str(tmp_path),
            "--global-config",
            str(tmp_path / "missing.toml"),
            "--preset",
            "max",
            "--override",
            "clean_patch=off",
            "--override",
            "slots.translate=gpt-5:high",
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["preset"] == "max"
    assert set(data["slots"].keys()) == set(SLOT_NAMES)
    assert data["slots"]["clean_patch"]["enabled"] is False
    assert data["slots"]["clean_patch"]["spec"] == "off"
    assert data["slots"]["translate"]["model"] == "gpt-5"
    assert data["slots"]["translate"]["effort"] == "high"
