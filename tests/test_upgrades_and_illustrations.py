"""Regression and feature tests for issues #1-#8 (anthology ranges, zoned crop, fast resumable OCR,
geometric structure reconstruction, vision prompt guardrails, two-level glossary/X-Ray toggles,
MD alignment repair, MCP staleness detection, and illustration extraction/backfill)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw
from typer.testing import CliRunner

from folio.align.md_repair import apply_repaired_sections_dir, prepare_md_alignment
from folio.cli import app
from folio.core.config import OCRConfig, resolve_config
from folio.core.db import BookDB
from folio.core.ir import BookRecord, EntityRecord, IRNode
from folio.core.validators import validate_epub
from folio.emit.epub3 import compile_epub3
from folio.ingest.epub_in import ingest_epub
from folio.ingest.illustrations import backfill_illustrations
from folio.ingest.ocr import RapidOCRLiteEngine, RawOCRBox
from folio.ingest.pages import format_page_ranges, parse_page_range_spec, resolve_target_pages
from folio.ingest.scan_pdf import (
    CropSpec,
    CropZone,
    detect_and_extract_scan_illustrations,
    ingest_scan_pdf,
    preview_crop,
    sample_pdf_pages,
)
from folio.ingest.structure import reconstruct_ocr_structure
from folio.mcp_server import create_mcp_server
from folio.xray.batches import commit_batch, fetch_batch

runner = CliRunner()


def _make_png_bytes(color: tuple[int, int, int], size: tuple[int, int] = (120, 90)) -> bytes:
    img = Image.new("RGB", size, color=color)
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, size[0] - 10, size[1] - 10], outline=(20, 20, 20), width=4)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_image_only_pdf(path: Path, pages: list[Image.Image]) -> Path:
    pages[0].save(path, format="PDF", resolution=72.0, save_all=True, append_images=pages[1:])
    return path


# ---------------------------------------------------------------------------
# Issue #1 & #2: Anthology page ranges & multi-zone CropSpec
# ---------------------------------------------------------------------------


def test_page_ranges_and_multi_zone_crop_spec(tmp_path: Path) -> None:
    assert sorted(parse_page_range_spec("1-3, 5, 8-9", total_pages=10)) == [0, 1, 2, 4, 7, 8]
    targets = resolve_target_pages(20, page_ranges="3-15", exclude_pages="7-10")
    assert format_page_ranges(targets) == "3-6,11-15"

    pages = [Image.new("RGB", (300, 420), color=(245, 245, 245)) for _ in range(8)]
    pdf_path = _build_image_only_pdf(tmp_path / "anthology.pdf", pages)

    samples = sample_pdf_pages(
        pdf_path,
        tmp_path / "samples",
        num_samples=4,
        dpi=72,
        page_ranges="2-7",
        exclude_pages="4-5",
    )
    assert [s.page_num for s in samples] == [2, 3, 6, 7]

    zoned_spec = CropSpec(
        two_tier=True,
        vertical_text=True,
        header_cut_ratio=0.06,
        footer_cut_ratio=0.05,
        zones=[
            CropZone(
                name="afterword",
                pages="7-8",
                kind="afterword",
                two_tier=False,
                header_cut_ratio=0.04,
            )
        ],
    )
    body_eff, body_kind = zoned_spec.resolve_for_page(3, total_pages=8)
    assert body_eff.two_tier is True and body_kind == "body"

    after_eff, after_kind = zoned_spec.resolve_for_page(7, total_pages=8)
    assert after_eff.two_tier is False and after_kind == "afterword"
    assert after_eff.header_cut_ratio == 0.04

    previews = preview_crop(pdf_path, zoned_spec, tmp_path / "previews", dpi=72)
    preview_names = {p.name for p in previews}
    # Afterword zone page (p7 or p8) must be automatically included in previews
    assert any(name in preview_names for name in ("preview_p0007.png", "preview_p0008.png"))


# ---------------------------------------------------------------------------
# Issue #3: Fast CPU OCR params & JSONL resume checkpointing + scope pruning
# ---------------------------------------------------------------------------


def test_rapidocr_cpu_tuning_and_jsonl_resume(tmp_path: Path) -> None:
    cfg = OCRConfig(
        dpi=72,
        weights_dir=str(tmp_path / "weights"),
        use_cls=False,
        enable_cpu_mem_arena=True,
        workers=2,
        intra_op_num_threads=2,
    )
    engine_real = RapidOCRLiteEngine(config=cfg)
    params = engine_real.build_rapidocr_params()
    assert params["Global.use_cls"] is False
    assert params["EngineConfig.onnxruntime.enable_cpu_mem_arena"] is True
    assert params["EngineConfig.onnxruntime.intra_op_num_threads"] == 2
    assert params["EngineConfig.onnxruntime.inter_op_num_threads"] == 1
    assert "Cls.model_path" not in params

    pages = [Image.new("RGB", (320, 480), color=(248, 248, 248)) for _ in range(4)]
    pdf_path = _build_image_only_pdf(tmp_path / "resume_demo.pdf", pages)
    db_path = tmp_path / ".book_build" / "resume_demo" / "book.sqlite"

    calls = {"n": 0}

    def counting_ocr(_: np.ndarray) -> list[RawOCRBox]:
        calls["n"] += 1
        return [
            RawOCRBox(
                bbox=(200, 40, 240, 200), text=f"正文第{calls['n']}页。", confidence=0.95
            )
        ]

    engine = RapidOCRLiteEngine(config=cfg, backend=counting_ocr)
    spec = CropSpec(vertical_text=True, header_cut_ratio=0.0, footer_cut_ratio=0.0)

    with BookDB(db_path) as db:
        r1 = ingest_scan_pdf(
            pdf_path,
            db,
            ocr_engine=engine,
            crop_spec=spec,
            book_slug="resume_demo",
            page_ranges="1-2",
            resume=True,
        )
        assert r1.pages_processed == 2
        assert r1.pages_resumed == 0
        assert calls["n"] == 2
        assert Path(r1.ocr_jsonl_path).is_file()

        # Re-run on 1-3 with resume=True: pages 1-2 skipped from JSONL, only page 3 OCR'd!
        r2 = ingest_scan_pdf(
            pdf_path,
            db,
            ocr_engine=engine,
            crop_spec=spec,
            book_slug="resume_demo",
            page_ranges="1-3",
            resume=True,
        )
        assert r2.pages_resumed == 2
        assert calls["n"] == 3

        # Narrow scope with replace_scope=True prunes out-of-scope page 1
        ingest_scan_pdf(
            pdf_path,
            db,
            ocr_engine=engine,
            crop_spec=spec,
            book_slug="resume_demo",
            page_ranges="2-3",
            replace_scope=True,
            resume=True,
        )
        remaining_pages = {b.page_num for b in db.list_ocr_blocks(r2.book.book_id)}
        assert remaining_pages == {2, 3}


# ---------------------------------------------------------------------------
# Issue #4: Deterministic geometric OCR structure reconstruction
# ---------------------------------------------------------------------------


def test_deterministic_vertical_structure_reconstruction() -> None:
    # Page 1: part title "学校の巻", heading "春の風邪", indented para 1 (2 lines + cross-page)
    # Page 2: unindented continuation of para 1, indented new para 2, heading "友の家" + para
    page_records = [
        {
            "page_idx": 0,
            "page_num": 1,
            "kind": "body",
            "vertical_text": True,
            "segments": [
                {
                    "segment_idx": 1,
                    "width": 1200,
                    "height": 900,
                    "median_width": 40.0,
                    "boxes": [
                        {
                            "block_id": "b1",
                            "bbox": [1080, 120, 1140, 340],
                            "text": "学校の巻",
                            "confidence": 0.99,
                        },
                        {
                            "block_id": "b2",
                            "bbox": [920, 180, 970, 360],
                            "text": "春の風邪",
                            "confidence": 0.99,
                        },
                        # Indented paragraph start (y0=140 vs y_top_base=80)
                        {
                            "block_id": "b3",
                            "bbox": [780, 140, 820, 820],
                            "text": "朝早くから教室の窓に",
                            "confidence": 0.96,
                        },
                        # Continuation line (unindented y0=80, full bottom y1=820 without period)
                        {
                            "block_id": "b4",
                            "bbox": [720, 80, 760, 820],
                            "text": "冷たい風が吹き込んで",
                            "confidence": 0.96,
                        },
                    ],
                    "illustrations": [],
                }
            ],
        },
        {
            "page_idx": 1,
            "page_num": 2,
            "kind": "body",
            "vertical_text": True,
            "segments": [
                {
                    "segment_idx": 1,
                    "width": 1200,
                    "height": 900,
                    "median_width": 40.0,
                    "boxes": [
                        # Cross-page continuation (unindented y0=80)
                        {
                            "block_id": "b5",
                            "bbox": [1040, 80, 1080, 500],
                            "text": "いたのだった。",
                            "confidence": 0.97,
                        },
                        # New indented paragraph
                        {
                            "block_id": "b6",
                            "bbox": [980, 140, 1020, 760],
                            "text": "「おはようございます」と生徒が言った。",
                            "confidence": 0.98,
                        },
                        # Second section heading isolated by wide x gap
                        {
                            "block_id": "b7",
                            "bbox": [820, 180, 870, 340],
                            "text": "友の家",
                            "confidence": 0.99,
                        },
                        {
                            "block_id": "b8",
                            "bbox": [680, 140, 720, 800],
                            "text": "放課後に友人の家を訪ねた。",
                            "confidence": 0.98,
                        },
                    ],
                    "illustrations": [],
                }
            ],
        },
    ]

    skeleton, nodes = reconstruct_ocr_structure(
        page_records, book_id="bk_struct", book_title="女の教室", default_vertical=True
    )
    assert "学校の巻" in skeleton.parts
    assert skeleton.total_sections == 2
    assert [s.title for s in skeleton.sections] == ["春の風邪", "友の家"]
    # First paragraph stitched across line b3 + b4 + cross-page b5!
    expected_p1 = "朝早くから教室の窓に冷たい風が吹き込んでいたのだった。"
    assert skeleton.sections[0].paragraphs[0].text == expected_p1
    assert skeleton.sections[0].paragraphs[0].ocr_block_ids == ["b3", "b4", "b5"]
    assert len({n.chapter_idx for n in nodes}) == 2


# ---------------------------------------------------------------------------
# Issue #5: Vision subagent anti-laziness & anti-hallucination guardrails
# ---------------------------------------------------------------------------


def test_vision_subagent_prompts_mandate_real_image_reads() -> None:
    plugin_root = Path(__file__).resolve().parents[1] / "antigravity"
    for agent_name in ("tier-helium-low.md", "tier-helium-medium.md", "tier-helium-high.md"):
        txt = (plugin_root / "agents" / agent_name).read_text(encoding="utf-8")
        assert "read_file" in txt
        assert "NEVER" in txt or "never" in txt

    scout_txt = (plugin_root / "prompts" / "layout_scout.md").read_text(encoding="utf-8")
    assert "not apply to you" in scout_txt.replace("*", "").lower()
    assert "zones" in scout_txt
    assert "page_ranges" in scout_txt

    fb_txt = (plugin_root / "prompts" / "ocr_fallback.md").read_text(encoding="utf-8")
    assert "read_file" in fb_txt


# ---------------------------------------------------------------------------
# Issue #6A & #6B: Two-level optional Glossary / X-Ray toggles + MD alignment/repair workflow
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_two_level_glossary_and_xray_optional_toggles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FOLIO_RECENT_MODELS_PATH", str(tmp_path / "recent_models.json"))

    # Default config: glossary ON, X-Ray OFF, decoupled from presets (eco/balanced/max)
    cfg = resolve_config(
        workspace=tmp_path,
        global_config_path=tmp_path / "missing.toml",
        preset="balanced",
    )
    assert cfg.preset == "balanced"
    assert cfg.translate.glossary_enabled is True
    assert cfg.xray.enabled is False
    assert cfg.entity_pipeline_enabled is True
    assert cfg.xray_cards_enabled is False

    db_path = tmp_path / ".book_build" / "novel" / "book.sqlite"
    with BookDB(db_path) as db:
        db.upsert_book(
            BookRecord(
                book_id="bk_novel",
                slug="novel",
                title="两级开关测试",
                source_path="novel.pdf",
                source_format="pdf_scan",
            )
        )
        db.upsert_ir_nodes(
            [
                IRNode(
                    node_id="ch001_n0001",
                    book_id="bk_novel",
                    chapter_idx=1,
                    chapter_id="ch001",
                    chapter_title="第一章",
                    seq=1,
                    node_type="heading",
                    level=1,
                    text="Chapter One",
                ),
                IRNode(
                    node_id="ch001_n0002",
                    book_id="bk_novel",
                    chapter_idx=1,
                    chapter_id="ch001",
                    chapter_title="第一章",
                    seq=2,
                    node_type="paragraph",
                    text="Arnaldo walked down the spring avenue.",
                ),
            ]
        )
        db.upsert_entities(
            [
                EntityRecord(
                    entity_id="ent_1",
                    book_id="bk_novel",
                    canonical_name="阿纳尔多",
                    source_name="Arnaldo",
                    summary="",
                    locked=True,
                )
            ]
        )

    server = create_mcp_server()

    def _sc(res: Any) -> dict[str, Any]:
        raw = getattr(res, "structuredContent", None) or getattr(res, "structured_content", None)
        assert isinstance(raw, dict)
        return dict(raw)

    # 1. Default state (glossary=True, xray=False):
    #    - entity_extract & ground work; xray_cards short-circuits; translate enforces glossary
    r_xc_skip = _sc(
        await server.call_tool(
            "book_fetch_batch",
            {"slug": "novel", "task_type": "xray_cards", "workspace": str(tmp_path)},
        )
    )
    assert r_xc_skip["skipped"] is True
    assert r_xc_skip["items"] == []

    r_tr_locked = _sc(
        await server.call_tool(
            "book_fetch_batch",
            {"slug": "novel", "task_type": "translate", "workspace": str(tmp_path)},
        )
    )
    assert len(r_tr_locked["glossary"]) == 1
    assert r_tr_locked["glossary"][0]["canonical_name"] == "阿纳尔多"

    #    - Default build has X-Ray OFF (0 pills, 0 index entries)
    r_build_off = _sc(
        await server.call_tool(
            "book_build_epub",
            {"slug": "novel", "workspace": str(tmp_path)},
        )
    )
    assert r_build_off["xray_enabled"] is False
    assert r_build_off["xray_pills_injected"] == 0
    assert r_build_off["xray_index_entries"] == 0
    assert r_build_off["validation"]["ok"] is True

    #    - CLI `folio emit --xray` explicitly turns X-Ray ON for a one-off build
    out_cli_xray = tmp_path / "novel_xray.epub"
    cli_em = runner.invoke(
        app,
        ["emit", "novel", "--workspace", str(tmp_path), "--out", str(out_cli_xray), "--xray"],
    )
    assert cli_em.exit_code == 0, cli_em.output
    assert '"xray_enabled": true' in cli_em.stdout
    assert '"xray_index_entries": 1' in cli_em.stdout

    # 2. Save glossary=False & xray=False via MCP -> switching preset must NOT clobber toggles
    await server.call_tool(
        "book_save_config",
        {
            "workspace": str(tmp_path),
            "global_config_path": str(tmp_path / "missing.toml"),
            "preset": "eco",
            "translate": {"glossary_enabled": False},
            "xray": {"enabled": False},
        },
    )
    saved_after_preset = _sc(
        await server.call_tool(
            "book_save_config",
            {
                "workspace": str(tmp_path),
                "global_config_path": str(tmp_path / "missing.toml"),
                "preset": "max",
            },
        )
    )
    assert saved_after_preset["preset"] == "max"
    assert saved_after_preset["translate"]["glossary_enabled"] is False
    assert saved_after_preset["xray"]["enabled"] is False

    #    - Both off: entity_extract & ground short-circuit; translate skips glossary enforcement
    r_ee_skip = _sc(
        await server.call_tool(
            "book_fetch_batch",
            {"slug": "novel", "task_type": "entity_extract", "workspace": str(tmp_path)},
        )
    )
    assert r_ee_skip["skipped"] is True

    r_ground_skip = _sc(
        await server.call_tool(
            "book_ground_entities",
            {"slug": "novel", "workspace": str(tmp_path), "skip_wikidata": True},
        )
    )
    assert r_ground_skip["skipped"] is True

    r_tr_free = _sc(
        await server.call_tool(
            "book_fetch_batch",
            {"slug": "novel", "task_type": "translate", "workspace": str(tmp_path)},
        )
    )
    assert r_tr_free["glossary"] == []

    # Free translation commit using a different transliteration succeeds when glossary_enabled=False
    r_tr_commit = _sc(
        await server.call_tool(
            "book_commit_batch",
            {
                "slug": "novel",
                "task_type": "translate",
                "workspace": str(tmp_path),
                "payload": {
                    "anchor_map": r_tr_free["anchor_map"],
                    "translations_by_anchor": {
                        "P0001": "第一章",
                        "P0002": "阿尔纳多走在春日的林荫道上。",
                    },
                },
            },
        )
    )
    assert r_tr_commit["ok"] is True

    # 3. Enable X-Ray alone (glossary=False, xray=True) -> entity pipeline & xray_cards activate
    await server.call_tool(
        "book_save_config",
        {
            "workspace": str(tmp_path),
            "global_config_path": str(tmp_path / "missing.toml"),
            "preset": "balanced",
            "translate": {"glossary_enabled": False},
            "xray": {"enabled": True},
        },
    )
    r_xc_active = _sc(
        await server.call_tool(
            "book_fetch_batch",
            {"slug": "novel", "task_type": "xray_cards", "workspace": str(tmp_path)},
        )
    )
    assert r_xc_active.get("skipped") is not True
    assert len(r_xc_active["items"]) == 1

    # 4. Verify Folio UI assets reflect 3 presets & independent two-level toggles
    ui_root = Path(__file__).resolve().parents[1] / "antigravity" / "ui"
    settings_html = (ui_root / "settings.html").read_text(encoding="utf-8")
    workbench_html = (ui_root / "workbench.html").read_text(encoding="utf-8")
    status_html = (ui_root / "status_card.html").read_text(encoding="utf-8")
    assert settings_html == workbench_html
    assert 'data-preset="fiction"' not in settings_html
    assert 'id="feat-glossary"' in settings_html
    assert 'id="feat-xray"' in settings_html
    assert 'id="xray-suboptions"' in settings_html
    assert 'data-xray-mode="document"' in settings_html
    assert 'data-spoiler-free="true"' in settings_html
    assert "xray_enabled === false" in status_html


@pytest.mark.asyncio
async def test_in_document_xray_mode_for_messy_fiction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify document-only X-Ray mode: no Wikidata, no household skip, spoiler control & index."""
    monkeypatch.setenv("FOLIO_RECENT_MODELS_PATH", str(tmp_path / "recent_models.json"))

    db_path = tmp_path / ".book_build" / "messy_novel" / "book.sqlite"
    with BookDB(db_path) as db:
        db.upsert_book(
            BookRecord(
                book_id="bk_messy",
                slug="messy_novel",
                title="雨夜钟楼（林砚篇）",
                source_path="messy.epub",
                source_format="epub",
            )
        )
        db.upsert_ir_nodes(
            [
                IRNode(
                    node_id="ch001_n0001",
                    book_id="bk_messy",
                    chapter_idx=1,
                    chapter_id="ch001",
                    chapter_title="第一章 雨夜初遇",
                    seq=1,
                    node_type="heading",
                    level=1,
                    text="第一章 雨夜初遇",
                ),
                IRNode(
                    node_id="ch001_n0002",
                    book_id="bk_messy",
                    chapter_idx=1,
                    chapter_id="ch001",
                    chapter_title="第一章 雨夜初遇",
                    seq=2,
                    node_type="paragraph",
                    text="林砚提着油灯走进旧钟楼，听说城南的灰鸦会近日在暗中收购古籍。",
                ),
                IRNode(
                    node_id="ch002_n0001",
                    book_id="bk_messy",
                    chapter_idx=2,
                    chapter_id="ch002",
                    chapter_title="第二章 迷雾插叙",
                    seq=3,
                    node_type="heading",
                    level=1,
                    text="第二章 迷雾插叙",
                ),
                IRNode(
                    node_id="ch002_n0002",
                    book_id="bk_messy",
                    chapter_idx=2,
                    chapter_id="ch002",
                    chapter_title="第二章 迷雾插叙",
                    seq=4,
                    node_type="paragraph",
                    text="老陈在酒馆提起那位绰号“断钟人”的林砚，说他曾替城主修过天文钟。",
                ),
                IRNode(
                    node_id="ch003_n0001",
                    book_id="bk_messy",
                    chapter_idx=3,
                    chapter_id="ch003",
                    chapter_title="第三章 终局反转",
                    seq=5,
                    node_type="heading",
                    level=1,
                    text="第三章 终局反转",
                ),
                IRNode(
                    node_id="ch003_n0002",
                    book_id="bk_messy",
                    chapter_idx=3,
                    chapter_id="ch003",
                    chapter_title="第三章 终局反转",
                    seq=6,
                    node_type="paragraph",
                    text="直到终局众人才发现，林砚竟是灰鸦会真正的幕后首领，当年火灾由他一手策划。",
                ),
            ]
        )
        db.upsert_entities(
            [
                # Name appears in book title ("林砚") -> would be skipped in wikidata mode,
                # MUST be kept in document mode!
                EntityRecord(
                    entity_id="ent_linyan",
                    book_id="bk_messy",
                    canonical_name="林砚",
                    aliases=["断钟人"],
                    entity_type="person",
                    summary="",
                    locked=True,
                ),
                EntityRecord(
                    entity_id="ent_raven",
                    book_id="bk_messy",
                    canonical_name="灰鸦会",
                    entity_type="org",
                    summary="活跃于城南的秘密结社，暗中收购古籍。",
                    locked=True,
                ),
            ]
        )

    server = create_mcp_server()

    def _sc(res: Any) -> dict[str, Any]:
        raw = getattr(res, "structuredContent", None) or getattr(res, "structured_content", None)
        assert isinstance(raw, dict)
        return dict(raw)

    # 1. Save X-Ray enabled in `document` mode + `spoiler_free=True`
    saved = _sc(
        await server.call_tool(
            "book_save_config",
            {
                "workspace": str(tmp_path),
                "global_config_path": str(tmp_path / "missing.toml"),
                "preset": "balanced",
                "xray": {"enabled": True, "mode": "document", "spoiler_free": True},
            },
        )
    )
    assert saved["xray"]["mode"] == "document"
    assert saved["xray"]["spoiler_free"] is True

    # 2. `book_ground_entities` automatically skips Wikidata even with skip_wikidata=False
    g_res = _sc(
        await server.call_tool(
            "book_ground_entities",
            {"slug": "messy_novel", "workspace": str(tmp_path), "skip_wikidata": False},
        )
    )
    assert g_res["xray_mode"] == "document"
    assert g_res["wikidata_skipped"] is True

    # 3. `xray_cards` with spoiler_free=True: keeps title protagonist "林砚" AND strictly
    #    excludes Ch3 plot-twist spoiler text from context_samples!
    xc_sf = _sc(
        await server.call_tool(
            "book_fetch_batch",
            {"slug": "messy_novel", "task_type": "xray_cards", "workspace": str(tmp_path)},
        )
    )
    assert xc_sf["xray_mode"] == "document"
    assert xc_sf["spoiler_free"] is True
    assert xc_sf["context_scope"] == "debut_only"
    assert len(xc_sf["items"]) == 1
    linyan_item = xc_sf["items"][0]
    assert linyan_item["canonical_name"] == "林砚"
    # "断钟人" is revealed in Ch2, so spoiler_free=True hides it from Ch1 debut card drafting!
    assert linyan_item["aliases"] == []
    assert linyan_item["first_chapter_idx"] == 1
    assert linyan_item["appearance_chapters"] == [1]
    assert all(s["chapter_idx"] == 1 for s in linyan_item["context_samples"])
    assert not any("幕后首领" in s["snippet"] for s in linyan_item["context_samples"])

    # 4. Switch to `spoiler_free=False` (full-book overview) -> sees Ch1, Ch2, and Ch3 + aliases!
    await server.call_tool(
        "book_save_config",
        {
            "workspace": str(tmp_path),
            "global_config_path": str(tmp_path / "missing.toml"),
            "preset": "balanced",
            "xray": {"enabled": True, "mode": "document", "spoiler_free": False},
        },
    )
    xc_full = _sc(
        await server.call_tool(
            "book_fetch_batch",
            {"slug": "messy_novel", "task_type": "xray_cards", "workspace": str(tmp_path)},
        )
    )
    assert xc_full["spoiler_free"] is False
    assert xc_full["context_scope"] == "full_book"
    assert xc_full["items"][0]["aliases"] == ["断钟人"]
    assert xc_full["items"][0]["appearance_chapters"] == [1, 2, 3]
    full_chapters = {s["chapter_idx"] for s in xc_full["items"][0]["context_samples"]}
    assert full_chapters == {1, 2, 3}

    # Commit card summary and compile EPUB 3 in document mode
    await server.call_tool(
        "book_commit_batch",
        {
            "slug": "messy_novel",
            "task_type": "xray_cards",
            "workspace": str(tmp_path),
            "payload": {
                "cards": [
                    {
                        "entity_id": "ent_linyan",
                        "summary": "提灯探访旧钟楼的修钟匠，绰号“断钟人”。",
                    }
                ]
            },
        },
    )

    build = _sc(
        await server.call_tool(
            "book_build_epub",
            {"slug": "messy_novel", "workspace": str(tmp_path)},
        )
    )
    assert build["xray_enabled"] is True
    assert build["xray_mode"] == "document"
    assert build["xray_pills_injected"] == 2  # First occurrence only for 林砚 & 灰鸦会
    assert build["xray_index_entries"] == 2
    assert build["validation"]["ok"] is True
    assert build["validation"]["stats"]["broken_links"] == 0

    # Verify back-of-book index shows aliases ("又称：断钟人") & multi-chapter jump links!
    with zipfile.ZipFile(build["epub_path"], "r") as zf:
        idx_xml = zf.read("OEBPS/xhtml/xray_index.xhtml").decode("utf-8")
        assert "又称：断钟人" in idx_xml
        assert "势力/组织" in idx_xml
        assert "ch_001.xhtml#xref_ch_001_ent_linyan" in idx_xml
        assert "ch_002.xhtml#sec_ch_002" in idx_xml
        assert "ch_003.xhtml#sec_ch_003" in idx_xml
        # Inline body still only annotates first occurrence (Ch1), keeping Ch2/Ch3 clean
        assert "xray-btn" in zf.read("OEBPS/xhtml/ch_001.xhtml").decode("utf-8")
        assert "xray-btn" not in zf.read("OEBPS/xhtml/ch_002.xhtml").decode("utf-8")
        assert "xray-btn" not in zf.read("OEBPS/xhtml/ch_003.xhtml").decode("utf-8")


def test_md_alignment_and_repair_translation_workflow(tmp_path: Path) -> None:
    db_path = tmp_path / ".book_build" / "repair_demo" / "book.sqlite"
    md_path = tmp_path / "misordered_zh.md"
    md_path.write_text(
        "# 春天的感冒\n\n教室窗外吹着冷风。\n\n# 朋友的家\n\n放学后去拜访朋友。\n",
        encoding="utf-8",
    )

    with BookDB(db_path) as db:
        db.upsert_book(
            BookRecord(
                book_id="bk_rep",
                slug="repair_demo",
                title="女の教室",
                source_path="scan.pdf",
                source_format="pdf_scan",
            )
        )
        db.upsert_ir_nodes(
            [
                IRNode(
                    node_id="ch001_n0001",
                    book_id="bk_rep",
                    chapter_idx=1,
                    chapter_id="ch001",
                    chapter_title="春の風邪",
                    seq=1,
                    node_type="heading",
                    level=1,
                    text="春の風邪",
                ),
                IRNode(
                    node_id="ch001_n0002",
                    book_id="bk_rep",
                    chapter_idx=1,
                    chapter_id="ch001",
                    chapter_title="春の風邪",
                    seq=2,
                    node_type="paragraph",
                    text="教室の窓に冷たい風が吹く。",
                ),
                IRNode(
                    node_id="ch002_n0001",
                    book_id="bk_rep",
                    chapter_idx=2,
                    chapter_id="ch002",
                    chapter_title="友の家",
                    seq=3,
                    node_type="heading",
                    level=1,
                    text="友の家",
                ),
                IRNode(
                    node_id="ch002_n0002",
                    book_id="bk_rep",
                    chapter_idx=2,
                    chapter_id="ch002",
                    chapter_title="友の家",
                    seq=4,
                    node_type="paragraph",
                    text="放課後に友人の家を訪ねた。",
                ),
            ]
        )

        plan = prepare_md_alignment(db, "bk_rep", md_path, window_margin=5)
        assert len(plan.sections) == 2

        batch = fetch_batch(db, "bk_rep", "repair_translation", chapter_idx=1)
        assert batch["task_type"] == "repair_translation"
        assert len(batch["items"]) == 2
        assert len(batch["md_window"]) >= 2

        commit_res = commit_batch(
            db,
            "bk_rep",
            "repair_translation",
            {
                "anchor_map": batch["anchor_map"],
                "translations_by_anchor": {
                    "P0001": "春天的感冒",
                    "P0002": "教室的窗外吹来冷风。",
                },
            },
            model_used="neon",
            effort_used="medium",
        )
        assert commit_res["repaired_nodes"] == 2
        assert Path(commit_res["snapshot_path"]).is_file()
        n2 = db.get_ir_node("ch001_n0002")
        assert n2 is not None and n2.translated_text == "教室的窗外吹来冷风。"

        # Verify apply_repaired_sections_dir re-imports snapshots cleanly
        applied = apply_repaired_sections_dir(db, "bk_rep", db_path.parent / "repaired_sections")
        assert applied["applied_nodes"] == 2


# ---------------------------------------------------------------------------
# Issue #7: MCP hot-reload staleness alert & dev sync-plugin command
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mcp_dev_warning_when_source_mtime_advances(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import folio.mcp_server as ms

    mtimes = iter([1000.0, 2000.0])
    monkeypatch.setattr(ms, "_latest_folio_source_mtime", lambda: next(mtimes, 2000.0))
    monkeypatch.setenv("FOLIO_RECENT_MODELS_PATH", str(tmp_path / "recent.json"))

    server = create_mcp_server()
    res = await server.call_tool(
        "book_get_config",
        {"workspace": str(tmp_path), "global_config_path": str(tmp_path / "no_global.toml")},
    )
    assert not res.is_error
    sc = getattr(res, "structured_content", None) or getattr(res, "structuredContent", None)
    assert isinstance(sc, dict)
    data: dict[str, Any] = dict(sc)
    assert "dev_warning" in data
    assert "restart" in data["dev_warning"].lower()

    # Verify CLI `folio dev sync-plugin` preserves custom mcp_config.json
    plugin_dst = tmp_path / "installed_plugin"
    plugin_dst.mkdir()
    custom_mcp = '{"mcpServers": {"folio": {"command": "custom-folio-mcp"}}}'
    (plugin_dst / "mcp_config.json").write_text(custom_mcp, encoding="utf-8")

    cli_res = runner.invoke(app, ["dev", "sync-plugin", "--target", str(plugin_dst)])
    assert cli_res.exit_code == 0, cli_res.output
    assert (plugin_dst / "mcp_config.json").read_text(encoding="utf-8") == custom_mcp
    assert (plugin_dst / "skills" / "folio" / "SKILL.md").is_file()


# ---------------------------------------------------------------------------
# Issue #8: EPUB + Scanned PDF illustration extraction & non-destructive backfill
# ---------------------------------------------------------------------------


def _build_tricky_illustrated_epub(epub_path: Path) -> Path:
    """Create an EPUB covering all real-world illustration markup patterns."""
    cover_png = _make_png_bytes((200, 180, 160))
    fig1_png = _make_png_bytes((220, 80, 80))
    fig2_png = _make_png_bytes((80, 200, 80))
    fig3_png = _make_png_bytes((80, 80, 220))
    fig4_png = _make_png_bytes((200, 200, 60))
    plate_png = _make_png_bytes((180, 80, 200))
    dup1_png = _make_png_bytes((60, 180, 180))
    dup2_png = _make_png_bytes((140, 140, 140))

    container_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        '<rootfiles><rootfile full-path="OEBPS/content.opf" '
        'media-type="application/oebps-package+xml"/></rootfiles></container>'
    )
    opf_xml = """<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="uid">urn:uuid:illus-test-001</dc:identifier>
    <dc:title>Illustrated Book</dc:title>
    <dc:language>en</dc:language>
  </metadata>
  <manifest>
    <item id="cover_img" href="images/cover.png" media-type="image/png" properties="cover-image"/>
    <item id="fig1" href="images/fig1.png" media-type="image/png"/>
    <item id="fig2" href="images/fig2.png" media-type="image/png"/>
    <item id="fig3" href="images/fig3.png" media-type="image/png"/>
    <item id="fig4" href="images/fig4.png" media-type="image/png"/>
    <item id="plate_img" href="images/plate.png" media-type="image/png"/>
    <item id="dup1" href="images/ch1/same.png" media-type="image/png"/>
    <item id="dup2" href="images/ch2/same.png" media-type="image/png"/>
    <item id="cover_doc" href="text/cover.xhtml" media-type="application/xhtml+xml"/>
    <item id="ch1" href="text/ch1.xhtml" media-type="application/xhtml+xml"/>
    <item id="plate_doc" href="text/plate.xhtml" media-type="application/xhtml+xml"/>
    <item id="ch2" href="text/ch2.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine>
    <itemref idref="cover_doc"/>
    <itemref idref="ch1"/>
    <itemref idref="plate_doc"/>
    <itemref idref="ch2"/>
  </spine>
</package>
"""
    cover_xhtml = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
<head><title>Cover</title></head>
<body><div><img src="../images/cover.png" alt="Cover"/></div></body></html>
"""
    ch1_xhtml = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:xlink="http://www.w3.org/1999/xlink">
<head><title>Chapter 1</title></head>
<body>
  <h1>Chapter 1</h1>
  <p>Opening paragraph before the first illustration.</p>
  <div class="illus"><img src="../images/fig1.png" alt="Figure One"/></div>
  <p class="pic"><img src="../images/fig2.png" alt="Figure Two"/></p>
  <p>Mixed paragraph with inline image.<img src="../images/fig3.png" alt="Figure Three"/></p>
  <div class="svg-wrap">
    <svg viewBox="0 0 120 90"><image xlink:href="../images/fig4.png"/></svg>
  </div>
  <p><img src="../images/ch1/same.png" alt="Ch1 Dup"/></p>
</body></html>
"""
    # Mid-book full-page image-only plate (MUST NOT be discarded as cover!)
    plate_xhtml = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
<head><title>Plate I</title></head>
<body><div class="plate"><img src="../images/plate.png" alt="Full Page Plate"/></div></body></html>
"""
    ch2_xhtml = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
<head><title>Chapter 2</title></head>
<body>
  <h1>Chapter 2</h1>
  <p>Second chapter body text.</p>
  <figure>
    <img src="../images/ch2/same.png" alt="Ch2 Dup"/>
    <figcaption>Caption for chapter 2.</figcaption>
  </figure>
</body></html>
"""
    with zipfile.ZipFile(epub_path, "w") as zf:
        zf.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container_xml)
        zf.writestr("OEBPS/content.opf", opf_xml)
        zf.writestr("OEBPS/images/cover.png", cover_png)
        zf.writestr("OEBPS/images/fig1.png", fig1_png)
        zf.writestr("OEBPS/images/fig2.png", fig2_png)
        zf.writestr("OEBPS/images/fig3.png", fig3_png)
        zf.writestr("OEBPS/images/fig4.png", fig4_png)
        zf.writestr("OEBPS/images/plate.png", plate_png)
        zf.writestr("OEBPS/images/ch1/same.png", dup1_png)
        zf.writestr("OEBPS/images/ch2/same.png", dup2_png)
        zf.writestr("OEBPS/text/cover.xhtml", cover_xhtml)
        zf.writestr("OEBPS/text/ch1.xhtml", ch1_xhtml)
        zf.writestr("OEBPS/text/plate.xhtml", plate_xhtml)
        zf.writestr("OEBPS/text/ch2.xhtml", ch2_xhtml)
    return epub_path


def test_epub_preserves_all_illustration_patterns_and_backfills_translated_book(
    tmp_path: Path,
) -> None:
    src_epub = _build_tricky_illustrated_epub(tmp_path / "tricky.epub")
    bdir = tmp_path / ".book_build" / "tricky"
    db_path = bdir / "book.sqlite"
    assets_dir = bdir / "assets"

    with BookDB(db_path) as db:
        res = ingest_epub(src_epub, db, book_slug="tricky", assets_dir=assets_dir)
        # All 7 body images extracted (fig1, fig2, fig3, fig4, ch1/same, mid-book plate, ch2/same)
        assert res.images_extracted == 7
        assert res.book.cover_path == "cover.png"

        # Verify duplicate basename images got disambiguated files in assets/
        img_nodes = [
            n for n in db.list_ir_nodes(res.book.book_id) if n.node_type == "image"
        ]
        assert len({n.rich_data["image_src"] for n in img_nodes}) == 7

        # Verify image caption enters translation batch queue
        tr_batch = fetch_batch(db, res.book.book_id, "translate", chapter_idx=3)
        assert any(
            it["node_type"] == "image" and "Caption for chapter 2" in it["text"]
            for it in tr_batch["items"]
        )

        # Compile EPUB 3 and verify validator checks all <img> links cleanly
        out_epub = tmp_path / "out_tricky.epub"
        compiled = compile_epub3(
            db, res.book.book_id, out_epub, assets_dir=assets_dir, run_validation=True
        )
        assert compiled.validation is not None and compiled.validation.ok is True
        assert compiled.validation.stats["broken_links"] == 0
        assert compiled.validation.stats["image_elements"] == 7
        assert compiled.validation.stats["images_in_manifest"] == 8  # 7 body + 1 cover

    # Simulate an ALREADY-TRANSLATED book that originally lost all its illustrations
    old_bdir = tmp_path / ".book_build" / "old_book"
    old_db_path = old_bdir / "book.sqlite"
    with BookDB(old_db_path) as db:
        res_old = ingest_epub(src_epub, db, book_slug="old_book", assets_dir=old_bdir / "assets")
        # Strip out all image nodes & add translations to simulate the user's first book
        non_img_nodes = [
            n
            for n in db.list_ir_nodes(res_old.book.book_id, include_stripped=True)
            if n.node_type != "image"
        ]
        for n in non_img_nodes:
            if not n.is_stripped and n.text.strip():
                n.translated_text = f"【已译】{n.text}"
                n.status = "translated"
        db.replace_ir_nodes(res_old.book.book_id, non_img_nodes)

        bf1 = backfill_illustrations(
            db, res_old.book.book_id, assets_dir=old_bdir / "assets"
        )
        assert bf1.images_inserted == 7
        assert bf1.preserved_translations > 0

        # All existing translations must remain 100% intact
        after_nodes = db.list_ir_nodes(res_old.book.book_id)
        translated_after = [n for n in after_nodes if n.translated_text is not None]
        assert len(translated_after) == bf1.preserved_translations
        assert all(n.translated_text.startswith("【已译】") for n in translated_after)  # type: ignore[union-attr]

        # Idempotent second run inserts 0 duplicates
        bf2 = backfill_illustrations(
            db, res_old.book.book_id, assets_dir=old_bdir / "assets"
        )
        assert bf2.images_inserted == 0
        assert bf2.images_skipped_existing == 7

        out_backfilled = tmp_path / "backfilled.epub"
        c_res = compile_epub3(
            db, res_old.book.book_id, out_backfilled, assets_dir=old_bdir / "assets"
        )
        assert c_res.validation is not None and c_res.validation.ok is True
        assert c_res.validation.stats["image_elements"] == 7


def test_scanned_pdf_opencv_illustration_detection(tmp_path: Path) -> None:
    # Create a grayscale scan page (600x800) with a rich illustration block on the left half
    canvas = np.full((800, 600), 245, dtype=np.uint8)
    # Draw an illustration with hatching & shapes inside x=[60..280], y=[160..460]
    canvas[160:460, 60:280] = 180
    for y in range(170, 450, 12):
        canvas[y : y + 4, 70:270] = 40
    for x in range(80, 260, 18):
        canvas[180:440, x : x + 5] = 60

    # Mock OCR text boxes on the right half (should be masked out and NOT detected as illustration)
    ocr_boxes = [
        RawOCRBox(bbox=(420, 80, 460, 700), text="右栏正文内容。", confidence=0.96),
        RawOCRBox(bbox=(340, 80, 380, 700), text="中栏正文内容。", confidence=0.96),
    ]
    assets_dir = tmp_path / "assets"
    ills = detect_and_extract_scan_illustrations(
        canvas,
        ocr_boxes,
        assets_dir=assets_dir,
        page_num=5,
        segment_idx=1,
    )
    assert len(ills) == 1
    assert (assets_dir / ills[0]["image_src"]).is_file()
    bx0, by0, bx1, by1 = ills[0]["bbox"]
    assert bx0 <= 70 and bx1 >= 270 and by0 <= 170 and by1 >= 450

    # Ensure validate_epub flags broken image links if an asset is removed
    bad_epub = tmp_path / "broken_img.epub"
    good_epub = _build_tricky_illustrated_epub(tmp_path / "good_for_break.epub")
    with (
        zipfile.ZipFile(good_epub, "r") as zin,
        zipfile.ZipFile(bad_epub, "w") as zout,
    ):
        for info in zin.infolist():
            if info.filename == "OEBPS/images/fig1.png":
                continue
            zout.writestr(info, zin.read(info.filename))
    rep = validate_epub(bad_epub)
    assert any(i.code in {"MISSING_MANIFEST_ASSET", "BROKEN_IMAGE_LINK"} for i in rep.issues)
