"""Tests for foliate-js (MIT) + Playwright (Apache-2.0) simulated-reader EPUB 3 QA."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from typer.testing import CliRunner

from folio.cli import app
from folio.core.config import resolve_config
from folio.core.db import BookDB
from folio.core.ir import EntityRecord
from folio.emit.epub3 import compile_epub3
from folio.ingest.epub_in import ingest_epub
from folio.mcp_server import create_mcp_server
from folio.qa.epubcheck import _parse_epubcheck_lines, run_epubcheck
from folio.qa.models import ScreenshotRecord
from folio.qa.reader_qa import (
    _chunk_visual_batches,
    commit_visual_qa_review,
    parse_viewport_specs,
    run_reader_qa,
)
from folio.qa.runtime import inspect_qa_runtime
from tests.fixtures.make_synthetic_epub import build_synthetic_epub

runner = CliRunner()


def _result_data(call_result: Any) -> dict[str, Any]:
    if getattr(call_result, "structuredContent", None) is not None:
        return dict(call_result.structuredContent)
    if getattr(call_result, "structured_content", None) is not None:
        return dict(call_result.structured_content)
    content = getattr(call_result, "content", None) or []
    return json.loads(getattr(content[0], "text", "{}"))


def test_qa_config_overrides_and_viewports(tmp_path: Path) -> None:
    cfg = resolve_config(
        workspace=tmp_path,
        global_config_path=tmp_path / "missing.toml",
        overrides=[
            "qa.browser=chrome",
            "qa.viewports=mobile,ereader:600x800",
            "qa.max_pages_per_chapter=4",
            "qa.run_epubcheck=false",
        ],
    )
    assert cfg.qa.browser == "chrome"
    assert cfg.qa.viewports == ["mobile", "ereader:600x800"]
    assert cfg.qa.max_pages_per_chapter == 4
    assert cfg.qa.run_epubcheck is False

    vps = parse_viewport_specs(cfg.qa.viewports)
    assert [(v.name, v.width, v.height) for v in vps] == [
        ("mobile", 390, 844),
        ("ereader", 600, 800),
    ]


def test_epubcheck_parser_handles_both_formats_and_skip(tmp_path: Path) -> None:
    sample_out = "\n".join(
        [
            "ERROR - RSC-005 - book.epub/OEBPS/content.opf:21:10 - missing attribute",
            "WARNING(CSS-008): OEBPS/styles/base.css(10,4): vendor prefix warning",
            "FATAL - PKG-001 - book.epub - broken zip",
        ]
    )
    parsed = _parse_epubcheck_lines(sample_out)
    assert len(parsed) == 3
    assert parsed[0].severity == "error" and parsed[0].code == "RSC-005"
    assert parsed[1].severity == "warning" and parsed[1].code == "CSS-008"
    assert parsed[2].severity == "fatal" and parsed[2].code == "PKG-001"

    skipped = run_epubcheck(tmp_path / "dummy.epub", skip=True)
    assert skipped.skipped is True and skipped.ok is True


def test_visual_batch_chunking_enforces_max_eight_images() -> None:
    shots = [
        ScreenshotRecord(
            id=f"shot_{i:02d}",
            viewport="mobile",
            stage="toc",
            label=f"s{i}",
            path=f"/tmp/{i}.png",
            filename=f"{i:02d}.png",
        )
        for i in range(1, 20)
    ]
    batches = _chunk_visual_batches(shots, max_per_batch=12)  # clamped to <=8
    assert len(batches) == 3
    assert all(len(b.images) <= 8 for b in batches)
    assert sum(len(b.images) for b in batches) == 19
    assert [b.batch_index for b in batches] == [1, 2, 3]
    assert all(b.total_batches == 3 for b in batches)


@pytest.mark.asyncio
async def test_e2e_foliate_js_reader_qa_and_mcp_commit(tmp_path: Path) -> None:
    rt = inspect_qa_runtime()
    if not rt.ready:
        pytest.skip(f"QA browser/foliate-js runtime not available in test env: {rt.message}")

    # Build a folio EPUB 3 containing chapters, footnotes, X-Ray popups, and back-of-book index
    src_epub = build_synthetic_epub(tmp_path / "source.epub")
    slug = "qa_demo"
    bdir = tmp_path / ".book_build" / slug
    bdir.mkdir(parents=True, exist_ok=True)
    db = BookDB(bdir / "book.sqlite")
    ingest_epub(src_epub, db, assets_dir=bdir / "assets")
    book = db.list_books()[0]
    db.upsert_entities(
        [
            EntityRecord(
                book_id=book.book_id,
                entity_id="ent_arnaldo",
                canonical_name="阿纳尔多·墨索里尼",
                source_name="Arnaldo Mussolini",
                aliases=["阿纳尔多"],
                entity_type="person",
                lifespan="1885–1931",
                summary="贝尼托之弟，长期主持《意大利人民报》。",
                locked=True,
            )
        ]
    )
    cfg = resolve_config(
        workspace=tmp_path,
        global_config_path=tmp_path / "missing.toml",
        overrides=["xray.enabled=true", "xray.skip_common_entities=false"],
    )
    epub_path = bdir / f"{slug}.epub"
    compile_epub3(db, book.book_id, epub_path, config=cfg, assets_dir=bdir / "assets")
    db.close()

    # 1. Execute full QA via FastMCP tool `book_run_reader_qa`
    server = create_mcp_server()
    res_qa = await server.call_tool(
        "book_run_reader_qa",
        {
            "slug_or_epub": slug,
            "workspace": str(tmp_path),
            "viewports": ["mobile", "tablet"],
        },
    )
    assert not res_qa.is_error
    qa_data = _result_data(res_qa)
    assert qa_data["card_type"] == "qa"
    assert qa_data["ok"] is True
    assert qa_data["structural_ok"] is True
    assert qa_data["reader_ok"] is True
    assert qa_data["validation"]["ok"] is True
    if qa_data["epubcheck"]["available"]:
        assert qa_data["epubcheck"]["ok"] is True
        assert qa_data["epubcheck"]["error_count"] == 0

    assert len(qa_data["viewports"]) == 2
    for vp in qa_data["viewports"]:
        assert vp["cover_ok"] is True
        assert vp["toc_jumps_tested"] >= 3
        assert vp["toc_jumps_ok"] == vp["toc_jumps_tested"]
        assert vp["overflow_pages"] == 0
        assert vp["blank_pages"] == 0
        assert vp["broken_images"] == 0
        assert vp["dead_toc_hits"] == 0
        assert vp["fn_popups_tested"] >= 1 and vp["fn_popups_ok"] == vp["fn_popups_tested"]
        assert vp["xray_popups_tested"] >= 1 and vp["xray_popups_ok"] == vp["xray_popups_tested"]
        assert vp["backlinks_tested"] >= 2 and vp["backlinks_ok"] == vp["backlinks_tested"]
        assert set(vp["themes_tested"]) >= {"day", "sepia", "night"}
        assert vp["font_stress_tested"] is True and vp["font_stress_ok"] is True
        assert vp["index_backlink_tested"] is True and vp["index_backlink_ok"] is True
        assert vp["console_errors"] == 0

    # Verify visual batches obey <=8 images/batch and every PNG is readable
    batches = qa_data["visual_batches"]
    assert len(batches) >= 1
    for batch in batches:
        assert 1 <= len(batch["images"]) <= 8
        for img in batch["images"]:
            png_path = Path(img["path"])
            assert png_path.is_file()
            with Image.open(png_path) as im:
                assert im.width > 100 and im.height > 100

    # 2. Commit VLM picky-reader findings via `book_commit_qa_review`
    all_names = [img["filename"] for b in batches for img in b["images"]]
    res_commit = await server.call_tool(
        "book_commit_qa_review",
        {
            "slug_or_epub": slug,
            "workspace": str(tmp_path),
            "model_used": "gemini-4-helium",
            "effort_used": "medium",
            "visual_review": {
                "verdict": "pass_with_warnings",
                "summary": "整体阅读体验流畅，双视口及三主题表现良好。",
                "inspected_screenshots": all_names,
                "findings": [
                    {
                        "severity": "nit",
                        "category": "typography",
                        "screenshot": all_names[0],
                        "viewport": "mobile",
                        "description": "章首标题上方留白可略微收紧。",
                        "suggestion": "将 h1.chapter-title margin-top 调整为 1.2em。",
                    }
                ],
            },
        },
    )
    assert not res_commit.is_error
    commit_data = _result_data(res_commit)
    assert commit_data["ok"] is True
    assert commit_data["verdict"] == "pass_with_warnings"
    assert commit_data["findings_count"] == 1

    md_text = Path(commit_data["report_md_path"]).read_text(encoding="utf-8")
    assert "## 视觉复核结论" in md_text
    assert "章首标题上方留白可略微收紧" in md_text

    # 3. Verify `fail` visual verdict flips overall `ok` to False
    failed_report = commit_visual_qa_review(
        bdir / "qa",
        {
            "verdict": "fail",
            "summary": "模拟严重视觉缺陷阻断。",
            "inspected_screenshots": all_names[:1],
            "findings": [
                {
                    "severity": "critical",
                    "category": "contrast",
                    "screenshot": all_names[0],
                    "description": "模拟严重对比度失效。",
                }
            ],
        },
    )
    assert failed_report.ok is False


def test_cli_qa_setup_no_install() -> None:
    res = runner.invoke(app, ["qa", "setup", "--no-install"])
    assert res.exit_code in (0, 2)
    data = json.loads(res.stdout)
    assert "runtime_dir" in data
    assert "foliate_js_ready" in data
    assert "playwright_ready" in data


def test_run_reader_qa_direct_python_api_missing_epub_fails(tmp_path: Path) -> None:
    rt = inspect_qa_runtime()
    if not rt.ready:
        pytest.skip("QA runtime not installed")
    with pytest.raises(FileNotFoundError):
        run_reader_qa(tmp_path / "does_not_exist.epub", tmp_path / "qa_out")
