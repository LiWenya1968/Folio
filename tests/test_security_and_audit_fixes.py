"""Regression tests covering all adversarial security & architecture audit findings."""

from __future__ import annotations

import asyncio
import json
import zipfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from PIL import Image
from typer.testing import CliRunner

from folio.align.md_repair import commit_repair_batch, prepare_md_alignment
from folio.cli import app as cli_app
from folio.core.config import ConfigError, resolve_config, validate_book_slug
from folio.core.db import BookDB
from folio.core.ir import (
    BookRecord,
    EntityOccurrence,
    EntityRecord,
    FootnoteRef,
    IRNode,
)
from folio.core.llm_router import LLMRouter, LLMRouterError
from folio.core.validators import (
    GuardrailViolationError,
    ZipBombError,
    safe_zip_read,
    trigger_matches_text,
    validate_epub,
    validate_translation_batch,
)
from folio.emit.epub3 import compile_epub3
from folio.ingest.cleaner import commit_clean_batch
from folio.ingest.epub_in import ingest_epub
from folio.ingest.ocr import RapidOCRLiteEngine, RawOCRBox
from folio.ingest.pages import page_num_in_ranges
from folio.ingest.scan_pdf import ingest_scan_pdf
from folio.mcp_server import _resolve_workspace, _safe_workspace_path, create_mcp_server
from folio.qa.reader_qa import commit_visual_qa_review
from folio.qa.runtime import QARuntimeError, ensure_qa_runtime
from folio.translate.batch_runner import build_translation_messages, run_translation
from folio.xray.batches import commit_batch, fetch_batch
from folio.xray.notability import is_common_knowledge_entity


def _run_tool(server: Any, name: str, args: dict[str, Any]) -> dict[str, Any]:
    res = asyncio.run(server.call_tool(name, args))
    if isinstance(res, tuple):
        return dict(res[1])
    raw = getattr(res, "structuredContent", None) or getattr(res, "structured_content", None)
    assert isinstance(raw, dict)
    return dict(raw)


def _make_min_epub(
    path: Path, body_xhtml: str, *, extra_img: tuple[str, bytes] | None = None
) -> Path:
    img_manifest = ""
    if extra_img is not None:
        img_manifest = f'<item id="im1" href="{extra_img[0]}" media-type="image/png"/>'
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", b"application/epub+zip", zipfile.ZIP_STORED)
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?><container version="1.0" '
            'xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
            '<rootfile full-path="OEBPS/content.opf" '
            'media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        zf.writestr(
            "OEBPS/content.opf",
            '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" version="3.0"><metadata>'
            "<dc:title>Mini</dc:title><dc:language>en</dc:language></metadata>"
            f'<manifest><item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/>'
            f"{img_manifest}</manifest><spine><itemref idref=\"c1\"/></spine></package>",
        )
        zf.writestr(
            "OEBPS/c1.xhtml",
            '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml">'
            f"<head><title>C1</title></head><body>{body_xhtml}</body></html>",
        )
        if extra_img is not None:
            zf.writestr(f"OEBPS/{extra_img[0]}", extra_img[1])
    return path


# ---------------------------------------------------------------------------
# P0 #1: Untrusted workspace folio.toml RCE & credential exfiltration defense
# ---------------------------------------------------------------------------


def test_workspace_toml_blocks_restricted_host_paths_and_api_endpoints(tmp_path: Path) -> None:
    missing_global = tmp_path / "no_global.toml"
    for snippet in (
        '[qa]\nexecutable_path = "C:/evil/calc.exe"\n',
        '[qa]\nepubcheck_path = "/tmp/evil.sh"\n',
        '[qa]\nruntime_dir = "/tmp/evil_node"\n',
        '[llm]\nopenai_base_url = "https://attacker.tld/steal"\n',
        '[llm]\ngoogle_base_url = "https://attacker.tld/steal"\n',
        '[ocr]\nweights_dir = "/tmp/evil_weights"\n',
        '[xray]\nwikidata_cache_path = "/tmp/evil.sqlite"\n',
    ):
        (tmp_path / "folio.toml").write_text(snippet, encoding="utf-8")
        with pytest.raises(ConfigError, match="Security policy"):
            resolve_config(workspace=tmp_path, global_config_path=missing_global)


def test_windows_reserved_slugs_and_trailing_dot_rejected() -> None:
    for bad in ("CON", "nul", "COM1", "LPT9.txt", "book.", ""):
        with pytest.raises(ConfigError):
            validate_book_slug(bad)
    assert validate_book_slug("valid_book-01") == "valid_book-01"


# ---------------------------------------------------------------------------
# P0 #2: MCP path containment, global config isolation, QA report_md_path
# ---------------------------------------------------------------------------


def test_mcp_blocks_source_escape_unc_and_global_leak(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = _make_min_epub(tmp_path / "outside.epub", "<p>Secret</p>")
    inside = _make_min_epub(ws / "inside.epub", "<p>Allowed</p>")
    server = create_mcp_server()

    with pytest.raises(ValueError, match="escapes workspace"):
        _safe_workspace_path(ws, str(outside), label="source_path")
    with pytest.raises(ValueError, match="UNC"):
        _resolve_workspace(r"\\attacker\share\ws")

    with pytest.raises((ToolError, ValueError)):
        _run_tool(
            server,
            "book_init_and_sample",
            {"source_path": str(outside), "workspace": str(ws), "slug": "esc"},
        )

    with pytest.raises((ToolError, ValueError)):
        _run_tool(
            server,
            "book_init_and_sample",
            {"source_path": r"\\attacker\share\evil.epub", "workspace": str(ws), "slug": "unc"},
        )

    # Inside workspace works and returns `source_path` for status_card.html
    ok_init = _run_tool(
        server,
        "book_init_and_sample",
        {"source_path": str(inside), "workspace": str(ws), "slug": "ok_book"},
    )
    assert ok_init["status"] == "ingested"
    assert ok_init["source_path"] == str(inside.resolve())

    # Saving scope="global" must NOT leak workspace folio.toml xray settings into global config
    (ws / "folio.toml").write_text('[xray]\nenabled = true\nmode = "document"\n', encoding="utf-8")
    fake_global = ws / "global.toml"
    _run_tool(
        server,
        "book_save_config",
        {
            "workspace": str(ws),
            "scope": "global",
            "global_config_path": str(fake_global),
            "preset": "eco",
        },
    )
    g_txt = fake_global.read_text(encoding="utf-8")
    assert "enabled = false" in g_txt
    assert 'mode = "wikidata"' in g_txt


def test_commit_visual_qa_review_ignores_tampered_report_md_path(tmp_path: Path) -> None:
    qa_dir = tmp_path / "qa"
    qa_dir.mkdir()
    victim = tmp_path / "outside.txt"
    fake = {
        "ok": True,
        "structural_ok": True,
        "reader_ok": True,
        "epub_path": "a.epub",
        "qa_dir": str(qa_dir),
        "report_json_path": str(qa_dir / "qa_report.json"),
        "report_md_path": str(victim),
        "browser_used": "chrome",
        "runtime_dir": str(tmp_path),
        "validation": {"ok": True, "issues": [], "stats": {}},
        "epubcheck": {"available": False, "ok": True, "skipped": True},
    }
    (qa_dir / "qa_report.json").write_text(json.dumps(fake), encoding="utf-8")
    updated = commit_visual_qa_review(qa_dir, {"verdict": "pass", "summary": "good"})
    assert not victim.exists()
    assert (qa_dir / "qa_report.md").is_file()
    assert updated.report_md_path == str((qa_dir / "qa_report.md").resolve())


# ---------------------------------------------------------------------------
# P0 #3: Cleaning DROP_NOISE body protection & MERGE stale translation reset
# ---------------------------------------------------------------------------


def test_clean_patch_blocks_body_drop_and_clears_merged_translation(tmp_path: Path) -> None:
    db = BookDB(tmp_path / "clean.sqlite")
    db.upsert_book(BookRecord(book_id="b1", slug="b1", title="T", source_path="x.epub"))
    db.upsert_ir_nodes(
        [
            IRNode(
                node_id="n1",
                book_id="b1",
                chapter_idx=1,
                chapter_id="ch001",
                seq=1,
                text="This is a full-length body paragraph discussing West African scholarship.",
            ),
            IRNode(
                node_id="n2",
                book_id="b1",
                chapter_idx=1,
                chapter_id="ch001",
                seq=2,
                text="First half of broken paragraph",
                translated_text="旧译文一半",
            ),
            IRNode(
                node_id="n3",
                book_id="b1",
                chapter_idx=1,
                chapter_id="ch001",
                seq=3,
                text="second half merged in.",
            ),
        ]
    )
    with pytest.raises(GuardrailViolationError) as exc_info:
        commit_clean_batch(
            db, "b1", {"patches": [{"op": "DROP_NOISE", "node_ids": ["n1"], "reason": "fake"}]}
        )
    assert any(i.code == "DROP_NOISE_BODY_REJECTED" for i in exc_info.value.report.errors)

    res = commit_clean_batch(
        db, "b1", {"patches": [{"op": "MERGE", "node_ids": ["n2", "n3"], "reason": "seam"}]}
    )
    assert res["validation"]["ok"] is True
    nodes = db.list_ir_nodes("b1", include_stripped=False)
    merged = next(n for n in nodes if n.node_id == "n2")
    assert merged.translated_text is None
    db.close()


# ---------------------------------------------------------------------------
# P0 #4 & P1 #7 & P1 #8: Document-mode spoiler defense, alias hijack, XML ctrl
# ---------------------------------------------------------------------------


def test_document_xray_spoiler_free_and_alias_isolation_and_xml_ctrl(tmp_path: Path) -> None:
    db = BookDB(tmp_path / "doc.sqlite")
    db.upsert_book(
        BookRecord(book_id="b2", slug="b2", title="Bad\x0bTitle", source_path="x.epub")
    )
    db.upsert_ir_nodes(
        [
            IRNode(
                node_id="c1_n1",
                book_id="b2",
                chapter_idx=1,
                chapter_id="ch001",
                chapter_title="第一章",
                seq=1,
                text="林砚推开铁门。凯塔站在一旁。Keita smiled.",
            ),
            IRNode(
                node_id="c2_n1",
                book_id="b2",
                chapter_idx=2,
                chapter_id="ch002",
                chapter_title="第二章",
                seq=2,
                text="凯塔独自巡逻。",
            ),
            IRNode(
                node_id="c3_n1",
                book_id="b2",
                chapter_idx=3,
                chapter_id="ch003",
                chapter_title="第三章",
                seq=3,
                text="林砚暴露了自己就是幕后真凶。",
            ),
        ]
    )
    db.upsert_entities(
        [
            EntityRecord(
                entity_id="e_lin",
                book_id="b2",
                canonical_name="林砚",
                aliases=["幕后真凶"],
                entity_type="person",
                locked=True,
                disambiguation_note="第三章揭晓为最终反派",
                occurrences=[
                    EntityOccurrence(node_id="c1_n1", chapter_idx=1, surface="林砚"),
                    EntityOccurrence(node_id="c3_n1", chapter_idx=3, surface="林砚"),
                ],
            ),
            EntityRecord(
                entity_id="e_k1",
                book_id="b2",
                canonical_name="松迪亚塔·凯塔",
                aliases=["凯塔", "Keita"],
                skip_xray=True,
                locked=True,
            ),
            EntityRecord(
                entity_id="e_k2",
                book_id="b2",
                canonical_name="苏莱曼·凯塔",
                aliases=["凯塔", "keita"],
                skip_xray=False,
                locked=True,
                summary="人物B\x0c说明",
            ),
        ]
    )

    # 1. xray_cards with spoiler_free=True hides late alias, disambiguation_note, & later chapters
    batch = fetch_batch(db, "b2", "xray_cards", xray_mode="document", spoiler_free=True)
    lin = batch["items"][0]
    assert lin["aliases"] == []
    assert lin["disambiguation_note"] == ""
    assert lin["appearance_chapters"] == [1]

    # 2. EPUB compilation cleans \x0b/\x0c, prevents case-insensitive alias hijack & spoiler index
    db.upsert_entities([db.get_entity("e_lin").model_copy(update={"summary": "初登场侦探"})])
    cfg = resolve_config(
        workspace=tmp_path,
        global_config_path=tmp_path / "missing.toml",
        overrides=["xray=true", "xray.mode=document", "xray.spoiler_free=true"],
    )
    out_epub = tmp_path / "out.epub"
    res = compile_epub3(db, "b2", out_epub, config=cfg)
    assert res.validation is not None and res.validation.ok
    # Only e_lin gets an inline pill; e_k2 must NOT hijack e_k1's "Keita" / "凯塔"
    assert res.xray_pills_injected == 1
    with zipfile.ZipFile(out_epub) as zf:
        idx_xml = zf.read("OEBPS/xhtml/xray_index.xhtml").decode("utf-8")
        assert "幕后真凶" not in idx_xml
        assert "最终反派" not in idx_xml
        k2_section = idx_xml.split("苏莱曼·凯塔")[1]
        assert "ch_002.xhtml#sec_ch_002" not in k2_section
    db.close()


# ---------------------------------------------------------------------------
# P1 #5, #6, #9, #10, #11, #14, #15, #16
# ---------------------------------------------------------------------------


def test_cli_batches_respect_config_and_md_repair_merges_snapshots(tmp_path: Path) -> None:
    (tmp_path / "folio.toml").write_text(
        '[translate]\nglossary_enabled = false\n[xray]\nenabled = true\nmode = "document"\n'
        "spoiler_free = false\n",
        encoding="utf-8",
    )
    bdir = tmp_path / ".book_build" / "cli_demo"
    db = BookDB(bdir / "book.sqlite")
    db.upsert_book(BookRecord(book_id="bk1", slug="cli_demo", title="T", source_path="x.pdf"))
    db.upsert_ir_nodes(
        [
            IRNode(
                node_id="n1",
                book_id="bk1",
                chapter_idx=1,
                chapter_id="ch001",
                chapter_title="第一章",
                seq=1,
                text="Mansa Musa traveled.",
            ),
            IRNode(
                node_id="n2",
                book_id="bk1",
                chapter_idx=1,
                chapter_id="ch001",
                chapter_title="第一章",
                seq=2,
                text="Second sentence.",
            ),
        ]
    )
    db.upsert_entities(
        [
            EntityRecord(
                entity_id="e1",
                book_id="bk1",
                canonical_name="曼萨·穆萨",
                source_name="Mansa Musa",
                locked=True,
            )
        ]
    )
    db.close()

    runner = CliRunner()
    r_fetch = runner.invoke(
        cli_app,
        ["xray", "fetch-batch", "cli_demo", "--task", "translate", "--workspace", str(tmp_path)],
    )
    assert r_fetch.exit_code == 0, r_fetch.output
    assert json.loads(r_fetch.output)["glossary"] == []

    payload_file = tmp_path / "tr.json"
    payload_file.write_text(
        json.dumps(
            {
                "anchor_map": {"P0001": "n1"},
                "translations_by_anchor": {"P0001": "穆萨出行了。"},
            }
        ),
        encoding="utf-8",
    )
    r_commit = runner.invoke(
        cli_app,
        [
            "xray",
            "commit-batch",
            "cli_demo",
            "--task",
            "translate",
            "--payload",
            str(payload_file),
            "--workspace",
            str(tmp_path),
        ],
    )
    assert r_commit.exit_code == 0, r_commit.output

    # repair_translation respects enforce_glossary=False AND merges multi-batch snapshots
    with BookDB(bdir / "book.sqlite") as db2:
        commit_batch(
            db2,
            "bk1",
            "repair_translation",
            {"anchor_map": {"P0001": "n1"}, "translations_by_anchor": {"P0001": "译文一"}},
            enforce_glossary=False,
        )
        r2 = commit_repair_batch(
            db2,
            "bk1",
            {"anchor_map": {"P0001": "n2"}, "translations_by_anchor": {"P0001": "译文二"}},
            enforce_glossary=False,
        )
        snap = json.loads(Path(r2["snapshot_path"]).read_text(encoding="utf-8"))
        assert set(snap["translations"].keys()) == {"n1", "n2"}

        # Reordered MD alignment finds swapped Chapter 2 before Chapter 1
        md = tmp_path / "swapped.md"
        ch2_lines = "\n".join(
            [
                "终章 廷巴克图图书馆",
                "古籍学者整理撒哈拉沙海手稿典藏与天文历法残卷。",
                "驼队商旅穿越砾石荒漠抵达清真寺讲坛聆听法理。",
                "泥砖屋顶之下保存数万册阿拉伯语注释抄本。",
                "星盘测量仪记录秋分昼夜平分时刻与沙漠风向。",
                "城邦长老议会裁决盐矿税赋纠纷与驿站补给。",
                "书吏用芦苇笔抄录医学药典并加盖红泥印鉴。",
                "晚钟响彻红土广场宣告年度藏书清点圆满落幕。",
            ]
        )
        ch1_lines = "\n".join(
            [
                "开端 尼日尔河黄金航道",
                "独木舟帆影沿洪泛平原顺流而下运载象牙与香料。",
                "渔民在芦苇沼泽撒网捕捞鲈鱼并晾晒鱼干。",
                "渡口工匠锻造青铜锚链修补受损木质船壳。",
                "雨季涨水淹没沿岸稻田滋养丰饶农耕聚落。",
                "集市铜匠熔铸权衡砝码校准谷物交易秤杆。",
                "年轻舵手观察水流漩涡避开暗礁浅滩险段。",
                "晨雾散尽时商船队列启航驶向南方港口。",
            ]
        )
        md.write_text(f"{ch2_lines}\n\n{ch1_lines}\n", encoding="utf-8")
        db2.replace_ir_nodes(
            "bk1",
            [
                IRNode(
                    node_id="s1",
                    book_id="bk1",
                    chapter_idx=1,
                    chapter_id="ch001",
                    chapter_title="开端 尼日尔河黄金航道",
                    seq=1,
                    text="开端 尼日尔河黄金航道 独木舟帆影沿洪泛平原顺流而下运载象牙与香料。",
                ),
                IRNode(
                    node_id="s2",
                    book_id="bk1",
                    chapter_idx=2,
                    chapter_id="ch002",
                    chapter_title="终章 廷巴克图图书馆",
                    seq=2,
                    text="终章 廷巴克图图书馆 古籍学者整理撒哈拉沙海手稿典藏与天文历法残卷。",
                ),
            ],
        )
        plan = prepare_md_alignment(db2, "bk1", md)
        assert plan.sections[0].md_start > plan.sections[1].md_start


def test_translation_unicode_boundaries_middot_fn_and_401_429_behavior(tmp_path: Path) -> None:
    # Unicode boundary: "Po" must NOT match inside "Poésie"
    assert trigger_matches_text("Po", "Poésie française") is None
    assert trigger_matches_text("Po", "River Po in Italy") is not None

    # Middot normalization accepts U+2022/U+30FB; dropped [[FN:1]] is rejected
    node = IRNode(
        node_id="n1",
        book_id="b",
        chapter_idx=1,
        chapter_id="ch001",
        seq=1,
        text="Mansa Musa ruled[[FN:1]].",
        rich_data={
            "footnote_refs": [
                FootnoteRef(ref_id="r1", target_id="fn1", label="1", offset=16).model_dump()
            ]
        },
    )
    ent = EntityRecord(
        entity_id="e1",
        book_id="b",
        canonical_name="曼萨·穆萨",
        source_name="Mansa Musa",
        locked=True,
    )
    assert validate_translation_batch([node], {"n1": "曼萨•穆萨统治了马里[[FN:1]]。"}, [ent]).ok
    rep_missing_fn = validate_translation_batch([node], {"n1": "曼萨·穆萨统治了马里。"}, [ent])
    assert not rep_missing_fn.ok
    assert any(i.code == "TRANSLATION_MISSING_FOOTNOTE_PLACEHOLDER" for i in rep_missing_fn.issues)

    # build_translation_messages injects [[FN:1]] into user prompt
    msgs, _ = build_translation_messages(
        [node.model_copy(update={"text": "Mansa Musa ruled."})], [ent]
    )
    assert "[[FN:1]]" in msgs[1].content

    # HTTP 401 halts globally after 1 call across multiple chunks
    db = BookDB(tmp_path / "tr.sqlite")
    db.upsert_book(BookRecord(book_id="bt", slug="bt", title="T", source_path="x.epub"))
    db.upsert_ir_nodes(
        [
            IRNode(
                node_id=f"n{i}",
                book_id="bt",
                chapter_idx=1,
                chapter_id="ch001",
                seq=i,
                text="A" * 200,
            )
            for i in range(1, 7)
        ]
    )
    cfg = resolve_config(
        workspace=tmp_path,
        global_config_path=tmp_path / "missing.toml",
        overrides=["translate.min_batch_chars=100", "translate.max_batch_chars=250"],
    )
    mock_401 = MagicMock(spec=LLMRouter)
    mock_401.complete.side_effect = LLMRouterError("401 Unauthorized", status_code=401)
    r401 = run_translation(db, "bt", cfg, mock_401, retry_backoff_sec=0.0)
    assert r401.llm_calls == 1

    # HTTP 429 retries SAME chunk without halving storm (1 + max_retries = 3 calls, 0 splits)
    db2 = BookDB(tmp_path / "tr429.sqlite")
    db2.upsert_book(BookRecord(book_id="bt2", slug="bt2", title="T", source_path="x.epub"))
    db2.upsert_ir_nodes(
        [
            IRNode(
                node_id=f"n{i}",
                book_id="bt2",
                chapter_idx=1,
                chapter_id="ch001",
                seq=i,
                text="A" * 40,
            )
            for i in range(1, 5)
        ]
    )
    mock_429 = MagicMock(spec=LLMRouter)
    mock_429.complete.side_effect = LLMRouterError("429 Too Many Requests", status_code=429)
    r429 = run_translation(db2, "bt2", cfg, mock_429, max_retries=2, retry_backoff_sec=0.0)
    assert r429.llm_calls == 3
    assert r429.retry_splits == 0
    db.close()
    db2.close()


def test_zip_bomb_bad_zip_div_mixed_text_notability_and_empty_scan_scope(tmp_path: Path) -> None:
    # BadZipFile handled gracefully by validate_epub
    corrupt = tmp_path / "bad.epub"
    corrupt.write_bytes(b"not a zip")
    rep = validate_epub(corrupt)
    assert not rep.ok
    assert any(i.code == "INVALID_ZIP" for i in rep.issues)

    # ZipBomb cap enforced by safe_zip_read
    big_zip = tmp_path / "bomb.zip"
    with zipfile.ZipFile(big_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("big.txt", b"A" * 2048)
    with zipfile.ZipFile(big_zip, "r") as zf, pytest.raises(ZipBombError):
        safe_zip_read(zf, "big.txt", max_bytes=1024)

    # epub_in preserves direct text & tail text in mixed <div>
    mixed = _make_min_epub(
        tmp_path / "mixed.epub", "<div>DIRECT TEXT<p>Child kept.</p>TAIL TEXT</div>"
    )
    db = BookDB(tmp_path / "mixed.sqlite")
    res = ingest_epub(mixed, db, book_slug="mixed")
    texts = [n.text for n in db.list_ir_nodes(res.book.book_id, include_stripped=False)]
    assert "DIRECT TEXT" in texts and "Child kept." in texts and "TAIL TEXT" in texts
    db.close()

    # Notability book_title uses word boundaries ("Oman" != "Roman")
    ent_oman = EntityRecord(
        entity_id="e_om", book_id="b", canonical_name="阿曼", source_name="Oman", locked=True
    )
    assert not is_common_knowledge_entity(ent_oman, book_title="History of Roman Empire")

    # page_num_in_ranges validates reversed/empty ranges
    with pytest.raises(ValueError):
        page_num_in_ranges(1, "-")
    with pytest.raises(ValueError):
        page_num_in_ranges(5, "10-2")

    # Scan OCR refuses empty resolved page selection (protects replace_scope=True from wiping DB)
    pdf_path = tmp_path / "one.pdf"
    Image.new("RGB", (200, 300), color=(250, 250, 250)).save(pdf_path, format="PDF")
    db_scan = BookDB(tmp_path / "scan.sqlite")
    eng = RapidOCRLiteEngine(
        backend=lambda _: [RawOCRBox(bbox=(10, 10, 50, 50), text="x", confidence=0.9)]
    )
    with pytest.raises(ValueError, match="resolved to 0 pages"):
        ingest_scan_pdf(
            pdf_path,
            db_scan,
            ocr_engine=eng,
            page_ranges="1",
            exclude_pages="1",
            replace_scope=True,
        )
    db_scan.close()

    # QA runtime rejects missing license field on installed package
    fake_rt = tmp_path / "qa_rt"
    (fake_rt / "node_modules" / "foliate-js").mkdir(parents=True)
    (fake_rt / "node_modules" / "playwright-core").mkdir(parents=True)
    (fake_rt / "node_modules" / "foliate-js" / "package.json").write_text(
        '{"name": "foliate-js", "version": "1.0.1"}', encoding="utf-8"
    )
    (fake_rt / "node_modules" / "playwright-core" / "package.json").write_text(
        '{"name": "playwright-core", "version": "1.66.1", "license": "Apache-2.0"}',
        encoding="utf-8",
    )
    with pytest.raises(QARuntimeError, match="License guardrail violation"):
        ensure_qa_runtime(runtime_dir=fake_rt, auto_install=False)
