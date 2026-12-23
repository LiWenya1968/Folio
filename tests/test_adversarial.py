"""Adversarial regression suite covering P0/P1 findings across Milestones 1–4."""

from __future__ import annotations

import asyncio
import json
import re
import tomllib
import zipfile
from pathlib import Path

import httpx
import numpy as np
import pytest
import yaml
from mcp.server.mcpserver.exceptions import ToolError
from PIL import Image

from folio.core.config import (
    ConfigError,
    EmitConfig,
    LLMConfig,
    OCRConfig,
    build_dir_for_book,
    resolve_config,
    validate_book_slug,
)
from folio.core.db import BookDB
from folio.core.ir import BookRecord, CleanPatch, EntityRecord, FootnoteRef, InlineSpan, IRNode
from folio.core.llm_router import LLMMessage, LLMRouter, LLMRouterError
from folio.core.validators import (
    _validate_css,
    apply_clean_patches,
    entity_matches_text,
    validate_zero_tampering_diff,
)
from folio.emit.epub3 import compile_epub3
from folio.ingest.digital_pdf import assess_pdf_text_quality, ingest_digital_pdf
from folio.ingest.epub_in import ingest_epub
from folio.ingest.ocr import (
    OCRWeightPolicyError,
    PPOCRv6WeightsSpec,
    RapidOCRLiteEngine,
    RawOCRBox,
    postprocess_vertical_ocr_boxes,
    validate_ocr_weights_config,
)
from folio.ingest.scan_pdf import (
    CropBox,
    CropSpec,
    ingest_scan_pdf,
    preprocess_scan_page,
    split_two_tier_by_white_band,
)
from folio.mcp_server import create_mcp_server
from folio.translate.batch_runner import parse_anchored_translations, run_translation
from folio.xray.batches import commit_batch
from folio.xray.disambiguate import cluster_and_flag_conflicts, import_entities_yaml
from folio.xray.wikidata import WikidataClient, _parse_wikidata_year
from tests.test_pdf_and_ocr import _build_image_only_pdf, _build_minimal_digital_pdf, _text_op

PLUGIN_ROOT = Path(__file__).resolve().parents[1] / "antigravity"


def _run_tool(server, name: str, arguments: dict) -> dict:
    async def _call():
        return await server.call_tool(name, arguments)

    res = asyncio.run(_call())
    if hasattr(res, "structured_content") and isinstance(res.structured_content, dict):
        return res.structured_content
    if hasattr(res, "content") and res.content and hasattr(res.content[0], "text"):
        return json.loads(res.content[0].text)
    if isinstance(res, tuple):
        content, structured = res
        if isinstance(structured, dict):
            return structured
        if content and hasattr(content[0], "text"):
            return json.loads(content[0].text)
    if isinstance(res, list) and res and hasattr(res[0], "text"):
        return json.loads(res[0].text)
    if isinstance(res, dict):
        return res
    raise AssertionError(f"Unexpected tool response: {res!r}")


# ---------------------------------------------------------------------------
# 1. Security: Path Traversal, TOML Injection, Config Loss & UI XSS Hygiene
# ---------------------------------------------------------------------------


def test_slug_and_mcp_path_traversal_rejected(tmp_path: Path) -> None:
    for bad_slug in ("../escape", "..\\escape", "a/b", "a\\b", "..", ".", "foo\x00bar", ""):
        with pytest.raises(ConfigError):
            validate_book_slug(bad_slug)

    with pytest.raises(ConfigError):
        build_dir_for_book(tmp_path, "../../evil")

    server = create_mcp_server()
    with pytest.raises((ToolError, ConfigError, ValueError)):
        _run_tool(
            server,
            "book_get_config",
            {
                "workspace": str(tmp_path),
                "global_config_path": str(tmp_path.parent / "outside.toml"),
            },
        )

    # Seed a valid book, then attempt to emit EPUB outside workspace
    slug = "safe_book"
    db_path = build_dir_for_book(tmp_path, slug) / "book.sqlite"
    with BookDB(db_path) as db:
        db.upsert_book(
            BookRecord(
                book_id="bk_sec",
                slug=slug,
                title="Safe Book",
                source_path="safe.epub",
                source_format="epub",
            )
        )
        db.upsert_ir_nodes(
            [
                IRNode(
                    node_id="ch001_n0001",
                    book_id="bk_sec",
                    chapter_idx=1,
                    chapter_id="ch001",
                    chapter_title="Ch 1",
                    seq=1,
                    text="Hello world.",
                )
            ]
        )

    with pytest.raises((ToolError, ValueError)):
        _run_tool(
            server,
            "book_build_epub",
            {
                "workspace": str(tmp_path),
                "slug": slug,
                "out_path": str(tmp_path.parent / "escaped.epub"),
            },
        )


def test_book_save_config_preserves_llm_escapes_toml_and_resets_preset_slots(
    tmp_path: Path,
) -> None:
    # Restricted host paths & LLM endpoints live in global config (blocked in workspace folio.toml)
    global_toml = tmp_path / "global_config.toml"
    global_toml.write_text(
        '[llm]\nprovider = "openai"\nopenai_base_url = "https://example.test/v1"\n'
        'openai_api_key_env = "CUSTOM_KEY"\n\n'
        '[xray]\nwikidata_cache_path = "C:/cache/wd.sqlite"\n\n'
        '[slots]\ntranslate = "neon:high"\n',
        encoding="utf-8",
    )
    server = create_mcp_server()
    # Save global config with preset="eco" and slots=None + newline-injection attempt in weights_dir
    _run_tool(
        server,
        "book_save_config",
        {
            "workspace": str(tmp_path),
            "scope": "global",
            "global_config_path": str(global_toml),
            "preset": "eco",
            "ocr": {"weights_dir": 'safe_dir\n[llm]\nopenai_base_url = "http://evil"'},
        },
    )
    raw = global_toml.read_text(encoding="utf-8")
    parsed = tomllib.loads(raw)
    assert parsed["llm"]["openai_base_url"] == "https://example.test/v1"
    assert parsed["llm"]["openai_api_key_env"] == "CUSTOM_KEY"
    assert parsed["xray"]["wikidata_cache_path"] == "C:/cache/wd.sqlite"
    assert "\n" in parsed["ocr"]["weights_dir"]  # escaped cleanly, NOT injected as new TOML section
    # Switching preset with slots=None must reset old translate=neon:high override to eco default
    resolved = resolve_config(workspace=tmp_path, global_config_path=global_toml)
    assert resolved.preset == "eco"
    assert resolved.slots.translate.model == "gemini-4-helium"


def test_ui_html_xss_escaping_and_mcp_config_uses_project_flag() -> None:
    for ui_name in ("settings.html", "workbench.html", "status_card.html"):
        html = (PLUGIN_ROOT / "ui" / ui_name).read_text(encoding="utf-8")
        assert "function escHtml(" in html
        # No raw unescaped entity/book text interpolations inside innerHTML templates
        assert "${b.title}" not in html
        assert "${b.slug}" not in html
        assert "${e.canonical_name}" not in html
        assert "${e.source_name}" not in html
        assert "${e.summary}" not in html

    mcp_cfg = json.loads((PLUGIN_ROOT / "mcp_config.json").read_text(encoding="utf-8"))
    args = mcp_cfg["mcpServers"]["folio"]["args"]
    assert "--project" in args
    assert "--directory" not in args


# ---------------------------------------------------------------------------
# 2. Guardrails & Cleaning: Duplicate MERGE, Offset Rebasing, Duplicate Headers
# ---------------------------------------------------------------------------


def test_clean_patches_reject_dup_merge_rebase_offsets_and_handle_dup_headers(
    tmp_path: Path,
) -> None:
    n1 = IRNode(
        node_id="n1",
        book_id="bk",
        chapter_idx=1,
        chapter_id="ch001",
        seq=1,
        text="Alpha",
        rich_data={
            "footnote_refs": [
                FootnoteRef(ref_id="r1", target_id="fn1", label="1", offset=5).model_dump()
            ],
            "spans": [InlineSpan(start=0, end=5, tag="em").model_dump()],
        },
    )
    n2 = IRNode(
        node_id="n2",
        book_id="bk",
        chapter_idx=1,
        chapter_id="ch001",
        seq=2,
        text="Beta",
        rich_data={
            "footnote_refs": [
                FootnoteRef(ref_id="r2", target_id="fn2", label="2", offset=4).model_dump()
            ],
            "spans": [InlineSpan(start=0, end=4, tag="strong").model_dump()],
        },
    )

    # Duplicate node_id in MERGE must raise
    with pytest.raises(ValueError, match="duplicate"):
        apply_clean_patches([n1, n2], [CleanPatch(op="MERGE", node_ids=["n1", "n1"])])

    # MERGE rebases second node's footnote_refs & spans; repeated SPLIT creates unique IDs
    merged, _ = apply_clean_patches([n1, n2], [CleanPatch(op="MERGE", node_ids=["n1", "n2"])])
    assert len(merged) == 1
    assert merged[0].text == "Alpha\nBeta"
    refs = merged[0].footnote_refs()
    assert [(r.label, r.offset) for r in refs] == [("1", 5), ("2", 10)]

    split_twice, _ = apply_clean_patches(
        merged,
        [
            CleanPatch(op="SPLIT", node_ids=["n1"], split_at=5),
            CleanPatch(op="SPLIT", node_ids=["n1"], split_at=2),
        ],
    )
    ids = [n.node_id for n in split_twice]
    assert len(ids) == len(set(ids)) == 3
    # Footnote #2 moved into the right-hand split node with rebased offset
    tail_refs = split_twice[-1].footnote_refs()
    assert len(tail_refs) == 1 and tail_refs[0].label == "2"

    # Zero-tampering diff with duplicate running headers passes with dropped_indices,
    # while unanchored substring tampering is rejected
    before = ["Header", "Body text", "Header"]
    after = ["Body text"]
    ok_rep = validate_zero_tampering_diff(before, after, dropped_indices=[0, 2])
    assert ok_rep.ok
    tampered_rep = validate_zero_tampering_diff(
        ["HelloWorld"], ["HeWorld"], dropped_noise=["llo"]
    )
    assert not tampered_rep.ok

    # False-positive seam with patches=[] and reviewed_node_ids marks nodes cleaned
    db_path = tmp_path / "clean_fp.sqlite"
    with BookDB(db_path) as db:
        db.upsert_book(
            BookRecord(
                book_id="bk_fp",
                slug="fp",
                title="FP",
                source_path="fp.pdf",
                source_format="pdf_scan",
            )
        )
        db.upsert_ir_nodes(
            [
                IRNode(
                    node_id="a1",
                    book_id="bk_fp",
                    chapter_idx=1,
                    chapter_id="ch001",
                    seq=1,
                    text="Page one end",
                    rich_data={"page_num": 1},
                    status="ingested",
                ),
                IRNode(
                    node_id="a2",
                    book_id="bk_fp",
                    chapter_idx=1,
                    chapter_id="ch001",
                    seq=2,
                    text="Page two start.",
                    rich_data={"page_num": 2},
                    status="ingested",
                ),
            ]
        )
        commit_batch(
            db,
            "bk_fp",
            "clean_patch",
            {"patches": [], "reviewed_node_ids": ["a1", "a2"]},
            model_used="flash",
            effort_used="low",
        )
        assert all(n.status == "cleaned" for n in db.list_ir_nodes("bk_fp"))


# ---------------------------------------------------------------------------
# 3. EPUB Ingest & Emit: Offsets, Translated Footnotes, XML Control Chars, CSS
# ---------------------------------------------------------------------------


def test_epub_ingest_exact_offsets_and_emit_hardening(tmp_path: Path) -> None:
    # Build an EPUB with pretty-printed multiline XHTML + root ./ch1.xhtml href
    src_epub = tmp_path / "multiline.epub"
    with zipfile.ZipFile(src_epub, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?><container version="1.0" '
            'xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="content.opf" '
            'media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        zf.writestr(
            "content.opf",
            '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0" '
            'unique-identifier="id"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            '<dc:identifier id="id">urn:uuid:adv-1</dc:identifier>'
            '<dc:title>Adv Test</dc:title><dc:language>en</dc:language></metadata>'
            '<manifest><item id="c1" href="./ch1.xhtml" media-type="application/xhtml+xml"/>'
            '</manifest><spine><itemref idref="c1"/></spine></package>',
        )
        zf.writestr(
            "ch1.xhtml",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Ch1</title></head><body>'
            "<h1>Chapter One</h1>"
            "<p>\n    Policy\n    <em>in</em>\n    Verona<sup><a href='#fn1'>1</a></sup>.\n</p>"
            "<aside id='fn1'><p>Footnote body text.</p></aside>"
            "</body></html>",
        )

    db_path = tmp_path / "adv.sqlite"
    with BookDB(db_path) as db:
        res = ingest_epub(src_epub, db, book_slug="adv")
        nodes = db.list_ir_nodes(res.book.book_id)
        para = next(n for n in nodes if n.node_type == "paragraph")
        assert para.text == "Policy in Verona."
        assert para.footnote_refs()[0].offset == len("Policy in Verona")
        spans = para.rich_data.get("spans", [])
        assert spans[0]["start"] == para.text.index("in")
        assert spans[0]["end"] == para.text.index("in") + 2

        # Add translated text with explicit [[FN:1]] placeholder AND XML control char \x0c
        para.translated_text = "维罗纳的政策[[FN:1]]与\x0c秩序。"
        db.upsert_ir_nodes([para])

        # Add colliding entity IDs (ent.1 vs ent_1) and short Latin entity "Po"
        db.upsert_entities(
            [
                EntityRecord(
                    entity_id="ent.1",
                    book_id=res.book.book_id,
                    canonical_name="波河",
                    source_name="Po",
                    summary="River in Italy",
                    locked=True,
                ),
                EntityRecord(
                    entity_id="ent_1",
                    book_id=res.book.book_id,
                    canonical_name="维罗纳",
                    source_name="Verona",
                    summary="Historic northern Italian city",
                    locked=True,
                ),
            ]
        )

        # Emit with X-Ray on and include_xray_index=False -> 0 broken links
        base_cfg = resolve_config(
            workspace=tmp_path,
            global_config_path=tmp_path / "missing.toml",
            overrides=["xray=true"],
        )
        out_no_idx = tmp_path / "no_idx.epub"
        emit_res = compile_epub3(
            db,
            res.book.book_id,
            out_no_idx,
            config=base_cfg.model_copy(update={"emit": EmitConfig(include_xray_index=False)}),
        )
        assert emit_res.validation.ok, [i.model_dump() for i in emit_res.validation.issues]

        with zipfile.ZipFile(out_no_idx) as zf:
            ch_xhtml = zf.read("OEBPS/xhtml/ch_001.xhtml").decode("utf-8")
            assert "\x0c" not in ch_xhtml
            assert "[[FN:1]]" not in ch_xhtml
            # Inline dashed-border X-Ray wraps "维罗纳" directly (no standalone trailing button)
            assert re.search(r'<a[^>]+class="xray-btn"[^>]*>维罗纳</a>的政策', ch_xhtml)
            # Footnote capsule placed right where [[FN:1]] was (between 的政策 and 与秩序。)
            assert re.search(r'的政策<a[^>]+class="fn-btn"[^>]*>1</a>与秩序。', ch_xhtml)

        # Emit English source with include_xray_index=True -> "Po" must NOT match inside "Policy"
        para.translated_text = None
        db.upsert_ir_nodes([para])
        out_en = tmp_path / "en_xray.epub"
        emit_en = compile_epub3(
            db,
            res.book.book_id,
            out_en,
            config=base_cfg.model_copy(update={"emit": EmitConfig(include_xray_index=True)}),
        )
        assert emit_en.validation.ok, [i.model_dump() for i in emit_en.validation.issues]
        with zipfile.ZipFile(out_en) as zf:
            ch_en = zf.read("OEBPS/xhtml/ch_001.xhtml").decode("utf-8")
            assert ">Po</a>" not in ch_en  # No mid-word wrap inside "Policy"
            assert re.search(r'<a[^>]+class="xray-btn"[^>]*>Verona</a>', ch_en)

    # CSS validator catches hardcoded color on second rule for pill selectors
    issues = []
    _validate_css(
        "base.css",
        ".fn-btn { color: currentColor; }\n.fn-btn { background: #ffffff; }",
        issues,
    )
    assert any(i.code == "CSS_HARDCODED_COLOR" for i in issues)


# ---------------------------------------------------------------------------
# 4. Translation, LLM Router, Disambiguation & Wikidata
# ---------------------------------------------------------------------------


def test_translation_anchors_bypass_protection_and_fail_fast(tmp_path: Path) -> None:
    # Duplicate anchor detection & full-width colon support
    parsed_dup = parse_anchored_translations("[P0001] 第一次\n[P0001] 第二次")
    assert any(k.startswith("__duplicate_anchor__:") for k in parsed_dup)

    parsed_fw = parse_anchored_translations("```text\n[P0001]：全角冒号译文\n```   ")
    assert parsed_fw == {"P0001": "全角冒号译文"}

    # Word-boundary & case-insensitive entity matching
    ent_han = EntityRecord(
        entity_id="e_han", book_id="b", canonical_name="汉", source_name="Han", locked=True
    )
    assert entity_matches_text(ent_han, "On the other hand, nothing happened.") is None
    assert entity_matches_text(ent_han, "The HAN dynasty flourished.") is not None

    db_path = tmp_path / "tr_adv.sqlite"
    with BookDB(db_path) as db:
        db.upsert_book(
            BookRecord(
                book_id="bk_t",
                slug="tr",
                title="TR",
                source_path="t.epub",
                source_format="epub",
            )
        )
        db.upsert_ir_nodes(
            [
                IRNode(
                    node_id="ch001_n0001",
                    book_id="bk_t",
                    chapter_idx=1,
                    chapter_id="ch001",
                    seq=1,
                    text="Sentence one.",
                    translated_text="旧译文。",
                    status="translated",
                    model_used="prev-model",
                    effort_used="low",
                ),
                IRNode(
                    node_id="ch001_n0002",
                    book_id="bk_t",
                    chapter_idx=1,
                    chapter_id="ch001",
                    seq=2,
                    text="Sentence two.",
                    translated_text="旧译文二。",
                    status="translated",
                    model_used="prev-model",
                    effort_used="low",
                ),
            ]
        )

        # commit_batch("translate") must reject missing expected_node_ids and None translations
        with pytest.raises(ValueError, match="expected_node_ids"):
            commit_batch(db, "bk_t", "translate", {"translations": {"ch001_n0001": "只提交一段"}})
        with pytest.raises(ValueError, match="must be a string"):
            commit_batch(
                db,
                "bk_t",
                "translate",
                {
                    "expected_node_ids": ["ch001_n0001"],
                    "translations": {"ch001_n0001": None},
                },
            )

        # entity_extract stable IDs and locked entity protection
        db.upsert_entities(
            [
                EntityRecord(
                    entity_id="ent_lock",
                    book_id="bk_t",
                    canonical_name="锁定译名",
                    source_name="Locked Person",
                    locked=True,
                )
            ]
        )
        commit_batch(
            db,
            "bk_t",
            "entity_extract",
            {
                "entities": [
                    {
                        "entity_id": "ent_lock",
                        "canonical_name": "试图篡改",
                        "source_name": "Locked Person",
                    }
                ]
            },
        )
        ent_after = next(e for e in db.list_entities("bk_t") if e.entity_id == "ent_lock")
        assert ent_after.canonical_name == "锁定译名"

        # HTTP 401 fail-fast (no halving storm) + preserves prior provenance on failed rerun
        calls = {"n": 0}

        def auth_fail_handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return httpx.Response(401, json={"error": "invalid api key"})

        cfg = resolve_config(
            workspace=tmp_path, global_config_path=tmp_path / "missing.toml"
        ).model_copy(update={"llm": LLMConfig(provider="openai", openai_api_key_env="DUMMY_K")})
        router = LLMRouter(
            cfg.llm,
            transport=httpx.MockTransport(auth_fail_handler),
            api_key="bad-key",
        )
        res = run_translation(
            db, "bk_t", config=cfg, router=router, chapter=1
        )
        assert calls["n"] == 1  # Fail-fast: did NOT split and retry on 401
        assert res.retry_splits == 0
        assert res.failed_nodes == 2
        reloaded = db.list_ir_nodes("bk_t")
        assert all(n.model_used == "prev-model" and n.effort_used == "low" for n in reloaded)


def test_llm_router_provider_priority_and_error_guards() -> None:
    seen_urls: list[str] = []

    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(200, text="<html>Bad Gateway</html>")

    router = LLMRouter(
        LLMConfig(provider="openai", openai_base_url="https://proxy.example/v1"),
        transport=httpx.MockTransport(bad_json_handler),
        api_key="k",
    )
    # Explicit provider="openai" must NOT get hijacked by slash-prefix "google/..."
    with pytest.raises(LLMRouterError, match="HTTP/JSON"):
        router.complete(
            model="google/gemini-2.5-flash",
            effort="low",
            messages=[LLMMessage(role="user", content="hi")],
        )
    assert seen_urls[0].endswith("/chat/completions")

    # Empty model rejected
    with pytest.raises(LLMRouterError, match="empty"):
        router.complete(model="   ", effort="low", messages=[LLMMessage(role="user", content="hi")])

    # Google thought-only empty response raises LLMRouterError
    def thought_only_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "SAFETY",
                        "content": {"parts": [{"text": "internal thought", "thought": True}]},
                    }
                ]
            },
        )

    g_router = LLMRouter(
        LLMConfig(provider="google_genai"),
        transport=httpx.MockTransport(thought_only_handler),
        api_key="k",
    )
    with pytest.raises(LLMRouterError, match="empty"):
        g_router.complete(
            model="gemini-2.5-pro",
            effort="high",
            messages=[LLMMessage(role="user", content="hi")],
        )


def test_disambiguation_surnames_yaml_and_wikidata_direct_qid(tmp_path: Path) -> None:
    # 1. 理查德·费曼 vs 托马斯·曼 must NOT collide; 司马相如/司马迁 cluster under 司马;
    #    Charles II / Philip II must NOT cluster under "ii"
    entities = [
        EntityRecord(
            entity_id="e1",
            book_id="b",
            canonical_name="理查德·费曼",
            source_name="Richard Feynman",
        ),
        EntityRecord(
            entity_id="e2",
            book_id="b",
            canonical_name="托马斯·曼",
            source_name="Thomas Mann",
        ),
        EntityRecord(
            entity_id="e3",
            book_id="b",
            canonical_name="司马相如",
            source_name="Sima Xiangru",
        ),
        EntityRecord(
            entity_id="e4",
            book_id="b",
            canonical_name="司马迁",
            source_name="Sima Qian",
        ),
        EntityRecord(
            entity_id="e5",
            book_id="b",
            canonical_name="查理二世",
            source_name="Charles II",
        ),
        EntityRecord(
            entity_id="e6",
            book_id="b",
            canonical_name="腓力二世",
            source_name="Philip II",
        ),
    ]
    _, conflicts = cluster_and_flag_conflicts(entities)
    group_member_sets = [set(ids) for ids in conflicts.values()]
    assert {"e1", "e2"} not in group_member_sets
    assert {"e5", "e6"} not in group_member_sets
    assert {"e3", "e4"} in group_member_sets

    # 2. YAML validation: reject null canonical_name; parse "false" as False; wrap scalar alias
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        yaml.safe_dump({"entities": [{"entity_id": "x1", "canonical_name": None}]}),
        encoding="utf-8",
    )
    db_path = tmp_path / "yaml_adv.sqlite"
    with BookDB(db_path) as db:
        db.upsert_book(
            BookRecord(book_id="b", slug="s", title="T", source_path="s.epub", source_format="epub")
        )
        with pytest.raises(ValueError, match="canonical_name"):
            import_entities_yaml(db, "b", bad_yaml)

        good_yaml = tmp_path / "good.yaml"
        good_yaml.write_text(
            yaml.safe_dump(
                {
                    "entities": [
                        {
                            "entity_id": "x1",
                            "canonical_name": "墨索里尼",
                            "aliases": "老墨",
                            "locked": "false",
                        }
                    ]
                },
                allow_unicode=True,
            ),
            encoding="utf-8",
        )
        imported = import_entities_yaml(db, "b", good_yaml, lock_on_import=False)
        assert imported[0].aliases == ["老墨"]
        assert imported[0].locked is False

    # 3. Wikidata: direct QID bypasses wbsearchentities + zh-Hans uses zh.wikipedia.org
    #    + deprecated / low-precision year claims skipped
    claims = {
        "P569": [
            {
                "rank": "deprecated",
                "mainsnak": {
                    "datavalue": {"value": {"time": "+1800-01-01T00:00:00Z", "precision": 11}}
                },
            },
            {
                "rank": "normal",
                "mainsnak": {
                    "datavalue": {"value": {"time": "+1899-01-01T00:00:00Z", "precision": 7}}
                },
            },
            {
                "rank": "preferred",
                "mainsnak": {
                    "datavalue": {"value": {"time": "+1883-07-29T00:00:00Z", "precision": 11}}
                },
            },
        ]
    }
    assert _parse_wikidata_year(claims, "P569") == 1883

    seen_actions: list[str] = []
    seen_hosts: list[str] = []

    async def wd_handler(request: httpx.Request) -> httpx.Response:
        seen_hosts.append(request.url.host)
        action = request.url.params.get("action", "")
        if action:
            seen_actions.append(action)
        if action == "wbgetentities":
            return httpx.Response(
                200,
                json={
                    "entities": {
                        "Q23559": {
                            "labels": {"en": {"value": "Benito Mussolini"}},
                            "sitelinks": {"zhwiki": {"title": "贝尼托·墨索里尼"}},
                            "claims": claims,
                        }
                    }
                },
            )
        return httpx.Response(200, json={"extract": "意大利政治人物。"})

    async def _do_lookup():
        async with WikidataClient(
            cache_path=tmp_path / "wd.sqlite",
            transport=httpx.MockTransport(wd_handler),
        ) as client:
            return await client.lookup("Q23559", source_lang="en", target_lang="zh-Hans")

    entry = asyncio.run(_do_lookup())
    assert entry is not None
    assert entry.canonical_name == "贝尼托·墨索里尼"
    assert "wbsearchentities" not in seen_actions
    assert "zh.wikipedia.org" in seen_hosts


# ---------------------------------------------------------------------------
# 5. Digital PDF, Scan PDF & OCR Geometry / License Guards
# ---------------------------------------------------------------------------


def test_ocr_furigana_dense_majority_and_aligned_narrow_body_glyph() -> None:
    # 2 wide body boxes (width=40) + 3 narrow furigana boxes (width=12) + 1 narrow body punctuation
    # aligned directly in col 1 (x_center=320)
    boxes = [
        RawOCRBox(bbox=(300, 20, 340, 120), text="第一行", confidence=0.95),
        RawOCRBox(bbox=(314, 130, 326, 150), text="。", confidence=0.92),  # aligned narrow body!
        RawOCRBox(bbox=(342, 25, 354, 65), text="るび1", confidence=0.88),
        RawOCRBox(bbox=(342, 70, 354, 110), text="るび2", confidence=0.88),
        RawOCRBox(bbox=(200, 20, 240, 120), text="第二行", confidence=0.95),
        RawOCRBox(bbox=(242, 25, 254, 110), text="るび3", confidence=0.88),
    ]
    res = postprocess_vertical_ocr_boxes(boxes, furigana_width_ratio=0.55)
    assert [b.text for b in res.ordered_boxes] == ["第一行", "。", "第二行"]
    assert len(res.stripped_furigana) == 3


def test_ocr_weight_policy_checks_resolved_path(tmp_path: Path) -> None:
    # Path traversal segment resolving into forbidden models/lite must be rejected
    sneaky = tmp_path / "models" / "lite" / "sub" / ".."
    spec = PPOCRv6WeightsSpec(
        weights_dir=sneaky,
        det_path=sneaky / "det.onnx",
        rec_path=sneaky / "rec.onnx",
        cls_path=sneaky / "cls.onnx",
        keys_path=sneaky / "keys.txt",
    )
    with pytest.raises(OCRWeightPolicyError):
        validate_ocr_weights_config(spec)


def test_scan_pdf_content_boxes_empty_lower_tier_monotonic_seq_and_partial_rerun(
    tmp_path: Path,
) -> None:
    # 1. Empty lower half must NOT trigger false two-tier split
    half_blank = np.full((600, 400), 252, dtype=np.uint8)
    for y in range(40, 220, 18):
        half_blank[y : y + 8, 40:360] = 35
    tiers, split_y = split_two_tier_by_white_band(half_blank)
    assert split_y is None and len(tiers) == 1

    # 2. preprocess_scan_page must honor explicit content_boxes
    canvas = np.full((400, 600), 250, dtype=np.uint8)
    segs = preprocess_scan_page(
        canvas,
        crop_spec=CropSpec(
            content_boxes=[
                CropBox(x0=0.0, y0=0.0, x1=0.5, y1=1.0),
                CropBox(x0=0.5, y0=0.0, x1=1.0, y1=1.0),
            ]
        ),
    )
    assert len(segs) == 2
    assert segs[0].shape == (400, 300) and segs[1].shape == (400, 300)

    # 3. Double-spread multi-segment page emits strictly monotonic (page_num, seq) in ocr_blocks
    #    AND partial page_indices=[1] rerun preserves page 1 nodes
    pages = [Image.new("RGB", (800, 500), color=(248, 248, 248)) for _ in range(2)]
    pdf_path = _build_image_only_pdf(tmp_path / "spread2.pdf", pages)
    db_path = tmp_path / "scan_adv.sqlite"
    call_counter = {"i": 0}

    def spread_ocr(_: np.ndarray) -> list[RawOCRBox]:
        call_counter["i"] += 1
        return [
            RawOCRBox(bbox=(100, 30, 140, 140), text=f"段落A_{call_counter['i']}", confidence=0.95),
            RawOCRBox(bbox=(40, 30, 80, 140), text=f"段落B_{call_counter['i']}", confidence=0.95),
        ]

    engine = RapidOCRLiteEngine(
        config=OCRConfig(dpi=72, weights_dir=str(tmp_path / "w" / "ppocrv6_medium")),
        backend=spread_ocr,
    )
    spec = CropSpec(
        split_spread=True,
        gutter_x_ratio=0.5,
        vertical_text=True,
        header_cut_ratio=0.0,
        footer_cut_ratio=0.0,
    )
    with BookDB(db_path) as db:
        full_res = ingest_scan_pdf(pdf_path, db, ocr_engine=engine, crop_spec=spec, book_slug="sp2")
        blocks_p1 = [b for b in db.list_ocr_blocks(full_res.book.book_id) if b.page_num == 1]
        assert [b.seq for b in blocks_p1] == [1, 2, 3, 4]  # Monotonic across 2 segments!

        p1_texts_before = [
            n.text
            for n in db.list_ir_nodes(full_res.book.book_id)
            if n.rich_data.get("page_num") == 1
        ]
        # Partial rerun on page index 1 (page_num=2) only
        ingest_scan_pdf(
            pdf_path,
            db,
            ocr_engine=engine,
            crop_spec=spec,
            book_slug="sp2",
            page_indices=[1],
        )
        p1_texts_after = [
            n.text
            for n in db.list_ir_nodes(full_res.book.book_id)
            if n.rich_data.get("page_num") == 1
        ]
        assert p1_texts_after == p1_texts_before
        assert len(db.list_ir_nodes(full_res.book.book_id)) == 8


def test_digital_pdf_superscript_space_non_footnote_numbers_and_restarting_defs(
    tmp_path: Path,
) -> None:
    # Page 1: "Rome¹ was" keeps space after superscript; "18 century ..." is not a footnote;
    #         restarting footnote def "1. First page note."
    p1 = "\n".join(
        [
            _text_op(72, 700, 16, "Chapter 1"),
            _text_op(72, 650, 11, "Rome"),
            _text_op(104, 655, 7, "1"),
            _text_op(113, 650, 11, "was rebuilt in the late modern era."),
            _text_op(
                72,
                625,
                11,
                "Historians documented extensive urban transformations across the peninsula.",
            ),
            _text_op(
                72,
                600,
                11,
                "Civic monuments and avenues reflected shifting political ambitions over decades.",
            ),
            _text_op(72, 200, 9, "18 century architecture remained visible everywhere."),
            _text_op(72, 130, 9, "1. First page archival footnote."),
        ]
    )
    # Page 2: restarting footnote "1" in the same chapter (must NOT overwrite page 1's fndef PK!)
    p2 = "\n".join(
        [
            _text_op(72, 680, 11, "Another paragraph citing a restarting footnote."),
            _text_op(320, 685, 7, "1"),
            _text_op(72, 130, 9, "1. Second page archival footnote."),
        ]
    )
    pdf_path = _build_minimal_digital_pdf(tmp_path / "dig_adv.pdf", [p1, p2])

    import pdfplumber

    with pdfplumber.open(pdf_path) as pdf:
        # max_sample_pages=1 must not ZeroDivisionError
        q = assess_pdf_text_quality(pdf, max_sample_pages=1)
        assert q.sampled_pages == 1

    with BookDB(tmp_path / "dig_adv.sqlite") as db:
        res = ingest_digital_pdf(pdf_path, db, book_slug="dig_adv")
        assert res.status == "ingested"
        nodes = db.list_ir_nodes(res.book.book_id)  # type: ignore[union-attr]
        body_texts = [n.text for n in nodes if n.node_type == "paragraph"]
        assert any("Rome was rebuilt" in t for t in body_texts)
        assert any(t.startswith("18 century architecture") for t in body_texts)
        fn_defs = [n for n in nodes if n.node_type == "footnote_def"]
        assert len(fn_defs) == 2
        assert len({n.node_id for n in fn_defs}) == 2


def test_gemini4_dropdown_dual_theme_capsule_and_common_entity_filtering() -> None:
    from folio.xray.notability import is_common_knowledge_entity

    # 1. Unified Folio UI: 3 clean tabs (OCR hidden for model self-check, no inline-toc checkbox)
    wb_html = (PLUGIN_ROOT / "ui" / "workbench.html").read_text(encoding="utf-8")
    assert "<h2>Folio</h2>" in wb_html
    assert "工作台" not in wb_html
    assert "核对台" not in wb_html
    assert 'list="folio-model-list"' in wb_html
    assert "data-slot-model=" in wb_html
    assert "width: fit-content;" in wb_html
    assert "扫描版面分析" in wb_html
    assert "正文翻译" in wb_html
    assert "常见人物过滤阈值（维基百科语言数）" in wb_html
    assert "X-Ray（人物与专名注释）" in wb_html
    assert 'id="panel-ocr"' not in wb_html
    assert 'id="emit-inline-toc"' not in wb_html
    assert "gemini-4-neon" in wb_html
    assert "gemini-4-helium" in wb_html
    assert "gemini-2.5-" not in wb_html
    assert (
        "color: #ffffff; background-color: #111111; border: 1.5px solid #ffffff;"
        in wb_html
    )

    # 2. CSS validator accepts dual-theme white-border/black-bg/white-text .fn-btn
    ok_issues = []
    _validate_css(
        "base.css",
        "a.fn-btn { color: #ffffff; background-color: #111111; border: 1.5px solid #ffffff; }\n"
        "a.xray-btn { color: inherit; background-color: transparent; "
        "border: 1px dashed currentColor; }",
        ok_issues,
    )
    assert ok_issues == []

    bad_xray_issues = []
    _validate_css("base.css", "a.xray-btn { color: #000000; }", bad_xray_issues)
    assert any(i.code == "CSS_HARDCODED_COLOR" for i in bad_xray_issues)

    # 3. Common-knowledge filter skips Mussolini & title subject, keeps obscure brother/figures
    benito = EntityRecord(
        entity_id="e_benito",
        book_id="b",
        canonical_name="贝尼托·墨索里尼",
        source_name="Benito Mussolini",
        wikidata_qid="Q23559",
        sitelinks_count=165,
    )
    arnaldo = EntityRecord(
        entity_id="e_arnaldo",
        book_id="b",
        canonical_name="阿纳尔多·墨索里尼",
        source_name="Arnaldo Mussolini",
        wikidata_qid="Q690624",
        sitelinks_count=18,
    )
    matteotti = EntityRecord(
        entity_id="e_matt",
        book_id="b",
        canonical_name="贾科莫·马泰奥蒂",
        source_name="Giacomo Matteotti",
        sitelinks_count=42,
    )
    title_subject = EntityRecord(
        entity_id="e_title",
        book_id="b",
        canonical_name="加富尔",
        source_name="Cavour",
        sitelinks_count=55,
    )
    assert is_common_knowledge_entity(benito, book_title="领袖崇拜：墨索里尼与意大利人") is True
    assert is_common_knowledge_entity(arnaldo, book_title="领袖崇拜：墨索里尼与意大利人") is False
    assert is_common_knowledge_entity(matteotti, book_title="领袖崇拜：墨索里尼与意大利人") is False
    assert is_common_knowledge_entity(title_subject, book_title="加富尔传") is True

