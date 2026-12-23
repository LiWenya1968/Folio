"""End-to-end Milestone 1 acceptance tests (synthetic EPUB + optional real-world repair EPUB)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
from lxml import etree
from typer.testing import CliRunner

from folio.cli import app
from folio.core.config import resolve_config
from folio.core.db import BookDB
from folio.core.validators import EPUB_TYPE_ATTR, XHTML_NS, validate_epub
from folio.emit.epub3 import compile_epub3
from folio.ingest.epub_in import ingest_epub
from folio.xray import (
    WikidataClient,
    commit_batch,
    export_entities_yaml,
    fetch_batch,
    import_entities_yaml,
)
from folio.xray.wikidata import enrich_book_entities
from tests.fixtures.make_synthetic_epub import build_synthetic_epub
from tests.test_xray import _mock_wikidata_transport


@pytest.mark.asyncio
async def test_e2e_synthetic_epub_pipeline(tmp_path: Path) -> None:
    """Full MVP loop: ingest -> xray (mock Wikidata & LLM batches) -> emit -> validators."""
    fixture_epub = build_synthetic_epub(tmp_path / "synthetic_sample.epub")
    db_path = tmp_path / ".book_build" / "synthetic" / "book.sqlite"
    assets_dir = tmp_path / ".book_build" / "synthetic" / "assets"

    with BookDB(db_path) as db:
        # 1. Ingest EPUB -> verify dead TOC stripped & chapter titles extracted
        ing = ingest_epub(fixture_epub, db, book_slug="synthetic", assets_dir=assets_dir)
        assert ing.chapters == 6
        assert ing.footnotes == 3
        assert "OEBPS/00_dead_toc.xhtml" in ing.stripped_files
        assert len(ing.dead_toc_entries) == 6
        assert any("罗马进军" in t for t in ing.dead_toc_entries)

        book_id = ing.book.book_id

        # 2. Fetch entity_extract batch & commit mock LLM entity extraction
        extract_batch = fetch_batch(db, book_id, "entity_extract", batch_size=50)
        assert len(extract_batch["items"]) >= 6

        # Locate specific node IDs for distinct contexts of the two Mussolini brothers
        ch1_p1 = next(
            it["node_id"]
            for it in extract_batch["items"]
            if "贝尼托·墨索里尼领导法西斯党" in it["text"]
        )
        ch2_p1 = next(
            it["node_id"]
            for it in extract_batch["items"]
            if "阿纳尔多·墨索里尼接过了总编辑" in it["text"]
        )
        ch2_p2 = next(
            it["node_id"] for it in extract_batch["items"] if "墨索里尼在编辑部审阅" in it["text"]
        )

        extract_res = commit_batch(
            db,
            book_id,
            "entity_extract",
            {
                "entities": [
                    {
                        "entity_id": "ent_benito",
                        "canonical_name": "贝尼托·墨索里尼",
                        "source_name": "Benito Mussolini",
                        "aliases": ["墨索里尼"],
                        "entity_type": "person",
                        "occurrences": [
                            {"node_id": ch1_p1, "chapter_idx": 1, "surface": "贝尼托·墨索里尼"}
                        ],
                    },
                    {
                        "entity_id": "ent_arnaldo",
                        "canonical_name": "阿纳尔多·墨索里尼",
                        "source_name": "Arnaldo Mussolini",
                        "aliases": ["墨索里尼"],
                        "entity_type": "person",
                        "occurrences": [
                            {"node_id": ch2_p1, "chapter_idx": 2, "surface": "阿纳尔多·墨索里尼"},
                            {"node_id": ch2_p2, "chapter_idx": 2, "surface": "墨索里尼"},
                        ],
                    },
                    {
                        "entity_id": "ent_garibaldi",
                        "canonical_name": "朱塞佩·加里波第",
                        "source_name": "Giuseppe Garibaldi",
                        "entity_type": "person",
                        "summary": "意大利统一运动军事领袖与民族英雄。",
                        "lifespan": "1807–1882",
                    },
                ]
            },
            model_used="gemini-2.5-flash",
            effort_used="medium",
        )
        assert "surname:墨索里尼" in extract_res["conflict_groups"]

        # 3. Fetch entity_arbiter batch -> verify both same-surname figures flagged
        arb_batch = fetch_batch(db, book_id, "entity_arbiter")
        assert arb_batch["slot"] == "entity_arbiter"
        assert len(arb_batch["items"]) == 1
        assert arb_batch["items"][0]["conflict_group"] == "surname:墨索里尼"

        # Commit mock high-tier arbiter resolution
        arb_res = commit_batch(
            db,
            book_id,
            "entity_arbiter",
            {
                "resolutions": [
                    {
                        "entity_id": "ent_benito",
                        "disambiguation_note": "意大利法西斯政权领袖（政治语境）。",
                    },
                    {
                        "entity_id": "ent_arnaldo",
                        "disambiguation_note": "贝尼托之弟，《意大利人民报》总编辑（报业语境）。",
                    },
                ]
            },
            model_used="gemini-2.5-pro",
            effort_used="high",
        )
        assert arb_res["resolved_entities"] == 2

        # 4. Enrich with mock Wikidata + SQLite cache
        calls: dict[str, int] = {}
        async with WikidataClient(
            cache_path=tmp_path / "wd_cache.sqlite",
            transport=_mock_wikidata_transport(calls),
        ) as wd:
            enriched = await enrich_book_entities(db, book_id, wd)
        by_id = {e.entity_id: e for e in enriched}
        assert by_id["ent_benito"].wikidata_qid == "Q23559"
        assert by_id["ent_benito"].lifespan == "1883–1945"
        assert by_id["ent_arnaldo"].wikidata_qid == "Q690624"
        assert by_id["ent_arnaldo"].lifespan == "1885–1931"

        # 5. Export & re-import entities.yaml to lock canonical names
        yaml_path = export_entities_yaml(db, book_id, tmp_path / "entities.yaml")
        locked = import_entities_yaml(db, book_id, yaml_path, lock_on_import=True)
        assert all(e.locked for e in locked)

        # 6. Compile EPUB 3: default has X-Ray OFF, explicit `xray=true` enables popups & index
        cfg_default = resolve_config(
            workspace=tmp_path,
            global_config_path=tmp_path / "no_global.toml",
        )
        assert cfg_default.xray.enabled is False
        out_clean = tmp_path / "out_clean_default.epub"
        res_clean = compile_epub3(db, book_id, out_clean, config=cfg_default, assets_dir=assets_dir)
        assert res_clean.validation is not None and res_clean.validation.ok
        assert res_clean.xray_enabled is False
        assert res_clean.xray_pills_injected == 0
        assert res_clean.xray_index_entries == 0

        cfg = resolve_config(
            workspace=tmp_path,
            global_config_path=tmp_path / "no_global.toml",
            overrides=["xray=true"],
        )
        out_epub = tmp_path / "out_default.epub"
        res = compile_epub3(db, book_id, out_epub, config=cfg, assets_dir=assets_dir)
        assert res.validation is not None
        assert res.validation.ok, res.validation.issues
        assert res.xray_enabled is True
        assert res.chapters_written == 6
        assert res.footnotes_written == 3
        # Benito Mussolini (Q23559) is a household-name figure -> auto-skipped from X-Ray!
        # Arnaldo Mussolini (Q690624) & Garibaldi remain eligible -> 2 X-Ray entries.
        assert res.xray_index_entries == 2

        # Verify inline dashed-box X-Ray wrapping on first occurrence ONLY & common-entity skip
        with zipfile.ZipFile(out_epub, "r") as zf:

            def _chapter_xrays(member: str) -> list[tuple[str, str]]:
                doc = etree.fromstring(zf.read(member))
                return [
                    (el.get("id", ""), (el.text or "").strip())
                    for el in doc.iter(f"{{{XHTML_NS}}}a")
                    if "xray-btn" in (el.get("class") or "").split()
                ]

            ch1_xrays = _chapter_xrays("OEBPS/xhtml/ch_001.xhtml")
            ch2_xrays = _chapter_xrays("OEBPS/xhtml/ch_002.xhtml")
            ch3_xrays = _chapter_xrays("OEBPS/xhtml/ch_003.xhtml")
            ch4_xrays = _chapter_xrays("OEBPS/xhtml/ch_004.xhtml")
            ch5_xrays = _chapter_xrays("OEBPS/xhtml/ch_005.xhtml")

            # Household-name Benito Mussolini is NEVER given an X-Ray popup
            assert not any("ent_benito" in eid for eid, _ in ch1_xrays + ch2_xrays + ch5_xrays)
            # Lesser-known entities are wrapped directly by name (NOT a standalone "释" button)
            assert any("ent_garibaldi" in eid and "加里波第" in txt for eid, txt in ch1_xrays)
            assert any(
                "ent_arnaldo" in eid and "阿纳尔多·墨索里尼" in txt for eid, txt in ch2_xrays
            )
            assert not any(txt == "释" for _, txt in ch1_xrays + ch2_xrays)
            assert ch3_xrays == [] and ch4_xrays == [] and ch5_xrays == []

            # Verify touch-friendly white-border/black-bg/white-text footnote capsule CSS
            css_text = zf.read("OEBPS/styles/base.css").decode("utf-8")
            assert "color: #ffffff" in css_text
            assert "background-color: #111111" in css_text
            assert "border: 1.5px solid #ffffff" in css_text

            # Verify touch-friendly footnote pills replaced traditional <sup>
            ch1_doc = etree.fromstring(zf.read("OEBPS/xhtml/ch_001.xhtml"))
            assert len(list(ch1_doc.iter(f"{{{XHTML_NS}}}sup"))) == 0
            assert len(list(ch1_doc.iter(f"{{{XHTML_NS}}}button"))) == 0
            fn_btns = [
                el
                for el in ch1_doc.iter(f"{{{XHTML_NS}}}a")
                if "fn-btn" in (el.get("class") or "").split()
            ]
            assert len(fn_btns) == 2
            for btn in fn_btns:
                assert btn.get(EPUB_TYPE_ATTR) == "noteref"
                assert btn.get("role") == "doc-noteref"

            # Verify X-Ray index links back to ch_002 for Arnaldo & excludes household Benito
            idx_xml = zf.read("OEBPS/xhtml/xray_index.xhtml").decode("utf-8")
            assert "ch_002.xhtml#xref_ch_002_ent_arnaldo" in idx_xml
            assert "xref_ch_001_ent_benito" not in idx_xml

        # 7. Also verify `--inline-toc` mode includes nav.xhtml exactly once in spine
        out_inline = tmp_path / "out_inline_toc.epub"
        res_inline = compile_epub3(
            db, book_id, out_inline, config=cfg, inline_toc=True, assets_dir=assets_dir
        )
        assert res_inline.validation is not None
        assert res_inline.validation.ok, res_inline.validation.issues
        assert res_inline.validation.stats["nav_manifest_count"] == 1
        assert res_inline.validation.stats["nav_spine_count"] == 1
        # Re-validating with wrong expectation catches mismatch
        mismatch = validate_epub(out_inline, expect_inline_toc=False)
        assert not mismatch.ok


def test_cli_end_to_end_on_committed_fixture(tmp_path: Path) -> None:
    """Exercise CLI ingest -> xray -> emit -> validate on tests/fixtures/synthetic_sample.epub."""
    fixture = Path(__file__).parent / "fixtures" / "synthetic_sample.epub"
    if not fixture.is_file():
        build_synthetic_epub(fixture)

    runner = CliRunner()
    ing = runner.invoke(
        app,
        ["ingest", str(fixture), "--workspace", str(tmp_path), "--slug", "syn"],
    )
    assert ing.exit_code == 0, ing.output
    ing_data = json.loads(ing.stdout)
    assert ing_data["chapters"] == 6
    assert ing_data["footnotes"] == 3
    assert "OEBPS/00_dead_toc.xhtml" in ing_data["stripped_files"]

    payload_path = tmp_path / "entities_batch.json"
    payload_path.write_text(
        json.dumps(
            {
                "entities": [
                    {
                        "entity_id": "ent_benito",
                        "canonical_name": "贝尼托·墨索里尼",
                        "source_name": "Benito Mussolini",
                        "entity_type": "person",
                        "lifespan": "1883–1945",
                        "summary": "意大利法西斯政权领袖。",
                    },
                    {
                        "entity_id": "ent_arnaldo",
                        "canonical_name": "阿纳尔多·墨索里尼",
                        "source_name": "Arnaldo Mussolini",
                        "entity_type": "person",
                        "lifespan": "1885–1931",
                        "summary": "贝尼托之弟，《意大利人民报》总编辑。",
                    },
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    commit = runner.invoke(
        app,
        [
            "xray",
            "commit-batch",
            "syn",
            "--workspace",
            str(tmp_path),
            "--task",
            "entity_extract",
            "--payload",
            str(payload_path),
            "--model",
            "gemini-2.5-flash",
            "--effort",
            "medium",
        ],
    )
    assert commit.exit_code == 0, commit.output
    commit_data = json.loads(commit.stdout)
    assert "surname:墨索里尼" in commit_data["conflict_groups"]

    exp = runner.invoke(app, ["xray", "export-yaml", "syn", "--workspace", str(tmp_path)])
    assert exp.exit_code == 0, exp.output
    yaml_path = json.loads(exp.stdout)["entities_yaml"]

    imp = runner.invoke(
        app,
        ["xray", "import-yaml", "syn", yaml_path, "--workspace", str(tmp_path), "--lock"],
    )
    assert imp.exit_code == 0, imp.output
    assert json.loads(imp.stdout)["locked_count"] == 2

    out_epub = tmp_path / "syn_out.epub"
    em = runner.invoke(
        app,
        ["emit", "syn", "--workspace", str(tmp_path), "--out", str(out_epub)],
    )
    assert em.exit_code == 0, em.output
    em_data = json.loads(em.stdout)
    assert em_data["validation"]["ok"] is True

    val = runner.invoke(app, ["validate", str(out_epub)])
    assert val.exit_code == 0, val.output
    assert json.loads(val.stdout)["ok"] is True
