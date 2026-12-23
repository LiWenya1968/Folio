"""Tests for SQLite WAL BookIR bus and deterministic validators."""

from __future__ import annotations

import zipfile
from pathlib import Path

from folio.core.db import BookDB
from folio.core.ir import BookRecord, CleanPatch, EntityRecord, IRNode, OCRBlock
from folio.core.validators import (
    apply_clean_patches,
    validate_epub,
    validate_translation_batch,
    validate_zero_tampering_diff,
)


def test_sqlite_wal_idempotent_migrations_and_tables(tmp_path: Path) -> None:
    db_path = tmp_path / ".book_build" / "demo" / "book.sqlite"
    with BookDB(db_path) as db:
        assert db.journal_mode() == "wal"
        assert {"books", "ocr_blocks", "ir_nodes", "entities"}.issubset(db.table_names())
        v1 = db.schema_version()
        # Re-running migrate must be completely idempotent
        db.migrate()
        assert db.schema_version() == v1

        book = BookRecord(
            book_id="bk_01",
            slug="demo",
            title="测试书",
            source_path="/tmp/demo.epub",
        )
        db.upsert_book(book)
        db.upsert_ocr_blocks(
            [
                OCRBlock(
                    block_id="blk_1",
                    book_id="bk_01",
                    page_num=1,
                    seq=1,
                    raw_text="OCR文本",
                    model_used="pp-ocrv6-medium",
                    effort_used="low",
                )
            ]
        )
        db.upsert_ir_nodes(
            [
                IRNode(
                    node_id="ch001_n0001",
                    book_id="bk_01",
                    chapter_idx=1,
                    chapter_id="ch001",
                    seq=1,
                    text="正文段落",
                    model_used="gemini-2.5-flash",
                    effort_used="medium",
                )
            ]
        )
        db.upsert_entities(
            [
                EntityRecord(
                    entity_id="ent_1",
                    book_id="bk_01",
                    canonical_name="贝尼托·墨索里尼",
                    model_used="gemini-2.5-pro",
                    effort_used="high",
                )
            ]
        )

        assert db.list_ocr_blocks("bk_01")[0].model_used == "pp-ocrv6-medium"
        assert db.list_ir_nodes("bk_01")[0].effort_used == "medium"
        assert db.list_entities("bk_01")[0].model_used == "gemini-2.5-pro"


def test_zero_tampering_diff_passes_for_valid_patches_and_rejects_edits() -> None:
    nodes = [
        IRNode(
            node_id="n1", book_id="b", chapter_idx=1, chapter_id="ch1", seq=1, text="第12页页眉"
        ),
        IRNode(
            node_id="n2",
            book_id="b",
            chapter_idx=1,
            chapter_id="ch1",
            seq=2,
            text="法西斯意大利的领袖崇拜",
        ),
        IRNode(
            node_id="n3",
            book_id="b",
            chapter_idx=1,
            chapter_id="ch1",
            seq=3,
            text="填补了一片真空。",
        ),
    ]
    patches = [
        CleanPatch(op="DROP_NOISE", node_ids=["n1"], reason="running_header"),
        CleanPatch(op="MERGE", node_ids=["n2", "n3"], reason="broken_line"),
    ]
    patched, dropped = apply_clean_patches(nodes, patches)
    report = validate_zero_tampering_diff(
        [n.text for n in nodes],
        [n.text for n in patched],
        dropped_noise=dropped,
    )
    assert report.ok, report.issues

    # Now tamper with one single character
    tampered_texts = [patched[0].text.replace("真空", "空缺")]
    bad_report = validate_zero_tampering_diff(
        [n.text for n in nodes],
        tampered_texts,
        dropped_noise=dropped,
    )
    assert not bad_report.ok
    assert any(i.code == "CHAR_TAMPERING" for i in bad_report.errors)


def test_translation_batch_validator_enforces_ids_and_locked_terms() -> None:
    nodes = [
        IRNode(
            node_id="n1",
            book_id="b",
            chapter_idx=1,
            chapter_id="ch1",
            seq=1,
            text="Benito Mussolini marched on Rome.",
        ),
        IRNode(
            node_id="n2",
            book_id="b",
            chapter_idx=1,
            chapter_id="ch1",
            seq=2,
            text="Giuseppe Garibaldi remained a national symbol.",
        ),
    ]
    locked = [
        EntityRecord(
            entity_id="e1",
            book_id="b",
            canonical_name="贝尼托·墨索里尼",
            source_name="Benito Mussolini",
            locked=True,
        ),
        EntityRecord(
            entity_id="e2",
            book_id="b",
            canonical_name="朱塞佩·加里波第",
            source_name="Giuseppe Garibaldi",
            locked=True,
        ),
    ]

    ok_report = validate_translation_batch(
        nodes,
        {
            "n1": "贝尼托·墨索里尼率军进军罗马。",
            "n2": "朱塞佩·加里波第仍是民族象征。",
        },
        locked,
    )
    assert ok_report.ok

    # Missing node_id -> reject
    trunc_report = validate_translation_batch(
        nodes,
        {"n1": "贝尼托·墨索里尼率军进军罗马。"},
        locked,
    )
    assert not trunc_report.ok
    assert any(i.code == "TRANSLATION_MISSING_NODE" for i in trunc_report.errors)

    # Wrong transliteration for locked entity -> reject
    drift_report = validate_translation_batch(
        nodes,
        {
            "n1": "莫索里尼率军进军罗马。",
            "n2": "朱塞佩·加里波第仍是民族象征。",
        },
        locked,
    )
    assert not drift_report.ok
    assert any(i.code == "LOCKED_TERM_VIOLATION" for i in drift_report.errors)


def test_epub_validator_catches_dom_nav_link_and_font_violations(tmp_path: Path) -> None:
    bad_epub = tmp_path / "bad.epub"
    with zipfile.ZipFile(bad_epub, "w") as zf:
        zf.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr(
            "META-INF/container.xml",
            """<?xml version="1.0"?>
            <container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
              <rootfiles>
                <rootfile full-path="OEBPS/content.opf"
                          media-type="application/oebps-package+xml"/>
              </rootfiles>
            </container>""",
        )
        zf.writestr(
            "OEBPS/content.opf",
            """<?xml version="1.0"?>
            <package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id">
              <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
                <dc:title>Bad</dc:title>
              </metadata>
              <manifest>
                <item id="nav1" href="nav.xhtml"
                      media-type="application/xhtml+xml" properties="nav"/>
                <item id="nav2" href="nav2.xhtml"
                      media-type="application/xhtml+xml" properties="nav"/>
                <item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
                <item id="f1" href="font.ttf" media-type="font/ttf"/>
              </manifest>
              <spine><itemref idref="nav1"/><itemref idref="ch1"/></spine>
            </package>""",
        )
        nav_xml = """<?xml version="1.0"?>
        <html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">
        <head><title>Nav</title></head>
        <body>
          <nav epub:type="toc"><ol><li><a href="ch1.xhtml#missing">Ch1</a></li></ol></nav>
        </body></html>"""
        zf.writestr("OEBPS/nav.xhtml", nav_xml)
        zf.writestr("OEBPS/nav2.xhtml", nav_xml)
        zf.writestr("OEBPS/font.ttf", b"fakefont")
        zf.writestr(
            "OEBPS/ch1.xhtml",
            """<?xml version="1.0"?>
            <html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">
            <head><title>Ch1</title></head>
            <body>
              <p>Text <sup><a class="fn-btn" href="#fn1">1</a></sup> <button>No</button></p>
              <aside id="fn1" epub:type="footnote"><p>Note without backlink.</p></aside>
            </body></html>""",
        )

    report = validate_epub(bad_epub, expect_inline_toc=False)
    assert not report.ok
    codes = {i.code for i in report.errors}
    assert "NAV_UNIQUENESS" in codes
    assert "NAV_SPINE_POLICY" in codes
    assert "EMBEDDED_FONT_FILE" in codes
    assert "FORBIDDEN_BUTTON" in codes
    assert "FORBIDDEN_SUP_NOTEREF" in codes
    assert "MISSING_EPUB_TYPE_NOTEREF" in codes
    assert "MISSING_ROLE_DOC_NOTEREF" in codes
    assert "FOOTNOTE_MISSING_BACKLINK" in codes
    assert "BROKEN_LINK_ANCHOR" in codes
