"""Regression tests for non-epubcheck EPUB hygiene, newline rendering, and PDF line clustering."""

from __future__ import annotations

import zipfile
from pathlib import Path

from lxml import etree

from folio.core.db import BookDB
from folio.core.ir import (
    BookRecord,
    FootnoteRef,
    IRNode,
    ValidationIssue,
    ValidationReport,
)
from folio.core.validators import validate_epub, validate_translation_batch
from folio.emit.epub3 import compile_epub3
from folio.ingest.digital_pdf import _group_chars_into_lines
from folio.qa.models import EpubcheckResult, ReaderQAReport
from folio.qa.reader_qa import render_qa_markdown


def _make_sample_db(tmp_path: Path, body_nodes: list[IRNode]) -> tuple[BookDB, str]:
    db = BookDB(tmp_path / "book.sqlite")
    book = BookRecord(
        book_id="bk_hygiene",
        slug="hygiene-demo",
        title="排版卫生测试",
        author="测试作者",
        language="zh",
        source_path=str(tmp_path / "source.pdf"),
        source_format="pdf_digital",
    )
    db.upsert_book(book)
    db.replace_ir_nodes(book.book_id, body_nodes)
    return db, book.book_id


def test_validate_translation_batch_rejects_literal_escapes_and_anchor_leaks() -> None:
    nodes = [
        IRNode(
            node_id="ch001_n0001",
            book_id="b1",
            chapter_idx=1,
            chapter_id="ch001",
            seq=1,
            text="First verse line.\nSecond verse line.",
        ),
        IRNode(
            node_id="ch001_fndef_1",
            book_id="b1",
            chapter_idx=1,
            chapter_id="ch001",
            seq=2,
            node_type="footnote_def",
            text="Editorial note with a couplet.",
        ),
        IRNode(
            node_id="ch001_n0002",
            book_id="b1",
            chapter_idx=1,
            chapter_id="ch001",
            seq=3,
            text="See /nav or https://example.com/n for details.",
        ),
    ]

    # 1. Double-escaped `\n`, stray `/n`, and leaked `[P0001]` are rejected
    bad = validate_translation_batch(
        nodes,
        {
            "ch001_n0001": "[P0001] 诗句一\\n诗句二",
            "ch001_fndef_1": "编者注：/n续文。",
            "ch001_n0002": "详见 /nav 或 https://example.com/n。",
        },
    )
    assert bad.ok is False
    codes = {i.code for i in bad.issues}
    assert "TRANSLATION_LITERAL_ESCAPE" in codes
    assert "TRANSLATION_ANCHOR_LEAK" in codes
    # Valid URL/path in node 3 must NOT trigger false positive
    assert all(i.location != "ch001_n0002" for i in bad.issues)

    # 2. Genuine newlines and slash-separated inline verse (` / `) are accepted cleanly
    good = validate_translation_batch(
        nodes,
        {
            "ch001_n0001": "第一行诗句 / 第二行诗句。",
            "ch001_fndef_1": "编者注第一段。\n\n附当时讽刺歌谣：行一莫笑人 / 行二自省身。",
            "ch001_n0002": "详见 /nav 或 https://example.com/n。",
        },
    )
    assert good.ok is True
    assert good.issues == []


def test_compile_epub3_preserves_body_and_footnote_newlines(tmp_path: Path) -> None:
    fn_ref = FootnoteRef(ref_id="ch001_fnref_1", target_id="ch001_fn_1", label="1", offset=12)
    nodes = [
        IRNode(
            node_id="ch001_n0001",
            book_id="bk_hygiene",
            chapter_idx=1,
            chapter_id="ch001",
            chapter_title="第一章　诗与注",
            seq=1,
            node_type="heading",
            level=1,
            text="Chapitre I",
            translated_text="第一章　诗与注",
        ),
        IRNode(
            node_id="ch001_n0002",
            book_id="bk_hygiene",
            chapter_idx=1,
            chapter_id="ch001",
            chapter_title="第一章　诗与注",
            seq=2,
            node_type="paragraph",
            text="Verse 1\nVerse 2",
            translated_text="不必再夸耀显赫门第，\n唯此一桩事永世流芳。",
            rich_data={"footnote_refs": [fn_ref.model_dump()]},
        ),
        IRNode(
            node_id="ch001_fndef_1",
            book_id="bk_hygiene",
            chapter_idx=1,
            chapter_id="ch001",
            chapter_title="第一章　诗与注",
            seq=3,
            node_type="footnote_def",
            text="Long note.",
            translated_text="编者注第一段说明史实。\n\n附当时讽刺歌谣：\n行一莫笑人，\n行二自省身。",
            source_anchor="ch001_fn_1",
            rich_data={"footnote_target_id": "ch001_fn_1", "label": "1"},
        ),
    ]
    db, book_id = _make_sample_db(tmp_path, nodes)
    epub_path = tmp_path / "newlines.epub"
    res = compile_epub3(db, book_id, epub_path)
    db.close()

    assert res.validation is not None
    assert res.validation.ok is True
    assert res.validation.stats["literal_escapes"] == 0
    assert res.validation.stats["raw_newlines"] == 0

    with zipfile.ZipFile(epub_path) as zf:
        ch_xml = zf.read("OEBPS/xhtml/ch_001.xhtml").decode("utf-8")

    root = etree.fromstring(ch_xml.encode("utf-8"))
    ns = {"x": "http://www.w3.org/1999/xhtml"}
    body_ps = root.findall(".//x:section[@id='sec_ch_001']/x:p", ns)
    assert len(body_ps) == 1
    assert len(body_ps[0].findall(".//x:br", ns)) == 1

    aside = root.find(".//x:aside", ns)
    assert aside is not None
    fn_ps = aside.findall("x:p", ns)
    assert len(fn_ps) == 2
    # Label is on the first paragraph; back-link is on the last paragraph; <br/> inside verse
    assert fn_ps[0].find("x:span[@class='note-label']", ns) is not None
    assert fn_ps[0].find("x:a[@class='back-link']", ns) is None
    assert len(fn_ps[1].findall(".//x:br", ns)) == 2
    assert fn_ps[1].find("x:a[@class='back-link']", ns) is not None


def test_validate_epub_catches_non_epubcheck_hygiene_issues(tmp_path: Path) -> None:
    # Build a valid EPUB 3 that contains every non-epubcheck defect we want caught
    fn_refs = [
        FootnoteRef(ref_id=f"ch001_fnref_{i}", target_id=f"ch001_fn_{i}", label=str(i), offset=5)
        for i in range(1, 4)
    ]
    giant_text = "这是一段用于测试手机端长段可读性告警的中文史料正文内容。" * 50  # 1350 CJK chars
    nodes = [
        IRNode(
            node_id="ch001_n0001",
            book_id="bk_hygiene",
            chapter_idx=1,
            chapter_id="ch001",
            chapter_title="第一章",
            seq=1,
            node_type="heading",
            level=1,
            text="第一章",
            translated_text="第一章",
        ),
        IRNode(
            node_id="ch001_n0002",
            book_id="bk_hygiene",
            chapter_idx=1,
            chapter_id="ch001",
            chapter_title="第一章",
            seq=2,
            node_type="paragraph",
            text="src",
            translated_text="国王于五月七日抵达杜埃，正要",
        ),
        IRNode(
            node_id="ch001_n0003",
            book_id="bk_hygiene",
            chapter_idx=1,
            chapter_id="ch001",
            chapter_title="第一章",
            seq=3,
            node_type="paragraph",
            text="src",
            translated_text="就寝时收到元帅信使呈报，说：“刻不容缓，明日",
        ),
        IRNode(
            node_id="ch001_n0004",
            book_id="bk_hygiene",
            chapter_idx=1,
            chapter_id="ch001",
            chapter_title="第一章",
            seq=4,
            node_type="paragraph",
            text="src",
            translated_text="清晨五时动身。”〔原书残注：此处残留脚注〕权势*；",
            rich_data={"footnote_refs": [r.model_dump() for r in fn_refs]},
        ),
        IRNode(
            node_id="ch001_n0005",
            book_id="bk_hygiene",
            chapter_idx=1,
            chapter_id="ch001",
            chapter_title="第一章",
            seq=5,
            node_type="paragraph",
            text="src",
            translated_text=giant_text,
        ),
        # Multi-paragraph opening quote (French/English style) should NOT trigger unbalanced quote
        IRNode(
            node_id="ch001_n0006",
            book_id="bk_hygiene",
            chapter_idx=1,
            chapter_id="ch001",
            chapter_title="第一章",
            seq=6,
            node_type="paragraph",
            text="src",
            translated_text="“这是长信的第一段内容，按多段引文习惯段尾暂不闭合。",
        ),
        IRNode(
            node_id="ch001_n0007",
            book_id="bk_hygiene",
            chapter_idx=1,
            chapter_id="ch001",
            chapter_title="第一章",
            seq=7,
            node_type="paragraph",
            text="src",
            translated_text="“这是长信的第二段内容，在此正式闭合引号。”",
        ),
        IRNode(
            node_id="ch001_fndef_1",
            book_id="bk_hygiene",
            chapter_idx=1,
            chapter_id="ch001",
            chapter_title="第一章",
            seq=8,
            node_type="footnote_def",
            text="fn1",
            translated_text="注释一含字面换行\\n导致可见反斜杠。",
            source_anchor="ch001_fn_1",
            rich_data={"footnote_target_id": "ch001_fn_1", "label": "1"},
        ),
        IRNode(
            node_id="ch001_fndef_2",
            book_id="bk_hygiene",
            chapter_idx=1,
            chapter_id="ch001",
            chapter_title="第一章",
            seq=9,
            node_type="footnote_def",
            text="fn2",
            translated_text="注释二含正斜杠/n残留。",
            source_anchor="ch001_fn_2",
            rich_data={"footnote_target_id": "ch001_fn_2", "label": "2"},
        ),
        IRNode(
            node_id="ch001_fndef_3",
            book_id="bk_hygiene",
            chapter_idx=1,
            chapter_id="ch001",
            chapter_title="第一章",
            seq=10,
            node_type="footnote_def",
            text="fn3",
            translated_text="注释三包含“未闭合引号。",
            source_anchor="ch001_fn_3",
            rich_data={"footnote_target_id": "ch001_fn_3", "label": "3"},
        ),
    ]
    db, book_id = _make_sample_db(tmp_path, nodes)
    epub_path = tmp_path / "dirty.epub"
    res = compile_epub3(db, book_id, epub_path)
    db.close()

    report = res.validation
    assert report is not None
    # Literal escapes fail hard (`severity="error"`)
    assert report.ok is False
    codes = {i.code for i in report.issues}
    assert "LITERAL_ESCAPE_RESIDUE" in codes
    assert "BROKEN_PARAGRAPH_SPLIT" in codes
    assert "GIANT_PARAGRAPH" in codes
    assert "OCR_BLEED_RESIDUE" in codes
    assert "FOOTNOTE_CLUSTER" in codes
    assert "UNBALANCED_QUOTES" in codes
    assert report.stats["literal_escapes"] == 2
    assert report.stats["broken_paragraphs"] >= 2
    assert report.stats["giant_paragraphs"] == 1
    assert report.stats["ocr_bleeds"] >= 1
    assert report.stats["footnote_clusters"] == 1
    # Multi-paragraph opening quote at p5 (ch001_n0006) must not be flagged
    unbal_locs = [i.location for i in report.issues if i.code == "UNBALANCED_QUOTES"]
    assert "OEBPS/xhtml/ch_001.xhtml#p5" not in unbal_locs

    # Also verify RAW_NEWLINE_IN_BLOCK detection on raw multiline <p> without <br/>
    raw_nl_epub = tmp_path / "raw_nl.epub"
    with zipfile.ZipFile(epub_path, "r") as zin, zipfile.ZipFile(raw_nl_epub, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "OEBPS/xhtml/ch_001.xhtml":
                text = data.decode("utf-8").replace(
                    "<p>国王于五月七日抵达杜埃，正要</p>",
                    "<p>第一行未转标签\n第二行直接换行</p>",
                )
                data = text.encode("utf-8")
            zout.writestr(info, data, compress_type=info.compress_type)
    raw_report = validate_epub(raw_nl_epub)
    assert any(i.code == "RAW_NEWLINE_IN_BLOCK" for i in raw_report.issues)
    assert raw_report.stats["raw_newlines"] >= 1


def test_digital_pdf_group_chars_separates_tight_lines_and_keeps_superscripts() -> None:
    raw_chars = [
        # Line 1: y in [100, 111], size=11.0, includes ABBYY soft-hyphen `\ufffe`
        {"text": "A", "x0": 20.0, "x1": 27.0, "top": 100.0, "bottom": 111.0, "size": 11.0},
        {"text": "\ufffe", "x0": 27.0, "x1": 28.0, "top": 100.0, "bottom": 111.0, "size": 11.0},
        {"text": "b", "x0": 28.0, "x1": 35.0, "top": 100.0, "bottom": 111.0, "size": 11.0},
        # Raised superscript '1' attached to Line 1: size=6.5, top=96..102.5
        {"text": "1", "x0": 36.0, "x1": 40.0, "top": 96.0, "bottom": 102.5, "size": 6.5},
        # Tight adjacent Line 2: y in [112.5, 123.5], size=11.0 (only 1.5pt leading!)
        {"text": "C", "x0": 20.0, "x1": 27.0, "top": 112.5, "bottom": 123.5, "size": 11.0},
        {"text": "d", "x0": 27.5, "x1": 34.5, "top": 112.5, "bottom": 123.5, "size": 11.0},
    ]
    lines = _group_chars_into_lines(raw_chars, page_num=1, page_height=600.0)
    assert len(lines) == 2
    assert lines[0].raw_text == "Ab1"
    assert lines[1].raw_text == "Cd"


def test_render_qa_markdown_surfaces_validation_warnings() -> None:
    report = ReaderQAReport(
        ok=True,
        structural_ok=True,
        reader_ok=True,
        epub_path="/tmp/demo.epub",
        qa_dir="/tmp/qa",
        report_json_path="/tmp/qa/qa_report.json",
        report_md_path="/tmp/qa/qa_report.md",
        browser_used="Chrome",
        runtime_dir="/tmp/rt",
        validation=ValidationReport(
            ok=True,
            issues=[
                ValidationIssue(
                    code="BROKEN_PARAGRAPH_SPLIT",
                    severity="warning",
                    message="Likely mid-sentence paragraph break",
                    location="OEBPS/xhtml/ch_001.xhtml#p2",
                )
            ],
            stats={"broken_links": 0},
        ),
        epubcheck=EpubcheckResult(available=True, ok=True, error_count=0, warning_count=0),
    )
    md = render_qa_markdown(report)
    assert "validate_epub" in md
    assert "BROKEN_PARAGRAPH_SPLIT" in md
    assert "WARNING" in md
