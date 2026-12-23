"""Tests for Milestone 2: headless LLM router, terminology-locked translation, and CLI rerun."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

import folio.cli as cli_mod
from folio.core.config import LLMConfig, resolve_config
from folio.core.db import BookDB
from folio.core.ir import BookRecord, EntityRecord, IRNode
from folio.core.llm_router import (
    LLMMessage,
    LLMRouter,
    map_effort_google,
    map_effort_openai,
)
from folio.translate import (
    chunk_chapter_nodes,
    match_locked_entities,
    parse_anchored_translations,
    run_translation,
)
from folio.xray.wikidata import WikidataCache, WikidataEntry

runner = CliRunner()

_INPUT_ANCHOR_RE = re.compile(r"^\[(P\d{4})\]\s+(.*)$")


def _extract_input_paragraphs(user_prompt: str) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for block in user_prompt.split("\n\n"):
        line = block.strip()
        m = _INPUT_ANCHOR_RE.match(line)
        if m:
            items.append((m.group(1), m.group(2)))
    return items


def _make_openai_ok(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 80, "total_tokens": 180},
        },
    )


def _make_google_ok(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {"thought": True, "text": "internal reasoning"},
                            {"text": content},
                        ],
                    }
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 90,
                "candidatesTokenCount": 70,
                "totalTokenCount": 160,
            },
        },
    )


def _extract_user_and_system_from_request(request: httpx.Request) -> tuple[str, str, str]:
    """Extract `(model_or_url, system_prompt, user_prompt)` for OpenAI or Google wire formats."""
    body = json.loads(request.content.decode("utf-8"))
    url = str(request.url)
    if "/chat/completions" in url:
        msgs = body["messages"]
        sys_text = "\n".join(m["content"] for m in msgs if m["role"] == "system")
        usr_text = "\n".join(m["content"] for m in msgs if m["role"] == "user")
        return str(body["model"]), sys_text, usr_text
    sys_parts = (body.get("systemInstruction") or {}).get("parts") or []
    sys_text = "\n".join(p.get("text", "") for p in sys_parts)
    usr_parts = (body.get("contents") or [{}])[0].get("parts") or []
    usr_text = "\n".join(p.get("text", "") for p in usr_parts)
    return url, sys_text, usr_text


def _seed_two_chapter_book(db: BookDB) -> str:
    book_id = "bk_trans_01"
    db.upsert_book(
        BookRecord(
            book_id=book_id,
            slug="mussolini_en",
            title="The Cult of the Duce",
            language="en",
            source_path="/tmp/duce.epub",
        )
    )
    nodes = [
        IRNode(
            node_id="ch001_n0001",
            book_id=book_id,
            chapter_idx=1,
            chapter_id="ch001",
            chapter_title="Chapter 1",
            seq=1,
            node_type="paragraph",
            text="In 1922, Benito Mussolini marched on Rome and seized power.",
        ),
        IRNode(
            node_id="ch001_n0002",
            book_id=book_id,
            chapter_idx=1,
            chapter_id="ch001",
            chapter_title="Chapter 1",
            seq=2,
            node_type="paragraph",
            text="Earlier patriots admired Giuseppe Garibaldi as a unifying symbol.",
        ),
        IRNode(
            node_id="ch002_n0001",
            book_id=book_id,
            chapter_idx=2,
            chapter_id="ch002",
            chapter_title="Chapter 2",
            seq=3,
            node_type="paragraph",
            text="In Milan, Arnaldo Mussolini edited the party daily newspaper.",
        ),
        IRNode(
            node_id="ch002_n0002",
            book_id=book_id,
            chapter_idx=2,
            chapter_id="ch002",
            chapter_title="Chapter 2",
            seq=4,
            node_type="paragraph",
            text="Propaganda offices distributed portraits across northern Italy.",
        ),
    ]
    db.upsert_ir_nodes(nodes)
    db.upsert_entities(
        [
            EntityRecord(
                entity_id="ent_benito",
                book_id=book_id,
                canonical_name="贝尼托·墨索里尼",
                source_name="Benito Mussolini",
                entity_type="person",
                locked=True,
                status="locked",
            ),
            EntityRecord(
                entity_id="ent_arnaldo",
                book_id=book_id,
                canonical_name="阿纳尔多·墨索里尼",
                source_name="Arnaldo Mussolini",
                entity_type="person",
                locked=True,
                status="locked",
            ),
            EntityRecord(
                entity_id="ent_garibaldi",
                book_id=book_id,
                canonical_name="朱塞佩·加里波第",
                source_name="Giuseppe Garibaldi",
                entity_type="person",
                locked=True,
                status="locked",
            ),
            EntityRecord(
                entity_id="ent_unused",
                book_id=book_id,
                canonical_name="玛格丽塔·萨尔法蒂",
                source_name="Margherita Sarfatti",
                entity_type="person",
                locked=True,
                status="locked",
            ),
        ]
    )
    return book_id


# ---------------------------------------------------------------------------
# Unit tests: LLM router effort mapping & multi-endpoint wire dispatch
# ---------------------------------------------------------------------------


def test_llm_router_effort_mapping_and_endpoints() -> None:
    assert map_effort_openai("none") == "none"
    assert map_effort_openai("low") == "low"
    assert map_effort_openai("medium") == "medium"
    assert map_effort_openai("high") == "high"
    assert map_effort_openai("extra") == "xhigh"

    assert map_effort_google("gemini-2.5-pro", "none") == {"thinkingBudget": 0}
    assert map_effort_google("gemini-2.5-pro", "low") == {"thinkingBudget": 1024}
    assert map_effort_google("gemini-2.5-pro", "medium") == {"thinkingBudget": 8192}
    assert map_effort_google("gemini-2.5-pro", "high") == {"thinkingBudget": 24576}
    assert map_effort_google("gemini-2.5-pro", "extra") == {"thinkingBudget": 32768}
    assert map_effort_google("gemini-3-pro", "high") == {"thinkingLevel": "HIGH"}

    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen.append({"url": str(request.url), "headers": dict(request.headers), "body": body})
        if "/chat/completions" in str(request.url):
            return _make_openai_ok("OpenAI reply")
        return _make_google_ok("Gemini reply")

    transport = httpx.MockTransport(handler)
    msgs = [
        LLMMessage(role="system", content="Be concise."),
        LLMMessage(role="user", content="Hello"),
    ]

    # 1. OpenAI-compatible endpoint
    oa_router = LLMRouter(LLMConfig(), api_key="sk-test", transport=transport)
    r1 = oa_router.complete(msgs, model="helium", effort="extra")
    assert r1.provider == "openai"
    assert r1.text == "OpenAI reply"
    assert seen[-1]["body"]["reasoning_effort"] == "xhigh"
    assert seen[-1]["headers"]["authorization"] == "Bearer sk-test"

    # 2. Google GenAI endpoint
    gg_router = LLMRouter(LLMConfig(), api_key="gem-key", transport=transport)
    r2 = gg_router.complete(msgs, model="gemini-2.5-pro", effort="high")
    assert r2.provider == "google_genai"
    assert r2.text == "Gemini reply"
    assert seen[-1]["body"]["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 24576}
    assert seen[-1]["headers"]["x-goog-api-key"] == "gem-key"

    # 3. Vertex AI endpoint
    vx_cfg = LLMConfig(vertex_project="my-proj", vertex_location="us-central1")
    vx_router = LLMRouter(vx_cfg, api_key="ya29.tok", transport=transport)
    r3 = vx_router.complete(msgs, model="gemini-2.5-flash", effort="none")
    assert r3.provider == "vertex"
    assert "us-central1-aiplatform.googleapis.com" in seen[-1]["url"]
    assert seen[-1]["body"]["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
    assert seen[-1]["headers"]["authorization"] == "Bearer ya29.tok"


# ---------------------------------------------------------------------------
# Scenario 1: Normal closed loop + dynamic matched glossary + 1500-2500 chunking
# ---------------------------------------------------------------------------


def test_scenario1_normal_closed_loop_and_dynamic_glossary(tmp_path: Path) -> None:
    db_path = tmp_path / ".book_build" / "mussolini_en" / "book.sqlite"
    seen_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        _, sys_text, usr_text = _extract_user_and_system_from_request(request)
        seen_prompts.append(sys_text)
        out_lines = []
        for anchor, text in _extract_input_paragraphs(usr_text):
            zh = text
            zh = zh.replace("Benito Mussolini", "贝尼托·墨索里尼")
            zh = zh.replace("Giuseppe Garibaldi", "朱塞佩·加里波第")
            zh = zh.replace("Arnaldo Mussolini", "阿纳尔多·墨索里尼")
            out_lines.append(f"[{anchor}] 译：{zh}")
        return _make_google_ok("\n\n".join(out_lines))

    with BookDB(db_path) as db:
        book_id = _seed_two_chapter_book(db)

        # Verify chunking splits long chapters cleanly within 1500-2500 chars
        long_nodes = [
            IRNode(
                node_id=f"c_n{i}",
                book_id=book_id,
                chapter_idx=1,
                chapter_id="c1",
                seq=i,
                text="A" * 900,
            )
            for i in range(1, 6)
        ]
        chunks = chunk_chapter_nodes(long_nodes, min_chars=1500, max_chars=2500)
        assert [len(c) for c in chunks] == [2, 2, 1]
        assert all(len("".join(n.text for n in c)) <= 2500 for c in chunks)

        cfg = resolve_config(
            workspace=tmp_path,
            global_config_path=tmp_path / "no.toml",
            overrides=["translate=gemini-2.5-pro:medium"],
        )
        router = LLMRouter(cfg.llm, api_key="test-key", transport=httpx.MockTransport(handler))
        report = run_translation(db, book_id, cfg, router)

        assert report.translated_nodes == 4
        assert report.failed_nodes == 0
        assert report.chapters_processed == [1, 2]
        assert report.initial_batches == 2
        assert report.retry_splits == 0

        # Verify dynamic matched glossary injection:
        # Ch1 prompt contains Benito & Garibaldi, NOT Arnaldo or unused Margherita!
        assert "贝尼托·墨索里尼" in seen_prompts[0]
        assert "朱塞佩·加里波第" in seen_prompts[0]
        assert "阿纳尔多·墨索里尼" not in seen_prompts[0]
        assert "玛格丽塔·萨尔法蒂" not in seen_prompts[0]

        # Ch2 prompt contains Arnaldo ONLY, NOT Benito, Garibaldi, or unused Margherita!
        assert "阿纳尔多·墨索里尼" in seen_prompts[1]
        assert "贝尼托·墨索里尼" not in seen_prompts[1]
        assert "玛格丽塔·萨尔法蒂" not in seen_prompts[1]

        for node in db.list_ir_nodes(book_id):
            assert node.status == "translated"
            assert node.translated_text is not None and node.translated_text.startswith("译：")
            assert node.model_used == "gemini-2.5-pro"
            assert node.effort_used == "medium"


# ---------------------------------------------------------------------------
# Scenario 2: Simulated output truncation triggers automatic halving retry
# ---------------------------------------------------------------------------


def test_scenario2_truncation_triggers_halving_retry(tmp_path: Path) -> None:
    db_path = tmp_path / ".book_build" / "trunc" / "book.sqlite"
    call_sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        _, _, usr_text = _extract_user_and_system_from_request(request)
        items = _extract_input_paragraphs(usr_text)
        call_sizes.append(len(items))
        # Simulate model truncation whenever batch has >= 3 paragraphs (drops last paragraph)
        to_emit = items[:-1] if len(items) >= 3 else items
        lines = [f"[{anchor}] 译：{text}" for anchor, text in to_emit]
        return _make_openai_ok("\n\n".join(lines))

    with BookDB(db_path) as db:
        book_id = "bk_trunc"
        db.upsert_book(
            BookRecord(book_id=book_id, slug="trunc", title="Trunc", source_path="t.epub")
        )
        db.upsert_ir_nodes(
            [
                IRNode(
                    node_id=f"ch001_n{i:04d}",
                    book_id=book_id,
                    chapter_idx=1,
                    chapter_id="ch001",
                    seq=i,
                    text=f"Paragraph {i} describing Italian political history.",
                )
                for i in range(1, 5)
            ]
        )

        cfg = resolve_config(
            workspace=tmp_path,
            global_config_path=tmp_path / "no.toml",
            overrides=["translate=gpt-5-mini:low"],
        )
        router = LLMRouter(cfg.llm, api_key="sk-test", transport=httpx.MockTransport(handler))
        report = run_translation(db, book_id, cfg, router)

        # First call had 4 paragraphs (truncated -> rejected), then halved into 2 + 2 (both pass!)
        assert call_sizes == [4, 2, 2]
        assert report.retry_splits == 1
        assert report.translated_nodes == 4
        assert report.failed_nodes == 0
        for node in db.list_ir_nodes(book_id):
            assert node.status == "translated"
            assert node.translated_text is not None
            assert node.model_used == "gpt-5-mini"
            assert node.effort_used == "low"


# ---------------------------------------------------------------------------
# Scenario 3: Tampering with locked proper noun rejected & marked `failed`
# ---------------------------------------------------------------------------


def test_scenario3_locked_term_violation_intercepted_and_only_failed_rerun(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / ".book_build" / "locktest" / "book.sqlite"

    def bad_handler(request: httpx.Request) -> httpx.Response:
        _, _, usr_text = _extract_user_and_system_from_request(request)
        lines = []
        for anchor, text in _extract_input_paragraphs(usr_text):
            # Deliberately tamper with Benito Mussolini -> "莫索里尼" (violates locked canonical!)
            zh = text.replace("Benito Mussolini", "莫索里尼").replace(
                "Giuseppe Garibaldi", "朱塞佩·加里波第"
            )
            lines.append(f"[{anchor}] 译：{zh}")
        return _make_openai_ok("\n\n".join(lines))

    with BookDB(db_path) as db:
        book_id = _seed_two_chapter_book(db)
        cfg = resolve_config(
            workspace=tmp_path,
            global_config_path=tmp_path / "no.toml",
            overrides=["translate=gpt-5-mini:low"],
        )
        bad_router = LLMRouter(
            cfg.llm, api_key="sk-test", transport=httpx.MockTransport(bad_handler)
        )
        report = run_translation(db, book_id, cfg, bad_router, chapter=1, force_rerun=True)

        # Initial 2-node batch failed -> halved: [ch001_n0001] fails, [ch001_n0002] passes!
        assert report.translated_nodes == 1
        assert report.failed_nodes == 1
        assert report.retry_splits >= 1
        assert report.failed_details[0].node_ids == ["ch001_n0001"]
        assert "LOCKED_TERM_VIOLATION" in report.failed_details[0].error_codes

        n1 = db.get_ir_node("ch001_n0001")
        n2 = db.get_ir_node("ch001_n0002")
        assert n1 is not None and n2 is not None
        assert n1.status == "failed"
        assert n1.translated_text is None  # Tampered translation must NEVER be written!
        assert n2.status == "translated"
        assert "朱塞佩·加里波第" in (n2.translated_text or "")

        # Now rerun with `--only-failed` and an upgraded compliant model
        def fixed_handler(request: httpx.Request) -> httpx.Response:
            _, _, usr_text = _extract_user_and_system_from_request(request)
            lines = []
            for anchor, text in _extract_input_paragraphs(usr_text):
                zh = text.replace("Benito Mussolini", "贝尼托·墨索里尼")
                lines.append(f"[{anchor}] 精译：{zh}")
            return _make_openai_ok("\n\n".join(lines))

        cfg2 = resolve_config(
            workspace=tmp_path,
            global_config_path=tmp_path / "no.toml",
            overrides=["translate=helium:high"],
        )
        good_router = LLMRouter(
            cfg2.llm, api_key="sk-test", transport=httpx.MockTransport(fixed_handler)
        )
        rerun = run_translation(db, book_id, cfg2, good_router, only_failed=True)
        assert rerun.translated_nodes == 1
        assert rerun.failed_nodes == 0

        n1_after = db.get_ir_node("ch001_n0001")
        n2_after = db.get_ir_node("ch001_n0002")
        assert n1_after is not None and n2_after is not None
        assert n1_after.status == "translated"
        assert "贝尼托·墨索里尼" in (n1_after.translated_text or "")
        assert n1_after.model_used == "helium"
        assert n1_after.effort_used == "high"
        # Untouched sibling node keeps its original provenance
        assert n2_after.model_used == "gpt-5-mini"
        assert n2_after.effort_used == "low"


# ---------------------------------------------------------------------------
# Scenario 4: CLI `folio run translate --chapter <n> --override translate=helium:medium`
# ---------------------------------------------------------------------------


def test_scenario4_cli_partial_chapter_rerun_updates_provenance_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slug = "mussolini_en"
    db_path = tmp_path / ".book_build" / slug / "book.sqlite"
    with BookDB(db_path) as db:
        book_id = _seed_two_chapter_book(db)

    # Create a Wikidata cache file and snapshot its bytes to ensure it is untouched
    wd_cache_path = tmp_path / "wikidata_cache.sqlite"
    wd_cache = WikidataCache(wd_cache_path)
    wd_cache.set(
        WikidataEntry(
            qid="Q23559",
            query="Benito Mussolini",
            canonical_name="贝尼托·墨索里尼",
            lifespan="1883–1945",
        )
    )
    wd_cache.close()
    wd_mtime_before = wd_cache_path.stat().st_mtime_ns

    def mock_handler(request: httpx.Request) -> httpx.Response:
        model_id, _, usr_text = _extract_user_and_system_from_request(request)
        tag = "V2" if "helium" in model_id else "V1"
        lines = []
        for anchor, text in _extract_input_paragraphs(usr_text):
            zh = (
                text.replace("Benito Mussolini", "贝尼托·墨索里尼")
                .replace("Giuseppe Garibaldi", "朱塞佩·加里波第")
                .replace("Arnaldo Mussolini", "阿纳尔多·墨索里尼")
            )
            lines.append(f"[{anchor}] [{tag}] {zh}")
        if "/chat/completions" in str(request.url):
            return _make_openai_ok("\n\n".join(lines))
        return _make_google_ok("\n\n".join(lines))

    transport = httpx.MockTransport(mock_handler)
    monkeypatch.setattr(
        cli_mod,
        "_create_llm_router",
        lambda llm_cfg: LLMRouter(llm_cfg, api_key="mock-key", transport=transport),
    )

    # Pass 1: Translate entire book with default `balanced` (`gemini-4-neon:medium`)
    res1 = runner.invoke(
        cli_mod.app,
        [
            "run",
            "translate",
            slug,
            "--workspace",
            str(tmp_path),
            "--global-config",
            str(tmp_path / "missing.toml"),
        ],
    )
    assert res1.exit_code == 0, res1.output
    data1 = json.loads(res1.stdout)
    assert data1["translated_nodes"] == 4
    assert data1["model_used"] == "gemini-4-neon"
    assert data1["effort_used"] == "medium"

    # Pass 2: Upgrade ONLY Chapter 2 with `--chapter 2 --override translate=helium:medium`
    res2 = runner.invoke(
        cli_mod.app,
        [
            "run",
            "translate",
            slug,
            "--workspace",
            str(tmp_path),
            "--global-config",
            str(tmp_path / "missing.toml"),
            "--chapter",
            "2",
            "--override",
            "translate=helium:medium",
        ],
    )
    assert res2.exit_code == 0, res2.output
    data2 = json.loads(res2.stdout)
    assert data2["chapters_processed"] == [2]
    assert data2["translated_nodes"] == 2
    assert data2["model_used"] == "helium"
    assert data2["effort_used"] == "medium"

    with BookDB(db_path) as db:
        ch1_nodes = db.list_ir_nodes(book_id, chapter_idx=1)
        ch2_nodes = db.list_ir_nodes(book_id, chapter_idx=2)

        # Chapter 1 untouched!
        for n in ch1_nodes:
            assert n.translated_text is not None and n.translated_text.startswith("[V1]")
            assert n.model_used == "gemini-4-neon"
            assert n.effort_used == "medium"

        # Chapter 2 upgraded with new translation & provenance!
        for n in ch2_nodes:
            assert n.translated_text is not None and n.translated_text.startswith("[V2]")
            assert n.model_used == "helium"
            assert n.effort_used == "medium"

    # Wikidata cache untouched!
    assert wd_cache_path.stat().st_mtime_ns == wd_mtime_before


def test_parse_anchored_translations_and_match_helpers() -> None:
    raw = "```text\n[P0001] 第一段第一行\n第一段第二行\n\n[P0002]: 第二段\n```"
    parsed = parse_anchored_translations(raw)
    assert parsed == {"P0001": "第一段第一行\n第一段第二行", "P0002": "第二段"}

    node = IRNode(
        node_id="n1",
        book_id="b",
        chapter_idx=1,
        chapter_id="c1",
        seq=1,
        text="Benito Mussolini spoke.",
    )
    ents = [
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
            canonical_name="未锁定词条",
            source_name="Benito Mussolini",
            locked=False,
        ),
    ]
    matched = match_locked_entities([node], ents)
    assert [e.entity_id for e in matched] == ["e1"]
