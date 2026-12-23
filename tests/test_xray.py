"""Tests for Wikidata async cache client, surname disambiguation, entities.yaml, and batches."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from folio.core.db import BookDB
from folio.core.ir import BookRecord, EntityRecord, IRNode
from folio.core.validators import GuardrailViolationError
from folio.xray import (
    WikidataClient,
    cluster_and_flag_conflicts,
    commit_batch,
    export_entities_yaml,
    fetch_batch,
    import_entities_yaml,
)


def _mock_wikidata_transport(call_counter: dict[str, int]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        call_counter["calls"] = call_counter.get("calls", 0) + 1
        url = str(request.url)
        if "wikidata.org" in url:
            action = request.url.params.get("action")
            if action == "wbsearchentities":
                q = (request.url.params.get("search") or "").lower()
                if "arnaldo" in q or "阿纳尔多" in q:
                    return httpx.Response(200, json={"search": [{"id": "Q690624"}]})
                if "benito" in q or "贝尼托" in q or "mussolini" in q:
                    return httpx.Response(200, json={"search": [{"id": "Q23559"}]})
                return httpx.Response(200, json={"search": []})
            if action == "wbgetentities":
                qid = request.url.params.get("ids")
                if qid == "Q23559":
                    return httpx.Response(
                        200,
                        json={
                            "entities": {
                                "Q23559": {
                                    "labels": {
                                        "en": {"value": "Benito Mussolini"},
                                        "zh": {"value": "贝尼托·墨索里尼"},
                                    },
                                    "descriptions": {"zh": {"value": "意大利法西斯独裁者"}},
                                    "claims": {
                                        "P569": [
                                            {
                                                "mainsnak": {
                                                    "datavalue": {
                                                        "value": {"time": "+1883-07-29T00:00:00Z"}
                                                    }
                                                }
                                            }
                                        ],
                                        "P570": [
                                            {
                                                "mainsnak": {
                                                    "datavalue": {
                                                        "value": {"time": "+1945-04-28T00:00:00Z"}
                                                    }
                                                }
                                            }
                                        ],
                                    },
                                    "sitelinks": {
                                        "zhwiki": {"title": "贝尼托·墨索里尼"},
                                        "enwiki": {"title": "Benito Mussolini"},
                                    },
                                }
                            }
                        },
                    )
                if qid == "Q690624":
                    return httpx.Response(
                        200,
                        json={
                            "entities": {
                                "Q690624": {
                                    "labels": {
                                        "en": {"value": "Arnaldo Mussolini"},
                                        "zh": {"value": "阿纳尔多·墨索里尼"},
                                    },
                                    "descriptions": {"zh": {"value": "意大利记者与报人"}},
                                    "claims": {
                                        "P569": [
                                            {
                                                "mainsnak": {
                                                    "datavalue": {
                                                        "value": {"time": "+1885-01-11T00:00:00Z"}
                                                    }
                                                }
                                            }
                                        ],
                                        "P570": [
                                            {
                                                "mainsnak": {
                                                    "datavalue": {
                                                        "value": {"time": "+1931-12-21T00:00:00Z"}
                                                    }
                                                }
                                            }
                                        ],
                                    },
                                    "sitelinks": {
                                        "zhwiki": {"title": "阿纳尔多·墨索里尼"},
                                    },
                                }
                            }
                        },
                    )
        if "wikipedia.org/api/rest_v1/page/summary" in url:
            if "%E9%98%BF%E7%BA%B3%E5%B0%94%E5%A4%9A" in url:
                return httpx.Response(
                    200,
                    json={
                        "extract": "阿纳尔多·墨索里尼是贝尼托之弟，长期主持《意大利人民报》社论。"
                    },
                )
            return httpx.Response(
                200,
                json={
                    "extract": "贝尼托·墨索里尼是意大利法西斯党创始人，1922至1943年任意大利首相。"
                },
            )
        return httpx.Response(404)

    return httpx.MockTransport(handler)


@pytest.mark.asyncio
async def test_wikidata_async_lookup_and_sqlite_cache_hit(tmp_path: Path) -> None:
    calls: dict[str, int] = {}
    cache_file = tmp_path / "wikidata_cache.sqlite"
    transport = _mock_wikidata_transport(calls)

    async with WikidataClient(cache_path=cache_file, transport=transport) as client:
        first = await client.lookup("Benito Mussolini", source_lang="en", target_lang="zh")
        assert first is not None
        assert first.qid == "Q23559"
        assert first.canonical_name == "贝尼托·墨索里尼"
        assert first.lifespan == "1883–1945"
        assert "法西斯党创始人" in first.summary
        assert first.cached is False
        network_calls_after_first = calls["calls"]
        assert network_calls_after_first == 3

        # Second lookup must hit SQLite cache with zero additional HTTP calls
        second = await client.lookup("Benito Mussolini", source_lang="en", target_lang="zh")
        assert second is not None
        assert second.cached is True
        assert second.canonical_name == first.canonical_name
        assert calls["calls"] == network_calls_after_first


def test_same_surname_clustering_and_entities_yaml_roundtrip(tmp_path: Path) -> None:
    entities = [
        EntityRecord(
            entity_id="ent_b",
            book_id="bk1",
            canonical_name="贝尼托·墨索里尼",
            source_name="Benito Mussolini",
            aliases=["墨索里尼"],
            entity_type="person",
        ),
        EntityRecord(
            entity_id="ent_a",
            book_id="bk1",
            canonical_name="阿纳尔多·墨索里尼",
            source_name="Arnaldo Mussolini",
            aliases=["墨索里尼"],
            entity_type="person",
        ),
        EntityRecord(
            entity_id="ent_g",
            book_id="bk1",
            canonical_name="朱塞佩·加里波第",
            source_name="Giuseppe Garibaldi",
            entity_type="person",
        ),
    ]

    clustered, conflicts = cluster_and_flag_conflicts(entities)
    assert "surname:墨索里尼" in conflicts
    assert set(conflicts["surname:墨索里尼"]) == {"ent_b", "ent_a"}

    by_id = {e.entity_id: e for e in clustered}
    assert by_id["ent_b"].needs_arbitration is True
    assert by_id["ent_a"].needs_arbitration is True
    assert by_id["ent_g"].needs_arbitration is False

    # Round-trip through SQLite and entities.yaml locking
    with BookDB(tmp_path / "book.sqlite") as db:
        db.upsert_book(BookRecord(book_id="bk1", slug="bk1", title="Test", source_path="t.epub"))
        db.upsert_entities(clustered)

        yaml_file = export_entities_yaml(db, "bk1", tmp_path / "entities.yaml")
        assert yaml_file.is_file()
        assert "surname:墨索里尼" in yaml_file.read_text(encoding="utf-8")

        imported = import_entities_yaml(db, "bk1", yaml_file, lock_on_import=True)
        assert all(e.locked for e in imported)
        assert all(not e.needs_arbitration for e in imported)


def test_micro_batch_fetch_and_commit_with_translation_guardrail(tmp_path: Path) -> None:
    with BookDB(tmp_path / "book.sqlite") as db:
        db.upsert_book(BookRecord(book_id="bk1", slug="bk1", title="Test", source_path="t.epub"))
        db.upsert_ir_nodes(
            [
                IRNode(
                    node_id="ch001_n0001",
                    book_id="bk1",
                    chapter_idx=1,
                    chapter_id="ch001",
                    seq=1,
                    text="Benito Mussolini entered Rome in 1922.",
                )
            ]
        )
        db.upsert_entities(
            [
                EntityRecord(
                    entity_id="ent_b",
                    book_id="bk1",
                    canonical_name="贝尼托·墨索里尼",
                    source_name="Benito Mussolini",
                    locked=True,
                    status="locked",
                )
            ]
        )

        batch = fetch_batch(db, "bk1", "translate", batch_size=10)
        assert batch["slot"] == "translate"
        assert len(batch["items"]) == 1
        assert batch["glossary"][0]["canonical_name"] == "贝尼托·墨索里尼"

        # Violating locked term must be rejected without modifying DB
        with pytest.raises(GuardrailViolationError):
            commit_batch(
                db,
                "bk1",
                "translate",
                {
                    "expected_node_ids": ["ch001_n0001"],
                    "translations": {"ch001_n0001": "莫索里尼于1922年进入罗马。"},
                },
                model_used="gemini-2.5-pro",
                effort_used="medium",
            )
        assert db.get_ir_node("ch001_n0001").translated_text is None  # type: ignore[union-attr]

        # Adhering to locked term succeeds and stamps model_used & effort_used
        res = commit_batch(
            db,
            "bk1",
            "translate",
            {
                "expected_node_ids": ["ch001_n0001"],
                "translations": {"ch001_n0001": "贝尼托·墨索里尼于1922年进入罗马。"},
            },
            model_used="gemini-2.5-pro",
            effort_used="medium",
        )
        assert res["translated_nodes"] == 1
        updated_node = db.get_ir_node("ch001_n0001")
        assert updated_node is not None
        assert updated_node.translated_text == "贝尼托·墨索里尼于1922年进入罗马。"
        assert updated_node.model_used == "gemini-2.5-pro"
        assert updated_node.effort_used == "medium"
