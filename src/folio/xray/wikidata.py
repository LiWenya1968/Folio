"""Async Wikidata & Wikipedia Sitelinks authority lookup with local SQLite cache."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from pydantic import BaseModel, Field

from folio.core.config import default_cache_dir
from folio.core.db import BookDB
from folio.core.ir import EntityRecord
from folio.xray.notability import is_common_knowledge_entity

WIKIDATA_API_URL = "https://www.wikidata.org/w/api.php"
WIKIPEDIA_SUMMARY_URL = "https://{lang}.wikipedia.org/api/rest_v1/page/summary/{title}"
DEFAULT_USER_AGENT = "folio/0.1.0 (https://github.com/folio/folio; humanities-ebook-compiler)"

_TIME_YEAR_RE = re.compile(r"^([+-])(\d+)-")
_DISAMBIG_PAREN_RE = re.compile(r"\s*[\(（][^\)）]+[\)）]\s*$")
_QID_RE = re.compile(r"^Q\d+$", re.IGNORECASE)


class WikidataEntry(BaseModel):
    """Normalized authority metadata retrieved from Wikidata + Wikipedia Sitelinks."""

    qid: str
    query: str
    source_lang: str = "en"
    target_lang: str = "zh"
    canonical_name: str
    source_name: str = ""
    lifespan: str = ""
    summary: str = ""
    sitelinks: dict[str, str] = Field(default_factory=dict)
    cached: bool = False


def _clean_wiki_title(title: str) -> str:
    return _DISAMBIG_PAREN_RE.sub("", title).strip()


def _parse_wikidata_year(claims: dict[str, Any], prop: str) -> int | None:
    """Extract signed year (negative for BCE) from a Wikidata time claim (`P569`/`P570`).

    Skips deprecated statements and coarse (< year) precision; prefers `preferred` rank.
    """
    entries = claims.get(prop)
    if not isinstance(entries, list) or not entries:
        return None
    rank_order = {"preferred": 0, "normal": 1}
    ordered = sorted(
        (e for e in entries if isinstance(e, dict) and e.get("rank") != "deprecated"),
        key=lambda e: rank_order.get(str(e.get("rank", "normal")), 2),
    )
    for entry in ordered:
        mainsnak = entry.get("mainsnak", {})
        datavalue = mainsnak.get("datavalue", {})
        value = datavalue.get("value", {})
        if not isinstance(value, dict):
            continue
        precision = value.get("precision")
        if isinstance(precision, int) and precision < 9:
            continue
        time_str = value.get("time")
        if not isinstance(time_str, str):
            continue
        match = _TIME_YEAR_RE.match(time_str)
        if not match:
            continue
        sign, year_digits = match.groups()
        year = int(year_digits)
        if year == 0:
            continue
        return -year if sign == "-" else year
    return None


def format_lifespan(birth_year: int | None, death_year: int | None) -> str:
    """Format birth/death years into clean Chinese-friendly lifespan string."""
    if birth_year is None and death_year is None:
        return ""

    def _fmt(y: int) -> str:
        return f"前{abs(y)}" if y < 0 else str(y)

    if birth_year is not None and death_year is not None:
        return f"{_fmt(birth_year)}–{_fmt(death_year)}"
    if birth_year is not None:
        return f"{_fmt(birth_year)}–"
    return f"?–{_fmt(death_year)}"  # type: ignore[arg-type]


class WikidataCache:
    """Persistent user-cache SQLite store for Wikidata/Wikipedia lookups."""

    def __init__(self, cache_path: Path | str | None = None) -> None:
        if cache_path is None:
            self.path = default_cache_dir() / "wikidata_cache.sqlite"
        else:
            self.path = Path(cache_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode = WAL;")
        self._conn.execute("PRAGMA synchronous = NORMAL;")
        self._conn.execute("PRAGMA busy_timeout = 5000;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS wikidata_cache (
                cache_key TEXT PRIMARY KEY,
                qid TEXT NOT NULL DEFAULT '',
                payload_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    @staticmethod
    def make_key(query: str, source_lang: str, target_lang: str) -> str:
        return f"{source_lang.lower()}:{target_lang.lower()}:{query.strip().lower()}"

    def get(self, query: str, source_lang: str, target_lang: str) -> WikidataEntry | None:
        key = self.make_key(query, source_lang, target_lang)
        row = self._conn.execute(
            "SELECT payload_json FROM wikidata_cache WHERE cache_key = ?;", (key,)
        ).fetchone()
        if not row:
            return None
        entry = WikidataEntry.model_validate(json.loads(row["payload_json"]))
        entry.cached = True
        return entry

    def set(self, entry: WikidataEntry) -> None:
        key = self.make_key(entry.query, entry.source_lang, entry.target_lang)
        payload = entry.model_copy(update={"cached": False}).model_dump_json()
        now = datetime.now(UTC).isoformat()
        self._conn.execute(
            """
            INSERT INTO wikidata_cache (cache_key, qid, payload_json, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                qid = excluded.qid,
                payload_json = excluded.payload_json,
                updated_at = excluded.updated_at;
            """,
            (key, entry.qid, payload, now),
        )
        self._conn.commit()


class WikidataClient:
    """Async Wikidata + Wikipedia Sitelinks client backed by `httpx` and local SQLite cache."""

    def __init__(
        self,
        *,
        cache_path: Path | str | None = None,
        timeout_sec: float = 15.0,
        transport: httpx.AsyncBaseTransport | None = None,
        user_agent: str = DEFAULT_USER_AGENT,
    ) -> None:
        self.cache = WikidataCache(cache_path)
        self._client = httpx.AsyncClient(
            timeout=timeout_sec,
            headers={"User-Agent": user_agent, "Accept": "application/json"},
            transport=transport,
            follow_redirects=True,
        )

    async def aclose(self) -> None:
        await self._client.aclose()
        self.cache.close()

    async def __aenter__(self) -> WikidataClient:
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.aclose()

    async def _search_qid(self, query: str, lang: str) -> str | None:
        resp = await self._client.get(
            WIKIDATA_API_URL,
            params={
                "action": "wbsearchentities",
                "format": "json",
                "search": query,
                "language": lang,
                "uselang": lang,
                "limit": 5,
            },
        )
        resp.raise_for_status()
        data = resp.json()
        results = data.get("search") or []
        if not results:
            return None
        return str(results[0]["id"])

    async def _fetch_entity(self, qid: str) -> dict[str, Any] | None:
        resp = await self._client.get(
            WIKIDATA_API_URL,
            params={
                "action": "wbgetentities",
                "format": "json",
                "ids": qid,
                "props": "labels|descriptions|claims|sitelinks",
            },
        )
        resp.raise_for_status()
        data = resp.json()
        entities = data.get("entities") or {}
        entity = entities.get(qid)
        return entity if isinstance(entity, dict) else None

    async def _fetch_wikipedia_summary(self, lang: str, title: str) -> str:
        encoded_title = quote(title.replace(" ", "_"), safe="")
        url = WIKIPEDIA_SUMMARY_URL.format(lang=lang, title=encoded_title)
        try:
            resp = await self._client.get(url)
            if resp.status_code != 200:
                return ""
            data = resp.json()
            extract = str(data.get("extract") or "").strip()
            return extract
        except httpx.HTTPError:
            return ""

    async def lookup(
        self,
        query: str,
        *,
        source_lang: str = "en",
        target_lang: str = "zh",
        use_cache: bool = True,
    ) -> WikidataEntry | None:
        """Resolve an entity name to authoritative cross-language name, lifespan, and summary."""
        cleaned = query.strip()
        if not cleaned:
            return None

        if use_cache:
            cached = self.cache.get(cleaned, source_lang, target_lang)
            if cached is not None:
                return cached

        if _QID_RE.match(cleaned):
            qid: str | None = cleaned.upper()
        else:
            qid = await self._search_qid(cleaned, source_lang)
            if qid is None and source_lang != target_lang:
                qid = await self._search_qid(cleaned, target_lang)
        if qid is None:
            return None

        raw = await self._fetch_entity(qid)
        if raw is None:
            return None

        labels: dict[str, Any] = raw.get("labels") or {}
        descriptions: dict[str, Any] = raw.get("descriptions") or {}
        claims: dict[str, Any] = raw.get("claims") or {}
        raw_sitelinks: dict[str, Any] = raw.get("sitelinks") or {}

        sitelinks = {
            site: str(info.get("title", ""))
            for site, info in raw_sitelinks.items()
            if isinstance(info, dict) and info.get("title")
        }

        target_wiki_base = target_lang.split("-")[0].lower()
        source_wiki_base = source_lang.split("-")[0].lower()
        target_wiki_key = f"{target_wiki_base}wiki"
        source_wiki_key = f"{source_wiki_base}wiki"

        # Authoritative target name: prefer target Wikipedia sitelink title, else Wikidata label
        canonical_name = ""
        if target_wiki_key in sitelinks:
            canonical_name = _clean_wiki_title(sitelinks[target_wiki_key])
        if not canonical_name:
            for lang_key in (
                target_lang,
                f"{target_lang}-hans",
                f"{target_lang}-cn",
                f"{target_lang}-hant",
            ):
                if lang_key in labels and labels[lang_key].get("value"):
                    canonical_name = str(labels[lang_key]["value"]).strip()
                    break
        if not canonical_name:
            canonical_name = str(
                (labels.get(source_lang) or labels.get("en") or {}).get("value", cleaned)
            ).strip()

        source_name = str(
            (labels.get(source_lang) or labels.get("en") or {}).get("value", "")
        ).strip()
        if not source_name and source_wiki_key in sitelinks:
            source_name = _clean_wiki_title(sitelinks[source_wiki_key])

        birth_year = _parse_wikidata_year(claims, "P569")
        death_year = _parse_wikidata_year(claims, "P570")
        lifespan = format_lifespan(birth_year, death_year)

        summary = ""
        if target_wiki_key in sitelinks:
            summary = await self._fetch_wikipedia_summary(
                target_wiki_base, sitelinks[target_wiki_key]
            )
        if not summary:
            for lang_key in (
                target_lang,
                f"{target_lang}-hans",
                f"{target_lang}-cn",
                source_lang,
                "en",
            ):
                if lang_key in descriptions and descriptions[lang_key].get("value"):
                    summary = str(descriptions[lang_key]["value"]).strip()
                    break

        entry = WikidataEntry(
            qid=qid,
            query=cleaned,
            source_lang=source_lang,
            target_lang=target_lang,
            canonical_name=canonical_name,
            source_name=source_name,
            lifespan=lifespan,
            summary=summary,
            sitelinks=sitelinks,
            cached=False,
        )
        self.cache.set(entry)
        return entry

    async def lookup_many(
        self,
        queries: Sequence[str],
        *,
        source_lang: str = "en",
        target_lang: str = "zh",
        concurrency: int = 5,
    ) -> dict[str, WikidataEntry | None]:
        """Resolve multiple queries concurrently with bounded semaphore."""
        sem = asyncio.Semaphore(max(1, concurrency))

        async def _one(q: str) -> tuple[str, WikidataEntry | None]:
            async with sem:
                return q, await self.lookup(q, source_lang=source_lang, target_lang=target_lang)

        pairs = await asyncio.gather(*(_one(q) for q in queries))
        return dict(pairs)


async def enrich_book_entities(
    db: BookDB,
    book_id: str,
    client: WikidataClient,
    *,
    source_lang: str = "en",
    target_lang: str = "zh",
    skip_common_entities: bool = True,
    sitelinks_threshold: int = 80,
) -> list[EntityRecord]:
    """Enrich unresolved/unlocked book entities with Wikidata QID, lifespan, and summary."""
    entities = db.list_entities(book_id)
    book_rec = db.get_book(book_id)
    book_title = book_rec.title if book_rec else ""
    updated: list[EntityRecord] = []
    for ent in entities:
        query = ent.wikidata_qid.strip() or ent.source_name or ent.canonical_name
        try:
            result = await client.lookup(
                query, source_lang=source_lang, target_lang=target_lang
            )
        except (httpx.HTTPError, ValueError):
            updated.append(ent)
            continue
        if result is None:
            updated.append(ent)
            continue
        ent_copy = ent.model_copy(deep=True)
        if not ent_copy.wikidata_qid:
            ent_copy.wikidata_qid = result.qid
        if result.sitelinks:
            ent_copy.sitelinks_count = max(ent_copy.sitelinks_count, len(result.sitelinks))
        if not ent_copy.lifespan and result.lifespan:
            ent_copy.lifespan = result.lifespan
        if not ent_copy.summary and result.summary:
            ent_copy.summary = result.summary
        if not ent_copy.source_name and result.source_name:
            ent_copy.source_name = result.source_name
        # Never overwrite locked canonical names
        if not ent_copy.locked and result.canonical_name:
            if (
                ent_copy.canonical_name
                and ent_copy.canonical_name != result.canonical_name
                and ent_copy.canonical_name not in ent_copy.aliases
            ):
                ent_copy.aliases.append(ent_copy.canonical_name)
            ent_copy.canonical_name = result.canonical_name
        if skip_common_entities and is_common_knowledge_entity(
            ent_copy,
            book_title=book_title,
            sitelinks_threshold=sitelinks_threshold,
        ):
            ent_copy.skip_xray = True
        updated.append(ent_copy)
    db.upsert_entities(updated)
    return updated
