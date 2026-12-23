"""SQLite WAL state bus (`BookIR`) with idempotent schema migrations."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from folio.core.ir import (
    BookRecord,
    EntityContextSample,
    EntityOccurrence,
    EntityRecord,
    IRNode,
    OCRBlock,
)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


MIGRATIONS: list[tuple[int, str]] = [
    (
        1,
        """
        CREATE TABLE IF NOT EXISTS books (
            book_id TEXT PRIMARY KEY,
            slug TEXT UNIQUE NOT NULL,
            title TEXT NOT NULL,
            author TEXT NOT NULL DEFAULT '',
            language TEXT NOT NULL DEFAULT 'zh',
            publisher TEXT NOT NULL DEFAULT '',
            description TEXT NOT NULL DEFAULT '',
            identifier TEXT NOT NULL DEFAULT '',
            source_path TEXT NOT NULL,
            source_format TEXT NOT NULL DEFAULT 'epub',
            cover_path TEXT DEFAULT NULL,
            dead_toc_json TEXT NOT NULL DEFAULT '[]',
            metadata_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS ocr_blocks (
            block_id TEXT PRIMARY KEY,
            book_id TEXT NOT NULL REFERENCES books(book_id) ON DELETE CASCADE,
            page_num INTEGER NOT NULL,
            seq INTEGER NOT NULL,
            bbox_json TEXT NOT NULL DEFAULT '[]',
            raw_text TEXT NOT NULL,
            confidence REAL NOT NULL DEFAULT 1.0,
            status TEXT NOT NULL DEFAULT 'raw',
            model_used TEXT NOT NULL DEFAULT '',
            effort_used TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS ir_nodes (
            node_id TEXT PRIMARY KEY,
            book_id TEXT NOT NULL REFERENCES books(book_id) ON DELETE CASCADE,
            chapter_idx INTEGER NOT NULL,
            chapter_id TEXT NOT NULL,
            chapter_title TEXT NOT NULL DEFAULT '',
            seq INTEGER NOT NULL,
            node_type TEXT NOT NULL DEFAULT 'paragraph',
            level INTEGER NOT NULL DEFAULT 0,
            text TEXT NOT NULL DEFAULT '',
            rich_json TEXT NOT NULL DEFAULT '{}',
            translated_text TEXT DEFAULT NULL,
            source_file TEXT NOT NULL DEFAULT '',
            source_anchor TEXT NOT NULL DEFAULT '',
            is_stripped INTEGER NOT NULL DEFAULT 0,
            strip_reason TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'ingested',
            model_used TEXT NOT NULL DEFAULT '',
            effort_used TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS entities (
            entity_id TEXT PRIMARY KEY,
            book_id TEXT NOT NULL REFERENCES books(book_id) ON DELETE CASCADE,
            canonical_name TEXT NOT NULL,
            source_name TEXT NOT NULL DEFAULT '',
            aliases_json TEXT NOT NULL DEFAULT '[]',
            entity_type TEXT NOT NULL DEFAULT 'person',
            surname_key TEXT NOT NULL DEFAULT '',
            conflict_group TEXT NOT NULL DEFAULT '',
            needs_arbitration INTEGER NOT NULL DEFAULT 0,
            locked INTEGER NOT NULL DEFAULT 0,
            wikidata_qid TEXT NOT NULL DEFAULT '',
            lifespan TEXT NOT NULL DEFAULT '',
            summary TEXT NOT NULL DEFAULT '',
            context_samples_json TEXT NOT NULL DEFAULT '[]',
            disambiguation_note TEXT NOT NULL DEFAULT '',
            occurrences_json TEXT NOT NULL DEFAULT '[]',
            status TEXT NOT NULL DEFAULT 'extracted',
            model_used TEXT NOT NULL DEFAULT '',
            effort_used TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_ocr_blocks_book_page
            ON ocr_blocks(book_id, page_num, seq);
        CREATE INDEX IF NOT EXISTS idx_ir_nodes_book_order
            ON ir_nodes(book_id, chapter_idx, seq);
        CREATE INDEX IF NOT EXISTS idx_ir_nodes_book_stripped
            ON ir_nodes(book_id, is_stripped);
        CREATE INDEX IF NOT EXISTS idx_entities_book_conflict
            ON entities(book_id, conflict_group, needs_arbitration);
        CREATE INDEX IF NOT EXISTS idx_entities_book_locked
            ON entities(book_id, locked);
        """,
    ),
    (
        2,
        """
        ALTER TABLE entities ADD COLUMN skip_xray INTEGER NOT NULL DEFAULT 0;
        ALTER TABLE entities ADD COLUMN sitelinks_count INTEGER NOT NULL DEFAULT 0;
        """,
    ),
]


class BookDB:
    """SQLite WAL state bus managing `books`, `ocr_blocks`, `ir_nodes`, and `entities`."""

    def __init__(self, db_path: Path | str) -> None:
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.row_factory = sqlite3.Row
        self._configure_pragmas()
        self.migrate()

    def _configure_pragmas(self) -> None:
        self._conn.execute("PRAGMA journal_mode = WAL;")
        self._conn.execute("PRAGMA synchronous = NORMAL;")
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.execute("PRAGMA busy_timeout = 5000;")

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> BookDB:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self._conn
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    def journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else ""

    def schema_version(self) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(MAX(version), 0) AS v FROM schema_migrations;"
        ).fetchone()
        return int(row["v"]) if row else 0

    def migrate(self) -> None:
        """Apply all pending migrations idempotently."""
        with self.transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL
                );
                """
            )
            applied = {
                int(row["version"])
                for row in conn.execute("SELECT version FROM schema_migrations;").fetchall()
            }
            for version, sql in MIGRATIONS:
                if version in applied:
                    continue
                for stmt in sql.split(";"):
                    cleaned_stmt = stmt.strip()
                    if cleaned_stmt:
                        conn.execute(cleaned_stmt)
                conn.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES (?, ?);",
                    (version, _utc_now()),
                )

    def table_names(self) -> set[str]:
        rows = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%';"
        ).fetchall()
        return {str(row["name"]) for row in rows}

    # --- Books ---

    def upsert_book(self, book: BookRecord) -> None:
        now = _utc_now()
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO books (
                    book_id, slug, title, author, language, publisher, description,
                    identifier, source_path, source_format, cover_path, dead_toc_json,
                    metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(book_id) DO UPDATE SET
                    slug = excluded.slug,
                    title = excluded.title,
                    author = excluded.author,
                    language = excluded.language,
                    publisher = excluded.publisher,
                    description = excluded.description,
                    identifier = excluded.identifier,
                    source_path = excluded.source_path,
                    source_format = excluded.source_format,
                    cover_path = excluded.cover_path,
                    dead_toc_json = excluded.dead_toc_json,
                    metadata_json = excluded.metadata_json,
                    updated_at = excluded.updated_at;
                """,
                (
                    book.book_id,
                    book.slug,
                    book.title,
                    book.author,
                    book.language,
                    book.publisher,
                    book.description,
                    book.identifier,
                    book.source_path,
                    book.source_format,
                    book.cover_path,
                    json.dumps(book.dead_toc_entries, ensure_ascii=False),
                    json.dumps(book.metadata, ensure_ascii=False),
                    now,
                    now,
                ),
            )

    def _row_to_book(self, row: sqlite3.Row) -> BookRecord:
        return BookRecord(
            book_id=row["book_id"],
            slug=row["slug"],
            title=row["title"],
            author=row["author"],
            language=row["language"],
            publisher=row["publisher"],
            description=row["description"],
            identifier=row["identifier"],
            source_path=row["source_path"],
            source_format=row["source_format"],
            cover_path=row["cover_path"],
            dead_toc_entries=json.loads(row["dead_toc_json"] or "[]"),
            metadata=json.loads(row["metadata_json"] or "{}"),
        )

    def get_book(self, book_id: str) -> BookRecord | None:
        row = self._conn.execute("SELECT * FROM books WHERE book_id = ?;", (book_id,)).fetchone()
        return self._row_to_book(row) if row else None

    def get_book_by_slug(self, slug: str) -> BookRecord | None:
        row = self._conn.execute("SELECT * FROM books WHERE slug = ?;", (slug,)).fetchone()
        return self._row_to_book(row) if row else None

    def list_books(self) -> list[BookRecord]:
        rows = self._conn.execute("SELECT * FROM books ORDER BY created_at ASC;").fetchall()
        return [self._row_to_book(row) for row in rows]

    # --- OCR Blocks ---

    def upsert_ocr_blocks(self, blocks: Iterable[OCRBlock]) -> None:
        now = _utc_now()
        with self.transaction() as conn:
            conn.executemany(
                """
                INSERT INTO ocr_blocks (
                    block_id, book_id, page_num, seq, bbox_json, raw_text,
                    confidence, status, model_used, effort_used, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(block_id) DO UPDATE SET
                    page_num = excluded.page_num,
                    seq = excluded.seq,
                    bbox_json = excluded.bbox_json,
                    raw_text = excluded.raw_text,
                    confidence = excluded.confidence,
                    status = excluded.status,
                    model_used = excluded.model_used,
                    effort_used = excluded.effort_used,
                    updated_at = excluded.updated_at;
                """,
                [
                    (
                        b.block_id,
                        b.book_id,
                        b.page_num,
                        b.seq,
                        json.dumps(b.bbox),
                        b.raw_text,
                        b.confidence,
                        b.status,
                        b.model_used,
                        b.effort_used,
                        now,
                        now,
                    )
                    for b in blocks
                ],
            )

    def list_ocr_blocks(self, book_id: str) -> list[OCRBlock]:
        rows = self._conn.execute(
            "SELECT * FROM ocr_blocks WHERE book_id = ? ORDER BY page_num ASC, seq ASC;",
            (book_id,),
        ).fetchall()
        return [
            OCRBlock(
                block_id=r["block_id"],
                book_id=r["book_id"],
                page_num=r["page_num"],
                seq=r["seq"],
                bbox=json.loads(r["bbox_json"] or "[]"),
                raw_text=r["raw_text"],
                confidence=r["confidence"],
                status=r["status"],
                model_used=r["model_used"],
                effort_used=r["effort_used"],
            )
            for r in rows
        ]

    # --- IR Nodes ---

    def clear_ir_nodes(self, book_id: str) -> None:
        with self.transaction() as conn:
            conn.execute("DELETE FROM ir_nodes WHERE book_id = ?;", (book_id,))

    def replace_ir_nodes(self, book_id: str, nodes: Iterable[IRNode]) -> None:
        """Atomically replace all `ir_nodes` for `book_id` inside a single SQLite transaction."""
        now = _utc_now()
        rows = [
            (
                n.node_id,
                n.book_id,
                n.chapter_idx,
                n.chapter_id,
                n.chapter_title,
                n.seq,
                n.node_type,
                n.level,
                n.text,
                json.dumps(n.rich_data, ensure_ascii=False),
                n.translated_text,
                n.source_file,
                n.source_anchor,
                1 if n.is_stripped else 0,
                n.strip_reason,
                n.status,
                n.model_used,
                n.effort_used,
                now,
                now,
            )
            for n in nodes
        ]
        with self.transaction() as conn:
            conn.execute("DELETE FROM ir_nodes WHERE book_id = ?;", (book_id,))
            conn.executemany(
                """
                INSERT INTO ir_nodes (
                    node_id, book_id, chapter_idx, chapter_id, chapter_title, seq,
                    node_type, level, text, rich_json, translated_text, source_file,
                    source_anchor, is_stripped, strip_reason, status, model_used,
                    effort_used, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(node_id) DO UPDATE SET
                    chapter_idx = excluded.chapter_idx,
                    chapter_id = excluded.chapter_id,
                    chapter_title = excluded.chapter_title,
                    seq = excluded.seq,
                    node_type = excluded.node_type,
                    level = excluded.level,
                    text = excluded.text,
                    rich_json = excluded.rich_json,
                    translated_text = excluded.translated_text,
                    source_file = excluded.source_file,
                    source_anchor = excluded.source_anchor,
                    is_stripped = excluded.is_stripped,
                    strip_reason = excluded.strip_reason,
                    status = excluded.status,
                    model_used = excluded.model_used,
                    effort_used = excluded.effort_used,
                    updated_at = excluded.updated_at;
                """,
                rows,
            )

    def delete_ocr_blocks_for_pages(self, book_id: str, page_nums: Iterable[int]) -> int:
        pages = [int(p) for p in page_nums]
        if not pages:
            return 0
        placeholders = ",".join("?" for _ in pages)
        with self.transaction() as conn:
            cur = conn.execute(
                f"DELETE FROM ocr_blocks WHERE book_id = ? AND page_num IN ({placeholders});",
                [book_id, *pages],
            )
            return int(cur.rowcount)

    def upsert_ir_nodes(self, nodes: Iterable[IRNode]) -> None:
        now = _utc_now()
        with self.transaction() as conn:
            conn.executemany(
                """
                INSERT INTO ir_nodes (
                    node_id, book_id, chapter_idx, chapter_id, chapter_title, seq,
                    node_type, level, text, rich_json, translated_text, source_file,
                    source_anchor, is_stripped, strip_reason, status, model_used,
                    effort_used, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(node_id) DO UPDATE SET
                    chapter_idx = excluded.chapter_idx,
                    chapter_id = excluded.chapter_id,
                    chapter_title = excluded.chapter_title,
                    seq = excluded.seq,
                    node_type = excluded.node_type,
                    level = excluded.level,
                    text = excluded.text,
                    rich_json = excluded.rich_json,
                    translated_text = excluded.translated_text,
                    source_file = excluded.source_file,
                    source_anchor = excluded.source_anchor,
                    is_stripped = excluded.is_stripped,
                    strip_reason = excluded.strip_reason,
                    status = excluded.status,
                    model_used = excluded.model_used,
                    effort_used = excluded.effort_used,
                    updated_at = excluded.updated_at;
                """,
                [
                    (
                        n.node_id,
                        n.book_id,
                        n.chapter_idx,
                        n.chapter_id,
                        n.chapter_title,
                        n.seq,
                        n.node_type,
                        n.level,
                        n.text,
                        json.dumps(n.rich_data, ensure_ascii=False),
                        n.translated_text,
                        n.source_file,
                        n.source_anchor,
                        1 if n.is_stripped else 0,
                        n.strip_reason,
                        n.status,
                        n.model_used,
                        n.effort_used,
                        now,
                        now,
                    )
                    for n in nodes
                ],
            )

    def _row_to_node(self, row: sqlite3.Row) -> IRNode:
        return IRNode(
            node_id=row["node_id"],
            book_id=row["book_id"],
            chapter_idx=row["chapter_idx"],
            chapter_id=row["chapter_id"],
            chapter_title=row["chapter_title"],
            seq=row["seq"],
            node_type=row["node_type"],
            level=row["level"],
            text=row["text"],
            rich_data=json.loads(row["rich_json"] or "{}"),
            translated_text=row["translated_text"],
            source_file=row["source_file"],
            source_anchor=row["source_anchor"],
            is_stripped=bool(row["is_stripped"]),
            strip_reason=row["strip_reason"],
            status=row["status"],
            model_used=row["model_used"],
            effort_used=row["effort_used"],
        )

    def get_ir_node(self, node_id: str) -> IRNode | None:
        row = self._conn.execute("SELECT * FROM ir_nodes WHERE node_id = ?;", (node_id,)).fetchone()
        return self._row_to_node(row) if row else None

    def list_ir_nodes(
        self,
        book_id: str,
        *,
        include_stripped: bool = False,
        chapter_idx: int | None = None,
        status: str | None = None,
    ) -> list[IRNode]:
        clauses = ["book_id = ?"]
        params: list[Any] = [book_id]
        if not include_stripped:
            clauses.append("is_stripped = 0")
        if chapter_idx is not None:
            clauses.append("chapter_idx = ?")
            params.append(chapter_idx)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        sql = f"SELECT * FROM ir_nodes WHERE {' AND '.join(clauses)} ORDER BY seq ASC;"
        rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_node(r) for r in rows]

    def update_node_translations(
        self,
        translations: dict[str, str],
        *,
        model_used: str = "",
        effort_used: str = "",
    ) -> None:
        now = _utc_now()
        with self.transaction() as conn:
            conn.executemany(
                """
                UPDATE ir_nodes
                SET translated_text = ?,
                    status = 'translated',
                    model_used = ?,
                    effort_used = ?,
                    updated_at = ?
                WHERE node_id = ?;
                """,
                [
                    (text, model_used, effort_used, now, node_id)
                    for node_id, text in translations.items()
                ],
            )

    def mark_nodes_status(
        self,
        node_ids: Iterable[str],
        *,
        status: str,
        model_used: str | None = None,
        effort_used: str | None = None,
    ) -> None:
        now = _utc_now()
        with self.transaction() as conn:
            for node_id in node_ids:
                if model_used is not None and effort_used is not None:
                    conn.execute(
                        """
                        UPDATE ir_nodes
                        SET status = ?, model_used = ?, effort_used = ?, updated_at = ?
                        WHERE node_id = ?;
                        """,
                        (status, model_used, effort_used, now, node_id),
                    )
                else:
                    conn.execute(
                        "UPDATE ir_nodes SET status = ?, updated_at = ? WHERE node_id = ?;",
                        (status, now, node_id),
                    )

    # --- Entities ---

    def upsert_entities(self, entities: Iterable[EntityRecord]) -> None:
        now = _utc_now()
        with self.transaction() as conn:
            conn.executemany(
                """
                INSERT INTO entities (
                    entity_id, book_id, canonical_name, source_name, aliases_json,
                    entity_type, surname_key, conflict_group, needs_arbitration,
                    locked, skip_xray, sitelinks_count, wikidata_qid, lifespan, summary,
                    context_samples_json, disambiguation_note, occurrences_json, status,
                    model_used, effort_used, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(entity_id) DO UPDATE SET
                    canonical_name = excluded.canonical_name,
                    source_name = excluded.source_name,
                    aliases_json = excluded.aliases_json,
                    entity_type = excluded.entity_type,
                    surname_key = excluded.surname_key,
                    conflict_group = excluded.conflict_group,
                    needs_arbitration = excluded.needs_arbitration,
                    locked = excluded.locked,
                    skip_xray = excluded.skip_xray,
                    sitelinks_count = excluded.sitelinks_count,
                    wikidata_qid = excluded.wikidata_qid,
                    lifespan = excluded.lifespan,
                    summary = excluded.summary,
                    context_samples_json = excluded.context_samples_json,
                    disambiguation_note = excluded.disambiguation_note,
                    occurrences_json = excluded.occurrences_json,
                    status = excluded.status,
                    model_used = excluded.model_used,
                    effort_used = excluded.effort_used,
                    updated_at = excluded.updated_at;
                """,
                [
                    (
                        e.entity_id,
                        e.book_id,
                        e.canonical_name,
                        e.source_name,
                        json.dumps(e.aliases, ensure_ascii=False),
                        e.entity_type,
                        e.surname_key,
                        e.conflict_group,
                        1 if e.needs_arbitration else 0,
                        1 if e.locked else 0,
                        1 if e.skip_xray else 0,
                        int(e.sitelinks_count),
                        e.wikidata_qid,
                        e.lifespan,
                        e.summary,
                        json.dumps([c.model_dump() for c in e.context_samples], ensure_ascii=False),
                        e.disambiguation_note,
                        json.dumps([o.model_dump() for o in e.occurrences], ensure_ascii=False),
                        e.status,
                        e.model_used,
                        e.effort_used,
                        now,
                        now,
                    )
                    for e in entities
                ],
            )

    def _row_to_entity(self, row: sqlite3.Row) -> EntityRecord:
        cols = set(row.keys())
        return EntityRecord(
            entity_id=row["entity_id"],
            book_id=row["book_id"],
            canonical_name=row["canonical_name"],
            source_name=row["source_name"],
            aliases=json.loads(row["aliases_json"] or "[]"),
            entity_type=row["entity_type"],
            surname_key=row["surname_key"],
            conflict_group=row["conflict_group"],
            needs_arbitration=bool(row["needs_arbitration"]),
            locked=bool(row["locked"]),
            skip_xray=bool(row["skip_xray"]) if "skip_xray" in cols else False,
            sitelinks_count=int(row["sitelinks_count"]) if "sitelinks_count" in cols else 0,
            wikidata_qid=row["wikidata_qid"],
            lifespan=row["lifespan"],
            summary=row["summary"],
            context_samples=[
                EntityContextSample.model_validate(item)
                for item in json.loads(row["context_samples_json"] or "[]")
            ],
            disambiguation_note=row["disambiguation_note"],
            occurrences=[
                EntityOccurrence.model_validate(item)
                for item in json.loads(row["occurrences_json"] or "[]")
            ],
            status=row["status"],
            model_used=row["model_used"],
            effort_used=row["effort_used"],
        )

    def get_entity(self, entity_id: str) -> EntityRecord | None:
        row = self._conn.execute(
            "SELECT * FROM entities WHERE entity_id = ?;", (entity_id,)
        ).fetchone()
        return self._row_to_entity(row) if row else None

    def list_entities(
        self,
        book_id: str,
        *,
        locked: bool | None = None,
        needs_arbitration: bool | None = None,
        conflict_group: str | None = None,
    ) -> list[EntityRecord]:
        clauses = ["book_id = ?"]
        params: list[Any] = [book_id]
        if locked is not None:
            clauses.append("locked = ?")
            params.append(1 if locked else 0)
        if needs_arbitration is not None:
            clauses.append("needs_arbitration = ?")
            params.append(1 if needs_arbitration else 0)
        if conflict_group is not None:
            clauses.append("conflict_group = ?")
            params.append(conflict_group)
        sql = f"SELECT * FROM entities WHERE {' AND '.join(clauses)} ORDER BY entity_id ASC;"
        rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_entity(r) for r in rows]

    def delete_entities_for_book(self, book_id: str) -> None:
        with self.transaction() as conn:
            conn.execute("DELETE FROM entities WHERE book_id = ?;", (book_id,))

    def delete_entities_by_ids(self, book_id: str, entity_ids: Iterable[str]) -> int:
        ids = [str(eid) for eid in entity_ids if str(eid)]
        if not ids:
            return 0
        placeholders = ",".join("?" for _ in ids)
        with self.transaction() as conn:
            cur = conn.execute(
                f"DELETE FROM entities WHERE book_id = ? AND entity_id IN ({placeholders});",
                [book_id, *ids],
            )
            return int(cur.rowcount)
