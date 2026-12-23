"""Entity clustering, same-surname/same-name conflict detection, and entities.yaml locking."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from folio.core.db import BookDB
from folio.core.ir import EntityContextSample, EntityOccurrence, EntityRecord

CJK_COMPOUND_SURNAMES: frozenset[str] = frozenset(
    {
        "欧阳",
        "太史",
        "端木",
        "上官",
        "司马",
        "东方",
        "独孤",
        "南宫",
        "万俟",
        "闻人",
        "夏侯",
        "诸葛",
        "尉迟",
        "公羊",
        "赫连",
        "澹台",
        "皇甫",
        "宗政",
        "濮阳",
        "公冶",
        "太叔",
        "申屠",
        "公孙",
        "慕容",
        "仲孙",
        "钟离",
        "长孙",
        "宇文",
        "司徒",
        "鲜于",
        "司空",
    }
)

_MIDDOT_RE = re.compile(r"[·•・‧]")
_ASCII_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]+")
_PURE_CJK_RE = re.compile(r"^[\u4e00-\u9fff]+$")


_REGNAL_OR_GEN_SUFFIXES: frozenset[str] = frozenset(
    {"jr", "sr", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii"}
)


def _last_latin_surname(tokens: list[str]) -> str:
    cleaned = [t.strip(".").lower() for t in tokens if t.strip(".")]
    while len(cleaned) > 1 and cleaned[-1] in _REGNAL_OR_GEN_SUFFIXES:
        cleaned.pop()
    return cleaned[-1] if cleaned else ""


def extract_surname_key(
    canonical_name: str,
    *,
    source_name: str = "",
    entity_type: str = "person",
) -> str:
    """Derive a normalized surname clustering key for person entities."""
    if entity_type != "person":
        return ""

    name = canonical_name.strip()
    src = source_name.strip()

    # 1. Transliterated Western/foreign name with middot: "松迪亚塔·凯塔" -> "凯塔"
    if _MIDDOT_RE.search(name):
        parts = [p.strip() for p in _MIDDOT_RE.split(name) if p.strip()]
        if parts:
            return parts[-1].lower()

    # 2. Multi-word Latin script name: "Sundiata Keita" -> "keita"
    ascii_tokens = _ASCII_WORD_RE.findall(name)
    if len(ascii_tokens) >= 2:
        return _last_latin_surname(ascii_tokens)

    # 2.5. Pure CJK compound surname (e.g. "司马相如" / "诸葛亮") takes precedence over
    #      Latin family-first Romanization ("Sima Xiangru") whose last token is the given name.
    if _PURE_CJK_RE.match(name) and len(name) >= 3 and name[:2] in CJK_COMPOUND_SURNAMES:
        return name[:2]

    # 3. If source_name is a multi-word Latin name, extract its surname
    src_tokens = _ASCII_WORD_RE.findall(src)
    if len(src_tokens) >= 2:
        return _last_latin_surname(src_tokens)

    # 4. Pure CJK name without middot (check compound surnames BEFORE len >= 4!)
    if _PURE_CJK_RE.match(name):
        if len(name) >= 2 and name[:2] in CJK_COMPOUND_SURNAMES:
            return name[:2]
        if len(name) >= 4:
            # Likely a transliterated bare surname like "阿斯基亚" / "廷巴克图"
            return name
        if len(name) >= 2:
            return name[0]

    # 5. Single ASCII token
    if len(ascii_tokens) == 1:
        return ascii_tokens[0].lower()

    return name.lower()


def _normalize_surface(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).lower()


def cluster_and_flag_conflicts(
    entities: list[EntityRecord],
) -> tuple[list[EntityRecord], dict[str, list[str]]]:
    """Cluster entities by surname and surface forms, flagging ambiguous conflict groups.

    When >= 2 distinct entities share a surname key (e.g. two historical figures with the
    same family name in different contexts) or share a surface alias/canonical name, both
    are assigned a `conflict_group` and marked `needs_arbitration = True` unless already
    `locked` or `resolved`.
    """
    updated = [e.model_copy(deep=True) for e in entities]

    # First pass: collect middot-derived Chinese surnames & map to Latin surnames if available
    latin_to_zh_surname: dict[str, str] = {}
    zh_middot_surnames: set[str] = set()
    for ent in updated:
        if ent.entity_type != "person":
            continue
        if _MIDDOT_RE.search(ent.canonical_name):
            parts = [p.strip() for p in _MIDDOT_RE.split(ent.canonical_name) if p.strip()]
            if not parts:
                continue
            zh_sur = parts[-1].lower()
            zh_middot_surnames.add(zh_sur)
            src_tokens = _ASCII_WORD_RE.findall(ent.source_name)
            if len(src_tokens) >= 2:
                latin_to_zh_surname[_last_latin_surname(src_tokens)] = zh_sur

    ordered_zh_surnames = sorted(zh_middot_surnames, key=len, reverse=True)

    # Assign unified surname_key on each person entity
    surname_buckets: dict[str, list[EntityRecord]] = defaultdict(list)
    surface_buckets: dict[str, list[EntityRecord]] = defaultdict(list)

    for ent in updated:
        if ent.entity_type == "person":
            skey = ent.surname_key.strip().lower() or extract_surname_key(
                ent.canonical_name,
                source_name=ent.source_name,
                entity_type=ent.entity_type,
            )
            cname = ent.canonical_name.strip()
            has_middot = bool(_MIDDOT_RE.search(cname))
            # Bridge bare surname matching known middot surname ("凯塔" == "松迪亚塔·凯塔")
            if skey in latin_to_zh_surname:
                skey = latin_to_zh_surname[skey]
            elif cname.lower() in zh_middot_surnames:
                skey = cname.lower()
            elif not has_middot:
                # Never overwrite a middot-derived surname (prevents "费曼" -> "曼" false merge!)
                for known_sur in ordered_zh_surnames:
                    if len(known_sur) >= 2 and cname.lower().endswith(known_sur):
                        skey = known_sur
                        break
            ent.surname_key = skey
            if skey:
                surname_buckets[skey].append(ent)

        # Register surface forms (canonical, source_name, aliases) for exact/alias collision checks
        surfaces = {_normalize_surface(ent.canonical_name)}
        if ent.source_name.strip():
            surfaces.add(_normalize_surface(ent.source_name))
        for alias in ent.aliases:
            norm = _normalize_surface(alias)
            if norm:
                surfaces.add(norm)
        for surf in surfaces:
            if surf:
                surface_buckets[surf].append(ent)

    conflict_groups: dict[str, list[str]] = {}

    # Flag same-surname conflict groups
    for skey, group in surname_buckets.items():
        if len(group) >= 2:
            gid = f"surname:{skey}"
            conflict_groups[gid] = [e.entity_id for e in group]
            for ent in group:
                ent.conflict_group = gid
                if not ent.locked and ent.status != "resolved":
                    ent.needs_arbitration = True
                    ent.status = "conflict"

    # Flag overlapping surface form / identical name collisions
    for surf, group in surface_buckets.items():
        if len(group) >= 2:
            gid = f"surface:{surf}"
            # Reuse existing surname conflict group if all members already share one
            existing_gids = {e.conflict_group for e in group if e.conflict_group}
            target_gid = next(iter(existing_gids)) if len(existing_gids) == 1 else gid
            conflict_groups[target_gid] = sorted(
                set(conflict_groups.get(target_gid, [])) | {e.entity_id for e in group}
            )
            for ent in group:
                if not ent.conflict_group:
                    ent.conflict_group = target_gid
                if not ent.locked and ent.status != "resolved":
                    ent.needs_arbitration = True
                    ent.status = "conflict"

    return updated, conflict_groups


def disambiguate_book_entities(
    db: BookDB,
    book_id: str,
) -> tuple[list[EntityRecord], dict[str, list[str]]]:
    """Run surname & surface clustering on a book's entities and persist conflict flags."""
    entities = db.list_entities(book_id)
    clustered, conflicts = cluster_and_flag_conflicts(entities)
    db.upsert_entities(clustered)
    return clustered, conflicts


def export_entities_yaml(
    db: BookDB,
    book_id: str,
    yaml_path: Path | str,
) -> Path:
    """Export book entities and conflict summary to a human-editable `entities.yaml`."""
    book = db.get_book(book_id)
    if book is None:
        raise ValueError(f"Book not found in SQLite: {book_id}")
    entities = db.list_entities(book_id)

    conflicts: dict[str, list[str]] = defaultdict(list)
    for ent in entities:
        if ent.conflict_group:
            conflicts[ent.conflict_group].append(ent.entity_id)

    payload: dict[str, Any] = {
        "book_id": book.book_id,
        "book_slug": book.slug,
        "book_title": book.title,
        "conflict_groups": dict(conflicts),
        "entities": [
            {
                "entity_id": e.entity_id,
                "canonical_name": e.canonical_name,
                "source_name": e.source_name,
                "aliases": list(e.aliases),
                "entity_type": e.entity_type,
                "surname_key": e.surname_key,
                "conflict_group": e.conflict_group,
                "needs_arbitration": e.needs_arbitration,
                "locked": e.locked,
                "skip_xray": e.skip_xray,
                "sitelinks_count": e.sitelinks_count,
                "wikidata_qid": e.wikidata_qid,
                "lifespan": e.lifespan,
                "summary": e.summary,
                "disambiguation_note": e.disambiguation_note,
                "status": e.status,
            }
            for e in entities
        ],
    }

    out = Path(yaml_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False, width=100),
        encoding="utf-8",
    )
    return out


def import_entities_yaml(
    db: BookDB,
    book_id: str,
    yaml_path: Path | str,
    *,
    lock_on_import: bool = True,
) -> list[EntityRecord]:
    """Read `entities.yaml` back into SQLite, locking curated canonical names."""
    src = Path(yaml_path)
    data = yaml.safe_load(src.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("entities"), list):
        raise ValueError(f"Invalid entities.yaml format in {src}")

    existing_map = {e.entity_id: e for e in db.list_entities(book_id)}
    imported: list[EntityRecord] = []

    def _parse_yaml_bool(val: Any, default: bool = False) -> bool:
        if val is None:
            return default
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            low = val.strip().lower()
            if low in {"true", "yes", "1"}:
                return True
            if low in {"false", "no", "0", ""}:
                return False
        return bool(val)

    for raw in data["entities"]:
        if not isinstance(raw, dict):
            continue
        raw_eid = raw.get("entity_id")
        raw_canon = raw.get("canonical_name")
        if not isinstance(raw_eid, str) or not raw_eid.strip():
            raise ValueError(f"Invalid or missing entity_id in {src}: {raw!r}")
        if not isinstance(raw_canon, str) or not raw_canon.strip():
            raise ValueError(f"Invalid or missing canonical_name for {raw_eid!r} in {src}")
        eid = raw_eid.strip()
        prev = existing_map.get(eid)

        default_locked = prev.locked if prev is not None else False
        is_locked = _parse_yaml_bool(raw.get("locked"), default_locked) or lock_on_import
        default_skip_xray = prev.skip_xray if prev is not None else False
        skip_xray = _parse_yaml_bool(raw.get("skip_xray"), default_skip_xray)
        sitelinks_count = int(
            raw.get("sitelinks_count")
            if raw.get("sitelinks_count") is not None
            else (prev.sitelinks_count if prev is not None else 0)
        )
        needs_arb = False if is_locked else _parse_yaml_bool(raw.get("needs_arbitration"), False)
        status = "locked" if is_locked else str(raw.get("status") or "resolved")

        raw_aliases = raw.get("aliases")
        if isinstance(raw_aliases, str):
            alias_list = [raw_aliases.strip()] if raw_aliases.strip() else []
        elif isinstance(raw_aliases, list):
            alias_list = [str(a).strip() for a in raw_aliases if a is not None and str(a).strip()]
        else:
            alias_list = []

        rec = EntityRecord(
            entity_id=eid,
            book_id=book_id,
            canonical_name=raw_canon.strip(),
            source_name=str(raw.get("source_name") or "").strip(),
            aliases=alias_list,
            entity_type=raw.get("entity_type") or "person",
            surname_key=str(raw.get("surname_key") or "").strip(),
            conflict_group=str(raw.get("conflict_group") or "").strip(),
            needs_arbitration=needs_arb,
            locked=is_locked,
            skip_xray=skip_xray,
            sitelinks_count=sitelinks_count,
            wikidata_qid=str(raw.get("wikidata_qid") or "").strip(),
            lifespan=str(raw.get("lifespan") or "").strip(),
            summary=str(raw.get("summary") or "").strip(),
            context_samples=(
                prev.context_samples
                if prev is not None
                else [
                    EntityContextSample.model_validate(c)
                    for c in (raw.get("context_samples") or [])
                ]
            ),
            disambiguation_note=str(raw.get("disambiguation_note") or "").strip(),
            occurrences=(
                prev.occurrences
                if prev is not None
                else [EntityOccurrence.model_validate(o) for o in (raw.get("occurrences") or [])]
            ),
            status=status,
            model_used=prev.model_used if prev is not None else "yaml_import",
            effort_used=prev.effort_used if prev is not None else "",
        )
        if not rec.surname_key and rec.entity_type == "person":
            rec.surname_key = extract_surname_key(
                rec.canonical_name,
                source_name=rec.source_name,
                entity_type=rec.entity_type,
            )
        imported.append(rec)

    db.upsert_entities(imported)
    return imported
