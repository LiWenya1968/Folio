"""Touch-friendly horizontal EPUB 3 compiler (`jinja2` + `lxml` + `zipfile`, zero fonts)."""

from __future__ import annotations

import hashlib
import mimetypes
import re
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jinja2 import Environment, PackageLoader
from lxml import etree

from folio.core.config import EmitConfig, FolioConfig, XRayConfig
from folio.core.db import BookDB
from folio.core.ir import EntityRecord, InlineSpan, IRNode, ValidationReport
from folio.core.validators import EPUB_NS, EPUB_TYPE_ATTR, trigger_matches_text, validate_epub
from folio.xray.notability import is_common_knowledge_entity

_XML_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffe\uffff]")
_FN_PLACEHOLDER_RE = re.compile(r"\[\[FN:([^\]]+)\]\]")

ENTITY_TYPE_LABELS: dict[str, str] = {
    "person": "人物",
    "place": "地名",
    "org": "机构",
    "term": "术语",
    "work": "著作",
    "event": "事件",
}

DOC_ENTITY_TYPE_LABELS: dict[str, str] = {
    "person": "人物",
    "place": "地名",
    "org": "势力/组织",
    "term": "设定/专名",
    "work": "典籍/作品",
    "event": "事件",
}


@dataclass
class CompileResult:
    """Output summary of EPUB 3 compilation."""

    epub_path: Path
    chapters_written: int
    footnotes_written: int
    xray_pills_injected: int
    xray_index_entries: int
    xray_enabled: bool = False
    xray_mode: str = "wikidata"
    validation: ValidationReport | None = None


@dataclass
class _FootnoteView:
    aside_id: str
    label: str
    text: str
    back_ref_ids: list[str] = field(default_factory=list)
    paragraphs_html: str = ""


@dataclass
class _XRayNoteView:
    aside_id: str
    canonical_name: str
    source_name: str
    lifespan: str
    summary: str
    back_ref_id: str
    index_anchor_id: str


@dataclass
class _ChapterView:
    item_id: str
    href: str
    filename: str
    anchor_id: str
    title: str
    has_initial_heading: bool
    blocks_html: list[str]
    footnotes: list[_FootnoteView]
    xray_notes: list[_XRayNoteView]


@dataclass
class _ImageView:
    item_id: str
    href: str
    media_type: str
    source_path: Path
    is_cover: bool = False


def _clean_xml_text(raw: str) -> str:
    """Strip XML 1.0 illegal control characters (`\x00-\x08`, `\x0b`, `\x0c`, `\x0e-\x1f`)."""
    return _XML_CTRL_RE.sub("", raw)


def _safe_xml_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", raw).strip("_")
    if cleaned != raw or not cleaned or not cleaned[0].isalpha():
        suffix = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
        prefix = cleaned if (cleaned and cleaned[0].isalpha()) else f"id_{cleaned}"
        return f"{prefix}_{suffix}".strip("_")
    return cleaned


def _guess_image_media_type(path: Path) -> str:
    mtype, _ = mimetypes.guess_type(path.name)
    if mtype and mtype.startswith("image/"):
        return mtype
    ext = path.suffix.lower()
    return {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".svg": "image/svg+xml",
        ".webp": "image/webp",
    }.get(ext, "image/png")


def _build_inline_block_xml(
    tag_name: str,
    text: str,
    *,
    spans: list[InlineSpan],
    insertions: list[tuple[int, int, etree._Element]],
    wraps: list[tuple[int, int, etree._Element]] = (),  # type: ignore[assignment]
    attrs: dict[str, str] | None = None,
) -> str:
    """Construct a well-formed XHTML block element containing text, spans, wraps, and pills.

    - `wraps`: non-overlapping `(start, end, lxml_element)` ranges that directly wrap
      `text[start:end]` inside `lxml_element` (used for inline dashed-border `.xray-btn`).
    - `insertions`: `(char_offset, sort_priority, lxml_element)` point insertions (used for
      `.fn-btn` footnote capsules).
    """
    el = etree.Element(tag_name, nsmap={"epub": EPUB_NS})
    if attrs:
        for k, v in attrs.items():
            el.set(k, v)

    text_len = len(text)
    valid_spans = [sp for sp in spans if 0 <= sp.start < sp.end <= text_len]
    valid_spans.sort(key=lambda s: (s.start, -(s.end - s.start)))
    clean_spans: list[InlineSpan] = []
    last_end = 0
    for sp in valid_spans:
        if sp.start >= last_end:
            clean_spans.append(sp)
            last_end = sp.end

    # Keep non-overlapping inline wraps sorted by start
    valid_wraps = [w for w in wraps if 0 <= w[0] < w[1] <= text_len]
    valid_wraps.sort(key=lambda w: (w[0], -(w[1] - w[0])))
    clean_wraps: list[tuple[int, int, etree._Element]] = []
    last_w_end = 0
    for w_start, w_end, w_el in valid_wraps:
        if w_start >= last_w_end:
            clean_wraps.append((w_start, w_end, w_el))
            last_w_end = w_end
    wrap_by_range: dict[tuple[int, int], etree._Element] = {
        (ws, we): wel for ws, we, wel in clean_wraps
    }

    def _inside_wrap(pos: int) -> int | None:
        for ws, we, _ in clean_wraps:
            if ws < pos < we:
                return we
        return None

    ins_by_pos: dict[int, list[tuple[int, etree._Element]]] = defaultdict(list)
    for pos, prio, child_el in insertions:
        clamped = max(0, min(text_len, pos))
        shifted = _inside_wrap(clamped)
        target_pos = shifted if shifted is not None else clamped
        ins_by_pos[target_pos].append((prio, child_el))
    for pos in ins_by_pos:
        ins_by_pos[pos].sort(key=lambda pair: pair[0])

    cut_points: set[int] = {0, text_len}
    for ws, we, _ in clean_wraps:
        cut_points.add(ws)
        cut_points.add(we)
    for sp in clean_spans:
        if _inside_wrap(sp.start) is None:
            cut_points.add(sp.start)
        if _inside_wrap(sp.end) is None:
            cut_points.add(sp.end)
    for pos in ins_by_pos:
        cut_points.add(pos)
    ordered_cuts = sorted(cut_points)

    def _active_span_at(pos: int) -> InlineSpan | None:
        for sp in clean_spans:
            if sp.start <= pos < sp.end:
                return sp
        return None

    def _append_plain(piece: str) -> None:
        if not piece:
            return
        if len(el) == 0:
            el.text = (el.text or "") + piece
        else:
            last_child = el[-1]
            last_child.tail = (last_child.tail or "") + piece

    def _append_text(chunk: str, span_tag: str | None) -> None:
        if not chunk:
            return
        normalized = chunk.replace("\r\n", "\n").replace("\r", "\n")
        lines = normalized.split("\n")
        if span_tag is not None:
            sub = etree.SubElement(el, span_tag)
            sub.text = lines[0]
            for line_part in lines[1:]:
                br = etree.SubElement(sub, "br")
                if line_part:
                    br.tail = line_part
            return
        _append_plain(lines[0])
        for line_part in lines[1:]:
            br = etree.SubElement(el, "br")
            if line_part:
                br.tail = line_part

    # Emit insertions at offset 0 before text
    if 0 in ins_by_pos:
        for _, child_el in ins_by_pos[0]:
            el.append(child_el)

    for idx in range(len(ordered_cuts) - 1):
        start = ordered_cuts[idx]
        end = ordered_cuts[idx + 1]
        if end > start:
            sp = _active_span_at(start)
            wrap_el = wrap_by_range.get((start, end))
            if wrap_el is not None:
                wrap_el.text = text[start:end]
                if sp is not None:
                    sub = etree.SubElement(el, sp.tag)
                    sub.append(wrap_el)
                else:
                    el.append(wrap_el)
            else:
                _append_text(text[start:end], sp.tag if sp else None)
        if end in ins_by_pos:
            for _, child_el in ins_by_pos[end]:
                el.append(child_el)

    # Remove redundant xmlns:epub on outer block element (declared on <html>)
    xml_str = etree.tostring(el, encoding="unicode")
    xml_str = xml_str.replace(f' xmlns:epub="{EPUB_NS}"', "")
    return xml_str


def _make_pill_anchor(
    *,
    css_class: str,
    anchor_id: str,
    href: str,
    label: str,
) -> etree._Element:
    """Create a touch-friendly `<a epub:type="noteref" role="doc-noteref">` pill."""
    a = etree.Element("a", nsmap={"epub": EPUB_NS})
    a.set("class", css_class)
    a.set("id", anchor_id)
    a.set("href", href)
    a.set(EPUB_TYPE_ATTR, "noteref")
    a.set("role", "doc-noteref")
    a.text = label
    return a


def _render_footnote_paragraphs_html(
    label: str,
    text: str,
    back_ref_ids: list[str],
) -> str:
    """Render footnote text into one or more well-formed `<p>` elements preserving newlines.

    - Blank lines (`\\n\\n`) split into separate `<p>` blocks inside `<aside epub:type="footnote">`.
    - Single newlines (`\\n`) inside a paragraph emit XHTML `<br/>` elements so verse/couplets
      do not collapse into spaces.
    """
    normalized = _clean_xml_text(text).replace("\r\n", "\n").replace("\r", "\n").strip()
    para_chunks = [p.strip() for p in re.split(r"\n\s*\n+", normalized) if p.strip()] or [""]
    rendered_paras: list[str] = []

    for idx, chunk in enumerate(para_chunks):
        p = etree.Element("p")
        lines = chunk.split("\n")
        if idx == 0:
            span = etree.SubElement(p, "span")
            span.set("class", "note-label")
            span.text = f"{_clean_xml_text(label)}."
            span.tail = f" {lines[0]}" if lines[0] else ""
        else:
            p.text = lines[0]

        for line_part in lines[1:]:
            br = etree.SubElement(p, "br")
            if line_part:
                br.tail = line_part

        if idx == len(para_chunks) - 1:
            for ref_id in back_ref_ids:
                if len(p) == 0:
                    p.text = (p.text or "") + " "
                else:
                    p[-1].tail = (p[-1].tail or "") + " "
                a = etree.SubElement(p, "a")
                a.set("class", "back-link")
                a.set("href", f"#{ref_id}")
                a.set("role", "doc-backlink")
                a.set("aria-label", "返回正文")
                a.text = "↩"

        rendered_paras.append(etree.tostring(p, encoding="unicode"))

    return "\n      ".join(rendered_paras)


def _prepare_xray_matching(
    entities: list[EntityRecord],
    *,
    book_title: str = "",
    skip_common_entities: bool = True,
    sitelinks_threshold: int = 80,
) -> tuple[
    list[EntityRecord],
    dict[str, list[tuple[EntityRecord, str]]],
    list[tuple[str, EntityRecord]],
]:
    """Prepare eligible X-Ray entities, filtering out household-name / `skip_xray` entries."""
    eligible: list[EntityRecord] = []
    for e in entities:
        if e.needs_arbitration or e.skip_xray:
            continue
        if skip_common_entities and is_common_knowledge_entity(
            e, book_title=book_title, sitelinks_threshold=sitelinks_threshold
        ):
            continue
        eligible.append(e)
    eligible.sort(key=lambda e: e.entity_id)

    node_pinned: dict[str, list[tuple[EntityRecord, str]]] = defaultdict(list)
    surface_owners: dict[str, set[str]] = defaultdict(set)
    ent_by_id = {e.entity_id: e for e in eligible}

    # Build surface ownership across ALL entities (including skip_xray / unresolved ones)
    # using case-folded keys so case differences ("Keita" vs "keita") never let a relative
    # hijack a skipped household figure's shared bare surname alias.
    form_display_by_key: dict[str, str] = {}
    for ent in entities:
        for form in ent.all_surface_forms():
            if len(form) >= 2:
                norm_key = form.casefold()
                surface_owners[norm_key].add(ent.entity_id)
                form_display_by_key.setdefault(norm_key, form)

    for ent in eligible:
        for occ in ent.occurrences:
            node_pinned[occ.node_id].append((ent, occ.surface))

    # Keep only surface forms that unambiguously identify a single eligible entity
    unambiguous_forms: list[tuple[str, EntityRecord]] = []
    for norm_key, owners in surface_owners.items():
        if len(owners) == 1:
            eid = next(iter(owners))
            if eid in ent_by_id:
                unambiguous_forms.append((form_display_by_key[norm_key], ent_by_id[eid]))
    # Longest surface forms first so "曼萨·穆萨·凯塔" matches before shorter aliases
    unambiguous_forms.sort(key=lambda pair: (-len(pair[0]), pair[1].entity_id))

    return eligible, node_pinned, unambiguous_forms


def _inject_xray_for_node(
    *,
    node: IRNode,
    text: str,
    ordinal: int,
    ch_id: str,
    ch_filename: str,
    ch_title: str,
    reappear_gap: int,
    node_pinned: dict[str, list[tuple[EntityRecord, str]]],
    unambiguous_forms: list[tuple[str, EntityRecord]],
    injected_in_chapter: set[str],
    last_injected_chapter: dict[str, int],
    wraps: list[tuple[int, int, etree._Element]],
    ch_xray_notes: list[_XRayNoteView],
    index_backlinks: dict[str, list[dict[str, str]]],
) -> int:
    """Wrap entity names directly in dashed-border `.xray-btn` anchors on first appearance."""
    occupied_ranges: list[tuple[int, int]] = []
    added = 0

    def _can_inject(ent: EntityRecord) -> bool:
        eid = ent.entity_id
        if eid in injected_in_chapter:
            return False
        if eid not in last_injected_chapter:
            return True
        if reappear_gap <= 0:
            return False
        return (ordinal - last_injected_chapter[eid]) > reappear_gap

    def _try_match(ent: EntityRecord, surface: str) -> bool:
        nonlocal added
        if not surface or not _can_inject(ent):
            return False
        search_pos = 0
        while search_pos <= len(text):
            m = trigger_matches_text(surface, text[search_pos:])
            if m is None:
                break
            start = search_pos + m.start()
            end = search_pos + m.end()
            if not any(not (end <= s or start >= e) for s, e in occupied_ranges):
                occupied_ranges.append((start, end))
                safe_eid = _safe_xml_id(ent.entity_id)
                ref_id = f"xref_{ch_id}_{safe_eid}"
                aside_id = f"xnote_{ch_id}_{safe_eid}"
                idx_anchor = f"idx_{safe_eid}"
                anchor = _make_pill_anchor(
                    css_class="xray-btn",
                    anchor_id=ref_id,
                    href=f"#{aside_id}",
                    label=text[start:end],
                )
                wraps.append((start, end, anchor))
                injected_in_chapter.add(ent.entity_id)
                last_injected_chapter[ent.entity_id] = ordinal
                added += 1
                summary_text = _clean_xml_text(ent.summary or ent.disambiguation_note or "")
                ch_xray_notes.append(
                    _XRayNoteView(
                        aside_id=aside_id,
                        canonical_name=_clean_xml_text(ent.canonical_name),
                        source_name=_clean_xml_text(ent.source_name),
                        lifespan=_clean_xml_text(ent.lifespan),
                        summary=summary_text,
                        back_ref_id=ref_id,
                        index_anchor_id=idx_anchor,
                    )
                )
                index_backlinks[ent.entity_id].append(
                    {
                        "href": f"{ch_filename}#{ref_id}",
                        "label": ch_title,
                    }
                )
                return True
            search_pos = start + 1
        return False

    for ent, pinned_surface in node_pinned.get(node.node_id, []):
        if not _try_match(ent, pinned_surface):
            for form in ent.all_surface_forms():
                if _try_match(ent, form):
                    break

    for surface, ent in unambiguous_forms:
        _try_match(ent, surface)

    return added


def compile_epub3(
    db: BookDB,
    book_id: str,
    output_path: Path | str,
    *,
    config: FolioConfig | None = None,
    inline_toc: bool | None = None,
    xray: bool | None = None,
    no_xray: bool | None = None,
    xray_mode: str | None = None,
    assets_dir: Path | None = None,
    run_validation: bool = True,
) -> CompileResult:
    """Compile a book from SQLite `BookIR` into a touch-friendly standard EPUB 3 file."""
    book_raw = db.get_book(book_id)
    if book_raw is None:
        raise ValueError(f"Book not found in SQLite: {book_id}")
    book = book_raw.model_copy(
        update={
            "title": _clean_xml_text(book_raw.title),
            "author": _clean_xml_text(book_raw.author),
            "language": _clean_xml_text(book_raw.language) or "zh",
            "publisher": _clean_xml_text(book_raw.publisher),
            "description": _clean_xml_text(book_raw.description),
            "identifier": _clean_xml_text(book_raw.identifier),
        }
    )

    emit_cfg = config.emit if config is not None else EmitConfig()
    xray_cfg = config.xray if config is not None else XRayConfig()
    use_inline_toc = emit_cfg.inline_toc if inline_toc is None else inline_toc
    if no_xray is True:
        xray_enabled = False
    elif xray is not None:
        xray_enabled = xray
    elif no_xray is False:
        xray_enabled = True
    else:
        xray_enabled = xray_cfg.enabled
    effective_xray_mode = xray_mode or xray_cfg.mode
    is_doc_mode = effective_xray_mode == "document"
    reappear_gap = xray_cfg.reappear_chapter_gap

    active_nodes = db.list_ir_nodes(book_id, include_stripped=False)
    entities = db.list_entities(book_id) if xray_enabled else []

    # Group nodes by chapter_idx
    chapters_by_idx: dict[int, list[IRNode]] = defaultdict(list)
    for node in active_nodes:
        chapters_by_idx[node.chapter_idx].append(node)

    if xray_enabled:
        eligible_entities, node_pinned, unambiguous_forms = _prepare_xray_matching(
            entities,
            book_title=book.title,
            skip_common_entities=(False if is_doc_mode else xray_cfg.skip_common_entities),
            sitelinks_threshold=xray_cfg.common_sitelinks_threshold,
        )
    else:
        eligible_entities, node_pinned, unambiguous_forms = [], {}, []

    env = Environment(
        loader=PackageLoader("folio.emit", "templates"),
        autoescape=True,
        keep_trailing_newline=True,
    )
    css_path = Path(__file__).parent / "templates" / "base.css"
    base_css_bytes = css_path.read_bytes()

    # Collect image assets referenced by cover or image nodes (strictly contained in assets_dir)
    images_by_name: dict[str, _ImageView] = {}
    if assets_dir is not None and assets_dir.is_dir():
        resolved_assets_root = assets_dir.resolve()

        def _safe_asset_file(raw_name: str) -> Path | None:
            if not raw_name or "/" in raw_name or "\\" in raw_name or ".." in raw_name:
                return None
            cand = (resolved_assets_root / raw_name).resolve()
            if not cand.is_relative_to(resolved_assets_root) or not cand.is_file():
                return None
            return cand

        if book.cover_path:
            cpath = _safe_asset_file(book.cover_path)
            if cpath is not None:
                images_by_name[book.cover_path] = _ImageView(
                    item_id="cover-image",
                    href=f"images/{book.cover_path}",
                    media_type=_guess_image_media_type(cpath),
                    source_path=cpath,
                    is_cover=True,
                )
        for node in active_nodes:
            if node.node_type == "image":
                src_name = str(node.rich_data.get("image_src") or "")
                if src_name and src_name not in images_by_name:
                    ipath = _safe_asset_file(src_name)
                    if ipath is not None:
                        images_by_name[src_name] = _ImageView(
                            item_id=f"img_{len(images_by_name) + 1:03d}",
                            href=f"images/{src_name}",
                            media_type=_guess_image_media_type(ipath),
                            source_path=ipath,
                            is_cover=False,
                        )

    # Track X-Ray restrained injection state across chapters
    last_injected_chapter: dict[str, int] = {}
    index_backlinks: dict[str, list[dict[str, str]]] = defaultdict(list)
    doc_chapter_refs: dict[str, list[dict[str, str]]] = defaultdict(list)
    doc_chapter_seen: dict[str, set[str]] = defaultdict(set)
    doc_debut_chapter_text: dict[str, str] = {}
    doc_debut_chapter_occ_surfaces: dict[str, set[str]] = defaultdict(set)
    unambiguous_by_eid: dict[str, list[str]] = defaultdict(list)
    for form, ent_u in unambiguous_forms:
        unambiguous_by_eid[ent_u.entity_id].append(form)
    total_fn_written = 0
    total_xray_pills = 0

    chapter_views: list[_ChapterView] = []
    ordered_ch_indices = sorted(chapters_by_idx.keys())
    emitted_ordinal = 0

    for ch_idx in ordered_ch_indices:
        ch_nodes = chapters_by_idx[ch_idx]
        body_nodes = [n for n in ch_nodes if n.node_type != "footnote_def"]
        fn_def_nodes = [n for n in ch_nodes if n.node_type == "footnote_def"]
        if not body_nodes:
            continue
        emitted_ordinal += 1
        ordinal = emitted_ordinal

        ch_id = f"ch_{ordinal:03d}"
        ch_filename = f"{ch_id}.xhtml"
        ch_href = f"xhtml/{ch_filename}"
        ch_anchor_id = f"sec_{ch_id}"

        # Determine chapter title
        first_heading = next((n for n in body_nodes if n.node_type == "heading"), None)
        ch_title = _clean_xml_text(
            first_heading.active_text.strip()
            if first_heading is not None and first_heading.active_text.strip()
            else (body_nodes[0].chapter_title or f"第 {ordinal} 章")
        )
        has_initial_heading = body_nodes[0].node_type == "heading"

        # Footnote definitions map for this chapter
        fn_defs_by_target: dict[str, IRNode] = {}
        for fn_node in fn_def_nodes:
            tid = str(
                fn_node.rich_data.get("footnote_target_id")
                or fn_node.source_anchor
                or fn_node.node_id
            )
            fn_defs_by_target[tid] = fn_node

        ch_footnotes: dict[str, _FootnoteView] = {}
        ch_footnote_order: list[str] = []
        ch_xray_notes: list[_XRayNoteView] = []
        injected_in_chapter: set[str] = set()
        fn_ref_counter = 0

        blocks_html: list[str] = []

        for node in body_nodes:
            if node.node_type == "hr":
                blocks_html.append("<hr/>")
                continue

            if node.node_type == "image":
                src_name = str(node.rich_data.get("image_src") or "")
                if src_name in images_by_name:
                    fig = etree.Element("figure")
                    img = etree.SubElement(fig, "img")
                    img.set("src", f"../images/{src_name}")
                    clean_alt = _clean_xml_text(
                        str(node.rich_data.get("image_alt") or node.active_text or "")
                    )
                    img.set("alt", clean_alt)
                    clean_cap = _clean_xml_text(node.active_text.strip())
                    if clean_cap:
                        cap = etree.SubElement(fig, "figcaption")
                        cap.text = clean_cap
                    blocks_html.append(etree.tostring(fig, encoding="unicode"))
                continue

            text = _clean_xml_text(node.active_text)
            if not text.strip() and not node.footnote_refs():
                continue

            insertions: list[tuple[int, int, etree._Element]] = []
            wraps: list[tuple[int, int, etree._Element]] = []

            # Resolve translated footnote placeholder offsets (`[[FN:1]]`) if present
            placeholder_offsets: dict[str, int] = {}
            if node.translated_text is not None and _FN_PLACEHOLDER_RE.search(text):
                rebuilt: list[str] = []
                last_idx = 0
                for m in _FN_PLACEHOLDER_RE.finditer(text):
                    rebuilt.append(text[last_idx : m.start()])
                    placeholder_offsets[m.group(1).strip()] = sum(len(p) for p in rebuilt)
                    last_idx = m.end()
                rebuilt.append(text[last_idx:])
                text = "".join(rebuilt)

            # 1. Compile original footnotes into touch-friendly solid-border `.fn-btn` pills
            for fn_ref in node.footnote_refs():
                fn_ref_counter += 1
                ref_id = f"fnref_{ch_id}_{fn_ref_counter}"
                safe_tid = _safe_xml_id(fn_ref.target_id)
                aside_id = f"fn_{ch_id}_{safe_tid}"
                pill = _make_pill_anchor(
                    css_class="fn-btn",
                    anchor_id=ref_id,
                    href=f"#{aside_id}",
                    label=_clean_xml_text(fn_ref.label),
                )
                if node.translated_text is not None:
                    # Never apply source-language char offset mid-word onto translated text
                    fn_offset = placeholder_offsets.get(fn_ref.label, len(text))
                else:
                    fn_offset = fn_ref.offset
                insertions.append((fn_offset, 1, pill))

                if aside_id not in ch_footnotes:
                    def_node = fn_defs_by_target.get(fn_ref.target_id)
                    fn_text = _clean_xml_text(
                        def_node.active_text if def_node is not None else f"注 {fn_ref.label}"
                    )
                    ch_footnotes[aside_id] = _FootnoteView(
                        aside_id=aside_id,
                        label=fn_ref.label,
                        text=fn_text,
                        back_ref_ids=[ref_id],
                    )
                    ch_footnote_order.append(aside_id)
                else:
                    ch_footnotes[aside_id].back_ref_ids.append(ref_id)

            # 2. Inline dashed-border X-Ray wrapping (first occurrence only, skips common figures)
            if node.node_type in {"paragraph", "blockquote", "list_item"} and eligible_entities:
                total_xray_pills += _inject_xray_for_node(
                    node=node,
                    text=text,
                    ordinal=ordinal,
                    ch_id=ch_id,
                    ch_filename=ch_filename,
                    ch_title=ch_title,
                    reappear_gap=reappear_gap,
                    node_pinned=node_pinned,
                    unambiguous_forms=unambiguous_forms,
                    injected_in_chapter=injected_in_chapter,
                    last_injected_chapter=last_injected_chapter,
                    wraps=wraps,
                    ch_xray_notes=ch_xray_notes,
                    index_backlinks=index_backlinks,
                )

            # Determine HTML block tag
            spans = node.inline_spans() if node.translated_text is None else []
            if node.node_type == "heading":
                lvl = min(max(node.level or 1, 1), 6)
                tag_name = f"h{lvl}"
                attrs = {"class": "chapter-title"} if (lvl == 1 and not blocks_html) else None
                blocks_html.append(
                    _build_inline_block_xml(
                        tag_name,
                        text,
                        spans=spans,
                        insertions=insertions,
                        wraps=wraps,
                        attrs=attrs,
                    )
                )
            elif node.node_type == "blockquote":
                inner_p = _build_inline_block_xml(
                    "p", text, spans=spans, insertions=insertions, wraps=wraps
                )
                blocks_html.append(f"<blockquote>{inner_p}</blockquote>")
            elif node.node_type == "list_item":
                inner_li = _build_inline_block_xml(
                    "li", text, spans=spans, insertions=insertions, wraps=wraps
                )
                blocks_html.append(f"<ul>{inner_li}</ul>")
            else:
                blocks_html.append(
                    _build_inline_block_xml(
                        "p", text, spans=spans, insertions=insertions, wraps=wraps
                    )
                )

        ordered_footnotes = [ch_footnotes[aid] for aid in ch_footnote_order]
        for fn_view in ordered_footnotes:
            fn_view.paragraphs_html = _render_footnote_paragraphs_html(
                fn_view.label,
                fn_view.text,
                fn_view.back_ref_ids,
            )
        total_fn_written += len(ordered_footnotes)

        # In document mode, track every chapter where each entity unambiguously appears so
        # the back-of-book index lets readers trace timelines without shared-alias misattribution.
        if is_doc_mode and eligible_entities:
            ch_text_blob = "\n".join(
                _clean_xml_text(n.active_text)
                for n in body_nodes
                if n.node_type in {"paragraph", "blockquote", "list_item", "heading"}
                and n.active_text.strip()
            )
            ch_node_ids = {n.node_id for n in body_nodes}
            for ent in eligible_entities:
                eid = ent.entity_id
                occ_here = [occ for occ in ent.occurrences if occ.node_id in ch_node_ids]
                if eid in injected_in_chapter:
                    doc_chapter_seen[eid].add(ch_filename)
                    if eid not in doc_debut_chapter_text:
                        doc_debut_chapter_text[eid] = ch_text_blob
                        doc_debut_chapter_occ_surfaces[eid].update(
                            o.surface.strip() for o in occ_here if o.surface
                        )
                    continue
                if ch_filename in doc_chapter_seen[eid]:
                    continue
                appears_here = bool(occ_here)
                if not appears_here and ch_text_blob:
                    appears_here = any(
                        trigger_matches_text(form, ch_text_blob) is not None
                        for form in unambiguous_by_eid.get(eid, [])
                    )
                if appears_here:
                    doc_chapter_seen[eid].add(ch_filename)
                    if eid not in doc_debut_chapter_text:
                        doc_debut_chapter_text[eid] = ch_text_blob
                        doc_debut_chapter_occ_surfaces[eid].update(
                            o.surface.strip() for o in occ_here if o.surface
                        )
                    doc_chapter_refs[eid].append(
                        {"href": f"{ch_filename}#{ch_anchor_id}", "label": ch_title}
                    )

        chapter_views.append(
            _ChapterView(
                item_id=ch_id,
                href=ch_href,
                filename=ch_filename,
                anchor_id=ch_anchor_id,
                title=ch_title,
                has_initial_heading=has_initial_heading,
                blocks_html=blocks_html,
                footnotes=ordered_footnotes,
                xray_notes=ch_xray_notes,
            )
        )

    # Prepare back-of-book X-Ray index chapter (only when X-Ray enabled & eligible entities exist)
    include_xray_index = xray_enabled and emit_cfg.include_xray_index and len(eligible_entities) > 0
    xray_index_meta: dict[str, str] | None = None
    xray_index_entries: list[dict[str, Any]] = []

    if include_xray_index:
        type_labels = DOC_ENTITY_TYPE_LABELS if is_doc_mode else ENTITY_TYPE_LABELS
        clean_index_title = _clean_xml_text(emit_cfg.xray_index_title)
        xray_index_meta = {
            "item_id": "xray_index",
            "href": "xhtml/xray_index.xhtml",
            "anchor_id": "sec_xray_index",
            "title": clean_index_title,
        }
        spoiler_guard = is_doc_mode and xray_cfg.spoiler_free
        for ent in sorted(eligible_entities, key=lambda e: (e.entity_type, e.canonical_name)):
            safe_eid = _safe_xml_id(ent.entity_id)
            combined_links = list(index_backlinks.get(ent.entity_id, []))
            if is_doc_mode:
                seen_files = {lnk["href"].split("#", 1)[0] for lnk in combined_links}
                for extra_lnk in doc_chapter_refs.get(ent.entity_id, []):
                    extra_file = extra_lnk["href"].split("#", 1)[0]
                    if extra_file not in seen_files:
                        combined_links.append(extra_lnk)
                        seen_files.add(extra_file)
                combined_links.sort(key=lambda lnk: lnk["href"].split("#", 1)[0])
            raw_aliases = [
                _clean_xml_text(a.strip())
                for a in ent.aliases
                if a.strip() and a.strip() != ent.canonical_name and a.strip() != ent.source_name
            ]
            if spoiler_guard:
                debut_blob = doc_debut_chapter_text.get(ent.entity_id, "")
                debut_occ = doc_debut_chapter_occ_surfaces.get(ent.entity_id, set())
                display_aliases = [
                    a
                    for a in raw_aliases
                    if a in debut_occ or (debut_blob and trigger_matches_text(a, debut_blob))
                ]
            else:
                display_aliases = raw_aliases
            xray_index_entries.append(
                {
                    "anchor_id": f"idx_{safe_eid}",
                    "canonical_name": _clean_xml_text(ent.canonical_name),
                    "source_name": _clean_xml_text(ent.source_name),
                    "aliases": display_aliases,
                    "lifespan": "" if is_doc_mode else _clean_xml_text(ent.lifespan),
                    "entity_type_label": type_labels.get(ent.entity_type, ent.entity_type),
                    "wikidata_qid": "" if is_doc_mode else _clean_xml_text(ent.wikidata_qid),
                    "summary": _clean_xml_text(ent.summary),
                    "disambiguation_note": (
                        "" if spoiler_guard else _clean_xml_text(ent.disambiguation_note)
                    ),
                    "backlinks": combined_links,
                }
            )

    # Render templates & verify strict XML well-formedness on every document
    strict_parser = etree.XMLParser(recover=False, resolve_entities=False)
    modified_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _render_xml(template_name: str, **ctx: Any) -> bytes:
        rendered = env.get_template(template_name).render(**ctx)
        raw = rendered.encode("utf-8")
        etree.fromstring(raw, parser=strict_parser)
        return raw

    container_bytes = _render_xml("container.xml.j2")
    opf_bytes = _render_xml(
        "content.opf.j2",
        book=book,
        modified_iso=modified_iso,
        images=list(images_by_name.values()),
        chapters=chapter_views,
        xray_index=xray_index_meta,
        inline_toc=use_inline_toc,
    )
    nav_bytes = _render_xml(
        "nav.xhtml.j2",
        book=book,
        toc_title="目录",
        chapters=chapter_views,
        xray_index=xray_index_meta,
    )

    rendered_chapters: list[tuple[str, bytes]] = []
    xray_href_for_chapter = "xray_index.xhtml" if xray_index_meta is not None else None
    for ch in chapter_views:
        ch_bytes = _render_xml(
            "chapter.xhtml.j2",
            book=book,
            chapter=ch,
            xray_index_href=xray_href_for_chapter,
        )
        rendered_chapters.append((f"OEBPS/{ch.href}", ch_bytes))

    xray_index_bytes: bytes | None = None
    if xray_index_meta is not None:
        xray_index_bytes = _render_xml(
            "xray_index.xhtml.j2",
            book=book,
            index_title=xray_index_meta["title"],
            anchor_id=xray_index_meta["anchor_id"],
            entries=xray_index_entries,
        )

    # Write EPUB 3 ZIP archive (mimetype MUST be first and ZIP_STORED)
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_file, "w") as zf:
        zf.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container_bytes, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/content.opf", opf_bytes, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/nav.xhtml", nav_bytes, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/styles/base.css", base_css_bytes, compress_type=zipfile.ZIP_DEFLATED)

        for img in images_by_name.values():
            zf.writestr(
                f"OEBPS/{img.href}",
                img.source_path.read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
            )

        for zip_member, ch_bytes in rendered_chapters:
            zf.writestr(zip_member, ch_bytes, compress_type=zipfile.ZIP_DEFLATED)

        if xray_index_bytes is not None and xray_index_meta is not None:
            zf.writestr(
                f"OEBPS/{xray_index_meta['href']}",
                xray_index_bytes,
                compress_type=zipfile.ZIP_DEFLATED,
            )

    validation_report: ValidationReport | None = None
    if run_validation:
        validation_report = validate_epub(out_file, expect_inline_toc=use_inline_toc)

    return CompileResult(
        epub_path=out_file,
        chapters_written=len(chapter_views),
        footnotes_written=total_fn_written,
        xray_pills_injected=total_xray_pills,
        xray_index_entries=len(xray_index_entries),
        xray_enabled=xray_enabled,
        xray_mode=effective_xray_mode,
        validation=validation_report,
    )
