"""EPUB 2 / EPUB 3 input adapter into SQLite BookIR with dead-TOC detection & stripping."""

from __future__ import annotations

import hashlib
import posixpath
import re
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urldefrag

from lxml import etree

from folio.core.db import BookDB
from folio.core.ir import BookRecord, FootnoteRef, InlineSpan, IRNode
from folio.core.validators import (
    CONTAINER_NS,
    DEFAULT_MAX_ZIP_ASSET_BYTES,
    EPUB_TYPE_ATTR,
    OPF_NS,
    XHTML_NS,
    ZipReadBudget,
    detect_dead_toc,
    safe_zip_read,
)

_WINDOWS_RESERVED_ASSET_NAMES: frozenset[str] = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)

DC_NS = "http://purl.org/dc/elements/1.1/"
XLINK_NS = "http://www.w3.org/1999/xlink"

BLOCK_TAGS = frozenset(
    {"h1", "h2", "h3", "h4", "h5", "h6", "p", "blockquote", "li", "hr", "figure", "img", "svg"}
)
HEADING_LEVELS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}


@dataclass
class IngestResult:
    """Summary returned after ingesting an EPUB into BookDB."""

    book: BookRecord
    total_nodes: int
    active_nodes: int
    stripped_nodes: int
    chapters: int
    footnotes: int
    images_extracted: int = 0
    dead_toc_entries: list[str] = field(default_factory=list)
    stripped_files: list[str] = field(default_factory=list)


def _local(tag: Any) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1].lower()


def _resolve_href(base_zip_path: str, href: str) -> tuple[str, str]:
    path_part, fragment = urldefrag(href)
    path_part = unquote(path_part)
    fragment = unquote(fragment)
    if not path_part:
        return base_zip_path, fragment
    base_dir = posixpath.dirname(base_zip_path)
    joined = posixpath.normpath(posixpath.join(base_dir, path_part))
    return joined.lstrip("./").lstrip("/"), fragment


def slugify_title(title: str, fallback: str = "book") -> str:
    """Produce a filesystem-safe deterministic slug preserving CJK or ASCII words."""
    cleaned = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", title.strip(), flags=re.UNICODE)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_-").lower()
    return cleaned[:64] if cleaned else fallback


def _parse_xhtml_bytes(raw: bytes) -> etree._Element:
    """Parse XHTML strictly first, falling back to forgiving XML/HTML parser for messy EPUB 2."""
    try:
        return etree.fromstring(
            raw, parser=etree.XMLParser(recover=False, resolve_entities=False, no_network=True)
        )
    except etree.XMLSyntaxError:
        return etree.fromstring(
            raw, parser=etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
        )


def _is_footnote_link(elem: etree._Element) -> bool:
    """Determine if an `<a>` element is a footnote reference (traditional `<sup>` or EPUB 3)."""
    href = (elem.get("href") or "").strip()
    if not href or href.startswith(("http://", "https://", "mailto:")):
        return False
    epub_type = (elem.get(EPUB_TYPE_ATTR) or "").split()
    if "noteref" in epub_type or elem.get("role") == "doc-noteref":
        return True
    parent = elem.getparent()
    if parent is not None and _local(parent.tag) == "sup":
        return True
    if any(_local(ch.tag) == "sup" for ch in elem):
        return True
    cls = (elem.get("class") or "").lower()
    if any(tok in cls for tok in ("footnote", "noteref", "fn-btn", "endnote")):
        return True
    _, frag = urldefrag(href)
    if frag and re.match(r"^(?:fn|note|endnote|footnote|n)[-_]?\d+", frag, re.IGNORECASE):
        text = "".join(elem.itertext()).strip()
        if len(text) <= 8:
            return True
    return False


def _extract_inline_content(
    elem: etree._Element,
    *,
    current_file: str,
    ref_counter: list[int],
    footnote_target_map: dict[tuple[str, str], str],
) -> tuple[str, list[FootnoteRef], list[InlineSpan]]:
    """Flatten a block element into plain text, footnote anchors, and inline em/strong spans."""
    parts: list[str] = []
    fn_refs: list[FootnoteRef] = []
    spans: list[InlineSpan] = []

    def current_len() -> int:
        return sum(len(p) for p in parts)

    def walk(node: etree._Element) -> None:
        tag = _local(node.tag)

        # Case 1: <sup> wrapping a footnote link -> extract as FootnoteRef, drop <sup>
        if tag == "sup":
            a_children = [ch for ch in node if _local(ch.tag) == "a" and _is_footnote_link(ch)]
            if a_children and not (node.text or "").strip():
                for a_el in a_children:
                    _record_fn_link(a_el)
                return

        # Case 2: <a> that is itself a footnote link
        if tag == "a" and _is_footnote_link(node):
            _record_fn_link(node)
            return

        # Case 3: <br/> -> newline
        if tag == "br":
            parts.append("\n")
            return

        span_tag: str | None = None
        if tag in {"em", "i"}:
            span_tag = "em"
        elif tag in {"strong", "b"}:
            span_tag = "strong"

        start_pos = current_len()
        if node.text:
            parts.append(node.text)
        for child in node:
            walk(child)
            if child.tail:
                parts.append(child.tail)
        end_pos = current_len()

        if span_tag is not None and end_pos > start_pos:
            spans.append(InlineSpan(start=start_pos, end=end_pos, tag=span_tag))  # type: ignore[arg-type]

    def _record_fn_link(a_el: etree._Element) -> None:
        href = a_el.get("href") or ""
        tgt_file, tgt_frag = _resolve_href(current_file, href)
        label = "".join(a_el.itertext()).strip().strip("[]()")
        if not label:
            label = str(ref_counter[0] + 1)
        ref_counter[0] += 1
        ref_id = a_el.get("id") or f"fnref_{ref_counter[0]}"
        norm_target_key = (tgt_file, tgt_frag)
        canonical_target_id = footnote_target_map.setdefault(
            norm_target_key,
            f"fn_{len(footnote_target_map) + 1}",
        )
        fn_refs.append(
            FootnoteRef(
                ref_id=ref_id,
                target_id=canonical_target_id,
                label=label,
                offset=current_len(),
            )
        )

    if elem.text:
        parts.append(elem.text)
    for child in elem:
        walk(child)
        if child.tail:
            parts.append(child.tail)

    raw_text = "".join(parts)
    # Build exact raw_pos -> cleaned_pos index projection while collapsing whitespace
    out_chars: list[str] = []
    pos_map: list[int] = [0] * (len(raw_text) + 1)
    in_ws = False
    started = False
    for idx, ch in enumerate(raw_text):
        pos_map[idx] = len(out_chars)
        if ch in " \t\r\n":
            if started and not in_ws:
                out_chars.append(" ")
                in_ws = True
        else:
            out_chars.append(ch)
            started = True
            in_ws = False
    # Strip trailing collapsed space if any
    if out_chars and out_chars[-1] == " ":
        out_chars.pop()
    pos_map[len(raw_text)] = len(out_chars)
    cleaned = "".join(out_chars)

    def _proj(raw_offset: int) -> int:
        clamped = max(0, min(len(raw_text), raw_offset))
        return min(len(cleaned), pos_map[clamped])

    for ref in fn_refs:
        ref.offset = _proj(ref.offset)

    projected_spans: list[InlineSpan] = []
    for sp in spans:
        s_new = _proj(sp.start)
        e_new = _proj(sp.end)
        if e_new > s_new:
            projected_spans.append(InlineSpan(start=s_new, end=e_new, tag=sp.tag))
    spans = projected_spans

    return cleaned, fn_refs, spans


def _is_footnote_def_element(
    elem: etree._Element,
    current_file: str,
    referenced_targets: set[tuple[str, str]],
) -> str | None:
    """Return element's id if this element is a footnote definition target."""
    elem_id = elem.get("id") or ""
    epub_type = (elem.get(EPUB_TYPE_ATTR) or "").split()
    if "footnote" in epub_type or elem.get("role") == "doc-footnote":
        return elem_id or None
    if elem_id and (current_file, elem_id) in referenced_targets:
        return elem_id
    return None


def _is_generated_inline_toc(
    doc: etree._Element,
    body: etree._Element,
    zip_path: str,
    guide_toc_hrefs: set[str],
    nav_hrefs: set[str],
) -> bool:
    """Detect generated clickable inline TOC pages (EPUB 3 nav or Calibre inline TOC)."""
    if zip_path in nav_hrefs:
        return True
    body_id = (body.get("id") or "").lower()
    if "calibre_generated_inline_toc" in body_id:
        return True
    if zip_path in guide_toc_hrefs:
        links = [el for el in body.iter() if _local(el.tag) == "a" and el.get("href")]
        if len(links) >= 3:
            return True
    # EPUB 3 <nav epub:type="toc"> standalone page
    for el in body.iter():
        if _local(el.tag) == "nav" and "toc" in (el.get(EPUB_TYPE_ATTR) or "").split():
            return True
    return False


def _extract_image_raw_href(el: etree._Element) -> str:
    """Read image reference from `<img>` (`src`) or SVG `<image>` (`xlink:href`/`href`)."""
    tag = _local(el.tag)
    if tag == "img":
        return (el.get("src") or "").strip()
    if tag == "image":
        return (el.get(f"{{{XLINK_NS}}}href") or el.get("href") or el.get("src") or "").strip()
    return ""


def _resolve_local_image(
    current_file: str,
    raw_src: str,
    image_href_to_local: dict[str, str],
    image_href_lower: dict[str, str],
) -> str | None:
    if not raw_src:
        return None
    img_href, _ = _resolve_href(current_file, raw_src)
    found = image_href_to_local.get(img_href)
    if found:
        return found
    return image_href_lower.get(img_href.lower())


def _extract_descendant_images(
    elem: etree._Element,
    *,
    current_file: str,
    image_href_to_local: dict[str, str],
    image_href_lower: dict[str, str],
) -> list[tuple[str, str, str]]:
    """Return `[(local_img, alt, caption), ...]` for all `<img>` and `<svg><image>` in `elem`."""
    results: list[tuple[str, str, str]] = []
    seen_el_ids: set[int] = set()
    fig_caption = ""
    if _local(elem.tag) == "figure":
        for ch in elem.iter():
            if _local(ch.tag) == "figcaption":
                fig_caption = re.sub(r"\s+", " ", "".join(ch.itertext())).strip()
                break

    for node in elem.iter():
        if id(node) in seen_el_ids:
            continue
        tag = _local(node.tag)
        if tag not in {"img", "image"}:
            continue
        seen_el_ids.add(id(node))
        raw_src = _extract_image_raw_href(node)
        local_img = _resolve_local_image(
            current_file, raw_src, image_href_to_local, image_href_lower
        )
        if not local_img:
            continue
        alt = (node.get("alt") or node.get("title") or "").strip()
        caption = fig_caption if (fig_caption and not results) else alt
        results.append((local_img, alt, caption))
    return results


def _is_cover_only_doc(
    body: etree._Element,
    zip_path: str,
    cover_guide_hrefs: set[str],
    *,
    spine_pos: int = 0,
    cover_image_href: str | None = None,
) -> bool:
    """Detect cover/titlepage wrapper XHTML WITHOUT discarding mid-book illustration plates."""
    text = "".join(body.itertext()).strip()
    if text:
        return False
    if zip_path in cover_guide_hrefs:
        return True
    if spine_pos > 0:
        return False
    img_hrefs: list[str] = []
    for el in body.iter():
        if _local(el.tag) in {"img", "image"}:
            raw = _extract_image_raw_href(el)
            if raw:
                resolved, _ = _resolve_href(zip_path, raw)
                img_hrefs.append(resolved)
    if not img_hrefs:
        return False
    if cover_image_href and all(h == cover_image_href for h in img_hrefs):
        return True
    low = zip_path.lower()
    return "cover" in low or "titlepage" in low


def _extract_chapter_blocks(
    container_el: etree._Element,
    *,
    book_id: str,
    chapter_idx: int,
    chapter_id: str,
    chapter_title: str,
    href: str,
    referenced_fn_targets: set[tuple[str, str]],
    footnote_target_map: dict[tuple[str, str], str],
    image_href_to_local: dict[str, str],
    image_href_lower: dict[str, str],
    ref_counter: list[int],
    chapter_referenced_targets: list[tuple[str, str]],
    nodes: list[IRNode],
    counters: list[int],
) -> None:
    """Recursively emit IRNode blocks for a chapter (`counters = [seq, chapter_node_count]`)."""

    def _emit_image(local_img: str, alt: str, caption: str) -> None:
        counters[0] += 1
        counters[1] += 1
        nodes.append(
            IRNode(
                node_id=f"{chapter_id}_n{counters[1]:04d}",
                book_id=book_id,
                chapter_idx=chapter_idx,
                chapter_id=chapter_id,
                chapter_title=chapter_title,
                seq=counters[0],
                node_type="image",
                text=caption,
                rich_data={"image_src": local_img, "image_alt": alt},
                source_file=href,
            )
        )

    def _emit_loose_text(raw_txt: str | None) -> None:
        cleaned = re.sub(r"\s+", " ", (raw_txt or "")).strip()
        if not cleaned:
            return
        counters[0] += 1
        counters[1] += 1
        nodes.append(
            IRNode(
                node_id=f"{chapter_id}_n{counters[1]:04d}",
                book_id=book_id,
                chapter_idx=chapter_idx,
                chapter_id=chapter_id,
                chapter_title=chapter_title,
                seq=counters[0],
                node_type="paragraph",
                text=cleaned,
                source_file=href,
            )
        )

    _emit_loose_text(container_el.text)
    for child in container_el:
        tag = _local(child.tag)
        if not tag:
            _emit_loose_text(child.tail)
            continue

        if _is_footnote_def_element(child, href, referenced_fn_targets) is not None:
            _emit_loose_text(child.tail)
            continue

        if tag == "section" and "footnotes" in (child.get(EPUB_TYPE_ATTR) or "").split():
            _emit_loose_text(child.tail)
            continue

        if tag in {"div", "section", "article", "main", "ul", "ol", "aside", "a"}:
            has_block_child = any(
                _local(gc.tag) in BLOCK_TAGS
                or _local(gc.tag) in {"div", "section", "article", "main", "ul", "ol", "aside"}
                for gc in child
            )
            if has_block_child:
                _extract_chapter_blocks(
                    child,
                    book_id=book_id,
                    chapter_idx=chapter_idx,
                    chapter_id=chapter_id,
                    chapter_title=chapter_title,
                    href=href,
                    referenced_fn_targets=referenced_fn_targets,
                    footnote_target_map=footnote_target_map,
                    image_href_to_local=image_href_to_local,
                    image_href_lower=image_href_lower,
                    ref_counter=ref_counter,
                    chapter_referenced_targets=chapter_referenced_targets,
                    nodes=nodes,
                    counters=counters,
                )
                _emit_loose_text(child.tail)
                continue
            tag = "p"

        if tag == "hr":
            counters[0] += 1
            counters[1] += 1
            nodes.append(
                IRNode(
                    node_id=f"{chapter_id}_n{counters[1]:04d}",
                    book_id=book_id,
                    chapter_idx=chapter_idx,
                    chapter_id=chapter_id,
                    chapter_title=chapter_title,
                    seq=counters[0],
                    node_type="hr",
                    text="",
                    source_file=href,
                )
            )
            _emit_loose_text(child.tail)
            continue

        if tag in {"figure", "img", "svg"}:
            imgs = _extract_descendant_images(
                child,
                current_file=href,
                image_href_to_local=image_href_to_local,
                image_href_lower=image_href_lower,
            )
            for local_img, alt, caption in imgs:
                _emit_image(local_img, alt, caption)
            _emit_loose_text(child.tail)
            continue

        if tag not in BLOCK_TAGS:
            _emit_loose_text(child.tail)
            continue

        embedded_imgs = _extract_descendant_images(
            child,
            current_file=href,
            image_href_to_local=image_href_to_local,
            image_href_lower=image_href_lower,
        )

        text, fn_refs, spans = _extract_inline_content(
            child,
            current_file=href,
            ref_counter=ref_counter,
            footnote_target_map=footnote_target_map,
        )
        if not text and not fn_refs:
            for local_img, alt, caption in embedded_imgs:
                _emit_image(local_img, alt, caption)
            _emit_loose_text(child.tail)
            continue

        for fn_ref in fn_refs:
            for key, cid in footnote_target_map.items():
                if cid == fn_ref.target_id and key not in chapter_referenced_targets:
                    chapter_referenced_targets.append(key)

        level = HEADING_LEVELS.get(tag, 0)
        if level > 0:
            node_type = "heading"
        elif tag == "blockquote":
            node_type = "blockquote"
        elif tag == "li":
            node_type = "list_item"
        else:
            node_type = "paragraph"

        rich: dict[str, Any] = {}
        if fn_refs:
            rich["footnote_refs"] = [r.model_dump() for r in fn_refs]
        if spans:
            rich["spans"] = [s.model_dump() for s in spans]

        counters[0] += 1
        counters[1] += 1
        nodes.append(
            IRNode(
                node_id=f"{chapter_id}_n{counters[1]:04d}",
                book_id=book_id,
                chapter_idx=chapter_idx,
                chapter_id=chapter_id,
                chapter_title=chapter_title,
                seq=counters[0],
                node_type=node_type,  # type: ignore[arg-type]
                level=level,
                text=text,
                rich_data=rich,
                source_file=href,
                source_anchor=child.get("id") or "",
            )
        )
        for local_img, alt, caption in embedded_imgs:
            _emit_image(local_img, alt, caption)
        _emit_loose_text(child.tail)


def ingest_epub(
    epub_path: Path | str,
    db: BookDB,
    *,
    book_slug: str | None = None,
    assets_dir: Path | None = None,
) -> IngestResult:
    """Parse an EPUB 2/3 file into SQLite `BookIR`, stripping dead/duplicate TOC pages."""
    src_path = Path(epub_path).resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"EPUB not found: {src_path}")

    budget = ZipReadBudget()
    try:
        zf_ctx = zipfile.ZipFile(src_path, "r")
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid EPUB ZIP archive: {src_path} ({exc})") from exc

    with zf_ctx as zf:
        name_set = set(zf.namelist())
        if "META-INF/container.xml" not in name_set:
            raise ValueError(f"Invalid EPUB (missing META-INF/container.xml): {src_path}")

        container = _parse_xhtml_bytes(
            safe_zip_read(zf, "META-INF/container.xml", budget=budget)
        )
        rootfile = container.find(f".//{{{CONTAINER_NS}}}rootfile")
        if rootfile is None or not rootfile.get("full-path"):
            raise ValueError(f"Invalid container.xml in {src_path}")
        opf_path = rootfile.get("full-path", "").lstrip("/")
        if opf_path not in name_set:
            raise ValueError(
                f"Invalid EPUB (OPF declared in container.xml missing: {opf_path!r}): {src_path}"
            )
        opf = _parse_xhtml_bytes(safe_zip_read(zf, opf_path, budget=budget))

        # --- Extract metadata ---
        def _dc(tag: str, default: str = "") -> str:
            el = opf.find(f".//{{{DC_NS}}}{tag}")
            return (
                "".join(el.itertext()).strip()
                if el is not None and "".join(el.itertext()).strip()
                else default
            )

        title = _dc("title", src_path.stem)
        author = _dc("creator", "")
        language = _dc("language", "zh")
        publisher = _dc("publisher", "")
        description = _dc("description", "")
        identifier = _dc("identifier", f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, str(src_path))}")

        slug = book_slug or slugify_title(title, fallback=slugify_title(src_path.stem))
        book_id = hashlib.sha1(f"{slug}:{src_path.name}".encode()).hexdigest()[:16]

        # --- Manifest & spine ---
        manifest: dict[str, dict[str, str]] = {}
        nav_hrefs: set[str] = set()
        cover_item_id: str | None = None

        for meta in opf.findall(f".//{{{OPF_NS}}}metadata/{{{OPF_NS}}}meta"):
            if meta.get("name") == "cover" and meta.get("content"):
                cover_item_id = meta.get("content")

        for item in opf.findall(f".//{{{OPF_NS}}}manifest/{{{OPF_NS}}}item"):
            iid = item.get("id", "")
            href, _ = _resolve_href(opf_path, item.get("href", ""))
            mtype = item.get("media-type", "")
            props = (item.get("properties") or "").split()
            manifest[iid] = {"href": href, "media_type": mtype, "properties": " ".join(props)}
            if "nav" in props:
                nav_hrefs.add(href)
            if "cover-image" in props:
                cover_item_id = iid

        guide_toc_hrefs: set[str] = set()
        cover_guide_hrefs: set[str] = set()
        for ref in opf.findall(f".//{{{OPF_NS}}}guide/{{{OPF_NS}}}reference"):
            rtype = (ref.get("type") or "").lower()
            href, _ = _resolve_href(opf_path, ref.get("href", ""))
            if rtype == "toc":
                guide_toc_hrefs.add(href)
            elif rtype == "cover":
                cover_guide_hrefs.add(href)

        # Save cover & image assets if assets_dir provided (disambiguating duplicate basenames)
        saved_cover: str | None = None
        cover_image_href: str | None = None
        image_href_to_local: dict[str, str] = {}
        image_href_lower: dict[str, str] = {}
        used_asset_names: set[str] = set()
        if assets_dir is not None:
            assets_dir.mkdir(parents=True, exist_ok=True)
            resolved_assets_root = assets_dir.resolve()
            for iid, info in manifest.items():
                if info["media_type"].startswith("image/") and info["href"] in name_set:
                    img_name = posixpath.basename(info["href"])
                    safe_name = re.sub(r"[^\w.\-]+", "_", img_name).strip(".")
                    base_stem = safe_name.split(".", 1)[0].lower() if safe_name else ""
                    if (
                        not safe_name
                        or safe_name in {".", ".."}
                        or ".." in safe_name
                        or base_stem in _WINDOWS_RESERVED_ASSET_NAMES
                    ):
                        digest8 = hashlib.sha1(info["href"].encode("utf-8")).hexdigest()[:8]
                        safe_name = f"img_{digest8}.png"
                    if safe_name in used_asset_names:
                        h6 = hashlib.sha1(info["href"].encode("utf-8")).hexdigest()[:6]
                        safe_name = f"{h6}_{safe_name}"
                    used_asset_names.add(safe_name)
                    out_img = (resolved_assets_root / safe_name).resolve()
                    if not out_img.is_relative_to(resolved_assets_root):
                        raise ValueError(f"Unsafe EPUB image filename: {img_name!r}")
                    out_img.write_bytes(
                        safe_zip_read(
                            zf,
                            info["href"],
                            max_bytes=DEFAULT_MAX_ZIP_ASSET_BYTES,
                            budget=budget,
                        )
                    )
                    image_href_to_local[info["href"]] = safe_name
                    image_href_lower[info["href"].lower()] = safe_name
                    if iid == cover_item_id:
                        saved_cover = safe_name
                        cover_image_href = info["href"]

        spine_hrefs: list[str] = []
        for itemref in opf.findall(f".//{{{OPF_NS}}}spine/{{{OPF_NS}}}itemref"):
            iid = itemref.get("idref", "")
            if iid in manifest and manifest[iid]["media_type"] == "application/xhtml+xml":
                href = manifest[iid]["href"]
                if href in name_set:
                    spine_hrefs.append(href)

        # Pre-parse all spine XHTML documents & gather all IDs + footnote reference targets
        parsed_spine: list[tuple[str, etree._Element]] = []
        ids_by_file: dict[str, set[str]] = {}
        referenced_fn_targets: set[tuple[str, str]] = set()

        for href in spine_hrefs:
            doc = _parse_xhtml_bytes(safe_zip_read(zf, href, budget=budget))
            parsed_spine.append((href, doc))
            f_ids: set[str] = set()
            for el in doc.iter():
                if el.get("id"):
                    f_ids.add(el.get("id", ""))
                if _local(el.tag) == "a" and _is_footnote_link(el):
                    tf, tfrag = _resolve_href(href, el.get("href", ""))
                    if tfrag:
                        referenced_fn_targets.add((tf, tfrag))
            ids_by_file[href] = f_ids

        # Front 15% window for dead-TOC & generated-TOC detection
        front_window = max(1, int(len(parsed_spine) * 0.15 + 0.9999)) if parsed_spine else 0

        dead_toc_entries: list[str] = []
        stripped_files: list[str] = []
        nodes: list[IRNode] = []
        seq = 0
        chapter_idx = 0
        footnote_target_map: dict[tuple[str, str], str] = {}
        # Pre-populate deterministic canonical target IDs for all footnote targets
        for tgt in sorted(referenced_fn_targets):
            footnote_target_map[tgt] = f"fn_{len(footnote_target_map) + 1}"

        # Collect footnote definitions across all files (in-chapter and separate endnotes)
        global_fn_defs: dict[tuple[str, str], str] = {}
        for href, doc in parsed_spine:
            body = doc.find(f".//{{{XHTML_NS}}}body")
            if body is None:
                body = doc.find(".//body")
            if body is None:
                continue
            for el in body.iter():
                fn_id = _is_footnote_def_element(el, href, referenced_fn_targets)
                if fn_id:
                    # Remove back-link symbols from footnote definition text
                    el_copy = etree.fromstring(
                        etree.tostring(el),
                        parser=etree.XMLParser(
                            recover=True, resolve_entities=False, no_network=True
                        ),
                    )
                    for a_ch in list(el_copy.iter()):
                        if _local(a_ch.tag) == "a":
                            a_txt = "".join(a_ch.itertext()).strip()
                            if (
                                a_txt in {"↩", "↑", "←", "back", "返回", "回正文"}
                                or "back" in (a_ch.get("class") or "").lower()
                            ):
                                parent = a_ch.getparent()
                                if parent is not None:
                                    parent.remove(a_ch)
                    fn_text = re.sub(r"\s+", " ", "".join(el_copy.itertext())).strip()
                    if fn_text:
                        global_fn_defs[(href, fn_id)] = fn_text

        for spine_pos, (href, doc) in enumerate(parsed_spine):
            body = doc.find(f".//{{{XHTML_NS}}}body")
            if body is None:
                body = doc.find(".//body")
            if body is None:
                continue

            if _is_cover_only_doc(
                body,
                href,
                cover_guide_hrefs,
                spine_pos=spine_pos,
                cover_image_href=cover_image_href,
            ):
                continue

            title_el = doc.find(f".//{{{XHTML_NS}}}title")
            if title_el is None:
                title_el = doc.find(".//title")
            doc_title = "".join(title_el.itertext()).strip() if title_el is not None else ""

            headings = [
                re.sub(r"\s+", " ", "".join(el.itertext())).strip()
                for el in body.iter()
                if _local(el.tag) in HEADING_LEVELS
            ]
            headings = [h for h in headings if h]

            # Gather leaf text lines for dead TOC detection
            leaf_lines = [
                re.sub(r"\s+", " ", "".join(el.itertext())).strip()
                for el in body.iter()
                if _local(el.tag) in {"p", "li", "div", "h1", "h2", "h3"}
                and not any(_local(ch.tag) in {"p", "li", "div"} for ch in el)
            ]
            leaf_lines = [ln for ln in leaf_lines if ln]

            is_front = spine_pos < front_window

            # 1. Check generated inline TOC (nav.xhtml / calibre_generated_inline_toc)
            if is_front and _is_generated_inline_toc(doc, body, href, guide_toc_hrefs, nav_hrefs):
                stripped_files.append(href)
                seq += 1
                nodes.append(
                    IRNode(
                        node_id=f"strip_{seq:04d}",
                        book_id=book_id,
                        chapter_idx=0,
                        chapter_id="front_toc",
                        chapter_title=doc_title or "Table of Contents",
                        seq=seq,
                        node_type="generated_toc",
                        text="\n".join(leaf_lines),
                        source_file=href,
                        is_stripped=True,
                        strip_reason="generated_toc",
                        status="stripped",
                    )
                )
                continue

            # 2. Check unclickable print-book dead TOC in front 15%
            if is_front:
                valid_links = 0
                for a_el in body.iter():
                    if _local(a_el.tag) != "a" or not a_el.get("href"):
                        continue
                    tf, tfrag = _resolve_href(href, a_el.get("href", ""))
                    if tf in name_set and (not tfrag or tfrag in ids_by_file.get(tf, set())):
                        valid_links += 1
                entry_blocks = sum(
                    1
                    for el in body.iter()
                    if _local(el.tag) in {"p", "li"} and "".join(el.itertext()).strip()
                )
                is_dead, reason, extracted_titles = detect_dead_toc(
                    doc_title=doc_title,
                    headings=headings,
                    lines=leaf_lines,
                    valid_internal_links=valid_links,
                    total_entry_blocks=entry_blocks,
                )
                if is_dead:
                    stripped_files.append(href)
                    dead_toc_entries.extend(extracted_titles)
                    for ln in leaf_lines:
                        seq += 1
                        nodes.append(
                            IRNode(
                                node_id=f"strip_{seq:04d}",
                                book_id=book_id,
                                chapter_idx=0,
                                chapter_id="dead_toc",
                                chapter_title=headings[0] if headings else (doc_title or "目录"),
                                seq=seq,
                                node_type="dead_toc",
                                text=ln,
                                source_file=href,
                                is_stripped=True,
                                strip_reason=reason,
                                status="stripped",
                            )
                        )
                    continue

            # 3. Extract active chapter nodes
            chapter_idx += 1
            chapter_id = f"ch{chapter_idx:03d}"
            chapter_title = headings[0] if headings else (doc_title or f"第 {chapter_idx} 章")
            ref_counter = [0]
            chapter_referenced_targets: list[tuple[str, str]] = []
            seen_chapter_fn_ids: set[str] = set()
            chapter_node_count = 0

            counters = [seq, chapter_node_count]
            _extract_chapter_blocks(
                body,
                book_id=book_id,
                chapter_idx=chapter_idx,
                chapter_id=chapter_id,
                chapter_title=chapter_title,
                href=href,
                referenced_fn_targets=referenced_fn_targets,
                footnote_target_map=footnote_target_map,
                image_href_to_local=image_href_to_local,
                image_href_lower=image_href_lower,
                ref_counter=ref_counter,
                chapter_referenced_targets=chapter_referenced_targets,
                nodes=nodes,
                counters=counters,
            )
            seq, chapter_node_count = counters[0], counters[1]

            # Emit resolved footnote definitions referenced by this chapter
            for target_key in chapter_referenced_targets:
                canonical_fn_id = footnote_target_map[target_key]
                if canonical_fn_id in seen_chapter_fn_ids:
                    continue
                seen_chapter_fn_ids.add(canonical_fn_id)
                fn_body_text = global_fn_defs.get(target_key, f"原注 {target_key[1]}")
                seq += 1
                chapter_node_count += 1
                nodes.append(
                    IRNode(
                        node_id=f"{chapter_id}_fn_{canonical_fn_id}",
                        book_id=book_id,
                        chapter_idx=chapter_idx,
                        chapter_id=chapter_id,
                        chapter_title=chapter_title,
                        seq=seq,
                        node_type="footnote_def",
                        text=fn_body_text,
                        rich_data={
                            "footnote_target_id": canonical_fn_id,
                            "source_target_file": target_key[0],
                            "source_target_anchor": target_key[1],
                        },
                        source_file=target_key[0],
                        source_anchor=target_key[1],
                    )
                )

            if chapter_node_count == 0:
                chapter_idx -= 1

        images_extracted = sum(
            1 for n in nodes if not n.is_stripped and n.node_type == "image"
        )

        # Save book + nodes into SQLite BookIR
        book = BookRecord(
            book_id=book_id,
            slug=slug,
            title=title,
            author=author,
            language=language,
            publisher=publisher,
            description=description,
            identifier=identifier,
            source_path=str(src_path),
            source_format="epub",
            cover_path=saved_cover,
            dead_toc_entries=dead_toc_entries,
            metadata={
                "source_spine_count": len(parsed_spine),
                "stripped_files": stripped_files,
                "source_images_in_manifest": len(image_href_to_local),
                "extracted_image_nodes": images_extracted,
            },
        )
        db.upsert_book(book)
        db.clear_ir_nodes(book_id)
        db.upsert_ir_nodes(nodes)

        active_count = sum(1 for n in nodes if not n.is_stripped)
        stripped_count = sum(1 for n in nodes if n.is_stripped)
        footnote_count = sum(
            1 for n in nodes if not n.is_stripped and n.node_type == "footnote_def"
        )

        return IngestResult(
            book=book,
            total_nodes=len(nodes),
            active_nodes=active_count,
            stripped_nodes=stripped_count,
            chapters=chapter_idx,
            footnotes=footnote_count,
            images_extracted=images_extracted,
            dead_toc_entries=dead_toc_entries,
            stripped_files=stripped_files,
        )
