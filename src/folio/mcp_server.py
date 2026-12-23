"""FastMCP stdio server for folio with 10 model tools, 6 app-only UI tools, and MCP Apps views."""

from __future__ import annotations

import base64
import hashlib
import html
import json
import os
import uuid
from pathlib import Path
from typing import Any, Literal

try:
    from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]
except ModuleNotFoundError:
    from mcp.server.mcpserver import MCPServer as FastMCP  # type: ignore[no-redef]

from folio.core.config import (
    ANTIGRAVITY_AVAILABLE_MODELS,
    PRESET_SLOTS,
    RESTRICTED_WORKSPACE_KEYS,
    SLOT_NAMES,
    ConfigError,
    EmitConfig,
    FolioConfig,
    LLMConfig,
    OCRConfig,
    PresetName,
    QAConfig,
    SlotsConfig,
    TranslateConfig,
    XRayConfig,
    XRayMode,
    build_dir_for_book,
    default_cache_dir,
    default_global_config_path,
    resolve_config,
)
from folio.core.db import BookDB
from folio.core.ir import BookRecord, EntityRecord
from folio.core.validators import GuardrailViolationError
from folio.emit.epub3 import compile_epub3
from folio.ingest.digital_pdf import ingest_digital_pdf
from folio.ingest.epub_in import ingest_epub, slugify_title
from folio.ingest.ocr import (
    PPOCRv6WeightsSpec,
    RapidOCRLiteEngine,
    fetch_ocr_fallback_queue,
)
from folio.ingest.scan_pdf import (
    CropSpec,
    ingest_scan_pdf,
    preview_crop,
    sample_pdf_pages,
)
from folio.qa import commit_visual_qa_review, run_reader_qa
from folio.qa.runtime import BrowserPreference
from folio.xray.batches import commit_batch, fetch_batch
from folio.xray.disambiguate import (
    disambiguate_book_entities,
    export_entities_yaml,
    extract_surname_key,
)
from folio.xray.wikidata import WikidataClient, enrich_book_entities

SETTINGS_URI = "ui://folio/settings.html"
WORKBENCH_URI = "ui://folio/workbench.html"
STATUS_CARD_URI = "ui://folio/status_card.html"

MCP_APP_MIME = "text/html;profile=mcp-app"

INLINE_STATUS_META: dict[str, Any] = {
    "ui": {"resourceUri": STATUS_CARD_URI},
}

SETTINGS_GLOBAL_META: dict[str, Any] = {
    "ui": {"visibility": ["app"]},
}

WORKBENCH_PANE_META: dict[str, Any] = {
    "ui": {"resourceUri": WORKBENCH_URI},
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "Folio", "hideFloatingComposer": True},
        ],
    },
}

WORKBENCH_PREVIEW_META: dict[str, Any] = {
    "ui": {"resourceUri": WORKBENCH_URI},
}

APP_ONLY_META: dict[str, Any] = {
    "ui": {"visibility": ["app"]},
}

MCPTaskType = Literal[
    "clean_patch",
    "ocr_fallback",
    "entity_extract",
    "entity_arbiter",
    "xray_cards",
    "translate",
    "repair_translation",
]


def _latest_folio_source_mtime() -> float:
    """Return the latest mtime across `src/folio/**/*.py` to detect stale MCP workers."""
    pkg_root = Path(__file__).resolve().parent
    latest = 0.0
    try:
        for py_file in pkg_root.rglob("*.py"):
            try:
                mt = py_file.stat().st_mtime
                if mt > latest:
                    latest = mt
            except OSError:
                continue
    except OSError:
        return 0.0
    return latest


def _resolve_ui_dir() -> Path:
    env_dir = os.environ.get("FOLIO_UI_DIR")
    if env_dir:
        p = Path(env_dir)
        if p.is_dir():
            return p
    plugin_root = os.environ.get("PLUGIN_ROOT")
    if plugin_root:
        p = Path(plugin_root) / "ui"
        if p.is_dir():
            return p
    repo_ui = Path(__file__).resolve().parents[2] / "antigravity" / "ui"
    return repo_ui


def _read_ui_html(filename: str) -> str:
    path = _resolve_ui_dir() / filename
    if not path.is_file():
        safe_name = html.escape(filename)
        return (
            "<!DOCTYPE html><html><head><meta charset='utf-8'/>"
            f"<title>Folio UI missing</title></head><body><p>Missing UI asset: {safe_name}</p>"
            "</body></html>"
        )
    return path.read_text(encoding="utf-8")


def _is_unc_path(raw: str) -> bool:
    stripped = raw.strip()
    return stripped.startswith("\\\\") or stripped.startswith("//")


def _resolve_workspace(workspace: str) -> Path:
    if _is_unc_path(workspace):
        raise ValueError(f"Refusing UNC network path as workspace: {workspace!r}")
    ws = Path(workspace).resolve()
    allowed_env = os.environ.get("FOLIO_ALLOWED_WORKSPACES", "").strip()
    if allowed_env:
        allowed_roots = [
            Path(p.strip()).expanduser().resolve()
            for p in allowed_env.split(os.pathsep)
            if p.strip()
        ]
        if allowed_roots and not any(ws.is_relative_to(root) for root in allowed_roots):
            raise ValueError(
                f"Workspace {ws} is outside FOLIO_ALLOWED_WORKSPACES"
            )
    return ws


def _open_book(workspace: str, slug: str) -> tuple[BookDB, Path, BookRecord]:
    ws = _resolve_workspace(workspace)
    bdir = build_dir_for_book(ws, slug)
    db_path = bdir / "book.sqlite"
    if not db_path.is_file():
        raise FileNotFoundError(f"BookIR SQLite not found for slug {slug!r}: {db_path}")
    db = BookDB(db_path)
    book = db.get_book_by_slug(slug)
    if book is None:
        db.close()
        raise ValueError(f"Book slug {slug!r} not found in {db_path}")
    return db, bdir, book


def _toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(_toml_value(item) for item in val) + "]"
    if val is None:
        return '""'
    escaped = (
        str(val)
        .replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\r", "\\r")
        .replace("\n", "\\n")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def _safe_workspace_path(workspace: Path, raw_path: str, *, label: str) -> Path:
    """Resolve `raw_path` and verify it stays strictly within `workspace` (no UNC paths)."""
    if _is_unc_path(raw_path):
        raise ValueError(f"Refusing UNC network path for {label}: {raw_path!r}")
    ws = workspace.resolve()
    candidate = Path(raw_path)
    resolved = candidate.resolve() if candidate.is_absolute() else (ws / candidate).resolve()
    if not resolved.is_relative_to(ws):
        raise ValueError(f"{label} {raw_path!r} escapes workspace {ws}")
    return resolved


def _safe_global_config_path(workspace: Path, global_config_path: str | None) -> Path:
    """Allow only default `~/.config/folio/config.toml` or paths inside `workspace`."""
    default_path = default_global_config_path().resolve()
    if global_config_path is None:
        return default_path
    if _is_unc_path(global_config_path):
        raise ValueError(
            f"Refusing UNC network path for global_config_path: {global_config_path!r}"
        )
    ws = workspace.resolve()
    cand_raw = Path(global_config_path)
    candidate = cand_raw.resolve() if cand_raw.is_absolute() else (ws / cand_raw).resolve()
    if candidate == default_path or candidate.is_relative_to(ws):
        return candidate
    raise ValueError(
        f"Refusing to access global_config_path outside workspace or ~/.config/folio: {candidate}"
    )


def _serialize_config_toml(cfg: FolioConfig, *, include_restricted: bool = True) -> str:
    lines: list[str] = [
        f"preset = {_toml_value(cfg.preset)}",
        "",
        "[slots]",
    ]
    for slot_name in SLOT_NAMES:
        route = cfg.slots.get(slot_name)
        lines.append(f"{slot_name} = {_toml_value(route.spec)}")

    lines.extend(
        [
            "",
            "[ocr]",
            f"dpi = {_toml_value(cfg.ocr.dpi)}",
            f"confidence_threshold = {_toml_value(cfg.ocr.confidence_threshold)}",
            f"furigana_width_ratio = {_toml_value(cfg.ocr.furigana_width_ratio)}",
            f"model_family = {_toml_value(cfg.ocr.model_family)}",
            f"expected_license = {_toml_value(cfg.ocr.expected_license)}",
            f"use_cls = {_toml_value(cfg.ocr.use_cls)}",
            f"enable_cpu_mem_arena = {_toml_value(cfg.ocr.enable_cpu_mem_arena)}",
            f"workers = {_toml_value(cfg.ocr.workers)}",
            f"intra_op_num_threads = {_toml_value(cfg.ocr.intra_op_num_threads)}",
            f"resume = {_toml_value(cfg.ocr.resume)}",
            f"reconstruct_structure = {_toml_value(cfg.ocr.reconstruct_structure)}",
            f"extract_images = {_toml_value(cfg.ocr.extract_images)}",
        ]
    )
    if include_restricted and cfg.ocr.weights_dir:
        lines.append(f"weights_dir = {_toml_value(cfg.ocr.weights_dir)}")

    lines.extend(
        [
            "",
            "[emit]",
            f"inline_toc = {_toml_value(cfg.emit.inline_toc)}",
            f"include_xray_index = {_toml_value(cfg.emit.include_xray_index)}",
            f"xray_index_title = {_toml_value(cfg.emit.xray_index_title)}",
            f"xray_badge_label = {_toml_value(cfg.emit.xray_badge_label)}",
            "",
            "[xray]",
            f"enabled = {_toml_value(cfg.xray.enabled)}",
            f"mode = {_toml_value(cfg.xray.mode)}",
            f"spoiler_free = {_toml_value(cfg.xray.spoiler_free)}",
            f"reappear_chapter_gap = {_toml_value(cfg.xray.reappear_chapter_gap)}",
            f"skip_common_entities = {_toml_value(cfg.xray.skip_common_entities)}",
            f"common_sitelinks_threshold = {_toml_value(cfg.xray.common_sitelinks_threshold)}",
            f"source_lang = {_toml_value(cfg.xray.source_lang)}",
            f"target_lang = {_toml_value(cfg.xray.target_lang)}",
            f"wikidata_timeout_sec = {_toml_value(cfg.xray.wikidata_timeout_sec)}",
            f"max_batch_nodes = {_toml_value(cfg.xray.max_batch_nodes)}",
        ]
    )
    if include_restricted and cfg.xray.wikidata_cache_path:
        lines.append(f"wikidata_cache_path = {_toml_value(cfg.xray.wikidata_cache_path)}")

    lines.extend(
        [
            "",
            "[translate]",
            f"glossary_enabled = {_toml_value(cfg.translate.glossary_enabled)}",
            f"min_batch_chars = {_toml_value(cfg.translate.min_batch_chars)}",
            f"max_batch_chars = {_toml_value(cfg.translate.max_batch_chars)}",
            f"max_retries = {_toml_value(cfg.translate.max_retries)}",
            f"source_lang = {_toml_value(cfg.translate.source_lang)}",
            f"target_lang = {_toml_value(cfg.translate.target_lang)}",
            "",
            "[llm]",
            f"provider = {_toml_value(cfg.llm.provider)}",
            f"vertex_location = {_toml_value(cfg.llm.vertex_location)}",
            f"timeout_sec = {_toml_value(cfg.llm.timeout_sec)}",
            f"temperature = {_toml_value(cfg.llm.temperature)}",
        ]
    )
    if include_restricted:
        lines.extend(
            [
                f"openai_base_url = {_toml_value(cfg.llm.openai_base_url)}",
                f"openai_api_key_env = {_toml_value(cfg.llm.openai_api_key_env)}",
                f"google_base_url = {_toml_value(cfg.llm.google_base_url)}",
                f"google_api_key_env = {_toml_value(cfg.llm.google_api_key_env)}",
                f"vertex_api_key_env = {_toml_value(cfg.llm.vertex_api_key_env)}",
            ]
        )
        if cfg.llm.vertex_base_url:
            lines.append(f"vertex_base_url = {_toml_value(cfg.llm.vertex_base_url)}")
    if cfg.llm.vertex_project:
        lines.append(f"vertex_project = {_toml_value(cfg.llm.vertex_project)}")

    lines.extend(
        [
            "",
            "[qa]",
            f"browser = {_toml_value(cfg.qa.browser)}",
            f"viewports = {_toml_value(cfg.qa.viewports)}",
            f"run_epubcheck = {_toml_value(cfg.qa.run_epubcheck)}",
            f"max_pages_per_chapter = {_toml_value(cfg.qa.max_pages_per_chapter)}",
            f"max_images_per_batch = {_toml_value(cfg.qa.max_images_per_batch)}",
            f"timeout_sec = {_toml_value(cfg.qa.timeout_sec)}",
        ]
    )
    if include_restricted:
        if cfg.qa.executable_path:
            lines.append(f"executable_path = {_toml_value(cfg.qa.executable_path)}")
        if cfg.qa.epubcheck_path:
            lines.append(f"epubcheck_path = {_toml_value(cfg.qa.epubcheck_path)}")
        if cfg.qa.runtime_dir:
            lines.append(f"runtime_dir = {_toml_value(cfg.qa.runtime_dir)}")

    lines.append("")
    return "\n".join(lines)


def _recent_models_path() -> Path:
    env_path = os.environ.get("FOLIO_RECENT_MODELS_PATH")
    if env_path:
        return Path(env_path)
    return default_cache_dir() / "recent_models.json"


def _merge_model_suggestions(
    recent: list[str],
    *,
    current_cfg: FolioConfig | None = None,
) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()

    def _add(model_name: str | None) -> None:
        cleaned = (model_name or "").strip()
        if cleaned and cleaned.lower() != "off" and cleaned not in seen:
            seen.add(cleaned)
            ordered.append(cleaned)

    if current_cfg is not None:
        for slot_name in SLOT_NAMES:
            route = current_cfg.slots.get(slot_name)
            if route.enabled:
                _add(route.model)
    for m in recent:
        _add(m)
    for item in ANTIGRAVITY_AVAILABLE_MODELS:
        _add(str(item["id"]))
    return ordered


def _load_recent_models() -> list[str]:
    path = _recent_models_path()
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [str(x).strip() for x in data if isinstance(x, str) and x.strip()]
    except (OSError, ValueError):
        return []
    return []


def _record_recent_models(models: list[str], *, limit: int = 20) -> list[str]:
    existing = _load_recent_models()
    merged: list[str] = []
    seen: set[str] = set()
    for m in [*models, *existing]:
        cleaned = m.strip()
        if cleaned and cleaned.lower() != "off" and cleaned not in seen:
            seen.add(cleaned)
            merged.append(cleaned)
            if len(merged) >= limit:
                break
    path = _recent_models_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass
    return merged


def _inspect_ppocrv6_status(ocr_cfg: OCRConfig) -> dict[str, Any]:
    spec = PPOCRv6WeightsSpec.from_config(ocr_cfg)
    files = {
        "det.onnx": spec.det_path.is_file(),
        "rec.onnx": spec.rec_path.is_file(),
        "cls.onnx": spec.cls_path.is_file(),
        "keys.txt": spec.keys_path.is_file(),
    }
    required_keys = ["det.onnx", "rec.onnx", "keys.txt"]
    if ocr_cfg.use_cls:
        required_keys.append("cls.onnx")
    return {
        "model_family": spec.model_family,
        "license": spec.license_id,
        "weights_dir": str(spec.weights_dir),
        "ready": all(files[k] for k in required_keys),
        "files": files,
    }


def _scan_workspace_books(workspace: Path) -> list[dict[str, Any]]:
    build_root = workspace.resolve() / ".book_build"
    if not build_root.is_dir():
        return []
    results: list[dict[str, Any]] = []
    for child in sorted(build_root.iterdir()):
        db_path = child / "book.sqlite"
        if not child.is_dir() or not db_path.is_file():
            continue
        try:
            with BookDB(db_path) as db:
                books = db.list_books()
                if not books:
                    continue
                book = books[0]
                nodes = db.list_ir_nodes(book.book_id, include_stripped=False)
                entities = db.list_entities(book.book_id)
                ocr_blocks = db.list_ocr_blocks(book.book_id)
        except Exception:
            continue
        results.append(
            {
                "slug": book.slug,
                "book_id": book.book_id,
                "title": book.title,
                "source_format": book.source_format,
                "source_path": book.source_path,
                "chapters": len({n.chapter_idx for n in nodes}),
                "active_nodes": len(nodes),
                "translated_nodes": sum(1 for n in nodes if n.translated_text is not None),
                "failed_nodes": sum(1 for n in nodes if n.status == "failed"),
                "entities_total": len(entities),
                "entities_conflicts": sum(1 for e in entities if e.needs_arbitration),
                "entities_locked": sum(1 for e in entities if e.locked),
                "ocr_needs_vlm_fix": sum(1 for b in ocr_blocks if b.status == "needs_vlm_fix"),
                "has_crop_spec": (child / "crop_spec.json").is_file(),
                "has_previews": (child / "previews").is_dir()
                and any((child / "previews").glob("preview_*.png")),
            }
        )
    return results


def _build_entities_review_payload(db: BookDB, book: BookRecord) -> dict[str, Any]:
    entities = db.list_entities(book.book_id)
    groups_map: dict[str, list[dict[str, Any]]] = {}
    ungrouped: list[dict[str, Any]] = []

    for ent in entities:
        item = {
            "entity_id": ent.entity_id,
            "canonical_name": ent.canonical_name,
            "source_name": ent.source_name,
            "aliases": list(ent.aliases),
            "entity_type": ent.entity_type,
            "surname_key": ent.surname_key,
            "conflict_group": ent.conflict_group,
            "needs_arbitration": ent.needs_arbitration,
            "locked": ent.locked,
            "skip_xray": ent.skip_xray,
            "sitelinks_count": ent.sitelinks_count,
            "wikidata_qid": ent.wikidata_qid,
            "lifespan": ent.lifespan,
            "summary": ent.summary,
            "disambiguation_note": ent.disambiguation_note,
            "status": ent.status,
            "context_samples": [c.model_dump() for c in ent.context_samples[:4]],
            "occurrence_count": len(ent.occurrences),
        }
        if ent.conflict_group:
            groups_map.setdefault(ent.conflict_group, []).append(item)
        else:
            ungrouped.append(item)

    conflict_groups = [
        {
            "group_id": gid,
            "needs_arbitration": any(m["needs_arbitration"] for m in members),
            "members": members,
        }
        for gid, members in sorted(groups_map.items())
    ]

    return {
        "slug": book.slug,
        "book_id": book.book_id,
        "title": book.title,
        "total_entities": len(entities),
        "conflict_group_count": len(conflict_groups),
        "locked_count": sum(1 for e in entities if e.locked),
        "conflict_groups": conflict_groups,
        "ungrouped_entities": ungrouped,
    }


def create_mcp_server(*, ocr_backend: Any | None = None) -> FastMCP:
    """Create and configure the `folio` FastMCP server with all 10 model + 6 app-only tools."""
    mcp = FastMCP(name="folio")
    startup_src_mtime = _latest_folio_source_mtime()

    def _attach_dev_warning(payload: dict[str, Any]) -> dict[str, Any]:
        if startup_src_mtime > 0.0 and _latest_folio_source_mtime() > startup_src_mtime:
            payload["dev_warning"] = (
                "folio source files changed on disk after MCP startup; "
                "restart the folio MCP server to load latest editable changes."
            )
        return payload

    # -----------------------------------------------------------------------
    # UI Resources (`ui://folio/*.html`, MIME `text/html;profile=mcp-app`)
    # -----------------------------------------------------------------------

    @mcp.resource(
        SETTINGS_URI,
        name="folio-settings-ui",
        title="Folio Settings Center",
        mime_type=MCP_APP_MIME,
        meta={"ui": {"prefersBorder": False}},
    )
    def settings_ui_resource() -> str:
        return _read_ui_html("settings.html")

    @mcp.resource(
        WORKBENCH_URI,
        name="folio-workbench-ui",
        title="Folio Review Workbench",
        mime_type=MCP_APP_MIME,
        meta={"ui": {"prefersBorder": False}},
    )
    def workbench_ui_resource() -> str:
        return _read_ui_html("workbench.html")

    @mcp.resource(
        STATUS_CARD_URI,
        name="folio-status-card-ui",
        title="Folio Pipeline Status Card",
        mime_type=MCP_APP_MIME,
        meta={
            "ui": {"prefersBorder": True},
            "com.google.antigravity/ui": {"scrollable": False},
        },
    )
    def status_card_ui_resource() -> str:
        return _read_ui_html("status_card.html")

    # -----------------------------------------------------------------------
    # 10 Model-Facing Coarse-Grained Tools
    # -----------------------------------------------------------------------

    @mcp.tool(
        name="book_init_and_sample",
        title="Initialize book and ingest or sample pages",
        meta=INLINE_STATUS_META,
    )
    def book_init_and_sample(
        source_path: str,
        workspace: str = ".",
        slug: str | None = None,
        sample_count: int = 8,
        sample_dpi: int = 150,
        page_ranges: str | None = None,
        exclude_pages: str | None = None,
        extract_images: bool = True,
    ) -> dict[str, Any]:
        """Initialize BookIR for EPUB, digital PDF, or scanned PDF (supporting page_ranges)."""
        ws = _resolve_workspace(workspace)
        src = _safe_workspace_path(ws, source_path, label="source_path")
        if not src.is_file():
            raise FileNotFoundError(f"Source file not found: {src}")

        resolved_slug = slug or slugify_title(src.stem)
        bdir = build_dir_for_book(ws, resolved_slug)
        db_path = bdir / "book.sqlite"
        assets_dir = bdir / "assets"
        ext = src.suffix.lower()

        if ext == ".epub":
            with BookDB(db_path) as db:
                res = ingest_epub(src, db, book_slug=resolved_slug, assets_dir=assets_dir)
            return _attach_dev_warning(
                {
                    "card_type": "init",
                    "status": "ingested",
                    "slug": res.book.slug,
                    "book_id": res.book.book_id,
                    "title": res.book.title,
                    "source_path": str(src),
                    "source_format": "epub",
                    "needs_scan_pipeline": False,
                    "chapters": res.chapters,
                    "active_nodes": res.active_nodes,
                    "stripped_nodes": res.stripped_nodes,
                    "footnotes": res.footnotes,
                    "images_extracted": res.images_extracted,
                    "stripped_files": res.stripped_files,
                    "dead_toc_entries": res.dead_toc_entries,
                    "db_path": str(db_path),
                }
            )

        if ext == ".pdf":
            with BookDB(db_path) as db:
                pdf_res = ingest_digital_pdf(
                    src,
                    db,
                    book_slug=resolved_slug,
                    assets_dir=assets_dir,
                    extract_images=extract_images,
                    page_ranges=page_ranges,
                    exclude_pages=exclude_pages,
                )
                if not pdf_res.needs_scan_pipeline and pdf_res.book is not None:
                    return _attach_dev_warning(
                        {
                            "card_type": "init",
                            "status": "ingested",
                            "slug": pdf_res.book.slug,
                            "book_id": pdf_res.book.book_id,
                            "title": pdf_res.book.title,
                            "source_path": str(src),
                            "source_format": "pdf_digital",
                            "needs_scan_pipeline": False,
                            "chapters": pdf_res.chapters,
                            "active_nodes": pdf_res.active_nodes,
                            "stripped_nodes": pdf_res.stripped_nodes,
                            "footnotes": pdf_res.footnotes,
                            "images_extracted": pdf_res.images_extracted,
                            "footnote_closure": (
                                pdf_res.footnote_closure.model_dump()
                                if pdf_res.footnote_closure
                                else None
                            ),
                            "quality": pdf_res.quality.model_dump(),
                            "db_path": str(db_path),
                        }
                    )

                # Scanned / pseudo-text PDF: sample pages uniformly within page scope
                samples = sample_pdf_pages(
                    src,
                    bdir / "samples",
                    num_samples=max(1, min(40, sample_count)),
                    dpi=sample_dpi,
                    page_ranges=page_ranges,
                    exclude_pages=exclude_pages,
                )
                book_id = hashlib.sha1(f"{resolved_slug}:{src.name}".encode()).hexdigest()[:16]
                scan_meta: dict[str, Any] = {
                    "text_quality": pdf_res.quality.model_dump(),
                    "samples": [s.model_dump() for s in samples],
                }
                if page_ranges or exclude_pages:
                    scan_meta["page_scope"] = {
                        "page_ranges": page_ranges or "",
                        "exclude_pages": exclude_pages or "",
                    }
                book = BookRecord(
                    book_id=book_id,
                    slug=resolved_slug,
                    title=src.stem,
                    language="zh",
                    identifier=f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, str(src))}",
                    source_path=str(src),
                    source_format="pdf_scan",
                    metadata=scan_meta,
                )
                db.upsert_book(book)

            return _attach_dev_warning(
                {
                    "card_type": "init",
                    "status": "sampled_for_scan",
                    "slug": resolved_slug,
                    "book_id": book_id,
                    "title": src.stem,
                    "source_path": str(src),
                    "source_format": "pdf_scan",
                    "needs_scan_pipeline": True,
                    "page_scope": scan_meta.get("page_scope"),
                    "quality": pdf_res.quality.model_dump(),
                    "samples": [s.model_dump() for s in samples],
                    "db_path": str(db_path),
                }
            )

        raise ValueError(f"Unsupported source extension {ext!r}; expected '.epub' or '.pdf'")

    @mcp.tool(
        name="book_preview_crop",
        title="Generate numbered red-box crop preview images for model visual verification",
    )
    def book_preview_crop(
        slug: str,
        workspace: str = ".",
        crop_spec: dict[str, Any] | None = None,
        page_indices: list[int] | None = None,
        page_ranges: str | None = None,
        exclude_pages: str | None = None,
        dpi: int = 150,
    ) -> dict[str, Any]:
        """Validate `crop_spec` (including zones), persist `crop_spec.json`, and render QA PNGs."""
        db, bdir, book = _open_book(workspace, slug)
        db.close()

        spec_path = bdir / "crop_spec.json"
        if crop_spec is not None:
            spec = CropSpec.model_validate(crop_spec)
            spec_path.write_text(
                json.dumps(spec.model_dump(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        elif spec_path.is_file():
            spec = CropSpec.from_json_file(spec_path)
        else:
            spec = CropSpec()
            spec_path.write_text(
                json.dumps(spec.model_dump(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        saved_scope = book.metadata.get("page_scope") or {}
        eff_ranges = (
            page_ranges
            if page_ranges is not None
            else (saved_scope.get("page_ranges") or None)
        )
        eff_exclude = (
            exclude_pages
            if exclude_pages is not None
            else (saved_scope.get("exclude_pages") or None)
        )

        previews = preview_crop(
            book.source_path,
            spec,
            bdir / "previews",
            page_indices=page_indices,
            page_ranges=None if page_indices is not None else eff_ranges,
            exclude_pages=eff_exclude,
            dpi=dpi,
        )
        return {
            "slug": slug,
            "default_tab": "ocr",
            "crop_spec_path": str(spec_path),
            "crop_spec": spec.model_dump(),
            "preview_paths": [str(p) for p in previews],
        }

    @mcp.tool(
        name="book_run_crop_and_ocr",
        title="Run zoned CV preprocessing, multiprocess resumable PP-OCRv6, and structure rebuild",
    )
    def book_run_crop_and_ocr(
        slug: str,
        workspace: str = ".",
        page_indices: list[int] | None = None,
        page_ranges: str | None = None,
        exclude_pages: str | None = None,
        replace_scope: bool = False,
        dpi: int | None = None,
        confidence_threshold: float | None = None,
        workers: int | None = None,
        resume: bool | None = None,
        reconstruct_structure: bool | None = None,
        extract_images: bool | None = None,
    ) -> dict[str, Any]:
        """Run zoned CV preprocessing, multiprocess resumable PP-OCRv6, and geometric rebuild."""
        ws = _resolve_workspace(workspace)
        cfg = resolve_config(workspace=ws)
        if dpi is not None:
            cfg.ocr.dpi = dpi
        if confidence_threshold is not None:
            cfg.ocr.confidence_threshold = confidence_threshold

        db, bdir, book = _open_book(workspace, slug)
        try:
            spec_path = bdir / "crop_spec.json"
            spec = CropSpec.from_json_file(spec_path) if spec_path.is_file() else CropSpec()
            saved_scope = book.metadata.get("page_scope") or {}
            eff_ranges = (
                page_ranges
                if page_ranges is not None
                else (saved_scope.get("page_ranges") or None)
            )
            eff_exclude = (
                exclude_pages
                if exclude_pages is not None
                else (saved_scope.get("exclude_pages") or None)
            )
            engine = RapidOCRLiteEngine(config=cfg.ocr, backend=ocr_backend)
            res = ingest_scan_pdf(
                book.source_path,
                db,
                ocr_engine=engine,
                crop_spec=spec,
                config=cfg,
                book_slug=slug,
                crops_dir=bdir / "vlm_crops",
                assets_dir=bdir / "assets",
                page_indices=page_indices,
                page_ranges=None if page_indices is not None else eff_ranges,
                exclude_pages=eff_exclude,
                replace_scope=replace_scope,
                resume=resume,
                workers=workers,
                reconstruct_structure=reconstruct_structure,
                extract_images=extract_images,
            )
            return _attach_dev_warning(res.model_dump())
        finally:
            db.close()

    @mcp.tool(
        name="book_fetch_batch",
        title="Claim a micro-batch for cleaning, OCR fallback, X-Ray, or translation",
    )
    def book_fetch_batch(
        slug: str,
        task_type: MCPTaskType,
        workspace: str = ".",
        batch_size: int = 20,
        chapter_idx: int | None = None,
        offset: int = 0,
        only_failed: bool = False,
        include_translated: bool = False,
        max_chars: int | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Claim a bounded micro-batch from SQLite BookIR using the unified protocol."""
        ws = _resolve_workspace(workspace)
        cfg = resolve_config(workspace=ws)
        db, bdir, book = _open_book(workspace, slug)
        try:
            if not force:
                if task_type == "xray_cards" and not cfg.xray.enabled:
                    return {
                        "book_id": book.book_id,
                        "task_type": task_type,
                        "slot": "xray_cards",
                        "skipped": True,
                        "reason": "xray.enabled is false",
                        "total_available": 0,
                        "items": [],
                    }
                if task_type in {"entity_extract", "entity_arbiter"} and (
                    not cfg.entity_pipeline_enabled
                ):
                    return {
                        "book_id": book.book_id,
                        "task_type": task_type,
                        "slot": task_type,
                        "skipped": True,
                        "reason": "both translate.glossary_enabled and xray.enabled are false",
                        "total_available": 0,
                        "items": [],
                    }
            if task_type == "ocr_fallback":
                return fetch_ocr_fallback_queue(
                    db,
                    book.book_id,
                    crops_dir=bdir / "vlm_crops",
                    batch_size=batch_size,
                )
            return fetch_batch(
                db,
                book.book_id,
                task_type,
                batch_size=batch_size,
                chapter_idx=chapter_idx,
                offset=offset,
                only_failed=only_failed,
                include_translated=include_translated,
                max_chars=max_chars,
                enforce_glossary=cfg.translate.glossary_enabled,
                skip_common_entities=cfg.xray.skip_common_entities,
                common_sitelinks_threshold=cfg.xray.common_sitelinks_threshold,
                xray_mode=cfg.xray.mode,
                spoiler_free=cfg.xray.spoiler_free,
            )
        finally:
            db.close()

    @mcp.tool(
        name="book_commit_batch",
        title="Validate and commit a completed micro-batch back to BookIR",
    )
    def book_commit_batch(
        slug: str,
        task_type: MCPTaskType,
        payload: dict[str, Any],
        workspace: str = ".",
        model_used: str = "",
        effort_used: str = "",
    ) -> dict[str, Any]:
        """Validate and commit a micro-batch with deterministic guardrails and provenance."""
        ws = _resolve_workspace(workspace)
        cfg = resolve_config(workspace=ws)
        db, _, book = _open_book(workspace, slug)
        try:
            if task_type == "ocr_fallback":
                fixes = payload.get("fixes")
                if not isinstance(fixes, list):
                    raise ValueError("ocr_fallback payload must contain a 'fixes' list")
                blocks_by_id = {b.block_id: b for b in db.list_ocr_blocks(book.book_id)}
                nodes = db.list_ir_nodes(book.book_id, include_stripped=False)
                nodes_by_blk: dict[str, Any] = {}
                for n in nodes:
                    single_bid = n.rich_data.get("ocr_block_id")
                    if single_bid:
                        nodes_by_blk[str(single_bid)] = n
                    for mbid in n.rich_data.get("ocr_block_ids") or []:
                        nodes_by_blk[str(mbid)] = n
                updated_blocks = []
                updated_nodes_map: dict[str, Any] = {}
                for fix in fixes:
                    bid = str(fix["block_id"])
                    new_text = str(fix["text"]).strip()
                    blk = blocks_by_id.get(bid)
                    if blk is None:
                        raise ValueError(f"Unknown ocr block_id: {bid}")
                    old_text = blk.raw_text
                    blk.raw_text = new_text
                    blk.status = "vlm_fixed"
                    blk.model_used = model_used
                    blk.effort_used = effort_used
                    updated_blocks.append(blk)
                    if bid in nodes_by_blk:
                        node = nodes_by_blk[bid]
                        multi_ids = list(node.rich_data.get("ocr_block_ids") or [])
                        if len(multi_ids) > 1 and old_text and old_text in node.text:
                            node.text = node.text.replace(old_text, new_text, 1)
                        elif len(multi_ids) <= 1:
                            node.text = new_text
                        node.model_used = model_used
                        node.effort_used = effort_used
                        updated_nodes_map[node.node_id] = node
                db.upsert_ocr_blocks(updated_blocks)
                if updated_nodes_map:
                    db.upsert_ir_nodes(list(updated_nodes_map.values()))
                return {
                    "ok": True,
                    "task_type": "ocr_fallback",
                    "fixed_blocks": len(updated_blocks),
                }

            try:
                res = commit_batch(
                    db,
                    book.book_id,
                    task_type,
                    payload,
                    model_used=model_used,
                    effort_used=effort_used,
                    enforce_glossary=cfg.translate.glossary_enabled,
                )
                return {"ok": True, **res}
            except GuardrailViolationError as exc:
                return {
                    "ok": False,
                    "error": str(exc),
                    "report": exc.report.model_dump(),
                }
        finally:
            db.close()

    @mcp.tool(
        name="book_ground_entities",
        title="Cluster entity conflicts, query Wikidata cache, and export entities.yaml",
    )
    async def book_ground_entities(
        slug: str,
        workspace: str = ".",
        source_lang: str | None = None,
        target_lang: str | None = None,
        skip_wikidata: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        """Run same-surname clustering, optional Wikidata authority lookup, and YAML export."""
        ws = _resolve_workspace(workspace)
        cfg = resolve_config(workspace=ws)
        eff_source_lang = source_lang or cfg.xray.source_lang
        eff_target_lang = target_lang or cfg.xray.target_lang
        db, bdir, book = _open_book(workspace, slug)
        try:
            if not force and not cfg.entity_pipeline_enabled:
                return {
                    "slug": slug,
                    "book_id": book.book_id,
                    "skipped": True,
                    "reason": "both translate.glossary_enabled and xray.enabled are false",
                    "total_entities": 0,
                    "conflict_groups": {},
                    "needs_arbitration": 0,
                    "entities_yaml": None,
                }
            entities, conflicts = disambiguate_book_entities(db, book.book_id)
            effective_skip_wikidata = skip_wikidata or (cfg.xray.mode == "document")
            if not effective_skip_wikidata and entities:
                async with WikidataClient(
                    cache_path=cfg.xray.wikidata_cache_path,
                    timeout_sec=cfg.xray.wikidata_timeout_sec,
                ) as wd:
                    entities = await enrich_book_entities(
                        db,
                        book.book_id,
                        wd,
                        source_lang=eff_source_lang,
                        target_lang=eff_target_lang,
                        skip_common_entities=cfg.xray.skip_common_entities,
                        sitelinks_threshold=cfg.xray.common_sitelinks_threshold,
                    )
                entities, conflicts = disambiguate_book_entities(db, book.book_id)

            yaml_path = export_entities_yaml(db, book.book_id, bdir / "entities.yaml")
            return {
                "slug": slug,
                "book_id": book.book_id,
                "xray_mode": cfg.xray.mode,
                "wikidata_skipped": effective_skip_wikidata,
                "total_entities": len(entities),
                "conflict_groups": conflicts,
                "needs_arbitration": sum(1 for e in entities if e.needs_arbitration),
                "entities_yaml": str(yaml_path),
            }
        finally:
            db.close()

    @mcp.tool(
        name="book_export_review",
        title="Folio",
        meta=WORKBENCH_PANE_META,
    )
    def book_export_review(
        slug: str | None = None,
        workspace: str = ".",
        tab: Literal["routing", "ocr", "epub", "crop", "entities"] | None = None,
    ) -> dict[str, Any]:
        """Open the unified Folio UI (settings, OCR/crop preview, and entity disambiguation)."""
        ws = _resolve_workspace(workspace)
        cfg = resolve_config(workspace=ws)
        cfg_payload = cfg.to_resolved_payload()
        cfg_payload["workspace"] = str(ws)
        cfg_payload["workspace_config_path"] = str(ws / "folio.toml")
        cfg_payload["available_models"] = list(ANTIGRAVITY_AVAILABLE_MODELS)
        cfg_payload["model_suggestions"] = _merge_model_suggestions(
            _load_recent_models(), current_cfg=cfg
        )
        cfg_payload["ppocrv6_status"] = _inspect_ppocrv6_status(cfg.ocr)

        books = _scan_workspace_books(ws)
        target_slug = slug or (books[0]["slug"] if books else None)
        normalized_tab = "ocr" if tab == "crop" else tab
        default_tab = normalized_tab or ("entities" if slug else "routing")
        if not target_slug:
            return {
                "workspace": str(ws),
                "default_tab": default_tab,
                "config": cfg_payload,
                "books": [],
                "active_slug": None,
                "review": None,
            }

        db, bdir, book = _open_book(workspace, target_slug)
        try:
            yaml_path = export_entities_yaml(db, book.book_id, bdir / "entities.yaml")
            review = _build_entities_review_payload(db, book)
            return {
                "workspace": str(ws),
                "default_tab": default_tab,
                "config": cfg_payload,
                "books": books,
                "active_slug": target_slug,
                "entities_yaml": str(yaml_path),
                "review": review,
                "entities_review": review,
            }
        finally:
            db.close()

    @mcp.tool(
        name="book_build_epub",
        title="Compile touch-friendly EPUB 3 and run deterministic validators",
        meta=INLINE_STATUS_META,
    )
    def book_build_epub(
        slug: str,
        workspace: str = ".",
        out_path: str | None = None,
        inline_toc: bool | None = None,
        xray: bool | None = None,
        no_xray: bool | None = None,
        xray_mode: XRayMode | None = None,
    ) -> dict[str, Any]:
        """Compile BookIR into standard horizontal EPUB 3 (zero fonts) and run all validators."""
        ws = _resolve_workspace(workspace)
        cfg = resolve_config(workspace=ws)
        db, bdir, book = _open_book(workspace, slug)
        target = (
            _safe_workspace_path(ws, out_path, label="out_path")
            if out_path
            else (bdir / f"{slug}.epub")
        )
        try:
            res = compile_epub3(
                db,
                book.book_id,
                target,
                config=cfg,
                inline_toc=inline_toc,
                xray=xray,
                no_xray=no_xray,
                xray_mode=xray_mode,
                assets_dir=bdir / "assets",
                run_validation=True,
            )
            return _attach_dev_warning(
                {
                    "card_type": "build",
                    "slug": slug,
                    "title": book.title,
                    "epub_path": str(res.epub_path),
                    "chapters_written": res.chapters_written,
                    "footnotes_written": res.footnotes_written,
                    "xray_enabled": res.xray_enabled,
                    "xray_mode": res.xray_mode,
                    "xray_pills_injected": res.xray_pills_injected,
                    "xray_index_entries": res.xray_index_entries,
                    "validation": res.validation.model_dump() if res.validation else None,
                }
            )
        finally:
            db.close()

    def _resolve_qa_paths(
        workspace: str,
        slug_or_epub: str,
        out_dir: str | None,
    ) -> tuple[Path, Path, str]:
        ws = _resolve_workspace(workspace)
        raw = slug_or_epub.strip()
        if raw.lower().endswith(".epub"):
            epub_path = _safe_workspace_path(ws, raw, label="slug_or_epub")
            if not epub_path.is_file():
                raise FileNotFoundError(f"EPUB file not found: {epub_path}")
            label = slugify_title(epub_path.stem)
            qa_dir = (
                _safe_workspace_path(ws, out_dir, label="out_dir")
                if out_dir
                else (build_dir_for_book(ws, label) / "qa")
            )
            return epub_path, qa_dir, label

        bdir = build_dir_for_book(ws, raw)
        epub_path = bdir / f"{raw}.epub"
        if not epub_path.is_file():
            raise FileNotFoundError(
                f"Compiled EPUB not found at {epub_path}; run `book_build_epub` first."
            )
        qa_dir = _safe_workspace_path(ws, out_dir, label="out_dir") if out_dir else (bdir / "qa")
        return epub_path, qa_dir, raw

    @mcp.tool(
        name="book_run_reader_qa",
        title="Run headless foliate-js simulated-reader EPUB 3 QA",
        meta=INLINE_STATUS_META,
    )
    def book_run_reader_qa(
        slug_or_epub: str,
        workspace: str = ".",
        out_dir: str | None = None,
        browser: BrowserPreference | None = None,
        viewports: list[str] | None = None,
        skip_epubcheck: bool = False,
        max_pages_per_chapter: int | None = None,
    ) -> dict[str, Any]:
        """Run validate_epub + epubcheck + foliate-js Playwright QA & emit <=8-image VLM batches."""
        ws = _resolve_workspace(workspace)
        cfg = resolve_config(workspace=ws)
        epub_path, qa_dir, label = _resolve_qa_paths(workspace, slug_or_epub, out_dir)
        report = run_reader_qa(
            epub_path,
            qa_dir,
            browser=browser or cfg.qa.browser,
            executable_path=cfg.qa.executable_path,
            viewports=viewports or cfg.qa.viewports,
            skip_epubcheck=skip_epubcheck or (not cfg.qa.run_epubcheck),
            epubcheck_path=cfg.qa.epubcheck_path,
            expect_inline_toc=cfg.emit.inline_toc,
            max_pages_per_chapter=max_pages_per_chapter or cfg.qa.max_pages_per_chapter,
            max_images_per_batch=cfg.qa.max_images_per_batch,
            timeout_sec=cfg.qa.timeout_sec,
            runtime_dir=cfg.qa.runtime_dir,
        )
        ec_summary = report.epubcheck.model_dump(mode="json")
        ec_summary.pop("raw_output", None)
        return _attach_dev_warning(
            {
                "card_type": "qa",
                "slug": label,
                "ok": report.ok,
                "structural_ok": report.structural_ok,
                "reader_ok": report.reader_ok,
                "epub_path": report.epub_path,
                "qa_dir": report.qa_dir,
                "report_json_path": report.report_json_path,
                "report_md_path": report.report_md_path,
                "browser_used": report.browser_used,
                "validation": report.validation.model_dump(mode="json"),
                "epubcheck": ec_summary,
                "viewports": [
                    vp.model_dump(mode="json", exclude={"details"}) for vp in report.viewports
                ],
                "dom_issues": [item.model_dump(mode="json") for item in report.dom_issues],
                "screenshot_count": len(report.screenshots),
                "visual_batches": [
                    {
                        "batch_index": b.batch_index,
                        "total_batches": b.total_batches,
                        "images": [
                            {
                                "id": img.id,
                                "filename": img.filename,
                                "path": img.path,
                                "viewport": img.viewport,
                                "stage": img.stage,
                                "theme": img.theme,
                                "font_scale": img.font_scale,
                                "chapter_title": img.chapter_title,
                            }
                            for img in b.images
                        ],
                    }
                    for b in report.visual_batches
                ],
                "next_step": (
                    "Delegate each visual_batches entry (<=8 PNGs/batch) to a compute-tier vision "
                    "subagent using prompts/reader_qa.md, then call book_commit_qa_review."
                ),
            }
        )

    @mcp.tool(
        name="book_commit_qa_review",
        title="Commit VLM picky-reader visual QA findings into qa_report",
    )
    def book_commit_qa_review(
        slug_or_epub: str,
        visual_review: dict[str, Any],
        workspace: str = ".",
        out_dir: str | None = None,
        model_used: str | None = None,
        effort_used: str | None = None,
    ) -> dict[str, Any]:
        """Merge visual subagent findings into `<qa_dir>/qa_report.json` and `qa_report.md`."""
        _, qa_dir, label = _resolve_qa_paths(workspace, slug_or_epub, out_dir)
        updated = commit_visual_qa_review(
            qa_dir,
            visual_review,
            model_used=model_used,
            effort_used=effort_used,
        )
        assert updated.visual_review is not None
        return _attach_dev_warning(
            {
                "ok": updated.ok,
                "slug": label,
                "verdict": updated.visual_review.verdict,
                "findings_count": len(updated.visual_review.findings),
                "inspected_count": len(updated.visual_review.inspected_screenshots),
                "report_json_path": updated.report_json_path,
                "report_md_path": updated.report_md_path,
            }
        )

    # -----------------------------------------------------------------------
    # 6 App-Only UI Direct Tools (`visibility: ["app"]`, zero LLM token cost)
    # -----------------------------------------------------------------------

    @mcp.tool(
        name="book_get_config",
        title="Folio Settings Center",
        meta=SETTINGS_GLOBAL_META,
    )
    def book_get_config(
        workspace: str = ".",
        global_config_path: str | None = None,
    ) -> dict[str, Any]:
        """Read resolved configuration and PP-OCRv6 medium cache status for `settings.html`."""
        ws = _resolve_workspace(workspace)
        gpath = _safe_global_config_path(ws, global_config_path)
        cfg = resolve_config(workspace=ws, global_config_path=gpath)
        payload = cfg.to_resolved_payload()
        payload["workspace"] = str(ws)
        payload["workspace_config_path"] = str(ws / "folio.toml")
        payload["global_config_path"] = str(gpath)
        payload["available_models"] = list(ANTIGRAVITY_AVAILABLE_MODELS)
        payload["model_suggestions"] = _merge_model_suggestions(
            _load_recent_models(), current_cfg=cfg
        )
        payload["ppocrv6_status"] = _inspect_ppocrv6_status(cfg.ocr)
        return _attach_dev_warning(payload)

    @mcp.tool(
        name="book_save_config",
        title="Save Folio configuration directly from Settings UI",
        meta=APP_ONLY_META,
    )
    def book_save_config(
        preset: PresetName = "balanced",
        slots: dict[str, str] | None = None,
        ocr: dict[str, Any] | None = None,
        emit: dict[str, Any] | None = None,
        xray: dict[str, Any] | None = None,
        translate: dict[str, Any] | None = None,
        llm: dict[str, Any] | None = None,
        qa: dict[str, Any] | None = None,
        workspace: str = ".",
        scope: Literal["workspace", "global"] = "workspace",
        global_config_path: str | None = None,
    ) -> dict[str, Any]:
        """Validate with Pydantic and write `folio.toml` directly from `settings.html`."""
        ws = _resolve_workspace(workspace)
        gpath = _safe_global_config_path(ws, global_config_path)
        if scope == "workspace":
            # Prevent writing restricted host executable paths / API endpoints into workspace config
            for sec_name, sec_payload in (
                ("ocr", ocr),
                ("xray", xray),
                ("llm", llm),
                ("qa", qa),
            ):
                if not isinstance(sec_payload, dict):
                    continue
                restricted = RESTRICTED_WORKSPACE_KEYS.get(sec_name, frozenset())
                for bad_key in sorted(restricted):
                    if bad_key in sec_payload and sec_payload[bad_key] not in (None, ""):
                        raise ConfigError(
                            f"Security policy: cannot save restricted host path or API endpoint "
                            f"'{sec_name}.{bad_key}' to workspace folio.toml; use scope='global'."
                        )

        base_cfg = resolve_config(
            workspace=ws,
            global_config_path=gpath,
            include_workspace=(scope == "workspace"),
        )

        if slots is None and preset != base_cfg.preset:
            merged_slots = dict(PRESET_SLOTS[preset])
        else:
            merged_slots = {name: base_cfg.slots.get(name).spec for name in SLOT_NAMES}
            if slots:
                unknown = set(slots.keys()) - set(SLOT_NAMES)
                if unknown:
                    raise ConfigError(f"Unknown slot(s): {sorted(unknown)}")
                merged_slots.update(slots)

        emit_merged = {**base_cfg.emit.model_dump(), **(emit or {})}
        xray_merged = {**base_cfg.xray.model_dump(), **(xray or {})}

        new_cfg = FolioConfig(
            preset=preset,
            slots=SlotsConfig.model_validate(merged_slots),
            ocr=OCRConfig.model_validate({**base_cfg.ocr.model_dump(), **(ocr or {})}),
            emit=EmitConfig.model_validate(emit_merged),
            xray=XRayConfig.model_validate(xray_merged),
            translate=TranslateConfig.model_validate(
                {**base_cfg.translate.model_dump(), **(translate or {})}
            ),
            llm=LLMConfig.model_validate({**base_cfg.llm.model_dump(), **(llm or {})}),
            qa=QAConfig.model_validate({**base_cfg.qa.model_dump(), **(qa or {})}),
            layers_loaded=base_cfg.layers_loaded,
        )

        target_path = gpath if scope == "global" else (ws / "folio.toml")
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(
            _serialize_config_toml(new_cfg, include_restricted=(scope == "global")),
            encoding="utf-8",
        )

        used_models = [
            new_cfg.slots.get(name).model
            for name in SLOT_NAMES
            if new_cfg.slots.get(name).enabled and new_cfg.slots.get(name).model
        ]
        recent = _record_recent_models([str(m) for m in used_models])

        reloaded = resolve_config(workspace=ws, global_config_path=gpath)
        result = reloaded.to_resolved_payload()
        result["saved_path"] = str(target_path)
        result["available_models"] = list(ANTIGRAVITY_AVAILABLE_MODELS)
        result["model_suggestions"] = _merge_model_suggestions(recent, current_cfg=reloaded)
        result["ppocrv6_status"] = _inspect_ppocrv6_status(reloaded.ocr)
        return result

    @mcp.tool(
        name="book_list_books",
        title="List books in workspace BookIR build directory",
        meta=APP_ONLY_META,
    )
    def book_list_books(workspace: str = ".") -> dict[str, Any]:
        """Return all workspace books and pipeline status counters for UI pickers."""
        ws = _resolve_workspace(workspace)
        return {"workspace": str(ws), "books": _scan_workspace_books(ws)}

    @mcp.tool(
        name="book_get_crop_preview",
        title="Load or update red-box crop previews in Workbench UI",
        meta=APP_ONLY_META,
    )
    def book_get_crop_preview(
        slug: str,
        workspace: str = ".",
        crop_spec: dict[str, Any] | None = None,
        regenerate: bool = False,
        approve: bool = False,
        dpi: int = 120,
    ) -> dict[str, Any]:
        """Return base64 red-box preview images and optionally update/approve `crop_spec.json`."""
        db, bdir, book = _open_book(workspace, slug)
        db.close()

        spec_path = bdir / "crop_spec.json"
        if crop_spec is not None:
            spec = CropSpec.model_validate(crop_spec)
            spec_path.write_text(
                json.dumps(spec.model_dump(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            regenerate = True
        elif spec_path.is_file():
            spec = CropSpec.from_json_file(spec_path)
        else:
            spec = CropSpec()

        approval_path = bdir / "crop_approved.json"
        if approve:
            approval_path.write_text(
                json.dumps({"approved": True, "crop_spec": spec.model_dump()}, indent=2),
                encoding="utf-8",
            )

        previews_dir = bdir / "previews"
        existing_pngs = sorted(previews_dir.glob("preview_*.png")) if previews_dir.is_dir() else []
        if (
            (regenerate or not existing_pngs)
            and Path(book.source_path).suffix.lower() == ".pdf"
            and Path(book.source_path).is_file()
        ):
            existing_pngs = preview_crop(
                book.source_path,
                spec,
                previews_dir,
                dpi=dpi,
                save_crops=False,
            )

        images = []
        for png in existing_pngs[:6]:
            b64 = base64.b64encode(png.read_bytes()).decode("ascii")
            images.append(
                {
                    "filename": png.name,
                    "data_url": f"data:image/png;base64,{b64}",
                }
            )

        return {
            "slug": slug,
            "source_format": book.source_format,
            "crop_spec": spec.model_dump(),
            "approved": approval_path.is_file(),
            "images": images,
        }

    @mcp.tool(
        name="book_get_entities_for_review",
        title="Fetch conflict-grouped entities for Workbench review table",
        meta=APP_ONLY_META,
    )
    def book_get_entities_for_review(
        slug: str,
        workspace: str = ".",
    ) -> dict[str, Any]:
        """Return conflict groups, context snippets, and Wikidata metadata for `workbench.html`."""
        db, _, book = _open_book(workspace, slug)
        try:
            return _build_entities_review_payload(db, book)
        finally:
            db.close()

    @mcp.tool(
        name="book_save_entity_decisions",
        title="Apply inline entity edits, merges, splits, and locks directly to SQLite",
        meta=APP_ONLY_META,
    )
    def book_save_entity_decisions(
        slug: str,
        workspace: str = ".",
        updates: list[dict[str, Any]] | None = None,
        merges: list[dict[str, Any]] | None = None,
        splits: list[dict[str, Any]] | None = None,
        lock_all: bool = False,
    ) -> dict[str, Any]:
        """Apply human disambiguation decisions directly to `book.sqlite` and `entities.yaml`."""
        db, bdir, book = _open_book(workspace, slug)
        try:
            entities_map = {e.entity_id: e for e in db.list_entities(book.book_id)}
            dropped_ids: list[str] = []

            # 1. Inline edits
            for upd in updates or []:
                eid = str(upd["entity_id"])
                ent = entities_map.get(eid)
                if ent is None:
                    raise ValueError(f"Unknown entity_id in updates: {eid}")
                if "canonical_name" in upd and str(upd["canonical_name"]).strip():
                    ent.canonical_name = str(upd["canonical_name"]).strip()
                if "source_name" in upd:
                    ent.source_name = str(upd["source_name"]).strip()
                if "aliases" in upd and isinstance(upd["aliases"], list):
                    ent.aliases = [str(a).strip() for a in upd["aliases"] if str(a).strip()]
                if "lifespan" in upd:
                    ent.lifespan = str(upd["lifespan"]).strip()
                if "summary" in upd:
                    ent.summary = str(upd["summary"]).strip()
                if "disambiguation_note" in upd:
                    ent.disambiguation_note = str(upd["disambiguation_note"]).strip()
                if "wikidata_qid" in upd:
                    ent.wikidata_qid = str(upd["wikidata_qid"]).strip()
                if "skip_xray" in upd:
                    ent.skip_xray = bool(upd["skip_xray"])
                if "locked" in upd:
                    ent.locked = bool(upd["locked"])
                    if ent.locked:
                        ent.needs_arbitration = False
                        ent.status = "locked"
                ent.surname_key = extract_surname_key(
                    ent.canonical_name,
                    source_name=ent.source_name,
                    entity_type=ent.entity_type,
                )

            # 2. Merge duplicates into keep_id
            for merge in merges or []:
                keep_id = str(merge["keep_id"])
                drop_list = [str(d) for d in merge.get("drop_ids", []) if str(d) != keep_id]
                keeper = entities_map.get(keep_id)
                if keeper is None:
                    raise ValueError(f"Unknown keep_id in merge: {keep_id}")
                for did in drop_list:
                    victim = entities_map.pop(did, None)
                    if victim is None:
                        continue
                    dropped_ids.append(did)
                    for alias in [victim.canonical_name, *victim.aliases]:
                        if alias and alias != keeper.canonical_name and alias not in keeper.aliases:
                            keeper.aliases.append(alias)
                    seen_occ = {(o.node_id, o.surface) for o in keeper.occurrences}
                    for occ in victim.occurrences:
                        if (occ.node_id, occ.surface) not in seen_occ:
                            keeper.occurrences.append(occ)
                            seen_occ.add((occ.node_id, occ.surface))
                    for smp in victim.context_samples:
                        if len(keeper.context_samples) < 8:
                            keeper.context_samples.append(smp)
                keeper.needs_arbitration = False
                keeper.status = "locked" if keeper.locked else "resolved"

            # 3. Split out a distinct entity record
            for sp in splits or []:
                src_id = str(sp["source_id"])
                new_data = sp.get("new_entity")
                if not isinstance(new_data, dict):
                    raise ValueError("split entry requires 'new_entity' mapping")
                canonical = str(new_data.get("canonical_name") or "").strip()
                if not canonical:
                    raise ValueError("split entry 'new_entity.canonical_name' must be non-empty")
                raw_key = f"{book.book_id}:{src_id}:{canonical}:{len(entities_map)}"
                new_id = str(
                    new_data.get("entity_id")
                    or f"ent_{hashlib.sha1(raw_key.encode()).hexdigest()[:10]}"
                )
                src_ent = entities_map.get(src_id)
                ent_type = new_data.get("entity_type") or (
                    src_ent.entity_type if src_ent is not None else "person"
                )
                src_name = str(new_data.get("source_name") or "").strip()
                new_ent = EntityRecord(
                    entity_id=new_id,
                    book_id=book.book_id,
                    canonical_name=canonical,
                    source_name=src_name,
                    aliases=[
                        str(a).strip() for a in (new_data.get("aliases") or []) if str(a).strip()
                    ],
                    entity_type=ent_type,
                    surname_key=extract_surname_key(
                        canonical, source_name=src_name, entity_type=ent_type
                    ),
                    conflict_group=(
                        entities_map[src_id].conflict_group if src_id in entities_map else ""
                    ),
                    needs_arbitration=False,
                    locked=bool(new_data.get("locked", False)),
                    wikidata_qid=str(new_data.get("wikidata_qid") or "").strip(),
                    lifespan=str(new_data.get("lifespan") or "").strip(),
                    summary=str(new_data.get("summary") or "").strip(),
                    disambiguation_note=str(new_data.get("disambiguation_note") or "").strip(),
                    status="locked" if new_data.get("locked") else "resolved",
                    model_used="human_ui",
                )
                entities_map[new_id] = new_ent

            # 4. One-click lock all
            if lock_all:
                for ent in entities_map.values():
                    ent.locked = True
                    ent.needs_arbitration = False
                    ent.status = "locked"

            if dropped_ids:
                db.delete_entities_by_ids(book.book_id, dropped_ids)
            db.upsert_entities(list(entities_map.values()))
            yaml_path = export_entities_yaml(db, book.book_id, bdir / "entities.yaml")

            payload = _build_entities_review_payload(db, book)
            payload["entities_yaml"] = str(yaml_path)
            payload["merged_dropped"] = dropped_ids
            return payload
        finally:
            db.close()

    return mcp


def main() -> None:
    """Entry point for `folio-mcp` stdio server."""
    server = create_mcp_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
