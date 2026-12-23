"""Typer CLI entry point for folio."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import typer

from folio.align.md_repair import apply_repaired_sections_dir, prepare_md_alignment
from folio.core.config import (
    ConfigError,
    PresetName,
    XRayMode,
    build_dir_for_book,
    resolve_config,
)
from folio.core.db import BookDB
from folio.core.llm_router import LLMRouter
from folio.core.validators import GuardrailViolationError, validate_epub
from folio.emit.epub3 import compile_epub3
from folio.ingest.digital_pdf import ingest_digital_pdf
from folio.ingest.epub_in import ingest_epub, slugify_title
from folio.ingest.illustrations import backfill_illustrations
from folio.ingest.ocr import RapidOCRLiteEngine
from folio.ingest.scan_pdf import (
    CropSpec,
    ingest_scan_pdf,
    preview_crop,
    reconstruct_book_from_ocr_jsonl,
    sample_pdf_pages,
)
from folio.qa import (
    QARuntimeError,
    ensure_qa_runtime,
    find_epubcheck,
    inspect_qa_runtime,
    run_reader_qa,
)
from folio.translate.batch_runner import run_translation
from folio.xray.batches import BatchTaskType, commit_batch, fetch_batch
from folio.xray.disambiguate import (
    disambiguate_book_entities,
    export_entities_yaml,
    import_entities_yaml,
)

app = typer.Typer(
    name="folio",
    help="Humanities ebook compiler: SQLite BookIR, X-Ray disambiguation, touch-friendly EPUB 3.",
    no_args_is_help=True,
)
config_app = typer.Typer(help="Inspect and resolve layered configuration & model routing.")
xray_app = typer.Typer(
    help="X-Ray entity disambiguation, entities.yaml locking, and micro-batches."
)
run_app = typer.Typer(help="Execute headless pipeline stages via the configured LLM router.")
scan_app = typer.Typer(
    help="Scanned PDF sampling, crop preview, multiprocess OCR, and geometric reconstruction."
)
align_app = typer.Typer(
    help="Align ordered scanned skeletons against existing misordered Markdown translations."
)
illustrations_app = typer.Typer(
    help="Non-destructively backfill missing illustrations into existing BookIR databases."
)
dev_app = typer.Typer(help="Developer utilities for syncing the Antigravity plugin bundle.")
qa_app = typer.Typer(
    help="Simulated-reader EPUB 3 QA powered by foliate-js (MIT) and Playwright (Apache-2.0)."
)

app.add_typer(config_app, name="config")
app.add_typer(xray_app, name="xray")
app.add_typer(run_app, name="run")
app.add_typer(scan_app, name="scan")
app.add_typer(align_app, name="align")
app.add_typer(illustrations_app, name="illustrations")
app.add_typer(dev_app, name="dev")
app.add_typer(qa_app, name="qa")


def _create_llm_router(cfg_llm: object) -> LLMRouter:
    """Factory hook for constructing the headless LLMRouter (easily mocked in tests)."""
    from folio.core.config import LLMConfig

    assert isinstance(cfg_llm, LLMConfig)
    return LLMRouter(cfg_llm)


def _print_json(data: object) -> None:
    typer.echo(json.dumps(data, ensure_ascii=False, indent=2))


def _open_book_db(workspace: Path, slug: str) -> tuple[BookDB, Path, str]:
    bdir = build_dir_for_book(workspace.resolve(), slug)
    db_path = bdir / "book.sqlite"
    if not db_path.is_file():
        typer.echo(f"Error: SQLite BookIR not found for slug {slug!r} at {db_path}", err=True)
        raise typer.Exit(code=1)
    db = BookDB(db_path)
    book = db.get_book_by_slug(slug)
    if book is None:
        db.close()
        typer.echo(f"Error: Book record with slug {slug!r} not found in {db_path}", err=True)
        raise typer.Exit(code=1)
    return db, bdir, book.book_id


@config_app.command("resolve")
def config_resolve(
    workspace: Path | None = typer.Option(
        None, "--workspace", "-w", help="Workspace root directory."
    ),
    global_config: Path | None = typer.Option(
        None, "--global-config", help="Override ~/.config/folio/config.toml path."
    ),
    preset: PresetName | None = typer.Option(
        None, "--preset", "-p", help="Preset: eco|balanced|max."
    ),
    override: list[str] = typer.Option(
        [],
        "--override",
        "-o",
        help=(
            "Override key=value (repeatable), e.g. translate=gemini-4-neon:high, "
            "xray=true, glossary=false, or ocr_fallback=off."
        ),
    ),
) -> None:
    """Output merged final configuration and 7-slot model routing as JSON."""
    try:
        resolved = resolve_config(
            workspace=workspace,
            global_config_path=global_config,
            preset=preset,
            overrides=override,
        )
    except ConfigError as exc:
        typer.echo(f"Config error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    _print_json(resolved.to_resolved_payload())


@app.command("ingest")
def cmd_ingest(
    source_path: Path = typer.Argument(
        ..., exists=True, readable=True, help="Source EPUB or digital PDF file."
    ),
    workspace: Path = typer.Option(
        Path("."), "--workspace", "-w", help="Workspace root directory."
    ),
    slug: str | None = typer.Option(None, "--slug", "-s", help="Explicit book slug."),
    pages: str | None = typer.Option(
        None, "--pages", help="1-based page ranges for PDF (e.g. '15-120,201-210')."
    ),
    exclude_pages: str | None = typer.Option(
        None, "--exclude-pages", help="1-based PDF page ranges to exclude."
    ),
    extract_images: bool = typer.Option(
        True, "--extract-images/--no-extract-images", help="Extract embedded illustrations."
    ),
) -> None:
    """Ingest an EPUB or digital PDF into `<workspace>/.book_build/<slug>/book.sqlite`."""
    resolved_slug = slug or slugify_title(source_path.stem)
    bdir = build_dir_for_book(workspace.resolve(), resolved_slug)
    db_path = bdir / "book.sqlite"
    assets_dir = bdir / "assets"

    if source_path.suffix.lower() == ".pdf":
        with BookDB(db_path) as db:
            pdf_res = ingest_digital_pdf(
                source_path,
                db,
                book_slug=resolved_slug,
                assets_dir=assets_dir,
                extract_images=extract_images,
                page_ranges=pages,
                exclude_pages=exclude_pages,
            )
        _print_json(pdf_res.model_dump())
        return

    with BookDB(db_path) as db:
        result = ingest_epub(source_path, db, book_slug=resolved_slug, assets_dir=assets_dir)

    _print_json(
        {
            "book_id": result.book.book_id,
            "slug": result.book.slug,
            "title": result.book.title,
            "db_path": str(db_path),
            "chapters": result.chapters,
            "active_nodes": result.active_nodes,
            "stripped_nodes": result.stripped_nodes,
            "footnotes": result.footnotes,
            "images_extracted": result.images_extracted,
            "stripped_files": result.stripped_files,
            "dead_toc_entries": result.dead_toc_entries,
        }
    )


@scan_app.command("sample")
def scan_sample_cmd(
    pdf_path: Path = typer.Argument(..., exists=True, readable=True, help="Scanned PDF file."),
    out_dir: Path = typer.Option(..., "--out", "-o", help="Directory to write sampled PNG pages."),
    count: int = typer.Option(8, "--count", "-n", min=1, max=40, help="Pages to sample."),
    dpi: int = typer.Option(150, "--dpi", help="Sampling raster DPI."),
    pages: str | None = typer.Option(None, "--pages", help="1-based page ranges to sample from."),
    exclude_pages: str | None = typer.Option(
        None, "--exclude-pages", help="1-based page ranges to exclude."
    ),
) -> None:
    """Uniformly sample pages from a scanned PDF for `layout_scout` inspection."""
    samples = sample_pdf_pages(
        pdf_path,
        out_dir,
        num_samples=count,
        dpi=dpi,
        page_ranges=pages,
        exclude_pages=exclude_pages,
    )
    _print_json([s.model_dump() for s in samples])


@scan_app.command("preview-crop")
def scan_preview_crop_cmd(
    pdf_path: Path = typer.Argument(..., exists=True, readable=True, help="Scanned PDF file."),
    crop_spec: Path = typer.Option(..., "--spec", "-s", exists=True, readable=True),
    out_dir: Path = typer.Option(..., "--out", "-o", help="Directory for red-box QA PNGs."),
    dpi: int = typer.Option(150, "--dpi", help="Preview raster DPI."),
    pages: str | None = typer.Option(None, "--pages", help="1-based page ranges to preview."),
    exclude_pages: str | None = typer.Option(
        None, "--exclude-pages", help="1-based page ranges to exclude."
    ),
) -> None:
    """Render pages and draw numbered red boxes from `crop_spec.json` for visual verification."""
    paths = preview_crop(
        pdf_path,
        crop_spec,
        out_dir,
        page_ranges=pages,
        exclude_pages=exclude_pages,
        dpi=dpi,
    )
    _print_json({"previews": [str(p) for p in paths]})


@scan_app.command("ocr")
def scan_ocr_cmd(
    slug: str = typer.Argument(..., help="Book slug in `<workspace>/.book_build/<slug>`."),
    workspace: Path = typer.Option(Path("."), "--workspace", "-w"),
    pages: str | None = typer.Option(None, "--pages", help="1-based page ranges."),
    exclude_pages: str | None = typer.Option(None, "--exclude-pages", help="1-based exclusions."),
    replace_scope: bool = typer.Option(
        False, "--replace-scope", help="Prune previously stored pages outside target scope."
    ),
    workers: int | None = typer.Option(None, "--workers", help="OCR worker processes (0=auto)."),
    resume: bool = typer.Option(True, "--resume/--no-resume", help="Resume from ocr_pages.jsonl."),
    reconstruct: bool = typer.Option(
        True,
        "--reconstruct/--no-reconstruct",
        help="Run deterministic geometric structure reconstruction.",
    ),
    extract_images: bool = typer.Option(
        True, "--extract-images/--no-extract-images", help="Detect & crop scanned illustrations."
    ),
    dpi: int | None = typer.Option(None, "--dpi", help="Raster DPI override."),
) -> None:
    """Run zoned CV + multiprocess resumable PP-OCRv6 + geometric structure reconstruction."""
    cfg = resolve_config(workspace=workspace)
    if dpi is not None:
        cfg.ocr.dpi = dpi
    db, bdir, book_id = _open_book_db(workspace, slug)
    try:
        book = db.get_book(book_id)
        assert book is not None
        spec_path = bdir / "crop_spec.json"
        spec = CropSpec.from_json_file(spec_path) if spec_path.is_file() else CropSpec()
        saved_scope = book.metadata.get("page_scope") or {}
        eff_ranges = pages if pages is not None else (saved_scope.get("page_ranges") or None)
        eff_exclude = (
            exclude_pages
            if exclude_pages is not None
            else (saved_scope.get("exclude_pages") or None)
        )
        engine = RapidOCRLiteEngine(config=cfg.ocr)
        res = ingest_scan_pdf(
            book.source_path,
            db,
            ocr_engine=engine,
            crop_spec=spec,
            config=cfg,
            book_slug=slug,
            crops_dir=bdir / "vlm_crops",
            assets_dir=bdir / "assets",
            page_ranges=eff_ranges,
            exclude_pages=eff_exclude,
            replace_scope=replace_scope,
            resume=resume,
            workers=workers,
            reconstruct_structure=reconstruct,
            extract_images=extract_images,
        )
    finally:
        db.close()
    _print_json(res.model_dump())


@scan_app.command("reconstruct")
def scan_reconstruct_cmd(
    slug: str = typer.Argument(..., help="Book slug."),
    workspace: Path = typer.Option(Path("."), "--workspace", "-w"),
    vertical: bool = typer.Option(True, "--vertical/--horizontal", help="Default text direction."),
) -> None:
    """Re-run deterministic geometric structure reconstruction from `ocr_pages.jsonl`."""
    db, bdir, book_id = _open_book_db(workspace, slug)
    try:
        sections, nodes_count, images_count, skel_path = reconstruct_book_from_ocr_jsonl(
            db,
            book_id,
            bdir / "ocr_pages.jsonl",
            default_vertical=vertical,
        )
    finally:
        db.close()
    _print_json(
        {
            "book_id": book_id,
            "sections": sections,
            "ir_nodes": nodes_count,
            "illustrations": images_count,
            "skeleton_path": skel_path,
        }
    )


@align_app.command("prepare")
def align_prepare_cmd(
    slug: str = typer.Argument(..., help="Book slug with reconstructed source IR."),
    md_path: Path = typer.Argument(
        ..., exists=True, readable=True, help="Existing (possibly misordered) Markdown translation."
    ),
    workspace: Path = typer.Option(Path("."), "--workspace", "-w"),
    window_margin: int = typer.Option(
        15, "--margin", min=0, max=200, help="Extra candidate lines on each side of section window."
    ),
) -> None:
    """Compute monotonic section alignment windows against an existing Markdown translation."""
    db, bdir, book_id = _open_book_db(workspace, slug)
    try:
        plan = prepare_md_alignment(
            db,
            book_id,
            md_path,
            output_path=bdir / "section_alignment.json",
            window_margin=window_margin,
        )
    finally:
        db.close()
    _print_json(
        {
            "book_id": book_id,
            "md_source_path": plan.md_source_path,
            "md_total_lines": plan.md_total_lines,
            "sections_aligned": len(plan.sections),
            "alignment_path": str(bdir / "section_alignment.json"),
        }
    )


@align_app.command("apply")
def align_apply_cmd(
    slug: str = typer.Argument(..., help="Book slug."),
    repaired_dir: Path | None = typer.Option(
        None, "--dir", "-d", help="Directory of repaired section JSON snapshots."
    ),
    workspace: Path = typer.Option(Path("."), "--workspace", "-w"),
) -> None:
    """Import repaired section JSON snapshots into `ir_nodes.translated_text`."""
    db, bdir, book_id = _open_book_db(workspace, slug)
    try:
        res = apply_repaired_sections_dir(db, book_id, repaired_dir or (bdir / "repaired_sections"))
    finally:
        db.close()
    _print_json({"book_id": book_id, **res})


@illustrations_app.command("backfill")
def illustrations_backfill_cmd(
    slug: str = typer.Argument(..., help="Book slug."),
    workspace: Path = typer.Option(Path("."), "--workspace", "-w"),
    source: Path | None = typer.Option(
        None, "--source", "-s", help="Override original EPUB/PDF path."
    ),
    pages: str | None = typer.Option(None, "--pages", help="1-based PDF page ranges."),
    exclude_pages: str | None = typer.Option(None, "--exclude-pages", help="1-based exclusions."),
    dpi: int | None = typer.Option(
        None,
        "--dpi",
        help="PDF raster DPI for cropping figures (default: book OCR DPI or 200).",
    ),
) -> None:
    """Non-destructively restore missing illustrations without touching existing translations."""
    db, bdir, book_id = _open_book_db(workspace, slug)
    try:
        res = backfill_illustrations(
            db,
            book_id,
            source_path=source,
            assets_dir=bdir / "assets",
            page_ranges=pages,
            exclude_pages=exclude_pages,
            dpi=dpi,
        )
    finally:
        db.close()
    _print_json(res.model_dump())


@dev_app.command("sync-plugin")
def dev_sync_plugin_cmd(
    target_dir: Path = typer.Option(
        Path.home() / ".gemini" / "config" / "plugins" / "folio",
        "--target",
        "-t",
        help="Installed Antigravity plugin directory.",
    ),
) -> None:
    """Sync repo `antigravity/` assets to installed plugin dir, keeping local mcp_config.json."""
    repo_plugin = Path(__file__).resolve().parents[2] / "antigravity"
    if not repo_plugin.is_dir():
        typer.echo(f"Error: repo antigravity directory not found: {repo_plugin}", err=True)
        raise typer.Exit(code=1)

    target = target_dir.resolve()
    target.mkdir(parents=True, exist_ok=True)
    synced: list[str] = []
    try:
        for item in repo_plugin.iterdir():
            if item.name == "mcp_config.json" and (target / "mcp_config.json").is_file():
                continue
            dest = target / item.name
            if item.is_dir():
                shutil.copytree(item, dest, dirs_exist_ok=True)
            else:
                shutil.copy2(item, dest)
            synced.append(item.name)
    except (PermissionError, shutil.Error) as exc:
        _print_json(
            {
                "ok": False,
                "source": str(repo_plugin),
                "target": str(target),
                "error": str(exc),
                "hint": (
                    "Target plugin directory is write-protected in the current environment; "
                    "run `folio dev sync-plugin` from your host terminal, then reload plugins."
                ),
            }
        )
        raise typer.Exit(code=1) from exc

    _print_json(
        {
            "ok": True,
            "source": str(repo_plugin),
            "target": str(target),
            "synced": sorted(synced),
            "preserved_mcp_config": (target / "mcp_config.json").is_file(),
            "next_step": (
                "Restart the folio MCP server / reload Antigravity plugins "
                "for changes to take effect."
            ),
        }
    )


@xray_app.command("disambiguate")
def xray_disambiguate(
    slug: str = typer.Argument(..., help="Book slug."),
    workspace: Path = typer.Option(Path("."), "--workspace", "-w"),
) -> None:
    """Cluster entities by surname/surface form and flag conflict groups for arbitration."""
    db, _, book_id = _open_book_db(workspace, slug)
    try:
        entities, conflicts = disambiguate_book_entities(db, book_id)
    finally:
        db.close()
    _print_json(
        {
            "book_id": book_id,
            "total_entities": len(entities),
            "needs_arbitration": sum(1 for e in entities if e.needs_arbitration),
            "conflict_groups": conflicts,
        }
    )


@xray_app.command("export-yaml")
def xray_export_yaml(
    slug: str = typer.Argument(..., help="Book slug."),
    workspace: Path = typer.Option(Path("."), "--workspace", "-w"),
    out: Path | None = typer.Option(None, "--out", "-o", help="Output entities.yaml path."),
) -> None:
    """Export book entities to `entities.yaml`."""
    db, bdir, book_id = _open_book_db(workspace, slug)
    target = out or (bdir / "entities.yaml")
    try:
        written = export_entities_yaml(db, book_id, target)
    finally:
        db.close()
    _print_json({"book_id": book_id, "entities_yaml": str(written)})


@xray_app.command("import-yaml")
def xray_import_yaml(
    slug: str = typer.Argument(..., help="Book slug."),
    yaml_path: Path = typer.Argument(..., exists=True, readable=True),
    workspace: Path = typer.Option(Path("."), "--workspace", "-w"),
    lock: bool = typer.Option(True, "--lock/--no-lock", help="Lock imported canonical names."),
) -> None:
    """Import curated `entities.yaml` back into SQLite BookIR and lock names."""
    db, _, book_id = _open_book_db(workspace, slug)
    try:
        imported = import_entities_yaml(db, book_id, yaml_path, lock_on_import=lock)
    finally:
        db.close()
    _print_json(
        {
            "book_id": book_id,
            "imported_count": len(imported),
            "locked_count": sum(1 for e in imported if e.locked),
        }
    )


@xray_app.command("fetch-batch")
def xray_fetch_batch(
    slug: str = typer.Argument(..., help="Book slug."),
    task: BatchTaskType = typer.Option(..., "--task", "-t"),
    workspace: Path = typer.Option(Path("."), "--workspace", "-w"),
    batch_size: int = typer.Option(20, "--batch-size", "-n"),
    chapter: int | None = typer.Option(None, "--chapter", "-c"),
    offset: int = typer.Option(0, "--offset"),
    only_failed: bool = typer.Option(False, "--only-failed"),
    max_chars: int | None = typer.Option(None, "--max-chars"),
    override: list[str] = typer.Option([], "--override", "-O"),
) -> None:
    """Fetch a micro-batch JSON payload for an external Agent or LLM router."""
    try:
        cfg = resolve_config(workspace=workspace, overrides=override)
    except ConfigError as exc:
        typer.echo(f"Config error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    db, _, book_id = _open_book_db(workspace, slug)
    try:
        batch = fetch_batch(
            db,
            book_id,
            task,
            batch_size=batch_size,
            chapter_idx=chapter,
            offset=offset,
            only_failed=only_failed,
            max_chars=max_chars,
            enforce_glossary=cfg.translate.glossary_enabled,
            skip_common_entities=cfg.xray.skip_common_entities,
            common_sitelinks_threshold=cfg.xray.common_sitelinks_threshold,
            xray_mode=cfg.xray.mode,
            spoiler_free=cfg.xray.spoiler_free,
        )
    finally:
        db.close()
    _print_json(batch)


@xray_app.command("commit-batch")
def xray_commit_batch(
    slug: str = typer.Argument(..., help="Book slug."),
    task: BatchTaskType = typer.Option(..., "--task", "-t"),
    payload_file: Path = typer.Option(..., "--payload", "-f", exists=True, readable=True),
    workspace: Path = typer.Option(Path("."), "--workspace", "-w"),
    model_used: str = typer.Option("", "--model"),
    effort_used: str = typer.Option("", "--effort"),
    override: list[str] = typer.Option([], "--override", "-O"),
) -> None:
    """Commit a completed micro-batch JSON payload back into SQLite BookIR."""
    try:
        cfg = resolve_config(workspace=workspace, overrides=override)
    except ConfigError as exc:
        typer.echo(f"Config error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    payload = json.loads(payload_file.read_text(encoding="utf-8"))
    db, _, book_id = _open_book_db(workspace, slug)
    try:
        result = commit_batch(
            db,
            book_id,
            task,
            payload,
            model_used=model_used,
            effort_used=effort_used,
            enforce_glossary=cfg.translate.glossary_enabled,
        )
    except GuardrailViolationError as exc:
        _print_json({"ok": False, "error": str(exc), "report": exc.report.model_dump()})
        raise typer.Exit(code=3) from exc
    finally:
        db.close()
    _print_json(result)


@app.command("emit")
def cmd_emit(
    slug: str = typer.Argument(..., help="Book slug."),
    workspace: Path = typer.Option(Path("."), "--workspace", "-w"),
    out: Path | None = typer.Option(None, "--out", "-o", help="Output EPUB 3 file path."),
    inline_toc: bool | None = typer.Option(
        None, "--inline-toc/--no-inline-toc", help="Include nav.xhtml once in <spine>."
    ),
    xray: bool | None = typer.Option(
        None,
        "--xray/--no-xray",
        help="Enable or disable inline X-Ray popups and back-of-book index (default: from config).",
    ),
    xray_mode: XRayMode | None = typer.Option(
        None,
        "--xray-mode",
        help="X-Ray mode: wikidata (humanities) | document (in-document fiction/manuscript).",
    ),
    override: list[str] = typer.Option([], "--override", "-O"),
) -> None:
    """Compile SQLite BookIR into a touch-friendly standard EPUB 3 and run validators."""
    try:
        cfg = resolve_config(workspace=workspace, overrides=override)
    except ConfigError as exc:
        typer.echo(f"Config error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    db, bdir, book_id = _open_book_db(workspace, slug)
    target = out or (bdir / f"{slug}.epub")
    assets_dir = bdir / "assets"
    effective_inline = cfg.emit.inline_toc if inline_toc is None else inline_toc
    try:
        res = compile_epub3(
            db,
            book_id,
            target,
            config=cfg,
            inline_toc=effective_inline,
            xray=xray,
            xray_mode=xray_mode,
            assets_dir=assets_dir,
            run_validation=True,
        )
    finally:
        db.close()

    payload = {
        "epub_path": str(res.epub_path),
        "chapters_written": res.chapters_written,
        "footnotes_written": res.footnotes_written,
        "xray_enabled": res.xray_enabled,
        "xray_mode": res.xray_mode,
        "xray_pills_injected": res.xray_pills_injected,
        "xray_index_entries": res.xray_index_entries,
        "validation": res.validation.model_dump() if res.validation else None,
    }
    _print_json(payload)
    if res.validation and not res.validation.ok:
        raise typer.Exit(code=4)


@run_app.command("translate")
def run_translate_cmd(
    slug: str = typer.Argument(..., help="Book slug in `<workspace>/.book_build/<slug>`."),
    workspace: Path = typer.Option(Path("."), "--workspace", "-w", help="Workspace root."),
    global_config: Path | None = typer.Option(
        None, "--global-config", help="Override ~/.config/folio/config.toml path."
    ),
    preset: PresetName | None = typer.Option(None, "--preset", "-p", help="Preset override."),
    chapter: int | None = typer.Option(
        None, "--chapter", "-c", help="Re-run translation for a single chapter index."
    ),
    only_failed: bool = typer.Option(
        False, "--only-failed", help="Translate only nodes previously marked `failed`."
    ),
    glossary: bool | None = typer.Option(
        None,
        "--glossary/--no-glossary",
        help="Enable or disable locked terminology enforcement during translation.",
    ),
    override: list[str] = typer.Option(
        [],
        "--override",
        "-o",
        help="Override key=value (repeatable), e.g. translate=helium:medium.",
    ),
    min_chars: int | None = typer.Option(
        None, "--min-chars", help="Target minimum batch size in characters."
    ),
    max_chars: int | None = typer.Option(
        None, "--max-chars", help="Target maximum batch size in characters."
    ),
    max_retries: int | None = typer.Option(
        None, "--max-retries", help="Maximum halving retries per batch."
    ),
) -> None:
    """Run terminology-locked micro-batch translation and update SQLite provenance."""
    effective_overrides = list(override)
    if glossary is not None:
        effective_overrides.append(f"translate.glossary_enabled={'true' if glossary else 'false'}")
    try:
        cfg = resolve_config(
            workspace=workspace,
            global_config_path=global_config,
            preset=preset,
            overrides=effective_overrides,
        )
    except ConfigError as exc:
        typer.echo(f"Config error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    db, _, book_id = _open_book_db(workspace, slug)
    router = _create_llm_router(cfg.llm)
    try:
        report = run_translation(
            db,
            book_id,
            cfg,
            router,
            chapter=chapter,
            only_failed=only_failed,
            min_batch_chars=min_chars,
            max_batch_chars=max_chars,
            max_retries=max_retries,
        )
    except ConfigError as exc:
        typer.echo(f"Config error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    finally:
        db.close()

    _print_json(report.model_dump())
    if report.failed_nodes > 0:
        raise typer.Exit(code=3)


@app.command("validate")
def cmd_validate(
    epub_path: Path = typer.Argument(..., exists=True, readable=True),
    inline_toc: bool = typer.Option(False, "--inline-toc", help="Expect nav.xhtml once in spine."),
) -> None:
    """Validate an EPUB 3 archive against all folio deterministic guardrails."""
    report = validate_epub(epub_path, expect_inline_toc=inline_toc)
    _print_json(report.model_dump())
    if not report.ok:
        raise typer.Exit(code=4)


@qa_app.command("setup")
def qa_setup_cmd(
    browser: str = typer.Option("auto", "--browser", "-b", help="auto|chrome|msedge|chromium"),
    executable_path: Path | None = typer.Option(
        None, "--executable-path", help="Explicit Chromium/Chrome/Edge executable path."
    ),
    no_install: bool = typer.Option(
        False, "--no-install", help="Only inspect cached runtime without running npm install."
    ),
) -> None:
    """Inspect or install the cached foliate-js (MIT) + playwright-core (Apache-2.0) QA runtime."""
    try:
        status = (
            inspect_qa_runtime(browser=browser, executable_path=executable_path)  # type: ignore[arg-type]
            if no_install
            else ensure_qa_runtime(browser=browser, executable_path=executable_path)  # type: ignore[arg-type]
        )
    except QARuntimeError as exc:
        _print_json({"ok": False, "error": str(exc)})
        raise typer.Exit(code=2) from exc

    ec_bin = find_epubcheck()
    payload = status.to_dict()
    payload["epubcheck_path"] = str(ec_bin) if ec_bin else None
    payload["ok"] = status.ready
    _print_json(payload)
    if not status.ready:
        raise typer.Exit(code=2)


@qa_app.command("run")
def qa_run_cmd(
    target: str = typer.Argument(
        ..., help="Book slug in `.book_build/<slug>` or direct `.epub` path."
    ),
    workspace: Path = typer.Option(Path("."), "--workspace", "-w", help="Workspace root."),
    out_dir: Path | None = typer.Option(
        None,
        "--out-dir",
        "-o",
        help="Override QA artifacts directory (default: .book_build/<slug>/qa).",
    ),
    browser: str | None = typer.Option(
        None, "--browser", "-b", help="Browser preference: auto|chrome|msedge|chromium."
    ),
    viewport: list[str] = typer.Option(
        [],
        "--viewport",
        "-V",
        help="Repeatable viewport preset ('mobile', 'tablet', or 'name:WxH').",
    ),
    skip_epubcheck: bool = typer.Option(False, "--skip-epubcheck", help="Skip local epubcheck."),
    max_pages: int | None = typer.Option(
        None, "--max-pages", help="Maximum forward page turns per sampled chapter."
    ),
    override: list[str] = typer.Option([], "--override", "-O"),
) -> None:
    """Run headless foliate-js + Playwright simulated-reader QA on a compiled EPUB 3."""
    try:
        cfg = resolve_config(workspace=workspace, overrides=override)
    except ConfigError as exc:
        typer.echo(f"Config error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    candidate = Path(target)
    if candidate.is_file() and candidate.suffix.lower() == ".epub":
        epub_path = candidate.resolve()
        qa_dir = (
            out_dir.resolve()
            if out_dir is not None
            else (build_dir_for_book(workspace, slugify_title(epub_path.stem)) / "qa")
        )
    else:
        bdir = build_dir_for_book(workspace, target)
        epub_path = bdir / f"{target}.epub"
        if not epub_path.is_file():
            typer.echo(
                f"Error: compiled EPUB not found at {epub_path}. Run `folio emit {target}` first.",
                err=True,
            )
            raise typer.Exit(code=1)
        qa_dir = out_dir.resolve() if out_dir is not None else (bdir / "qa")

    try:
        report = run_reader_qa(
            epub_path,
            qa_dir,
            browser=(browser or cfg.qa.browser),  # type: ignore[arg-type]
            executable_path=cfg.qa.executable_path,
            viewports=viewport or cfg.qa.viewports,
            skip_epubcheck=skip_epubcheck or (not cfg.qa.run_epubcheck),
            epubcheck_path=cfg.qa.epubcheck_path,
            expect_inline_toc=cfg.emit.inline_toc,
            max_pages_per_chapter=max_pages or cfg.qa.max_pages_per_chapter,
            max_images_per_batch=cfg.qa.max_images_per_batch,
            timeout_sec=cfg.qa.timeout_sec,
            runtime_dir=cfg.qa.runtime_dir,
        )
    except QARuntimeError as exc:
        _print_json({"ok": False, "error": str(exc)})
        raise typer.Exit(code=2) from exc

    payload = report.model_dump(mode="json")
    if isinstance(payload.get("epubcheck"), dict):
        payload["epubcheck"].pop("raw_output", None)
    _print_json(payload)
    if not report.ok:
        raise typer.Exit(code=4)
