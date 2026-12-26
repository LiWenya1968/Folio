"""Orchestrate simulated-reader EPUB 3 QA (validate_epub + epubcheck + foliate-js + VLM batches)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from folio.core.validators import validate_epub
from folio.qa.epubcheck import run_epubcheck
from folio.qa.models import (
    DEFAULT_VIEWPORTS,
    QAIssue,
    ReaderQAReport,
    ScreenshotRecord,
    ViewportSpec,
    ViewportSummary,
    VisualBatch,
    VisualQAReview,
)
from folio.qa.runtime import BrowserPreference, QARuntimeError, ensure_qa_runtime

RUNNER_MJS = Path(__file__).resolve().parent / "assets" / "runner.mjs"


def _chunk_visual_batches(
    screenshots: Sequence[ScreenshotRecord],
    max_per_batch: int = 8,
) -> list[VisualBatch]:
    """Group captured screenshots into VLM-safe batches (<=8 images per batch)."""
    if not screenshots:
        return []
    step = max(1, min(int(max_per_batch), 8))
    chunks = [list(screenshots[i : i + step]) for i in range(0, len(screenshots), step)]
    total = len(chunks)
    return [
        VisualBatch(batch_index=idx + 1, total_batches=total, images=chunk)
        for idx, chunk in enumerate(chunks)
    ]


def parse_viewport_specs(raw_viewports: Sequence[str | ViewportSpec] | None) -> list[ViewportSpec]:
    """Resolve viewport presets ('mobile', 'tablet', or 'name:WxH') into ViewportSpec models."""
    if not raw_viewports:
        return list(DEFAULT_VIEWPORTS)
    presets = {vp.name: vp for vp in DEFAULT_VIEWPORTS}
    out: list[ViewportSpec] = []
    for item in raw_viewports:
        if isinstance(item, ViewportSpec):
            out.append(item)
            continue
        token = str(item).strip().lower()
        if not token:
            continue
        if token in presets:
            out.append(presets[token])
            continue
        if ":" in token and "x" in token:
            name_part, dims = token.split(":", 1)
            w_str, h_str = dims.split("x", 1)
            out.append(ViewportSpec(name=name_part.strip(), width=int(w_str), height=int(h_str)))
            continue
        if "x" in token:
            w_str, h_str = token.split("x", 1)
            w, h = int(w_str), int(h_str)
            out.append(ViewportSpec(name=f"{w}x{h}", width=w, height=h))
            continue
        raise ValueError(
            f"Unsupported viewport spec {item!r}; use 'mobile', 'tablet', or '<name>:<W>x<H>'."
        )
    return out or list(DEFAULT_VIEWPORTS)


def render_qa_markdown(report: ReaderQAReport) -> str:
    """Render a concise human- and reader-friendly QA report in Markdown."""
    status_badge = "PASS" if report.ok else "FAIL"
    val_status = "PASS" if report.validation.ok else "FAIL"
    broken_links = report.validation.stats.get("broken_links", 0)
    lines: list[str] = [
        f"# Folio 阅读效果检查报告 ({status_badge})",
        "",
        f"- **EPUB**: `{report.epub_path}`",
        f"- **报告目录**: `{report.qa_dir}`",
        f"- **浏览器**: `{report.browser_used}`",
        f"- **结构检查 (`validate_epub`)**: {val_status} "
        f"(issues={len(report.validation.issues)}, broken_links={broken_links})",
    ]

    if report.epubcheck.skipped:
        ec_line = "SKIPPED"
    elif not report.epubcheck.available:
        ec_line = "NOT INSTALLED (degraded cleanly)"
    else:
        ec_ver = f"v{report.epubcheck.version}" if report.epubcheck.version else ""
        ec_state = "PASS" if report.epubcheck.ok else "FAIL"
        ec_line = (
            f"{ec_state} ({ec_ver} errors={report.epubcheck.error_count}, "
            f"warnings={report.epubcheck.warning_count})"
        )
    lines.append(f"- **EPUBCheck**: {ec_line}")
    lines.append(
        f"- **截图数量**: {len(report.screenshots)} 张"
        f"（分 {len(report.visual_batches)} 批，≤8 张/批）"
    )
    lines.append("")

    if report.viewports:
        table_header = (
            "| 设备尺寸 | 分辨率 | 封面/开卷 | 目录跳转 | "
            "翻页检查 (溢出/空白/破图/裁切/残留旧目录) | "
            "脚注弹窗 | X-Ray 弹窗 | 返回正文 | 主题与放大字号 | 索引跳转 |"
        )
        lines.extend(
            [
                "## 各设备实测结果 (`foliate-js`)",
                "",
                table_header,
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for vp in report.viewports:
            cover_s = "OK" if vp.cover_ok else "FAIL"
            toc_s = f"{vp.toc_jumps_ok}/{vp.toc_jumps_tested} (共{vp.toc_entries}项)"
            page_s = (
                f"{vp.pages_audited}页 "
                f"({vp.overflow_pages}/{vp.blank_pages}/"
                f"{vp.broken_images}/{vp.clipped_images}/{vp.dead_toc_hits})"
            )
            fn_s = f"{vp.fn_popups_ok}/{vp.fn_popups_tested}" if vp.fn_popups_tested else "—"
            xr_s = f"{vp.xray_popups_ok}/{vp.xray_popups_tested}" if vp.xray_popups_tested else "—"
            bk_s = f"{vp.backlinks_ok}/{vp.backlinks_tested}" if vp.backlinks_tested else "—"
            font_s = "1.35x OK" if vp.font_stress_ok else "1.35x FAIL"
            th_s = f"{'/'.join(vp.themes_tested)} · {font_s}"
            idx_s = (
                ("OK" if vp.index_backlink_ok else "FAIL")
                if vp.index_backlink_tested
                else "—"
            )
            lines.append(
                f"| `{vp.viewport}` | {vp.width}×{vp.height} | {cover_s} | {toc_s} | {page_s} | "
                f"{fn_s} | {xr_s} | {bk_s} | {th_s} | {idx_s} |"
            )
        lines.append("")

    if report.validation.issues:
        val_errors = [i for i in report.validation.issues if i.severity == "error"]
        val_warns = [i for i in report.validation.issues if i.severity != "error"]
        lines.extend(
            [
                "## 结构与文本质量检查（`validate_epub` / `epubcheck` 盲区）",
                "",
                f"- **错误 (ERROR)**: {len(val_errors)} 条 · "
                f"**告警 (WARNING)**: {len(val_warns)} 条",
                "",
            ]
        )
        for item in report.validation.issues[:25]:
            loc_tag = f" (`{item.location}`)" if item.location else ""
            lines.append(
                f"- **{item.severity.upper()}** `{item.code}`: {item.message}{loc_tag}"
            )
        if len(report.validation.issues) > 25:
            lines.append(
                f"- *…其余 {len(report.validation.issues) - 25} 条详见 `qa_report.json`。*"
            )
        lines.append("")

    if report.dom_issues:
        lines.extend(["## 自动化检查问题", ""])
        for item in report.dom_issues:
            vp_tag = f"[{item.viewport}] " if item.viewport else ""
            shot_ref = f" (`screenshots/{item.screenshot}`)" if item.screenshot else ""
            lines.append(
                f"- **{item.severity.upper()}** `{item.category}` "
                f"{vp_tag}{item.message}{shot_ref}"
            )
        lines.append("")
    else:
        lines.extend(["## 自动化检查问题", "", "- 未发现排版、链接或交互异常。", ""])

    if report.visual_review is not None:
        vr = report.visual_review
        model_info = f"`{vr.model_used or 'unspecified'}` ({vr.effort_used or 'unspecified'})"
        lines.extend(
            [
                "## 视觉复核结论",
                "",
                f"- **结论**: `{vr.verdict}`",
                f"- **复核模型**: {model_info}",
                f"- **已查截图**: {len(vr.inspected_screenshots)} 张",
                f"- **总体评价**: {vr.summary or '—'}",
                "",
            ]
        )
        if vr.findings:
            for finding in vr.findings:
                sug = f" 建议：{finding.suggestion}" if finding.suggestion else ""
                lines.append(
                    f"- **{finding.severity.upper()}** `{finding.category}` "
                    f"(`{finding.screenshot}`): {finding.description}{sug}"
                )
        else:
            lines.append("- 未发现明显影响阅读体验的排版或渲染问题。")
        lines.append("")
    else:
        lines.extend(
            [
                "## 待复核截图批次",
                "",
                "请将以下批次（每批 ≤8 张）交由视觉模型配合 `prompts/reader_qa.md` 复核，"
                "完成后调用 `book_commit_qa_review` 写入结论：",
                "",
            ]
        )
        for batch in report.visual_batches:
            names = ", ".join(f"`{img.filename}`" for img in batch.images)
            lines.append(
                f"- **Batch {batch.batch_index}/{batch.total_batches}** "
                f"({len(batch.images)} 张): {names}"
            )
        lines.append("")

    if report.screenshots:
        lines.extend(["## 截图清单", ""])
        for shot in report.screenshots:
            meta = f"{shot.viewport} · {shot.stage} · {shot.theme or 'day'}"
            if shot.font_scale and shot.font_scale != 1.0:
                meta += f" · {int(round(shot.font_scale * 100))}%"
            lines.append(f"- `{shot.filename}` ({meta}) — {shot.chapter_title or shot.label}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def run_reader_qa(
    epub_path: Path | str,
    qa_dir: Path | str,
    *,
    browser: BrowserPreference = "auto",
    executable_path: Path | str | None = None,
    viewports: Sequence[str | ViewportSpec] | None = None,
    skip_epubcheck: bool = False,
    epubcheck_path: Path | str | None = None,
    expect_inline_toc: bool = False,
    max_pages_per_chapter: int = 3,
    max_images_per_batch: int = 8,
    timeout_sec: float = 180.0,
    runtime_dir: Path | str | None = None,
    auto_install_runtime: bool = True,
) -> ReaderQAReport:
    """Run deterministic validation, epubcheck, and headless foliate-js Playwright QA."""
    epub = Path(epub_path).resolve()
    if not epub.is_file():
        raise FileNotFoundError(f"EPUB file not found: {epub}")
    out_dir = Path(qa_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shots_dir = out_dir / "screenshots"
    shots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Baseline deterministic validation + optional epubcheck
    validation = validate_epub(epub, expect_inline_toc=expect_inline_toc)
    epubcheck_res = run_epubcheck(
        epub,
        binary_path=epubcheck_path,
        timeout_sec=min(timeout_sec, 120.0),
        skip=skip_epubcheck,
    )
    structural_ok = validation.ok and epubcheck_res.ok

    # 2. Ensure permissive Node QA runtime (foliate-js MIT + playwright-core Apache-2.0)
    rt = ensure_qa_runtime(
        runtime_dir=runtime_dir,
        browser=browser,
        executable_path=executable_path,
        auto_install=auto_install_runtime,
    )
    assert rt.node_path is not None and rt.browser is not None

    resolved_viewports = parse_viewport_specs(viewports)
    job_path = out_dir / "qa_job.json"
    raw_result_path = out_dir / "dom_report.json"

    job_payload: dict[str, Any] = {
        "epub_path": str(epub),
        "runtime_dir": rt.runtime_dir,
        "screenshots_dir": str(shots_dir),
        "result_path": str(raw_result_path),
        "browser": rt.browser.to_dict(),
        "viewports": [vp.model_dump() for vp in resolved_viewports],
        "max_pages_per_chapter": max(1, int(max_pages_per_chapter)),
    }
    job_path.write_text(json.dumps(job_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # 3. Execute headless Playwright + foliate-js simulated reader playbook
    pw_tmp_dir = out_dir / ".pw_tmp"
    pw_tmp_dir.mkdir(parents=True, exist_ok=True)
    child_env = dict(os.environ)
    child_env["TMP"] = str(pw_tmp_dir)
    child_env["TEMP"] = str(pw_tmp_dir)
    child_env["TMPDIR"] = str(pw_tmp_dir)
    job_payload["tmp_dir"] = str(pw_tmp_dir)
    job_path.write_text(json.dumps(job_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        proc = subprocess.run(
            [rt.node_path, str(RUNNER_MJS), str(job_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=child_env,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise QARuntimeError(f"Simulated reader QA timed out after {timeout_sec:.0f}s") from exc
    finally:
        shutil.rmtree(pw_tmp_dir, ignore_errors=True)

    if proc.returncode != 0 or not raw_result_path.is_file():
        err_tail = (proc.stderr or proc.stdout or "").strip()[-1200:]
        raise QARuntimeError(
            f"foliate-js QA runner exited with code {proc.returncode}: {err_tail}"
        )

    raw_data = json.loads(raw_result_path.read_text(encoding="utf-8"))
    vp_summaries = [ViewportSummary.model_validate(item) for item in raw_data.get("viewports", [])]
    dom_issues = [QAIssue.model_validate(item) for item in raw_data.get("issues", [])]
    screenshots = [
        ScreenshotRecord.model_validate(item) for item in raw_data.get("screenshots", [])
    ]
    visual_batches = _chunk_visual_batches(screenshots, max_per_batch=max_images_per_batch)

    reader_ok = all(issue.severity != "error" for issue in dom_issues)
    report_json_path = out_dir / "qa_report.json"
    report_md_path = out_dir / "qa_report.md"

    report = ReaderQAReport(
        ok=(structural_ok and reader_ok),
        structural_ok=structural_ok,
        reader_ok=reader_ok,
        epub_path=str(epub),
        qa_dir=str(out_dir),
        report_json_path=str(report_json_path),
        report_md_path=str(report_md_path),
        browser_used=rt.browser.label,
        runtime_dir=rt.runtime_dir,
        validation=validation,
        epubcheck=epubcheck_res,
        viewports=vp_summaries,
        dom_issues=dom_issues,
        screenshots=screenshots,
        visual_batches=visual_batches,
        visual_review=None,
    )

    report_json_path.write_text(
        json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report_md_path.write_text(render_qa_markdown(report), encoding="utf-8")
    return report


def commit_visual_qa_review(
    qa_dir: Path | str,
    visual_review: VisualQAReview | dict[str, Any],
    *,
    model_used: str | None = None,
    effort_used: str | None = None,
) -> ReaderQAReport:
    """Merge VLM 'picky reader' findings into `<qa_dir>/qa_report.json` and `qa_report.md`."""
    out_dir = Path(qa_dir).resolve()
    report_json_path = out_dir / "qa_report.json"
    if not report_json_path.is_file():
        raise FileNotFoundError(
            f"QA report not found at {report_json_path}; run `book_run_reader_qa` first."
        )

    report = ReaderQAReport.model_validate(
        json.loads(report_json_path.read_text(encoding="utf-8"))
    )
    review_obj = (
        visual_review
        if isinstance(visual_review, VisualQAReview)
        else VisualQAReview.model_validate(visual_review)
    )
    if model_used and not review_obj.model_used:
        review_obj.model_used = model_used
    if effort_used and not review_obj.effort_used:
        review_obj.effort_used = effort_used

    report.visual_review = review_obj
    report.ok = report.structural_ok and report.reader_ok and (review_obj.verdict != "fail")
    safe_md_path = out_dir / "qa_report.md"
    report.report_json_path = str(report_json_path)
    report.report_md_path = str(safe_md_path)

    report_json_path.write_text(
        json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    safe_md_path.write_text(render_qa_markdown(report), encoding="utf-8")
    return report
