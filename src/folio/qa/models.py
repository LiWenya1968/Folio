"""Pydantic data contracts for simulated-reader EPUB 3 QA."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from folio.core.ir import ValidationReport


class ViewportSpec(BaseModel):
    """Target viewport dimensions for simulated e-reader testing."""

    model_config = ConfigDict(extra="forbid")

    name: str
    width: int = Field(ge=240, le=2560)
    height: int = Field(ge=320, le=2560)
    max_columns: int = Field(default=1, ge=1, le=2)


DEFAULT_VIEWPORTS: tuple[ViewportSpec, ...] = (
    ViewportSpec(name="mobile", width=390, height=844, max_columns=1),
    ViewportSpec(name="tablet", width=768, height=1024, max_columns=1),
)


class EpubcheckIssue(BaseModel):
    """Single diagnostic line parsed from epubcheck output."""

    severity: Literal["fatal", "error", "warning", "info"] = "error"
    code: str | None = None
    location: str | None = None
    message: str


class EpubcheckResult(BaseModel):
    """Outcome of invoking local epubcheck (when installed)."""

    available: bool = False
    ok: bool = True
    skipped: bool = False
    binary_path: str | None = None
    version: str | None = None
    exit_code: int | None = None
    error_count: int = 0
    warning_count: int = 0
    issues: list[EpubcheckIssue] = Field(default_factory=list)
    raw_output: str = ""


class QAIssue(BaseModel):
    """Automated DOM, navigation, layout, or popup issue detected in foliate-js."""

    category: str
    severity: Literal["error", "warning", "info"] = "error"
    viewport: str | None = None
    message: str
    location: str | None = None
    screenshot: str | None = None


class ScreenshotRecord(BaseModel):
    """Metadata for a single captured reader screenshot."""

    id: str
    viewport: str
    stage: str
    label: str
    path: str
    filename: str
    theme: str | None = None
    font_scale: float | None = None
    chapter_title: str | None = None
    notes: str | None = None


class VisualBatch(BaseModel):
    """Bounded screenshot batch (<=8 images) ready for VLM visual QA subagent."""

    batch_index: int = Field(ge=1)
    total_batches: int = Field(ge=1)
    images: list[ScreenshotRecord] = Field(default_factory=list)


class VisualQAFinding(BaseModel):
    """Reader-experience issue reported by the VLM visual review subagent."""

    severity: Literal["critical", "major", "minor", "nit"] = "minor"
    category: str = "typography"
    screenshot: str
    viewport: str | None = None
    description: str
    suggestion: str | None = None


class VisualQAReview(BaseModel):
    """Aggregated VLM 'picky reader' visual acceptance report."""

    verdict: Literal["pass", "pass_with_warnings", "fail"] = "pass"
    summary: str = ""
    findings: list[VisualQAFinding] = Field(default_factory=list)
    inspected_screenshots: list[str] = Field(default_factory=list)
    model_used: str | None = None
    effort_used: str | None = None
    reviewed_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class ViewportSummary(BaseModel):
    """Per-viewport interaction and DOM geometry audit metrics."""

    viewport: str
    width: int
    height: int
    cover_checked: bool = False
    cover_ok: bool = True
    toc_entries: int = 0
    toc_jumps_tested: int = 0
    toc_jumps_ok: int = 0
    pages_audited: int = 0
    overflow_pages: int = 0
    blank_pages: int = 0
    broken_images: int = 0
    clipped_images: int = 0
    dead_toc_hits: int = 0
    fn_popups_tested: int = 0
    fn_popups_ok: int = 0
    xray_popups_tested: int = 0
    xray_popups_ok: int = 0
    backlinks_tested: int = 0
    backlinks_ok: int = 0
    themes_tested: list[str] = Field(default_factory=list)
    font_stress_tested: bool = False
    font_stress_ok: bool = True
    index_backlink_tested: bool = False
    index_backlink_ok: bool = True
    console_errors: int = 0
    details: dict[str, Any] = Field(default_factory=dict)


class ReaderQAReport(BaseModel):
    """Complete EPUB 3 simulated-reader QA report persisted in `<qa_dir>/qa_report.json`."""

    ok: bool
    structural_ok: bool
    reader_ok: bool
    epub_path: str
    qa_dir: str
    report_json_path: str
    report_md_path: str
    browser_used: str
    runtime_dir: str
    validation: ValidationReport
    epubcheck: EpubcheckResult
    viewports: list[ViewportSummary] = Field(default_factory=list)
    dom_issues: list[QAIssue] = Field(default_factory=list)
    screenshots: list[ScreenshotRecord] = Field(default_factory=list)
    visual_batches: list[VisualBatch] = Field(default_factory=list)
    visual_review: VisualQAReview | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
