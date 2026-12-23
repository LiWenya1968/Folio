"""Simulated-reader EPUB 3 QA powered by foliate-js (MIT) and Playwright (Apache-2.0)."""

from folio.qa.epubcheck import find_epubcheck, run_epubcheck
from folio.qa.models import (
    DEFAULT_VIEWPORTS,
    EpubcheckIssue,
    EpubcheckResult,
    QAIssue,
    ReaderQAReport,
    ScreenshotRecord,
    ViewportSpec,
    ViewportSummary,
    VisualBatch,
    VisualQAFinding,
    VisualQAReview,
)
from folio.qa.reader_qa import commit_visual_qa_review, render_qa_markdown, run_reader_qa
from folio.qa.runtime import (
    BrowserResolution,
    QARuntimeError,
    QARuntimeStatus,
    ensure_qa_runtime,
    inspect_qa_runtime,
    resolve_browser,
    resolve_qa_runtime_dir,
)

__all__ = [
    "BrowserResolution",
    "DEFAULT_VIEWPORTS",
    "EpubcheckIssue",
    "EpubcheckResult",
    "QAIssue",
    "QARuntimeError",
    "QARuntimeStatus",
    "ReaderQAReport",
    "ScreenshotRecord",
    "ViewportSpec",
    "ViewportSummary",
    "VisualBatch",
    "VisualQAFinding",
    "VisualQAReview",
    "commit_visual_qa_review",
    "ensure_qa_runtime",
    "find_epubcheck",
    "inspect_qa_runtime",
    "render_qa_markdown",
    "resolve_browser",
    "resolve_qa_runtime_dir",
    "run_epubcheck",
    "run_reader_qa",
]
