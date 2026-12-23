"""Canonical Intermediate Representation (BookIR) data contracts."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

SourceFormat = Literal["epub", "pdf_digital", "pdf_scan"]
NodeType = Literal[
    "heading",
    "paragraph",
    "blockquote",
    "list_item",
    "footnote_def",
    "image",
    "hr",
    "part_title",
    "dead_toc",
    "generated_toc",
]
EntityType = Literal["person", "place", "org", "term", "work", "event"]
PatchOp = Literal["MERGE", "SPLIT", "DROP_NOISE", "LINK_FOOTNOTE"]


class FootnoteRef(BaseModel):
    """Inline footnote anchor metadata inside an IRNode."""

    ref_id: str
    target_id: str
    label: str
    offset: int = Field(ge=0)


class InlineSpan(BaseModel):
    """Inline formatting span (`em` or `strong`) over `IRNode.text` character offsets."""

    start: int = Field(ge=0)
    end: int = Field(ge=0)
    tag: Literal["em", "strong"]


class BookRecord(BaseModel):
    """Book-level metadata stored in the `books` table."""

    book_id: str
    slug: str
    title: str
    author: str = ""
    language: str = "zh"
    publisher: str = ""
    description: str = ""
    identifier: str = ""
    source_path: str
    source_format: SourceFormat = "epub"
    cover_path: str | None = None
    dead_toc_entries: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class OCRBlock(BaseModel):
    """OCR recognition block stored in `ocr_blocks` (populated by PDF/OCR pipelines)."""

    block_id: str
    book_id: str
    page_num: int
    seq: int
    bbox: list[float] = Field(default_factory=list)
    raw_text: str
    confidence: float = 1.0
    status: str = "raw"
    model_used: str = ""
    effort_used: str = ""


class IRNode(BaseModel):
    """Structural content node stored in `ir_nodes`."""

    node_id: str
    book_id: str
    chapter_idx: int
    chapter_id: str
    chapter_title: str = ""
    seq: int
    node_type: NodeType = "paragraph"
    level: int = 0
    text: str = ""
    rich_data: dict[str, Any] = Field(default_factory=dict)
    translated_text: str | None = None
    source_file: str = ""
    source_anchor: str = ""
    is_stripped: bool = False
    strip_reason: str = ""
    status: str = "ingested"
    model_used: str = ""
    effort_used: str = ""

    @property
    def active_text(self) -> str:
        """Return translated text when available, otherwise original text."""
        return self.translated_text if self.translated_text is not None else self.text

    def footnote_refs(self) -> list[FootnoteRef]:
        raw = self.rich_data.get("footnote_refs", [])
        return [FootnoteRef.model_validate(item) for item in raw]

    def inline_spans(self) -> list[InlineSpan]:
        raw = self.rich_data.get("spans", [])
        return [InlineSpan.model_validate(item) for item in raw]


class EntityContextSample(BaseModel):
    """Context snippet showing where an entity appears for disambiguation."""

    node_id: str
    chapter_idx: int
    snippet: str


class EntityOccurrence(BaseModel):
    """Anchor record linking an entity to a chapter/node mention."""

    node_id: str
    chapter_idx: int
    surface: str


class EntityRecord(BaseModel):
    """Named entity / historical figure / terminology record in `entities`."""

    entity_id: str
    book_id: str
    canonical_name: str
    source_name: str = ""
    aliases: list[str] = Field(default_factory=list)
    entity_type: EntityType = "person"
    surname_key: str = ""
    conflict_group: str = ""
    needs_arbitration: bool = False
    locked: bool = False
    skip_xray: bool = False
    sitelinks_count: int = 0
    wikidata_qid: str = ""
    lifespan: str = ""
    summary: str = ""
    context_samples: list[EntityContextSample] = Field(default_factory=list)
    disambiguation_note: str = ""
    occurrences: list[EntityOccurrence] = Field(default_factory=list)
    status: str = "extracted"
    model_used: str = ""
    effort_used: str = ""

    def all_surface_forms(self) -> list[str]:
        """Return deduplicated surface forms sorted longest-first for safe matching."""
        seen: set[str] = set()
        forms: list[str] = []
        for candidate in [self.canonical_name, *self.aliases, self.source_name]:
            cleaned = candidate.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                forms.append(cleaned)
        forms.sort(key=len, reverse=True)
        return forms


class CleanPatch(BaseModel):
    """Structured non-rewriting patch emitted by cleaning stage."""

    op: PatchOp
    node_ids: list[str] = Field(min_length=1)
    split_at: int | None = None
    footnote_target_id: str | None = None
    reason: str = ""


class ValidationIssue(BaseModel):
    """Single deterministic validation error or warning."""

    code: str
    severity: Literal["error", "warning"] = "error"
    message: str
    location: str = ""


class ValidationReport(BaseModel):
    """Aggregated deterministic validation result."""

    ok: bool
    issues: list[ValidationIssue] = Field(default_factory=list)
    stats: dict[str, Any] = Field(default_factory=dict)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]
