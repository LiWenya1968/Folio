"""Layered configuration loading, validation, and model slot routing for folio."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any, Literal

from platformdirs import user_cache_dir
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PresetName = Literal["eco", "balanced", "max"]
XRayMode = Literal["wikidata", "document"]
EffortLevel = Literal["none", "minimal", "low", "medium", "high", "extra", "max"]

VALID_EFFORTS: frozenset[str] = frozenset(
    {"none", "minimal", "low", "medium", "high", "extra", "max"}
)

SLOT_NAMES: tuple[str, ...] = (
    "layout_scout",
    "ocr_fallback",
    "clean_patch",
    "entity_extract",
    "entity_arbiter",
    "translate",
    "xray_cards",
)

ANTIGRAVITY_AVAILABLE_MODELS: tuple[dict[str, Any], ...] = (
    {
        "id": "gemini-4-helium",
        "label": "Gemini 4 Helium",
        "tier": "helium",
        "efforts": ["low", "medium", "high", "extra"],
    },
    {
        "id": "gemini-4-neon",
        "label": "Gemini 4 Neon",
        "tier": "neon",
        "efforts": ["low", "medium", "high", "extra"],
    },
    {
        "id": "gemini-4-carbon",
        "label": "Gemini 4 Carbon",
        "tier": "neon",
        "efforts": ["low", "medium", "high"],
    },
    {
        "id": "claude-sonnet-5.5",
        "label": "Claude Sonnet 5.5 (Thinking)",
        "tier": "neon",
        "efforts": ["low", "medium", "high"],
    },
    {
        "id": "claude-opus-5.5",
        "label": "Claude Opus 5.5 (Thinking)",
        "tier": "neon",
        "efforts": ["low", "medium", "high"],
    },
)

PRESET_SLOTS: dict[PresetName, dict[str, str]] = {
    "eco": {
        "layout_scout": "gemini-4-helium:low",
        "ocr_fallback": "off",
        "clean_patch": "gemini-4-helium:low",
        "entity_extract": "gemini-4-helium:low",
        "entity_arbiter": "gemini-4-helium:medium",
        "translate": "gemini-4-helium:medium",
        "xray_cards": "gemini-4-helium:low",
    },
    "balanced": {
        "layout_scout": "gemini-4-helium:medium",
        "ocr_fallback": "gemini-4-helium:medium",
        "clean_patch": "gemini-4-helium:medium",
        "entity_extract": "gemini-4-helium:medium",
        "entity_arbiter": "gemini-4-neon:high",
        "translate": "gemini-4-neon:medium",
        "xray_cards": "gemini-4-neon:medium",
    },
    "max": {
        "layout_scout": "gemini-4-helium:medium",
        "ocr_fallback": "gemini-4-neon:high",
        "clean_patch": "gemini-4-neon:high",
        "entity_extract": "gemini-4-neon:medium",
        "entity_arbiter": "gemini-4-neon:high",
        "translate": "gemini-4-neon:high",
        "xray_cards": "gemini-4-neon:medium",
    },
}


class ConfigError(ValueError):
    """Raised when configuration syntax, keys, or slot specs are invalid."""


class SlotRoute(BaseModel):
    """Resolved model and reasoning effort routing for a single pipeline slot."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    model: str | None = None
    effort: EffortLevel | None = None

    @model_validator(mode="after")
    def _check_consistency(self) -> SlotRoute:
        if not self.enabled:
            self.model = None
            self.effort = None
            return self
        if not self.model or not self.model.strip():
            raise ValueError("Enabled slot route must specify a non-empty model name")
        if self.effort is None:
            raise ValueError("Enabled slot route must specify an effort level")
        return self

    @property
    def spec(self) -> str:
        """Canonical string specification (`model:effort` or `off`)."""
        if not self.enabled:
            return "off"
        return f"{self.model}:{self.effort}"

    def to_resolved_dict(self) -> dict[str, Any]:
        return {
            "spec": self.spec,
            "enabled": self.enabled,
            "model": self.model,
            "effort": self.effort,
        }


def parse_slot_spec(raw: str | dict[str, Any] | SlotRoute) -> SlotRoute:
    """Parse a slot override value (`model:effort`, `off`, or mapping) into SlotRoute."""
    if isinstance(raw, SlotRoute):
        return raw
    if isinstance(raw, dict):
        if raw.get("enabled") is False or str(raw.get("spec", "")).strip().lower() == "off":
            return SlotRoute(enabled=False, model=None, effort=None)
        if "spec" in raw:
            return parse_slot_spec(str(raw["spec"]))
        return SlotRoute.model_validate(raw)
    if not isinstance(raw, str):
        raise ConfigError(f"Unsupported slot route value: {raw!r}")

    text = raw.strip()
    if not text:
        raise ConfigError("Slot route specification cannot be empty")
    if text.lower() == "off":
        return SlotRoute(enabled=False, model=None, effort=None)

    if ":" not in text:
        raise ConfigError(f"Invalid slot spec {raw!r}: expected '<model>:<effort>' or 'off'")
    model_part, effort_part = text.rsplit(":", 1)
    model_name = model_part.strip()
    effort_name = effort_part.strip().lower()
    if not model_name:
        raise ConfigError(f"Invalid slot spec {raw!r}: missing model name before ':'")
    if effort_name not in VALID_EFFORTS:
        valid = ", ".join(sorted(VALID_EFFORTS))
        raise ConfigError(f"Invalid effort {effort_part!r} in {raw!r}: must be one of {valid}")
    return SlotRoute(enabled=True, model=model_name, effort=effort_name)  # type: ignore[arg-type]


class SlotsConfig(BaseModel):
    """Routing configuration for all 7 independent folio functional slots."""

    model_config = ConfigDict(extra="forbid")

    layout_scout: SlotRoute
    ocr_fallback: SlotRoute
    clean_patch: SlotRoute
    entity_extract: SlotRoute
    entity_arbiter: SlotRoute
    translate: SlotRoute
    xray_cards: SlotRoute

    @field_validator(*SLOT_NAMES, mode="before")
    @classmethod
    def _coerce_slot(cls, value: Any) -> SlotRoute:
        return parse_slot_spec(value)

    def get(self, slot_name: str) -> SlotRoute:
        if slot_name not in SLOT_NAMES:
            raise ConfigError(f"Unknown slot {slot_name!r}; expected one of {SLOT_NAMES}")
        return getattr(self, slot_name)

    def to_resolved_dict(self) -> dict[str, dict[str, Any]]:
        return {name: getattr(self, name).to_resolved_dict() for name in SLOT_NAMES}


class XRayConfig(BaseModel):
    """X-Ray entity extraction, Wikidata lookup, and restrained injection settings."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    # "wikidata" = external Wikidata/Wikipedia grounding (history/non-fiction);
    # "document" = strictly in-document X-Ray for original fiction / messy manuscripts.
    mode: XRayMode = "wikidata"
    # In "document" mode: True = spoiler-free debut-only summary; False = full-book overview.
    spoiler_free: bool = True
    # 0 = first appearance only across the book; >0 = allow re-annotation after N chapters
    reappear_chapter_gap: int = Field(default=0, ge=0, le=50)
    skip_common_entities: bool = True
    common_sitelinks_threshold: int = Field(default=80, ge=0, le=500)
    source_lang: str = "en"
    target_lang: str = "zh"
    wikidata_timeout_sec: float = Field(default=15.0, gt=0.0, le=120.0)
    wikidata_cache_path: str | None = None
    max_batch_nodes: int = Field(default=20, ge=1, le=200)


class EmitConfig(BaseModel):
    """EPUB 3 compilation preferences."""

    model_config = ConfigDict(extra="forbid")

    inline_toc: bool = False
    include_xray_index: bool = True
    xray_index_title: str = "人物与专名索引"
    xray_badge_label: str = "释"


class LLMConfig(BaseModel):
    """Headless CLI LLM endpoint configuration (not used in Antigravity plugin Subagent mode)."""

    model_config = ConfigDict(extra="forbid")

    provider: Literal["auto", "openai", "google_genai", "vertex"] = "auto"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key_env: str = "OPENAI_API_KEY"
    google_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    google_api_key_env: str = "GEMINI_API_KEY"
    vertex_base_url: str | None = None
    vertex_project: str | None = None
    vertex_location: str = "global"
    vertex_api_key_env: str = "GOOGLE_CLOUD_ACCESS_TOKEN"
    timeout_sec: float = Field(default=120.0, gt=0.0, le=600.0)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)


class TranslateConfig(BaseModel):
    """Terminology-locked micro-batch translation parameters."""

    model_config = ConfigDict(extra="forbid")

    glossary_enabled: bool = True
    min_batch_chars: int = Field(default=1500, ge=50, le=10000)
    max_batch_chars: int = Field(default=2500, ge=100, le=20000)
    max_retries: int = Field(default=2, ge=0, le=5)
    source_lang: str = "en"
    target_lang: str = "zh"

    @model_validator(mode="after")
    def _check_bounds(self) -> TranslateConfig:
        if self.min_batch_chars > self.max_batch_chars:
            raise ValueError("min_batch_chars cannot exceed max_batch_chars")
        return self


class OCRConfig(BaseModel):
    """Local PP-OCRv6 medium and scanned PDF rasterization settings."""

    model_config = ConfigDict(extra="forbid")

    dpi: int = Field(default=300, ge=72, le=600)
    confidence_threshold: float = Field(default=0.78, ge=0.0, le=1.0)
    furigana_width_ratio: float = Field(default=0.55, gt=0.1, lt=1.0)
    weights_dir: str | None = None
    model_family: str = "PP-OCRv6-medium"
    expected_license: str = "Apache-2.0"
    use_cls: bool = False
    enable_cpu_mem_arena: bool = True
    workers: int = Field(default=0, ge=0, le=32)
    intra_op_num_threads: int = Field(default=0, ge=0, le=64)
    resume: bool = True
    reconstruct_structure: bool = True
    extract_images: bool = True


class QAConfig(BaseModel):
    """Simulated-reader EPUB 3 QA settings (foliate-js MIT + Playwright Apache-2.0)."""

    model_config = ConfigDict(extra="forbid")

    browser: Literal["auto", "chrome", "msedge", "chromium"] = "auto"
    executable_path: str | None = None
    viewports: list[str] = Field(default_factory=lambda: ["mobile", "tablet"])
    run_epubcheck: bool = True
    epubcheck_path: str | None = None
    max_pages_per_chapter: int = Field(default=3, ge=1, le=20)
    max_images_per_batch: int = Field(default=8, ge=1, le=8)
    timeout_sec: float = Field(default=180.0, gt=10.0, le=600.0)
    runtime_dir: str | None = None

    @field_validator("viewports")
    @classmethod
    def _check_viewports_non_empty(cls, value: list[str]) -> list[str]:
        cleaned = [v.strip() for v in value if isinstance(v, str) and v.strip()]
        if not cleaned:
            raise ValueError("qa.viewports must contain at least one viewport preset or WxH spec")
        return cleaned


class FolioConfig(BaseModel):
    """Fully resolved runtime configuration for folio."""

    model_config = ConfigDict(extra="forbid")

    preset: PresetName = "balanced"
    slots: SlotsConfig
    xray: XRayConfig = Field(default_factory=XRayConfig)
    emit: EmitConfig = Field(default_factory=EmitConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    translate: TranslateConfig = Field(default_factory=TranslateConfig)
    ocr: OCRConfig = Field(default_factory=OCRConfig)
    qa: QAConfig = Field(default_factory=QAConfig)
    layers_loaded: list[str] = Field(default_factory=list)

    @property
    def entity_pipeline_enabled(self) -> bool:
        """Whether entity extraction/grounding/arbitration is needed (glossary locking or X-Ray)."""
        return self.translate.glossary_enabled or self.xray.enabled

    @property
    def xray_cards_enabled(self) -> bool:
        """Whether reader-facing X-Ray blurb drafting should run."""
        return self.xray.enabled and self.slots.xray_cards.enabled

    def effective_slot_active(self, slot_name: str) -> bool:
        """Return whether a pipeline slot is effectively active under current feature toggles."""
        route = self.slots.get(slot_name)
        if not route.enabled:
            return False
        if slot_name in {"entity_extract", "entity_arbiter"}:
            return self.entity_pipeline_enabled
        if slot_name == "xray_cards":
            return self.xray.enabled
        return True

    def to_resolved_payload(self) -> dict[str, Any]:
        return {
            "preset": self.preset,
            "features": {
                "glossary_enabled": self.translate.glossary_enabled,
                "xray_enabled": self.xray.enabled,
                "xray_mode": self.xray.mode,
                "xray_spoiler_free": self.xray.spoiler_free,
                "entity_pipeline_enabled": self.entity_pipeline_enabled,
                "xray_index_active": self.xray.enabled and self.emit.include_xray_index,
            },
            "slots": self.slots.to_resolved_dict(),
            "xray": self.xray.model_dump(mode="json"),
            "emit": self.emit.model_dump(mode="json"),
            "llm": self.llm.model_dump(mode="json"),
            "translate": self.translate.model_dump(mode="json"),
            "ocr": self.ocr.model_dump(mode="json"),
            "qa": self.qa.model_dump(mode="json"),
            "layers_loaded": list(self.layers_loaded),
        }


def default_global_config_path() -> Path:
    """Return `~/.config/folio/config.toml` per project specification."""
    return Path.home() / ".config" / "folio" / "config.toml"


def default_cache_dir() -> Path:
    """Return OS user cache directory for shared weights and Wikidata cache."""
    return Path(user_cache_dir("folio"))


_WINDOWS_RESERVED_SLUGS: frozenset[str] = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)

# Host executable paths, filesystem cache paths, and LLM API endpoints/env vars that
# an untrusted workspace `folio.toml` must NOT override (prevents workspace-config RCE
# and API-key exfiltration). Users should configure these in global `~/.config/folio/config.toml`
# or via explicit CLI `--override`.
RESTRICTED_WORKSPACE_KEYS: dict[str, frozenset[str]] = {
    "qa": frozenset({"executable_path", "epubcheck_path", "runtime_dir"}),
    "ocr": frozenset({"weights_dir"}),
    "xray": frozenset({"wikidata_cache_path"}),
    "llm": frozenset(
        {
            "openai_base_url",
            "openai_api_key_env",
            "google_base_url",
            "google_api_key_env",
            "vertex_base_url",
            "vertex_api_key_env",
        }
    ),
}

_BUILTIN_SECTION_DEFAULTS: dict[str, dict[str, Any]] = {
    "qa": QAConfig().model_dump(),
    "ocr": OCRConfig().model_dump(),
    "xray": XRayConfig().model_dump(),
    "llm": LLMConfig().model_dump(),
}


def validate_book_slug(book_slug: str) -> str:
    """Reject path traversal, absolute paths, Windows device names, or empty slugs."""
    cleaned = book_slug.strip()
    base_name = cleaned.split(".", 1)[0].lower()
    if (
        not cleaned
        or cleaned in {".", ".."}
        or cleaned.endswith(".")
        or base_name in _WINDOWS_RESERVED_SLUGS
        or "/" in cleaned
        or "\\" in cleaned
        or ":" in cleaned
        or ".." in cleaned
        or any(ord(ch) < 32 for ch in cleaned)
        or Path(cleaned).is_absolute()
    ):
        raise ConfigError(
            f"Invalid book slug {book_slug!r}: "
            "must be a single safe path segment without separators or reserved device names"
        )
    return cleaned


def build_dir_for_book(workspace: Path, book_slug: str) -> Path:
    """Return `<workspace>/.book_build/<book_slug>` with strict path-containment validation."""
    safe_slug = validate_book_slug(book_slug)
    build_root = (workspace / ".book_build").resolve()
    target = (build_root / safe_slug).resolve()
    if not target.is_relative_to(build_root) or target == build_root:
        raise ConfigError(f"Book slug {book_slug!r} escapes .book_build directory")
    return target


def _read_toml_file(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ConfigError(f"Failed to read config file {path}: {exc}") from exc
    try:
        data = tomllib.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Invalid TOML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Config root in {path} must be a TOML table")
    return data


def _coerce_cli_scalar(raw_val: str) -> Any:
    low = raw_val.strip().lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        return int(raw_val)
    except ValueError:
        pass
    try:
        return float(raw_val)
    except ValueError:
        pass
    return raw_val


def _coerce_nullable_str(raw_val: str) -> str | None:
    stripped = raw_val.strip()
    if not stripped or stripped.lower() in {"null", "none"}:
        return None
    return stripped


def _parse_cli_overrides(overrides: list[str] | tuple[str, ...]) -> dict[str, Any]:
    """Parse repeatable CLI `--override key=value` items into a nested layer dict."""
    layer: dict[str, Any] = {}
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"Invalid override {item!r}: expected 'key=value'")
        key_raw, val_raw = item.split("=", 1)
        key = key_raw.strip()
        val = val_raw.strip()
        if not key:
            raise ConfigError(f"Invalid override {item!r}: empty key")

        if key == "preset":
            layer["preset"] = val
        elif key == "xray":
            layer.setdefault("xray", {})["enabled"] = _coerce_cli_scalar(val)
        elif key == "xray_mode":
            layer.setdefault("xray", {})["mode"] = val.lower()
        elif key == "glossary":
            layer.setdefault("translate", {})["glossary_enabled"] = _coerce_cli_scalar(val)
        elif key in SLOT_NAMES:
            layer.setdefault("slots", {})[key] = val
        elif key.startswith("slots."):
            slot_name = key.split(".", 1)[1]
            if slot_name not in SLOT_NAMES:
                raise ConfigError(f"Unknown slot override {key!r}")
            layer.setdefault("slots", {})[slot_name] = val
        elif key.startswith("xray."):
            subkey = key.split(".", 1)[1]
            if subkey == "wikidata_cache_path":
                layer.setdefault("xray", {})[subkey] = _coerce_nullable_str(val)
            elif subkey in {"source_lang", "target_lang", "mode"}:
                layer.setdefault("xray", {})[subkey] = val.lower() if subkey == "mode" else val
            else:
                layer.setdefault("xray", {})[subkey] = _coerce_cli_scalar(val)
        elif key.startswith("emit."):
            subkey = key.split(".", 1)[1]
            if subkey in {"xray_index_title", "xray_badge_label"}:
                layer.setdefault("emit", {})[subkey] = val
            else:
                layer.setdefault("emit", {})[subkey] = _coerce_cli_scalar(val)
        elif key.startswith("llm."):
            subkey = key.split(".", 1)[1]
            if subkey in {"vertex_base_url", "vertex_project"}:
                layer.setdefault("llm", {})[subkey] = _coerce_nullable_str(val)
            elif subkey in {
                "provider",
                "openai_base_url",
                "openai_api_key_env",
                "google_base_url",
                "google_api_key_env",
                "vertex_location",
                "vertex_api_key_env",
            }:
                layer.setdefault("llm", {})[subkey] = val
            else:
                layer.setdefault("llm", {})[subkey] = _coerce_cli_scalar(val)
        elif key.startswith("translate."):
            subkey = key.split(".", 1)[1]
            if subkey in {"source_lang", "target_lang"}:
                layer.setdefault("translate", {})[subkey] = val
            else:
                layer.setdefault("translate", {})[subkey] = _coerce_cli_scalar(val)
        elif key.startswith("ocr."):
            subkey = key.split(".", 1)[1]
            if subkey == "weights_dir":
                layer.setdefault("ocr", {})[subkey] = _coerce_nullable_str(val)
            elif subkey in {"model_family", "expected_license"}:
                layer.setdefault("ocr", {})[subkey] = val
            else:
                layer.setdefault("ocr", {})[subkey] = _coerce_cli_scalar(val)
        elif key.startswith("qa."):
            subkey = key.split(".", 1)[1]
            if subkey in {"executable_path", "epubcheck_path", "runtime_dir"}:
                layer.setdefault("qa", {})[subkey] = _coerce_nullable_str(val)
            elif subkey == "viewports":
                layer.setdefault("qa", {})[subkey] = [
                    v.strip() for v in val.split(",") if v.strip()
                ]
            elif subkey == "browser":
                layer.setdefault("qa", {})[subkey] = val
            else:
                layer.setdefault("qa", {})[subkey] = _coerce_cli_scalar(val)
        else:
            raise ConfigError(
                f"Unsupported override key {key!r}. Use 'preset', 'xray', 'xray_mode', "
                f"'glossary', a slot name ({', '.join(SLOT_NAMES)}), 'slots.<name>', "
                "'xray.<field>', 'emit.<field>', 'llm.<field>', 'translate.<field>', "
                "'ocr.<field>', or 'qa.<field>'."
            )
    return layer


def _validate_layer_keys(layer: dict[str, Any], source_label: str) -> None:
    allowed_top = {"preset", "slots", "xray", "emit", "llm", "translate", "ocr", "qa"}
    unknown_top = set(layer.keys()) - allowed_top
    if unknown_top:
        raise ConfigError(
            f"Unknown top-level config key(s) in {source_label}: {sorted(unknown_top)}"
        )
    if "slots" in layer:
        if not isinstance(layer["slots"], dict):
            raise ConfigError(f"'slots' in {source_label} must be a table")
        unknown_slots = set(layer["slots"].keys()) - set(SLOT_NAMES)
        if unknown_slots:
            raise ConfigError(f"Unknown slot name(s) in {source_label}: {sorted(unknown_slots)}")


def _enforce_workspace_security_policy(layer: dict[str, Any], source_label: str) -> None:
    """Reject host executable paths and API endpoint overrides in untrusted workspace folio.toml."""
    for section, restricted_keys in RESTRICTED_WORKSPACE_KEYS.items():
        sec_data = layer.get(section)
        if not isinstance(sec_data, dict):
            continue
        defaults = _BUILTIN_SECTION_DEFAULTS.get(section, {})
        for key in sorted(restricted_keys):
            if key not in sec_data:
                continue
            val = sec_data[key]
            default_val = defaults.get(key)
            if val is None or val == "" or val == default_val:
                continue
            raise ConfigError(
                f"Security policy: workspace config {source_label} cannot override restricted "
                f"host path or API endpoint '{section}.{key}'. Set it in global "
                "~/.config/folio/config.toml or pass an explicit CLI --override."
            )


def resolve_config(
    *,
    workspace: Path | None = None,
    global_config_path: Path | None = None,
    preset: PresetName | None = None,
    overrides: list[str] | tuple[str, ...] = (),
    include_workspace: bool = True,
    allow_untrusted_workspace_overrides: bool = False,
) -> FolioConfig:
    """Resolve configuration in strict precedence order.

    Precedence:
      1. Built-in defaults (for resolved preset)
      2. Global user config (`~/.config/folio/config.toml`)
      3. Workspace config (`<workspace>/folio.toml`, when `include_workspace=True`)
      4. CLI `--preset` and `--override`
    """
    workspace_dir = (workspace or Path.cwd()).resolve()
    global_path = (
        global_config_path.resolve()
        if global_config_path is not None
        else default_global_config_path()
    )
    workspace_cfg_path = workspace_dir / "folio.toml"

    layers_loaded: list[str] = ["builtin"]
    raw_layers: list[tuple[str, dict[str, Any]]] = []

    if global_path.is_file():
        data = _read_toml_file(global_path)
        _validate_layer_keys(data, str(global_path))
        raw_layers.append((str(global_path), data))
        layers_loaded.append(str(global_path))

    if include_workspace and workspace_cfg_path.is_file():
        data = _read_toml_file(workspace_cfg_path)
        _validate_layer_keys(data, str(workspace_cfg_path))
        if not allow_untrusted_workspace_overrides:
            _enforce_workspace_security_policy(data, str(workspace_cfg_path))
        raw_layers.append((str(workspace_cfg_path), data))
        layers_loaded.append(str(workspace_cfg_path))

    cli_layer = _parse_cli_overrides(overrides)
    if preset is not None and "preset" not in cli_layer:
        cli_layer["preset"] = preset
    if cli_layer:
        _validate_layer_keys(cli_layer, "cli")
        raw_layers.append(("cli", cli_layer))
        layers_loaded.append("cli")

    resolved_preset: str = "balanced"
    for _, layer in raw_layers:
        if "preset" in layer:
            resolved_preset = str(layer["preset"]).strip().lower()

    if resolved_preset not in PRESET_SLOTS:
        raise ConfigError(
            f"Invalid preset {resolved_preset!r}: expected one of {tuple(PRESET_SLOTS)}"
        )

    merged_slots: dict[str, Any] = dict(PRESET_SLOTS[resolved_preset])  # type: ignore[index]
    merged_xray: dict[str, Any] = {}
    merged_emit: dict[str, Any] = {}
    merged_llm: dict[str, Any] = {}
    merged_translate: dict[str, Any] = {}
    merged_ocr: dict[str, Any] = {}
    merged_qa: dict[str, Any] = {}

    for _, layer in raw_layers:
        if "slots" in layer:
            merged_slots.update(layer["slots"])
        if "xray" in layer:
            if not isinstance(layer["xray"], dict):
                raise ConfigError("'xray' section must be a table")
            merged_xray.update(layer["xray"])
        if "emit" in layer:
            if not isinstance(layer["emit"], dict):
                raise ConfigError("'emit' section must be a table")
            merged_emit.update(layer["emit"])
        if "llm" in layer:
            if not isinstance(layer["llm"], dict):
                raise ConfigError("'llm' section must be a table")
            merged_llm.update(layer["llm"])
        if "translate" in layer:
            if not isinstance(layer["translate"], dict):
                raise ConfigError("'translate' section must be a table")
            merged_translate.update(layer["translate"])
        if "ocr" in layer:
            if not isinstance(layer["ocr"], dict):
                raise ConfigError("'ocr' section must be a table")
            merged_ocr.update(layer["ocr"])
        if "qa" in layer:
            if not isinstance(layer["qa"], dict):
                raise ConfigError("'qa' section must be a table")
            merged_qa.update(layer["qa"])

    try:
        return FolioConfig(
            preset=resolved_preset,  # type: ignore[arg-type]
            slots=SlotsConfig.model_validate(merged_slots),
            xray=XRayConfig.model_validate(merged_xray),
            emit=EmitConfig.model_validate(merged_emit),
            llm=LLMConfig.model_validate(merged_llm),
            translate=TranslateConfig.model_validate(merged_translate),
            ocr=OCRConfig.model_validate(merged_ocr),
            qa=QAConfig.model_validate(merged_qa),
            layers_loaded=layers_loaded,
        )
    except Exception as exc:
        if isinstance(exc, ConfigError):
            raise
        raise ConfigError(f"Configuration validation failed: {exc}") from exc
