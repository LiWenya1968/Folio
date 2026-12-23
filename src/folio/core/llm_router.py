"""Lightweight headless LLM router (`httpx`) for OpenAI-compatible & Google GenAI/Vertex.

NOTE: This module is used solely for standalone headless CLI execution (`folio run ...`).
In Antigravity plugin mode, plugin Subagents claim and commit batches directly through the
shared `fetch_batch` / `commit_batch` protocol without invoking this router.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from folio.core.config import LLMConfig

ProviderKind = Literal["openai", "google_genai", "vertex"]
CanonicalEffort = Literal["none", "low", "medium", "high", "extra"]

OPENAI_EFFORT_MAP: dict[CanonicalEffort, str] = {
    "none": "none",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "extra": "xhigh",
}

GOOGLE_THINKING_BUDGET_MAP: dict[CanonicalEffort, int] = {
    "none": 0,
    "low": 1024,
    "medium": 8192,
    "high": 24576,
    "extra": 32768,
}

GOOGLE_THINKING_LEVEL_MAP: dict[CanonicalEffort, str] = {
    "none": "MINIMAL",
    "low": "LOW",
    "medium": "MEDIUM",
    "high": "HIGH",
    "extra": "HIGH",
}


class LLMRouterError(RuntimeError):
    """Raised when an upstream LLM HTTP request fails or returns an invalid payload."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMMessage(BaseModel):
    """Single chat message passed to the unified LLM router."""

    role: Literal["system", "user", "assistant"]
    content: str


class LLMResponse(BaseModel):
    """Normalized completion response returned by the unified LLM router."""

    text: str
    model: str
    effort: str
    provider: ProviderKind
    usage: dict[str, int] = Field(default_factory=dict)
    raw_payload: dict[str, Any] = Field(default_factory=dict)


def normalize_effort(effort: str | None) -> CanonicalEffort:
    """Normalize config effort aliases into the 5 canonical levels (`none`..`extra`)."""
    raw = (effort or "medium").strip().lower()
    if raw in {"none", "off"}:
        return "none"
    if raw in {"minimal", "low"}:
        return "low" if raw == "low" else "none"
    if raw == "medium":
        return "medium"
    if raw == "high":
        return "high"
    if raw in {"extra", "xhigh", "max"}:
        return "extra"
    raise ValueError(
        f"Unsupported effort {effort!r}; expected one of none, low, medium, high, extra"
    )


def map_effort_openai(effort: str | None) -> str:
    """Map unified `folio.toml` effort to OpenAI-compatible `reasoning_effort`."""
    return OPENAI_EFFORT_MAP[normalize_effort(effort)]


def map_effort_google(model: str, effort: str | None) -> dict[str, Any]:
    """Map unified `folio.toml` effort to Google GenAI / Vertex `thinkingConfig`."""
    canon = normalize_effort(effort)
    model_low = model.strip().lower()
    if "gemini-3" in model_low or "gemini-4" in model_low:
        if canon == "none":
            return {"thinkingBudget": 0}
        return {"thinkingLevel": GOOGLE_THINKING_LEVEL_MAP[canon]}
    return {"thinkingBudget": GOOGLE_THINKING_BUDGET_MAP[canon]}


def resolve_provider_and_model(
    model: str,
    config: LLMConfig,
) -> tuple[ProviderKind, str]:
    """Resolve wire provider (`openai` / `google_genai` / `vertex`) and clean wire model name."""
    raw = model.strip()
    if not raw:
        raise LLMRouterError("Model name cannot be empty")

    # Respect explicit provider configuration (e.g., OpenRouter with `google/gemini-2.5-pro`)
    if config.provider != "auto":
        return config.provider, raw

    if "/" in raw:
        prefix, rest = raw.split("/", 1)
        pref_low = prefix.lower()
        rest_clean = rest.strip()
        if not rest_clean:
            raise LLMRouterError(f"Empty model name after provider prefix in {model!r}")
        if pref_low == "openai":
            return "openai", rest_clean
        if pref_low in {"google", "genai", "google_genai"}:
            return "google_genai", rest_clean
        if pref_low == "vertex":
            return "vertex", rest_clean

    low = raw.lower()
    if low.startswith("gemini") or "gemini-" in low:
        if config.vertex_base_url or config.vertex_project:
            return "vertex", raw
        return "google_genai", raw

    return "openai", raw


def _build_openai_request(
    *,
    wire_model: str,
    messages: Sequence[LLMMessage],
    effort: str,
    config: LLMConfig,
    api_key: str,
) -> tuple[str, dict[str, str], dict[str, Any]]:
    base = config.openai_base_url.rstrip("/")
    url = f"{base}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body: dict[str, Any] = {
        "model": wire_model,
        "messages": [{"role": m.role, "content": m.content} for m in messages],
        "temperature": config.temperature,
        "reasoning_effort": map_effort_openai(effort),
    }
    return url, headers, body


def _build_google_request(
    *,
    provider: Literal["google_genai", "vertex"],
    wire_model: str,
    messages: Sequence[LLMMessage],
    effort: str,
    config: LLMConfig,
    api_key: str,
) -> tuple[str, dict[str, str], dict[str, Any]]:
    if provider == "vertex":
        if config.vertex_base_url:
            base = config.vertex_base_url.rstrip("/")
        elif config.vertex_project:
            loc = config.vertex_location.strip().lower() or "global"
            host = (
                "aiplatform.googleapis.com"
                if loc == "global"
                else f"{loc}-aiplatform.googleapis.com"
            )
            base = (
                f"https://{host}/v1/projects/{config.vertex_project}"
                f"/locations/{loc}/publishers/google"
            )
        else:
            raise LLMRouterError(
                "Vertex provider selected but neither llm.vertex_base_url nor "
                "llm.vertex_project is configured."
            )
        url = f"{base}/models/{wire_model}:generateContent"
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
    else:
        base = config.google_base_url.rstrip("/")
        url = f"{base}/models/{wire_model}:generateContent"
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["x-goog-api-key"] = api_key

    system_parts: list[dict[str, str]] = []
    contents: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == "system":
            system_parts.append({"text": msg.content})
        else:
            google_role = "model" if msg.role == "assistant" else "user"
            if contents and contents[-1]["role"] == google_role:
                contents[-1]["parts"].append({"text": msg.content})
            else:
                contents.append({"role": google_role, "parts": [{"text": msg.content}]})
    if not contents:
        raise LLMRouterError("Google GenAI/Vertex requires at least one user/assistant message")

    body: dict[str, Any] = {
        "contents": contents,
        "generationConfig": {
            "temperature": config.temperature,
            "thinkingConfig": map_effort_google(wire_model, effort),
        },
    }
    if system_parts:
        body["systemInstruction"] = {"parts": system_parts}

    return url, headers, body


def _parse_openai_response(data: dict[str, Any]) -> tuple[str, dict[str, int]]:
    choices = data.get("choices") or []
    if not choices:
        raise LLMRouterError(f"OpenAI-compatible response missing 'choices': {data}")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        text = "".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") in {"text", "output_text", None}
        )
    else:
        text = str(content or "")
    raw_usage = data.get("usage") or {}
    usage = {
        "prompt_tokens": int(raw_usage.get("prompt_tokens") or 0),
        "completion_tokens": int(raw_usage.get("completion_tokens") or 0),
        "total_tokens": int(raw_usage.get("total_tokens") or 0),
    }
    return text, usage


def _parse_google_response(data: dict[str, Any]) -> tuple[str, dict[str, int]]:
    if not isinstance(data, dict):
        raise LLMRouterError(f"Google GenAI/Vertex response must be a JSON object: {type(data)}")
    candidates = data.get("candidates") or []
    if not candidates or not isinstance(candidates[0], dict):
        raise LLMRouterError(f"Google GenAI/Vertex response missing 'candidates': {data}")
    content = candidates[0].get("content") or {}
    parts = content.get("parts") or []
    text_chunks: list[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if part.get("thought") is True:
            continue
        if "text" in part and part["text"] is not None:
            text_chunks.append(str(part["text"]))
    text = "".join(text_chunks)
    if not text:
        finish = candidates[0].get("finishReason", "UNKNOWN")
        raise LLMRouterError(
            f"Google GenAI/Vertex returned empty non-thought content (finishReason={finish})"
        )
    raw_usage = data.get("usageMetadata") or {}
    usage = {
        "prompt_tokens": int(raw_usage.get("promptTokenCount") or 0),
        "completion_tokens": int(raw_usage.get("candidatesTokenCount") or 0),
        "total_tokens": int(raw_usage.get("totalTokenCount") or 0),
    }
    return text, usage


class LLMRouter:
    """Headless `httpx` LLM client supporting OpenAI-compatible & Google GenAI/Vertex endpoints."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        *,
        api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config or LLMConfig()
        self._explicit_api_key = api_key
        self._transport = transport
        self._async_transport = async_transport

    def _resolve_api_key(self, provider: ProviderKind) -> str:
        if self._explicit_api_key is not None:
            return self._explicit_api_key
        if provider == "openai":
            return os.environ.get(self.config.openai_api_key_env, "")
        if provider == "vertex":
            return os.environ.get(self.config.vertex_api_key_env, "")
        return os.environ.get(self.config.google_api_key_env, "")

    def build_request(
        self,
        messages: Sequence[LLMMessage],
        *,
        model: str,
        effort: str = "medium",
    ) -> tuple[ProviderKind, str, str, dict[str, str], dict[str, Any]]:
        """Build `(provider, wire_model, url, headers, json_body)` for inspection or dispatch."""
        provider, wire_model = resolve_provider_and_model(model, self.config)
        api_key = self._resolve_api_key(provider)
        if provider == "openai":
            url, headers, body = _build_openai_request(
                wire_model=wire_model,
                messages=messages,
                effort=effort,
                config=self.config,
                api_key=api_key,
            )
        else:
            url, headers, body = _build_google_request(
                provider=provider,
                wire_model=wire_model,
                messages=messages,
                effort=effort,
                config=self.config,
                api_key=api_key,
            )
        return provider, wire_model, url, headers, body

    def complete(
        self,
        messages: Sequence[LLMMessage],
        *,
        model: str,
        effort: str = "medium",
    ) -> LLMResponse:
        """Synchronously dispatch a chat/generateContent request via `httpx`."""
        provider, wire_model, url, headers, body = self.build_request(
            messages, model=model, effort=effort
        )
        try:
            with httpx.Client(
                timeout=self.config.timeout_sec,
                transport=self._transport,
            ) as client:
                resp = client.post(url, headers=headers, json=body)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPStatusError as exc:
            raise LLMRouterError(
                f"LLM HTTP request failed ({provider} {wire_model}): {exc}",
                status_code=exc.response.status_code,
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMRouterError(
                f"LLM HTTP/JSON request failed ({provider} {wire_model}): {exc}"
            ) from exc

        text, usage = (
            _parse_openai_response(data) if provider == "openai" else _parse_google_response(data)
        )
        return LLMResponse(
            text=text,
            model=model,
            effort=effort,
            provider=provider,
            usage=usage,
            raw_payload=data,
        )

    async def acomplete(
        self,
        messages: Sequence[LLMMessage],
        *,
        model: str,
        effort: str = "medium",
    ) -> LLMResponse:
        """Asynchronously dispatch a chat/generateContent request via `httpx.AsyncClient`."""
        provider, wire_model, url, headers, body = self.build_request(
            messages, model=model, effort=effort
        )
        try:
            async with httpx.AsyncClient(
                timeout=self.config.timeout_sec,
                transport=self._async_transport,
            ) as client:
                resp = await client.post(url, headers=headers, json=body)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPStatusError as exc:
            raise LLMRouterError(
                f"LLM HTTP request failed ({provider} {wire_model}): {exc}",
                status_code=exc.response.status_code,
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMRouterError(
                f"LLM HTTP/JSON request failed ({provider} {wire_model}): {exc}"
            ) from exc

        text, usage = (
            _parse_openai_response(data) if provider == "openai" else _parse_google_response(data)
        )
        return LLMResponse(
            text=text,
            model=model,
            effort=effort,
            provider=provider,
            usage=usage,
            raw_payload=data,
        )
