"""Abstract base class and shared helpers for CopperMuse LLM providers."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any, TypeVar

from pydantic import BaseModel

from coppermuse.config import ProviderName
from coppermuse.llm.types import (
    LLMMessage,
    LLMResponse,
    ProviderCapabilities,
    ProviderHealth,
    ToolSpec,
)

TModel = TypeVar("TModel", bound=BaseModel)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


class LLMError(RuntimeError):
    """Base exception for LLM provider failures."""


class ProviderConfigError(LLMError):
    """Raised when required provider credentials or configuration are missing."""


class CapabilityMismatchError(LLMError):
    """Raised when a request requires capabilities unsupported by the selected provider."""


class StructuredOutputError(LLMError):
    """Raised when model output cannot be parsed or validated against a target schema."""


def extract_json_payload(text: str) -> Any:
    """Extract and parse JSON from raw text or fenced markdown JSON blocks."""
    cleaned = text.strip()
    if not cleaned:
        raise StructuredOutputError("Model returned empty content when JSON was expected.")

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    fence_match = _FENCE_RE.search(cleaned)
    if fence_match:
        candidate = fence_match.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # Fallback: locate the outermost JSON object or array span.
    start_obj = cleaned.find("{")
    end_obj = cleaned.rfind("}")
    if start_obj != -1 and end_obj > start_obj:
        try:
            return json.loads(cleaned[start_obj : end_obj + 1])
        except json.JSONDecodeError:
            pass

    start_arr = cleaned.find("[")
    end_arr = cleaned.rfind("]")
    if start_arr != -1 and end_arr > start_arr:
        try:
            return json.loads(cleaned[start_arr : end_arr + 1])
        except json.JSONDecodeError:
            pass

    raise StructuredOutputError(f"Unable to extract valid JSON from model output: {cleaned[:200]!r}")


class BaseLLMProvider(ABC):
    """Uniform interface implemented by Gemini, DeepSeek, OpenAI, and Grok adapters."""

    name: ProviderName
    model: str
    capabilities: ProviderCapabilities

    def __init__(
        self,
        *,
        name: ProviderName,
        model: str,
        api_key: str,
        base_url: str,
        capabilities: ProviderCapabilities,
    ) -> None:
        self.name = name
        self.model = model
        self.api_key = api_key.strip()
        self.base_url = base_url.strip().rstrip("/")
        self.capabilities = capabilities

    def _ensure_configured(self) -> None:
        if not self.api_key:
            raise ProviderConfigError(
                f"Provider '{self.name}' is not configured: missing API key in environment/.env."
            )

    def _validate_request_capabilities(
        self,
        messages: list[LLMMessage],
        tools: list[ToolSpec] | None,
    ) -> None:
        has_images = any(bool(msg.images) for msg in messages)
        if has_images and not self.capabilities.supports_vision:
            raise CapabilityMismatchError(
                f"Provider '{self.name}' with model '{self.model}' does not support image inputs. "
                "Route multimodal tasks to a vision-capable provider (gemini, openai, or grok)."
            )
        if tools and not self.capabilities.supports_tools:
            raise CapabilityMismatchError(
                f"Provider '{self.name}' with model '{self.model}' does not support tool calling."
            )

    @abstractmethod
    def complete(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        json_mode: bool = False,
        json_schema: dict[str, Any] | None = None,
        tools: list[ToolSpec] | None = None,
        timeout: float = 60.0,
    ) -> LLMResponse:
        """Execute a chat completion request and return a normalized LLMResponse."""

    def complete_structured(
        self,
        messages: list[LLMMessage],
        response_model: type[TModel],
        *,
        temperature: float = 0.1,
        max_tokens: int | None = None,
        timeout: float = 60.0,
    ) -> tuple[TModel, LLMResponse]:
        """Request JSON matching a Pydantic schema and return `(validated_model, response)`."""
        schema = response_model.model_json_schema()
        schema_hint = (
            "Respond strictly with a single valid JSON object conforming to this JSON Schema:\n"
            f"{json.dumps(schema, ensure_ascii=False)}"
        )
        augmented = [LLMMessage(role="system", content=schema_hint), *messages]
        response = self.complete(
            augmented,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
            json_schema=schema,
            timeout=timeout,
        )
        raw_obj = extract_json_payload(response.content)
        try:
            parsed = response_model.model_validate(raw_obj)
        except Exception as exc:  # noqa: BLE001
            raise StructuredOutputError(
                f"JSON returned by '{self.name}/{self.model}' failed schema validation: {exc}"
            ) from exc
        return parsed, response

    def healthcheck(self, *, live: bool = False, timeout: float = 20.0) -> ProviderHealth:
        """Verify provider configuration and optionally perform a minimal live ping."""
        if not self.api_key:
            return ProviderHealth(
                provider=self.name,
                model=self.model,
                configured=False,
                live_checked=False,
                ok=False,
                message="API key not configured",
            )
        if not live:
            return ProviderHealth(
                provider=self.name,
                model=self.model,
                configured=True,
                live_checked=False,
                ok=True,
                message="API key configured (offline check)",
            )
        try:
            resp = self.complete(
                [LLMMessage(role="user", content="Reply with exactly: OK")],
                temperature=0.0,
                max_tokens=16,
                timeout=timeout,
            )
            return ProviderHealth(
                provider=self.name,
                model=self.model,
                configured=True,
                live_checked=True,
                ok=True,
                latency_ms=resp.latency_ms,
                message=f"Live response received: {resp.content.strip()[:40]}",
            )
        except Exception as exc:  # noqa: BLE001
            return ProviderHealth(
                provider=self.name,
                model=self.model,
                configured=True,
                live_checked=True,
                ok=False,
                message=f"Live check failed: {exc}",
            )
