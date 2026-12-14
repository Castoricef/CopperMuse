"""Role-based multi-model router and telemetry collector for CopperMuse."""

from __future__ import annotations

from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

from coppermuse.config import ProviderName, CopperMuseSettings, TaskRole
from coppermuse.llm.base import BaseLLMProvider
from coppermuse.llm.providers import create_provider
from coppermuse.llm.types import (
    CallRecord,
    LLMMessage,
    LLMResponse,
    ProviderHealth,
    ToolSpec,
)

TModel = TypeVar("TModel", bound=BaseModel)


class ModelRouter:
    """Routes agent nodes to Gemini, DeepSeek, OpenAI, or Grok and logs call metrics."""

    def __init__(
        self,
        settings: CopperMuseSettings | None = None,
        *,
        providers: dict[ProviderName, BaseLLMProvider] | None = None,
        http_clients: dict[ProviderName, httpx.Client] | None = None,
    ) -> None:
        self.settings = settings or CopperMuseSettings()
        self._providers: dict[ProviderName, BaseLLMProvider] = dict(providers or {})
        self._http_clients = dict(http_clients or {})
        self.call_history: list[CallRecord] = []

    def get_provider(self, name: ProviderName) -> BaseLLMProvider:
        """Lazily instantiate and cache a provider by name."""
        if name not in self._providers:
            self._providers[name] = create_provider(
                name,
                self.settings,
                http_client=self._http_clients.get(name),
            )
        return self._providers[name]

    def for_role(self, role: TaskRole) -> BaseLLMProvider:
        """Return the provider configured for a semantic agent role."""
        provider_name = self.settings.resolve_role_provider(role)
        return self.get_provider(provider_name)

    def _record(
        self,
        response: LLMResponse,
        *,
        role: TaskRole | None,
        messages: list[LLMMessage],
    ) -> None:
        self.call_history.append(
            CallRecord(
                provider=response.provider,
                model=response.model,
                role=role,
                latency_ms=response.latency_ms,
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                total_tokens=response.usage.total_tokens,
                has_images=any(bool(m.images) for m in messages),
                has_tool_calls=bool(response.tool_calls),
            )
        )

    def complete(
        self,
        messages: list[LLMMessage],
        *,
        role: TaskRole | None = None,
        provider: ProviderName | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        json_mode: bool = False,
        json_schema: dict[str, Any] | None = None,
        tools: list[ToolSpec] | None = None,
        timeout: float = 60.0,
    ) -> LLMResponse:
        """Dispatch a completion call either by explicit provider or semantic task role."""
        adapter = (
            self.get_provider(provider)
            if provider is not None
            else self.for_role(role or "reasoning")
        )
        response = adapter.complete(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
            json_schema=json_schema,
            tools=tools,
            timeout=timeout,
        )
        self._record(response, role=role, messages=messages)
        return response

    def complete_structured(
        self,
        messages: list[LLMMessage],
        response_model: type[TModel],
        *,
        role: TaskRole | None = None,
        provider: ProviderName | None = None,
        temperature: float = 0.1,
        max_tokens: int | None = None,
        timeout: float = 60.0,
    ) -> tuple[TModel, LLMResponse]:
        """Dispatch a structured Pydantic-validated completion call."""
        adapter = (
            self.get_provider(provider)
            if provider is not None
            else self.for_role(role or "reasoning")
        )
        parsed, response = adapter.complete_structured(
            messages,
            response_model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )
        self._record(response, role=role, messages=messages)
        return parsed, response

    def healthcheck_all(self, *, live: bool = False) -> list[ProviderHealth]:
        """Run health checks across all four supported model providers."""
        results: list[ProviderHealth] = []
        for name in ("gemini", "deepseek", "openai", "grok"):
            provider_name: ProviderName = name  # type: ignore[assignment]
            adapter = self.get_provider(provider_name)
            results.append(adapter.healthcheck(live=live))
        return results

    def usage_summary(self) -> dict[str, dict[str, float | int]]:
        """Aggregate latency and token usage per provider for eval benchmarks."""
        stats: dict[str, dict[str, float | int]] = {}
        for rec in self.call_history:
            bucket = stats.setdefault(
                rec.provider,
                {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "total_latency_ms": 0.0,
                },
            )
            bucket["calls"] = int(bucket["calls"]) + 1
            bucket["prompt_tokens"] = int(bucket["prompt_tokens"]) + rec.prompt_tokens
            bucket["completion_tokens"] = int(bucket["completion_tokens"]) + rec.completion_tokens
            bucket["total_tokens"] = int(bucket["total_tokens"]) + rec.total_tokens
            bucket["total_latency_ms"] = round(float(bucket["total_latency_ms"]) + rec.latency_ms, 2)
        return stats
