"""Concrete LLM provider adapters for Gemini, DeepSeek, OpenAI, and Grok."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

import httpx
from openai import OpenAI

from coppermuse.config import ProviderName, CopperMuseSettings
from coppermuse.llm.base import BaseLLMProvider, LLMError
from coppermuse.llm.types import (
    LLMMessage,
    LLMResponse,
    ProviderCapabilities,
    TokenUsage,
    ToolCall,
    ToolSpec,
)


def infer_capabilities(provider: ProviderName, model: str) -> ProviderCapabilities:
    """Infer default model capabilities from provider and model identifier."""
    lower = model.lower()
    if provider == "gemini":
        return ProviderCapabilities(
            supports_vision=True,
            supports_json_mode=True,
            supports_tools=True,
            max_context_tokens=1_000_000,
        )
    if provider == "openai":
        vision_supported = any(
            token in lower for token in ("gpt-4o", "gpt-4.1", "gpt-4-turbo", "gpt-5", "o1", "o3", "o4", "vision")
        )
        return ProviderCapabilities(
            supports_vision=vision_supported,
            supports_json_mode=True,
            supports_tools=True,
            max_context_tokens=128_000,
        )
    if provider == "grok":
        vision_supported = any(token in lower for token in ("vision", "grok-3", "grok-4", "grok-2-vision"))
        return ProviderCapabilities(
            supports_vision=vision_supported,
            supports_json_mode=True,
            supports_tools=True,
            max_context_tokens=131_072,
        )
    if provider == "deepseek":
        vision_supported = "vl" in lower or "vision" in lower
        tools_supported = "reasoner" not in lower
        return ProviderCapabilities(
            supports_vision=vision_supported,
            supports_json_mode=True,
            supports_tools=tools_supported,
            max_context_tokens=64_000,
        )
    return ProviderCapabilities()


class OpenAICompatibleProvider(BaseLLMProvider):
    """Adapter for OpenAI, DeepSeek, Grok (xAI), and OpenAI-compatible proxies."""

    def __init__(
        self,
        *,
        name: ProviderName,
        model: str,
        api_key: str,
        base_url: str,
        capabilities: ProviderCapabilities | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        super().__init__(
            name=name,
            model=model,
            api_key=api_key,
            base_url=base_url,
            capabilities=capabilities or infer_capabilities(name, model),
        )
        self._http_client = http_client

    def _build_client(self, timeout: float) -> OpenAI:
        if self._http_client is not None:
            return OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                http_client=self._http_client,
                max_retries=0,
            )
        return OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=timeout,
            max_retries=1,
        )

    @staticmethod
    def _serialize_messages(messages: list[LLMMessage]) -> list[dict[str, Any]]:
        payload: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "tool":
                payload.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id or "tool_call",
                        "content": msg.content,
                    }
                )
                continue

            if msg.images:
                parts: list[dict[str, Any]] = []
                if msg.content:
                    parts.append({"type": "text", "text": msg.content})
                for img in msg.images:
                    parts.append(
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": img.to_data_url(),
                                "detail": img.detail,
                            },
                        }
                    )
                payload.append({"role": msg.role, "content": parts})
            else:
                entry: dict[str, Any] = {"role": msg.role, "content": msg.content}
                if msg.name:
                    entry["name"] = msg.name
                payload.append(entry)
        return payload

    @staticmethod
    def _serialize_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in tools
        ]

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
        del json_schema  # Schema instructions are enforced via system prompt + json_object mode.
        self._ensure_configured()
        self._validate_request_capabilities(messages, tools)

        client = self._build_client(timeout=timeout)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": self._serialize_messages(messages),
            "temperature": temperature,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if json_mode and self.capabilities.supports_json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if tools:
            kwargs["tools"] = self._serialize_tools(tools)

        t0 = time.perf_counter()
        try:
            completion = client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"[{self.name}/{self.model}] completion request failed: {exc}") from exc
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        choice = completion.choices[0]
        message = choice.message
        content = message.content or ""

        parsed_tool_calls: list[ToolCall] = []
        for tc in message.tool_calls or []:
            raw_args = tc.function.arguments or "{}"
            try:
                args_dict = json.loads(raw_args)
                if not isinstance(args_dict, dict):
                    args_dict = {"value": args_dict}
            except json.JSONDecodeError:
                args_dict = {"_raw": raw_args}
            parsed_tool_calls.append(
                ToolCall(
                    id=tc.id or f"call_{uuid.uuid4().hex[:8]}",
                    name=tc.function.name,
                    arguments=args_dict,
                )
            )

        usage_obj = completion.usage
        usage = TokenUsage(
            prompt_tokens=getattr(usage_obj, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage_obj, "completion_tokens", 0) or 0,
            total_tokens=getattr(usage_obj, "total_tokens", 0) or 0,
        )

        return LLMResponse(
            provider=self.name,
            model=completion.model or self.model,
            content=content,
            tool_calls=parsed_tool_calls,
            usage=usage,
            latency_ms=round(elapsed_ms, 2),
            finish_reason=choice.finish_reason,
        )


class GeminiProvider(BaseLLMProvider):
    """Native Google Gemini REST adapter using httpx with multimodal & tool support."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        capabilities: ProviderCapabilities | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        super().__init__(
            name="gemini",
            model=model,
            api_key=api_key,
            base_url=base_url,
            capabilities=capabilities or infer_capabilities("gemini", model),
        )
        self._http_client = http_client

    @staticmethod
    def _build_payload(
        messages: list[LLMMessage],
        *,
        temperature: float,
        max_tokens: int | None,
        json_mode: bool,
        tools: list[ToolSpec] | None,
    ) -> dict[str, Any]:
        system_texts: list[str] = []
        contents: list[dict[str, Any]] = []

        for msg in messages:
            if msg.role == "system":
                if msg.content:
                    system_texts.append(msg.content)
                continue

            if msg.role == "tool":
                try:
                    response_obj = json.loads(msg.content) if msg.content else {}
                    if not isinstance(response_obj, dict):
                        response_obj = {"result": response_obj}
                except json.JSONDecodeError:
                    response_obj = {"result": msg.content}
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": msg.name or "tool",
                                    "response": response_obj,
                                }
                            }
                        ],
                    }
                )
                continue

            gemini_role = "model" if msg.role == "assistant" else "user"
            parts: list[dict[str, Any]] = []
            if msg.content:
                parts.append({"text": msg.content})
            for img in msg.images:
                parts.append(
                    {
                        "inlineData": {
                            "mimeType": img.mime_type,
                            "data": img.data_base64,
                        }
                    }
                )
            if not parts:
                parts.append({"text": ""})
            contents.append({"role": gemini_role, "parts": parts})

        generation_config: dict[str, Any] = {"temperature": temperature}
        if max_tokens is not None:
            generation_config["maxOutputTokens"] = max_tokens
        if json_mode:
            generation_config["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": generation_config,
        }
        if system_texts:
            payload["systemInstruction"] = {
                "parts": [{"text": "\n\n".join(system_texts)}]
            }
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters,
                        }
                        for t in tools
                    ]
                }
            ]
        return payload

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
        del json_schema
        self._ensure_configured()
        self._validate_request_capabilities(messages, tools)

        url = f"{self.base_url}/models/{self.model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        payload = self._build_payload(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
            tools=tools,
        )

        t0 = time.perf_counter()
        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=timeout)
        try:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"[gemini/{self.model}] generateContent failed: {exc}") from exc
        finally:
            if owns_client:
                client.close()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMError(f"[gemini/{self.model}] returned no candidates: {data}")

        top = candidates[0]
        parts = (top.get("content") or {}).get("parts") or []
        text_chunks: list[str] = []
        tool_calls: list[ToolCall] = []

        for part in parts:
            if "text" in part and isinstance(part["text"], str):
                text_chunks.append(part["text"])
            if "functionCall" in part and isinstance(part["functionCall"], dict):
                fc = part["functionCall"]
                args = fc.get("args")
                tool_calls.append(
                    ToolCall(
                        id=f"gemini_call_{uuid.uuid4().hex[:8]}",
                        name=str(fc.get("name", "")),
                        arguments=args if isinstance(args, dict) else {"value": args},
                    )
                )

        usage_meta = data.get("usageMetadata") or {}
        usage = TokenUsage(
            prompt_tokens=int(usage_meta.get("promptTokenCount", 0) or 0),
            completion_tokens=int(usage_meta.get("candidatesTokenCount", 0) or 0),
            total_tokens=int(usage_meta.get("totalTokenCount", 0) or 0),
        )

        return LLMResponse(
            provider="gemini",
            model=self.model,
            content="".join(text_chunks),
            tool_calls=tool_calls,
            usage=usage,
            latency_ms=round(elapsed_ms, 2),
            finish_reason=top.get("finishReason"),
        )


def create_provider(
    provider: ProviderName,
    settings: CopperMuseSettings,
    *,
    http_client: httpx.Client | None = None,
) -> BaseLLMProvider:
    """Factory that constructs a configured provider adapter from CopperMuseSettings."""
    api_key = settings.get_api_key(provider)
    model = settings.get_model(provider)
    base_url = settings.get_base_url(provider)

    if provider == "gemini":
        # Automatically support OpenAI-compatible Gemini proxy URLs when configured.
        if base_url.endswith("/openai") or base_url.endswith("/v1"):
            return OpenAICompatibleProvider(
                name="gemini",
                model=model,
                api_key=api_key,
                base_url=base_url,
                http_client=http_client,
            )
        return GeminiProvider(
            model=model,
            api_key=api_key,
            base_url=base_url,
            http_client=http_client,
        )

    return OpenAICompatibleProvider(
        name=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        http_client=http_client,
    )
