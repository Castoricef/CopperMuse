"""Unified data structures for multi-model LLM calls."""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from coppermuse.config import ProviderName, TaskRole

MessageRole = Literal["system", "user", "assistant", "tool"]


class ImageInput(BaseModel):
    """Multimodal image payload normalized for any LLM provider."""

    data_base64: str
    mime_type: str = "image/png"
    detail: Literal["auto", "low", "high"] = "auto"

    @classmethod
    def from_file(cls, path: str | Path, *, detail: Literal["auto", "low", "high"] = "auto") -> ImageInput:
        file_path = Path(path)
        raw = file_path.read_bytes()
        guessed_mime, _ = mimetypes.guess_type(file_path.name)
        mime_type = guessed_mime or "image/png"
        return cls(
            data_base64=base64.b64encode(raw).decode("ascii"),
            mime_type=mime_type,
            detail=detail,
        )

    @classmethod
    def from_bytes(
        cls,
        raw: bytes,
        *,
        mime_type: str = "image/png",
        detail: Literal["auto", "low", "high"] = "auto",
    ) -> ImageInput:
        return cls(
            data_base64=base64.b64encode(raw).decode("ascii"),
            mime_type=mime_type,
            detail=detail,
        )

    def to_data_url(self) -> str:
        return f"data:{self.mime_type};base64,{self.data_base64}"


class LLMMessage(BaseModel):
    """Provider-agnostic chat message with optional image attachments."""

    role: MessageRole
    content: str = ""
    images: list[ImageInput] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


class ToolSpec(BaseModel):
    """Unified function-calling tool specification."""

    name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})


class ToolCall(BaseModel):
    """Normalized tool call returned by a model."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class TokenUsage(BaseModel):
    """Normalized token accounting for cross-model benchmarking."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ProviderCapabilities(BaseModel):
    """Declared feature support for a provider/model pair."""

    supports_vision: bool = True
    supports_json_mode: bool = True
    supports_tools: bool = True
    max_context_tokens: int = 128_000


class LLMResponse(BaseModel):
    """Unified response returned by all CopperMuse model providers."""

    provider: ProviderName
    model: str
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = 0.0
    finish_reason: str | None = None


class ProviderHealth(BaseModel):
    """Diagnostic health status of a configured LLM provider."""

    provider: ProviderName
    model: str
    configured: bool
    live_checked: bool = False
    ok: bool = False
    latency_ms: float | None = None
    message: str = ""


class CallRecord(BaseModel):
    """Telemetry record captured by ModelRouter for multi-model eval reports."""

    provider: ProviderName
    model: str
    role: TaskRole | None = None
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    has_images: bool = False
    has_tool_calls: bool = False
