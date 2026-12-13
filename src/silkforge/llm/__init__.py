"""Unified multi-model provider layer (Gemini, DeepSeek, OpenAI, Grok)."""

from silkforge.llm.base import (
    BaseLLMProvider,
    CapabilityMismatchError,
    LLMError,
    ProviderConfigError,
    StructuredOutputError,
    extract_json_payload,
)
from silkforge.llm.providers import (
    GeminiProvider,
    OpenAICompatibleProvider,
    create_provider,
    infer_capabilities,
)
from silkforge.llm.router import ModelRouter
from silkforge.llm.types import (
    CallRecord,
    ImageInput,
    LLMMessage,
    LLMResponse,
    ProviderCapabilities,
    ProviderHealth,
    TokenUsage,
    ToolCall,
    ToolSpec,
)

__all__ = [
    "BaseLLMProvider",
    "CallRecord",
    "CapabilityMismatchError",
    "GeminiProvider",
    "ImageInput",
    "LLMError",
    "LLMMessage",
    "LLMResponse",
    "ModelRouter",
    "OpenAICompatibleProvider",
    "ProviderCapabilities",
    "ProviderConfigError",
    "ProviderHealth",
    "StructuredOutputError",
    "TokenUsage",
    "ToolCall",
    "ToolSpec",
    "create_provider",
    "extract_json_payload",
    "infer_capabilities",
]
