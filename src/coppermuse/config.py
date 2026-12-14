"""Application settings and provider configuration for CopperMuse."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = Literal["gemini", "deepseek", "openai", "grok"]
TaskRole = Literal["vision", "reasoning", "critic"]


class CopperMuseSettings(BaseSettings):
    """Centralized configuration loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # Role-based model routing
    vision_provider: ProviderName = Field(
        default="gemini",
        alias="COPPERMUSE_VISION_PROVIDER",
    )
    reasoning_provider: ProviderName = Field(
        default="deepseek",
        alias="COPPERMUSE_REASONING_PROVIDER",
    )
    critic_provider: ProviderName | None = Field(
        default=None,
        alias="COPPERMUSE_CRITIC_PROVIDER",
    )

    # Google Gemini
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_base_url: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta",
        alias="GEMINI_BASE_URL",
    )
    gemini_model: str = Field(default="gemini-2.5-pro", alias="GEMINI_MODEL")

    # DeepSeek
    deepseek_api_key: str = Field(default="", alias="DEEPSEEK_API_KEY")
    deepseek_base_url: str = Field(
        default="https://api.deepseek.com/v1",
        alias="DEEPSEEK_BASE_URL",
    )
    deepseek_model: str = Field(default="deepseek-chat", alias="DEEPSEEK_MODEL")

    # OpenAI (GPT series)
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_base_url: str = Field(
        default="https://api.openai.com/v1",
        alias="OPENAI_BASE_URL",
    )
    openai_model: str = Field(default="gpt-4o", alias="OPENAI_MODEL")

    # xAI Grok
    grok_api_key: str = Field(default="", alias="GROK_API_KEY")
    grok_base_url: str = Field(
        default="https://api.x.ai/v1",
        alias="GROK_BASE_URL",
    )
    grok_model: str = Field(default="grok-2-vision-latest", alias="GROK_MODEL")

    # EasyEDA Pro CLI
    lceda_cli_bin: str = Field(default="lceda-pro", alias="LCEDA_CLI_BIN")
    lceda_timeout_ms: int = Field(default=60000, alias="LCEDA_TIMEOUT_MS")

    # Runtime workspace output directory
    output_dir: Path = Field(default=Path("outputs"), alias="COPPERMUSE_OUTPUT_DIR")

    def get_api_key(self, provider: ProviderName) -> str:
        """Return raw API key for the requested provider."""
        mapping: dict[ProviderName, str] = {
            "gemini": self.gemini_api_key,
            "deepseek": self.deepseek_api_key,
            "openai": self.openai_api_key,
            "grok": self.grok_api_key,
        }
        return mapping[provider].strip()

    def get_model(self, provider: ProviderName) -> str:
        """Return configured model name for the requested provider."""
        mapping: dict[ProviderName, str] = {
            "gemini": self.gemini_model,
            "deepseek": self.deepseek_model,
            "openai": self.openai_model,
            "grok": self.grok_model,
        }
        return mapping[provider].strip()

    def get_base_url(self, provider: ProviderName) -> str:
        """Return configured API base URL for the requested provider."""
        mapping: dict[ProviderName, str] = {
            "gemini": self.gemini_base_url,
            "deepseek": self.deepseek_base_url,
            "openai": self.openai_base_url,
            "grok": self.grok_base_url,
        }
        return mapping[provider].strip().rstrip("/")

    def is_provider_configured(self, provider: ProviderName) -> bool:
        """Return True if an API key is configured for the provider."""
        return bool(self.get_api_key(provider))

    def resolve_role_provider(self, role: TaskRole) -> ProviderName:
        """Resolve which provider handles a given agent task role."""
        if role == "vision":
            return self.vision_provider
        if role == "reasoning":
            return self.reasoning_provider
        if role == "critic":
            return self.critic_provider or self.vision_provider
        raise ValueError(f"Unsupported task role: {role}")

    def provider_status_summary(self) -> dict[str, dict[str, object]]:
        """Return safe, secret-free diagnostic status for all four providers."""
        summary: dict[str, dict[str, object]] = {}
        for name in ("gemini", "deepseek", "openai", "grok"):
            provider_name: ProviderName = name  # type: ignore[assignment]
            key = self.get_api_key(provider_name)
            summary[name] = {
                "configured": bool(key),
                "model": self.get_model(provider_name),
                "base_url": self.get_base_url(provider_name),
                "key_hint": f"{key[:4]}...({len(key)} chars)" if len(key) >= 8 else ("set" if key else "missing"),
            }
        return summary
