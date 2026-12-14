"""Unit tests for the four-model LLM adapter layer (Gemini, DeepSeek, OpenAI, Grok)."""

from __future__ import annotations

import json
import unittest

import httpx
from pydantic import BaseModel

from coppermuse.config import CopperMuseSettings
from coppermuse.llm import (
    CapabilityMismatchError,
    GeminiProvider,
    ImageInput,
    LLMMessage,
    ModelRouter,
    OpenAICompatibleProvider,
    ProviderConfigError,
    ToolSpec,
    extract_json_payload,
)


class _SamplePlan(BaseModel):
    board_mm: list[float]
    finish: str


def _make_openai_mock_client(captured: list[dict[str, object]], content: str, model: str) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append({"url": str(request.url), "headers": dict(request.headers), "body": body})
        payload = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1734000000,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": content,
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 25,
                "completion_tokens": 15,
                "total_tokens": 40,
            },
        }
        return httpx.Response(200, json=payload)

    return httpx.Client(transport=httpx.MockTransport(handler))


def _make_gemini_mock_client(captured: list[dict[str, object]], text: str, with_tool_call: bool = False) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append({"url": str(request.url), "headers": dict(request.headers), "body": body})
        parts: list[dict[str, object]] = [{"text": text}]
        if with_tool_call:
            parts.append(
                {
                    "functionCall": {
                        "name": "run_drc",
                        "args": {"strict": True},
                    }
                }
            )
        payload = {
            "candidates": [
                {
                    "content": {"role": "model", "parts": parts},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 30,
                "candidatesTokenCount": 20,
                "totalTokenCount": 50,
            },
        }
        return httpx.Response(200, json=payload)

    return httpx.Client(transport=httpx.MockTransport(handler))


class TestMultiModelAdapters(unittest.TestCase):
    def test_extract_json_payload_handles_fenced_and_inline_json(self) -> None:
        self.assertEqual(extract_json_payload('{"a": 1}'), {"a": 1})
        self.assertEqual(extract_json_payload('Here you go:\n```json\n{"a": 2}\n```'), {"a": 2})
        self.assertEqual(extract_json_payload('Result: {"ok": true} done.'), {"ok": True})

    def test_settings_masking_and_role_resolution(self) -> None:
        settings = CopperMuseSettings(
            _env_file=None,
            COPPERMUSE_VISION_PROVIDER="grok",
            COPPERMUSE_REASONING_PROVIDER="deepseek",
            GEMINI_API_KEY="AIzaSySecretKeyValue1234",
            DEEPSEEK_API_KEY="sk-deepseek-secret-9999",
        )
        self.assertEqual(settings.resolve_role_provider("vision"), "grok")
        self.assertEqual(settings.resolve_role_provider("critic"), "grok")
        self.assertEqual(settings.resolve_role_provider("reasoning"), "deepseek")

        summary = settings.provider_status_summary()
        self.assertTrue(summary["gemini"]["configured"])
        self.assertNotIn("SecretKeyValue", str(summary["gemini"]["key_hint"]))
        self.assertFalse(summary["openai"]["configured"])

    def test_gemini_native_multimodal_and_tool_calling(self) -> None:
        captured: list[dict[str, object]] = []
        client = _make_gemini_mock_client(captured, '{"board_mm": [85.6, 54.0], "finish": "ENIG"}', with_tool_call=True)
        provider = GeminiProvider(
            model="gemini-2.5-pro",
            api_key="test-gemini-key",
            http_client=client,
        )
        img = ImageInput.from_bytes(b"\x89PNG\r\n\x1a\nfake", mime_type="image/png")
        resp = provider.complete(
            [
                LLMMessage(role="system", content="You are a PCB artist."),
                LLMMessage(role="user", content="Plan layers", images=[img]),
            ],
            json_mode=True,
            tools=[ToolSpec(name="run_drc", description="Run DRC check")],
        )

        self.assertEqual(resp.provider, "gemini")
        self.assertEqual(resp.usage.total_tokens, 50)
        self.assertEqual(len(resp.tool_calls), 1)
        self.assertEqual(resp.tool_calls[0].name, "run_drc")
        self.assertEqual(resp.tool_calls[0].arguments, {"strict": True})

        req = captured[0]
        self.assertEqual(req["headers"]["x-goog-api-key"], "test-gemini-key")
        body = req["body"]
        assert isinstance(body, dict)
        self.assertIn("systemInstruction", body)
        self.assertEqual(body["generationConfig"]["responseMimeType"], "application/json")
        user_parts = body["contents"][0]["parts"]
        self.assertEqual(user_parts[1]["inlineData"]["mimeType"], "image/png")

    def test_deepseek_blocks_image_input_with_helpful_error(self) -> None:
        provider = OpenAICompatibleProvider(
            name="deepseek",
            model="deepseek-chat",
            api_key="sk-test-deepseek",
            base_url="https://api.deepseek.com/v1",
        )
        img = ImageInput.from_bytes(b"fake-img", mime_type="image/png")
        with self.assertRaises(CapabilityMismatchError):
            provider.complete([LLMMessage(role="user", content="Inspect render", images=[img])])

    def test_missing_api_key_raises_config_error(self) -> None:
        provider = OpenAICompatibleProvider(
            name="openai",
            model="gpt-4o",
            api_key="",
            base_url="https://api.openai.com/v1",
        )
        with self.assertRaises(ProviderConfigError):
            provider.complete([LLMMessage(role="user", content="hello")])

    def test_router_switches_all_four_providers_and_collects_telemetry(self) -> None:
        settings = CopperMuseSettings(
            _env_file=None,
            COPPERMUSE_VISION_PROVIDER="gemini",
            COPPERMUSE_REASONING_PROVIDER="deepseek",
            GEMINI_API_KEY="k-gem",
            DEEPSEEK_API_KEY="k-ds",
            OPENAI_API_KEY="k-oai",
            GROK_API_KEY="k-grok",
        )
        cap_gem: list[dict[str, object]] = []
        cap_ds: list[dict[str, object]] = []
        cap_oai: list[dict[str, object]] = []
        cap_grok: list[dict[str, object]] = []

        router = ModelRouter(
            settings,
            http_clients={
                "gemini": _make_gemini_mock_client(cap_gem, '{"board_mm": [85.6, 54.0], "finish": "ENIG"}'),
                "deepseek": _make_openai_mock_client(cap_ds, '{"board_mm": [85.6, 54.0], "finish": "ENIG"}', "deepseek-chat"),
                "openai": _make_openai_mock_client(cap_oai, "openai ok", "gpt-4o"),
                "grok": _make_openai_mock_client(cap_grok, "grok ok", "grok-2-vision-latest"),
            },
        )

        # Vision role -> Gemini (structured output)
        plan, gem_resp = router.complete_structured(
            [LLMMessage(role="user", content="Plan card")],
            _SamplePlan,
            role="vision",
        )
        self.assertEqual(plan.finish, "ENIG")
        self.assertEqual(gem_resp.provider, "gemini")

        # Reasoning role -> DeepSeek (structured output)
        plan2, ds_resp = router.complete_structured(
            [LLMMessage(role="user", content="Verify DFM")],
            _SamplePlan,
            role="reasoning",
        )
        self.assertEqual(plan2.board_mm, [85.6, 54.0])
        self.assertEqual(ds_resp.provider, "deepseek")

        # Explicit OpenAI and Grok calls with multimodal image
        img = ImageInput.from_bytes(b"img", mime_type="image/png")
        oai_resp = router.complete([LLMMessage(role="user", content="Check", images=[img])], provider="openai")
        grok_resp = router.complete([LLMMessage(role="user", content="Check", images=[img])], provider="grok")
        self.assertEqual(oai_resp.provider, "openai")
        self.assertEqual(grok_resp.provider, "grok")

        summary = router.usage_summary()
        self.assertEqual(set(summary.keys()), {"gemini", "deepseek", "openai", "grok"})
        self.assertEqual(summary["gemini"]["total_tokens"], 50)
        self.assertEqual(summary["deepseek"]["total_tokens"], 40)
        self.assertEqual(summary["openai"]["calls"], 1)
        self.assertEqual(summary["grok"]["calls"], 1)


if __name__ == "__main__":
    unittest.main()
