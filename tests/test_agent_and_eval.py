"""Unit & integration tests for CopperMuseAgent dual-loop self-healing and 4-model benchmark."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from coppermuse.agent import (
    PCBDesignPlan,
    PlanPatch,
    CopperMuseAgent,
    VisualCritique,
    profile_artwork,
)
from coppermuse.config import ProviderName, CopperMuseSettings
from coppermuse.eda import EasyEDACliBridge
from coppermuse.llm import (
    BaseLLMProvider,
    LLMMessage,
    LLMResponse,
    ModelRouter,
    ProviderCapabilities,
    TokenUsage,
    ToolSpec,
)


class _ScriptedProvider(BaseLLMProvider):
    """Deterministic scripted LLM provider for testing multi-turn Agent self-healing loops."""

    def __init__(self, name: ProviderName, responses: list[str], *, supports_vision: bool = True) -> None:
        super().__init__(
            name=name,
            model=f"mock-{name}",
            api_key="mock-key",
            base_url="https://mock.local/v1",
            capabilities=ProviderCapabilities(supports_vision=supports_vision),
        )
        self._responses = list(responses)
        self.received_messages: list[list[LLMMessage]] = []

    def complete(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        json_mode: bool = False,
        json_schema: dict | None = None,
        tools: list[ToolSpec] | None = None,
        timeout: float = 60.0,
    ) -> LLMResponse:
        del temperature, max_tokens, json_mode, json_schema, tools, timeout
        self.received_messages.append(messages)
        content = self._responses.pop(0)
        return LLMResponse(
            provider=self.name,
            model=self.model,
            content=content,
            usage=TokenUsage(prompt_tokens=100, completion_tokens=60, total_tokens=160),
            latency_ms=12.5,
            finish_reason="stop",
        )


class TestCopperMuseAgentSelfHealing(unittest.TestCase):
    def test_fault_injection_dfm_and_keepout_self_healing_loop(self) -> None:
        """Inject green soldermask + disabled NFC keepout + thin edge clearance; verify autonomous healing."""
        with tempfile.TemporaryDirectory() as tmp:
            front_p = Path(tmp) / "gold_front.png"
            back_p = Path(tmp) / "white_back.png"
            out_dir = Path(tmp) / "HealedBadge.eprj3"

            # Solid gold front intentionally stresses NFC keepout intrusion when keepout is off!
            Image.new("RGB", (428, 270), (255, 224, 96)).save(front_p)
            Image.new("RGB", (428, 270), (246, 245, 240)).save(back_p)

            faulty_plan = PCBDesignPlan(
                project_name="HealedBadge",
                archetype="nfc_glow_badge",
                board_width_mm=85.6,
                board_height_mm=54.0,
                dpi=150,
                soldermask_color="green",  # Fault 1
                edge_clearance_mm=0.10,    # Fault 2
                enable_nfc_glow=True,
                enforce_nfc_keepout=False,  # Fault 3 -> COPPER_IN_KEEPOUT!
            )

            # Reasoning model (DeepSeek) receives DFM errors from iter 1 and emits a targeted patch
            repair_patch = PlanPatch(
                diagnosis="Fixed green soldermask conflict, restored NFC keepout, and increased edge clearance.",
                changes={
                    "soldermask_color": "white",
                    "enforce_nfc_keepout": True,
                    "edge_clearance_mm": 0.50,
                },
                expected_effect="DFM and NFC electromagnetic keepout pass with 0 errors.",
            )
            critic_ok = VisualCritique(
                approved=True,
                visual_score=9.2,
                strengths=["Clean 0% copper in NFC keepout", "Crisp ENIG frame"],
                issues=[],
            )

            deepseek_mock = _ScriptedProvider("deepseek", [repair_patch.model_dump_json()], supports_vision=False)
            gemini_mock = _ScriptedProvider("gemini", [critic_ok.model_dump_json()], supports_vision=True)

            settings = CopperMuseSettings(_env_file=None)
            router = ModelRouter(
                settings,
                providers={"gemini": gemini_mock, "deepseek": deepseek_mock},
            )
            agent = CopperMuseAgent(router=router, settings=settings)

            result = agent.run(
                user_prompt="Build NFC glow badge",
                front_image=front_p,
                back_image=back_p,
                output_dir=out_dir,
                max_iterations=3,
                initial_plan_override=faulty_plan,
                dpi_override=150,
            )

            self.assertTrue(result.success)
            self.assertEqual(result.iterations_used, 2)
            # Iteration 1 must fail DFM and detect both COLOR_SILK_REQUIRES_WHITE_MASK & COPPER_IN_KEEPOUT
            self.assertFalse(result.history[0].dfm_passed)
            self.assertIn("COLOR_SILK_REQUIRES_WHITE_MASK", result.history[0].dfm_violation_codes)
            self.assertIn("COPPER_IN_KEEPOUT", result.history[0].dfm_violation_codes)
            self.assertIsNotNone(result.history[0].repair_patch)
            # Iteration 2 must converge with 0 DFM errors, ERC PASS, and Visual Critic approval!
            self.assertTrue(result.history[1].dfm_passed)
            self.assertTrue(result.history[1].erc_passed)
            self.assertTrue(result.history[1].converged)
            self.assertTrue(Path(result.trace_file).is_file())
            # Multimodal Critic actually received rendered inspection sheet PNGs!
            critic_images = [img for msg in gemini_mock.received_messages[0] for img in msg.images]
            self.assertGreater(len(critic_images), 0)

    def test_visual_critic_rejection_triggers_autonomous_aesthetic_refinement(self) -> None:
        """Even when DFM passes on round 1, Visual Critic rejection must trigger Reflector refinement."""
        with tempfile.TemporaryDirectory() as tmp:
            front_p = Path(tmp) / "art.png"
            out_dir = Path(tmp) / "RefinedCard.eprj3"
            Image.new("RGB", (428, 270), (24, 48, 88)).save(front_p)

            initial_plan = PCBDesignPlan(
                project_name="RefinedCard",
                dpi=150,
                gold_threshold=0.95,
                add_gold_border=False,
            )
            critic_reject = VisualCritique(
                approved=False,
                visual_score=5.2,
                issues=["24K ENIG gold accents are missing; lower gold_threshold and enable border."],
                suggested_adjustments={"gold_threshold": 0.62, "add_gold_border": True},
            )
            critic_approve = VisualCritique(
                approved=True,
                visual_score=9.0,
                strengths=["Balanced 24K ENIG border"],
            )
            repair_patch = PlanPatch(
                diagnosis="Enabled ENIG border and lowered threshold per Visual Critic.",
                changes={"gold_threshold": 0.62, "add_gold_border": True},
            )

            gemini_mock = _ScriptedProvider(
                "gemini",
                [critic_reject.model_dump_json(), critic_approve.model_dump_json()],
                supports_vision=True,
            )
            deepseek_mock = _ScriptedProvider("deepseek", [repair_patch.model_dump_json()], supports_vision=False)
            router = ModelRouter(
                CopperMuseSettings(_env_file=None),
                providers={"gemini": gemini_mock, "deepseek": deepseek_mock},
            )
            agent = CopperMuseAgent(router=router)
            res = agent.run(
                user_prompt="Pure art card",
                front_image=front_p,
                output_dir=out_dir,
                max_iterations=3,
                initial_plan_override=initial_plan,
                dpi_override=150,
            )

            self.assertTrue(res.success)
            self.assertEqual(res.iterations_used, 2)
            self.assertTrue(res.final_plan.add_gold_border)
            self.assertAlmostEqual(res.final_plan.gold_threshold, 0.62)

    def test_optional_live_cli_drc_failure_triggers_self_healing(self) -> None:
        """Verify live `lceda-pro` CLI DRC integrates into the repair loop when connected."""
        with tempfile.TemporaryDirectory() as tmp:
            fake_bin = Path(tmp) / "lceda-pro.exe"
            fake_bin.write_text("stub", encoding="utf-8")
            front_p = Path(tmp) / "art.png"
            out_dir = Path(tmp) / "CliDrcCard.eprj3"
            Image.new("RGB", (428, 270), (24, 48, 88)).save(front_p)

            drc_calls = {"n": 0}

            def mock_cli_runner(cmd: list[str], timeout: float) -> tuple[int, str, str]:
                del timeout
                sub = cmd[1]
                if sub == "doctor":
                    return 0, json.dumps({"ok": True, "value": {"connected": True, "bridgeVersion": "4.1.128"}}), ""
                if sub == "mode":
                    return 0, json.dumps({"ok": True, "value": {"mode": "HALF_OFFLINE"}}), ""
                if sub == "format":
                    return 0, json.dumps({"ok": True, "value": {"ok": True, "summary": {"error": 0, "warning": 0}}}), ""
                if sub == "open":
                    return 0, json.dumps({"ok": True, "value": {"sessionId": "s-99"}}), ""
                if sub == "invoke":
                    code_str = cmd[cmd.index("--code") + 1] if "--code" in cmd else ""
                    if "pcb_Drc" in code_str:
                        drc_calls["n"] += 1
                        passed = drc_calls["n"] >= 2
                        return 0, json.dumps({"ok": True, "value": {"passed": passed}}), ""
                    return 0, json.dumps({"ok": True, "value": {"ready": True, "opened": True, "docReady": True}}), ""
                if sub == "session":
                    return 0, json.dumps({"ok": True, "value": {"status": "closed"}}), ""
                return 1, "", "unexpected"

            bridge = EasyEDACliBridge(cli_bin=str(fake_bin), runner=mock_cli_runner)
            patch = PlanPatch(diagnosis="Widened edge clearance for EDA CLI DRC", changes={"edge_clearance_mm": 0.6})
            deepseek_mock = _ScriptedProvider("deepseek", [patch.model_dump_json()], supports_vision=False)
            router = ModelRouter(CopperMuseSettings(_env_file=None), providers={"deepseek": deepseek_mock})

            agent = CopperMuseAgent(router=router, eda_bridge=bridge)
            res = agent.run(
                user_prompt="Card with CLI DRC",
                front_image=front_p,
                output_dir=out_dir,
                max_iterations=3,
                enable_visual_critic=False,
                enable_cli_drc=True,
                initial_plan_override=PCBDesignPlan(project_name="CliDrcCard", dpi=150),
                dpi_override=150,
            )

            self.assertTrue(res.success)
            self.assertEqual(res.iterations_used, 2)
            self.assertTrue(res.history[0].cli_drc_checked)
            self.assertFalse(res.history[0].cli_drc_passed)
            self.assertTrue(res.history[1].cli_drc_passed)

    def test_four_model_dry_run_benchmark_and_report_generation(self) -> None:
        """Run the full 4-provider x 4-task benchmark in dry-run mode and validate artifacts."""
        repo_root = Path(__file__).resolve().parents[1]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from eval.benchmark import run_benchmark

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "eval_out"
            report = run_benchmark(
                repo_root=repo_root,
                output_dir=out_dir,
                mode="dry-run",
                providers=["gemini", "deepseek", "openai", "grok"],
                dpi=150,
            )
            self.assertEqual(len(report.summaries), 4)
            for summary in report.summaries:
                self.assertEqual(summary.cases_total, 4)
                self.assertEqual(summary.cases_passed, 4, msg=f"{summary.provider} failed: {summary.outcomes}")
                self.assertTrue(summary.fault_heal_passed, msg=f"{summary.provider} did not self-heal!")
                self.assertGreater(summary.total_tokens, 0)

            self.assertTrue((out_dir / "benchmark_report.json").is_file())
            md_text = (out_dir / "BENCHMARK_REPORT.md").read_text(encoding="utf-8")
            for name in ("gemini", "deepseek", "openai", "grok"):
                self.assertIn(name, md_text)

    def test_profile_artwork_detects_transparency_and_gold(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        shield = repo_root / "examples" / "03_shaped_qr_card" / "assets" / "shield_front.png"
        prof = profile_artwork(shield, side="front")
        self.assertTrue(prof.has_transparency)
        self.assertGreater(prof.transparent_ratio, 0.05)
        self.assertGreater(prof.warm_gold_ratio, 0.01)


if __name__ == "__main__":
    unittest.main()
