"""Four-model horizontal evaluation harness for CopperMuse (Gemini / DeepSeek / OpenAI / Grok).

Supports:
  - `--mode live`: runs real API requests against every configured provider in `.env`
  - `--mode dry-run`: runs protocol-faithful offline HTTP mocks for all 4 providers to verify
    the full end-to-end orchestration, fault-injection self-healing, and report pipeline.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from coppermuse.agent import PCBDesignPlan, CopperMuseAgent
from coppermuse.config import ProviderName, CopperMuseSettings
from coppermuse.llm import ModelRouter

ALL_PROVIDERS: tuple[ProviderName, ...] = ("gemini", "deepseek", "openai", "grok")


class BenchmarkCaseSpec(BaseModel):
    """Definition of one standardized evaluation task."""

    case_id: str
    title: str
    user_prompt: str
    front_image: str
    back_image: str | None = None
    project_name: str
    max_iterations: int = 3
    fault_injected: bool = False
    initial_plan_override: PCBDesignPlan | None = None


class CaseEvalOutcome(BaseModel):
    """Per-case evaluation metrics for a single model provider."""

    case_id: str
    provider: ProviderName
    model: str
    success: bool
    dfm_passed: bool
    erc_passed: bool | None = None
    iterations_used: int
    self_healed: bool = False
    elapsed_ms: float
    total_tokens: int
    error: str | None = None


class ProviderEvalSummary(BaseModel):
    """Aggregated leaderboard row for one provider across all benchmark cases."""

    provider: ProviderName
    model: str
    mode: Literal["live", "dry-run"]
    cases_total: int
    cases_passed: int
    pass_rate_pct: float
    fault_heal_passed: bool
    avg_iterations: float
    avg_latency_ms: float
    total_tokens: int
    outcomes: list[CaseEvalOutcome] = Field(default_factory=list)


class BenchmarkReport(BaseModel):
    """Full cross-model evaluation artifact."""

    mode: Literal["live", "dry-run"]
    generated_at: str
    dpi: int
    summaries: list[ProviderEvalSummary] = Field(default_factory=list)


def default_benchmark_cases(repo_root: Path) -> list[BenchmarkCaseSpec]:
    """Return the 4 standardized CopperMuse evaluation cases (3 contest cases + fault-injection)."""
    ex1 = repo_root / "examples" / "01_art_gold_card" / "assets"
    ex2 = repo_root / "examples" / "02_nfc_glow_badge" / "assets"
    ex3 = repo_root / "examples" / "03_shaped_qr_card" / "assets"

    # Deliberately faulty initial plan: wrong soldermask color + disabled NFC keepout + thin edge margin
    faulty_plan = PCBDesignPlan(
        project_name="FaultHealNFC",
        archetype="nfc_glow_badge",
        rationale="Intentionally injected multi-fault plan for self-healing verification.",
        board_width_mm=85.6,
        board_height_mm=54.0,
        dpi=200,
        outline_mode="rounded_rect",
        corner_radius_mm=3.0,
        soldermask_color="green",  # Fault 1: violates COLOR_SILK_REQUIRES_WHITE_MASK
        surface_finish="ENIG",
        color_silkscreen=True,
        gold_strategy="luminance_warmth",
        gold_threshold=0.62,
        add_gold_border=True,
        border_inset_mm=2.2,
        border_width_mm=0.65,
        edge_clearance_mm=0.10,  # Fault 2: dangerously thin edge clearance
        enable_nfc_glow=True,
        nfc_coil_turns=6,
        nfc_coil_width_mm=42.0,
        nfc_coil_height_mm=28.0,
        enforce_nfc_keepout=False,  # Fault 3: violates COPPER_IN_KEEPOUT!
    )

    return [
        BenchmarkCaseSpec(
            case_id="01_art_gold_card",
            title="纯艺术双面沉金彩印收藏卡",
            user_prompt="设计一款 85.6x54mm 圆角双面纯艺术白油 24K 沉金彩印收藏卡，保留金色星芒和边框沉金开窗。",
            front_image=str(ex1 / "sample_front.png"),
            back_image=str(ex1 / "sample_back.png"),
            project_name="EvalArtGoldCard",
        ),
        BenchmarkCaseSpec(
            case_id="02_nfc_glow_badge",
            title="功能性 NFC 感应发光徽章",
            user_prompt="制作一款 85.6x54mm NFC 13.56MHz 感应发光徽章，正面彩印+两侧沉金，背面集成 ST25DV04KC 螺旋天线与翠绿 LED 并强制启用电磁净空区。",
            front_image=str(ex2 / "badge_front.png"),
            back_image=str(ex2 / "badge_back.png"),
            project_name="EvalNFCGlowBadge",
        ),
        BenchmarkCaseSpec(
            case_id="03_shaped_qr_card",
            title="异形轮廓沉金二维码创客名片",
            user_prompt="根据透明背景盾形轮廓提取异形板框，尺寸 72x72mm，背面生成可扫码 24K 沉金二维码，链接 https://oshwhub.com/coppermuse 。",
            front_image=str(ex3 / "shield_front.png"),
            back_image=str(ex3 / "shield_back.png"),
            project_name="EvalShapedQRCard",
        ),
        BenchmarkCaseSpec(
            case_id="04_fault_injection_heal",
            title="多违规注入自愈闭环压测",
            user_prompt="自动诊断并修复绿油彩印冲突与 NFC 净空区覆铜入侵违规，输出合规 NFC 发光徽章。",
            front_image=str(ex2 / "badge_front.png"),
            back_image=str(ex2 / "badge_back.png"),
            project_name="EvalFaultHealNFC",
            fault_injected=True,
            initial_plan_override=faulty_plan,
        ),
    ]


def _synthesize_dry_run_response_json(user_text: str) -> str:
    """Protocol-faithful deterministic LLM reply for offline dry-run verification."""
    if "PlanPatch" in user_text:
        changes: dict[str, Any] = {}
        if "COLOR_SILK_REQUIRES_WHITE_MASK" in user_text:
            changes["soldermask_color"] = "white"
        if "COPPER_IN_KEEPOUT" in user_text:
            changes["enforce_nfc_keepout"] = True
        if "EDGE_CLEARANCE_VIOLATION" in user_text:
            changes["edge_clearance_mm"] = 0.50
            changes["border_inset_mm"] = 2.2
        if "ENIG_FEATURE_TOO_THIN" in user_text:
            changes["min_enig_feature_mm"] = 0.28
        if "SOLDERMASK_BRIDGE_TOO_NARROW" in user_text:
            changes["min_soldermask_bridge_mm"] = 0.28
        if not changes:
            changes["gold_threshold"] = 0.62
        return json.dumps(
            {
                "diagnosis": "Detected DFM/visual defects and generated minimal corrective parameter patch.",
                "changes": changes,
                "expected_effect": "All JLCPCB DFM and NFC keepout constraints pass with 0 errors.",
            },
            ensure_ascii=False,
        )

    if "VisualCritique" in user_text:
        return json.dumps(
            {
                "approved": True,
                "visual_score": 9.1,
                "strengths": [
                    "Clean 0% silkscreen-over-ENIG knockout",
                    "Balanced 24K ENIG highlights and crisp vector outlines",
                ],
                "issues": [],
                "suggested_adjustments": {},
            },
            ensure_ascii=False,
        )

    # Planner request
    if "NFC" in user_text or "ST25DV04KC" in user_text:
        plan = {
            "project_name": "EvalNFCGlowBadge",
            "archetype": "nfc_glow_badge",
            "rationale": "2-layer white soldermask + ENIG NFC glow badge with enforced 0% coil keepout.",
            "board_width_mm": 85.6,
            "board_height_mm": 54.0,
            "dpi": 200,
            "outline_mode": "rounded_rect",
            "corner_radius_mm": 3.0,
            "soldermask_color": "white",
            "surface_finish": "ENIG",
            "color_silkscreen": True,
            "gold_strategy": "luminance_warmth",
            "gold_threshold": 0.62,
            "add_gold_border": True,
            "border_inset_mm": 2.2,
            "border_width_mm": 0.65,
            "enable_nfc_glow": True,
            "nfc_coil_turns": 6,
            "nfc_coil_width_mm": 42.0,
            "nfc_coil_height_mm": 28.0,
            "enforce_nfc_keepout": True,
            "enable_enig_qr": False,
        }
    elif "二维码" in user_text or "oshwhub" in user_text or "盾形" in user_text:
        plan = {
            "project_name": "EvalShapedQRCard",
            "archetype": "shaped_qr_card",
            "rationale": "Shaped alpha-extracted crest outline with rear 24K ENIG QR code.",
            "board_width_mm": 72.0,
            "board_height_mm": 72.0,
            "dpi": 200,
            "outline_mode": "shaped_alpha",
            "soldermask_color": "white",
            "surface_finish": "ENIG",
            "color_silkscreen": True,
            "gold_strategy": "luminance_warmth",
            "gold_threshold": 0.62,
            "add_gold_border": True,
            "border_inset_mm": 2.2,
            "border_width_mm": 0.65,
            "enable_nfc_glow": False,
            "enable_enig_qr": True,
            "qr_payload": "https://oshwhub.com/coppermuse",
            "qr_module_mm": 0.62,
            "qr_side": "bottom",
            "qr_polarity": "enig_on_white",
        }
    else:
        plan = {
            "project_name": "EvalArtGoldCard",
            "archetype": "art_gold_card",
            "rationale": "Double-sided pure-art white soldermask + 24K ENIG + color silkscreen collector card.",
            "board_width_mm": 85.6,
            "board_height_mm": 54.0,
            "dpi": 200,
            "outline_mode": "rounded_rect",
            "corner_radius_mm": 3.0,
            "soldermask_color": "white",
            "surface_finish": "ENIG",
            "color_silkscreen": True,
            "gold_strategy": "luminance_warmth",
            "gold_threshold": 0.62,
            "add_gold_border": True,
            "border_inset_mm": 2.4,
            "border_width_mm": 0.65,
            "enable_nfc_glow": False,
            "enable_enig_qr": False,
        }
    return json.dumps(plan, ensure_ascii=False)


def _build_dry_run_http_clients(settings: CopperMuseSettings) -> dict[ProviderName, httpx.Client]:
    """Create protocol-accurate MockTransport clients for Gemini, DeepSeek, OpenAI, and Grok."""
    def _gemini_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_chunks: list[str] = []
        for msg in body.get("contents", []):
            for part in msg.get("parts", []):
                if "text" in part:
                    user_chunks.append(str(part["text"]))
        reply = _synthesize_dry_run_response_json("\n".join(user_chunks))
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"role": "model", "parts": [{"text": reply}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 420, "candidatesTokenCount": 165, "totalTokenCount": 585},
            },
        )

    def _make_oai_handler(model_name: str, prompt_tok: int, comp_tok: int):
        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            user_chunks: list[str] = []
            for msg in body.get("messages", []):
                if msg.get("role") != "user":
                    continue
                content = msg.get("content")
                if isinstance(content, str):
                    user_chunks.append(content)
                elif isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            user_chunks.append(str(part.get("text", "")))
            reply = _synthesize_dry_run_response_json("\n".join(user_chunks))
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-dryrun",
                    "object": "chat.completion",
                    "created": 1734000000,
                    "model": model_name,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": prompt_tok,
                        "completion_tokens": comp_tok,
                        "total_tokens": prompt_tok + comp_tok,
                    },
                },
            )
        return _handler

    return {
        "gemini": httpx.Client(transport=httpx.MockTransport(_gemini_handler)),
        "deepseek": httpx.Client(transport=httpx.MockTransport(_make_oai_handler(settings.deepseek_model, 360, 140))),
        "openai": httpx.Client(transport=httpx.MockTransport(_make_oai_handler(settings.openai_model, 410, 155))),
        "grok": httpx.Client(transport=httpx.MockTransport(_make_oai_handler(settings.grok_model, 430, 160))),
    }


def render_markdown_report(report: BenchmarkReport) -> str:
    """Format BenchmarkReport into a publication-ready Chinese Markdown comparison table."""
    lines = [
        "# CopperMuse 四模型横向评测报告",
        "",
        f"- **评测模式**：`{report.mode}`",
        f"- **生成时间**：`{report.generated_at}`",
        f"- **渲染分辨率**：`{report.dpi} DPI`",
        "",
        "## 综合表现对比表",
        "",
        "| 模型厂商 (Provider) | 模型标识 (Model) | 任务通过率 | 违规自愈通过 | 平均迭代轮次 | 平均耗时 (ms) | 总 Token 消耗 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in report.summaries:
        heal_badge = "PASS" if s.fault_heal_passed else "FAIL"
        lines.append(
            f"| **{s.provider}** | `{s.model}` | {s.cases_passed}/{s.cases_total} ({s.pass_rate_pct:.0f}%) "
            f"| {heal_badge} | {s.avg_iterations:.2f} | {s.avg_latency_ms:.1f} | {s.total_tokens} |"
        )

    lines.extend(["", "## 分用例明细", "", "| Provider | 用例 ID | 结果 | DFM | ERC | 迭代轮次 | 触发自愈 | 耗时 (ms) | Tokens |", "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"])
    for s in report.summaries:
        for o in s.outcomes:
            erc_str = "-" if o.erc_passed is None else ("PASS" if o.erc_passed else "FAIL")
            lines.append(
                f"| {o.provider} | `{o.case_id}` | {'PASS' if o.success else 'FAIL'} "
                f"| {'PASS' if o.dfm_passed else 'FAIL'} | {erc_str} | {o.iterations_used} "
                f"| {'Yes' if o.self_healed else 'No'} | {o.elapsed_ms:.1f} | {o.total_tokens} |"
            )

    lines.append("")
    return "\n".join(lines)


def run_benchmark(
    *,
    repo_root: Path,
    output_dir: Path,
    mode: Literal["live", "dry-run"] = "dry-run",
    providers: list[ProviderName] | None = None,
    dpi: int = 200,
    settings: CopperMuseSettings | None = None,
) -> BenchmarkReport:
    """Execute the 4-case benchmark across requested model providers and save JSON + Markdown reports."""
    base_settings = settings or CopperMuseSettings()
    if mode == "dry-run":
        effective_settings = base_settings.model_copy(
            update={
                "gemini_api_key": base_settings.gemini_api_key or "dry-run-gemini-key",
                "deepseek_api_key": base_settings.deepseek_api_key or "dry-run-deepseek-key",
                "openai_api_key": base_settings.openai_api_key or "dry-run-openai-key",
                "grok_api_key": base_settings.grok_api_key or "dry-run-grok-key",
            }
        )
        selected: list[ProviderName] = list(providers or ALL_PROVIDERS)
    else:
        effective_settings = base_settings
        candidates = list(providers or ALL_PROVIDERS)
        selected = [p for p in candidates if effective_settings.is_provider_configured(p)]
        if not selected:
            raise RuntimeError(
                "No configured LLM API keys found in `.env` for live benchmark. "
                "Fill at least one key in `.env` or run with `--mode dry-run`."
            )

    cases = default_benchmark_cases(repo_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[ProviderEvalSummary] = []

    for provider in selected:
        model_name = effective_settings.get_model(provider)
        outcomes: list[CaseEvalOutcome] = []

        for case in cases:
            http_clients = _build_dry_run_http_clients(effective_settings) if mode == "dry-run" else None
            router = ModelRouter(effective_settings, http_clients=http_clients)
            agent = CopperMuseAgent(
                router=router,
                settings=effective_settings,
                planner_provider=provider,
                reasoning_provider=provider,
                critic_provider=provider,
            )
            case_out_dir = output_dir / "runs" / provider / f"{case.case_id}.eprj3"

            t0 = time.perf_counter()
            try:
                res = agent.run(
                    user_prompt=case.user_prompt,
                    front_image=case.front_image,
                    back_image=case.back_image,
                    output_dir=case_out_dir,
                    project_name=case.project_name,
                    max_iterations=case.max_iterations,
                    enable_visual_critic=True,
                    enable_cli_drc=False,
                    initial_plan_override=case.initial_plan_override,
                    dpi_override=dpi,
                )
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                usage = res.llm_usage_summary.get(provider, {})
                total_tokens = int(usage.get("total_tokens", 0))
                self_healed = res.success and res.iterations_used > 1 and any(
                    h.repair_patch is not None for h in res.history
                )
                outcomes.append(
                    CaseEvalOutcome(
                        case_id=case.case_id,
                        provider=provider,
                        model=model_name,
                        success=res.success,
                        dfm_passed=res.artifacts.dfm_passed,
                        erc_passed=res.artifacts.erc_passed,
                        iterations_used=res.iterations_used,
                        self_healed=self_healed,
                        elapsed_ms=elapsed_ms,
                        total_tokens=total_tokens,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                outcomes.append(
                    CaseEvalOutcome(
                        case_id=case.case_id,
                        provider=provider,
                        model=model_name,
                        success=False,
                        dfm_passed=False,
                        iterations_used=0,
                        self_healed=False,
                        elapsed_ms=elapsed_ms,
                        total_tokens=0,
                        error=str(exc),
                    )
                )

        passed_cnt = sum(1 for o in outcomes if o.success)
        fault_outcome = next((o for o in outcomes if o.case_id == "04_fault_injection_heal"), None)
        avg_iters = sum(o.iterations_used for o in outcomes) / max(len(outcomes), 1)
        avg_lat = sum(o.elapsed_ms for o in outcomes) / max(len(outcomes), 1)
        tot_tok = sum(o.total_tokens for o in outcomes)

        summaries.append(
            ProviderEvalSummary(
                provider=provider,
                model=model_name,
                mode=mode,
                cases_total=len(outcomes),
                cases_passed=passed_cnt,
                pass_rate_pct=round((passed_cnt / max(len(outcomes), 1)) * 100.0, 1),
                fault_heal_passed=bool(fault_outcome and fault_outcome.success and fault_outcome.self_healed),
                avg_iterations=round(avg_iters, 2),
                avg_latency_ms=round(avg_lat, 1),
                total_tokens=tot_tok,
                outcomes=outcomes,
            )
        )

    report = BenchmarkReport(
        mode=mode,
        generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        dpi=dpi,
        summaries=summaries,
    )
    (output_dir / "benchmark_report.json").write_text(
        json.dumps(report.model_dump(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "BENCHMARK_REPORT.md").write_text(
        render_markdown_report(report),
        encoding="utf-8",
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CopperMuse Four-Model Benchmark Runner")
    parser.add_argument("--mode", choices=["live", "dry-run"], default="dry-run")
    parser.add_argument(
        "--providers",
        default="gemini,deepseek,openai,grok",
        help="Comma-separated list of providers (gemini,deepseek,openai,grok)",
    )
    parser.add_argument("--dpi", type=int, default=200, help="Benchmark render DPI (default: 200)")
    parser.add_argument("--out", default="eval/results", help="Report output directory")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    selected: list[ProviderName] = [
        p.strip() for p in args.providers.split(",") if p.strip() in ALL_PROVIDERS  # type: ignore[misc]
    ]
    report = run_benchmark(
        repo_root=repo_root,
        output_dir=repo_root / args.out,
        mode=args.mode,
        providers=selected,
        dpi=args.dpi,
    )
    print(render_markdown_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
