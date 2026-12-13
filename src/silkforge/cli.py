"""Command-line interface for SilkForge diagnostics, LLM checks, and `.eprj3` inspection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from silkforge import __version__
from silkforge.config import ProviderName, SilkForgeSettings
from silkforge.eda import EasyEDACliBridge, Eprj3Project, build_art_eprj3_project
from silkforge.llm import LLMMessage, ModelRouter
from silkforge.vision import LayerSeparationConfig, separate_card_layers


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def _cmd_doctor(args: argparse.Namespace) -> int:
    settings = SilkForgeSettings()
    router = ModelRouter(settings)
    llm_health = [h.model_dump() for h in router.healthcheck_all(live=bool(args.live_llm))]

    eda_bridge = EasyEDACliBridge(
        cli_bin=settings.lceda_cli_bin,
        timeout_ms=settings.lceda_timeout_ms,
    )
    eda_doctor = eda_bridge.doctor()

    report = {
        "silkforge_version": __version__,
        "python": sys.version.split()[0],
        "routing": {
            "vision": settings.resolve_role_provider("vision"),
            "reasoning": settings.resolve_role_provider("reasoning"),
            "critic": settings.resolve_role_provider("critic"),
        },
        "llm_providers": llm_health,
        "eda_cli": {
            **eda_doctor.model_dump(),
            "mcp_stdio_command": eda_bridge.mcp_command("stdio"),
        },
    }

    if args.json:
        _print_json(report)
        return 0

    print(f"SilkForge v{__version__} Environment Doctor (Python {report['python']})")
    print("-" * 64)
    print("Role Routing:")
    for role, provider in report["routing"].items():
        print(f"  - {role:<10}: {provider}")

    print("\nLLM Providers (Gemini / DeepSeek / OpenAI / Grok):")
    for item in llm_health:
        status = "OK" if item["ok"] else ("MISSING_KEY" if not item["configured"] else "FAIL")
        latency = f" ({item['latency_ms']} ms)" if item["latency_ms"] is not None else ""
        print(f"  - {item['provider']:<10} [{status:<11}] model={item['model']}{latency} | {item['message']}")

    print("\nEasyEDA Pro CLI / MCP:")
    eda_status = "CONNECTED" if eda_doctor.connected else ("INSTALLED_OFFLINE" if eda_doctor.installed else "NOT_FOUND")
    print(f"  - status    : {eda_status}")
    print(f"  - binary    : {eda_doctor.binary_path or '(not found)'}")
    if eda_doctor.version:
        print(f"  - version   : {eda_doctor.version}")
    print(f"  - mcp_stdio : {' '.join(eda_bridge.mcp_command('stdio'))}")
    print(f"  - detail    : {eda_doctor.message}")
    if eda_doctor.install_hint:
        print(f"  - next_step : {eda_doctor.install_hint}")
    return 0


def _cmd_llm_test(args: argparse.Namespace) -> int:
    settings = SilkForgeSettings()
    router = ModelRouter(settings)
    provider: ProviderName = args.provider
    response = router.complete(
        [LLMMessage(role="user", content=args.prompt)],
        provider=provider,
        temperature=0.1,
        max_tokens=128,
    )
    if args.json:
        _print_json(response.model_dump())
    else:
        print(f"[{response.provider}/{response.model}] ({response.latency_ms} ms, tokens={response.usage.total_tokens})")
        print(response.content)
    return 0


def _cmd_eprj3_init(args: argparse.Namespace) -> int:
    project = Eprj3Project.create(
        Path(args.dir),
        args.name,
        board_width_mm=args.width,
        board_height_mm=args.height,
        layers=args.layers,
        soldermask_color=args.soldermask,
        surface_finish=args.finish,
    )
    summary = project.summary()
    if args.json:
        _print_json(summary.model_dump())
    else:
        print(f"Created .eprj3 project '{summary.name}' at {summary.root_dir}")
        for pcb in summary.pcbs:
            print(
                f"  PCB {pcb.name} ({pcb.relative_path}): "
                f"{pcb.active_record_count} active records, max_ticket={pcb.max_ticket}, "
                f"{len(pcb.layers)} layers"
            )
    return 0


def _cmd_eprj3_inspect(args: argparse.Namespace) -> int:
    project = Eprj3Project.load(Path(args.dir))
    summary = project.summary()
    if args.json:
        _print_json(summary.model_dump())
    else:
        print(f"Project: {summary.name} ({summary.root_dir})")
        if summary.process_spec:
            print(f"Process: {json.dumps(summary.process_spec, ensure_ascii=False)}")
        print(f"Schematics ({len(summary.schematics)}):")
        for sch in summary.schematics:
            print(f"  - {sch.relative_path} [{sch.doc_type}] active={sch.active_record_count} ticket={sch.max_ticket}")
        print(f"PCBs ({len(summary.pcbs)}):")
        for pcb in summary.pcbs:
            print(
                f"  - {pcb.relative_path} [{pcb.doc_type}] active={pcb.active_record_count} "
                f"ticket={pcb.max_ticket} counts={pcb.counts_by_type}"
            )
    return 0


def _cmd_build_card(args: argparse.Namespace) -> int:
    cfg = LayerSeparationConfig(
        board_width_mm=args.width,
        board_height_mm=args.height,
        dpi=args.dpi,
        outline_mode=args.outline,
        corner_radius_mm=args.corner_radius,
        soldermask_color=args.soldermask,
        surface_finish=args.finish,
        color_silkscreen=not args.no_color_silk,
        gold_strategy=args.gold_strategy,
        gold_threshold=args.gold_threshold,
        gold_max_coverage=args.gold_max_coverage,
        add_gold_border=not args.no_gold_border,
    )
    separated = separate_card_layers(
        Path(args.front),
        back_image=Path(args.back) if args.back else None,
        config=cfg,
    )
    artifacts = build_art_eprj3_project(
        separated,
        output_dir=Path(args.out),
        project_name=args.name,
        layers=args.layers,
    )
    payload = {
        "artifacts": artifacts.model_dump(),
        "dfm_report": separated.dfm_report.model_dump(),
    }
    if args.json:
        _print_json(payload)
    else:
        verdict = "PASS" if artifacts.dfm_passed else f"FAIL ({artifacts.error_count} errors)"
        print(f"Built SilkForge `.eprj3` project '{args.name}' -> {artifacts.project_dir}")
        print(f"  DFM Preflight : {verdict} (warnings={artifacts.warning_count})")
        print(f"  PCB Primitives: {artifacts.pcb_record_counts}")
        print(f"  Top Preview   : {artifacts.top_assets.get('preview')}")
        print(f"  Top Sheet     : {artifacts.top_assets.get('inspection_sheet')}")
        if artifacts.bottom_assets:
            print(f"  Back Preview  : {artifacts.bottom_assets.get('preview')}")
    return 0 if artifacts.dfm_passed else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="silkforge",
        description="SilkForge: Multimodal color-silkscreen & ENIG PCB creation Agent CLI",
    )
    parser.add_argument("--version", action="version", version=f"silkforge {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    p_doc = subparsers.add_parser("doctor", help="Check LLM providers, routing, and EasyEDA Pro CLI")
    p_doc.add_argument("--live-llm", action="store_true", help="Send a minimal live ping to configured LLM APIs")
    p_doc.add_argument("--json", action="store_true", help="Output structured JSON")
    p_doc.set_defaults(func=_cmd_doctor)

    p_llm = subparsers.add_parser("llm-test", help="Send a smoke-test prompt to a configured LLM provider")
    p_llm.add_argument("--provider", choices=["gemini", "deepseek", "openai", "grok"], required=True)
    p_llm.add_argument("--prompt", default="Reply with one short sentence confirming readiness for PCB design.")
    p_llm.add_argument("--json", action="store_true", help="Output structured JSON")
    p_llm.set_defaults(func=_cmd_llm_test)

    p_eprj3 = subparsers.add_parser("eprj3", help="Inspect or scaffold `.eprj3` project folders")
    eprj3_sub = p_eprj3.add_subparsers(dest="eprj3_command", required=True)

    p_init = eprj3_sub.add_parser("init", help="Create a minimal valid `.eprj3` project folder")
    p_init.add_argument("dir", help="Target directory for the `.eprj3` project")
    p_init.add_argument("--name", required=True, help="Project name")
    p_init.add_argument("--width", type=float, default=85.6, help="Board width in mm (default: 85.6)")
    p_init.add_argument("--height", type=float, default=54.0, help="Board height in mm (default: 54.0)")
    p_init.add_argument("--layers", type=int, default=2, help="Copper layer count (default: 2)")
    p_init.add_argument("--soldermask", default="white", help="Soldermask color (default: white)")
    p_init.add_argument("--finish", default="ENIG", help="Surface finish (default: ENIG)")
    p_init.add_argument("--json", action="store_true", help="Output structured JSON")
    p_init.set_defaults(func=_cmd_eprj3_init)

    p_inspect = eprj3_sub.add_parser("inspect", help="Inspect an existing `.eprj3` project folder")
    p_inspect.add_argument("dir", help="Path to the `.eprj3` project directory")
    p_inspect.add_argument("--json", action="store_true", help="Output structured JSON")
    p_inspect.set_defaults(func=_cmd_eprj3_inspect)

    p_card = subparsers.add_parser(
        "build-card",
        help="Separate artwork into color-silkscreen + 24K ENIG layers and build an `.eprj3` project",
    )
    p_card.add_argument("--front", required=True, help="Path to front reference artwork image")
    p_card.add_argument("--back", default=None, help="Optional path to back artwork image")
    p_card.add_argument("--out", required=True, help="Output `.eprj3` project directory")
    p_card.add_argument("--name", required=True, help="Project name")
    p_card.add_argument("--width", type=float, default=85.6, help="Board width in mm (default: 85.6)")
    p_card.add_argument("--height", type=float, default=54.0, help="Board height in mm (default: 54.0)")
    p_card.add_argument("--dpi", type=int, default=300, help="Layer render DPI (default: 300)")
    p_card.add_argument("--layers", type=int, default=2, help="Copper layer count (default: 2)")
    p_card.add_argument(
        "--outline",
        choices=["rounded_rect", "shaped_alpha"],
        default="rounded_rect",
        help="Board outline mode (default: rounded_rect)",
    )
    p_card.add_argument("--corner-radius", type=float, default=3.0, help="Corner radius mm (default: 3.0)")
    p_card.add_argument("--soldermask", default="white", help="Soldermask color (default: white)")
    p_card.add_argument("--finish", default="ENIG", help="Surface finish (default: ENIG)")
    p_card.add_argument(
        "--gold-strategy",
        choices=["luminance_warmth", "edge_accent", "luminance_high", "none"],
        default="luminance_warmth",
        help="ENIG gold extraction strategy",
    )
    p_card.add_argument("--gold-threshold", type=float, default=0.62, help="ENIG extraction threshold (0.05-0.99)")
    p_card.add_argument("--gold-max-coverage", type=float, default=0.35, help="Max ENIG area ratio cap")
    p_card.add_argument("--no-gold-border", action="store_true", help="Disable decorative ENIG perimeter frame")
    p_card.add_argument("--no-color-silk", action="store_true", help="Disable color silkscreen layer")
    p_card.add_argument("--json", action="store_true", help="Output structured JSON")
    p_card.set_defaults(func=_cmd_build_card)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
