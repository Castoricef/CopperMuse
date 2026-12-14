"""Command-line interface for CopperMuse diagnostics, LLM checks, and `.eprj3` inspection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from coppermuse import __version__
from coppermuse.agent import CopperMuseAgent
from coppermuse.config import ProviderName, CopperMuseSettings
from coppermuse.eda import (
    EasyEDACliBridge,
    Eprj3Project,
    apply_enig_qr_to_card,
    build_art_eprj3_project,
)
from coppermuse.llm import LLMMessage, ModelRouter
from coppermuse.templates import ENIGQRConfig, NFCGlowConfig, synthesize_nfc_glow_circuit
from coppermuse.vision import LayerSeparationConfig, separate_card_layers


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def _cmd_doctor(args: argparse.Namespace) -> int:
    settings = CopperMuseSettings()
    router = ModelRouter(settings)
    llm_health = [h.model_dump() for h in router.healthcheck_all(live=bool(args.live_llm))]

    eda_bridge = EasyEDACliBridge(
        cli_bin=settings.lceda_cli_bin,
        timeout_ms=settings.lceda_timeout_ms,
    )
    eda_doctor = eda_bridge.doctor()

    report = {
        "coppermuse_version": __version__,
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

    print(f"CopperMuse v{__version__} Environment Doctor (Python {report['python']})")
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
    if eda_doctor.endpoint:
        print(f"  - endpoint  : {eda_doctor.endpoint}")
    if eda_doctor.run_mode:
        print(f"  - run_mode  : {eda_doctor.run_mode}")
    if eda_doctor.mcp_supported is not None:
        print(f"  - mcp_ready : {eda_doctor.mcp_supported}")
    print(f"  - mcp_stdio : {' '.join(eda_bridge.mcp_command('stdio'))}")
    print(f"  - detail    : {eda_doctor.message}")
    if eda_doctor.install_hint:
        print(f"  - next_step : {eda_doctor.install_hint}")
    return 0


def _cmd_llm_test(args: argparse.Namespace) -> int:
    settings = CopperMuseSettings()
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


def _cmd_eprj3_validate(args: argparse.Namespace) -> int:
    settings = CopperMuseSettings()
    bridge = EasyEDACliBridge(cli_bin=settings.lceda_cli_bin, timeout_ms=settings.lceda_timeout_ms)
    root = Path(args.dir)
    if root.is_file():
        targets = [root]
    else:
        targets = sorted(
            [
                *((root / "sch").rglob("*.ecfg") if (root / "sch").is_dir() else []),
                *((root / "sch").rglob("*.esch*") if (root / "sch").is_dir() else []),
                *((root / "pcb").rglob("*.epcb*") if (root / "pcb").is_dir() else []),
            ]
        )
    if not targets:
        raise FileNotFoundError(f"No .eprj3/.esch2/.epcb2 files found under: {root}")

    results = [bridge.format_validate(t, lenient=bool(args.lenient)) for t in targets]
    all_ok = all(r.ok for r in results)
    if args.json:
        _print_json({"ok": all_ok, "files": [r.model_dump() for r in results]})
    else:
        for r in results:
            badge = "PASS" if r.ok else "FAIL"
            print(
                f"  [{badge}] {Path(r.file_path).name:<24} "
                f"errors={r.error_count} warnings={r.warning_count} info={r.info_count}"
            )
            if not r.ok:
                for prob in r.problems[:5]:
                    print(f"         L{prob.get('fileLine', '?')} {prob.get('code')}: {prob.get('message')}")
    return 0 if all_ok else 2


def _cmd_eda_verify(args: argparse.Namespace) -> int:
    settings = CopperMuseSettings()
    bridge = EasyEDACliBridge(cli_bin=settings.lceda_cli_bin, timeout_ms=settings.lceda_timeout_ms)
    res = bridge.verify_eprj3_live(
        Path(args.dir),
        export_gerber_path=Path(args.export_gerber) if args.export_gerber else None,
        color_silkscreen=not args.no_color_silk,
    )
    if args.json:
        _print_json(res.model_dump())
    else:
        print(f"Live JLCEDA Pro Verification: {res.project_dir}")
        print(f"  Format Validate : {'PASS' if res.format_valid else 'FAIL'} (errors={res.format_errors})")
        print(
            f"  Live PCB DRC    : {'PASS' if res.drc_passed else ('FAIL' if res.drc_ran else 'NOT_RUN')} "
            f"(state={res.drc_state}, violations={res.drc_violation_count})"
        )
        if args.export_gerber:
            print(
                f"  Gerber Export   : {'OK' if res.gerber_exported else 'FAIL'} "
                f"({res.gerber_path or '-'}, {res.gerber_size_bytes} bytes)"
            )
        if res.error:
            print(f"  Error           : {res.error}")
    ok = res.format_valid and bool(res.drc_passed) and (not args.export_gerber or res.gerber_exported)
    return 0 if ok else 2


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
        print(f"Built CopperMuse `.eprj3` project '{args.name}' -> {artifacts.project_dir}")
        print(f"  DFM Preflight : {verdict} (warnings={artifacts.warning_count})")
        print(f"  PCB Primitives: {artifacts.pcb_record_counts}")
        print(f"  Top Preview   : {artifacts.top_assets.get('preview')}")
        print(f"  Top Sheet     : {artifacts.top_assets.get('inspection_sheet')}")
        if artifacts.bottom_assets:
            print(f"  Back Preview  : {artifacts.bottom_assets.get('preview')}")
    return 0 if artifacts.dfm_passed else 2


def _cmd_build_nfc(args: argparse.Namespace) -> int:
    nfc_cfg = NFCGlowConfig(
        board_width_mm=args.width,
        board_height_mm=args.height,
        coil_center_x_mm=args.coil_x if args.coil_x is not None else args.width / 2.0,
        coil_center_y_mm=args.coil_y if args.coil_y is not None else args.height * 0.42,
        coil_width_mm=args.coil_width,
        coil_height_mm=args.coil_height,
        coil_turns=args.coil_turns,
        keepout_margin_mm=args.keepout_margin,
        led_color=args.led_color,
    )
    circuit = synthesize_nfc_glow_circuit(nfc_cfg)

    top_cfg = LayerSeparationConfig(
        board_width_mm=args.width,
        board_height_mm=args.height,
        dpi=args.dpi,
        outline_mode="rounded_rect",
        corner_radius_mm=args.corner_radius,
        soldermask_color="white",
        surface_finish="ENIG",
        color_silkscreen=True,
        gold_strategy=args.gold_strategy,
        gold_threshold=args.gold_threshold,
        add_gold_border=not args.no_gold_border,
    )
    back_cfg = top_cfg.model_copy(update={"gold_strategy": "none", "add_gold_border": False})

    separated = separate_card_layers(
        Path(args.front),
        back_image=Path(args.back) if args.back else None,
        config=top_cfg,
        back_config=back_cfg,
        keepouts=[circuit.keepout_zone],
    )
    artifacts = build_art_eprj3_project(
        separated,
        output_dir=Path(args.out),
        project_name=args.name,
        layers=2,
        nfc_circuit=circuit,
    )
    payload = {
        "artifacts": artifacts.model_dump(),
        "dfm_report": separated.dfm_report.model_dump(),
        "erc_report": circuit.erc_report.model_dump(),
    }
    if args.json:
        _print_json(payload)
    else:
        print(f"Built NFC Glow Badge `.eprj3` '{args.name}' -> {artifacts.project_dir}")
        print(f"  DFM Preflight : {'PASS' if artifacts.dfm_passed else 'FAIL'} (errors={artifacts.error_count})")
        print(
            f"  ERC & RF Coil : {'PASS' if artifacts.erc_passed else 'FAIL'} "
            f"(L={circuit.coil_physics.inductance_uh}uH, f0={circuit.coil_physics.estimated_resonant_mhz}MHz)"
        )
        print(f"  Keepout Cu %  : {separated.top.dfm_report.metrics.get('keepout_copper_pct')}")
        print(f"  BOM / CPL     : {artifacts.bom_file} | {artifacts.cpl_file}")
    return 0 if (artifacts.dfm_passed and artifacts.erc_passed) else 2


def _cmd_build_qr_card(args: argparse.Namespace) -> int:
    cfg = LayerSeparationConfig(
        board_width_mm=args.width,
        board_height_mm=args.height,
        dpi=args.dpi,
        outline_mode=args.outline,
        corner_radius_mm=args.corner_radius,
        soldermask_color="white",
        surface_finish="ENIG",
        color_silkscreen=True,
        gold_strategy=args.gold_strategy,
        gold_threshold=args.gold_threshold,
        add_gold_border=not args.no_gold_border,
    )
    separated = separate_card_layers(
        Path(args.front),
        back_image=Path(args.back) if args.back else None,
        config=cfg,
    )
    qr_cfg = ENIGQRConfig(
        payload=args.url,
        ecc=args.ecc,
        center_x_mm=args.qr_x if args.qr_x is not None else args.width / 2.0,
        center_y_mm=args.qr_y if args.qr_y is not None else args.height * 0.48,
        module_size_mm=args.module_mm,
        quiet_zone_modules=args.quiet_modules,
        polarity=args.polarity,
    )
    target_side = args.qr_side if (args.back or args.qr_side == "top") else "top"
    updated, qr_placement = apply_enig_qr_to_card(separated, qr_cfg, target_side=target_side)
    artifacts = build_art_eprj3_project(
        updated,
        output_dir=Path(args.out),
        project_name=args.name,
        layers=2,
        qr_placement=qr_placement,
    )
    payload = {
        "artifacts": artifacts.model_dump(),
        "qr_placement": qr_placement.model_dump(exclude={"module_shapes"}),
        "dfm_report": updated.dfm_report.model_dump(),
    }
    if args.json:
        _print_json(payload)
    else:
        print(f"Built Shaped ENIG QR Card `.eprj3` '{args.name}' -> {artifacts.project_dir}")
        print(f"  DFM Preflight : {'PASS' if artifacts.dfm_passed else 'FAIL'} (errors={artifacts.error_count})")
        print(
            f"  ENIG QR Code  : v{qr_placement.version} ECC={qr_placement.ecc}, "
            f"module={qr_placement.module_size_mm}mm, total={qr_placement.total_with_quiet_zone_mm}mm"
        )
        print(f"  Outline Segs  : {len(updated.outline_mm)}")
    return 0 if artifacts.dfm_passed else 2


def _cmd_create(args: argparse.Namespace) -> int:
    settings = CopperMuseSettings()
    router = ModelRouter(settings)
    agent = CopperMuseAgent(
        router=router,
        settings=settings,
        planner_provider=args.planner_provider,
        reasoning_provider=args.reasoning_provider,
        critic_provider=args.critic_provider,
    )
    result = agent.run(
        user_prompt=args.prompt,
        front_image=Path(args.front),
        back_image=Path(args.back) if args.back else None,
        output_dir=Path(args.out),
        project_name=args.name,
        max_iterations=args.max_iterations,
        enable_visual_critic=not args.no_visual_critic,
        enable_cli_drc=bool(args.cli_drc),
        dpi_override=args.dpi,
    )
    if args.json:
        _print_json(result.model_dump())
    else:
        status = "CONVERGED (PASS)" if result.success else "INCOMPLETE"
        print(f"CopperMuse Agent [{status}] in {result.iterations_used}/{result.max_iterations} iteration(s)")
        print(f"  Project Dir : {result.artifacts.project_dir}")
        print(f"  Archetype   : {result.final_plan.archetype}")
        print(f"  DFM / ERC   : DFM={'PASS' if result.artifacts.dfm_passed else 'FAIL'} | ERC={result.artifacts.erc_passed}")
        print(f"  Trace File  : {result.trace_file}")
        print(f"  LLM Usage   : {json.dumps(result.llm_usage_summary, ensure_ascii=False)}")
    return 0 if result.success else 2


def _cmd_eval(args: argparse.Namespace) -> int:
    import importlib.util

    repo_root = Path(__file__).resolve().parents[2]
    bench_script = repo_root / "eval" / "benchmark.py"
    if not bench_script.is_file():
        raise FileNotFoundError(f"Benchmark script not found at {bench_script}")

    spec = importlib.util.spec_from_file_location("coppermuse_eval_benchmark", bench_script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    providers = [
        p.strip() for p in args.providers.split(",") if p.strip() in ("gemini", "deepseek", "openai", "grok")
    ]
    report = mod.run_benchmark(
        repo_root=repo_root,
        output_dir=Path(args.out),
        mode=args.mode,
        providers=providers,
        dpi=args.dpi,
    )
    if args.json:
        _print_json(report.model_dump())
    else:
        print(mod.render_markdown_report(report))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coppermuse",
        description="CopperMuse: Multimodal color-silkscreen & ENIG PCB creation Agent CLI",
    )
    parser.add_argument("--version", action="version", version=f"coppermuse {__version__}")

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

    p_val = eprj3_sub.add_parser(
        "validate",
        help="Validate `.eprj3` / `.esch2` / `.epcb2` files with official `lceda-pro format validate`",
    )
    p_val.add_argument("dir", help="Path to `.eprj3` project directory or single V3 log file")
    p_val.add_argument("--lenient", action="store_true", help="Downgrade missing required fields to warnings")
    p_val.add_argument("--json", action="store_true", help="Output structured JSON")
    p_val.set_defaults(func=_cmd_eprj3_validate)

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

    p_nfc = subparsers.add_parser(
        "build-nfc",
        help="Build a functional 13.56 MHz NFC inductive glow badge `.eprj3` with enforced keepout",
    )
    p_nfc.add_argument("--front", required=True, help="Front artwork image path")
    p_nfc.add_argument("--back", default=None, help="Optional back artwork image path")
    p_nfc.add_argument("--out", required=True, help="Output `.eprj3` directory")
    p_nfc.add_argument("--name", required=True, help="Project name")
    p_nfc.add_argument("--width", type=float, default=85.6)
    p_nfc.add_argument("--height", type=float, default=54.0)
    p_nfc.add_argument("--dpi", type=int, default=300)
    p_nfc.add_argument("--corner-radius", type=float, default=3.0)
    p_nfc.add_argument("--coil-x", type=float, default=None)
    p_nfc.add_argument("--coil-y", type=float, default=None)
    p_nfc.add_argument("--coil-width", type=float, default=42.0)
    p_nfc.add_argument("--coil-height", type=float, default=28.0)
    p_nfc.add_argument("--coil-turns", type=int, default=6)
    p_nfc.add_argument("--keepout-margin", type=float, default=1.5)
    p_nfc.add_argument("--led-color", default="Emerald Green")
    p_nfc.add_argument("--gold-strategy", choices=["luminance_warmth", "edge_accent", "luminance_high", "none"], default="luminance_warmth")
    p_nfc.add_argument("--gold-threshold", type=float, default=0.62)
    p_nfc.add_argument("--no-gold-border", action="store_true")
    p_nfc.add_argument("--json", action="store_true")
    p_nfc.set_defaults(func=_cmd_build_nfc)

    p_qr = subparsers.add_parser(
        "build-qr-card",
        help="Build a shaped-outline 24K ENIG QR maker card `.eprj3` project",
    )
    p_qr.add_argument("--front", required=True, help="Front artwork image (RGBA alpha for shaped outline)")
    p_qr.add_argument("--back", default=None, help="Optional back artwork image")
    p_qr.add_argument("--url", required=True, help="Payload text / URL to encode into the 24K ENIG QR")
    p_qr.add_argument("--out", required=True, help="Output `.eprj3` directory")
    p_qr.add_argument("--name", required=True, help="Project name")
    p_qr.add_argument("--width", type=float, default=72.0)
    p_qr.add_argument("--height", type=float, default=72.0)
    p_qr.add_argument("--dpi", type=int, default=300)
    p_qr.add_argument("--outline", choices=["shaped_alpha", "rounded_rect"], default="shaped_alpha")
    p_qr.add_argument("--corner-radius", type=float, default=3.0)
    p_qr.add_argument("--ecc", choices=["L", "M", "Q", "H"], default="M")
    p_qr.add_argument("--module-mm", type=float, default=0.62)
    p_qr.add_argument("--quiet-modules", type=int, default=4)
    p_qr.add_argument("--qr-x", type=float, default=None)
    p_qr.add_argument("--qr-y", type=float, default=None)
    p_qr.add_argument("--qr-side", choices=["top", "bottom"], default="bottom")
    p_qr.add_argument("--polarity", choices=["enig_on_white", "enig_on_dark"], default="enig_on_white")
    p_qr.add_argument("--gold-strategy", choices=["luminance_warmth", "edge_accent", "luminance_high", "none"], default="luminance_warmth")
    p_qr.add_argument("--gold-threshold", type=float, default=0.62)
    p_qr.add_argument("--no-gold-border", action="store_true")
    p_qr.add_argument("--json", action="store_true")
    p_qr.set_defaults(func=_cmd_build_qr_card)

    p_create = subparsers.add_parser(
        "create",
        help="Run the full Multimodal Agent (Plan -> Synthesize -> Verify -> Self-Heal) workflow",
    )
    p_create.add_argument("--front", required=True, help="Reference front artwork path")
    p_create.add_argument("--back", default=None, help="Optional back artwork path")
    p_create.add_argument("--prompt", required=True, help="Natural language design requirements")
    p_create.add_argument("--out", required=True, help="Output `.eprj3` project directory")
    p_create.add_argument("--name", default=None, help="Optional project name override")
    p_create.add_argument("--dpi", type=int, default=None, help="Optional render DPI override")
    p_create.add_argument("--max-iterations", type=int, default=3, help="Max self-healing iterations (default: 3)")
    p_create.add_argument("--planner-provider", choices=["gemini", "deepseek", "openai", "grok"], default=None)
    p_create.add_argument("--reasoning-provider", choices=["gemini", "deepseek", "openai", "grok"], default=None)
    p_create.add_argument("--critic-provider", choices=["gemini", "deepseek", "openai", "grok"], default=None)
    p_create.add_argument("--no-visual-critic", action="store_true", help="Disable multimodal visual review step")
    p_create.add_argument("--cli-drc", action="store_true", help="Run live `lceda-pro` DRC when desktop bridge is connected")
    p_create.add_argument("--json", action="store_true", help="Output full AgentRunResult JSON")
    p_create.set_defaults(func=_cmd_create)

    p_eval = subparsers.add_parser(
        "eval",
        help="Run the 4-model benchmark suite (Gemini / DeepSeek / OpenAI / Grok)",
    )
    p_eval.add_argument("--mode", choices=["live", "dry-run"], default="dry-run")
    p_eval.add_argument("--providers", default="gemini,deepseek,openai,grok")
    p_eval.add_argument("--dpi", type=int, default=200)
    p_eval.add_argument("--out", default="eval/results")
    p_eval.add_argument("--json", action="store_true")
    p_eval.set_defaults(func=_cmd_eval)

    p_verify = subparsers.add_parser(
        "eda-verify",
        help="Run live JLCEDA Pro format validate + headless PCB DRC + optional Color Silkscreen Gerber export",
    )
    p_verify.add_argument("dir", help="Path to `.eprj3` project folder (folder name matches `<Name>.eprj3`)")
    p_verify.add_argument("--export-gerber", default=None, help="Optional output path for Gerber .zip archive")
    p_verify.add_argument("--no-color-silk", action="store_true", help="Export standard Gerber without color silkscreen")
    p_verify.add_argument("--json", action="store_true")
    p_verify.set_defaults(func=_cmd_eda_verify)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
