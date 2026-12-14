"""End-to-end reproducible runner for Example 2: Functional NFC Inductive Glow Badge."""

from __future__ import annotations

import json
from pathlib import Path

from generate_badge_art import ensure_badge_artwork

from coppermuse.eda import Eprj3Project, build_art_eprj3_project
from coppermuse.templates import NFCGlowConfig, synthesize_nfc_glow_circuit
from coppermuse.vision import LayerSeparationConfig, separate_card_layers


def run() -> Path:
    example_dir = Path(__file__).resolve().parent
    repo_root = example_dir.parents[1]
    assets_dir = example_dir / "assets"
    out_project_dir = repo_root / "outputs" / "02_nfc_glow_badge" / "FireflyNFCBadge.eprj3"

    front_path, back_path = ensure_badge_artwork(assets_dir)

    # 1. Synthesize 13.56 MHz NFC spiral antenna + ST25DV04KC + LED circuit + electromagnetic keepout
    nfc_cfg = NFCGlowConfig(
        board_width_mm=85.6,
        board_height_mm=54.0,
        coil_center_x_mm=42.8,
        coil_center_y_mm=22.5,
        coil_width_mm=42.0,
        coil_height_mm=28.0,
        coil_turns=6,
        coil_trace_width_mm=0.35,
        coil_trace_gap_mm=0.35,
        keepout_margin_mm=1.5,
        led_color="Emerald Green",
    )
    circuit = synthesize_nfc_glow_circuit(nfc_cfg)

    # 2. Separate front/back art layers while strictly enforcing 0% copper/ENIG inside NFC keepout!
    top_cfg = LayerSeparationConfig(
        board_width_mm=85.6,
        board_height_mm=54.0,
        dpi=300,
        outline_mode="rounded_rect",
        corner_radius_mm=3.0,
        soldermask_color="white",
        surface_finish="ENIG",
        color_silkscreen=True,
        gold_strategy="luminance_warmth",
        gold_threshold=0.62,
        add_gold_border=True,
        border_inset_mm=2.2,
        border_width_mm=0.65,
    )
    back_cfg = top_cfg.model_copy(
        update={
            "gold_strategy": "none",
            "add_gold_border": False,
        }
    )

    separated = separate_card_layers(
        front_path,
        back_image=back_path,
        config=top_cfg,
        back_config=back_cfg,
        keepouts=[circuit.keepout_zone],
    )

    # 3. Build complete `.eprj3` with schematic netlist, PCB layout, BOM, CPL, ERC & DFM reports
    artifacts = build_art_eprj3_project(
        separated,
        output_dir=out_project_dir,
        project_name="FireflyNFCBadge",
        layers=2,
        nfc_circuit=circuit,
    )

    reloaded = Eprj3Project.load(out_project_dir)
    summary = reloaded.summary()

    print("=== Example 2: Functional NFC Inductive Glow Badge ===")
    print(f"Project Dir   : {artifacts.project_dir}")
    print(f"DFM Preflight : {'PASS' if artifacts.dfm_passed else 'FAIL'} "
          f"(errors={artifacts.error_count}, warnings={artifacts.warning_count})")
    print(f"ERC Check     : {'PASS' if artifacts.erc_passed else 'FAIL'} "
          f"(L={circuit.coil_physics.inductance_uh} uH, f0={circuit.coil_physics.estimated_resonant_mhz} MHz, "
          f"C_tune={circuit.coil_physics.recommended_tuning_cap_pf} pF)")
    print(f"Keepout Cu %  : top={separated.top.dfm_report.metrics['keepout_copper_pct']}, "
          f"bottom={separated.bottom.dfm_report.metrics['keepout_copper_pct'] if separated.bottom else {}}")
    print(f"SCH Primitives: {summary.schematics[0].counts_by_type}")
    print(f"PCB Primitives: {summary.pcbs[0].counts_by_type}")
    print(f"BOM / CPL     : {artifacts.bom_file} | {artifacts.cpl_file}")
    print(f"Top Sheet     : {artifacts.top_assets['inspection_sheet']}")
    print(f"Back Sheet    : {artifacts.bottom_assets['inspection_sheet']}")

    if not artifacts.dfm_passed or not artifacts.erc_passed:
        print(json.dumps(separated.dfm_report.model_dump(), indent=2, ensure_ascii=False))
        raise SystemExit("Example 2 failed DFM or ERC verification!")
    return out_project_dir


if __name__ == "__main__":
    run()
