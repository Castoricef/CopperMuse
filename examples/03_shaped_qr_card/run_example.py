"""End-to-end reproducible runner for Example 3: Shaped-Outline 24K ENIG QR Maker Card."""

from __future__ import annotations

import json
from pathlib import Path

from generate_shaped_art import ensure_shaped_artwork

from coppermuse.eda import Eprj3Project, apply_enig_qr_to_card, build_art_eprj3_project
from coppermuse.templates import ENIGQRConfig
from coppermuse.vision import LayerSeparationConfig, separate_card_layers


def run(payload_url: str = "https://oshwhub.com/coppermuse") -> Path:
    example_dir = Path(__file__).resolve().parent
    repo_root = example_dir.parents[1]
    assets_dir = example_dir / "assets"
    out_project_dir = repo_root / "outputs" / "03_shaped_qr_card" / "MakerCrestQR.eprj3"

    front_path, back_path = ensure_shaped_artwork(assets_dir)

    # 1. Extract non-rectangular CNC shield outline automatically from RGBA alpha silhouette
    top_cfg = LayerSeparationConfig(
        board_width_mm=72.0,
        board_height_mm=72.0,
        dpi=300,
        outline_mode="shaped_alpha",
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
            "add_gold_border": True,
            "border_inset_mm": 2.2,
            "border_width_mm": 0.65,
        }
    )

    separated = separate_card_layers(
        front_path,
        back_image=back_path,
        config=top_cfg,
        back_config=back_cfg,
    )

    # 2. Stamp scannable 24K ENIG QR code with mandatory 4-module porcelain-white quiet zone
    qr_cfg = ENIGQRConfig(
        payload=payload_url,
        ecc="M",
        center_x_mm=36.0,
        center_y_mm=34.5,
        module_size_mm=0.62,
        quiet_zone_modules=4,
        polarity="enig_on_white",
    )
    separated_with_qr, qr_placement = apply_enig_qr_to_card(
        separated,
        qr_cfg,
        target_side="bottom",
    )

    # 3. Write complete shaped-outline + 24K ENIG QR `.eprj3` project
    artifacts = build_art_eprj3_project(
        separated_with_qr,
        output_dir=out_project_dir,
        project_name="MakerCrestQR",
        layers=2,
        qr_placement=qr_placement,
    )

    reloaded = Eprj3Project.load(out_project_dir)
    summary = reloaded.summary()

    print("=== Example 3: Shaped-Outline 24K ENIG QR Maker Card ===")
    print(f"Project Dir   : {artifacts.project_dir}")
    print(f"Outline Verts : {len(separated_with_qr.outline_mm)} shaped CNC segments")
    print(f"QR Spec       : v{qr_placement.version} ECC={qr_placement.ecc}, "
          f"module={qr_placement.module_size_mm}mm, code={qr_placement.qr_code_mm}mm, "
          f"quiet={qr_placement.total_with_quiet_zone_mm}mm, payload={qr_placement.payload}")
    print(f"DFM Preflight : {'PASS' if artifacts.dfm_passed else 'FAIL'} "
          f"(errors={artifacts.error_count}, warnings={artifacts.warning_count})")
    print(f"PCB Primitives: {summary.pcbs[0].counts_by_type}")
    print(f"Top Sheet     : {artifacts.top_assets['inspection_sheet']}")
    print(f"Back Sheet    : {artifacts.bottom_assets['inspection_sheet']}")

    if not artifacts.dfm_passed:
        print(json.dumps(separated_with_qr.dfm_report.model_dump(), indent=2, ensure_ascii=False))
        raise SystemExit("Example 3 failed DFM preflight!")
    return out_project_dir


if __name__ == "__main__":
    run()
