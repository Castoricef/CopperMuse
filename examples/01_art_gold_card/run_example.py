"""End-to-end reproducible runner for Example 1: Pure-Art Double-Sided ENIG + Color Silkscreen Card."""

from __future__ import annotations

import json
from pathlib import Path

from generate_sample_art import ensure_sample_artwork

from coppermuse.eda import Eprj3Project, build_art_eprj3_project
from coppermuse.vision import LayerSeparationConfig, separate_card_layers


def run() -> Path:
    example_dir = Path(__file__).resolve().parent
    repo_root = example_dir.parents[1]
    assets_dir = example_dir / "assets"
    out_project_dir = repo_root / "outputs" / "01_art_gold_card" / "CelestialFirefly.eprj3"

    front_path, back_path = ensure_sample_artwork(assets_dir)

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
        gold_max_coverage=0.30,
        add_gold_border=True,
        border_inset_mm=2.4,
        border_width_mm=0.65,
    )
    back_cfg = top_cfg.model_copy(
        update={
            "gold_threshold": 0.65,
            "gold_max_coverage": 0.25,
            "border_inset_mm": 2.4,
            "border_width_mm": 0.65,
        }
    )

    separated = separate_card_layers(
        front_path,
        back_image=back_path,
        config=top_cfg,
        back_config=back_cfg,
    )
    artifacts = build_art_eprj3_project(
        separated,
        output_dir=out_project_dir,
        project_name="CelestialFirefly",
        layers=2,
    )

    # Reload `.eprj3` from disk to verify structural round-trip integrity
    reloaded = Eprj3Project.load(out_project_dir)
    summary = reloaded.summary()

    print("=== Example 1: Pure-Art Double-Sided ENIG + Color Silkscreen Card ===")
    print(f"Project Dir   : {artifacts.project_dir}")
    print(f"DFM Preflight : {'PASS' if artifacts.dfm_passed else 'FAIL'} "
          f"(errors={artifacts.error_count}, warnings={artifacts.warning_count})")
    print(f"DFM Metrics   : {json.dumps(separated.dfm_report.metrics, indent=2, ensure_ascii=False)}")
    print(f"PCB Primitives: {summary.pcbs[0].counts_by_type}")
    print(f"Top Preview   : {artifacts.top_assets['preview']}")
    print(f"Top Sheet     : {artifacts.top_assets['inspection_sheet']}")
    print(f"Back Preview  : {artifacts.bottom_assets['preview']}")
    print(f"Back Sheet    : {artifacts.bottom_assets['inspection_sheet']}")

    if not artifacts.dfm_passed:
        raise SystemExit("Example 1 failed DFM preflight!")
    return out_project_dir


if __name__ == "__main__":
    run()
