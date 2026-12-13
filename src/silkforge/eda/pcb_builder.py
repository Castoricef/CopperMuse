"""Write separated color-silkscreen & 24K ENIG art layers into an `.eprj3` project."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from silkforge.eda.eprj3 import Eprj3Project, LogDocument, mm_to_mil
from silkforge.vision.preview import save_preview_bundle
from silkforge.vision.separator import SeparatedCardResult, SeparatedSide
from silkforge.vision.vectorizer import Point2D, PolygonWithHoles

LAYER_IDS: dict[str, int] = {
    "TopLayer": 1,
    "BottomLayer": 2,
    "TopSilkLayer": 3,
    "BottomSilkLayer": 4,
    "TopSolderMaskLayer": 7,
    "BottomSolderMaskLayer": 8,
    "BoardOutLine": 11,
    "TopColorSilkLayer": 47,
    "BottomColorSilkLayer": 48,
}


class BuildProjectArtifacts(BaseModel):
    """Paths and verification metadata returned after building an `.eprj3` PCB project."""

    project_dir: str
    pcb_file: str
    dfm_report_file: str
    dfm_passed: bool
    error_count: int
    warning_count: int
    top_assets: dict[str, str] = Field(default_factory=dict)
    bottom_assets: dict[str, str] = Field(default_factory=dict)
    pcb_record_counts: dict[str, int] = Field(default_factory=dict)


def _polygon_mm_to_mil(points: list[Point2D]) -> list[list[float]]:
    return [[mm_to_mil(x), mm_to_mil(y)] for x, y in points]


def _replace_board_outline(pcb: LogDocument, outline_mm: list[Point2D]) -> None:
    """Replace existing BoardOutLine LINE segments with the exact rounded/shaped polygon."""
    for existing in pcb.query("LINE"):
        if isinstance(existing.payload, dict) and existing.payload.get("layer") == "BoardOutLine":
            if existing.id is not None:
                pcb.delete("LINE", existing.id)

    n = len(outline_mm)
    for idx in range(n):
        x1, y1 = outline_mm[idx]
        x2, y2 = outline_mm[(idx + 1) % n]
        pcb.upsert(
            "LINE",
            {
                "layer": "BoardOutLine",
                "layerId": LAYER_IDS["BoardOutLine"],
                "x1": mm_to_mil(x1),
                "y1": mm_to_mil(y1),
                "x2": mm_to_mil(x2),
                "y2": mm_to_mil(y2),
                "width": mm_to_mil(0.15),
            },
            record_id=f"outline_seg_{idx:03d}",
        )


def _write_side_primitives(
    pcb: LogDocument,
    side: SeparatedSide,
    *,
    silk_rel_path: str,
) -> None:
    """Append color silkscreen IMAGE and paired copper + solder-mask ENIG POLY primitives."""
    is_top = side.side == "top"
    silk_layer = "TopColorSilkLayer" if is_top else "BottomColorSilkLayer"
    copper_layer = "TopLayer" if is_top else "BottomLayer"
    mask_layer = "TopSolderMaskLayer" if is_top else "BottomSolderMaskLayer"
    prefix = "top" if is_top else "bot"

    if side.config.color_silkscreen:
        pcb.upsert(
            "IMAGE",
            {
                "layer": silk_layer,
                "layerId": LAYER_IDS[silk_layer],
                "asset": silk_rel_path,
                "x": 0.0,
                "y": 0.0,
                "width": mm_to_mil(side.config.board_width_mm),
                "height": mm_to_mil(side.config.board_height_mm),
                "widthMm": side.config.board_width_mm,
                "heightMm": side.config.board_height_mm,
                "dpi": side.config.dpi,
                "mirror": not is_top,
            },
            record_id=f"color_silk_{prefix}",
        )

    for idx, shape in enumerate(side.enig_shapes):
        _append_enig_shape_pair(
            pcb,
            shape=shape,
            copper_layer=copper_layer,
            mask_layer=mask_layer,
            id_prefix=f"enig_{prefix}_{idx:04d}",
        )


def _append_enig_shape_pair(
    pcb: LogDocument,
    *,
    shape: PolygonWithHoles,
    copper_layer: str,
    mask_layer: str,
    id_prefix: str,
) -> None:
    exterior_mil = _polygon_mm_to_mil(shape.exterior)
    holes_mil = [_polygon_mm_to_mil(hole) for hole in shape.holes]
    net_area = round(shape.net_area_mm2, 4)

    # Underlying copper fill (required so ENIG plates 24K gold over copper rather than bare FR4)
    pcb.upsert(
        "POLY",
        {
            "layer": copper_layer,
            "layerId": LAYER_IDS[copper_layer],
            "purpose": "ENIG_COPPER_BASE",
            "fill": "SOLID",
            "net": "",
            "points": exterior_mil,
            "holes": holes_mil,
            "areaMm2": net_area,
        },
        record_id=f"{id_prefix}_cu",
    )

    # Paired solder-mask opening exposing the underlying copper to ENIG plating
    pcb.upsert(
        "POLY",
        {
            "layer": mask_layer,
            "layerId": LAYER_IDS[mask_layer],
            "purpose": "ENIG_SOLDERMASK_OPENING",
            "fill": "SOLID",
            "points": exterior_mil,
            "holes": holes_mil,
            "areaMm2": net_area,
        },
        record_id=f"{id_prefix}_sm",
    )


def build_art_eprj3_project(
    separated: SeparatedCardResult,
    *,
    output_dir: str | Path,
    project_name: str,
    layers: int = 2,
) -> BuildProjectArtifacts:
    """Create a complete `.eprj3` project folder populated with separated art & ENIG layers."""
    cfg = separated.config
    project_dir = Path(output_dir)

    project = Eprj3Project.create(
        project_dir,
        name=project_name,
        board_width_mm=cfg.board_width_mm,
        board_height_mm=cfg.board_height_mm,
        layers=layers,
        soldermask_color=cfg.soldermask_color,
        surface_finish=cfg.surface_finish,
        color_silkscreen=cfg.color_silkscreen,
    )

    assets_dir = project_dir / "assets"
    top_bundle = save_preview_bundle(separated.top, assets_dir, keepouts=separated.keepouts)

    pcb = project.get_pcb("PCB1")
    _replace_board_outline(pcb, separated.outline_mm)
    _write_side_primitives(
        pcb,
        separated.top,
        silk_rel_path=top_bundle["color_silk"].relative_to(project_dir).as_posix(),
    )

    bottom_bundle: dict[str, Path] = {}
    if separated.bottom is not None:
        bottom_bundle = save_preview_bundle(
            separated.bottom,
            assets_dir,
            keepouts=separated.keepouts,
        )
        _write_side_primitives(
            pcb,
            separated.bottom,
            silk_rel_path=bottom_bundle["color_silk"].relative_to(project_dir).as_posix(),
        )

    # Persist DFM report alongside project manifest for auditability & Agent self-healing
    dfm_path = project_dir / "dfm_report.json"
    dfm_data: dict[str, Any] = separated.dfm_report.model_dump()
    dfm_path.write_text(json.dumps(dfm_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    project.project_json["doubleSidedArt"] = separated.bottom is not None
    project.project_json["outlineMode"] = cfg.outline_mode
    project.project_json["dfmSummary"] = {
        "passed": separated.dfm_report.passed,
        "errorCount": separated.dfm_report.error_count,
        "warningCount": separated.dfm_report.warning_count,
        "reportFile": "dfm_report.json",
    }
    project.project_json["keepoutZones"] = [z.model_dump() for z in separated.keepouts]
    project.save()

    summary = project.summary()
    pcb_counts = summary.pcbs[0].counts_by_type if summary.pcbs else {}

    return BuildProjectArtifacts(
        project_dir=str(project_dir),
        pcb_file=str(project_dir / "pcb" / "PCB1.epcb2"),
        dfm_report_file=str(dfm_path),
        dfm_passed=separated.dfm_report.passed,
        error_count=separated.dfm_report.error_count,
        warning_count=separated.dfm_report.warning_count,
        top_assets={k: str(v) for k, v in top_bundle.items()},
        bottom_assets={k: str(v) for k, v in bottom_bundle.items()},
        pcb_record_counts=pcb_counts,
    )
