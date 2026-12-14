"""Write separated color-silkscreen & 24K ENIG art layers into an official `.eprj3` project."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from coppermuse.eda.eprj3 import (
    Eprj3Project,
    LogDocument,
    encode_pcb_single_polygon,
    mm_to_mil,
)
from coppermuse.templates.enig_qr import (
    ENIGQRConfig,
    ENIGQRPlacement,
    generate_enig_qr_placement,
    stamp_enig_qr_onto_layers,
)
from coppermuse.templates.nfc_glow import NFCGlowCircuit, inject_nfc_circuit_into_eprj3
from coppermuse.vision.dfm import JLCPCBProcessRules, SideLayerMasks, check_side_dfm, merge_dfm_reports
from coppermuse.vision.preview import save_preview_bundle
from coppermuse.vision.separator import SeparatedCardResult, SeparatedSide
from coppermuse.vision.vectorizer import Point2D, PolygonWithHoles, mask_to_shapes_mm

# Official JLCEDA Pro V4.1.128 ELayerCode IDs
LAYER_IDS: dict[str, int] = {
    "TopLayer": 1,
    "BottomLayer": 2,
    "TopSilkLayer": 3,
    "BottomSilkLayer": 4,
    "TopSolderMaskLayer": 5,
    "BottomSolderMaskLayer": 6,
    "TopPasteMaskLayer": 7,
    "BottomPasteMaskLayer": 8,
    "BoardOutLine": 11,
    "MultiLayer": 12,
    "Document": 13,
    "Mechanical": 14,
}


class BuildProjectArtifacts(BaseModel):
    """Paths and verification metadata returned after building an `.eprj3` PCB project."""

    project_dir: str
    pcb_file: str
    dfm_report_file: str
    dfm_passed: bool
    error_count: int
    warning_count: int
    erc_report_file: str | None = None
    erc_passed: bool | None = None
    bom_file: str | None = None
    cpl_file: str | None = None
    top_assets: dict[str, str] = Field(default_factory=dict)
    bottom_assets: dict[str, str] = Field(default_factory=dict)
    pcb_record_counts: dict[str, int] = Field(default_factory=dict)


def apply_enig_qr_to_card(
    separated: SeparatedCardResult,
    qr_config: ENIGQRConfig,
    *,
    target_side: str = "bottom",
    rules: JLCPCBProcessRules | None = None,
) -> tuple[SeparatedCardResult, ENIGQRPlacement]:
    """Stamp a crisp 24K ENIG QR code onto the top or bottom side and re-run DFM checks."""
    placement, qr_mat = generate_enig_qr_placement(qr_config)
    side_obj = separated.bottom if (target_side == "bottom" and separated.bottom is not None) else separated.top

    new_enig, new_copper, new_silk, _ = stamp_enig_qr_onto_layers(
        placement=placement,
        qr_matrix=qr_mat,
        board_width_mm=side_obj.config.board_width_mm,
        board_height_mm=side_obj.config.board_height_mm,
        enig_mask=side_obj.enig_mask,
        copper_mask=side_obj.copper_mask,
        color_silk_rgba=side_obj.color_silk_rgba,
    )

    h_px, w_px = new_enig.shape
    sx = w_px / max(side_obj.config.board_width_mm, 1e-6)
    sy = h_px / max(side_obj.config.board_height_mm, 1e-6)
    qx0 = max(0, int(round(placement.quiet_origin_x_mm * sx)))
    qy0 = max(0, int(round(placement.quiet_origin_y_mm * sy)))
    qx1 = min(w_px, int(round((placement.quiet_origin_x_mm + placement.total_with_quiet_zone_mm) * sx)))
    qy1 = min(h_px, int(round((placement.quiet_origin_y_mm + placement.total_with_quiet_zone_mm) * sy)))

    deco_only_enig = new_enig.copy()
    deco_only_enig[qy0:qy1, qx0:qx1] = False
    deco_shapes = mask_to_shapes_mm(
        deco_only_enig,
        board_width_mm=side_obj.config.board_width_mm,
        board_height_mm=side_obj.config.board_height_mm,
        simplify_mm=side_obj.config.polygon_simplify_mm,
        min_area_mm2=side_obj.config.min_island_area_mm2,
        max_shapes=side_obj.config.max_enig_shapes,
    )
    combined_shapes = [*deco_shapes, *placement.module_shapes]

    silk_alpha_bool = np.asarray(new_silk, dtype=np.uint8)[..., 3] > 20
    dfm_meta = SideLayerMasks(
        side=side_obj.side,
        board_width_mm=side_obj.config.board_width_mm,
        board_height_mm=side_obj.config.board_height_mm,
        dpi=float(side_obj.config.dpi),
        soldermask_color=side_obj.config.soldermask_color,
        surface_finish=side_obj.config.surface_finish,
        color_silkscreen=side_obj.config.color_silkscreen,
    )
    updated_dfm = check_side_dfm(
        meta=dfm_meta,
        board_mask=side_obj.board_mask,
        enig_mask=new_enig,
        copper_mask=new_copper,
        silk_alpha_mask=silk_alpha_bool if side_obj.config.color_silkscreen else None,
        rules=rules,
        keepouts=separated.keepouts,
    )

    updated_side = SeparatedSide(
        side=side_obj.side,
        config=side_obj.config,
        board_mask=side_obj.board_mask,
        enig_mask=new_enig,
        copper_mask=new_copper,
        color_silk_rgba=new_silk,
        enig_shapes=combined_shapes,
        dfm_report=updated_dfm,
    )

    if side_obj.side == "top":
        new_top = updated_side
        new_bottom = separated.bottom
    else:
        new_top = separated.top
        new_bottom = updated_side

    reports = [new_top.dfm_report]
    if new_bottom is not None:
        reports.append(new_bottom.dfm_report)

    updated_card = SeparatedCardResult(
        config=separated.config,
        outline_mm=separated.outline_mm,
        top=new_top,
        bottom=new_bottom,
        dfm_report=merge_dfm_reports(reports),
        keepouts=separated.keepouts,
    )
    return updated_card, placement


def _points_mm_to_mil_tuples(points: list[Point2D]) -> list[tuple[float, float]]:
    return [(mm_to_mil(x), mm_to_mil(y)) for x, y in points]


def _replace_board_outline(pcb: LogDocument, outline_mm: list[Point2D]) -> None:
    """Replace BoardOutLine LINE segments and singleton BOARD polygon with exact outline."""
    outline_mil = _points_mm_to_mil_tuples(outline_mm)
    pcb.upsert("BOARD", {"path": [encode_pcb_single_polygon(outline_mil)]}, record_id="BOARD")

    for existing in pcb.query("LINE"):
        if isinstance(existing.payload, dict) and existing.payload.get("layerId") == LAYER_IDS["BoardOutLine"]:
            if existing.id is not None:
                pcb.delete("LINE", existing.id)

    n = len(outline_mil)
    for idx in range(n):
        x1, y1 = outline_mil[idx]
        x2, y2 = outline_mil[(idx + 1) % n]
        pcb.upsert(
            "LINE",
            {
                "groupId": 0,
                "layerId": LAYER_IDS["BoardOutLine"],
                "locked": False,
                "zIndex": -1,
                "netName": "",
                "startX": x1,
                "startY": y1,
                "endX": x2,
                "endY": y2,
                "width": mm_to_mil(0.15),
            },
        )


def _write_side_primitives(
    pcb: LogDocument,
    side: SeparatedSide,
    *,
    silk_png_path: Path,
) -> None:
    """Append official TPcbObj (color silkscreen PNG) and paired TPcbFill (copper + ENIG mask)."""
    is_top = side.side == "top"
    silk_layer_id = LAYER_IDS["TopSilkLayer"] if is_top else LAYER_IDS["BottomSilkLayer"]
    copper_layer_id = LAYER_IDS["TopLayer"] if is_top else LAYER_IDS["BottomLayer"]
    mask_layer_id = LAYER_IDS["TopSolderMaskLayer"] if is_top else LAYER_IDS["BottomSolderMaskLayer"]

    if side.config.color_silkscreen and silk_png_path.is_file():
        png_b64 = base64.b64encode(silk_png_path.read_bytes()).decode("ascii")
        pcb.upsert(
            "OBJ",
            {
                "groupId": 0,
                "layerId": silk_layer_id,
                "locked": False,
                "zIndex": -1,
                "fileName": silk_png_path.name,
                "startX": 0.0,
                "startY": 0.0,
                "width": mm_to_mil(side.config.board_width_mm),
                "height": mm_to_mil(side.config.board_height_mm),
                "angle": 0,
                "mirror": not is_top,
                "path": f"data:image/png;base64,{png_b64}",
            },
        )

    for shape in side.enig_shapes:
        _append_enig_fill_pair(
            pcb,
            shape=shape,
            copper_layer_id=copper_layer_id,
            mask_layer_id=mask_layer_id,
        )


def _append_enig_fill_pair(
    pcb: LogDocument,
    *,
    shape: PolygonWithHoles,
    copper_layer_id: int,
    mask_layer_id: int,
) -> None:
    rings: list[list[Any]] = [encode_pcb_single_polygon(_points_mm_to_mil_tuples(shape.exterior))]
    for hole in shape.holes:
        rings.append(encode_pcb_single_polygon(_points_mm_to_mil_tuples(hole)))

    # Underlying copper fill (required so ENIG plates 24K gold over copper rather than bare FR4)
    pcb.upsert(
        "FILL",
        {
            "groupId": 0,
            "layerId": copper_layer_id,
            "locked": False,
            "zIndex": -1,
            "netName": "",
            "width": 0,
            "fillStyle": "SOLID",
            "path": rings,
        },
    )

    # Paired solder-mask opening exposing the underlying copper to 24K ENIG plating
    pcb.upsert(
        "FILL",
        {
            "groupId": 0,
            "layerId": mask_layer_id,
            "locked": False,
            "zIndex": -1,
            "netName": "",
            "width": 0,
            "fillStyle": "SOLID",
            "path": rings,
        },
    )


def build_art_eprj3_project(
    separated: SeparatedCardResult,
    *,
    output_dir: str | Path,
    project_name: str,
    layers: int = 2,
    nfc_circuit: NFCGlowCircuit | None = None,
    qr_placement: ENIGQRPlacement | None = None,
) -> BuildProjectArtifacts:
    """Create a complete official-schema `.eprj3` project folder populated with art, ENIG, NFC, or QR."""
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
    top_bundle = save_preview_bundle(
        separated.top,
        assets_dir,
        keepouts=separated.keepouts,
        circuit=nfc_circuit,
    )

    pcb = project.get_pcb("PCB1")
    _replace_board_outline(pcb, separated.outline_mm)
    _write_side_primitives(pcb, separated.top, silk_png_path=top_bundle["color_silk"])

    bottom_bundle: dict[str, Path] = {}
    if separated.bottom is not None:
        bottom_bundle = save_preview_bundle(
            separated.bottom,
            assets_dir,
            keepouts=separated.keepouts,
            circuit=nfc_circuit,
        )
        _write_side_primitives(pcb, separated.bottom, silk_png_path=bottom_bundle["color_silk"])

    erc_report_file: str | None = None
    erc_passed: bool | None = None
    bom_file: str | None = None
    cpl_file: str | None = None
    if nfc_circuit is not None:
        exported = inject_nfc_circuit_into_eprj3(project, nfc_circuit, export_bom_cpl=True)
        bom_file = exported.get("bom")
        cpl_file = exported.get("cpl")
        erc_path = project_dir / "erc_report.json"
        erc_path.write_text(
            json.dumps(nfc_circuit.erc_report.model_dump(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        erc_report_file = str(erc_path)
        erc_passed = nfc_circuit.erc_report.passed

    # Compact PCB log so replaced initial rectangle outline tombstones are cleaned before saving
    project.pcbs["PCB1"] = project.get_pcb("PCB1").compact()

    if qr_placement is not None:
        project.project_json["enigQr"] = {
            "payload": qr_placement.payload,
            "version": qr_placement.version,
            "ecc": qr_placement.ecc,
            "moduleSizeMm": qr_placement.module_size_mm,
            "qrCodeMm": qr_placement.qr_code_mm,
            "totalWithQuietZoneMm": qr_placement.total_with_quiet_zone_mm,
            "scannableDfmOk": qr_placement.scannable_dfm_ok,
        }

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
        erc_report_file=erc_report_file,
        erc_passed=erc_passed,
        bom_file=bom_file,
        cpl_file=cpl_file,
        top_assets={k: str(v) for k, v in top_bundle.items()},
        bottom_assets={k: str(v) for k, v in bottom_bundle.items()},
        pcb_record_counts=pcb_counts,
    )
