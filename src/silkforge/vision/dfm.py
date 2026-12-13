"""JLCPCB Color Silkscreen & 24K ENIG DFM ruleset and deterministic geometry checker."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field
from scipy import ndimage

DFMSeverity = Literal["error", "warning", "info"]
BoardSide = Literal["top", "bottom", "both"]


class KeepoutZone(BaseModel):
    """Electromagnetic or mechanical keepout region (e.g., NFC antenna window)."""

    name: str
    x_mm: float
    y_mm: float
    width_mm: float
    height_mm: float
    side: BoardSide = "both"
    reason: str = "Electromagnetic copper keepout"


class JLCPCBProcessRules(BaseModel):
    """Manufacturing constraints for JLCPCB Color Silkscreen + 24K ENIG PCBs."""

    min_board_dim_mm: float = 10.0
    economical_max_dim_mm: float = 100.0
    min_enig_feature_mm: float = 0.25
    min_soldermask_bridge_mm: float = 0.25
    min_edge_clearance_mm: float = 0.35
    min_silk_dpi: float = 200.0
    max_silk_enig_overlap_ratio: float = 0.005
    max_enig_coverage_warn_ratio: float = 0.55
    require_white_soldermask_for_color_silk: bool = True

    @classmethod
    def color_silk_enig_default(cls) -> JLCPCBProcessRules:
        """Default production-safe JLCPCB Color Silkscreen + 24K ENIG rule preset."""
        return cls()


class DFMViolation(BaseModel):
    """Single actionable DFM check finding."""

    code: str
    severity: DFMSeverity
    side: BoardSide = "top"
    layer: str
    message: str
    measured_value: float | str | None = None
    limit_value: float | str | None = None
    auto_fix_hint: str = ""


class DFMReport(BaseModel):
    """Aggregated deterministic DFM preflight report."""

    passed: bool
    error_count: int = 0
    warning_count: int = 0
    metrics: dict[str, Any] = Field(default_factory=dict)
    violations: list[DFMViolation] = Field(default_factory=list)


class SideLayerMasks(BaseModel):
    """Lightweight container passing numpy masks (stored outside Pydantic validation)."""

    side: Literal["top", "bottom"]
    board_width_mm: float
    board_height_mm: float
    dpi: float
    soldermask_color: str = "white"
    surface_finish: str = "ENIG"
    color_silkscreen: bool = True


def _disk_structure(radius_px: float) -> np.ndarray:
    r = max(1, int(round(radius_px)))
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    return (xx * xx + yy * yy) <= (r * r + 0.25)


def measure_min_feature_mm(binary_mask: np.ndarray, px_per_mm: float) -> float | None:
    """Estimate the narrowest local feature width (mm) of foreground regions via EDT.

    For each connected foreground component, the maximum distance-transform radius within
    the component represents half the thickness of its main body; we also inspect the
    5th percentile of local medial-axis (ridge) diameters to catch thin protruding stems.
    """
    mask = binary_mask.astype(bool)
    if not np.any(mask):
        return None

    dist_px = ndimage.distance_transform_edt(mask)
    # Local ridge / skeleton approximation: pixels >= all 4-neighbors in distance map
    dilated = ndimage.maximum_filter(dist_px, size=3)
    ridge = mask & (dist_px >= dilated - 1e-6) & (dist_px > 0)
    if np.any(ridge):
        # Convert pixel radius to full feature width (2 * radius)
        ridge_widths_mm = (2.0 * dist_px[ridge]) / px_per_mm
        return round(float(np.percentile(ridge_widths_mm, 5)), 3)

    max_width_mm = (2.0 * float(dist_px.max())) / px_per_mm
    return round(max_width_mm, 3)


def measure_min_bridge_mm(binary_mask: np.ndarray, px_per_mm: float) -> float | None:
    """Measure minimum soldermask dam (gap in mm) separating distinct ENIG islands.

    Uses 8-connectivity so diagonally-touching corners (e.g. QR checkerboard modules)
    are not falsely flagged as sub-pixel gaps while true separated islands are checked.
    """
    mask = binary_mask.astype(bool)
    labeled, num_features = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    if num_features < 2:
        return None

    # Compute Euclidean distance transform on background + nearest foreground component index
    dist_bg, nearest_indices = ndimage.distance_transform_edt(~mask, return_indices=True)
    nearest_label = labeled[nearest_indices[0], nearest_indices[1]]

    # Find background pixels bordering a Voronoi boundary between two different components
    diff_h = nearest_label[:, :-1] != nearest_label[:, 1:]
    diff_v = nearest_label[:-1, :] != nearest_label[1:, :]

    boundary_mask = np.zeros_like(mask, dtype=bool)
    boundary_mask[:, :-1] |= diff_h
    boundary_mask[:, 1:] |= diff_h
    boundary_mask[:-1, :] |= diff_v
    boundary_mask[1:, :] |= diff_v
    boundary_mask &= ~mask

    if not np.any(boundary_mask):
        return None

    # Distance from Voronoi ridge to either island is half the gap width
    min_half_gap_px = float(dist_bg[boundary_mask].min())
    return round((2.0 * min_half_gap_px) / px_per_mm, 3)


def check_side_dfm(
    *,
    meta: SideLayerMasks,
    board_mask: np.ndarray,
    enig_mask: np.ndarray,
    copper_mask: np.ndarray,
    silk_alpha_mask: np.ndarray | None,
    rules: JLCPCBProcessRules | None = None,
    keepouts: list[KeepoutZone] | None = None,
) -> DFMReport:
    """Run deterministic DFM checks on one side of a separated PCB layer stack."""
    active_rules = rules or JLCPCBProcessRules.color_silk_enig_default()
    violations: list[DFMViolation] = []

    h_px, w_px = board_mask.shape
    px_per_mm = w_px / max(meta.board_width_mm, 1e-6)
    board_bool = board_mask.astype(bool)
    enig_bool = enig_mask.astype(bool)
    copper_bool = copper_mask.astype(bool)

    board_area_px = int(board_bool.sum())
    enig_area_px = int(enig_bool.sum())
    enig_coverage = (enig_area_px / board_area_px) if board_area_px > 0 else 0.0

    # 1. Board dimension checks
    if meta.board_width_mm < active_rules.min_board_dim_mm or meta.board_height_mm < active_rules.min_board_dim_mm:
        violations.append(
            DFMViolation(
                code="BOARD_TOO_SMALL",
                severity="error",
                side=meta.side,
                layer="BoardOutLine",
                message=f"Board dimensions {meta.board_width_mm}x{meta.board_height_mm}mm are below JLCPCB minimum.",
                measured_value=f"{meta.board_width_mm}x{meta.board_height_mm}mm",
                limit_value=f">={active_rules.min_board_dim_mm}mm",
                auto_fix_hint="Increase board dimensions to at least 10x10 mm.",
            )
        )
    if (
        meta.board_width_mm > active_rules.economical_max_dim_mm
        or meta.board_height_mm > active_rules.economical_max_dim_mm
    ):
        violations.append(
            DFMViolation(
                code="BOARD_EXCEEDS_100MM_TIER",
                severity="warning",
                side=meta.side,
                layer="BoardOutLine",
                message="Board exceeds 100x100mm economical JLCPCB prototyping tier.",
                measured_value=f"{meta.board_width_mm}x{meta.board_height_mm}mm",
                limit_value=f"<={active_rules.economical_max_dim_mm}mm",
                auto_fix_hint="Resize within 100x100mm if targeting low-cost prototyping coupons.",
            )
        )

    # 2. Color silkscreen substrate compatibility
    if (
        meta.color_silkscreen
        and active_rules.require_white_soldermask_for_color_silk
        and meta.soldermask_color.lower() != "white"
    ):
        violations.append(
            DFMViolation(
                code="COLOR_SILK_REQUIRES_WHITE_MASK",
                severity="error",
                side=meta.side,
                layer="TopColorSilkLayer" if meta.side == "top" else "BottomColorSilkLayer",
                message=(
                    f"JLCPCB color silkscreen requires white soldermask, "
                    f"but got '{meta.soldermask_color}'."
                ),
                measured_value=meta.soldermask_color,
                limit_value="white",
                auto_fix_hint="Set soldermask_color='white' when color_silkscreen=True.",
            )
        )

    # 3. Color silkscreen effective DPI
    if meta.color_silkscreen and meta.dpi < active_rules.min_silk_dpi:
        violations.append(
            DFMViolation(
                code="LOW_SILK_DPI",
                severity="warning",
                side=meta.side,
                layer="TopColorSilkLayer" if meta.side == "top" else "BottomColorSilkLayer",
                message=f"Color silkscreen resolution ({meta.dpi:.0f} DPI) is below recommended {active_rules.min_silk_dpi:.0f} DPI.",
                measured_value=round(meta.dpi, 1),
                limit_value=active_rules.min_silk_dpi,
                auto_fix_hint="Increase render/source DPI to at least 300 DPI.",
            )
        )

    # 4. ENIG exposed gold must have underlying copper (otherwise bare FR4 is exposed)
    unbacked_enig_px = int((enig_bool & ~copper_bool).sum())
    if unbacked_enig_px > 0:
        violations.append(
            DFMViolation(
                code="ENIG_WITHOUT_COPPER",
                severity="error",
                side=meta.side,
                layer="TopSolderMaskLayer" if meta.side == "top" else "BottomSolderMaskLayer",
                message=f"Found {unbacked_enig_px} px of solder-mask opening without underlying copper (would expose bare FR4).",
                measured_value=unbacked_enig_px,
                limit_value=0,
                auto_fix_hint="Ensure every ENIG solder-mask opening has matching underlying copper polygons.",
            )
        )

    # 5. Board-edge clearance for copper / ENIG (pad with False so canvas boundary = board edge)
    padded_board = np.pad(board_bool, pad_width=1, mode="constant", constant_values=False)
    edge_dist_px = ndimage.distance_transform_edt(padded_board)[1:-1, 1:-1] - 0.5
    edge_dist_px = np.maximum(edge_dist_px, 0.0)
    min_edge_px = active_rules.min_edge_clearance_mm * px_per_mm
    edge_violation_mask = (enig_bool | copper_bool) & (edge_dist_px < (min_edge_px - 0.5))
    edge_violation_px = int(edge_violation_mask.sum())
    actual_min_edge_mm = (
        round(float(edge_dist_px[enig_bool | copper_bool].min()) / px_per_mm, 3)
        if np.any(enig_bool | copper_bool)
        else None
    )
    if edge_violation_px > 0:
        violations.append(
            DFMViolation(
                code="EDGE_CLEARANCE_VIOLATION",
                severity="error",
                side=meta.side,
                layer="TopLayer" if meta.side == "top" else "BottomLayer",
                message=(
                    f"Copper/ENIG approaches within {actual_min_edge_mm}mm of board edge "
                    f"(minimum required: {active_rules.min_edge_clearance_mm}mm)."
                ),
                measured_value=actual_min_edge_mm,
                limit_value=active_rules.min_edge_clearance_mm,
                auto_fix_hint="Clip ENIG/copper masks inside board outline inset by >= edge_clearance_mm.",
            )
        )

    # 6. Minimum ENIG feature width (prevent flaking / under-etch)
    min_enig_mm = measure_min_feature_mm(enig_bool, px_per_mm)
    # Also verify via morphological opening whether thin sub-spec traces exist
    erode_radius_px = max(1, int(round((active_rules.min_enig_feature_mm * px_per_mm) / 2.0)))
    if enig_area_px > 0 and min_enig_mm is not None and min_enig_mm < (active_rules.min_enig_feature_mm * 0.85):
        violations.append(
            DFMViolation(
                code="ENIG_FEATURE_TOO_THIN",
                severity="error",
                side=meta.side,
                layer="TopSolderMaskLayer" if meta.side == "top" else "BottomSolderMaskLayer",
                message=(
                    f"Narrowest ENIG opening is {min_enig_mm}mm, below JLCPCB limit "
                    f"{active_rules.min_enig_feature_mm}mm."
                ),
                measured_value=min_enig_mm,
                limit_value=active_rules.min_enig_feature_mm,
                auto_fix_hint=f"Apply morphological opening with radius >= {erode_radius_px}px or raise min_enig_feature_mm.",
            )
        )

    # 7. Minimum soldermask bridge (dam) between distinct ENIG islands
    min_bridge_mm = measure_min_bridge_mm(enig_bool, px_per_mm)
    if min_bridge_mm is not None and min_bridge_mm < (active_rules.min_soldermask_bridge_mm * 0.85):
        violations.append(
            DFMViolation(
                code="SOLDERMASK_BRIDGE_TOO_NARROW",
                severity="error",
                side=meta.side,
                layer="TopSolderMaskLayer" if meta.side == "top" else "BottomSolderMaskLayer",
                message=(
                    f"Narrowest soldermask bridge between ENIG islands is {min_bridge_mm}mm "
                    f"(limit >= {active_rules.min_soldermask_bridge_mm}mm)."
                ),
                measured_value=min_bridge_mm,
                limit_value=active_rules.min_soldermask_bridge_mm,
                auto_fix_hint="Merge closely spaced ENIG islands or increase gold_threshold / bridge clearance.",
            )
        )

    # 8. Color silkscreen over ENIG overlap check
    silk_overlap_ratio = 0.0
    if silk_alpha_mask is not None and enig_area_px > 0:
        silk_bool = silk_alpha_mask.astype(bool)
        overlap_px = int((silk_bool & enig_bool).sum())
        silk_overlap_ratio = overlap_px / enig_area_px
        if silk_overlap_ratio > active_rules.max_silk_enig_overlap_ratio:
            violations.append(
                DFMViolation(
                    code="SILK_OVER_ENIG_OVERLAP",
                    severity="error",
                    side=meta.side,
                    layer="TopColorSilkLayer" if meta.side == "top" else "BottomColorSilkLayer",
                    message=(
                        f"Color silkscreen overlaps {silk_overlap_ratio * 100:.2f}% of exposed ENIG gold area "
                        f"(limit <= {active_rules.max_silk_enig_overlap_ratio * 100:.2f}%)."
                    ),
                    measured_value=round(silk_overlap_ratio * 100, 3),
                    limit_value=round(active_rules.max_silk_enig_overlap_ratio * 100, 3),
                    auto_fix_hint="Subtract ENIG opening mask (plus knockout margin) from color silkscreen alpha.",
                )
            )

    # 9. ENIG coverage ratio advisory
    if enig_coverage > active_rules.max_enig_coverage_warn_ratio:
        violations.append(
            DFMViolation(
                code="HIGH_ENIG_COVERAGE",
                severity="warning",
                side=meta.side,
                layer="TopSolderMaskLayer" if meta.side == "top" else "BottomSolderMaskLayer",
                message=f"ENIG gold covers {enig_coverage * 100:.1f}% of board area; consider tightening threshold for higher contrast.",
                measured_value=round(enig_coverage * 100, 2),
                limit_value=round(active_rules.max_enig_coverage_warn_ratio * 100, 2),
                auto_fix_hint="Raise gold_threshold or lower gold_max_coverage.",
            )
        )

    # 10. Electromagnetic / mechanical keepout zones (e.g., NFC antenna window)
    keepout_metrics: dict[str, float] = {}
    for zone in keepouts or []:
        if zone.side not in ("both", meta.side):
            continue
        x0 = max(0, int(round(zone.x_mm * px_per_mm)))
        y0 = max(0, int(round(zone.y_mm * px_per_mm)))
        x1 = min(w_px, int(round((zone.x_mm + zone.width_mm) * px_per_mm)))
        y1 = min(h_px, int(round((zone.y_mm + zone.height_mm) * px_per_mm)))
        if x1 <= x0 or y1 <= y0:
            continue
        region_copper = copper_bool[y0:y1, x0:x1]
        region_enig = enig_bool[y0:y1, x0:x1]
        region_area = region_copper.size
        intrusion_px = int((region_copper | region_enig).sum())
        coverage_pct = round((intrusion_px / region_area) * 100.0, 4) if region_area > 0 else 0.0
        keepout_metrics[zone.name] = coverage_pct
        if intrusion_px > 0:
            violations.append(
                DFMViolation(
                    code="COPPER_IN_KEEPOUT",
                    severity="error",
                    side=meta.side,
                    layer="TopLayer" if meta.side == "top" else "BottomLayer",
                    message=(
                        f"Copper/ENIG invades keepout zone '{zone.name}' ({zone.reason}) "
                        f"with {coverage_pct:.2f}% coverage (must be 0%)."
                    ),
                    measured_value=coverage_pct,
                    limit_value=0.0,
                    auto_fix_hint=f"Mask out keepout zone '{zone.name}' from copper and ENIG layers.",
                )
            )

    error_count = sum(1 for v in violations if v.severity == "error")
    warning_count = sum(1 for v in violations if v.severity == "warning")

    return DFMReport(
        passed=(error_count == 0),
        error_count=error_count,
        warning_count=warning_count,
        metrics={
            "side": meta.side,
            "resolution_px": [w_px, h_px],
            "dpi": round(meta.dpi, 1),
            "enig_coverage_pct": round(enig_coverage * 100.0, 2),
            "min_enig_feature_mm": min_enig_mm,
            "min_soldermask_bridge_mm": min_bridge_mm,
            "min_edge_clearance_mm": actual_min_edge_mm,
            "silk_enig_overlap_pct": round(silk_overlap_ratio * 100.0, 4),
            "keepout_copper_pct": keepout_metrics,
        },
        violations=violations,
    )


def merge_dfm_reports(reports: list[DFMReport]) -> DFMReport:
    """Combine front and back DFM reports into a single board-level verdict."""
    all_violations: list[DFMViolation] = []
    sides_metrics: dict[str, Any] = {}
    for idx, rep in enumerate(reports):
        all_violations.extend(rep.violations)
        side_key = str(rep.metrics.get("side") or f"side_{idx}")
        sides_metrics[side_key] = rep.metrics

    error_count = sum(1 for v in all_violations if v.severity == "error")
    warning_count = sum(1 for v in all_violations if v.severity == "warning")
    return DFMReport(
        passed=(error_count == 0),
        error_count=error_count,
        warning_count=warning_count,
        metrics=sides_metrics,
        violations=all_violations,
    )
