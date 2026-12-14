"""Deterministic image-to-PCB layer separation and DFM-compliant ENIG conditioning."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from pydantic import BaseModel, Field
from scipy import ndimage

from coppermuse.vision.dfm import (
    DFMReport,
    JLCPCBProcessRules,
    KeepoutZone,
    SideLayerMasks,
    check_side_dfm,
    merge_dfm_reports,
)
from coppermuse.vision.vectorizer import (
    Point2D,
    PolygonWithHoles,
    extract_shaped_outline,
    generate_rounded_rect_outline,
    mask_to_shapes_mm,
)

GoldStrategy = Literal["luminance_warmth", "edge_accent", "luminance_high", "explicit_mask", "none"]
OutlineMode = Literal["rounded_rect", "shaped_alpha"]


class LayerSeparationConfig(BaseModel):
    """Parameters governing PCB layer separation and JLCPCB DFM conditioning."""

    board_width_mm: float = 85.6
    board_height_mm: float = 54.0
    dpi: int = 300
    outline_mode: OutlineMode = "rounded_rect"
    corner_radius_mm: float = 3.0
    soldermask_color: str = "white"
    surface_finish: str = "ENIG"
    color_silkscreen: bool = True

    # ENIG extraction tuning
    gold_strategy: GoldStrategy = "luminance_warmth"
    gold_threshold: float = Field(default=0.62, ge=0.05, le=0.99)
    gold_max_coverage: float = Field(default=0.35, ge=0.0, le=0.85)
    add_gold_border: bool = True
    border_inset_mm: float = 2.6
    border_width_mm: float = 0.65

    # JLCPCB DFM geometric conditioning
    min_enig_feature_mm: float = 0.28
    min_soldermask_bridge_mm: float = 0.28
    edge_clearance_mm: float = 0.50
    silk_knockout_margin_mm: float = 0.15
    min_island_area_mm2: float = 0.16
    polygon_simplify_mm: float = 0.08
    max_enig_shapes: int = 300


@dataclass
class SeparatedSide:
    """In-memory separated PCB manufacturing layers for one side of the board."""

    side: Literal["top", "bottom"]
    config: LayerSeparationConfig
    board_mask: np.ndarray  # bool (H, W)
    enig_mask: np.ndarray  # bool (H, W)
    copper_mask: np.ndarray  # bool (H, W)
    color_silk_rgba: Image.Image  # RGBA (W, H)
    enig_shapes: list[PolygonWithHoles]
    dfm_report: DFMReport


@dataclass
class SeparatedCardResult:
    """Complete front (and optional back) separated PCB layers + merged DFM report."""

    config: LayerSeparationConfig
    outline_mm: list[Point2D]
    top: SeparatedSide
    bottom: SeparatedSide | None
    dfm_report: DFMReport
    keepouts: list[KeepoutZone]


def _disk_struct(radius_px: float) -> np.ndarray:
    r = max(1, int(round(radius_px)))
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    return (xx * xx + yy * yy) <= (r * r + 0.25)


def _board_pixel_dims(width_mm: float, height_mm: float, dpi: int) -> tuple[int, int]:
    w_px = max(64, int(round((width_mm / 25.4) * dpi)))
    h_px = max(64, int(round((height_mm / 25.4) * dpi)))
    return w_px, h_px


def rasterize_polygon_mask(
    polygon_mm: list[Point2D],
    *,
    width_mm: float,
    height_mm: float,
    w_px: int,
    h_px: int,
) -> np.ndarray:
    """Rasterize a closed polygon in millimeters onto a `(h_px, w_px)` boolean mask."""
    sx = w_px / max(width_mm, 1e-6)
    sy = h_px / max(height_mm, 1e-6)
    pts_px = [(x * sx, y * sy) for x, y in polygon_mm]
    canvas = Image.new("L", (w_px, h_px), 0)
    draw = ImageDraw.Draw(canvas)
    if len(pts_px) >= 3:
        draw.polygon(pts_px, fill=255)
    return np.asarray(canvas, dtype=np.uint8) > 127


def _board_edge_distance_px(board_mask: np.ndarray) -> np.ndarray:
    """Compute Euclidean pixel distance from the true board edge (including canvas border)."""
    padded = np.pad(board_mask.astype(bool), pad_width=1, mode="constant", constant_values=False)
    return np.maximum(ndimage.distance_transform_edt(padded)[1:-1, 1:-1] - 0.5, 0.0)


def _build_gold_border_mask(
    board_mask: np.ndarray,
    *,
    px_per_mm: float,
    inset_mm: float,
    width_mm: float,
) -> np.ndarray:
    """Create a crisp ENIG perimeter hairline frame inset uniformly from the board outline."""
    dist_px = _board_edge_distance_px(board_mask)
    inner_start = inset_mm * px_per_mm
    inner_end = (inset_mm + width_mm) * px_per_mm
    return (dist_px >= inner_start) & (dist_px <= inner_end)


def _compute_gold_score_map(
    rgba_arr: np.ndarray,
    *,
    strategy: GoldStrategy,
) -> np.ndarray:
    """Compute a normalized `[0, 1]` gold-salience score map from an RGBA artwork array."""
    rgb = rgba_arr[..., :3].astype(np.float32) / 255.0
    alpha = rgba_arr[..., 3].astype(np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b

    if strategy == "none":
        return np.zeros_like(luma)

    if strategy == "luminance_high":
        score = luma
    elif strategy == "edge_accent":
        gx = ndimage.sobel(luma, axis=1)
        gy = ndimage.sobel(luma, axis=0)
        mag = np.hypot(gx, gy)
        p99 = float(np.percentile(mag, 99.5)) if np.any(mag > 0) else 1.0
        score = np.clip(mag / max(p99, 1e-5), 0.0, 1.0)
    else:
        # "luminance_warmth": perceptual gold/amber chroma detector that cleanly isolates
        # metallic gold accents (0.75-0.95) while rejecting white porcelain & cyan/blue glows (<0.40)
        gold_chroma = np.clip((np.minimum(r, g * 1.08) - b) * 2.2, 0.0, 1.0)
        not_green = np.clip((r - g * 0.80) * 3.5 + 0.65, 0.0, 1.0)
        warm_gold = gold_chroma * not_green
        score = np.clip(0.35 * luma + 0.65 * warm_gold * (0.45 + 0.55 * luma), 0.0, 1.0)

    return score * (alpha > 0.2)


def _apply_keepout_exclusions(
    mask: np.ndarray,
    *,
    side: Literal["top", "bottom"],
    keepouts: list[KeepoutZone],
    px_per_mm: float,
) -> np.ndarray:
    if not keepouts:
        return mask
    out = mask.copy()
    h_px, w_px = out.shape
    for zone in keepouts:
        if zone.side not in ("both", side):
            continue
        x0 = max(0, int(np.floor(zone.x_mm * px_per_mm)))
        y0 = max(0, int(np.floor(zone.y_mm * px_per_mm)))
        x1 = min(w_px, int(np.ceil((zone.x_mm + zone.width_mm) * px_per_mm)))
        y1 = min(h_px, int(np.ceil((zone.y_mm + zone.height_mm) * px_per_mm)))
        if x1 > x0 and y1 > y0:
            out[y0:y1, x0:x1] = False
    return out


def enforce_enig_dfm_morphology(
    raw_mask: np.ndarray,
    *,
    board_mask: np.ndarray,
    px_per_mm: float,
    min_feature_mm: float,
    min_bridge_mm: float,
    edge_clearance_mm: float,
    min_island_area_mm2: float,
    side: Literal["top", "bottom"] = "top",
    keepouts: list[KeepoutZone] | None = None,
) -> np.ndarray:
    """Condition an ENIG mask so features, soldermask bridges, edge margin, and keepouts pass DFM."""
    edge_dist_px = _board_edge_distance_px(board_mask)
    safe_zone = board_mask & (edge_dist_px >= (edge_clearance_mm * px_per_mm + 0.75))
    safe_zone = _apply_keepout_exclusions(safe_zone, side=side, keepouts=keepouts or [], px_per_mm=px_per_mm)

    mask = raw_mask.astype(bool) & safe_zone
    if not np.any(mask):
        return mask

    # 1. Remove sub-spec thin wisps via morphological opening
    feat_r = max(1.0, (min_feature_mm * px_per_mm) / 2.0 + 0.5)
    feat_disk = _disk_struct(feat_r)
    mask = ndimage.binary_opening(mask, structure=feat_disk)

    # 2. Close sub-spec soldermask hairline slits between adjacent islands.
    # Because closing only expands into narrow gaps (< min_bridge_mm), it preserves
    # the minimum foreground feature width guaranteed by step 1 without re-severing necks.
    bridge_r = max(1.0, (min_bridge_mm * px_per_mm) / 2.0 + 0.75)
    bridge_disk = _disk_struct(bridge_r)
    mask = ndimage.binary_closing(mask, structure=bridge_disk) & safe_zone

    # 3. Drop tiny dust specks below minimum area threshold
    min_pixels = max(1, int(round(min_island_area_mm2 * (px_per_mm ** 2))))
    labeled, count = ndimage.label(mask)
    if count > 0:
        sizes = ndimage.sum(mask, labeled, range(1, count + 1))
        keep_labels = np.where(np.asarray(sizes) >= min_pixels)[0] + 1
        mask = np.isin(labeled, keep_labels)

    return mask


def _prepare_artwork_rgba(image: Image.Image, target_size: tuple[int, int]) -> Image.Image:
    rgba = image.convert("RGBA")
    if rgba.size == target_size:
        return rgba
    return ImageOps.fit(rgba, target_size, method=Image.Resampling.LANCZOS)


def separate_side_layers(
    image: Image.Image,
    *,
    side: Literal["top", "bottom"],
    config: LayerSeparationConfig,
    board_mask: np.ndarray,
    explicit_gold_mask: Image.Image | None = None,
    rules: JLCPCBProcessRules | None = None,
    keepouts: list[KeepoutZone] | None = None,
) -> SeparatedSide:
    """Separate one side's artwork into DFM-clean color silkscreen, ENIG mask, and copper polygons."""
    h_px, w_px = board_mask.shape
    px_per_mm = w_px / max(config.board_width_mm, 1e-6)

    fitted = _prepare_artwork_rgba(image, (w_px, h_px))
    rgba_arr = np.asarray(fitted, dtype=np.uint8)

    # Extract raw ENIG candidate mask
    if config.gold_strategy == "explicit_mask" and explicit_gold_mask is not None:
        gray = ImageOps.fit(explicit_gold_mask.convert("L"), (w_px, h_px), method=Image.Resampling.BILINEAR)
        raw_enig = np.asarray(gray, dtype=np.uint8) >= int(round(config.gold_threshold * 255))
    elif config.gold_strategy == "none":
        raw_enig = np.zeros((h_px, w_px), dtype=bool)
    else:
        score = _compute_gold_score_map(rgba_arr, strategy=config.gold_strategy)
        effective_thresh = config.gold_threshold
        raw_enig = (score >= effective_thresh) & board_mask

        # Adaptively tighten threshold if extracted gold exceeds configured max coverage budget
        board_area = int(board_mask.sum())
        if board_area > 0 and config.gold_max_coverage > 0:
            coverage = float(raw_enig.sum()) / float(board_area)
            if coverage > config.gold_max_coverage:
                inside_scores = score[board_mask]
                adaptive_thresh = float(np.quantile(inside_scores, 1.0 - config.gold_max_coverage))
                raw_enig = (score >= max(effective_thresh, adaptive_thresh)) & board_mask

    # Optional decorative 24K ENIG border frame
    if config.add_gold_border and config.border_width_mm >= config.min_enig_feature_mm:
        border_mask = _build_gold_border_mask(
            board_mask,
            px_per_mm=px_per_mm,
            inset_mm=config.border_inset_mm,
            width_mm=config.border_width_mm,
        )
        raw_enig |= border_mask

    # Condition ENIG mask to strictly satisfy JLCPCB DFM rules & keepouts
    enig_mask = enforce_enig_dfm_morphology(
        raw_enig,
        board_mask=board_mask,
        px_per_mm=px_per_mm,
        min_feature_mm=config.min_enig_feature_mm,
        min_bridge_mm=config.min_soldermask_bridge_mm,
        edge_clearance_mm=config.edge_clearance_mm,
        min_island_area_mm2=config.min_island_area_mm2,
        side=side,
        keepouts=keepouts,
    )

    # Every ENIG opening gets matched underlying copper so 24K gold plates over copper (not bare FR4)
    copper_mask = enig_mask.copy()

    # Build Color Silkscreen layer with board-outline clipping + ENIG knockout margin
    silk_arr = rgba_arr.copy()
    knockout_r = max(1, int(round(config.silk_knockout_margin_mm * px_per_mm)))
    enig_knockout = (
        ndimage.binary_dilation(enig_mask, structure=_disk_struct(knockout_r))
        if np.any(enig_mask)
        else np.zeros_like(enig_mask)
    )
    visible_silk = board_mask & ~enig_knockout
    silk_arr[~visible_silk, 3] = 0
    color_silk_img = Image.fromarray(silk_arr, mode="RGBA")
    silk_alpha_bool = silk_arr[..., 3] > 20

    # Vectorize ENIG mask into hole-aware mm polygons for `.eprj3` writing
    enig_shapes = mask_to_shapes_mm(
        enig_mask,
        board_width_mm=config.board_width_mm,
        board_height_mm=config.board_height_mm,
        simplify_mm=config.polygon_simplify_mm,
        min_area_mm2=config.min_island_area_mm2,
        max_shapes=config.max_enig_shapes,
    )

    dfm_meta = SideLayerMasks(
        side=side,
        board_width_mm=config.board_width_mm,
        board_height_mm=config.board_height_mm,
        dpi=float(config.dpi),
        soldermask_color=config.soldermask_color,
        surface_finish=config.surface_finish,
        color_silkscreen=config.color_silkscreen,
    )
    dfm_report = check_side_dfm(
        meta=dfm_meta,
        board_mask=board_mask,
        enig_mask=enig_mask,
        copper_mask=copper_mask,
        silk_alpha_mask=silk_alpha_bool if config.color_silkscreen else None,
        rules=rules,
        keepouts=keepouts,
    )

    return SeparatedSide(
        side=side,
        config=config,
        board_mask=board_mask,
        enig_mask=enig_mask,
        copper_mask=copper_mask,
        color_silk_rgba=color_silk_img,
        enig_shapes=enig_shapes,
        dfm_report=dfm_report,
    )


def separate_card_layers(
    front_image: str | Path | Image.Image,
    *,
    back_image: str | Path | Image.Image | None = None,
    front_gold_mask: str | Path | Image.Image | None = None,
    back_gold_mask: str | Path | Image.Image | None = None,
    config: LayerSeparationConfig | None = None,
    back_config: LayerSeparationConfig | None = None,
    rules: JLCPCBProcessRules | None = None,
    keepouts: list[KeepoutZone] | None = None,
) -> SeparatedCardResult:
    """End-to-end deterministic layer separation for a single- or double-sided PCB card."""
    cfg = config or LayerSeparationConfig()
    b_cfg = back_config or cfg
    active_keepouts = list(keepouts or [])

    front_pil = Image.open(front_image) if isinstance(front_image, (str, Path)) else front_image
    w_px, h_px = _board_pixel_dims(cfg.board_width_mm, cfg.board_height_mm, cfg.dpi)

    # Determine board outline & board pixel mask
    if cfg.outline_mode == "shaped_alpha":
        fitted_front = _prepare_artwork_rgba(front_pil, (w_px, h_px))
        alpha_arr = np.asarray(fitted_front, dtype=np.uint8)[..., 3]
        subject_mask = alpha_arr > 25
        outline_mm = extract_shaped_outline(
            subject_mask,
            board_width_mm=cfg.board_width_mm,
            board_height_mm=cfg.board_height_mm,
        )
    else:
        outline_mm = generate_rounded_rect_outline(
            cfg.board_width_mm,
            cfg.board_height_mm,
            corner_radius_mm=cfg.corner_radius_mm,
        )

    board_mask = rasterize_polygon_mask(
        outline_mm,
        width_mm=cfg.board_width_mm,
        height_mm=cfg.board_height_mm,
        w_px=w_px,
        h_px=h_px,
    )

    front_mask_pil = (
        Image.open(front_gold_mask) if isinstance(front_gold_mask, (str, Path)) else front_gold_mask
    )
    top_side = separate_side_layers(
        front_pil,
        side="top",
        config=cfg,
        board_mask=board_mask,
        explicit_gold_mask=front_mask_pil,
        rules=rules,
        keepouts=active_keepouts,
    )

    bottom_side: SeparatedSide | None = None
    reports = [top_side.dfm_report]
    if back_image is not None:
        back_pil = Image.open(back_image) if isinstance(back_image, (str, Path)) else back_image
        back_mask_pil = (
            Image.open(back_gold_mask) if isinstance(back_gold_mask, (str, Path)) else back_gold_mask
        )
        bottom_side = separate_side_layers(
            back_pil,
            side="bottom",
            config=b_cfg,
            board_mask=board_mask,
            explicit_gold_mask=back_mask_pil,
            rules=rules,
            keepouts=active_keepouts,
        )
        reports.append(bottom_side.dfm_report)

    merged_dfm = merge_dfm_reports(reports)
    return SeparatedCardResult(
        config=cfg,
        outline_mm=outline_mm,
        top=top_side,
        bottom=bottom_side,
        dfm_report=merged_dfm,
        keepouts=active_keepouts,
    )
