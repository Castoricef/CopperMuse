"""Photorealistic 2D PCB stackup preview and 4-up engineering inspection sheet renderer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

from coppermuse.vision.dfm import KeepoutZone
from coppermuse.vision.separator import SeparatedSide
from coppermuse.vision.vectorizer import polygon_area

SOLDERMASK_PALETTE: dict[str, tuple[int, int, int]] = {
    "white": (246, 245, 240),
    "green": (18, 92, 52),
    "black": (28, 30, 34),
    "blue": (18, 58, 108),
    "red": (140, 28, 34),
    "purple": (64, 30, 92),
    "yellow": (212, 166, 24),
}


def _brushed_enig_gold_texture(h: int, w: int) -> np.ndarray:
    """Generate a realistic brushed 24K ENIG gold metallic reflectance texture `(H, W, 3)`."""
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

    # Diagonal anisotropic metallic reflection band + subtle secondary highlight
    diag = 0.65 * xx + 0.35 * yy
    sheen = (
        0.52
        + 0.28 * np.cos((diag - 0.32) * np.pi * 2.1)
        + 0.14 * np.cos((0.8 * xx - 0.5 * yy + 0.2) * np.pi * 3.0)
    )
    sheen = np.clip(sheen, 0.12, 1.0)

    # Fine horizontal micro-brushed metallic grain
    rng = np.random.default_rng(2026)
    grain = rng.normal(0.0, 0.018, size=(h, 1)).astype(np.float32)
    sheen = np.clip(sheen + grain, 0.08, 1.0)

    # Interpolate from deep 24K gold (#B3831E) -> warm gold (#DFB247) -> specular highlight (#FCE9A6)
    deep = np.array([174.0, 126.0, 30.0], dtype=np.float32)
    mid = np.array([224.0, 179.0, 68.0], dtype=np.float32)
    bright = np.array([253.0, 236.0, 168.0], dtype=np.float32)

    low_t = np.clip(sheen * 2.0, 0.0, 1.0)[..., None]
    high_t = np.clip((sheen - 0.5) * 2.0, 0.0, 1.0)[..., None]
    color = np.where(
        sheen[..., None] < 0.5,
        deep * (1.0 - low_t) + mid * low_t,
        mid * (1.0 - high_t) + bright * high_t,
    )
    return np.clip(color, 0, 255).astype(np.uint8)


def _draw_circuit_overlay(
    image: Image.Image,
    *,
    circuit: Any,
    side_name: str,
    board_width_mm: float,
    board_height_mm: float,
    origin_x: float,
    origin_y: float,
    scale_x: float,
    scale_y: float,
) -> None:
    """Overlay functional copper traces, vias, and SMD components onto a 2D PCB preview."""
    if circuit is None:
        return
    draw = ImageDraw.Draw(image)
    target_layer = "TopLayer" if side_name == "top" else "BottomLayer"
    _ = (board_width_mm, board_height_mm)

    # 1. Copper routing tracks on this layer (subtle embossed copper tint under soldermask)
    for seg in getattr(circuit, "tracks", []):
        if seg.layer != target_layer:
            continue
        x1 = origin_x + seg.x1_mm * scale_x
        y1 = origin_y + seg.y1_mm * scale_y
        x2 = origin_x + seg.x2_mm * scale_x
        y2 = origin_y + seg.y2_mm * scale_y
        w_px = max(2, int(round(seg.width_mm * scale_x)))
        color = (196, 152, 68) if getattr(seg, "role", "route") == "coil" or seg.net == "NFC_COIL" else (182, 146, 86)
        draw.line([(x1, y1), (x2, y2)], fill=color, width=w_px)

    # 2. Through-hole vias (visible on both sides as ENIG annular ring + dark drill)
    for via in getattr(circuit, "vias", []):
        vx = origin_x + via.x_mm * scale_x
        vy = origin_y + via.y_mm * scale_y
        r_out = max(3.0, (via.diameter_mm / 2.0) * scale_x)
        r_in = max(1.5, (via.drill_mm / 2.0) * scale_x)
        draw.ellipse([vx - r_out, vy - r_out, vx + r_out, vy + r_out], fill=(228, 184, 72))
        draw.ellipse([vx - r_in, vy - r_in, vx + r_in, vy + r_in], fill=(26, 28, 34))

    # 2b. Actual IPC-7351 SMD pads on this layer
    pads = [p for p in getattr(circuit, "pads", []) if p.layer == target_layer]
    for pad in pads:
        px = origin_x + pad.x_mm * scale_x
        py = origin_y + pad.y_mm * scale_y
        pw = (pad.width_mm / 2.0) * scale_x
        ph = (pad.height_mm / 2.0) * scale_y
        draw.rectangle([px - pw, py - ph, px + pw, py + ph], fill=(235, 198, 92))

    # 3. SMD component bodies + designator text
    for comp in getattr(circuit, "components", []):
        if comp.layer != target_layer:
            continue
        cx = origin_x + comp.x_mm * scale_x
        cy = origin_y + comp.y_mm * scale_y
        if "SO-8" in comp.footprint:
            bw, bh = 3.9 * scale_x, 4.9 * scale_y
            draw.rectangle([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], fill=(32, 34, 40), outline=(90, 96, 110))
            # Pin 1 orientation dot (top-left of SO-8N at 0-deg)
            draw.ellipse([cx - bw / 2 + 3, cy - bh / 2 + 3, cx - bw / 2 + 9, cy - bh / 2 + 9], fill=(220, 224, 232))
        else:
            is_vert = abs(comp.rotation_deg % 180.0 - 90.0) < 1e-3
            bw, bh = (0.9 * scale_x, 1.5 * scale_y) if is_vert else (1.5 * scale_x, 0.9 * scale_y)
            body_fill = (40, 210, 145) if comp.designator.startswith("D") else (48, 52, 62)
            draw.rectangle([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], fill=body_fill)
        draw.text((cx - 10, cy + bh * 0.58 + 3), comp.designator, fill=(40, 48, 66))


def render_side_preview(
    side: SeparatedSide,
    *,
    keepouts: list[KeepoutZone] | None = None,
    show_keepouts: bool = False,
    circuit: Any = None,
    padding_px: int = 36,
) -> Image.Image:
    """Render a photorealistic 2D PCB composite preview (soldermask + color silk + 24K ENIG)."""
    h, w = side.board_mask.shape
    mask_rgb = SOLDERMASK_PALETTE.get(side.config.soldermask_color.lower(), SOLDERMASK_PALETTE["white"])

    # 1. Start with soldermask substrate + subtle satin vignette
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    vignette = 1.0 - 0.035 * (xx * xx + yy * yy)
    board_rgb = np.empty((h, w, 3), dtype=np.float32)
    for c in range(3):
        board_rgb[..., c] = mask_rgb[c] * vignette

    # 2. Composite color silkscreen ink over soldermask
    if side.config.color_silkscreen:
        silk_arr = np.asarray(side.color_silk_rgba.convert("RGBA"), dtype=np.float32)
        alpha = (silk_arr[..., 3:4] / 255.0) * side.board_mask[..., None]
        board_rgb = board_rgb * (1.0 - alpha) + silk_arr[..., :3] * alpha

    # 3. Composite 24K brushed ENIG gold with crisp micro-bevel shadow/highlight
    if np.any(side.enig_mask):
        gold_tex = _brushed_enig_gold_texture(h, w).astype(np.float32)
        # Micro-bevel rim around ENIG openings simulates copper thickness + soldermask step
        enig_dilated = ndimage.binary_dilation(side.enig_mask, iterations=1)
        rim = enig_dilated & ~side.enig_mask & side.board_mask
        board_rgb[rim] *= 0.86

        enig_inner = ndimage.binary_erosion(side.enig_mask, iterations=1)
        inner_rim = side.enig_mask & ~enig_inner
        gold_tex[inner_rim] = np.clip(gold_tex[inner_rim] * 1.08, 0, 255)

        enig_alpha = side.enig_mask[..., None].astype(np.float32)
        board_rgb = board_rgb * (1.0 - enig_alpha) + gold_tex * enig_alpha

    # 4. Crisp board-edge bevel
    board_eroded = ndimage.binary_erosion(side.board_mask, iterations=2)
    board_rim = side.board_mask & ~board_eroded
    board_rgb[board_rim] *= 0.88

    board_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    board_rgba[..., :3] = np.clip(board_rgb, 0, 255).astype(np.uint8)
    board_rgba[..., 3] = np.where(side.board_mask, 255, 0).astype(np.uint8)
    board_img = Image.fromarray(board_rgba, mode="RGBA")

    # 5. Place onto studio dark backdrop with soft drop shadow
    canvas_w = w + padding_px * 2
    canvas_h = h + padding_px * 2
    backdrop = Image.new("RGBA", (canvas_w, canvas_h), (20, 23, 30, 255))

    shadow_mask = Image.fromarray(np.where(side.board_mask, 165, 0).astype(np.uint8), mode="L")
    shadow_layer = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    shadow_tile = Image.new("RGBA", (w, h), (0, 0, 0, 255))
    shadow_tile.putalpha(shadow_mask)
    shadow_layer.paste(shadow_tile, (padding_px + 6, padding_px + 10))
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=12))

    backdrop.alpha_composite(shadow_layer)
    backdrop.alpha_composite(board_img, (padding_px, padding_px))

    px_per_mm_x = w / max(side.config.board_width_mm, 1e-6)
    px_per_mm_y = h / max(side.config.board_height_mm, 1e-6)
    if circuit is not None:
        _draw_circuit_overlay(
            backdrop,
            circuit=circuit,
            side_name=side.side,
            board_width_mm=side.config.board_width_mm,
            board_height_mm=side.config.board_height_mm,
            origin_x=float(padding_px),
            origin_y=float(padding_px),
            scale_x=px_per_mm_x,
            scale_y=px_per_mm_y,
        )

    # Optional keepout overlay (for Case 2 NFC coil keepout visualization)
    if show_keepouts and keepouts:
        draw = ImageDraw.Draw(backdrop)
        for zone in keepouts:
            if zone.side not in ("both", side.side):
                continue
            x0 = padding_px + zone.x_mm * px_per_mm_x
            y0 = padding_px + zone.y_mm * px_per_mm_y
            x1 = padding_px + (zone.x_mm + zone.width_mm) * px_per_mm_x
            y1 = padding_px + (zone.y_mm + zone.height_mm) * px_per_mm_y
            draw.rectangle([x0, y0, x1, y1], outline=(0, 224, 255, 220), width=3)

    return backdrop.convert("RGB")


def render_inspection_sheet(
    side: SeparatedSide,
    *,
    keepouts: list[KeepoutZone] | None = None,
    circuit: Any = None,
    tile_width: int = 720,
) -> Image.Image:
    """Render a 2x2 engineering layer inspection sheet (Preview / Silk / ENIG / Vector Map)."""
    h, w = side.board_mask.shape
    aspect = h / max(w, 1)
    tile_h = int(round(tile_width * aspect))
    header_h = 34
    gap = 18

    # Tile 1: Composite 2D PCB Preview
    t1 = render_side_preview(
        side,
        keepouts=keepouts,
        show_keepouts=bool(keepouts),
        circuit=circuit,
        padding_px=16,
    )
    t1 = t1.resize((tile_width, tile_h), Image.Resampling.LANCZOS)

    # Tile 2: Color Silkscreen layer over neutral checker/dark gray
    t2_bg = Image.new("RGBA", (w, h), (38, 42, 50, 255))
    t2_bg.alpha_composite(side.color_silk_rgba)
    t2 = t2_bg.convert("RGB").resize((tile_width, tile_h), Image.Resampling.LANCZOS)

    # Tile 3: 24K ENIG opening + copper mask
    enig_vis = np.full((h, w, 3), (26, 28, 34), dtype=np.uint8)
    enig_vis[side.board_mask] = (46, 50, 60)
    enig_vis[side.enig_mask] = (232, 189, 76)
    t3 = Image.fromarray(enig_vis, mode="RGB").resize((tile_width, tile_h), Image.Resampling.NEAREST)

    # Tile 4: Vectorized ENIG polygons + holes + keepouts
    t4 = Image.new("RGB", (tile_width, tile_h), (22, 26, 34))
    draw4 = ImageDraw.Draw(t4)
    sx = tile_width / max(side.config.board_width_mm, 1e-6)
    sy = tile_h / max(side.config.board_height_mm, 1e-6)
    # Paint shapes from largest exterior area to smallest so nested islands inside rings stay visible
    ordered_shapes = sorted(side.enig_shapes, key=lambda s: polygon_area(s.exterior), reverse=True)
    for shape in ordered_shapes:
        ext_pts = [(x * sx, y * sy) for x, y in shape.exterior]
        if len(ext_pts) >= 3:
            draw4.polygon(ext_pts, fill=(140, 108, 36), outline=(255, 224, 120))
        for hole in shape.holes:
            hole_pts = [(x * sx, y * sy) for x, y in hole]
            if len(hole_pts) >= 3:
                draw4.polygon(hole_pts, fill=(22, 26, 34), outline=(100, 190, 255))
    for zone in keepouts or []:
        if zone.side in ("both", side.side):
            draw4.rectangle(
                [
                    zone.x_mm * sx,
                    zone.y_mm * sy,
                    (zone.x_mm + zone.width_mm) * sx,
                    (zone.y_mm + zone.height_mm) * sy,
                ],
                outline=(0, 235, 255),
                width=2,
            )
    if circuit is not None:
        _draw_circuit_overlay(
            t4,
            circuit=circuit,
            side_name=side.side,
            board_width_mm=side.config.board_width_mm,
            board_height_mm=side.config.board_height_mm,
            origin_x=0.0,
            origin_y=0.0,
            scale_x=sx,
            scale_y=sy,
        )

    # Assemble 2x2 sheet
    sheet_w = gap * 3 + tile_width * 2
    sheet_h = gap * 3 + (tile_h + header_h) * 2
    sheet = Image.new("RGB", (sheet_w, sheet_h), (14, 16, 22))
    draw = ImageDraw.Draw(sheet)

    metrics = side.dfm_report.metrics
    dfm_badge = "PASS" if side.dfm_report.passed else f"FAIL ({side.dfm_report.error_count} errors)"
    titles = (
        f"1. 2D PCB Preview [{side.side.upper()}] | DFM: {dfm_badge}",
        f"2. Color Silkscreen (ENIG knockout={metrics.get('silk_enig_overlap_pct', 0)}% overlap)",
        f"3. 24K ENIG + Copper Mask (coverage={metrics.get('enig_coverage_pct', 0)}%, min={metrics.get('min_enig_feature_mm')}mm)",
        f"4. Vectorized ENIG Polygons ({len(side.enig_shapes)} shapes, edge>={metrics.get('min_edge_clearance_mm')}mm)",
    )
    tiles = (t1, t2, t3, t4)
    positions = (
        (gap, gap),
        (gap * 2 + tile_width, gap),
        (gap, gap * 2 + tile_h + header_h),
        (gap * 2 + tile_width, gap * 2 + tile_h + header_h),
    )

    for (px, py), title, tile in zip(positions, titles, tiles):
        draw.rectangle([px, py, px + tile_width, py + header_h], fill=(28, 33, 44))
        draw.text((px + 10, py + 10), title, fill=(238, 240, 246))
        sheet.paste(tile, (px, py + header_h))

    return sheet


def save_preview_bundle(
    side: SeparatedSide,
    output_dir: str | Path,
    *,
    keepouts: list[KeepoutZone] | None = None,
    circuit: Any = None,
) -> dict[str, Path]:
    """Save color silkscreen PNG, ENIG mask PNG, 2D PCB preview, and 4-up inspection sheet."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = side.side

    silk_path = out / f"color_silk_{tag}.png"
    enig_path = out / f"enig_mask_{tag}.png"
    preview_path = out / f"preview_{tag}.png"
    sheet_path = out / f"inspection_sheet_{tag}.png"

    side.color_silk_rgba.save(silk_path, dpi=(side.config.dpi, side.config.dpi))
    Image.fromarray(np.where(side.enig_mask, 255, 0).astype(np.uint8), mode="L").save(
        enig_path, dpi=(side.config.dpi, side.config.dpi)
    )
    render_side_preview(side, keepouts=keepouts, show_keepouts=bool(keepouts), circuit=circuit).save(preview_path)
    render_inspection_sheet(side, keepouts=keepouts, circuit=circuit).save(sheet_path)

    return {
        "color_silk": silk_path,
        "enig_mask": enig_path,
        "preview": preview_path,
        "inspection_sheet": sheet_path,
    }
