"""Procedural high-resolution reference artwork generator for Example 1 (no external assets needed)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _star_polygon(cx: float, cy: float, r_outer: float, r_inner: float, points: int = 8) -> list[tuple[float, float]]:
    verts: list[tuple[float, float]] = []
    for i in range(points * 2):
        ang = -math.pi / 2.0 + (i * math.pi / points)
        r = r_outer if i % 2 == 0 else r_inner
        verts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return verts


def generate_front_artwork(width_px: int = 1011, height_px: int = 638) -> Image.Image:
    """Synthesize a luminous twilight celestial firefly collector's card front illustration."""
    yy, xx = np.mgrid[0:height_px, 0:width_px].astype(np.float32)
    nx = xx / max(width_px - 1, 1)
    ny = yy / max(height_px - 1, 1)

    # Rich midnight-indigo to emerald-teal celestial sky gradient
    r = 16.0 + 26.0 * (1.0 - ny) + 38.0 * np.exp(-((nx - 0.50) ** 2 / 0.08 + (ny - 0.48) ** 2 / 0.12))
    g = 24.0 + 78.0 * (1.0 - ny) * 0.7 + 125.0 * np.exp(-((nx - 0.50) ** 2 / 0.09 + (ny - 0.52) ** 2 / 0.14))
    b = 58.0 + 95.0 * (1.0 - ny * 0.65) + 90.0 * np.exp(-((nx - 0.50) ** 2 / 0.11 + (ny - 0.45) ** 2 / 0.16))

    # Diagonal nebula aurora ribbon (cyan -> rose-violet)
    ribbon = np.exp(-((ny - (0.62 - 0.30 * nx + 0.07 * np.sin(nx * 6.5))) ** 2) / 0.012)
    r += 82.0 * ribbon * (0.4 + 0.6 * nx)
    g += 118.0 * ribbon * (1.0 - 0.45 * nx)
    b += 110.0 * ribbon

    rgb = np.stack([np.clip(r, 0, 255), np.clip(g, 0, 255), np.clip(b, 0, 255)], axis=-1).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB").convert("RGBA")

    # Add soft firefly glow orbs
    glow = Image.new("RGBA", (width_px, height_px), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    orbs = [
        (0.22, 0.30, 22, (130, 255, 215, 190)),
        (0.78, 0.28, 26, (255, 228, 128, 210)),
        (0.73, 0.70, 20, (130, 255, 215, 180)),
        (0.27, 0.72, 24, (255, 216, 118, 200)),
        (0.50, 0.50, 120, (255, 220, 115, 95)),
    ]
    for ox, oy, rad, col in orbs:
        cx, cy = ox * width_px, oy * height_px
        gdraw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=col)
    glow = glow.filter(ImageFilter.GaussianBlur(radius=18))
    img.alpha_composite(glow)

    # Crisp golden emblem & botanical filigree designed to extract cleanly onto 24K ENIG
    draw = ImageDraw.Draw(img)
    cx, cy = width_px * 0.5, height_px * 0.50
    gold_bright = (255, 224, 112, 255)
    gold_warm = (248, 204, 86, 255)
    teal_accent = (72, 232, 204, 255)

    # Concentric celestial astrolabe rings (thick enough for crisp >=0.4mm ENIG)
    for radius, width in ((178, 10), (146, 6)):
        draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], outline=gold_bright, width=width)

    # Central 8-point celestial firefly star
    draw.polygon(_star_polygon(cx, cy, 112, 34, points=8), fill=gold_bright)
    draw.ellipse([cx - 32, cy - 32, cx + 32, cy + 32], fill=(22, 54, 78, 255), outline=teal_accent, width=6)
    draw.polygon(_star_polygon(cx, cy, 22, 9, points=4), fill=gold_bright)

    # Symmetrical left & right crescent arcs (alpha-punched so nebula sky flows through)
    for sign in (-1, 1):
        mx = cx + sign * 285
        my = cy
        crescent_layer = Image.new("RGBA", (width_px, height_px), (0, 0, 0, 0))
        cdraw = ImageDraw.Draw(crescent_layer)
        cdraw.ellipse([mx - 58, my - 58, mx + 58, my + 58], fill=gold_warm)
        cdraw.ellipse([mx - 58 + sign * 22, my - 50, mx + 58 + sign * 22, my + 50], fill=(0, 0, 0, 0))
        cdraw.polygon(_star_polygon(mx + sign * 18, my, 24, 9, points=4), fill=gold_bright)
        img.alpha_composite(crescent_layer)
    draw = ImageDraw.Draw(img)

    # Corner celestial diamonds
    for fx, fy in ((0.11, 0.16), (0.89, 0.16), (0.11, 0.84), (0.89, 0.84)):
        dx, dy = fx * width_px, fy * height_px
        draw.polygon(_star_polygon(dx, dy, 28, 12, points=4), fill=gold_bright)

    return img.convert("RGB")


def generate_back_artwork(width_px: int = 1011, height_px: int = 638) -> Image.Image:
    """Synthesize a symmetrical porcelain-white + sapphire tarot emblem card back."""
    # Clean porcelain-white studio background with soft sapphire central medallion
    img = Image.new("RGB", (width_px, height_px), (244, 243, 238))
    draw = ImageDraw.Draw(img)

    cx, cy = width_px * 0.5, height_px * 0.5
    sapphire = (22, 44, 86)
    teal = (36, 146, 148)
    gold = (252, 208, 76)

    # Inner deep-sapphire tarot panel leaving clean porcelain-white border
    pad_x, pad_y = 72, 56
    draw.rounded_rectangle(
        [pad_x, pad_y, width_px - pad_x, height_px - pad_y],
        radius=26,
        fill=sapphire,
        outline=teal,
        width=8,
    )

    # Symmetrical concentric gold clock/astrolabe rings
    draw.ellipse([cx - 188, cy - 188, cx + 188, cy + 188], outline=gold, width=10)
    draw.ellipse([cx - 134, cy - 134, cx + 134, cy + 134], outline=teal, width=8)
    draw.ellipse([cx - 96, cy - 96, cx + 96, cy + 96], outline=gold, width=8)

    # 12 radial tarot clock ticks
    for hour in range(12):
        ang = hour * (math.pi / 6.0)
        x1 = cx + 144 * math.cos(ang)
        y1 = cy + 144 * math.sin(ang)
        x2 = cx + 178 * math.cos(ang)
        y2 = cy + 178 * math.sin(ang)
        draw.line([(x1, y1), (x2, y2)], fill=gold, width=8)

    # Center compass rose
    draw.polygon(_star_polygon(cx, cy, 78, 26, points=8), fill=gold)
    draw.ellipse([cx - 22, cy - 22, cx + 22, cy + 22], fill=sapphire)

    # Left & right symmetrical wing medallions
    for sign in (-1, 1):
        wx = cx + sign * 305
        draw.polygon(_star_polygon(wx, cy, 44, 16, points=4), fill=gold)
        draw.line([(cx + sign * 204, cy), (wx - sign * 52, cy)], fill=gold, width=8)

    return img


def ensure_sample_artwork(assets_dir: str | Path) -> tuple[Path, Path]:
    """Ensure sample front/back PNGs exist in `assets_dir` and return their paths."""
    target = Path(assets_dir)
    target.mkdir(parents=True, exist_ok=True)
    front_path = target / "sample_front.png"
    back_path = target / "sample_back.png"
    if not front_path.is_file():
        generate_front_artwork().save(front_path, dpi=(300, 300))
    if not back_path.is_file():
        generate_back_artwork().save(back_path, dpi=(300, 300))
    return front_path, back_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parent / "assets"
    front, back = ensure_sample_artwork(root)
    print(f"Generated Case 1 sample artwork:\n  Front: {front}\n  Back : {back}")
