"""Procedural RGBA shaped-shield artwork generator for Example 3: Shaped ENIG QR Maker Card."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _shield_polygon(w: int, h: int, margin: float = 0.06) -> list[tuple[float, float]]:
    """Stylized symmetrical octagonal maker crest / shield silhouette."""
    mx = w * margin
    my = h * margin
    cx = w * 0.5
    return [
        (cx - w * 0.30, my),
        (cx + w * 0.30, my),
        (w - mx, h * 0.24),
        (w - mx, h * 0.64),
        (cx + w * 0.28, h - my * 1.6),
        (cx, h - my),
        (cx - w * 0.28, h - my * 1.6),
        (mx, h * 0.64),
        (mx, h * 0.24),
    ]


def _star(cx: float, cy: float, r_out: float, r_in: float, pts: int = 4) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for i in range(pts * 2):
        ang = -math.pi / 2.0 + i * math.pi / pts
        r = r_out if i % 2 == 0 else r_in
        out.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return out


def _make_shield_mask(w: int, h: int) -> Image.Image:
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).polygon(_shield_polygon(w, h), fill=255)
    return mask


def generate_shaped_front(size_px: int = 850) -> Image.Image:
    """Create RGBA transparent-background shield crest front artwork."""
    yy, xx = np.mgrid[0:size_px, 0:size_px].astype(np.float32)
    nx = xx / max(size_px - 1, 1)
    ny = yy / max(size_px - 1, 1)

    # Rich cyber-emerald & deep obsidian gradient
    r = 18.0 + 30.0 * (1.0 - ny) + 28.0 * np.exp(-((nx - 0.5) ** 2 + (ny - 0.38) ** 2) / 0.08)
    g = 32.0 + 92.0 * (1.0 - ny * 0.7) + 95.0 * np.exp(-((nx - 0.5) ** 2 + (ny - 0.40) ** 2) / 0.09)
    b = 54.0 + 96.0 * (1.0 - 0.4 * ny) + 60.0 * np.exp(-((nx - 0.5) ** 2 + (ny - 0.40) ** 2) / 0.12)

    rgb = np.stack([np.clip(r, 0, 255), np.clip(g, 0, 255), np.clip(b, 0, 255)], axis=-1).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    draw = ImageDraw.Draw(img)

    cx, cy = size_px * 0.5, size_px * 0.43
    gold = (255, 218, 92, 255)
    cyan = (78, 232, 206, 255)

    # Heraldic golden diamond emblem & twin chevron accents
    draw.ellipse([cx - 140, cy - 140, cx + 140, cy + 140], outline=gold, width=14)
    draw.ellipse([cx - 102, cy - 102, cx + 102, cy + 102], outline=cyan, width=8)
    draw.polygon(_star(cx, cy, 86, 28, pts=8), fill=gold)
    draw.ellipse([cx - 24, cy - 24, cx + 24, cy + 24], fill=(18, 42, 68, 255))

    # Lower chevron ribbons
    draw.line([(cx - 140, size_px * 0.67), (cx, size_px * 0.78), (cx + 140, size_px * 0.67)], fill=gold, width=14)
    draw.polygon(_star(cx - 210, size_px * 0.42, 30, 11, pts=4), fill=gold)
    draw.polygon(_star(cx + 210, size_px * 0.42, 30, 11, pts=4), fill=gold)

    # Apply crisp transparent shield silhouette alpha mask
    img.putalpha(_make_shield_mask(size_px, size_px))
    return img


def generate_shaped_back(size_px: int = 850) -> Image.Image:
    """Create RGBA shield back with deep sapphire perimeter and clean center for 24K ENIG QR."""
    img = Image.new("RGBA", (size_px, size_px), (22, 40, 76, 255))
    draw = ImageDraw.Draw(img)
    cx = size_px * 0.5
    gold = (255, 218, 92, 255)
    # Decorative golden top crest & bottom chevron (outside the central QR quiet zone)
    draw.polygon(_star(cx, size_px * 0.145, 28, 10, pts=4), fill=gold)
    draw.line([(cx - 95, size_px * 0.80), (cx, size_px * 0.87), (cx + 95, size_px * 0.80)], fill=gold, width=12)
    img.putalpha(_make_shield_mask(size_px, size_px))
    return img


def ensure_shaped_artwork(assets_dir: str | Path) -> tuple[Path, Path]:
    target = Path(assets_dir)
    target.mkdir(parents=True, exist_ok=True)
    front_path = target / "shield_front.png"
    back_path = target / "shield_back.png"
    if not front_path.is_file():
        generate_shaped_front().save(front_path, dpi=(300, 300))
    if not back_path.is_file():
        generate_shaped_back().save(back_path, dpi=(300, 300))
    return front_path, back_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parent / "assets"
    front, back = ensure_shaped_artwork(root)
    print(f"Generated Case 3 shaped shield artwork:\n  Front: {front}\n  Back : {back}")
