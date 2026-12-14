"""Procedural front & back artwork generator for Example 2: Functional NFC Glow Badge."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _star(cx: float, cy: float, r_out: float, r_in: float, pts: int = 4) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for i in range(pts * 2):
        ang = -math.pi / 2.0 + i * math.pi / pts
        r = r_out if i % 2 == 0 else r_in
        out.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return out


def generate_nfc_badge_front(width_px: int = 1011, height_px: int = 638) -> Image.Image:
    """Create vibrant twilight firefly NFC badge front art (color silk center + gold side wings)."""
    yy, xx = np.mgrid[0:height_px, 0:width_px].astype(np.float32)
    nx = xx / max(width_px - 1, 1)
    ny = yy / max(height_px - 1, 1)

    # Deep emerald-sapphire night gradient with glowing NFC energy core at center-upper (0.5, 0.42)
    r = 14.0 + 30.0 * (1.0 - ny) + 42.0 * np.exp(-((nx - 0.5) ** 2 / 0.045 + (ny - 0.42) ** 2 / 0.06))
    g = 32.0 + 96.0 * np.exp(-((nx - 0.5) ** 2 / 0.07 + (ny - 0.42) ** 2 / 0.09)) + 45.0 * (1.0 - ny)
    b = 58.0 + 86.0 * (1.0 - 0.5 * ny) + 74.0 * np.exp(-((nx - 0.5) ** 2 / 0.08 + (ny - 0.42) ** 2 / 0.11))

    # Sweeping turquoise energy waves across the NFC induction zone (pure non-conductive color silk)
    wave = np.exp(-((ny - (0.42 + 0.14 * np.sin((nx - 0.5) * 7.5))) ** 2) / 0.008)
    r += 32.0 * wave
    g += 135.0 * wave
    b += 112.0 * wave

    rgb = np.stack([np.clip(r, 0, 255), np.clip(g, 0, 255), np.clip(b, 0, 255)], axis=-1).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB").convert("RGBA")

    # Luminous emerald-cyan NFC pulse rings in the center (color silkscreen, stays 100% RF-transparent!)
    glow = Image.new("RGBA", (width_px, height_px), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    cx, cy = width_px * 0.5, height_px * 0.42
    for rad, alpha in ((155, 80), (110, 120), (65, 175)):
        gdraw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=(96, 255, 224, alpha), width=10)
    gdraw.ellipse([cx - 32, cy - 32, cx + 32, cy + 32], fill=(150, 255, 228, 220))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=9))
    img.alpha_composite(glow)

    draw = ImageDraw.Draw(img)
    # Crisp cyan wireless wave arcs in the center (non-gold so stays color silkscreen)
    cyan = (112, 248, 224, 255)
    for rad in (68, 102, 136):
        draw.arc([cx - rad, cy - rad, cx + rad, cy + rad], start=210, end=330, fill=cyan, width=7)
        draw.arc([cx - rad, cy - rad, cx + rad, cy + rad], start=30, end=150, fill=cyan, width=7)
    draw.polygon(_star(cx, cy, 42, 16, pts=4), fill=(215, 255, 244, 255))

    # Bold golden side-wing filigree outside the NFC keepout window (becomes 24K ENIG!)
    gold = (255, 218, 92, 255)
    for sign in (-1, 1):
        wx = width_px * (0.5 + sign * 0.385)
        draw.polygon(_star(wx, height_px * 0.25, 42, 15, pts=4), fill=gold)
        draw.polygon(_star(wx, height_px * 0.56, 30, 11, pts=4), fill=gold)
        draw.polygon(_star(wx, height_px * 0.80, 22, 8, pts=4), fill=gold)
        draw.line([(wx, height_px * 0.33), (wx, height_px * 0.49)], fill=gold, width=8)

    # Intentional golden spark right inside the center to prove KeepoutZone blocks copper/ENIG!
    draw.polygon(_star(cx, cy, 18, 7, pts=4), fill=gold)

    return img.convert("RGB")


def generate_nfc_badge_back(width_px: int = 1011, height_px: int = 638) -> Image.Image:
    """Clean porcelain-white technical back canvas leaving space for NFC coil & SMD circuit."""
    img = Image.new("RGB", (width_px, height_px), (246, 245, 240))
    draw = ImageDraw.Draw(img)
    teal = (28, 112, 118)
    navy = (26, 46, 82)
    # Subtle porcelain-white technical border lines (non-gold silkscreen accents)
    draw.rounded_rectangle([54, 44, width_px - 54, height_px - 44], radius=24, outline=teal, width=6)
    draw.text((88, 62), "COPPERMUSE NFC 13.56MHz // ST25DV04KC", fill=navy)
    draw.text((88, height_px - 82), "RF KEEPOUT: 0% DECORATIVE COPPER", fill=teal)
    return img


def ensure_badge_artwork(assets_dir: str | Path) -> tuple[Path, Path]:
    target = Path(assets_dir)
    target.mkdir(parents=True, exist_ok=True)
    front_path = target / "badge_front.png"
    back_path = target / "badge_back.png"
    if not front_path.is_file():
        generate_nfc_badge_front().save(front_path, dpi=(300, 300))
    if not back_path.is_file():
        generate_nfc_badge_back().save(back_path, dpi=(300, 300))
    return front_path, back_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parent / "assets"
    front, back = ensure_badge_artwork(root)
    print(f"Generated Case 2 badge artwork:\n  Front: {front}\n  Back : {back}")
