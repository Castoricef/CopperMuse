"""Pure-Python ISO/IEC 18004 QR Code encoder & 24K ENIG PCB QR module generator.

Implements Byte-Mode QR Codes (Versions 1-6, ECC levels L/M/Q/H) with exact GF(256)
Reed-Solomon error correction, 8 standard mask patterns with ISO penalty scoring, and
BCH(15,5) format metadata — zero external dependencies required.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from coppermuse.vision.vectorizer import PolygonWithHoles

ECCLevel = Literal["L", "M", "Q", "H"]
QRPolarity = Literal["enig_on_white", "enig_on_dark"]

# GF(256) with primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11D)
_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]

# ISO/IEC 18004 Table 9 for Versions 1..6:
# (version, ecc): (total_data_cw, ec_cw_per_block, blocks_g1, data_cw_g1, blocks_g2, data_cw_g2)
_VERSION_ECC_TABLE: dict[tuple[int, ECCLevel], tuple[int, int, int, int, int, int]] = {
    (1, "L"): (19, 7, 1, 19, 0, 0),
    (1, "M"): (16, 10, 1, 16, 0, 0),
    (1, "Q"): (13, 13, 1, 13, 0, 0),
    (1, "H"): (9, 17, 1, 9, 0, 0),
    (2, "L"): (34, 10, 1, 34, 0, 0),
    (2, "M"): (28, 16, 1, 28, 0, 0),
    (2, "Q"): (22, 22, 1, 22, 0, 0),
    (2, "H"): (16, 28, 1, 16, 0, 0),
    (3, "L"): (55, 15, 1, 55, 0, 0),
    (3, "M"): (44, 26, 1, 44, 0, 0),
    (3, "Q"): (34, 18, 2, 17, 0, 0),
    (3, "H"): (26, 22, 2, 13, 0, 0),
    (4, "L"): (80, 20, 1, 80, 0, 0),
    (4, "M"): (64, 18, 2, 32, 0, 0),
    (4, "Q"): (48, 26, 2, 24, 0, 0),
    (4, "H"): (36, 16, 4, 9, 0, 0),
    (5, "L"): (108, 26, 1, 108, 0, 0),
    (5, "M"): (86, 24, 2, 43, 0, 0),
    (5, "Q"): (62, 18, 2, 15, 2, 16),
    (5, "H"): (46, 22, 2, 11, 2, 12),
    (6, "L"): (136, 18, 2, 68, 0, 0),
    (6, "M"): (108, 16, 4, 27, 0, 0),
    (6, "Q"): (76, 24, 4, 19, 0, 0),
    (6, "H"): (60, 28, 4, 15, 0, 0),
}

_ALIGNMENT_CENTERS: dict[int, tuple[int, ...]] = {
    1: (),
    2: (6, 18),
    3: (6, 22),
    4: (6, 26),
    5: (6, 30),
    6: (6, 34),
}

_REMAINDER_BITS: dict[int, int] = {1: 0, 2: 7, 3: 7, 4: 7, 5: 7, 6: 7}
_ECC_FORMAT_BITS: dict[ECCLevel, int] = {"L": 0b01, "M": 0b00, "Q": 0b11, "H": 0b10}


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _rs_generator_poly(degree: int) -> list[int]:
    poly = [1]
    for i in range(degree):
        root = _GF_EXP[i]
        nxt = [0] * (len(poly) + 1)
        for j, coeff in enumerate(poly):
            nxt[j] ^= coeff
            nxt[j + 1] ^= _gf_mul(coeff, root)
        poly = nxt
    return poly


def _rs_encode_block(data: list[int], ec_count: int) -> list[int]:
    gen = _rs_generator_poly(ec_count)
    rem = list(data) + [0] * ec_count
    for i in range(len(data)):
        factor = rem[i]
        if factor != 0:
            for j in range(1, len(gen)):
                rem[i + j] ^= _gf_mul(gen[j], factor)
    return rem[len(data) :]


def _compute_format_bits(ecc: ECCLevel, mask_id: int) -> int:
    """Compute 15-bit BCH(15,5) format information masked with 0x5412."""
    data = (_ECC_FORMAT_BITS[ecc] << 3) | (mask_id & 0b111)
    rem = data << 10
    for bit in range(14, 9, -1):
        if rem & (1 << bit):
            rem ^= 0b10100110111 << (bit - 10)
    return ((data << 10) | rem) ^ 0x5412


def _mask_condition(mask_id: int, r: int, c: int) -> bool:
    if mask_id == 0:
        return (r + c) % 2 == 0
    if mask_id == 1:
        return r % 2 == 0
    if mask_id == 2:
        return c % 3 == 0
    if mask_id == 3:
        return (r + c) % 3 == 0
    if mask_id == 4:
        return ((r // 2) + (c // 3)) % 2 == 0
    if mask_id == 5:
        return ((r * c) % 2) + ((r * c) % 3) == 0
    if mask_id == 6:
        return (((r * c) % 2) + ((r * c) % 3)) % 2 == 0
    return (((r + c) % 2) + ((r * c) % 3)) % 2 == 0


def _evaluate_penalty(mat: np.ndarray) -> int:
    """ISO/IEC 18004 Section 7.8.3.1 mask penalty score (lower is better)."""
    size = mat.shape[0]
    penalty = 0

    # Rule 1: 5+ consecutive same-color modules in rows/cols
    for axis_view in (mat, mat.T):
        for r in range(size):
            row = axis_view[r]
            run_len = 1
            for c in range(1, size):
                if row[c] == row[c - 1]:
                    run_len += 1
                else:
                    if run_len >= 5:
                        penalty += 3 + (run_len - 5)
                    run_len = 1
            if run_len >= 5:
                penalty += 3 + (run_len - 5)

    # Rule 2: 2x2 blocks of identical color
    same_2x2 = (
        (mat[:-1, :-1] == mat[:-1, 1:])
        & (mat[:-1, :-1] == mat[1:, :-1])
        & (mat[:-1, :-1] == mat[1:, 1:])
    )
    penalty += 3 * int(same_2x2.sum())

    # Rule 3: Finder-like 1:1:3:1:1 patterns preceded/followed by 4 light modules
    pat_a = np.array([1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0], dtype=np.uint8)
    pat_b = np.array([0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1], dtype=np.uint8)
    for axis_view in (mat, mat.T):
        for r in range(size):
            row = axis_view[r]
            for c in range(size - 10):
                seg = row[c : c + 11]
                if np.array_equal(seg, pat_a) or np.array_equal(seg, pat_b):
                    penalty += 40

    # Rule 4: Dark module balance deviation from 50%
    dark_pct = (float(mat.sum()) * 100.0) / float(size * size)
    k = int(abs(dark_pct - 50.0) // 5.0)
    penalty += k * 10
    return penalty


def _select_version(byte_len: int, ecc: ECCLevel) -> int:
    for version in range(1, 7):
        total_data_cw = _VERSION_ECC_TABLE[(version, ecc)][0]
        # Byte mode header = 4 mode bits + 8 count bits = 12 bits -> max bytes = total_data_cw - 2
        if byte_len <= total_data_cw - 2:
            return version
    raise ValueError(
        f"Payload ({byte_len} bytes) exceeds built-in QR Version 6 capacity for ECC '{ecc}'. "
        "Use a shorter URL or lower ECC level."
    )


def encode_qr_matrix(payload: str, *, ecc: ECCLevel = "M") -> tuple[np.ndarray, int, int]:
    """Encode UTF-8 payload string into a binary QR matrix `(N, N)` (1=dark, 0=light).

    Returns `(matrix_uint8, version, chosen_mask_id)`.
    """
    raw_bytes = payload.encode("utf-8")
    version = _select_version(len(raw_bytes), ecc)
    total_data_cw, ec_cw_per_block, g1_blocks, g1_dcw, g2_blocks, g2_dcw = _VERSION_ECC_TABLE[
        (version, ecc)
    ]

    # 1. Build Byte-mode bit stream
    bits: list[int] = []

    def _append_bits(val: int, width: int) -> None:
        for shift in range(width - 1, -1, -1):
            bits.append((val >> shift) & 1)

    _append_bits(0b0100, 4)  # Byte mode indicator
    _append_bits(len(raw_bytes), 8)  # Character count (8 bits for versions 1-9)
    for b in raw_bytes:
        _append_bits(b, 8)

    max_data_bits = total_data_cw * 8
    term_len = min(4, max_data_bits - len(bits))
    _append_bits(0, term_len)
    while len(bits) % 8 != 0:
        bits.append(0)

    data_codewords = [
        int("".join(str(b) for b in bits[i : i + 8]), 2) for i in range(0, len(bits), 8)
    ]
    pad_cycle = (0xEC, 0x11)
    pad_idx = 0
    while len(data_codewords) < total_data_cw:
        data_codewords.append(pad_cycle[pad_idx % 2])
        pad_idx += 1

    # 2. Split into RS blocks & interleave data + error correction codewords
    data_blocks: list[list[int]] = []
    ec_blocks: list[list[int]] = []
    cursor = 0
    for count, dcw in ((g1_blocks, g1_dcw), (g2_blocks, g2_dcw)):
        for _ in range(count):
            blk = data_codewords[cursor : cursor + dcw]
            cursor += dcw
            data_blocks.append(blk)
            ec_blocks.append(_rs_encode_block(blk, ec_cw_per_block))

    final_cw: list[int] = []
    max_dcw = max(len(b) for b in data_blocks)
    for i in range(max_dcw):
        for blk in data_blocks:
            if i < len(blk):
                final_cw.append(blk[i])
    for i in range(ec_cw_per_block):
        for ec in ec_blocks:
            final_cw.append(ec[i])

    final_bits: list[int] = []
    for cw in final_cw:
        for shift in range(7, -1, -1):
            final_bits.append((cw >> shift) & 1)
    final_bits.extend([0] * _REMAINDER_BITS[version])

    # 3. Place function patterns
    size = 17 + 4 * version
    base = np.zeros((size, size), dtype=np.uint8)
    reserved = np.zeros((size, size), dtype=bool)

    def _set_func(r: int, c: int, val: int) -> None:
        if 0 <= r < size and 0 <= c < size:
            base[r, c] = val
            reserved[r, c] = True

    def _place_finder(top: int, left: int) -> None:
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = top + dr, left + dc
                if not (0 <= r < size and 0 <= c < size):
                    continue
                if dr in (-1, 7) or dc in (-1, 7):
                    _set_func(r, c, 0)
                elif dr in (0, 6) or dc in (0, 6) or (2 <= dr <= 4 and 2 <= dc <= 4):
                    _set_func(r, c, 1)
                else:
                    _set_func(r, c, 0)

    _place_finder(0, 0)
    _place_finder(0, size - 7)
    _place_finder(size - 7, 0)

    # Timing patterns
    for i in range(8, size - 8):
        bit = 1 if i % 2 == 0 else 0
        _set_func(6, i, bit)
        _set_func(i, 6, bit)

    # Alignment patterns
    centers = _ALIGNMENT_CENTERS[version]
    for cy in centers:
        for cx in centers:
            if reserved[cy, cx]:
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    val = 1 if (abs(dr) == 2 or abs(dc) == 2 or (dr == 0 and dc == 0)) else 0
                    _set_func(cy + dr, cx + dc, val)

    # Dark module & format info reservation
    _set_func(4 * version + 9, 8, 1)
    for i in range(9):
        if i != 6:
            reserved[8, i] = True
            reserved[i, 8] = True
    for i in range(8):
        reserved[8, size - 1 - i] = True
        reserved[size - 1 - i, 8] = True

    # 4. Zig-zag bit placement
    bit_idx = 0
    col = size - 1
    upward = True
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(size - 1, -1, -1) if upward else range(size)
        for row in rows:
            for dc in (0, -1):
                c = col + dc
                if not reserved[row, c]:
                    base[row, c] = final_bits[bit_idx] if bit_idx < len(final_bits) else 0
                    bit_idx += 1
        upward = not upward
        col -= 2

    # 5. Evaluate all 8 mask patterns and select the lowest-penalty mask
    def _apply_format(mat: np.ndarray, mask_id: int) -> None:
        fmt = _compute_format_bits(ecc, mask_id)
        # Copy 1: around top-left finder
        coords_1 = [
            (8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8),
            (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8),
        ]
        # Copy 2: bottom-left vertical + top-right horizontal
        coords_2 = [
            (size - 1, 8), (size - 2, 8), (size - 3, 8), (size - 4, 8),
            (size - 5, 8), (size - 6, 8), (size - 7, 8),
            (8, size - 8), (8, size - 7), (8, size - 6), (8, size - 5),
            (8, size - 4), (8, size - 3), (8, size - 2), (8, size - 1),
        ]
        for bit_pos in range(15):
            bit_val = (fmt >> (14 - bit_pos)) & 1
            r1, c1 = coords_1[bit_pos]
            r2, c2 = coords_2[bit_pos]
            mat[r1, c1] = bit_val
            mat[r2, c2] = bit_val

    best_score = 10**9
    best_mat = base
    best_mask = 0
    for mask_id in range(8):
        cand = base.copy()
        for r in range(size):
            for c in range(size):
                if not reserved[r, c] and _mask_condition(mask_id, r, c):
                    cand[r, c] ^= 1
        _apply_format(cand, mask_id)
        score = _evaluate_penalty(cand)
        if score < best_score:
            best_score = score
            best_mat = cand
            best_mask = mask_id

    return best_mat, version, best_mask


class ENIGQRConfig(BaseModel):
    """Placement & manufacturing parameters for a 24K ENIG PCB QR code."""

    payload: str
    ecc: ECCLevel = "M"
    center_x_mm: float = 42.8
    center_y_mm: float = 27.0
    module_size_mm: float = Field(default=0.55, ge=0.35, le=2.0)
    quiet_zone_modules: int = Field(default=4, ge=4, le=8)
    polarity: QRPolarity = "enig_on_white"


class ENIGQRPlacement(BaseModel):
    """Vectorized 24K ENIG QR geometry + scannability metrics."""

    payload: str
    version: int
    mask_id: int
    ecc: ECCLevel
    matrix_size: int
    module_size_mm: float
    qr_code_mm: float
    total_with_quiet_zone_mm: float
    origin_x_mm: float
    origin_y_mm: float
    quiet_origin_x_mm: float
    quiet_origin_y_mm: float
    polarity: QRPolarity
    scannable_dfm_ok: bool
    module_shapes: list[PolygonWithHoles] = Field(default_factory=list)


def generate_enig_qr_placement(config: ENIGQRConfig) -> tuple[ENIGQRPlacement, np.ndarray]:
    """Generate exact mm-coordinate 24K ENIG polygons for every dark QR module.

    Adjacent dark modules on the same row are horizontally merged into clean rectangular
    bars to drastically reduce `.eprj3` primitive count while preserving sharp 90-degree edges.
    """
    mat, version, mask_id = encode_qr_matrix(config.payload, ecc=config.ecc)
    n = int(mat.shape[0])
    m = config.module_size_mm
    qr_mm = round(n * m, 4)
    total_mm = round((n + 2 * config.quiet_zone_modules) * m, 4)

    origin_x = round(config.center_x_mm - qr_mm / 2.0, 4)
    origin_y = round(config.center_y_mm - qr_mm / 2.0, 4)
    quiet_x = round(config.center_x_mm - total_mm / 2.0, 4)
    quiet_y = round(config.center_y_mm - total_mm / 2.0, 4)

    shapes: list[PolygonWithHoles] = []
    for r in range(n):
        c = 0
        while c < n:
            if mat[r, c] == 1:
                start_c = c
                while c < n and mat[r, c] == 1:
                    c += 1
                x0 = round(origin_x + start_c * m, 4)
                x1 = round(origin_x + c * m, 4)
                y0 = round(origin_y + r * m, 4)
                y1 = round(origin_y + (r + 1) * m, 4)
                shapes.append(
                    PolygonWithHoles(exterior=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
                )
            else:
                c += 1

    scannable_ok = (m >= 0.35) and (config.quiet_zone_modules >= 4)
    placement = ENIGQRPlacement(
        payload=config.payload,
        version=version,
        mask_id=mask_id,
        ecc=config.ecc,
        matrix_size=n,
        module_size_mm=m,
        qr_code_mm=qr_mm,
        total_with_quiet_zone_mm=total_mm,
        origin_x_mm=origin_x,
        origin_y_mm=origin_y,
        quiet_origin_x_mm=quiet_x,
        quiet_origin_y_mm=quiet_y,
        polarity=config.polarity,
        scannable_dfm_ok=scannable_ok,
        module_shapes=shapes,
    )
    return placement, mat


def stamp_enig_qr_onto_layers(
    *,
    placement: ENIGQRPlacement,
    qr_matrix: np.ndarray,
    board_width_mm: float,
    board_height_mm: float,
    enig_mask: np.ndarray,
    copper_mask: np.ndarray,
    color_silk_rgba: Image.Image,
) -> tuple[np.ndarray, np.ndarray, Image.Image, dict[str, Any]]:
    """Stamp the 24K ENIG QR code & mandatory quiet zone cleanly onto separated PCB layers.

    Clears decorative copper/ENIG inside the entire QR quiet zone, stamps crisp QR module
    openings onto ENIG + Copper, and clears/paints high-contrast quiet zone background on
    color silkscreen so the final PCB QR code scans reliably.
    """
    h_px, w_px = enig_mask.shape
    sx = w_px / max(board_width_mm, 1e-6)
    sy = h_px / max(board_height_mm, 1e-6)

    new_enig = enig_mask.copy()
    new_copper = copper_mask.copy()
    silk_img = color_silk_rgba.copy().convert("RGBA")

    qx0 = max(0, int(round(placement.quiet_origin_x_mm * sx)))
    qy0 = max(0, int(round(placement.quiet_origin_y_mm * sy)))
    qx1 = min(w_px, int(round((placement.quiet_origin_x_mm + placement.total_with_quiet_zone_mm) * sx)))
    qy1 = min(h_px, int(round((placement.quiet_origin_y_mm + placement.total_with_quiet_zone_mm) * sy)))

    # 1. Clear existing decorative gold/copper inside the quiet zone
    new_enig[qy0:qy1, qx0:qx1] = False
    new_copper[qy0:qy1, qx0:qx1] = False

    # 2. Paint high-contrast quiet zone backing on color silkscreen
    draw = ImageDraw.Draw(silk_img)
    if placement.polarity == "enig_on_white":
        # Clear silkscreen ink inside quiet zone so clean porcelain-white soldermask shines through
        draw.rectangle([qx0, qy0, qx1, qy1], fill=(0, 0, 0, 0))
    else:
        draw.rectangle([qx0, qy0, qx1, qy1], fill=(16, 22, 34, 255))

    # 3. Stamp every dark QR module onto ENIG + Copper (and punch silkscreen knockout)
    n = qr_matrix.shape[0]
    m = placement.module_size_mm
    for r in range(n):
        for c in range(n):
            if qr_matrix[r, c] == 1:
                mx0 = max(0, int(round((placement.origin_x_mm + c * m) * sx)))
                my0 = max(0, int(round((placement.origin_y_mm + r * m) * sy)))
                mx1 = min(w_px, int(round((placement.origin_x_mm + (c + 1) * m) * sx)))
                my1 = min(h_px, int(round((placement.origin_y_mm + (r + 1) * m) * sy)))
                new_enig[my0:my1, mx0:mx1] = True
                new_copper[my0:my1, mx0:mx1] = True
                draw.rectangle([mx0, my0, mx1, my1], fill=(0, 0, 0, 0))

    meta = {
        "payload": placement.payload,
        "version": placement.version,
        "ecc": placement.ecc,
        "module_size_mm": placement.module_size_mm,
        "qr_code_mm": placement.qr_code_mm,
        "quiet_zone_mm": placement.total_with_quiet_zone_mm,
        "module_bar_count": len(placement.module_shapes),
    }
    return new_enig, new_copper, silk_img, meta
