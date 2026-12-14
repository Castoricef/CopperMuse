"""Unit & integration tests for NFC inductive glow and 24K ENIG QR functional templates."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from coppermuse.cli import main as cli_main
from coppermuse.eda import Eprj3Project, apply_enig_qr_to_card, build_art_eprj3_project
from coppermuse.templates import (
    ENIGQRConfig,
    NFCGlowConfig,
    encode_qr_matrix,
    estimate_spiral_inductance_uh,
    generate_enig_qr_placement,
    synthesize_nfc_glow_circuit,
    verify_nfc_circuit_erc,
)
from coppermuse.templates.enig_qr import (
    _ALIGNMENT_CENTERS,
    _GF_EXP,
    _VERSION_ECC_TABLE,
    _compute_format_bits,
    _gf_mul,
    _mask_condition,
)
from coppermuse.vision import LayerSeparationConfig, separate_card_layers


def _segments_strictly_cross(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> bool:
    """Return True if two axis-aligned non-adjacent segments intersect or overlap."""
    ax_min, ax_max = sorted((a1[0], a2[0]))
    ay_min, ay_max = sorted((a1[1], a2[1]))
    bx_min, bx_max = sorted((b1[0], b2[0]))
    by_min, by_max = sorted((b1[1], b2[1]))
    eps = 1e-6
    return (ax_min <= bx_max + eps and bx_min <= ax_max + eps) and (
        ay_min <= by_max + eps and by_min <= ay_max + eps
    )


def _decode_byte_mode_qr(mat: np.ndarray, version: int, ecc: str) -> str:
    """Independent ISO/IEC 18004 decoder verifying format info, RS syndromes == 0, and exact payload."""
    size = mat.shape[0]
    assert size == 17 + 4 * version

    # 1. Read format info from both copies and confirm identical
    coords_1 = [
        (8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8),
        (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8),
    ]
    coords_2 = [
        (size - 1, 8), (size - 2, 8), (size - 3, 8), (size - 4, 8),
        (size - 5, 8), (size - 6, 8), (size - 7, 8),
        (8, size - 8), (8, size - 7), (8, size - 6), (8, size - 5),
        (8, size - 4), (8, size - 3), (8, size - 2), (8, size - 1),
    ]
    fmt1 = 0
    fmt2 = 0
    for r, c in coords_1:
        fmt1 = (fmt1 << 1) | int(mat[r, c])
    for r, c in coords_2:
        fmt2 = (fmt2 << 1) | int(mat[r, c])
    assert fmt1 == fmt2, f"Format info copies mismatch: {fmt1:#06x} vs {fmt2:#06x}"

    unmasked_fmt = fmt1 ^ 0x5412
    mask_id = (unmasked_fmt >> 10) & 0b111

    # 2. Rebuild function pattern mask
    reserved = np.zeros((size, size), dtype=bool)
    for top, left in ((0, 0), (0, size - 7), (size - 7, 0)):
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = top + dr, left + dc
                if 0 <= r < size and 0 <= c < size:
                    reserved[r, c] = True
    reserved[6, :] = True
    reserved[:, 6] = True
    for cy in _ALIGNMENT_CENTERS[version]:
        for cx in _ALIGNMENT_CENTERS[version]:
            if not reserved[cy, cx]:
                reserved[cy - 2 : cy + 3, cx - 2 : cx + 3] = True
    reserved[4 * version + 9, 8] = True
    for r, c in (*coords_1, *coords_2):
        reserved[r, c] = True

    # 3. Unmask & read zig-zag bit stream
    bits: list[int] = []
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
                    b = int(mat[row, c]) ^ (1 if _mask_condition(mask_id, row, c) else 0)
                    bits.append(b)
        upward = not upward
        col -= 2

    total_data_cw, ec_cw_per_block, g1_blocks, g1_dcw, g2_blocks, g2_dcw = _VERSION_ECC_TABLE[(version, ecc)]  # type: ignore[index]
    num_blocks = g1_blocks + g2_blocks
    total_cw = total_data_cw + num_blocks * ec_cw_per_block
    codewords = [int("".join(str(b) for b in bits[i * 8 : (i + 1) * 8]), 2) for i in range(total_cw)]

    # 4. De-interleave blocks & verify Reed-Solomon syndromes == 0 for every block
    block_sizes = [g1_dcw] * g1_blocks + [g2_dcw] * g2_blocks
    data_blocks: list[list[int]] = [[] for _ in range(num_blocks)]
    idx = 0
    for i in range(max(block_sizes)):
        for b_idx, b_len in enumerate(block_sizes):
            if i < b_len:
                data_blocks[b_idx].append(codewords[idx])
                idx += 1
    ec_blocks: list[list[int]] = [[] for _ in range(num_blocks)]
    for _ in range(ec_cw_per_block):
        for b_idx in range(num_blocks):
            ec_blocks[b_idx].append(codewords[idx])
            idx += 1

    for d_blk, e_blk in zip(data_blocks, ec_blocks):
        full_blk = d_blk + e_blk
        for j in range(ec_cw_per_block):
            root = _GF_EXP[j]
            syndrome = 0
            for coeff in full_blk:
                syndrome = _gf_mul(syndrome, root) ^ coeff
            assert syndrome == 0, f"RS syndrome non-zero ({syndrome}) at root {j}"

    # 5. Parse Byte-Mode payload
    flat_data_bits: list[int] = []
    for d_blk in data_blocks:
        for cw in d_blk:
            for s in range(7, -1, -1):
                flat_data_bits.append((cw >> s) & 1)

    mode = int("".join(str(b) for b in flat_data_bits[0:4]), 2)
    assert mode == 0b0100, f"Expected Byte mode 0100, got {mode:#06b}"
    length = int("".join(str(b) for b in flat_data_bits[4:12]), 2)
    raw = bytes(
        int("".join(str(b) for b in flat_data_bits[12 + i * 8 : 20 + i * 8]), 2)
        for i in range(length)
    )
    return raw.decode("utf-8")


class TestNFCGlowTemplate(unittest.TestCase):
    def test_wheelers_inductance_and_resonance_target(self) -> None:
        phys = estimate_spiral_inductance_uh(
            outer_width_mm=42.0,
            outer_height_mm=28.0,
            turns=6,
            trace_width_mm=0.35,
            trace_gap_mm=0.35,
        )
        self.assertGreater(phys.inductance_uh, 1.5)
        self.assertLess(phys.inductance_uh, 5.5)
        self.assertTrue(phys.within_nfc_band, msg=f"Resonance {phys.estimated_resonant_mhz} MHz out of band")

    def test_spiral_coil_has_zero_self_intersections_and_valid_st25dv_pinout(self) -> None:
        circuit = synthesize_nfc_glow_circuit(NFCGlowConfig())
        self.assertTrue(circuit.erc_report.passed, msg=str(circuit.erc_report.findings))

        # Verify zero self-intersections among non-adjacent planar spiral coil segments
        coil_segs = [t for t in circuit.tracks if t.role == "coil"]
        self.assertGreaterEqual(len(coil_segs), 20)
        for i in range(len(coil_segs)):
            for j in range(i + 2, len(coil_segs)):
                s1, s2 = coil_segs[i], coil_segs[j]
                self.assertFalse(
                    _segments_strictly_cross(
                        (s1.x1_mm, s1.y1_mm),
                        (s1.x2_mm, s1.y2_mm),
                        (s2.x1_mm, s2.y1_mm),
                        (s2.x2_mm, s2.y2_mm),
                    ),
                    msg=f"Spiral self-intersection between seg {i} ({s1}) and seg {j} ({s2})",
                )

        # Verify ST25DV04KC verified 0-deg normal pinout
        u1 = next(c for c in circuit.components if c.designator == "U1")
        self.assertEqual(u1.lcsc, "C5221752")
        self.assertEqual(u1.rotation_deg, 0.0)
        self.assertEqual(u1.pins["2"], "NFC_LA")
        self.assertEqual(u1.pins["3"], "NFC_LB")

        # Negative test: rotating U1 by 180 deg must be rejected by ERC!
        bad_comps = [
            c.model_copy(update={"rotation_deg": 180.0}) if c.designator == "U1" else c
            for c in circuit.components
        ]
        bad_erc = verify_nfc_circuit_erc(bad_comps, circuit.tracks, circuit.vias, circuit.coil_physics)
        self.assertFalse(bad_erc.passed)
        self.assertIn("NFC_IC_ROTATION_MISMATCH", {f.code for f in bad_erc.findings})

    def test_nfc_badge_eprj3_enforces_zero_copper_in_keepout_and_exports_bom_cpl(self) -> None:
        # Artwork intentionally painted SOLID GOLD across the entire board to stress-test keepout!
        gold_front = Image.new("RGB", (428, 270), (255, 224, 96))
        white_back = Image.new("RGB", (428, 270), (246, 245, 240))

        circuit = synthesize_nfc_glow_circuit(NFCGlowConfig(coil_center_y_mm=22.5, coil_height_mm=28.0))
        cfg = LayerSeparationConfig(dpi=150, gold_threshold=0.60, add_gold_border=True)
        back_cfg = cfg.model_copy(update={"gold_strategy": "none", "add_gold_border": False})
        separated = separate_card_layers(
            gold_front,
            back_image=white_back,
            config=cfg,
            back_config=back_cfg,
            keepouts=[circuit.keepout_zone],
        )

        self.assertTrue(separated.dfm_report.passed, msg=str(separated.dfm_report.violations))
        self.assertEqual(separated.top.dfm_report.metrics["keepout_copper_pct"]["nfc_antenna_keepout"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            proj_dir = Path(tmp) / "Badge.eprj3"
            artifacts = build_art_eprj3_project(
                separated,
                output_dir=proj_dir,
                project_name="Badge",
                nfc_circuit=circuit,
            )
            self.assertTrue(artifacts.dfm_passed)
            self.assertTrue(artifacts.erc_passed)
            assert artifacts.bom_file and artifacts.cpl_file
            self.assertTrue(Path(artifacts.bom_file).is_file())
            self.assertTrue(Path(artifacts.cpl_file).is_file())

            reloaded = Eprj3Project.load(proj_dir)
            pcb = reloaded.get_pcb("PCB1")
            self.assertEqual(len(pcb.query("REGION")), 1)
            self.assertEqual(len(pcb.query("VIA")), 2)
            self.assertEqual(len(pcb.query("PAD")), 18)
            self.assertGreaterEqual(len(pcb.query("LINE")), 40)
            netlist = json.loads((proj_dir / "sch" / "netlist.json").read_text(encoding="utf-8"))
            self.assertEqual(len(netlist["components"]), 6)
            self.assertEqual(len(netlist["nets"]), 5)


class TestENIGQRTemplate(unittest.TestCase):
    def test_iso18004_format_vectors_and_roundtrip_decode(self) -> None:
        # Exact ISO/IEC 18004 Table C.1 verification
        self.assertEqual(_compute_format_bits("M", 0), 0x5412)
        self.assertEqual(_compute_format_bits("L", 0), 0x77C4)

        for payload, ecc in (
            ("COPPERMUSE", "M"),
            ("https://oshwhub.com/coppermuse", "M"),
            ("https://github.com/coppermuse", "Q"),
            ("CopperMuse-PCB-2026-MultiBlock-Payload-Verification-URL!", "M"),
        ):
            mat, version, _ = encode_qr_matrix(payload, ecc=ecc)  # type: ignore[arg-type]
            # Verify dark module per ISO/IEC 18004 Section 7.9
            self.assertEqual(int(mat[4 * version + 9, 8]), 1)
            # Full independent RS syndrome + byte-mode decode round-trip!
            decoded = _decode_byte_mode_qr(mat, version, ecc)
            self.assertEqual(decoded, payload)

    def test_shaped_qr_card_and_cli_commands(self) -> None:
        # Create an RGBA circle silhouette artwork
        art = Image.new("RGBA", (360, 360), (0, 0, 0, 0))
        ImageDraw.Draw(art).ellipse([20, 20, 340, 340], fill=(24, 48, 86, 255))

        with tempfile.TemporaryDirectory() as tmp:
            front_p = Path(tmp) / "front.png"
            back_p = Path(tmp) / "back.png"
            out_qr = Path(tmp) / "ShapedQR.eprj3"
            out_nfc = Path(tmp) / "CliNFC.eprj3"
            art.save(front_p)
            art.save(back_p)

            buf = io.StringIO()
            with redirect_stdout(buf):
                code_qr = cli_main(
                    [
                        "build-qr-card",
                        "--front",
                        str(front_p),
                        "--back",
                        str(back_p),
                        "--url",
                        "https://oshwhub.com/coppermuse",
                        "--out",
                        str(out_qr),
                        "--name",
                        "ShapedQR",
                        "--dpi",
                        "200",
                        "--json",
                    ]
                )
            self.assertEqual(code_qr, 0, msg=buf.getvalue())
            qr_res = json.loads(buf.getvalue())
            self.assertTrue(qr_res["artifacts"]["dfm_passed"])
            self.assertTrue(qr_res["qr_placement"]["scannable_dfm_ok"])

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                code_nfc = cli_main(
                    [
                        "build-nfc",
                        "--front",
                        str(front_p),
                        "--back",
                        str(back_p),
                        "--out",
                        str(out_nfc),
                        "--name",
                        "CliNFC",
                        "--dpi",
                        "200",
                        "--json",
                    ]
                )
            self.assertEqual(code_nfc, 0, msg=buf2.getvalue())
            nfc_res = json.loads(buf2.getvalue())
            self.assertTrue(nfc_res["artifacts"]["dfm_passed"])
            self.assertTrue(nfc_res["artifacts"]["erc_passed"])


if __name__ == "__main__":
    unittest.main()
