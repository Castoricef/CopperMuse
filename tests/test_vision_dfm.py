"""Unit & integration tests for vision layer separation, vectorization, DFM rules, and `.eprj3` art builder."""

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
from coppermuse.eda import Eprj3Project, build_art_eprj3_project
from coppermuse.vision import (
    JLCPCBProcessRules,
    KeepoutZone,
    LayerSeparationConfig,
    SideLayerMasks,
    check_side_dfm,
    extract_shaped_outline,
    generate_rounded_rect_outline,
    mask_to_shapes_mm,
    polygon_area,
    separate_card_layers,
)


def _make_synthetic_card_art(w: int = 428, h: int = 270) -> Image.Image:
    """Create a clean test artwork with deep blue background and bold golden shapes."""
    img = Image.new("RGB", (w, h), (24, 42, 88))
    draw = ImageDraw.Draw(img)
    # Bold golden sun circle and bar (wide enough to survive DFM opening cleanly)
    draw.ellipse([154, 75, 274, 195], fill=(255, 224, 96))
    draw.ellipse([184, 105, 244, 165], fill=(24, 42, 88))  # Hollow ring!
    draw.rectangle([60, 115, 120, 155], fill=(255, 215, 85))
    draw.rectangle([308, 115, 368, 155], fill=(255, 215, 85))
    return img


class TestVectorizerAndDFM(unittest.TestCase):
    def test_rounded_rect_and_shaped_outline_extraction(self) -> None:
        rect = generate_rounded_rect_outline(85.6, 54.0, corner_radius_mm=3.0)
        area = polygon_area(rect)
        # 85.6 * 54.0 = 4622.4 minus four rounded corners (~7.7 mm^2)
        self.assertGreater(area, 4600.0)
        self.assertLess(area, 4622.4)

        # Shaped silhouette (circle badge)
        yy, xx = np.mgrid[0:200, 0:200]
        circle = ((xx - 100) ** 2 + (yy - 100) ** 2) <= 75**2
        shaped = extract_shaped_outline(circle, board_width_mm=50.0, board_height_mm=50.0)
        self.assertGreaterEqual(len(shaped), 8)
        # Circle radius = 75/200 * 50 = 18.75mm -> area ~1104 mm^2
        shaped_area = polygon_area(shaped)
        self.assertGreater(shaped_area, 950.0)
        self.assertLess(shaped_area, 1250.0)

    def test_hollow_enig_frame_preserves_interior_hole(self) -> None:
        mask = np.zeros((200, 300), dtype=bool)
        mask[30:170, 40:260] = True
        mask[60:140, 80:220] = False  # Interior cutout hole

        shapes = mask_to_shapes_mm(
            mask,
            board_width_mm=60.0,
            board_height_mm=40.0,
            simplify_mm=0.05,
            min_area_mm2=1.0,
        )
        self.assertEqual(len(shapes), 1)
        self.assertEqual(len(shapes[0].holes), 1)
        # Exterior = 44x28 = 1232 mm^2, hole = 28x16 = 448 mm^2 -> net = 784 mm^2
        self.assertAlmostEqual(shapes[0].net_area_mm2, 784.0, delta=12.0)

    def test_dfm_catches_injected_manufacturing_violations(self) -> None:
        # 10 px/mm grid -> 50mm x 40mm
        board = np.ones((400, 500), dtype=bool)
        meta = SideLayerMasks(
            side="top",
            board_width_mm=50.0,
            board_height_mm=40.0,
            dpi=254.0,
            soldermask_color="green",  # Violation #1: color silk requires white soldermask
            surface_finish="ENIG",
            color_silkscreen=True,
        )

        enig = np.zeros_like(board)
        copper = np.zeros_like(board)
        silk = np.zeros_like(board)

        # Violation #2: Edge clearance violation (1px from top edge = 0.1mm < 0.35mm)
        enig[1:20, 100:140] = True
        copper[1:20, 100:140] = True

        # Violation #3: ENIG without underlying copper
        enig[100:130, 100:130] = True

        # Violation #4: Sub-spec thin ENIG feature (1px = 0.1mm < 0.25mm)
        enig[200:201, 200:260] = True
        copper[200:201, 200:260] = True

        # Violation #5: Narrow soldermask bridge (1px = 0.1mm gap between two thick islands)
        enig[250:300, 100:140] = True
        copper[250:300, 100:140] = True
        enig[250:300, 141:180] = True
        copper[250:300, 141:180] = True

        # Violation #6: Color silkscreen overlapping exposed ENIG
        silk[250:300, 100:180] = True

        # Violation #7: Copper invading NFC keepout zone
        keepout = KeepoutZone(name="nfc_coil", x_mm=10.0, y_mm=25.0, width_mm=10.0, height_mm=6.0)

        report = check_side_dfm(
            meta=meta,
            board_mask=board,
            enig_mask=enig,
            copper_mask=copper,
            silk_alpha_mask=silk,
            rules=JLCPCBProcessRules.color_silk_enig_default(),
            keepouts=[keepout],
        )

        codes = {v.code for v in report.violations}
        self.assertFalse(report.passed)
        self.assertIn("COLOR_SILK_REQUIRES_WHITE_MASK", codes)
        self.assertIn("EDGE_CLEARANCE_VIOLATION", codes)
        self.assertIn("ENIG_WITHOUT_COPPER", codes)
        self.assertIn("ENIG_FEATURE_TOO_THIN", codes)
        self.assertIn("SOLDERMASK_BRIDGE_TOO_NARROW", codes)
        self.assertIn("SILK_OVER_ENIG_OVERLAP", codes)
        self.assertIn("COPPER_IN_KEEPOUT", codes)
        self.assertGreater(report.metrics["keepout_copper_pct"]["nfc_coil"], 0.0)


class TestEndToEndCardSeparationAndBuilder(unittest.TestCase):
    def test_double_sided_separation_respects_keepout_and_writes_eprj3(self) -> None:
        front = _make_synthetic_card_art()
        back = _make_synthetic_card_art()
        keepout = KeepoutZone(
            name="nfc_window",
            x_mm=30.0,
            y_mm=15.0,
            width_mm=25.0,
            height_mm=24.0,
            side="both",
        )
        cfg = LayerSeparationConfig(
            board_width_mm=85.6,
            board_height_mm=54.0,
            dpi=200,
            gold_strategy="luminance_warmth",
            gold_threshold=0.70,
            add_gold_border=True,
        )

        separated = separate_card_layers(front, back_image=back, config=cfg, keepouts=[keepout])
        self.assertTrue(separated.dfm_report.passed, msg=str(separated.dfm_report.violations))
        self.assertEqual(separated.top.dfm_report.metrics["keepout_copper_pct"]["nfc_window"], 0.0)
        assert separated.bottom is not None
        self.assertEqual(separated.bottom.dfm_report.metrics["keepout_copper_pct"]["nfc_window"], 0.0)
        self.assertEqual(separated.top.dfm_report.metrics["silk_enig_overlap_pct"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            proj_dir = Path(tmp) / "TestCard.eprj3"
            artifacts = build_art_eprj3_project(
                separated,
                output_dir=proj_dir,
                project_name="TestCard",
            )
            self.assertTrue(artifacts.dfm_passed)
            self.assertTrue(Path(artifacts.top_assets["preview"]).is_file())
            self.assertTrue(Path(artifacts.top_assets["inspection_sheet"]).is_file())
            self.assertTrue(Path(artifacts.bottom_assets["preview"]).is_file())

            reloaded = Eprj3Project.load(proj_dir)
            pcb = reloaded.get_pcb("PCB1")
            objs = pcb.query("OBJ")
            fills = pcb.query("FILL")
            self.assertEqual(len(objs), 2)  # Top + Bottom color silkscreen OBJ
            self.assertGreater(len(fills), 0)
            # Every ENIG shape is written as an exact (Copper, SolderMask) FILL pair
            self.assertEqual(len(fills) % 2, 0)

    def test_cli_build_card_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            front_path = Path(tmp) / "front.png"
            out_dir = Path(tmp) / "CliCard.eprj3"
            _make_synthetic_card_art().save(front_path)

            buf = io.StringIO()
            with redirect_stdout(buf):
                code = cli_main(
                    [
                        "build-card",
                        "--front",
                        str(front_path),
                        "--out",
                        str(out_dir),
                        "--name",
                        "CliCard",
                        "--dpi",
                        "200",
                        "--json",
                    ]
                )
            self.assertEqual(code, 0)
            result = json.loads(buf.getvalue())
            self.assertTrue(result["artifacts"]["dfm_passed"])
            self.assertTrue((out_dir / "dfm_report.json").is_file())


if __name__ == "__main__":
    unittest.main()
