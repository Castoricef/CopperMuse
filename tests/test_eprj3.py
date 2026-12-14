"""Unit tests for EasyEDA Pro `.eprj3` folder projects and V3 log documents."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from coppermuse.eda import Eprj3Project, LogDocument, LogRecord, mil_to_mm, mm_to_mil


class TestEprj3LogFormat(unittest.TestCase):
    def test_unit_conversion_roundtrip(self) -> None:
        mil = mm_to_mil(85.6)
        self.assertAlmostEqual(mil_to_mm(mil), 85.6, places=2)

    def test_log_record_parse_and_serialize(self) -> None:
        line_with_pipe = '{"type":"META","ticket":5,"id":"META"}||{"title":"流萤末光"}|'
        rec = LogRecord.parse_line(line_with_pipe)
        self.assertEqual(rec.type, "META")
        self.assertEqual(rec.ticket, 5)
        self.assertEqual(rec.id, "META")
        self.assertEqual(rec.payload, {"title": "流萤末光"})
        self.assertEqual(rec.to_line(), line_with_pipe)

        # Also accept lines without a trailing pipe
        rec2 = LogRecord.parse_line('{"type":"LINE","ticket":9,"id":"abc123"}||{"layer":"TopLayer"}')
        self.assertEqual(rec2.id, "abc123")
        self.assertEqual(rec2.ticket, 9)

    def test_log_document_eventual_consistency_and_deletion(self) -> None:
        doc = LogDocument.create("PCB", title="TestBoard")
        r1 = doc.upsert("POLY", {"layer": "TopSolderMaskLayer", "points": [[0, 0], [10, 0], [10, 10]]}, record_id="gold_1")
        self.assertEqual(r1.ticket, 3)

        # Update the same ID -> ticket increments and overrides previous state
        r2 = doc.upsert("POLY", {"layer": "TopSolderMaskLayer", "points": [[0, 0], [20, 0], [20, 20]]}, record_id="gold_1")
        self.assertEqual(r2.ticket, 4)
        polys = doc.query("POLY")
        self.assertEqual(len(polys), 1)
        self.assertEqual(polys[0].payload["points"][1], [20, 0])

        # Add another entity then delete gold_1 via empty-string tombstone
        doc.upsert("IMAGE", {"layer": "TopColorSilkLayer", "file": "front.png"}, record_id="img_front")
        del_rec = doc.delete("POLY", "gold_1")
        self.assertTrue(del_rec.is_deleted)
        self.assertEqual(doc.query("POLY"), [])
        self.assertEqual(len(doc.query("IMAGE")), 1)

        # Compaction keeps DOCHEAD first and drops superseded/deleted log entries
        compacted = doc.compact()
        self.assertEqual(compacted.records[0].type, "DOCHEAD")
        self.assertEqual(len(compacted.records), 3)  # DOCHEAD, META, IMAGE

    def test_eprj3_project_create_modify_and_reload_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project_dir = Path(tmp) / "FireflyCard.eprj3"
            project = Eprj3Project.create(
                project_dir,
                name="FireflyCard",
                board_width_mm=85.6,
                board_height_mm=54.0,
                layers=2,
                soldermask_color="white",
                surface_finish="ENIG",
            )

            # Verify expected official JLCEDA Pro V4.1.128 directory layout
            self.assertTrue((project_dir / "project.json").is_file())
            self.assertTrue((project_dir / "FireflyCard.eprj3").is_file())
            self.assertTrue((project_dir / "pcb" / "PCB1.epcb2").is_file())
            self.assertTrue((project_dir / "sch" / "Schematic1" / "Schematic1.ecfg").is_file())
            self.assertTrue((project_dir / "sch" / "Schematic1" / "P1.esch2").is_file())

            # Mutate PCB by appending a true-color silkscreen image and an ENIG mask opening
            pcb = project.get_pcb("PCB1")
            pcb.upsert(
                "OBJ",
                {"layerId": 3, "fileName": "front.png", "width": 3370, "height": 2126},
                record_id="front_art",
            )
            pcb.upsert(
                "FILL",
                {"layerId": 5, "fillStyle": "SOLID"},
                record_id="gold_frame",
            )
            project.save()

            # Reload from disk and verify integrity
            reloaded = Eprj3Project.load(project_dir)
            summary = reloaded.summary()
            self.assertEqual(summary.name, "FireflyCard")
            self.assertEqual(len(summary.schematics), 1)
            self.assertEqual(len(summary.pcbs), 1)
            pcb_summary = summary.pcbs[0]
            self.assertEqual(pcb_summary.doc_type, "PCB")
            self.assertEqual(pcb_summary.counts_by_type["LINE"], 4)  # 4 board outline edges
            self.assertEqual(pcb_summary.counts_by_type["OBJ"], 1)
            self.assertEqual(pcb_summary.counts_by_type["FILL"], 1)
            self.assertIn("TopSilkLayer", pcb_summary.layers)
            self.assertIn("TopSolderMaskLayer", pcb_summary.layers)


if __name__ == "__main__":
    unittest.main()
