"""End-to-end CLI tests for `coppermuse doctor` and `coppermuse eprj3` commands."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from coppermuse.cli import main


class TestCopperMuseCli(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(argv)
        return code, buf.getvalue()

    def test_doctor_json_reports_all_four_providers_and_eda_section(self) -> None:
        code, output = self._run_cli(["doctor", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(output)
        provider_names = [p["provider"] for p in data["llm_providers"]]
        self.assertEqual(provider_names, ["gemini", "deepseek", "openai", "grok"])
        self.assertIn("eda_cli", data)
        self.assertIn("mcp_stdio_command", data["eda_cli"])

    def test_eprj3_init_and_inspect_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj_dir = Path(tmp) / "DemoCard.eprj3"
            code_init, out_init = self._run_cli(
                ["eprj3", "init", str(proj_dir), "--name", "DemoCard", "--json"]
            )
            self.assertEqual(code_init, 0)
            init_data = json.loads(out_init)
            self.assertEqual(init_data["name"], "DemoCard")

            code_insp, out_insp = self._run_cli(["eprj3", "inspect", str(proj_dir), "--json"])
            self.assertEqual(code_insp, 0)
            insp_data = json.loads(out_insp)
            self.assertEqual(insp_data["pcbs"][0]["counts_by_type"]["LINE"], 4)


if __name__ == "__main__":
    unittest.main()
