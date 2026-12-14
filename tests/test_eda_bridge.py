"""Unit tests for the EasyEDA Pro CLI bridge (`lceda-pro`)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from coppermuse.eda import EasyEDACliBridge


class TestEasyEDACliBridge(unittest.TestCase):
    def _create_fake_binary(self, tmp_dir: str) -> Path:
        fake_bin = Path(tmp_dir) / "lceda-pro.exe"
        fake_bin.write_text("stub", encoding="utf-8")
        return fake_bin

    def test_doctor_reports_missing_binary_with_hint(self) -> None:
        bridge = EasyEDACliBridge(cli_bin="nonexistent-lceda-pro-binary-xyz")
        # Override resolve_binary to simulate an environment without local client installed
        bridge.resolve_binary = lambda: None  # type: ignore[method-assign]
        res = bridge.doctor()
        self.assertFalse(res.installed)
        self.assertFalse(res.connected)
        self.assertIn("V4.1.70", res.install_hint)

    def test_doctor_connected_and_disconnected_states(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_bin = self._create_fake_binary(tmp)

            bridge_ok = EasyEDACliBridge(
                cli_bin=str(fake_bin),
                runner=lambda cmd, timeout: (
                    0,
                    json.dumps(
                        {
                            "ok": True,
                            "value": {
                                "endpoint": "JLCEDAProTest",
                                "connected": True,
                                "bridgeVersion": "4.1.128.eafc08c8",
                                "versionMatch": True,
                                "resultChannel": True,
                            },
                        }
                    )
                    if cmd[1] == "doctor"
                    else json.dumps({"ok": True, "value": {"mode": "ONLINE"}}),
                    "",
                ),
            )
            doc_ok = bridge_ok.doctor()
            self.assertTrue(doc_ok.installed)
            self.assertTrue(doc_ok.connected)
            self.assertEqual(doc_ok.version, "4.1.128.eafc08c8")
            self.assertEqual(doc_ok.run_mode, "ONLINE")
            self.assertTrue(doc_ok.mcp_supported)

            # Test official `format validate` wrapper
            bridge_val = EasyEDACliBridge(
                cli_bin=str(fake_bin),
                runner=lambda cmd, timeout: (
                    0,
                    json.dumps(
                        {
                            "ok": True,
                            "value": {
                                "ok": True,
                                "summary": {"error": 0, "warning": 0, "info": 1, "byCode": {}},
                                "problems": [],
                            },
                        }
                    ),
                    "",
                ),
            )
            fval = bridge_val.format_validate(Path(tmp) / "PCB1.epcb2")
            self.assertTrue(fval.ok)
            self.assertEqual(fval.error_count, 0)

            bridge_off = EasyEDACliBridge(
                cli_bin=str(fake_bin),
                runner=lambda cmd, timeout: (
                    1,
                    json.dumps({"connected": False, "version": "4.1.72"}),
                    "",
                ),
            )
            doc_off = bridge_off.doctor()
            self.assertTrue(doc_off.installed)
            self.assertFalse(doc_off.connected)
            self.assertIn("桌面客户端", doc_off.install_hint)

    def test_session_open_list_invoke_drc_and_mcp_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_bin = self._create_fake_binary(tmp)
            commands: list[list[str]] = []

            def fake_runner(cmd: list[str], timeout: float) -> tuple[int, str, str]:
                commands.append(cmd)
                sub = cmd[1]
                if sub == "open":
                    return 0, json.dumps({"sessionId": "sess-42", "origin": "cli", "title": "PCB1"}), ""
                if sub == "session" and cmd[2] == "list":
                    return 0, json.dumps({"sessions": [{"sessionId": "sess-42", "origin": "cli"}]}), ""
                if sub == "invoke":
                    return 0, json.dumps({"ok": True, "result": {"passed": True}}), ""
                if sub == "session" and cmd[2] == "close":
                    return 0, json.dumps({"closed": True}), ""
                return 1, "", "unknown command"

            bridge = EasyEDACliBridge(cli_bin=str(fake_bin), runner=fake_runner)

            sess = bridge.open_project(Path(tmp) / "demo.eprj3", headless=True)
            self.assertEqual(sess.session_id, "sess-42")
            self.assertIn("--headless", commands[0])

            sessions = bridge.session_list()
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0].session_id, "sess-42")

            drc = bridge.run_drc("sess-42", strict=True)
            self.assertTrue(drc.ok)
            self.assertEqual(drc.result, {"passed": True})
            self.assertIn("--args", commands[2])

            closed = bridge.close_session("sess-42")
            self.assertEqual(closed.returncode, 0)

            self.assertEqual(bridge.mcp_command("stdio"), [str(fake_bin), "--mcp", "stdio"])


if __name__ == "__main__":
    unittest.main()
