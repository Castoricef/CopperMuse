"""Bridge to EasyEDA Pro / JLCEDA Pro desktop client CLI (`lceda-pro` >= V4.1.70).

Verified live against JLCEDA Pro V4.1.128 (`lceda-pro.exe`), supporting the uniform
JSON envelope `{"ok": true, "value": ..., "logs": [...], "durationMs": ...}`,
official `format validate`, headless sessions with `--destroy true`, detailed DRC
(`eda.pcb_Drc.checkDetailed`), Gerber export with JLCPCB color silkscreen, and MCP mode.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

SubprocessRunner = Callable[[list[str], float], tuple[int, str, str]]

WINDOWS_CANDIDATE_PATHS = (
    Path(r"C:\Program Files\lceda-pro\lceda-pro.exe"),
    Path(r"D:\Program Files\lceda-pro\lceda-pro.exe"),
    Path(r"E:\Program Files\lceda-pro\lceda-pro.exe"),
    Path(r"C:\Program Files (x86)\lceda-pro\lceda-pro.exe"),
)

INSTALL_GUIDE_HINT = (
    "请安装嘉立创 EDA 专业版桌面客户端（>= V4.1.70，内置 lceda-pro CLI 与 --mcp stdio 服务），"
    "并在启动桌面客户端后重试，或在 .env 中设置 LCEDA_CLI_BIN 指向 lceda-pro.exe。"
)


class CommandResult(BaseModel):
    """Low-level CLI invocation result."""

    command: list[str]
    returncode: int
    stdout: str = ""
    stderr: str = ""
    parsed_json: Any = None


class DoctorResult(BaseModel):
    """Structured diagnostic report from `lceda-pro doctor`."""

    binary_path: str | None = None
    installed: bool = False
    connected: bool = False
    version: str | None = None
    endpoint: str | None = None
    run_mode: str | None = None
    mcp_supported: bool | None = None
    message: str = ""
    install_hint: str = ""
    raw_output: str = ""


class FormatValidateResult(BaseModel):
    """Official `.eprj3` / `.epcb2` / `.esch2` schema validation report from `lceda-pro format validate`."""

    ok: bool
    file_path: str
    error_count: int = 0
    warning_count: int = 0
    info_count: int = 0
    by_code: dict[str, int] = Field(default_factory=dict)
    problems: list[dict[str, Any]] = Field(default_factory=list)
    raw_output: str = ""


class SessionInfo(BaseModel):
    """Active EasyEDA Pro editor session metadata."""

    session_id: str
    origin: str = "unknown"
    project_path: str | None = None
    title: str | None = None
    headless: bool = False
    raw: dict[str, Any] = Field(default_factory=dict)


class InvokeResult(BaseModel):
    """Result from `lceda-pro invoke` JS API execution."""

    ok: bool
    session_id: str
    result: Any = None
    error: str | None = None
    raw_output: str = ""


class LiveEdaVerifyResult(BaseModel):
    """End-to-end live JLCEDA Pro verification (format validate + headless DRC + optional Gerber)."""

    project_dir: str
    eprj3_file: str | None = None
    format_valid: bool = False
    format_errors: int = 0
    drc_ran: bool = False
    drc_passed: bool | None = None
    drc_violation_count: int = 0
    drc_state: str | None = None
    gerber_exported: bool = False
    gerber_path: str | None = None
    gerber_size_bytes: int = 0
    error: str | None = None


def _default_subprocess_runner(command: list[str], timeout_sec: float) -> tuple[int, str, str]:
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
        check=False,
    )
    return completed.returncode, completed.stdout, completed.stderr


def _try_parse_json(text: str) -> Any:
    cleaned = text.strip()
    if not cleaned:
        return None
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = cleaned.find(open_ch)
        end = cleaned.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                continue
    return None


def _unwrap_envelope(parsed: Any) -> tuple[bool | None, Any, str | None]:
    """Unwrap official JLCEDA Pro CLI `{"ok": bool, "value": ..., "error": ...}` envelope."""
    if isinstance(parsed, dict) and "ok" in parsed and (
        "value" in parsed or "error" in parsed or "result" in parsed
    ):
        ok_flag = bool(parsed["ok"])
        if not ok_flag:
            err = parsed.get("error")
            if isinstance(err, dict):
                err_msg = str(err.get("message") or err.get("code") or err)
            else:
                err_msg = str(err or parsed.get("message") or "CLI command returned ok=false")
            return False, parsed.get("value", parsed.get("result")), err_msg
        payload = parsed["value"] if "value" in parsed else parsed.get("result")
        return True, payload, None
    return None, parsed, None


class EasyEDACliBridge:
    """Typed Python wrapper around EasyEDA Pro's official CLI and MCP entrypoint."""

    def __init__(
        self,
        cli_bin: str = "lceda-pro",
        *,
        timeout_ms: int = 60_000,
        runner: SubprocessRunner | None = None,
    ) -> None:
        self.configured_bin = cli_bin.strip() or "lceda-pro"
        self.timeout_ms = max(1000, int(timeout_ms))
        self._runner: SubprocessRunner = runner or _default_subprocess_runner

    def resolve_binary(self) -> str | None:
        """Locate the `lceda-pro` executable via config, PATH, or standard install folders."""
        configured = Path(self.configured_bin)
        if configured.is_file():
            return str(configured)

        for candidate_name in (self.configured_bin, "lceda-pro", "easyeda-pro"):
            found = shutil.which(candidate_name)
            if found:
                return found

        local_app_data = os.environ.get("LOCALAPPDATA")
        extra_candidates: list[Path] = list(WINDOWS_CANDIDATE_PATHS)
        if local_app_data:
            base = Path(local_app_data)
            extra_candidates.extend(
                [
                    base / "Programs" / "lceda-pro" / "lceda-pro.exe",
                    base / "lceda-pro" / "lceda-pro.exe",
                ]
            )

        for path in extra_candidates:
            if path.is_file():
                return str(path)
        return None

    def _run(self, args: list[str], *, timeout_ms: int | None = None) -> CommandResult:
        binary = self.resolve_binary()
        if not binary:
            raise FileNotFoundError(
                f"EasyEDA Pro CLI '{self.configured_bin}' not found. {INSTALL_GUIDE_HINT}"
            )
        command = [binary, *args]
        timeout_sec = (timeout_ms or self.timeout_ms) / 1000.0
        code, stdout, stderr = self._runner(command, timeout_sec)
        parsed = _try_parse_json(stdout) if stdout.strip() else _try_parse_json(stderr)
        return CommandResult(
            command=command,
            returncode=code,
            stdout=stdout,
            stderr=stderr,
            parsed_json=parsed,
        )

    def mode_query(self) -> str | None:
        """Query current client run mode (`ONLINE`, `HALF_OFFLINE`, or `OFFLINE`)."""
        try:
            res = self._run(["mode", "query"], timeout_ms=10_000)
        except Exception:  # noqa: BLE001
            return None
        _, val, _ = _unwrap_envelope(res.parsed_json)
        if isinstance(val, dict) and val.get("mode"):
            return str(val["mode"])
        return None

    def doctor(self) -> DoctorResult:
        """Run `lceda-pro doctor` and normalize connection/version diagnostics."""
        binary = self.resolve_binary()
        if not binary:
            return DoctorResult(
                binary_path=None,
                installed=False,
                connected=False,
                message=f"未检测到 `{self.configured_bin}` 可执行文件。",
                install_hint=INSTALL_GUIDE_HINT,
            )

        try:
            res = self._run(["doctor"], timeout_ms=min(self.timeout_ms, 15_000))
        except Exception as exc:  # noqa: BLE001
            return DoctorResult(
                binary_path=binary,
                installed=True,
                connected=False,
                message=f"执行 `lceda-pro doctor` 异常: {exc}",
                install_hint=INSTALL_GUIDE_HINT,
            )

        raw = (res.stdout or res.stderr).strip()
        env_ok, unwrapped, _ = _unwrap_envelope(res.parsed_json)
        data = unwrapped if isinstance(unwrapped, dict) else {}

        connected = bool(
            data.get("connected")
            or data.get("bridgeConnected")
            or (
                env_ok is not False
                and res.returncode == 0
                and "connected" in raw.lower()
                and '"connected":false' not in raw.lower().replace(" ", "")
                and "false" not in raw.lower()
            )
        )
        version = (
            data.get("bridgeVersion")
            or data.get("version")
            or data.get("clientVersion")
            or data.get("cliVersion")
        )
        endpoint = data.get("endpoint")
        mcp_supported = data.get("mcpSupported")
        if mcp_supported is None:
            if "MCP_NOT_SUPPORTED" in raw:
                mcp_supported = False
            elif data.get("versionMatch") is True or data.get("resultChannel") is True:
                mcp_supported = True

        run_mode = self.mode_query() if connected else None

        if connected:
            msg = "EasyEDA Pro CLI 已连通本地编辑器桥接服务。"
            hint = ""
        else:
            msg = "已找到 CLI 程序，但尚未连接到运行中的 EasyEDA Pro 桌面客户端。"
            hint = "请先启动嘉立创 EDA 专业版桌面客户端（>= V4.1.70）并开启本地桥接后再运行 doctor。"

        return DoctorResult(
            binary_path=binary,
            installed=True,
            connected=connected,
            version=str(version) if version is not None else None,
            endpoint=str(endpoint) if endpoint is not None else None,
            run_mode=run_mode,
            mcp_supported=bool(mcp_supported) if mcp_supported is not None else None,
            message=msg,
            install_hint=hint,
            raw_output=raw,
        )

    def format_validate(
        self,
        file_path: str | Path,
        *,
        lenient: bool = False,
        max_problems: int = 50,
    ) -> FormatValidateResult:
        """Run official `lceda-pro format validate` on an `.epcb2`, `.esch2`, or `.eprj3` file."""
        posix_path = Path(file_path).resolve().as_posix()
        args = ["format", "validate", "--file", posix_path, "--max-problems", str(max_problems)]
        if lenient:
            args.extend(["--lenient", "true"])

        res = self._run(args, timeout_ms=min(self.timeout_ms, 30_000))
        raw = (res.stdout or res.stderr).strip()
        env_ok, unwrapped, err_msg = _unwrap_envelope(res.parsed_json)

        if env_ok is False or not isinstance(unwrapped, dict):
            return FormatValidateResult(
                ok=False,
                file_path=posix_path,
                error_count=1,
                problems=[{"severity": "error", "message": err_msg or raw or "format validate failed"}],
                raw_output=raw,
            )

        summary = unwrapped.get("summary") if isinstance(unwrapped.get("summary"), dict) else {}
        return FormatValidateResult(
            ok=bool(unwrapped.get("ok", False)),
            file_path=posix_path,
            error_count=int(summary.get("error", 0)),
            warning_count=int(summary.get("warning", 0)),
            info_count=int(summary.get("info", 0)),
            by_code=dict(summary.get("byCode") or {}),
            problems=list(unwrapped.get("problems") or []),
            raw_output=raw,
        )

    def open_project(
        self,
        path: str | Path | None = None,
        *,
        headless: bool = False,
    ) -> SessionInfo:
        """Open a project file/folder or launch a bare editor session via `lceda-pro open`."""
        args = ["open"]
        if path is not None:
            args.extend(["--path", Path(path).resolve().as_posix()])
        if headless:
            args.extend(["--headless", "true"])

        res = self._run(args)
        env_ok, unwrapped, err_msg = _unwrap_envelope(res.parsed_json)
        if res.returncode != 0 or env_ok is False:
            raise RuntimeError(
                f"lceda-pro open failed ({res.returncode}): {err_msg or res.stderr or res.stdout}"
            )

        data = unwrapped if isinstance(unwrapped, dict) else {}
        session_id = str(data.get("sessionId") or data.get("session") or data.get("id") or "")
        if not session_id:
            raise RuntimeError(f"Unable to extract sessionId from `lceda-pro open` output: {res.stdout!r}")

        return SessionInfo(
            session_id=session_id,
            origin=str(data.get("origin", "cli")),
            project_path=str(data.get("path") or (Path(path).as_posix() if path else "")) or None,
            title=data.get("title"),
            headless=bool(data.get("headless", headless)),
            raw=data,
        )

    def session_list(self) -> list[SessionInfo]:
        """List active EasyEDA Pro sessions via `lceda-pro session list`."""
        res = self._run(["session", "list"])
        env_ok, unwrapped, err_msg = _unwrap_envelope(res.parsed_json)
        if res.returncode != 0 or env_ok is False:
            raise RuntimeError(
                f"lceda-pro session list failed ({res.returncode}): {err_msg or res.stderr or res.stdout}"
            )

        items: list[Any] = []
        if isinstance(unwrapped, list):
            items = unwrapped
        elif isinstance(unwrapped, dict):
            items = list(unwrapped.get("sessions") or unwrapped.get("data") or [])

        sessions: list[SessionInfo] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            sid = str(item.get("sessionId") or item.get("id") or "")
            if not sid:
                continue
            sessions.append(
                SessionInfo(
                    session_id=sid,
                    origin=str(item.get("origin", "unknown")),
                    project_path=item.get("path") or item.get("projectPath"),
                    title=item.get("title"),
                    headless=bool(item.get("headless", False)),
                    raw=item,
                )
            )
        return sessions

    def close_session(
        self,
        session_id: str,
        *,
        destroy: bool = True,
        force: bool = False,
    ) -> CommandResult:
        """Close (optionally destroying the window) or abort an active CLI session."""
        if force:
            return self._run(["session", "abort", "--session", str(session_id)])
        args = ["session", "close", "--session", str(session_id)]
        if destroy:
            args.extend(["--destroy", "true"])
        return self._run(args)

    def invoke(
        self,
        session_id: str,
        code: str,
        *,
        args: dict[str, Any] | None = None,
        fn: str = "run",
        ext_uuid: str | None = None,
        timeout_ms: int | None = None,
    ) -> InvokeResult:
        """Execute an async JS snippet inside an EasyEDA Pro session via `lceda-pro invoke`."""
        effective_timeout = timeout_ms or self.timeout_ms
        cmd = [
            "invoke",
            "--session",
            str(session_id),
            "--code",
            code,
            "--fn",
            fn,
            "--timeout",
            str(effective_timeout),
        ]
        if args is not None:
            cmd.extend(["--args", json.dumps(args, ensure_ascii=False)])
        if ext_uuid:
            cmd.extend(["--ext-uuid", ext_uuid])

        res = self._run(cmd, timeout_ms=effective_timeout + 5_000)
        raw = (res.stdout or res.stderr).strip()
        if res.returncode != 0:
            return InvokeResult(
                ok=False,
                session_id=str(session_id),
                error=raw or f"Exit code {res.returncode}",
                raw_output=raw,
            )

        env_ok, unwrapped, err_msg = _unwrap_envelope(res.parsed_json)
        if env_ok is False:
            return InvokeResult(
                ok=False,
                session_id=str(session_id),
                result=unwrapped,
                error=err_msg or "Invocation failed",
                raw_output=raw,
            )

        return InvokeResult(
            ok=True,
            session_id=str(session_id),
            result=unwrapped if unwrapped is not None else raw,
            raw_output=raw,
        )

    def open_first_pcb(
        self,
        session_id: str,
        *,
        wait_project_ms: int = 20_000,
        wait_doc_ms: int = 20_000,
    ) -> InvokeResult:
        """Wait for an opened project to mount in headless renderer and activate its first PCB."""
        snippet = (
            "const { waitProjectMs, waitDocMs } = __CLI__.args;"
            "const deadline = Date.now() + Number(waitProjectMs || 20000);"
            "let cur = null;"
            "let pcbs = [];"
            "while (Date.now() < deadline) {"
            "  try {"
            "    cur = await eda.dmt_Project.getCurrentProjectInfo();"
            "    if (cur && cur.uuid) {"
            "      await eda.dmt_Project.waitForReady(cur.uuid, Math.min(15000, Math.max(2000, deadline - Date.now())));"
            "      pcbs = await eda.dmt_Pcb.getAllPcbsInfo();"
            "      if (Array.isArray(pcbs) && pcbs.length > 0) { break; }"
            "    }"
            "  } catch (e) {}"
            "  await new Promise(r => setTimeout(r, 500));"
            "}"
            "if (!cur || !cur.uuid) { return { ready: false, opened: false, reason: 'project_not_loaded' }; }"
            "if (!Array.isArray(pcbs) || pcbs.length === 0) {"
            "  return { ready: true, opened: false, projectUuid: cur.uuid, reason: 'no_pcb_in_project' };"
            "}"
            "const pcbUuid = pcbs[0].uuid;"
            "const tabId = await eda.dmt_EditorControl.openDocument(pcbUuid);"
            "const docReady = await eda.dmt_EditorControl.waitForDocumentReady(tabId || pcbUuid, Number(waitDocMs || 20000));"
            "return { ready: true, opened: true, projectUuid: cur.uuid, projectName: cur.name, pcbUuid, tabId, docReady };"
        )
        return self.invoke(
            session_id,
            snippet,
            args={"waitProjectMs": wait_project_ms, "waitDocMs": wait_doc_ms},
            timeout_ms=max(self.timeout_ms, wait_project_ms + wait_doc_ms + 15_000),
        )

    def run_drc(
        self,
        session_id: str,
        *,
        strict: bool = False,
        detailed: bool = True,
    ) -> InvokeResult:
        """Run PCB DRC inside an active session using `checkDetailed` (v4.1.93+) or `check`."""
        if detailed:
            snippet = (
                "const strict = Boolean(__CLI__.args && __CLI__.args.strict);"
                "if (eda.pcb_Drc && typeof eda.pcb_Drc.checkDetailed === 'function') {"
                "  const res = await eda.pcb_Drc.checkDetailed({ includeGroups: true });"
                "  const violations = Array.isArray(res && res.violations) ? res.violations : [];"
                "  return { passed: violations.length === 0, detailed: res };"
                "}"
                "const passed = await eda.pcb_Drc.check(strict, false);"
                "return { passed };"
            )
        else:
            snippet = (
                "const strict = Boolean(__CLI__.args && __CLI__.args.strict);"
                "const passed = await eda.pcb_Drc.check(strict, false);"
                "return { passed };"
            )
        return self.invoke(session_id, snippet, args={"strict": strict})

    def export_gerber(
        self,
        session_id: str,
        output_path: str | Path,
        *,
        color_silkscreen: bool = True,
    ) -> InvokeResult:
        """Export JLCPCB Gerber archive (with optional Color Silkscreen) via `PCB_ManufactureData`."""
        target = Path(output_path).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        snippet = (
            "const { fileName, targetPath, colorSilkscreen } = __CLI__.args;"
            "const file = await eda.pcb_ManufactureData.getGerberFile(fileName, Boolean(colorSilkscreen), 'mm');"
            "if (!file) { throw new Error('getGerberFile returned empty result'); }"
            "const saved = await eda.sys_FileSystem.saveFileToFileSystem(targetPath, file);"
            "if (!saved) { throw new Error('saveFileToFileSystem returned false for ' + targetPath); }"
            "return { fileName: file.name, size: file.size, targetPath, saved: true };"
        )
        return self.invoke(
            session_id,
            snippet,
            args={
                "fileName": target.stem,
                "targetPath": target.as_posix(),
                "colorSilkscreen": color_silkscreen,
            },
            timeout_ms=max(self.timeout_ms, 90_000),
        )

    def verify_eprj3_live(
        self,
        project_dir: str | Path,
        *,
        export_gerber_path: str | Path | None = None,
        color_silkscreen: bool = True,
    ) -> LiveEdaVerifyResult:
        """Run full live JLCEDA Pro verification: format validate -> headless open -> DRC -> Gerber."""
        root = Path(project_dir).resolve()
        eprj3_files = sorted(root.glob("*.eprj3"))
        eprj3_file = eprj3_files[0] if eprj3_files else None

        # 1. Official format validate on all V3 source files
        source_files = sorted(
            [
                *((root / "sch").rglob("*.ecfg") if (root / "sch").is_dir() else []),
                *((root / "sch").rglob("*.esch*") if (root / "sch").is_dir() else []),
                *((root / "pcb").rglob("*.epcb*") if (root / "pcb").is_dir() else []),
            ]
        )
        fmt_errors = 0
        for sf in source_files:
            fv = self.format_validate(sf)
            fmt_errors += fv.error_count
            if not fv.ok and fv.error_count == 0:
                fmt_errors += 1

        if fmt_errors > 0 or eprj3_file is None:
            return LiveEdaVerifyResult(
                project_dir=str(root),
                eprj3_file=str(eprj3_file) if eprj3_file else None,
                format_valid=(fmt_errors == 0),
                format_errors=fmt_errors,
                error="format validate failed or missing .eprj3 manifest" if fmt_errors > 0 or eprj3_file is None else None,
            )

        # 2. Open headless in JLCEDA Pro, wait for project & PCB canvas, run real DRC (+ optional Gerber)
        session = None
        try:
            session = self.open_project(eprj3_file, headless=True)
            prep = self.open_first_pcb(session.session_id)
            if not prep.ok or not isinstance(prep.result, dict) or not prep.result.get("opened"):
                return LiveEdaVerifyResult(
                    project_dir=str(root),
                    eprj3_file=str(eprj3_file),
                    format_valid=True,
                    format_errors=0,
                    drc_ran=False,
                    error=prep.error or f"Failed to open PCB document in JLCEDA Pro: {prep.result}",
                )

            drc_inv = self.run_drc(session.session_id, strict=False, detailed=True)
            if not drc_inv.ok or not isinstance(drc_inv.result, dict):
                return LiveEdaVerifyResult(
                    project_dir=str(root),
                    eprj3_file=str(eprj3_file),
                    format_valid=True,
                    format_errors=0,
                    drc_ran=False,
                    error=drc_inv.error or f"DRC execution failed: {drc_inv.result}",
                )

            detailed = drc_inv.result.get("detailed")
            if isinstance(detailed, dict):
                drc_state = str(detailed.get("state") or "")
                v_cnt = int(detailed.get("totalCount", len(detailed.get("violations") or [])))
                drc_passed = bool(drc_inv.result.get("passed", False)) and (drc_state in ("passed", "") and v_cnt == 0)
            else:
                drc_passed = bool(drc_inv.result.get("passed", False))
                drc_state = "passed" if drc_passed else "failed"
                v_cnt = 0 if drc_passed else 1

            gerber_exported = False
            gerber_size = 0
            gerber_str: str | None = None
            gerber_err: str | None = None
            if export_gerber_path is not None:
                g_target = Path(export_gerber_path).resolve()
                gres = self.export_gerber(
                    session.session_id,
                    g_target,
                    color_silkscreen=color_silkscreen,
                )
                if gres.ok and g_target.is_file() and g_target.stat().st_size > 0:
                    gerber_exported = True
                    gerber_size = g_target.stat().st_size
                    gerber_str = str(g_target)
                else:
                    gerber_err = gres.error or "Gerber file was not written to disk"

            return LiveEdaVerifyResult(
                project_dir=str(root),
                eprj3_file=str(eprj3_file),
                format_valid=True,
                format_errors=0,
                drc_ran=True,
                drc_passed=drc_passed,
                drc_violation_count=v_cnt,
                drc_state=drc_state,
                gerber_exported=gerber_exported,
                gerber_path=gerber_str,
                gerber_size_bytes=gerber_size,
                error=gerber_err,
            )
        except Exception as exc:  # noqa: BLE001
            return LiveEdaVerifyResult(
                project_dir=str(root),
                eprj3_file=str(eprj3_file),
                format_valid=True,
                format_errors=0,
                drc_ran=False,
                error=str(exc),
            )
        finally:
            if session is not None:
                try:
                    self.close_session(session.session_id, destroy=True)
                except Exception:  # noqa: BLE001
                    pass

    def mcp_command(self, transport: Literal["stdio", "http"] = "stdio") -> list[str]:
        """Return the official MCP server launch command for EasyEDA Pro CLI."""
        binary = self.resolve_binary() or self.configured_bin
        return [binary, "--mcp", transport]
