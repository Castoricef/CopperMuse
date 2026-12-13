"""Bridge to EasyEDA Pro / JLCEDA Pro desktop client CLI (`lceda-pro` >= V4.1.70)."""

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
    mcp_supported: bool | None = None
    message: str = ""
    install_hint: str = ""
    raw_output: str = ""


class SessionInfo(BaseModel):
    """Active EasyEDA Pro editor session metadata."""

    session_id: str
    origin: str = "unknown"
    project_path: str | None = None
    title: str | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class InvokeResult(BaseModel):
    """Result from `lceda-pro invoke` JS API execution."""

    ok: bool
    session_id: str
    result: Any = None
    error: str | None = None
    raw_output: str = ""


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

    # CLI output may prefix logs before a JSON object/array block.
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = cleaned.find(open_ch)
        end = cleaned.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                continue
    return None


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
        data = res.parsed_json if isinstance(res.parsed_json, dict) else {}

        connected = bool(
            data.get("connected")
            or data.get("bridgeConnected")
            or (res.returncode == 0 and "connected" in raw.lower() and "false" not in raw.lower())
        )
        version = data.get("version") or data.get("clientVersion") or data.get("cliVersion")
        mcp_supported = data.get("mcpSupported")
        if mcp_supported is None and "MCP_NOT_SUPPORTED" in raw:
            mcp_supported = False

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
            mcp_supported=bool(mcp_supported) if mcp_supported is not None else None,
            message=msg,
            install_hint=hint,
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
            args.extend(["--path", str(Path(path).resolve())])
        if headless:
            args.extend(["--headless", "true"])

        res = self._run(args)
        if res.returncode != 0:
            raise RuntimeError(f"lceda-pro open failed ({res.returncode}): {res.stderr or res.stdout}")

        data = res.parsed_json if isinstance(res.parsed_json, dict) else {}
        session_id = str(data.get("sessionId") or data.get("session") or data.get("id") or "")
        if not session_id:
            raise RuntimeError(f"Unable to extract sessionId from `lceda-pro open` output: {res.stdout!r}")

        return SessionInfo(
            session_id=session_id,
            origin=str(data.get("origin", "cli")),
            project_path=str(data.get("path") or (str(path) if path else "")) or None,
            title=data.get("title"),
            raw=data,
        )

    def session_list(self) -> list[SessionInfo]:
        """List active EasyEDA Pro sessions via `lceda-pro session list`."""
        res = self._run(["session", "list"])
        if res.returncode != 0:
            raise RuntimeError(
                f"lceda-pro session list failed ({res.returncode}): {res.stderr or res.stdout}"
            )

        items: list[Any] = []
        if isinstance(res.parsed_json, list):
            items = res.parsed_json
        elif isinstance(res.parsed_json, dict):
            items = list(res.parsed_json.get("sessions") or res.parsed_json.get("data") or [])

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
                    raw=item,
                )
            )
        return sessions

    def close_session(self, session_id: str, *, force: bool = False) -> CommandResult:
        """Close or abort an active CLI session."""
        subcmd = "abort" if force else "close"
        return self._run(["session", subcmd, "--session", str(session_id)])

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

        parsed = res.parsed_json
        if isinstance(parsed, dict) and parsed.get("ok") is False:
            return InvokeResult(
                ok=False,
                session_id=str(session_id),
                result=parsed.get("result"),
                error=str(parsed.get("error") or parsed.get("message") or "Invocation failed"),
                raw_output=raw,
            )

        result_payload = parsed.get("result", parsed) if isinstance(parsed, dict) else parsed
        return InvokeResult(
            ok=True,
            session_id=str(session_id),
            result=result_payload if result_payload is not None else raw,
            raw_output=raw,
        )

    def run_drc(self, session_id: str, *, strict: bool = False) -> InvokeResult:
        """Run PCB DRC inside an active session using EasyEDA Pro's Extension API."""
        snippet = (
            "const strict = Boolean(__CLI__.args && __CLI__.args.strict);"
            "const passed = await eda.pcb_Drc.check(strict, false);"
            "return { passed };"
        )
        return self.invoke(session_id, snippet, args={"strict": strict})

    def mcp_command(self, transport: Literal["stdio", "http"] = "stdio") -> list[str]:
        """Return the official MCP server launch command for EasyEDA Pro CLI."""
        binary = self.resolve_binary() or self.configured_bin
        return [binary, "--mcp", transport]
