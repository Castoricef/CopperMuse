"""Parser, eventual-consistency state resolver, and writer for EasyEDA Pro `.eprj3` projects.

Implements EasyEDA Pro V3 folder-based project structure and append-only log documents
(`.epcb2`, `.esch2`, `.eprj3`) using the official double-pipe (`||`) envelope/payload record format:
    {"type":"TYPE","ticket":1,"id":"..."}||{...}|
"""

from __future__ import annotations

import json
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

MM_PER_MIL = 0.0254
SINGLETON_RECORD_TYPES = frozenset({"DOCHEAD", "META", "CANVAS", "PREFERENCE", "DESIGN_RULE"})

# Baseline JLCPCB 2-layer color-silkscreen + ENIG PCB stackup layers
STANDARD_2L_LAYERS: tuple[dict[str, Any], ...] = (
    {"id": 1, "name": "TopLayer", "type": "SIGNAL", "visible": True},
    {"id": 2, "name": "BottomLayer", "type": "SIGNAL", "visible": True},
    {"id": 3, "name": "TopSilkLayer", "type": "SILKSCREEN", "visible": True},
    {"id": 4, "name": "BottomSilkLayer", "type": "SILKSCREEN", "visible": True},
    {"id": 5, "name": "TopPasteMaskLayer", "type": "PASTE", "visible": True},
    {"id": 6, "name": "BottomPasteMaskLayer", "type": "PASTE", "visible": True},
    {"id": 7, "name": "TopSolderMaskLayer", "type": "SOLDERMASK", "visible": True},
    {"id": 8, "name": "BottomSolderMaskLayer", "type": "SOLDERMASK", "visible": True},
    {"id": 11, "name": "BoardOutLine", "type": "OUTLINE", "visible": True},
    {"id": 12, "name": "MultiLayer", "type": "MULTI", "visible": True},
    {"id": 13, "name": "Document", "type": "DOCUMENT", "visible": True},
    {"id": 47, "name": "TopColorSilkLayer", "type": "COLOR_SILKSCREEN", "visible": True},
    {"id": 48, "name": "BottomColorSilkLayer", "type": "COLOR_SILKSCREEN", "visible": True},
)


def mm_to_mil(mm: float) -> float:
    """Convert millimeters to mils (1 mil = 0.0254 mm)."""
    return round(mm / MM_PER_MIL, 4)


def mil_to_mm(mil: float) -> float:
    """Convert mils to millimeters."""
    return round(mil * MM_PER_MIL, 4)


def generate_record_id() -> str:
    """Generate a 16-character lowercase hex identifier matching EasyEDA V3 convention."""
    return uuid.uuid4().hex[:16]


class LogRecord(BaseModel):
    """Single line record inside an EasyEDA Pro V3 log document."""

    type: str
    ticket: int = 1
    id: str | None = None
    extra_meta: dict[str, Any] = Field(default_factory=dict)
    payload: dict[str, Any] | str = Field(default_factory=dict)

    @property
    def canonical_key(self) -> tuple[str, str]:
        """Stable `(type, id)` key used for eventual-consistency state resolution."""
        effective_id = self.id if self.id is not None else self.type
        return (self.type, effective_id)

    @property
    def is_deleted(self) -> bool:
        """EasyEDA V3 marks deletions with empty-string payload or DELETE_DOC."""
        return self.payload == "" or self.type == "DELETE_DOC"

    def to_envelope_dict(self) -> dict[str, Any]:
        env: dict[str, Any] = {"type": self.type, "ticket": self.ticket}
        if self.id is not None:
            env["id"] = self.id
        if self.extra_meta:
            env.update(self.extra_meta)
        return env

    def to_line(self) -> str:
        """Serialize record using the official `envelope||payload|` format."""
        env_json = json.dumps(self.to_envelope_dict(), separators=(",", ":"), ensure_ascii=False)
        payload_json = json.dumps(self.payload, separators=(",", ":"), ensure_ascii=False)
        return f"{env_json}||{payload_json}|"

    @classmethod
    def parse_line(cls, line: str) -> LogRecord:
        """Parse one V3 log line (`{meta}||{payload}|`, trailing pipe optional)."""
        stripped = line.strip()
        if not stripped:
            raise ValueError("Cannot parse empty log record line.")
        if "||" not in stripped:
            raise ValueError(f"Invalid V3 log record (missing '||' delimiter): {stripped[:120]!r}")

        env_raw, payload_raw = stripped.split("||", 1)
        if payload_raw.endswith("|"):
            payload_raw = payload_raw[:-1]

        envelope = json.loads(env_raw)
        if not isinstance(envelope, dict) or "type" not in envelope:
            raise ValueError(f"Invalid V3 log envelope (missing 'type'): {env_raw[:120]!r}")

        payload = json.loads(payload_raw)
        if not isinstance(payload, (dict, str)):
            raise ValueError(f"Unsupported V3 payload type: {type(payload).__name__}")

        record_type = str(envelope["type"])
        ticket = int(envelope.get("ticket", 1))
        record_id = str(envelope["id"]) if "id" in envelope and envelope["id"] is not None else None
        extra_meta = {k: v for k, v in envelope.items() if k not in {"type", "ticket", "id"}}

        return cls(
            type=record_type,
            ticket=ticket,
            id=record_id,
            extra_meta=extra_meta,
            payload=payload,
        )


class LogDocument:
    """In-memory representation of a V3 append-only log file (`.epcb2`, `.esch2`, `.eprj3`)."""

    def __init__(self, records: list[LogRecord] | None = None, *, source_path: Path | None = None) -> None:
        self.records: list[LogRecord] = list(records or [])
        self.source_path = source_path

    @classmethod
    def create(cls, doc_type: str, *, title: str, extra_head: dict[str, Any] | None = None) -> LogDocument:
        """Create a new V3 log document initialized with DOCHEAD and META records."""
        head_payload: dict[str, Any] = {
            "docType": doc_type,
            "formatVersion": "3.0",
            "generator": "silkforge-agent",
        }
        if extra_head:
            head_payload.update(extra_head)

        doc = cls()
        doc.records.append(LogRecord(type="DOCHEAD", ticket=1, payload=head_payload))
        doc.records.append(LogRecord(type="META", ticket=2, id="META", payload={"title": title}))
        return doc

    @classmethod
    def parse(cls, text: str, *, source_path: Path | None = None) -> LogDocument:
        records: list[LogRecord] = []
        for idx, raw_line in enumerate(text.splitlines(), start=1):
            if not raw_line.strip():
                continue
            try:
                records.append(LogRecord.parse_line(raw_line))
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"Failed parsing V3 log record at line {idx}: {exc}") from exc
        return cls(records=records, source_path=source_path)

    @classmethod
    def load(cls, path: str | Path) -> LogDocument:
        file_path = Path(path)
        return cls.parse(file_path.read_text(encoding="utf-8"), source_path=file_path)

    @property
    def max_ticket(self) -> int:
        return max((rec.ticket for rec in self.records), default=0)

    @property
    def doc_type(self) -> str | None:
        active = self.materialize()
        head = active.get(("DOCHEAD", "DOCHEAD"))
        if head and isinstance(head.payload, dict):
            dt = head.payload.get("docType")
            return str(dt) if dt is not None else None
        return None

    def next_ticket(self) -> int:
        return self.max_ticket + 1

    def upsert(
        self,
        record_type: str,
        payload: dict[str, Any],
        *,
        record_id: str | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> LogRecord:
        """Append a new versioned record with monotonically increasing `ticket`."""
        resolved_id = record_id
        if resolved_id is None:
            if record_type == "DOCHEAD":
                resolved_id = None
            elif record_type in SINGLETON_RECORD_TYPES:
                resolved_id = record_type
            else:
                resolved_id = generate_record_id()

        rec = LogRecord(
            type=record_type,
            ticket=self.next_ticket(),
            id=resolved_id,
            extra_meta=dict(extra_meta or {}),
            payload=dict(payload),
        )
        self.records.append(rec)
        return rec

    def delete(self, record_type: str, record_id: str) -> LogRecord:
        """Append an atomic tombstone (`payload=""`) to delete an existing entity."""
        rec = LogRecord(
            type=record_type,
            ticket=self.next_ticket(),
            id=record_id,
            payload="",
        )
        self.records.append(rec)
        return rec

    def materialize(self) -> dict[tuple[str, str], LogRecord]:
        """Resolve append-only records into active latest state via `ticket` ordering."""
        latest_by_key: dict[tuple[str, str], LogRecord] = {}
        for rec in self.records:
            key = rec.canonical_key
            existing = latest_by_key.get(key)
            if existing is None or rec.ticket >= existing.ticket:
                latest_by_key[key] = rec
        return {k: v for k, v in latest_by_key.items() if not v.is_deleted}

    def query(self, record_type: str) -> list[LogRecord]:
        """Return all active (non-deleted) records of a given type, ordered by ticket."""
        active = self.materialize().values()
        matched = [rec for rec in active if rec.type == record_type]
        matched.sort(key=lambda r: r.ticket)
        return matched

    def record_counts(self) -> dict[str, int]:
        """Count active records grouped by record type."""
        counts = Counter(rec.type for rec in self.materialize().values())
        return dict(sorted(counts.items()))

    def compact(self) -> LogDocument:
        """Return a compacted LogDocument retaining DOCHEAD first plus active records."""
        active_records = list(self.materialize().values())
        dochead = [r for r in active_records if r.type == "DOCHEAD"]
        others = sorted((r for r in active_records if r.type != "DOCHEAD"), key=lambda r: r.ticket)
        return LogDocument(records=[*dochead, *others], source_path=self.source_path)

    def dumps(self) -> str:
        return "\n".join(rec.to_line() for rec in self.records) + ("\n" if self.records else "")

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path is not None else self.source_path
        if target is None:
            raise ValueError("Target path must be provided when LogDocument has no source_path.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.dumps(), encoding="utf-8", newline="\n")
        self.source_path = target
        return target


class DocumentSummary(BaseModel):
    """Summary of one schematic or PCB V3 document."""

    name: str
    relative_path: str
    doc_type: str | None = None
    raw_record_count: int = 0
    active_record_count: int = 0
    max_ticket: int = 0
    counts_by_type: dict[str, int] = Field(default_factory=dict)
    layers: list[str] = Field(default_factory=list)


class Eprj3Summary(BaseModel):
    """High-level summary of an `.eprj3` project folder."""

    name: str
    root_dir: str
    manifest_file: str | None = None
    process_spec: dict[str, Any] = Field(default_factory=dict)
    schematics: list[DocumentSummary] = Field(default_factory=list)
    pcbs: list[DocumentSummary] = Field(default_factory=list)


class Eprj3Project:
    """Folder-based EasyEDA Pro `.eprj3` project reader and writer."""

    def __init__(
        self,
        *,
        root_dir: Path,
        name: str,
        project_json: dict[str, Any] | None = None,
        index_doc: LogDocument | None = None,
        schematics: dict[str, LogDocument] | None = None,
        pcbs: dict[str, LogDocument] | None = None,
    ) -> None:
        self.root_dir = root_dir
        self.name = name
        self.project_json: dict[str, Any] = dict(project_json or {})
        self.index_doc = index_doc
        self.schematics: dict[str, LogDocument] = dict(schematics or {})
        self.pcbs: dict[str, LogDocument] = dict(pcbs or {})

    @classmethod
    def create(
        cls,
        root_dir: str | Path,
        name: str,
        *,
        board_width_mm: float = 85.6,
        board_height_mm: float = 54.0,
        layers: int = 2,
        soldermask_color: str = "white",
        surface_finish: str = "ENIG",
        color_silkscreen: bool = True,
    ) -> Eprj3Project:
        """Create and persist a clean minimal `.eprj3` folder-based project."""
        project_root = Path(root_dir)
        project_root.mkdir(parents=True, exist_ok=True)
        (project_root / "sch").mkdir(exist_ok=True)
        (project_root / "pcb").mkdir(exist_ok=True)
        (project_root / "panel").mkdir(exist_ok=True)

        # Build index `.eprj3` V3 log file
        index_doc = LogDocument.create("PROJECT", title=name)
        index_doc.upsert(
            "BOARD",
            {"name": "Board1", "schematic": "sch/SCH1.esch2", "pcb": "pcb/PCB1.epcb2"},
            record_id="board_1",
        )

        # Build initial schematic document
        sch_doc = LogDocument.create("SCH_PAGE", title="SCH1")
        sch_doc.upsert("CANVAS", {"unit": "mil", "gridSize": 10, "originX": 0, "originY": 0})

        # Build initial PCB document with standard stackup and board outline
        pcb_doc = LogDocument.create("PCB", title="PCB1", extra_head={"layerCount": layers})
        pcb_doc.upsert(
            "CANVAS",
            {
                "unit": "mil",
                "originX": 0,
                "originY": 0,
                "widthMm": board_width_mm,
                "heightMm": board_height_mm,
            },
        )
        for layer_def in STANDARD_2L_LAYERS:
            pcb_doc.upsert("LAYER", layer_def, record_id=f"layer_{layer_def['id']}")

        w_mil = mm_to_mil(board_width_mm)
        h_mil = mm_to_mil(board_height_mm)
        outline_segments = (
            ("outline_top", (0.0, 0.0), (w_mil, 0.0)),
            ("outline_right", (w_mil, 0.0), (w_mil, h_mil)),
            ("outline_bottom", (w_mil, h_mil), (0.0, h_mil)),
            ("outline_left", (0.0, h_mil), (0.0, 0.0)),
        )
        for seg_id, (x1, y1), (x2, y2) in outline_segments:
            pcb_doc.upsert(
                "LINE",
                {
                    "layer": "BoardOutLine",
                    "layerId": 11,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "width": mm_to_mil(0.15),
                },
                record_id=seg_id,
            )

        manifest = {
            "name": name,
            "format": "eprj3",
            "formatVersion": "3.0",
            "processSpec": {
                "layers": layers,
                "boardWidthMm": board_width_mm,
                "boardHeightMm": board_height_mm,
                "soldermaskColor": soldermask_color,
                "surfaceFinish": surface_finish,
                "colorSilkscreen": color_silkscreen,
            },
            "index": f"{name}.eprj3",
            "schematics": ["sch/SCH1.esch2"],
            "pcbs": ["pcb/PCB1.epcb2"],
        }

        project = cls(
            root_dir=project_root,
            name=name,
            project_json=manifest,
            index_doc=index_doc,
            schematics={"SCH1": sch_doc},
            pcbs={"PCB1": pcb_doc},
        )
        project.save()
        return project

    @classmethod
    def load(cls, root_dir: str | Path) -> Eprj3Project:
        """Load an `.eprj3` project folder from disk."""
        project_root = Path(root_dir)
        if not project_root.exists() or not project_root.is_dir():
            raise FileNotFoundError(f"`.eprj3` project directory does not exist: {project_root}")

        project_json: dict[str, Any] = {}
        manifest_path = project_root / "project.json"
        if manifest_path.is_file():
            project_json = json.loads(manifest_path.read_text(encoding="utf-8"))

        index_doc: LogDocument | None = None
        eprj3_files = sorted(project_root.glob("*.eprj3"))
        if eprj3_files:
            index_doc = LogDocument.load(eprj3_files[0])

        project_name = str(
            project_json.get("name")
            or (eprj3_files[0].stem if eprj3_files else project_root.stem)
        )

        schematics: dict[str, LogDocument] = {}
        sch_dir = project_root / "sch"
        if sch_dir.is_dir():
            for sch_file in sorted(sch_dir.glob("*.esch*")):
                schematics[sch_file.stem] = LogDocument.load(sch_file)

        pcbs: dict[str, LogDocument] = {}
        pcb_dir = project_root / "pcb"
        if pcb_dir.is_dir():
            for pcb_file in sorted(pcb_dir.glob("*.epcb*")):
                pcbs[pcb_file.stem] = LogDocument.load(pcb_file)

        return cls(
            root_dir=project_root,
            name=project_name,
            project_json=project_json,
            index_doc=index_doc,
            schematics=schematics,
            pcbs=pcbs,
        )

    def save(self) -> Path:
        """Persist manifest, index log, schematics, and PCBs back to disk."""
        self.root_dir.mkdir(parents=True, exist_ok=True)

        if self.index_doc is not None:
            index_name = str(self.project_json.get("index") or f"{self.name}.eprj3")
            self.index_doc.save(self.root_dir / index_name)

        sch_paths: list[str] = []
        for sch_name, doc in sorted(self.schematics.items()):
            target = doc.source_path or (self.root_dir / "sch" / f"{sch_name}.esch2")
            doc.save(target)
            sch_paths.append(target.relative_to(self.root_dir).as_posix())

        pcb_paths: list[str] = []
        for pcb_name, doc in sorted(self.pcbs.items()):
            target = doc.source_path or (self.root_dir / "pcb" / f"{pcb_name}.epcb2")
            doc.save(target)
            pcb_paths.append(target.relative_to(self.root_dir).as_posix())

        self.project_json["name"] = self.name
        self.project_json.setdefault("format", "eprj3")
        self.project_json.setdefault("formatVersion", "3.0")
        self.project_json["schematics"] = sch_paths
        self.project_json["pcbs"] = pcb_paths
        (self.root_dir / "project.json").write_text(
            json.dumps(self.project_json, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        return self.root_dir

    def get_pcb(self, pcb_name: str | None = None) -> LogDocument:
        """Return the named PCB document or the first available PCB."""
        if pcb_name is not None:
            if pcb_name not in self.pcbs:
                raise KeyError(f"PCB '{pcb_name}' not found in project '{self.name}'.")
            return self.pcbs[pcb_name]
        if not self.pcbs:
            raise KeyError(f"Project '{self.name}' contains no PCB documents.")
        first_key = next(iter(self.pcbs))
        return self.pcbs[first_key]

    def summary(self) -> Eprj3Summary:
        """Build a concise structured summary suitable for CLI output or Agent context."""
        def _summarize_doc(name: str, doc: LogDocument, default_dir: str) -> DocumentSummary:
            rel = (
                doc.source_path.relative_to(self.root_dir).as_posix()
                if doc.source_path and doc.source_path.is_relative_to(self.root_dir)
                else f"{default_dir}/{name}"
            )
            layers = [
                str(r.payload.get("name"))
                for r in doc.query("LAYER")
                if isinstance(r.payload, dict) and r.payload.get("name")
            ]
            active = doc.materialize()
            return DocumentSummary(
                name=name,
                relative_path=rel,
                doc_type=doc.doc_type,
                raw_record_count=len(doc.records),
                active_record_count=len(active),
                max_ticket=doc.max_ticket,
                counts_by_type=doc.record_counts(),
                layers=layers,
            )

        manifest_file = "project.json" if (self.root_dir / "project.json").is_file() else None
        return Eprj3Summary(
            name=self.name,
            root_dir=str(self.root_dir),
            manifest_file=manifest_file,
            process_spec=dict(self.project_json.get("processSpec") or {}),
            schematics=[_summarize_doc(k, v, "sch") for k, v in sorted(self.schematics.items())],
            pcbs=[_summarize_doc(k, v, "pcb") for k, v in sorted(self.pcbs.items())],
        )
