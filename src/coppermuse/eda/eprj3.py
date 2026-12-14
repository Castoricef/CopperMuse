"""Parser, eventual-consistency state resolver, and writer for EasyEDA Pro `.eprj3` projects.

Aligned directly against JLCEDA Pro V4.1.128 official `format validate` and `doc format`
specifications using the double-pipe (`||`) V3 append-only log record format:
    {"type":"TYPE","ticket":1,"id":"..."}||{...}|
"""

from __future__ import annotations

import json
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

MM_PER_MIL = 0.0254
SINGLETON_RECORD_TYPES = frozenset({"DOCHEAD", "META", "CANVAS", "BOARD", "PREFERENCE", "DESIGN_RULE"})

# Official JLCEDA Pro V4.1.128 ELayerCode & TLayerWire stackup for 2-layer ENIG + Color Silkscreen PCBs
STANDARD_2L_LAYERS: tuple[dict[str, Any], ...] = (
    {
        "layerId": 1, "layerType": "TOP", "layerName": "TopLayer",
        "use": True, "show": True, "locked": False,
        "activeColor": "#FF0000", "activateTransparency": 1,
        "inactiveColor": "#800000", "inactiveTransparency": 0.5,
    },
    {
        "layerId": 2, "layerType": "BOTTOM", "layerName": "BottomLayer",
        "use": True, "show": True, "locked": False,
        "activeColor": "#0000FF", "activateTransparency": 1,
        "inactiveColor": "#000080", "inactiveTransparency": 0.5,
    },
    {
        "layerId": 3, "layerType": "TOP_SILK", "layerName": "TopSilkLayer",
        "use": True, "show": True, "locked": False,
        "activeColor": "#FFFF00", "activateTransparency": 1,
        "inactiveColor": "#808000", "inactiveTransparency": 0.5,
    },
    {
        "layerId": 4, "layerType": "BOT_SILK", "layerName": "BottomSilkLayer",
        "use": True, "show": True, "locked": False,
        "activeColor": "#808000", "activateTransparency": 1,
        "inactiveColor": "#404000", "inactiveTransparency": 0.5,
    },
    {
        "layerId": 5, "layerType": "TOP_SOLDER_MASK", "layerName": "TopSolderMaskLayer",
        "use": True, "show": True, "locked": False,
        "activeColor": "#800080", "activateTransparency": 0.6,
        "inactiveColor": "#400040", "inactiveTransparency": 0.3,
    },
    {
        "layerId": 6, "layerType": "BOT_SOLDER_MASK", "layerName": "BottomSolderMaskLayer",
        "use": True, "show": True, "locked": False,
        "activeColor": "#AA00FF", "activateTransparency": 0.6,
        "inactiveColor": "#550080", "inactiveTransparency": 0.3,
    },
    {
        "layerId": 7, "layerType": "TOP_PASTE_MASK", "layerName": "TopPasteMaskLayer",
        "use": True, "show": True, "locked": False,
        "activeColor": "#808080", "activateTransparency": 0.8,
        "inactiveColor": "#404040", "inactiveTransparency": 0.4,
    },
    {
        "layerId": 8, "layerType": "BOT_PASTE_MASK", "layerName": "BottomPasteMaskLayer",
        "use": True, "show": True, "locked": False,
        "activeColor": "#800000", "activateTransparency": 0.8,
        "inactiveColor": "#400000", "inactiveTransparency": 0.4,
    },
    {
        "layerId": 11, "layerType": "OUTLINE", "layerName": "BoardOutLine",
        "use": True, "show": True, "locked": False,
        "activeColor": "#FF00FF", "activateTransparency": 1,
        "inactiveColor": "#800080", "inactiveTransparency": 0.5,
    },
    {
        "layerId": 12, "layerType": "MULTI", "layerName": "MultiLayer",
        "use": True, "show": True, "locked": False,
        "activeColor": "#C0C0C0", "activateTransparency": 1,
        "inactiveColor": "#606060", "inactiveTransparency": 0.5,
    },
    {
        "layerId": 13, "layerType": "DOCUMENT", "layerName": "Document",
        "use": True, "show": True, "locked": False,
        "activeColor": "#FFFFFF", "activateTransparency": 1,
        "inactiveColor": "#808080", "inactiveTransparency": 0.5,
    },
    {
        "layerId": 14, "layerType": "MECHANICAL", "layerName": "Mechanical",
        "use": True, "show": True, "locked": False,
        "activeColor": "#FF00FF", "activateTransparency": 1,
        "inactiveColor": "#800080", "inactiveTransparency": 0.5,
    },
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


def encode_pcb_single_polygon(points_mil: list[tuple[float, float]]) -> list[Any]:
    """Encode a closed ring of `(x, y)` mil coordinates as an official `TPcbSinglePolygon`."""
    if not points_mil:
        return []
    x0, y0 = points_mil[0]
    flat: list[Any] = [round(x0, 4), round(y0, 4), "L"]
    for x, y in points_mil[1:]:
        flat.extend([round(x, 4), round(y, 4)])
    # Ensure explicit closure
    if points_mil[-1] != points_mil[0]:
        flat.extend([round(x0, 4), round(y0, 4)])
    return flat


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
    def create(
        cls,
        doc_type: str,
        *,
        title: str,
        doc_uuid: str | None = None,
        meta_payload: dict[str, Any] | None = None,
        extra_head: dict[str, Any] | None = None,
    ) -> LogDocument:
        """Create a new V3 log document initialized with official DOCHEAD and META records."""
        resolved_uuid = doc_uuid or generate_record_id()
        head_payload: dict[str, Any] = {
            "docType": doc_type,
            "uuid": resolved_uuid,
            "client": "coppermuse",
        }
        if extra_head:
            head_payload.update(extra_head)

        meta: dict[str, Any] = {"title": title}
        if meta_payload:
            meta.update(meta_payload)

        doc = cls()
        doc.records.append(LogRecord(type="DOCHEAD", ticket=1, payload=head_payload))
        doc.records.append(LogRecord(type="META", ticket=2, id="META", payload=meta))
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
        for rec in self.records:
            if rec.type == "DOCHEAD" and isinstance(rec.payload, dict):
                dt = rec.payload.get("docType")
                return str(dt) if dt is not None else None
        return None

    @property
    def doc_uuid(self) -> str | None:
        for rec in self.records:
            if rec.type == "DOCHEAD" and isinstance(rec.payload, dict):
                uid = rec.payload.get("uuid")
                return str(uid) if uid is not None else None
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
    """Folder-based EasyEDA Pro `.eprj3` project reader and writer (JLCEDA Pro V4.1.128 native)."""

    def __init__(
        self,
        *,
        root_dir: Path,
        name: str,
        project_json: dict[str, Any] | None = None,
        eprj3_manifest: dict[str, Any] | None = None,
        sch_configs: dict[str, LogDocument] | None = None,
        schematics: dict[str, LogDocument] | None = None,
        pcbs: dict[str, LogDocument] | None = None,
    ) -> None:
        self.root_dir = root_dir
        self.name = name
        self.project_json: dict[str, Any] = dict(project_json or {})
        self.eprj3_manifest: dict[str, Any] = dict(eprj3_manifest or {})
        self.sch_configs: dict[str, LogDocument] = dict(sch_configs or {})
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
        """Create a native JLCEDA Pro V4.1.128 `.eprj3` folder project."""
        project_root = Path(root_dir)
        project_root.mkdir(parents=True, exist_ok=True)
        (project_root / "sch" / "Schematic1").mkdir(parents=True, exist_ok=True)
        (project_root / "pcb").mkdir(exist_ok=True)
        (project_root / "panel").mkdir(exist_ok=True)

        now_ms = int(time.time() * 1000)
        now_str = time.strftime("%Y-%m-%d %H:%M:%S")
        board_uuid = generate_record_id()
        sch_uuid = generate_record_id()
        sheet_uuid = generate_record_id()
        pcb_uuid = generate_record_id()

        # Official JLCEDA Pro V4.1.128 JSON manifest (`<Name>.eprj3`)
        eprj3_manifest: dict[str, Any] = {
            "name": name,
            "owner_uuid": "",
            "creator_uuid": "",
            "created_at": now_str,
            "updated_at": now_str,
            "modifier_uuid": "",
            "content": f"Generated by CopperMuse ({board_width_mm}x{board_height_mm}mm {soldermask_color} {surface_finish})",
            "archive": False,
            "cbb_project": 0,
            "thumb": "",
            "ticket": 1,
            "g_ticket": 1,
            "boards": [],
            "block_symbol_attrs_groups": {},
            "default_sheet": sheet_uuid,
            "branch_uuid": "",
            "pcb_count": 1,
            "format": "folder",
            "profile": {
                "boards": {
                    board_uuid: {"uuid": board_uuid, "title": "Board1", "zIndex": 1},
                },
                "schematics": {
                    sch_uuid: {
                        "uuid": sch_uuid,
                        "name": "Schematic1",
                        "board": board_uuid,
                        "source": "",
                        "version": str(now_ms),
                        "updateTime": now_ms,
                    },
                },
                "sheets": {
                    sheet_uuid: {
                        "uuid": sheet_uuid,
                        "title": "P1",
                        "schematic_uuid": sch_uuid,
                        "zIndex": 1,
                        "source": "",
                        "version": str(now_ms),
                        "updateTime": now_ms,
                    },
                },
                "pcbs": {
                    pcb_uuid: {
                        "uuid": pcb_uuid,
                        "title": "PCB1",
                        "board": board_uuid,
                        "parent_uuid": "",
                        "source": "",
                        "version": str(now_ms),
                        "updateTime": now_ms,
                    },
                },
                "panels": {},
                "blockSymbols": {},
                "owner": {"uuid": ""},
                "simSchematics": {},
                "simulations": {},
            },
            "config": {
                "defaultSheet": sheet_uuid,
                "settings": {
                    "UNIVERSAL": {
                        "dataType": "UNIVERSAL",
                        "data": {
                            "allowLibRename": True,
                            "defaultNetName": True,
                            "wireMultipleNet": True,
                            "netFlagCrossLayerConnection": True,
                            "netLabelCrossPageConnection": True,
                            "busGenerateNetClass": True,
                            "relevanceDisplayRow": "SINGLE",
                            "relevanceBelongSchPage": "NAME",
                            "relevanceLocation": "ZONE",
                            "multipartCrossLayer": True,
                            "nonElectronicAddIntoBom": False,
                            "nonElectronicUpdatePcb": False,
                        },
                    }
                },
            },
        }

        # Official V3 Schematic config (`sch/Schematic1/Schematic1.ecfg`)
        sch_cfg_doc = LogDocument.create(
            "SCH",
            title="Schematic1",
            doc_uuid=sch_uuid,
            meta_payload={"board": board_uuid, "source": "", "zIndex": None},
            extra_head={"updateTime": now_ms, "version": str(now_ms), "editVersion": "4.1.128", "user": {}},
        )
        sch_cfg_doc.source_path = project_root / "sch" / "Schematic1" / "Schematic1.ecfg"

        # Official V3 SCH_PAGE log document (`sch/Schematic1/P1.esch2`)
        sch_doc = LogDocument.create(
            "SCH_PAGE",
            title="P1",
            doc_uuid=sheet_uuid,
            meta_payload={"schematic": sch_uuid, "source": "", "zIndex": None},
            extra_head={"updateTime": now_ms, "version": str(now_ms), "editVersion": "4.1.128", "user": {}},
        )
        sch_doc.upsert("CANVAS", {"originX": 0, "originY": 0, "yAxisDirection": "up"})
        sch_doc.source_path = project_root / "sch" / "Schematic1" / "P1.esch2"

        # Official V3 PCB log document (`pcb/PCB1.epcb2`)
        pcb_doc = LogDocument.create(
            "PCB",
            title="PCB1",
            doc_uuid=pcb_uuid,
            meta_payload={"board": board_uuid, "parent": "", "source": "", "zIndex": None},
            extra_head={"updateTime": now_ms, "version": str(now_ms), "editVersion": "4.1.128", "user": {}},
        )
        pcb_doc.source_path = project_root / "pcb" / "PCB1.epcb2"
        pcb_doc.upsert(
            "CANVAS",
            {
                "originX": 0,
                "originY": 0,
                "unit": "mm",
                "gridXSize": 100,
                "gridYSize": 100,
                "snapXSize": 10,
                "snapYSize": 10,
                "gridType": "GRID",
                "multiGridType": "NONE",
                "highlightValue": 0.5,
                "layerBrightness": "NORMAL",
            },
        )
        for layer_def in STANDARD_2L_LAYERS:
            pcb_doc.upsert("LAYER", layer_def, record_id=str(layer_def["layerId"]))

        w_mil = mm_to_mil(board_width_mm)
        h_mil = mm_to_mil(board_height_mm)
        rect_pts = [(0.0, 0.0), (w_mil, 0.0), (w_mil, h_mil), (0.0, h_mil)]
        pcb_doc.upsert("BOARD", {"path": [encode_pcb_single_polygon(rect_pts)]}, record_id="BOARD")

        outline_segments = (
            ((0.0, 0.0), (w_mil, 0.0)),
            ((w_mil, 0.0), (w_mil, h_mil)),
            ((w_mil, h_mil), (0.0, h_mil)),
            ((0.0, h_mil), (0.0, 0.0)),
        )
        for (x1, y1), (x2, y2) in outline_segments:
            pcb_doc.upsert(
                "LINE",
                {
                    "groupId": 0,
                    "layerId": 11,
                    "locked": False,
                    "zIndex": -1,
                    "netName": "",
                    "startX": x1,
                    "startY": y1,
                    "endX": x2,
                    "endY": y2,
                    "width": mm_to_mil(0.15),
                },
            )

        manifest = {
            "name": name,
            "format": "eprj3",
            "formatVersion": "3.0",
            "uuids": {
                "board": board_uuid,
                "schematic": sch_uuid,
                "sheet": sheet_uuid,
                "pcb": pcb_uuid,
            },
            "processSpec": {
                "layers": layers,
                "boardWidthMm": board_width_mm,
                "boardHeightMm": board_height_mm,
                "soldermaskColor": soldermask_color,
                "surfaceFinish": surface_finish,
                "colorSilkscreen": color_silkscreen,
            },
            "index": f"{name}.eprj3",
            "schematics": ["sch/Schematic1/P1.esch2"],
            "pcbs": ["pcb/PCB1.epcb2"],
        }

        project = cls(
            root_dir=project_root,
            name=name,
            project_json=manifest,
            eprj3_manifest=eprj3_manifest,
            sch_configs={"Schematic1": sch_cfg_doc},
            schematics={"P1": sch_doc},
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

        eprj3_manifest: dict[str, Any] = {}
        eprj3_files = sorted(project_root.glob("*.eprj3"))
        if eprj3_files:
            raw_txt = eprj3_files[0].read_text(encoding="utf-8").strip()
            if raw_txt.startswith("{") and "||" not in raw_txt.splitlines()[0]:
                eprj3_manifest = json.loads(raw_txt)

        project_name = str(
            project_json.get("name")
            or eprj3_manifest.get("name")
            or (eprj3_files[0].stem if eprj3_files else project_root.stem)
        )

        sch_configs: dict[str, LogDocument] = {}
        schematics: dict[str, LogDocument] = {}
        sch_dir = project_root / "sch"
        if sch_dir.is_dir():
            for cfg_file in sorted(sch_dir.rglob("*.ecfg")):
                sch_configs[cfg_file.stem] = LogDocument.load(cfg_file)
            for sch_file in sorted(sch_dir.rglob("*.esch*")):
                schematics[sch_file.stem] = LogDocument.load(sch_file)

        pcbs: dict[str, LogDocument] = {}
        pcb_dir = project_root / "pcb"
        if pcb_dir.is_dir():
            for pcb_file in sorted(pcb_dir.rglob("*.epcb*")):
                pcbs[pcb_file.stem] = LogDocument.load(pcb_file)

        return cls(
            root_dir=project_root,
            name=project_name,
            project_json=project_json,
            eprj3_manifest=eprj3_manifest,
            sch_configs=sch_configs,
            schematics=schematics,
            pcbs=pcbs,
        )

    def save(self) -> Path:
        """Persist official `<Name>.eprj3` JSON manifest, configs, schematics, and PCBs to disk."""
        self.root_dir.mkdir(parents=True, exist_ok=True)

        if self.eprj3_manifest:
            index_name = str(self.project_json.get("index") or f"{self.name}.eprj3")
            (self.root_dir / index_name).write_text(
                json.dumps(self.eprj3_manifest, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
                newline="\n",
            )

        for cfg_name, doc in sorted(self.sch_configs.items()):
            target = doc.source_path or (self.root_dir / "sch" / cfg_name / f"{cfg_name}.ecfg")
            doc.save(target)

        sch_paths: list[str] = []
        for sch_name, doc in sorted(self.schematics.items()):
            target = doc.source_path or (self.root_dir / "sch" / "Schematic1" / f"{sch_name}.esch2")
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
                str(r.payload.get("layerName") or r.payload.get("name"))
                for r in doc.query("LAYER")
                if isinstance(r.payload, dict) and (r.payload.get("layerName") or r.payload.get("name"))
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
