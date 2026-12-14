"""EasyEDA Pro CLI / MCP bridge, `.eprj3` project parser/writer, and PCB art builder."""

from coppermuse.eda.cli_bridge import (
    CommandResult,
    DoctorResult,
    EasyEDACliBridge,
    InvokeResult,
    SessionInfo,
)
from coppermuse.eda.eprj3 import (
    MM_PER_MIL,
    STANDARD_2L_LAYERS,
    DocumentSummary,
    Eprj3Project,
    Eprj3Summary,
    LogDocument,
    LogRecord,
    generate_record_id,
    mil_to_mm,
    mm_to_mil,
)
from coppermuse.eda.pcb_builder import (
    LAYER_IDS,
    BuildProjectArtifacts,
    apply_enig_qr_to_card,
    build_art_eprj3_project,
)

__all__ = [
    "BuildProjectArtifacts",
    "CommandResult",
    "DoctorResult",
    "DocumentSummary",
    "EasyEDACliBridge",
    "Eprj3Project",
    "Eprj3Summary",
    "InvokeResult",
    "LAYER_IDS",
    "LogDocument",
    "LogRecord",
    "MM_PER_MIL",
    "STANDARD_2L_LAYERS",
    "SessionInfo",
    "apply_enig_qr_to_card",
    "build_art_eprj3_project",
    "generate_record_id",
    "mil_to_mm",
    "mm_to_mil",
]
