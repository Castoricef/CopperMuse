"""EasyEDA Pro CLI / MCP bridge and `.eprj3` project parser & writer."""

from silkforge.eda.cli_bridge import (
    CommandResult,
    DoctorResult,
    EasyEDACliBridge,
    InvokeResult,
    SessionInfo,
)
from silkforge.eda.eprj3 import (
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

__all__ = [
    "CommandResult",
    "DoctorResult",
    "DocumentSummary",
    "EasyEDACliBridge",
    "Eprj3Project",
    "Eprj3Summary",
    "InvokeResult",
    "LogDocument",
    "LogRecord",
    "MM_PER_MIL",
    "STANDARD_2L_LAYERS",
    "SessionInfo",
    "generate_record_id",
    "mil_to_mm",
    "mm_to_mil",
]
