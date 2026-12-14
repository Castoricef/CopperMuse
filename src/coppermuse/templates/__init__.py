"""Reusable functional micro-circuit & hardware templates (NFC glow, 24K ENIG QR)."""

from coppermuse.templates.enig_qr import (
    ECCLevel,
    ENIGQRConfig,
    ENIGQRPlacement,
    QRPolarity,
    encode_qr_matrix,
    generate_enig_qr_placement,
    stamp_enig_qr_onto_layers,
)
from coppermuse.templates.nfc_glow import (
    CoilPhysicsReport,
    ComponentSpec,
    ERCFinding,
    NFCERCReport,
    NFCGlowCircuit,
    NFCGlowConfig,
    TrackSegment,
    ViaSpec,
    estimate_spiral_inductance_uh,
    inject_nfc_circuit_into_eprj3,
    synthesize_nfc_glow_circuit,
    verify_nfc_circuit_erc,
)

__all__ = [
    "CoilPhysicsReport",
    "ComponentSpec",
    "ECCLevel",
    "ENIGQRConfig",
    "ENIGQRPlacement",
    "ERCFinding",
    "NFCERCReport",
    "NFCGlowCircuit",
    "NFCGlowConfig",
    "QRPolarity",
    "TrackSegment",
    "ViaSpec",
    "encode_qr_matrix",
    "estimate_spiral_inductance_uh",
    "generate_enig_qr_placement",
    "inject_nfc_circuit_into_eprj3",
    "stamp_enig_qr_onto_layers",
    "synthesize_nfc_glow_circuit",
    "verify_nfc_circuit_erc",
]
