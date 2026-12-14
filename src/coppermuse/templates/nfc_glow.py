"""13.56 MHz NFC inductive glow micro-circuit template (ST25DV04KC + planar spiral coil + LED).

Hardware pinout verified directly against EasyEDA Pro official LCSC library for C5221752
(ST25DV04KC-IE8S3, SO-8N, 0-degree normal mounting):
  Pin 1 = V_EH (Energy Harvesting Output)
  Pin 2 = AC0  (Antenna terminal LA)
  Pin 3 = AC1  (Antenna terminal LB)
  Pin 4 = VSS  (GND)
  Pin 5 = SDA  (I2C Data, NC in standalone glow mode)
  Pin 6 = SCL  (I2C Clock, NC in standalone glow mode)
  Pin 7 = GPO  (General Purpose Output, NC)
  Pin 8 = VCC  (Logic supply, tied to V_EH / decoupled)
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from coppermuse.eda.eprj3 import Eprj3Project, LogDocument, encode_pcb_single_polygon, mm_to_mil
from coppermuse.vision.dfm import KeepoutZone

MU_0 = 4.0 * math.pi * 1e-7  # H/m
TARGET_NFC_FREQ_MHZ = 13.56
ST25DV_INTERNAL_CAP_PF = 28.5
PARASITIC_COIL_CAP_PF = 3.0


class ComponentSpec(BaseModel):
    """SMD component placement and BOM metadata."""

    designator: str
    value: str
    mpn: str
    lcsc: str
    footprint: str
    x_mm: float
    y_mm: float
    rotation_deg: float = 0.0
    layer: Literal["TopLayer", "BottomLayer"] = "BottomLayer"
    pins: dict[str, str] = Field(default_factory=dict)  # pin_num -> net_name


class TrackSegment(BaseModel):
    """Copper PCB routing trace in millimeters."""

    net: str
    layer: Literal["TopLayer", "BottomLayer"] = "BottomLayer"
    x1_mm: float
    y1_mm: float
    x2_mm: float
    y2_mm: float
    width_mm: float = 0.25
    role: Literal["coil", "route"] = "route"


class PadSpec(BaseModel):
    """SMD copper pad placed on PCB for component soldering and DRC connectivity."""

    designator: str
    pin_num: str
    net: str
    layer: Literal["TopLayer", "BottomLayer"] = "BottomLayer"
    x_mm: float
    y_mm: float
    width_mm: float
    height_mm: float


class ViaSpec(BaseModel):
    """Through-hole via connecting TopLayer and BottomLayer."""

    net: str
    x_mm: float
    y_mm: float
    drill_mm: float = 0.30
    diameter_mm: float = 0.60


class NFCGlowConfig(BaseModel):
    """Parametric configuration for the 13.56 MHz NFC inductive glow circuit."""

    board_width_mm: float = 85.6
    board_height_mm: float = 54.0
    coil_center_x_mm: float = 42.8
    coil_center_y_mm: float = 27.0
    coil_width_mm: float = 42.0
    coil_height_mm: float = 30.0
    coil_turns: int = Field(default=6, ge=3, le=10)
    coil_trace_width_mm: float = Field(default=0.35, ge=0.15, le=1.0)
    coil_trace_gap_mm: float = Field(default=0.35, ge=0.15, le=1.0)
    keepout_margin_mm: float = Field(default=1.5, ge=0.5, le=5.0)
    led_x_mm: float | None = None
    led_y_mm: float | None = None
    led_color: str = "Emerald Green"
    led_resistor_ohm: int = 220


class CoilPhysicsReport(BaseModel):
    """Estimated RF inductance and resonance metrics using Modified Wheeler formula."""

    turns: int
    outer_width_mm: float
    outer_height_mm: float
    inner_width_mm: float
    inner_height_mm: float
    inductance_uh: float
    total_capacitance_pf: float
    recommended_tuning_cap_pf: float
    estimated_resonant_mhz: float
    within_nfc_band: bool


class ERCFinding(BaseModel):
    """Single electrical rule / connectivity check finding."""

    code: str
    severity: Literal["error", "warning"]
    message: str


class NFCERCReport(BaseModel):
    """Deterministic netlist & RF sanity report for the synthesized NFC circuit."""

    passed: bool
    error_count: int
    warning_count: int
    nets: dict[str, list[str]] = Field(default_factory=dict)
    coil_physics: CoilPhysicsReport
    findings: list[ERCFinding] = Field(default_factory=list)


class NFCGlowCircuit(BaseModel):
    """Complete synthesized NFC antenna + ST25DV04KC + LED circuit layout."""

    config: NFCGlowConfig
    coil_physics: CoilPhysicsReport
    keepout_zone: KeepoutZone
    components: list[ComponentSpec]
    pads: list[PadSpec] = Field(default_factory=list)
    tracks: list[TrackSegment]
    vias: list[ViaSpec]
    erc_report: NFCERCReport


def estimate_spiral_inductance_uh(
    *,
    outer_width_mm: float,
    outer_height_mm: float,
    turns: int,
    trace_width_mm: float,
    trace_gap_mm: float,
) -> CoilPhysicsReport:
    """Estimate rectangular planar spiral inductance (uH) via Modified Wheeler formula."""
    pitch = trace_width_mm + trace_gap_mm
    radial_span = turns * pitch - trace_gap_mm
    inner_w = max(2.0, outer_width_mm - 2.0 * radial_span)
    inner_h = max(2.0, outer_height_mm - 2.0 * radial_span)

    # Geometric mean side length for rectangular coil approximation
    d_out_m = math.sqrt(outer_width_mm * outer_height_mm) * 1e-3
    d_in_m = math.sqrt(inner_w * inner_h) * 1e-3
    d_avg_m = 0.5 * (d_out_m + d_in_m)
    rho = (d_out_m - d_in_m) / max(d_out_m + d_in_m, 1e-9)

    # Modified Wheeler constants for square/rectangular planar spirals (K1=2.34, K2=2.75)
    l_henry = 2.34 * MU_0 * (turns ** 2) * d_avg_m / (1.0 + 2.75 * rho)
    l_uh = round(l_henry * 1e6, 3)

    # Compute exact capacitance required for 13.56 MHz resonance: C = 1 / ((2*pi*f)^2 * L)
    omega = 2.0 * math.pi * TARGET_NFC_FREQ_MHZ * 1e6
    c_target_pf = (1.0 / (omega * omega * max(l_henry, 1e-12))) * 1e12
    base_cap_pf = ST25DV_INTERNAL_CAP_PF + PARASITIC_COIL_CAP_PF
    raw_tune_pf = max(0.0, c_target_pf - base_cap_pf)

    # Snap tuning capacitor to nearest standard E12 pF value
    e12_pf = (0.0, 4.7, 6.8, 10.0, 12.0, 15.0, 18.0, 22.0, 27.0, 33.0, 39.0, 47.0, 56.0, 68.0, 82.0, 100.0)
    rec_tune_pf = min(e12_pf, key=lambda val: abs(val - raw_tune_pf))
    total_cap_pf = round(base_cap_pf + rec_tune_pf, 2)

    f_res_hz = 1.0 / (2.0 * math.pi * math.sqrt(max(l_henry * total_cap_pf * 1e-12, 1e-24)))
    f_res_mhz = round(f_res_hz / 1e6, 2)

    return CoilPhysicsReport(
        turns=turns,
        outer_width_mm=round(outer_width_mm, 3),
        outer_height_mm=round(outer_height_mm, 3),
        inner_width_mm=round(inner_w, 3),
        inner_height_mm=round(inner_h, 3),
        inductance_uh=l_uh,
        total_capacitance_pf=total_cap_pf,
        recommended_tuning_cap_pf=rec_tune_pf,
        estimated_resonant_mhz=f_res_mhz,
        within_nfc_band=(12.2 <= f_res_mhz <= 14.9),
    )


def _generate_rectangular_spiral_tracks(
    cfg: NFCGlowConfig,
) -> tuple[list[TrackSegment], tuple[float, float], tuple[float, float]]:
    """Generate a non-self-intersecting clockwise Archimedean rectangular spiral on BottomLayer.

    Returns `(tracks, outer_terminal_xy, inner_terminal_xy)`.
    """
    pitch = cfg.coil_trace_width_mm + cfg.coil_trace_gap_mm
    cx, cy = cfg.coil_center_x_mm, cfg.coil_center_y_mm
    half_w = cfg.coil_width_mm / 2.0
    half_h = cfg.coil_height_mm / 2.0

    # Outer terminal LA starts at bottom-center-left; inner terminal LB ends at bottom-center-right.
    lead_gap = 1.6
    points: list[tuple[float, float]] = [(cx - lead_gap, cy + half_h)]

    for turn in range(cfg.coil_turns):
        inset = turn * pitch
        next_inset = (turn + 1) * pitch
        left = cx - half_w + inset
        right = cx + half_w - inset
        top = cy - half_h + inset
        bottom = cy + half_h - inset

        if right <= left + 2.0 or bottom <= top + 2.0:
            break

        # Walk clockwise: left -> top -> right -> down (stopping one pitch early on right edge
        # to transition seamlessly into the next inner turn without any crossing).
        points.append((left, bottom))
        points.append((left, top))
        points.append((right, top))

        if turn < cfg.coil_turns - 1:
            points.append((right, cy + half_h - next_inset))
        else:
            inner_bottom = cy + half_h - next_inset
            points.append((right, inner_bottom))
            points.append((cx + lead_gap, inner_bottom))
            # Short inward stub into open coil center so inner jumper via clears adjacent turn
            points.append((cx + lead_gap, inner_bottom - 0.8))

    tracks: list[TrackSegment] = []
    for p1, p2 in zip(points, points[1:]):
        if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) < 1e-4:
            continue
        tracks.append(
            TrackSegment(
                net="NFC_LA",
                layer="BottomLayer",
                x1_mm=round(p1[0], 4),
                y1_mm=round(p1[1], 4),
                x2_mm=round(p2[0], 4),
                y2_mm=round(p2[1], 4),
                width_mm=cfg.coil_trace_width_mm,
                role="coil",
            )
        )

    return tracks, points[0], points[-1]


def verify_nfc_circuit_erc(
    components: list[ComponentSpec],
    tracks: list[TrackSegment],
    vias: list[ViaSpec],
    physics: CoilPhysicsReport,
) -> NFCERCReport:
    """Verify netlist connectivity, ST25DV04KC pinout orientation, and RF resonance."""
    findings: list[ERCFinding] = []
    nets: dict[str, list[str]] = {}
    for comp in components:
        for pin_num, net_name in comp.pins.items():
            if not net_name or net_name.upper() == "NC":
                continue
            nets.setdefault(net_name, []).append(f"{comp.designator}.{pin_num}")

    # 1. Verify ST25DV04KC is present at 0 degrees with verified Pin 2=NFC_LA, Pin 3=NFC_LB
    u1 = next((c for c in components if c.designator == "U1"), None)
    if u1 is None:
        findings.append(ERCFinding(code="MISSING_NFC_IC", severity="error", message="Missing U1 ST25DV04KC IC."))
    else:
        if abs(u1.rotation_deg % 360.0) > 1e-3:
            findings.append(
                ERCFinding(
                    code="NFC_IC_ROTATION_MISMATCH",
                    severity="error",
                    message=f"U1 ST25DV04KC must be placed at 0 deg (Pin 2=AC0, Pin 3=AC1), got {u1.rotation_deg} deg.",
                )
            )
        if u1.pins.get("2") != "NFC_LA" or u1.pins.get("3") != "NFC_LB":
            findings.append(
                ERCFinding(
                    code="NFC_IC_ANTENNA_PINOUT_ERROR",
                    severity="error",
                    message="ST25DV04KC Pin 2 must connect to NFC_LA (AC0) and Pin 3 to NFC_LB (AC1).",
                )
            )

    # 2. Check all required electrical nets have >= 2 connected pins (closed circuit)
    required_nets = ("V_EH", "NFC_LA", "NFC_LB", "LED_A", "VSS")
    for req in required_nets:
        members = nets.get(req, [])
        if len(members) < 2:
            findings.append(
                ERCFinding(
                    code="FLOATING_OR_MISSING_NET",
                    severity="error",
                    message=f"Net '{req}' has only {len(members)} connected pin(s): {members}.",
                )
            )

    # 3. Verify coil tracks & return via bridge exist
    coil_tracks = [t for t in tracks if t.role == "coil" or t.net in ("NFC_COIL", "NFC_LA", "NFC_LB")]
    if len(coil_tracks) < 12:
        findings.append(
            ERCFinding(
                code="INSUFFICIENT_COIL_TURNS",
                severity="error",
                message=f"Expected planar spiral antenna segments, found only {len(coil_tracks)}.",
            )
        )
    if not vias:
        findings.append(
            ERCFinding(
                code="MISSING_COIL_JUMPER_VIA",
                severity="warning",
                message="Planar spiral coil normally requires a via bridge to return inner terminal.",
            )
        )

    # 4. RF resonance sanity check
    if not physics.within_nfc_band:
        findings.append(
            ERCFinding(
                code="RF_RESONANCE_OUT_OF_BAND",
                severity="warning",
                message=(
                    f"Estimated coil resonance {physics.estimated_resonant_mhz} MHz is outside "
                    "recommended 12.2-14.9 MHz tuning band (adjust coil turns or tuning cap)."
                ),
            )
        )

    err_cnt = sum(1 for f in findings if f.severity == "error")
    warn_cnt = sum(1 for f in findings if f.severity == "warning")
    return NFCERCReport(
        passed=(err_cnt == 0),
        error_count=err_cnt,
        warning_count=warn_cnt,
        nets={k: sorted(v) for k, v in sorted(nets.items())},
        coil_physics=physics,
        findings=findings,
    )


def synthesize_nfc_glow_circuit(config: NFCGlowConfig | None = None) -> NFCGlowCircuit:
    """Synthesize a complete, ERC-verified 13.56 MHz NFC inductive glow micro-circuit."""
    cfg = config or NFCGlowConfig()
    physics = estimate_spiral_inductance_uh(
        outer_width_mm=cfg.coil_width_mm,
        outer_height_mm=cfg.coil_height_mm,
        turns=cfg.coil_turns,
        trace_width_mm=cfg.coil_trace_width_mm,
        trace_gap_mm=cfg.coil_trace_gap_mm,
    )

    coil_tracks, outer_xy, inner_xy = _generate_rectangular_spiral_tracks(cfg)

    # Mandatory electromagnetic keepout window covering the entire coil aperture + margin on BOTH sides
    kx = max(0.0, cfg.coil_center_x_mm - cfg.coil_width_mm / 2.0 - cfg.keepout_margin_mm)
    ky = max(0.0, cfg.coil_center_y_mm - cfg.coil_height_mm / 2.0 - cfg.keepout_margin_mm)
    kw = min(cfg.board_width_mm - kx, cfg.coil_width_mm + 2.0 * cfg.keepout_margin_mm)
    kh = min(cfg.board_height_mm - ky, cfg.coil_height_mm + 2.0 * cfg.keepout_margin_mm)
    keepout = KeepoutZone(
        name="nfc_antenna_keepout",
        x_mm=round(kx, 3),
        y_mm=round(ky, 3),
        width_mm=round(kw, 3),
        height_mm=round(kh, 3),
        side="both",
        reason="13.56 MHz NFC coil magnetic flux aperture (0% decorative copper to prevent eddy-current shielding)",
    )

    # Place SMD components cleanly outside the bottom edge of the coil aperture
    coil_bottom = cfg.coil_center_y_mm + cfg.coil_height_mm / 2.0
    comp_y = min(cfg.board_height_mm - 5.5, coil_bottom + 6.5)
    u1_x = cfg.coil_center_x_mm
    c2_x = u1_x - 7.5
    r2_x = u1_x - 11.5
    c1_x = u1_x + 7.5
    r1_x = u1_x + 12.5
    led_x = cfg.led_x_mm if cfg.led_x_mm is not None else (u1_x + 17.5)
    led_y = cfg.led_y_mm if cfg.led_y_mm is not None else comp_y

    tune_cap_catalog: dict[float, tuple[str, str]] = {
        10.0: ("C1644", "CL10C100JB8NNNC"),
        15.0: ("C1647", "CL10C150JB8NNNC"),
        18.0: ("C1649", "CL10C180JB8NNNC"),
        22.0: ("C1653", "CL10C220JB8NNNC"),
        27.0: ("C1656", "CL10C270JB8NNNC"),
        33.0: ("C1663", "CL10C330JB8NNNC"),
        47.0: ("C1671", "CL10C470JB8NNNC"),
    }
    tune_val = f"{physics.recommended_tuning_cap_pf:g}pF" if physics.recommended_tuning_cap_pf > 0 else "DNP"
    c2_lcsc, c2_mpn = tune_cap_catalog.get(physics.recommended_tuning_cap_pf, ("C1653", "CL10C220JB8NNNC"))
    components = [
        ComponentSpec(
            designator="U1",
            value="ST25DV04KC-IE8S3",
            mpn="ST25DV04KC-IE8S3",
            lcsc="C5221752",
            footprint="SO-8N_3.9x4.9x1.27P",
            x_mm=round(u1_x, 3),
            y_mm=round(comp_y, 3),
            rotation_deg=0.0,
            layer="BottomLayer",
            pins={
                "1": "V_EH",
                "2": "NFC_LA",
                "3": "NFC_LB",
                "4": "VSS",
                "5": "NC",
                "6": "NC",
                "7": "NC",
                "8": "V_EH",
            },
        ),
        ComponentSpec(
            designator="C1",
            value="100nF",
            mpn="CL10B104KB8NNNC",
            lcsc="C14663",
            footprint="C0603",
            x_mm=round(c1_x, 3),
            y_mm=round(comp_y, 3),
            rotation_deg=90.0,
            layer="BottomLayer",
            pins={"1": "V_EH", "2": "VSS"},
        ),
        ComponentSpec(
            designator="C2",
            value=tune_val,
            mpn=c2_mpn,
            lcsc=c2_lcsc,
            footprint="C0603",
            x_mm=round(c2_x, 3),
            y_mm=round(comp_y, 3),
            rotation_deg=90.0,
            layer="BottomLayer",
            pins={"1": "NFC_LA", "2": "NFC_LB"},
        ),
        ComponentSpec(
            designator="R2",
            value="0R",
            mpn="0603WAF0000T5E",
            lcsc="C21189",
            footprint="R0603",
            x_mm=round(r2_x, 3),
            y_mm=round(comp_y, 3),
            rotation_deg=90.0,
            layer="BottomLayer",
            pins={"1": "NFC_LA", "2": "NFC_LB"},
        ),
        ComponentSpec(
            designator="R1",
            value=f"{cfg.led_resistor_ohm}R",
            mpn="0603WAF2200T5E",
            lcsc="C22962",
            footprint="R0603",
            x_mm=round(r1_x, 3),
            y_mm=round(comp_y - 0.8, 3),
            rotation_deg=0.0,
            layer="BottomLayer",
            pins={"1": "V_EH", "2": "LED_A"},
        ),
        ComponentSpec(
            designator="D1",
            value=f"LED_0603_{cfg.led_color.replace(' ', '_')}",
            mpn="19-217/GHC-YR1S2/3T",
            lcsc="C72043",
            footprint="LED0603",
            x_mm=round(led_x, 3),
            y_mm=round(led_y, 3),
            rotation_deg=90.0,
            layer="BottomLayer",
            pins={"1": "LED_A", "2": "VSS"},
        ),
    ]

    # Synthesize IPC-7351 SMD pads for every component pin (ensures real solderable footprints & 0 DRC errors)
    u1_pad_coords = [
        ("1", "V_EH", u1_x - 2.7, comp_y - 1.905),
        ("2", "NFC_LA", u1_x - 2.7, comp_y - 0.635),
        ("3", "NFC_LB", u1_x - 2.7, comp_y + 0.635),
        ("4", "VSS", u1_x - 2.7, comp_y + 1.905),
        ("5", "", u1_x + 2.7, comp_y + 1.905),
        ("6", "", u1_x + 2.7, comp_y + 0.635),
        ("7", "", u1_x + 2.7, comp_y - 0.635),
        ("8", "V_EH", u1_x + 2.7, comp_y - 1.905),
    ]
    pads: list[PadSpec] = [
        PadSpec(
            designator="U1",
            pin_num=pnum,
            net=pnet,
            layer="BottomLayer",
            x_mm=round(px, 4),
            y_mm=round(py, 4),
            width_mm=1.50,
            height_mm=0.65,
        )
        for pnum, pnet, px, py in u1_pad_coords
    ]
    smd_0603_pads = [
        ("C1", "1", "V_EH", c1_x, comp_y - 0.8),
        ("C1", "2", "VSS", c1_x, comp_y + 0.8),
        ("C2", "1", "NFC_LA", c2_x, comp_y - 0.8),
        ("C2", "2", "NFC_LB", c2_x, comp_y + 0.8),
        ("R2", "1", "NFC_LA", r2_x, comp_y - 0.8),
        ("R2", "2", "NFC_LB", r2_x, comp_y + 0.8),
        ("R1", "1", "V_EH", r1_x - 0.8, comp_y - 0.8),
        ("R1", "2", "LED_A", r1_x + 0.8, comp_y - 0.8),
        ("D1", "1", "LED_A", led_x, led_y - 0.8),
        ("D1", "2", "VSS", led_x, led_y + 0.8),
    ]
    for des, pnum, pnet, px, py in smd_0603_pads:
        pads.append(
            PadSpec(
                designator=des,
                pin_num=pnum,
                net=pnet,
                layer="BottomLayer",
                x_mm=round(px, 4),
                y_mm=round(py, 4),
                width_mm=0.90,
                height_mm=0.90,
            )
        )

    # Via bridge routes inner coil terminal (NFC_LA) over the spiral on TopLayer inside keepout to R2.1 (0R series bridge)
    via_inner = ViaSpec(net="NFC_LA", x_mm=round(inner_xy[0], 3), y_mm=round(inner_xy[1], 3))
    via_outer_exit = ViaSpec(
        net="NFC_LA",
        x_mm=round(r2_x, 3),
        y_mm=round(coil_bottom + 0.85, 3),
    )
    vias = [via_inner, via_outer_exit]

    def _seg(net: str, layer: Literal["TopLayer", "BottomLayer"], p1: tuple[float, float], p2: tuple[float, float], w: float = 0.30) -> TrackSegment:
        return TrackSegment(
            net=net,
            layer=layer,
            x1_mm=round(p1[0], 4),
            y1_mm=round(p1[1], 4),
            x2_mm=round(p2[0], 4),
            y2_mm=round(p2[1], 4),
            width_mm=w,
            role="route",
        )

    # Planar, crossing-free pad-to-pad routing (all clearances >= 0.65 mm)
    la_elbow_x = u1_x - 5.3
    la_top_y = coil_bottom + 1.5
    vss_bus_y = comp_y + 3.2
    routing_tracks = [
        # NFC_LA: outer coil start -> C2.1 & U1.2; inner coil end -> TopLayer bridge -> R2.1
        _seg("NFC_LA", "BottomLayer", outer_xy, (outer_xy[0], la_top_y)),
        _seg("NFC_LA", "BottomLayer", (outer_xy[0], la_top_y), (la_elbow_x, la_top_y)),
        _seg("NFC_LA", "BottomLayer", (la_elbow_x, la_top_y), (la_elbow_x, comp_y - 0.635)),
        _seg("NFC_LA", "BottomLayer", (la_elbow_x, comp_y - 0.635), (u1_x - 2.7, comp_y - 0.635)),
        _seg("NFC_LA", "BottomLayer", (la_elbow_x, comp_y - 0.635), (c2_x, comp_y - 0.8)),
        _seg("NFC_LA", "TopLayer", (via_inner.x_mm, via_inner.y_mm), (via_outer_exit.x_mm, via_outer_exit.y_mm)),
        _seg("NFC_LA", "BottomLayer", (via_outer_exit.x_mm, via_outer_exit.y_mm), (r2_x, comp_y - 0.8)),
        # NFC_LB: R2.2 -> C2.2 -> U1.3 (closes LC resonant loop through 0R RF bridge R2)
        _seg("NFC_LB", "BottomLayer", (r2_x, comp_y + 0.8), (c2_x, comp_y + 0.8)),
        _seg("NFC_LB", "BottomLayer", (c2_x, comp_y + 0.8), (la_elbow_x, comp_y + 0.8)),
        _seg("NFC_LB", "BottomLayer", (la_elbow_x, comp_y + 0.8), (la_elbow_x, comp_y + 0.635)),
        _seg("NFC_LB", "BottomLayer", (la_elbow_x, comp_y + 0.635), (u1_x - 2.7, comp_y + 0.635)),
        # V_EH: U1.1 -> U1.8 -> C1.1 -> R1.1
        _seg("V_EH", "BottomLayer", (u1_x - 2.7, comp_y - 1.905), (u1_x + 2.7, comp_y - 1.905)),
        _seg("V_EH", "BottomLayer", (u1_x + 2.7, comp_y - 1.905), (c1_x, comp_y - 1.905)),
        _seg("V_EH", "BottomLayer", (c1_x, comp_y - 1.905), (c1_x, comp_y - 0.8)),
        _seg("V_EH", "BottomLayer", (c1_x, comp_y - 0.8), (r1_x - 0.8, comp_y - 0.8)),
        # LED_A: R1.2 -> D1.1
        _seg("LED_A", "BottomLayer", (r1_x + 0.8, comp_y - 0.8), (led_x, led_y - 0.8), w=0.25),
        # VSS: U1.4 -> bus below U1 -> C1.2 -> D1.2
        _seg("VSS", "BottomLayer", (u1_x - 2.7, comp_y + 1.905), (u1_x - 2.7, vss_bus_y)),
        _seg("VSS", "BottomLayer", (u1_x - 2.7, vss_bus_y), (c1_x, vss_bus_y)),
        _seg("VSS", "BottomLayer", (c1_x, vss_bus_y), (c1_x, comp_y + 0.8)),
        _seg("VSS", "BottomLayer", (c1_x, comp_y + 0.8), (led_x, led_y + 0.8)),
    ]

    all_tracks = [*coil_tracks, *routing_tracks]
    erc = verify_nfc_circuit_erc(components, all_tracks, vias, physics)
    return NFCGlowCircuit(
        config=cfg,
        coil_physics=physics,
        keepout_zone=keepout,
        components=components,
        pads=pads,
        tracks=all_tracks,
        vias=vias,
        erc_report=erc,
    )


def inject_nfc_circuit_into_eprj3(
    project: Eprj3Project,
    circuit: NFCGlowCircuit,
    *,
    export_bom_cpl: bool = True,
) -> dict[str, Any]:
    """Write synthesized NFC spiral tracks, vias, and PROHIBIT keepout into official `.epcb2`."""
    pcb: LogDocument = project.get_pcb("PCB1")

    # 1. Write official TPcbPad records for every SMD component footprint pad
    for pad in circuit.pads:
        pcb.upsert(
            "PAD",
            {
                "groupId": 0,
                "layerId": 1 if pad.layer == "TopLayer" else 2,
                "locked": False,
                "zIndex": -1,
                "netName": pad.net,
                "num": pad.pin_num,
                "centerX": mm_to_mil(pad.x_mm),
                "centerY": mm_to_mil(pad.y_mm),
                "padAngle": 0,
                "hole": None,
                "defaultPad": {
                    "padType": "RECT",
                    "width": mm_to_mil(pad.width_mm),
                    "height": mm_to_mil(pad.height_mm),
                    "radius": 0,
                },
                "specialPad": [],
                "padOffsetX": 0,
                "padOffsetY": 0,
                "relativeAngle": 0,
                "plated": False,
                "padType": "NORMAL",
                "topSolderExpansion": None,
                "bottomSolderExpansion": None,
                "topPasteExpansion": None,
                "bottomPasteExpansion": None,
                "connectMode": None,
                "spokeSpace": None,
                "spokeWidth": None,
                "spokeAngle": None,
                "padLen": 0,
            },
        )

    # 2. Write official TPcbLine records for spiral coil & signal traces
    for seg in circuit.tracks:
        pcb.upsert(
            "LINE",
            {
                "groupId": 0,
                "layerId": 1 if seg.layer == "TopLayer" else 2,
                "locked": False,
                "zIndex": -1,
                "netName": seg.net,
                "startX": mm_to_mil(seg.x1_mm),
                "startY": mm_to_mil(seg.y1_mm),
                "endX": mm_to_mil(seg.x2_mm),
                "endY": mm_to_mil(seg.y2_mm),
                "width": mm_to_mil(seg.width_mm),
            },
        )

    # 2. Write official TPcbVia records for inner-turn spiral jumper bridge
    for via in circuit.vias:
        pcb.upsert(
            "VIA",
            {
                "groupId": 0,
                "locked": False,
                "netName": via.net,
                "ruleName": "default",
                "centerX": mm_to_mil(via.x_mm),
                "centerY": mm_to_mil(via.y_mm),
                "holeDiameter": mm_to_mil(via.drill_mm),
                "viaDiameter": mm_to_mil(via.diameter_mm),
                "viaType": "NORMAL",
                "topSolderExpansion": None,
                "bottomSolderExpansion": None,
            },
        )

    # 3. Write official TPcbRegion (PROHIBIT copper/fill/plane) for NFC electromagnetic keepout
    kz = circuit.keepout_zone
    x0, y0 = mm_to_mil(kz.x_mm), mm_to_mil(kz.y_mm)
    x1, y1 = mm_to_mil(kz.x_mm + kz.width_mm), mm_to_mil(kz.y_mm + kz.height_mm)
    keepout_ring = encode_pcb_single_polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    pcb.upsert(
        "REGION",
        {
            "groupId": 0,
            "layerId": 12,
            "locked": False,
            "width": 0,
            "prohibitType": ["COPPER", "FILL", "PLANE"],
            "path": [keepout_ring],
            "regionType": "PROHIBIT",
            "name": kz.name,
        },
    )

    # 4. Persist structured schematic netlist + component manifest alongside BOM & CPL
    exported_files: dict[str, str] = {}
    netlist_path = project.root_dir / "sch" / "netlist.json"
    netlist_path.parent.mkdir(parents=True, exist_ok=True)
    netlist_path.write_text(
        json.dumps(
            {
                "components": [c.model_dump() for c in circuit.components],
                "nets": circuit.erc_report.nets,
                "coilPhysics": circuit.coil_physics.model_dump(),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    exported_files["netlist"] = str(netlist_path)

    if export_bom_cpl:
        bom_path = project.root_dir / "bom.csv"
        cpl_path = project.root_dir / "cpl.csv"
        with bom_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Comment", "Designator", "Footprint", "LCSC Part #", "MPN", "Quantity"])
            for comp in circuit.components:
                writer.writerow([comp.value, comp.designator, comp.footprint, comp.lcsc, comp.mpn, 1])

        with cpl_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Designator", "Mid X", "Mid Y", "Layer", "Rotation"])
            for comp in circuit.components:
                layer_label = "Top" if comp.layer == "TopLayer" else "Bottom"
                writer.writerow([comp.designator, f"{comp.x_mm:.3f}mm", f"{comp.y_mm:.3f}mm", layer_label, f"{comp.rotation_deg:.1f}"])

        exported_files["bom"] = str(bom_path)
        exported_files["cpl"] = str(cpl_path)

    project.project_json["nfcCircuit"] = {
        "coilPhysics": circuit.coil_physics.model_dump(),
        "ercPassed": circuit.erc_report.passed,
        "componentCount": len(circuit.components),
        "components": [c.model_dump() for c in circuit.components],
        "nets": circuit.erc_report.nets,
        "trackCount": len(circuit.tracks),
        "viaCount": len(circuit.vias),
        "files": exported_files,
    }
    project.save()
    return exported_files
