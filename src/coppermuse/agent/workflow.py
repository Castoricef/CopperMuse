"""CopperMuseAgent: Multimodal planning, DFM/ERC/CLI verification, and visual self-healing loop."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from coppermuse.agent.prompts import (
    CRITIC_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    REPAIR_SYSTEM_PROMPT,
)
from coppermuse.agent.schemas import (
    AgentRunResult,
    ArtworkProfile,
    IterationRecord,
    PCBDesignPlan,
    PlanPatch,
    VisualCritique,
)
from coppermuse.config import ProviderName, CopperMuseSettings
from coppermuse.eda import (
    BuildProjectArtifacts,
    EasyEDACliBridge,
    apply_enig_qr_to_card,
    build_art_eprj3_project,
)
from coppermuse.llm import ImageInput, LLMMessage, ModelRouter
from coppermuse.templates import ENIGQRConfig, NFCGlowConfig, synthesize_nfc_glow_circuit
from coppermuse.vision import (
    DFMReport,
    JLCPCBProcessRules,
    KeepoutZone,
    LayerSeparationConfig,
    SeparatedCardResult,
    separate_card_layers,
)


def profile_artwork(image_path: str | Path, *, side: str = "front") -> ArtworkProfile:
    """Compute a fast quantitative visual profile of an artwork image."""
    img = Image.open(image_path).convert("RGBA")
    w, h = img.size
    arr = np.asarray(img, dtype=np.uint8)
    rgb = arr[..., :3].astype(np.float32) / 255.0
    alpha = arr[..., 3]

    transparent_ratio = float((alpha < 25).mean())
    opaque = alpha >= 25
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b

    gold_chroma = np.clip((np.minimum(r, g * 1.08) - b) * 2.2, 0.0, 1.0)
    not_green = np.clip((r - g * 0.80) * 3.5 + 0.65, 0.0, 1.0)
    gold_score = np.clip(0.35 * luma + 0.65 * (gold_chroma * not_green) * (0.45 + 0.55 * luma), 0.0, 1.0)

    gx = ndimage.sobel(luma, axis=1)
    gy = ndimage.sobel(luma, axis=0)
    edge_density = float((np.hypot(gx, gy) > 0.35).mean())

    mean_luma = float(luma[opaque].mean()) if np.any(opaque) else 0.0
    warm_gold_ratio = float((gold_score[opaque] >= 0.62).mean()) if np.any(opaque) else 0.0

    return ArtworkProfile(
        side="front" if side == "front" else "back",
        width_px=w,
        height_px=h,
        aspect_ratio=round(w / max(h, 1), 3),
        has_transparency=transparent_ratio > 0.02,
        transparent_ratio=round(transparent_ratio, 4),
        mean_luminance=round(mean_luma, 4),
        warm_gold_ratio=round(warm_gold_ratio, 4),
        edge_density=round(edge_density, 4),
    )


def _load_thumbnail_image_input(path: str | Path, *, max_dim: int = 768) -> ImageInput:
    """Resize artwork/preview cleanly to reduce multimodal token cost while preserving visual detail."""
    img = Image.open(path)
    if max(img.size) > max_dim:
        img = img.copy()
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return ImageInput.from_bytes(buf.getvalue(), mime_type="image/png", detail="auto")


def _apply_plan_patch(plan: PCBDesignPlan, patch: PlanPatch) -> PCBDesignPlan:
    """Safely apply validated LLM-proposed field updates onto a `PCBDesignPlan`."""
    valid_fields = set(PCBDesignPlan.model_fields.keys())
    current = plan.model_dump()
    for key, val in patch.changes.items():
        if key in valid_fields and val is not None:
            current[key] = val
    try:
        return PCBDesignPlan.model_validate(current)
    except Exception:  # noqa: BLE001
        # Apply fields individually so a single out-of-range field cannot discard valid fixes
        repaired = plan
        for key, val in patch.changes.items():
            if key not in valid_fields or val is None:
                continue
            try:
                repaired = PCBDesignPlan.model_validate({**repaired.model_dump(), key: val})
            except Exception:  # noqa: BLE001
                continue
        return repaired


class CopperMuseAgent:
    """Autonomous multimodal PCB design, verification, and self-healing Agent."""

    def __init__(
        self,
        router: ModelRouter | None = None,
        *,
        settings: CopperMuseSettings | None = None,
        eda_bridge: EasyEDACliBridge | None = None,
        planner_provider: ProviderName | None = None,
        reasoning_provider: ProviderName | None = None,
        critic_provider: ProviderName | None = None,
        rules: JLCPCBProcessRules | None = None,
    ) -> None:
        self.settings = settings or (router.settings if router is not None else CopperMuseSettings())
        self.router = router or ModelRouter(self.settings)
        self.eda_bridge = eda_bridge or EasyEDACliBridge(
            cli_bin=self.settings.lceda_cli_bin,
            timeout_ms=self.settings.lceda_timeout_ms,
        )
        self.planner_provider = planner_provider
        self.reasoning_provider = reasoning_provider
        self.critic_provider = critic_provider
        self.rules = rules or JLCPCBProcessRules.color_silk_enig_default()

    def _resolve_provider_for_node(self, node: str) -> ProviderName:
        if node == "planner":
            return self.planner_provider or self.settings.resolve_role_provider("vision")
        if node == "critic":
            return self.critic_provider or self.settings.resolve_role_provider("critic")
        return self.reasoning_provider or self.settings.resolve_role_provider("reasoning")

    def plan_design(
        self,
        *,
        user_prompt: str,
        front_image: str | Path,
        back_image: str | Path | None = None,
        project_name: str | None = None,
    ) -> PCBDesignPlan:
        """Stage 1: Inspect reference artwork + natural language requirement and produce `PCBDesignPlan`."""
        front_prof = profile_artwork(front_image, side="front")
        back_prof = profile_artwork(back_image, side="back") if back_image else None

        provider_name = self._resolve_provider_for_node("planner")
        adapter = self.router.get_provider(provider_name)

        images: list[ImageInput] = []
        if adapter.capabilities.supports_vision:
            images.append(_load_thumbnail_image_input(front_image))
            if back_image is not None:
                images.append(_load_thumbnail_image_input(back_image))

        user_payload = {
            "user_requirement": user_prompt,
            "requested_project_name": project_name,
            "has_back_artwork": back_image is not None,
            "front_artwork_profile": front_prof.model_dump(),
            "back_artwork_profile": back_prof.model_dump() if back_prof else None,
        }
        messages = [
            LLMMessage(role="system", content=PLANNER_SYSTEM_PROMPT),
            LLMMessage(
                role="user",
                content=(
                    "Analyze the reference artwork and user requirement below, then output a complete "
                    "`PCBDesignPlan` JSON:\n"
                    + json.dumps(user_payload, indent=2, ensure_ascii=False)
                ),
                images=images,
            ),
        ]

        plan, _ = self.router.complete_structured(
            messages,
            PCBDesignPlan,
            role="vision",
            provider=provider_name,
            temperature=0.1,
        )
        if project_name:
            plan = plan.model_copy(update={"project_name": project_name})
        return plan

    def _execute_plan(
        self,
        plan: PCBDesignPlan,
        *,
        front_image: Path,
        back_image: Path | None,
        output_dir: Path,
        dpi_override: int | None = None,
    ) -> tuple[SeparatedCardResult, BuildProjectArtifacts, Any]:
        """Stage 2: Deterministically synthesize layers, micro-circuits, QR, and `.eprj3`."""
        effective_dpi = dpi_override or plan.dpi

        nfc_circuit = None
        keepouts: list[KeepoutZone] = []
        if plan.enable_nfc_glow:
            nfc_cfg = NFCGlowConfig(
                board_width_mm=plan.board_width_mm,
                board_height_mm=plan.board_height_mm,
                coil_center_x_mm=plan.board_width_mm / 2.0,
                coil_center_y_mm=plan.board_height_mm * 0.42,
                coil_width_mm=min(plan.nfc_coil_width_mm, plan.board_width_mm - 12.0),
                coil_height_mm=min(plan.nfc_coil_height_mm, plan.board_height_mm - 18.0),
                coil_turns=plan.nfc_coil_turns,
                keepout_margin_mm=plan.nfc_keepout_margin_mm,
                led_color=plan.nfc_led_color,
            )
            nfc_circuit = synthesize_nfc_glow_circuit(nfc_cfg)
            # Only apply keepout masking during separation when `enforce_nfc_keepout=True`,
            # while DFM ALWAYS audits `nfc_circuit.keepout_zone` so disabled keepout is caught!
            if plan.enforce_nfc_keepout:
                keepouts.append(nfc_circuit.keepout_zone)

        top_cfg = LayerSeparationConfig(
            board_width_mm=plan.board_width_mm,
            board_height_mm=plan.board_height_mm,
            dpi=effective_dpi,
            outline_mode=plan.outline_mode,
            corner_radius_mm=plan.corner_radius_mm,
            soldermask_color=plan.soldermask_color,
            surface_finish=plan.surface_finish,
            color_silkscreen=plan.color_silkscreen,
            gold_strategy=plan.gold_strategy,
            gold_threshold=plan.gold_threshold,
            gold_max_coverage=plan.gold_max_coverage,
            add_gold_border=plan.add_gold_border,
            border_inset_mm=plan.border_inset_mm,
            border_width_mm=plan.border_width_mm,
            min_enig_feature_mm=plan.min_enig_feature_mm,
            min_soldermask_bridge_mm=plan.min_soldermask_bridge_mm,
            edge_clearance_mm=plan.edge_clearance_mm,
        )
        back_cfg = (
            top_cfg.model_copy(update={"gold_strategy": "none", "add_gold_border": False})
            if plan.enable_nfc_glow
            else top_cfg
        )

        # Always pass the mandatory NFC keepout zone to DFM auditing even if separation skipped it
        separated = separate_card_layers(
            front_image,
            back_image=back_image,
            config=top_cfg,
            back_config=back_cfg,
            rules=self.rules,
            keepouts=keepouts,
        )

        # If NFC glow is enabled but `enforce_nfc_keepout` was intentionally disabled (fault injection),
        # re-run DFM audit against the mandatory keepout so `COPPER_IN_KEEPOUT` is properly raised!
        if nfc_circuit is not None and not plan.enforce_nfc_keepout:
            from coppermuse.vision.dfm import SideLayerMasks, check_side_dfm, merge_dfm_reports

            audit_keepouts = [nfc_circuit.keepout_zone]
            top_silk_bool = np.asarray(separated.top.color_silk_rgba, dtype=np.uint8)[..., 3] > 20
            top_rep = check_side_dfm(
                meta=SideLayerMasks(
                    side="top",
                    board_width_mm=top_cfg.board_width_mm,
                    board_height_mm=top_cfg.board_height_mm,
                    dpi=float(top_cfg.dpi),
                    soldermask_color=top_cfg.soldermask_color,
                    surface_finish=top_cfg.surface_finish,
                    color_silkscreen=top_cfg.color_silkscreen,
                ),
                board_mask=separated.top.board_mask,
                enig_mask=separated.top.enig_mask,
                copper_mask=separated.top.copper_mask,
                silk_alpha_mask=top_silk_bool if top_cfg.color_silkscreen else None,
                rules=self.rules,
                keepouts=audit_keepouts,
            )
            separated.top.dfm_report = top_rep
            reps = [top_rep]
            if separated.bottom is not None:
                reps.append(separated.bottom.dfm_report)
            separated.dfm_report = merge_dfm_reports(reps)
            separated.keepouts = audit_keepouts

        qr_placement = None
        if plan.enable_enig_qr and plan.qr_payload:
            qr_cfg = ENIGQRConfig(
                payload=plan.qr_payload,
                ecc=plan.qr_ecc,
                center_x_mm=plan.board_width_mm / 2.0,
                center_y_mm=plan.board_height_mm * 0.48,
                module_size_mm=plan.qr_module_mm,
                quiet_zone_modules=4,
                polarity=plan.qr_polarity,
            )
            target_side = plan.qr_side if (back_image is not None or plan.qr_side == "top") else "top"
            separated, qr_placement = apply_enig_qr_to_card(
                separated,
                qr_cfg,
                target_side=target_side,
                rules=self.rules,
            )

        artifacts = build_art_eprj3_project(
            separated,
            output_dir=output_dir,
            project_name=plan.project_name,
            layers=2,
            nfc_circuit=nfc_circuit,
            qr_placement=qr_placement,
        )
        return separated, artifacts, nfc_circuit

    def _run_optional_cli_drc(self, project_dir: Path) -> tuple[bool, bool | None, str]:
        """Run official EasyEDA Pro `format validate` + headless PCB DRC when bridge is connected."""
        doc = self.eda_bridge.doctor()
        if not doc.connected:
            return False, None, doc.message

        # 1. Validate generated PCB source via official `lceda-pro format validate`
        pcb_file = project_dir / "pcb" / "PCB1.epcb2"
        if pcb_file.is_file():
            try:
                fval = self.eda_bridge.format_validate(pcb_file)
                if not fval.ok:
                    return True, False, f"format validate failed ({fval.error_count} errors): {fval.by_code}"
            except Exception:  # noqa: BLE001
                pass

        # 2. Open project `.eprj3` manifest headless, wait for project tree, open PCB, run DRC
        eprj3_files = sorted(project_dir.glob("*.eprj3"))
        open_target = eprj3_files[0] if eprj3_files else project_dir
        session = None
        try:
            session = self.eda_bridge.open_project(open_target, headless=True)
            # Ensure project tree & active PCB document are loaded before DRC
            prep = self.eda_bridge.open_first_pcb(session.session_id)
            if not prep.ok or not isinstance(prep.result, dict) or not prep.result.get("opened"):
                return True, False, prep.error or f"Failed to open PCB document: {prep.result}"
            drc = self.eda_bridge.run_drc(session.session_id, strict=False, detailed=True)
            passed = bool(drc.ok and (not isinstance(drc.result, dict) or drc.result.get("passed", True)))
            detail = drc.error or json.dumps(drc.result, ensure_ascii=False)
            return True, passed, detail
        except Exception as exc:  # noqa: BLE001
            return True, False, f"CLI DRC invocation failed: {exc}"
        finally:
            if session is not None:
                try:
                    self.eda_bridge.close_session(session.session_id, destroy=True)
                except Exception:  # noqa: BLE001
                    pass

    def critique_render(
        self,
        *,
        plan: PCBDesignPlan,
        dfm_report: DFMReport,
        artifacts: BuildProjectArtifacts,
    ) -> VisualCritique:
        """Stage 3B: Inspect rendered 4-up inspection sheets with the Multimodal Visual Critic."""
        provider_name = self._resolve_provider_for_node("critic")
        adapter = self.router.get_provider(provider_name)

        images: list[ImageInput] = []
        if adapter.capabilities.supports_vision:
            top_sheet = artifacts.top_assets.get("inspection_sheet")
            if top_sheet and Path(top_sheet).is_file():
                images.append(_load_thumbnail_image_input(top_sheet, max_dim=1024))
            bot_sheet = artifacts.bottom_assets.get("inspection_sheet")
            if bot_sheet and Path(bot_sheet).is_file():
                images.append(_load_thumbnail_image_input(bot_sheet, max_dim=1024))

        context = {
            "plan": plan.model_dump(),
            "dfm_passed": dfm_report.passed,
            "dfm_metrics": dfm_report.metrics,
            "dfm_violations": [v.model_dump() for v in dfm_report.violations],
            "pcb_record_counts": artifacts.pcb_record_counts,
        }
        messages = [
            LLMMessage(role="system", content=CRITIC_SYSTEM_PROMPT),
            LLMMessage(
                role="user",
                content=(
                    "Review the rendered PCB engineering inspection sheet(s) and quantitative metrics, "
                    "then output a `VisualCritique` JSON:\n"
                    + json.dumps(context, indent=2, ensure_ascii=False)
                ),
                images=images,
            ),
        ]

        critique, _ = self.router.complete_structured(
            messages,
            VisualCritique,
            role="critic",
            provider=provider_name,
            temperature=0.1,
        )
        return critique

    def repair_plan(
        self,
        *,
        plan: PCBDesignPlan,
        dfm_report: DFMReport,
        erc_findings: list[dict[str, Any]],
        cli_drc_detail: str,
        visual_critique: VisualCritique | None,
    ) -> PlanPatch:
        """Stage 4: Ask Reasoning Reflector to diagnose violations and emit a minimal `PlanPatch`."""
        provider_name = self._resolve_provider_for_node("reasoning")
        payload = {
            "current_plan": plan.model_dump(),
            "dfm_passed": dfm_report.passed,
            "dfm_violations": [v.model_dump() for v in dfm_report.violations],
            "dfm_metrics": dfm_report.metrics,
            "erc_findings": erc_findings,
            "cli_drc_detail": cli_drc_detail,
            "visual_critique": visual_critique.model_dump() if visual_critique else None,
        }
        messages = [
            LLMMessage(role="system", content=REPAIR_SYSTEM_PROMPT),
            LLMMessage(
                role="user",
                content=(
                    "Diagnose all DFM/ERC/visual issues below and output a `PlanPatch` JSON "
                    "to fix them cleanly:\n"
                    + json.dumps(payload, indent=2, ensure_ascii=False)
                ),
            ),
        ]
        patch, _ = self.router.complete_structured(
            messages,
            PlanPatch,
            role="reasoning",
            provider=provider_name,
            temperature=0.1,
        )
        return patch

    def run(
        self,
        *,
        user_prompt: str,
        front_image: str | Path,
        output_dir: str | Path,
        back_image: str | Path | None = None,
        project_name: str | None = None,
        max_iterations: int = 3,
        enable_visual_critic: bool = True,
        enable_cli_drc: bool = False,
        initial_plan_override: PCBDesignPlan | None = None,
        dpi_override: int | None = None,
    ) -> AgentRunResult:
        """Execute full Plan -> Synthesize -> Verify (DFM/ERC/CLI + Vision Critic) -> Repair loop."""
        front_path = Path(front_image)
        back_path = Path(back_image) if back_image is not None else None
        out_dir = Path(output_dir)

        plan = initial_plan_override or self.plan_design(
            user_prompt=user_prompt,
            front_image=front_path,
            back_image=back_path,
            project_name=project_name,
        )

        history: list[IterationRecord] = []
        last_artifacts: BuildProjectArtifacts | None = None
        converged = False

        for step in range(1, max(1, max_iterations) + 1):
            separated, artifacts, nfc_circuit = self._execute_plan(
                plan,
                front_image=front_path,
                back_image=back_path,
                output_dir=out_dir,
                dpi_override=dpi_override,
            )
            last_artifacts = artifacts

            dfm_rep = separated.dfm_report
            erc_passed = nfc_circuit.erc_report.passed if nfc_circuit is not None else None
            erc_findings = (
                [f.model_dump() for f in nfc_circuit.erc_report.findings]
                if nfc_circuit is not None
                else []
            )

            cli_checked = False
            cli_passed: bool | None = None
            cli_detail = ""
            if enable_cli_drc:
                cli_checked, cli_passed, cli_detail = self._run_optional_cli_drc(out_dir)

            hard_rules_ok = (
                dfm_rep.passed
                and (erc_passed is not False)
                and (cli_passed is not False)
            )

            visual_critique: VisualCritique | None = None
            if enable_visual_critic and hard_rules_ok:
                visual_critique = self.critique_render(
                    plan=plan,
                    dfm_report=dfm_rep,
                    artifacts=artifacts,
                )

            step_ok = hard_rules_ok and (visual_critique is None or visual_critique.approved)
            patch: PlanPatch | None = None
            if not step_ok and step < max_iterations:
                patch = self.repair_plan(
                    plan=plan,
                    dfm_report=dfm_rep,
                    erc_findings=erc_findings,
                    cli_drc_detail=cli_detail,
                    visual_critique=visual_critique,
                )

            history.append(
                IterationRecord(
                    iteration=step,
                    plan_snapshot=plan,
                    dfm_passed=dfm_rep.passed,
                    dfm_errors=dfm_rep.error_count,
                    dfm_warnings=dfm_rep.warning_count,
                    dfm_violation_codes=[v.code for v in dfm_rep.violations],
                    erc_passed=erc_passed,
                    cli_drc_checked=cli_checked,
                    cli_drc_passed=cli_passed,
                    cli_drc_detail=cli_detail,
                    visual_critique=visual_critique,
                    repair_patch=patch,
                    converged=step_ok,
                )
            )

            if step_ok:
                converged = True
                break
            if patch is not None:
                plan = _apply_plan_patch(plan, patch)

        assert last_artifacts is not None
        trace_path = out_dir / "agent_trace.json"
        result = AgentRunResult(
            success=converged,
            iterations_used=len(history),
            max_iterations=max_iterations,
            final_plan=plan,
            artifacts=last_artifacts,
            history=history,
            llm_usage_summary=self.router.usage_summary(),
            trace_file=str(trace_path),
        )
        trace_path.write_text(
            json.dumps(result.model_dump(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return result
