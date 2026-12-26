"""Full-Scope Closed-Loop Multimodal Visual QA Critic & Self-Repair Agent for MangaFlowStudio.

Audits and repairs visual consistency across ALL 4 commercial manga domains (never face-only!):
  1. `face_head`: Eye color / heterochromia (`eye_color_bleed`), small-face 16x16 VAE latent starvation
     (`small_face_distortion`), hair silhouette, unwanted headwear (`accessory_hallucination`), gaze direction.
  2. `body_cybernetics`: Canonical mechanical/cybernetic anatomy fidelity — e.g. porcelain-skin neck with
     narrow vertical throat seam & single cyan LED vs drifted solid pitch-black cybernetic turtleneck
     (`cybernetic_neck_drift`), matte antique-brass elbow/wrist hinges vs drifted glowing neon cyan rings
     or armored black robot hands (`cybernetic_joint_drift`), limb anatomy (`anatomy_error`).
  3. `costume_props`: Outfit silhouette, collar bow vs jewel brooch (`costume_drift`), skirt length,
     signature accessories (vintage brass wristwatch, bionic eye, holo headband), key scene props.
  4. `scene_environment` & `artifact_hygiene`: Cross-panel same-location lighting/color-temperature
     continuity (`scene_palette_drift` comparing current panel vs previous same-location panel),
     architectural/prop continuity, and AI pseudo-text/watermark hygiene (`artifact_hygiene`).

Works in 3 seamless modes:
  - Deterministic zero-cost pixel/colorimetric analyzers (HSV eye-bleed, dark cyber-neck fill ratio,
    unauthorized neon-cyan joint glow, cross-panel ambient luminance/temperature drift, small-face size).
  - Autonomous Multimodal VLM Critic (OpenAI-compat / Ollama Qwen-VL / Gemini Vision) inspecting
    `[Current Panel + Previous Same-Scene Panel + Character Ref Sheets + 4-Domain Rubric]`.
  - External Multimodal Agent via Unified Command Bus / MCP (`panel_visual_qa`, `panel_auto_repair`,
    `page_visual_qa`) with strict `max_rounds` cap and automatic version rollback on regression!
"""

from __future__ import annotations

import base64
import colorsys
import io
import json
import logging
import random
import re
import time
from pathlib import Path
from typing import Any, Literal

import aiohttp
import numpy as np
from PIL import Image, ImageDraw

from .continuity_engine import (
    classify_character_sleeve_in_prompt,
    classify_prompt_sleeve_regime,
    extract_character_sleeve_lock,
)
from .panel_ops import (
    _ensure_baseline_v1_archived,
    _pil_to_data_url,
    _resolve_character_portrait_ref,
    execute_panel_operation,
    refine_panel_character_face,
)
from .project_service import (
    _file_url_for,
    _read_json,
    _resolve_project_dir,
    _write_json,
    get_panel_generation_params,
    load_workbench_meta,
    resolve_project_asset,
    rollback_panel_version,
    save_workbench_panel_params,
)


def _health_level_for_score(score: int) -> str:
    if score >= 90:
        return "green"
    if score >= 75:
        return "amber"
    return "red"

LOGGER = logging.getLogger("mangaflow_studio.visual_qa")

AuditDomain = Literal[
    "face_head",
    "body_cybernetics",
    "costume_props",
    "scene_environment",
    "artifact_hygiene",
]
DefectType = Literal[
    "eye_color_bleed",
    "accessory_hallucination",
    "cybernetic_neck_drift",
    "cybernetic_joint_drift",
    "costume_drift",
    "sleeve_outfit_drift",
    "small_face_distortion",
    "anatomy_error",
    "arm_anatomy_error",
    "gaze_drift",
    "scene_palette_drift",
    "scene_prop_drift",
    "text_artifact",
    "style_drift",
    "style_realism_drift",
    "skin_tone_drift",
    "gender_presentation_drift",
    "foreground_translucency_bleed",
    "blank_or_low_entropy_panel",
    "monochrome_color_bleed",
    "ai_baked_text_or_bubble",
    "corner_watermark_artifact",
    "source_structure_mismatch",
    "source_aspect_drift",
    "other",
]
RepairStrategy = Literal[
    "localized_inpaint",
    "localized_inpaint_charref",
    "face_detailer",
    "full_panel_rerender",
]

_SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3}

_DEFECT_TO_DOMAIN: dict[str, str] = {
    "eye_color_bleed": "face_head",
    "accessory_hallucination": "face_head",
    "small_face_distortion": "face_head",
    "gaze_drift": "face_head",
    "cybernetic_neck_drift": "body_cybernetics",
    "cybernetic_joint_drift": "body_cybernetics",
    "anatomy_error": "body_cybernetics",
    "arm_anatomy_error": "body_cybernetics",
    "costume_drift": "costume_props",
    "sleeve_outfit_drift": "costume_props",
    "scene_palette_drift": "scene_environment",
    "scene_prop_drift": "scene_environment",
    "text_artifact": "artifact_hygiene",
    "style_drift": "artifact_hygiene",
    "style_realism_drift": "artifact_hygiene",
    "skin_tone_drift": "face_head",
    "gender_presentation_drift": "face_head",
    "foreground_translucency_bleed": "artifact_hygiene",
    "blank_or_low_entropy_panel": "artifact_hygiene",
    "monochrome_color_bleed": "scene_environment",
    "ai_baked_text_or_bubble": "artifact_hygiene",
    "corner_watermark_artifact": "artifact_hygiene",
    "source_structure_mismatch": "scene_environment",
    "source_aspect_drift": "scene_environment",
    "other": "artifact_hygiene",
}

_DARK_EYE_CUES = re.compile(
    r"深褐|褐灰|深灰褐|黑眸|黑眼|深棕|茶色|炭黑|暗褐|dark\s+brown|brown[\s-]*grey|grey[\s-]*brown|dark\s+eyes|black\s+eyes|chestnut",
    re.I,
)
_BLUE_EYE_CUES = re.compile(
    r"冰蓝|浅蓝|蓝眼|蓝眸|青眸|ice[\s-]*blue|pale\s+blue|blue\s+eyes|cyan\s+eyes|azure\s+eyes",
    re.I,
)
_RED_EYE_CUES = re.compile(r"红眸|红眼|赤瞳|crimson\s+eyes|red\s+eyes", re.I)

_PORCELAIN_SEAM_NECK_CUES = re.compile(
    r"(?:颈窝.*接缝|颈窝.*指示灯|细微暗灰接缝|porcelain.*neck.*seam|skin\s+neck.*seam)",
    re.I,
)
_MATTE_BRASS_JOINT_CUES = re.compile(
    r"(?:磨砂黄铜|复古黄铜|黄铜机械关节|antique\s+(?:matte[\s-]*)?brass.*joint|brass.*elbow)",
    re.I,
)
_TIME_JUMP_CUES = re.compile(
    r"五十年后|几十年后|多年后|次日|第二天|翌晨|回忆|闪回|十二岁|十四岁|十五岁|flashback|years?\s+later|next\s+morning",
    re.I,
)
_NON_DIEGETIC_CUTAWAY_CUES = re.compile(
    r"脑海浮现|脑海里|脑中浮现|广告里|全息广告|幻想|想象中|梦境|梦里|电视画面|屏幕里|记忆闪回|"
    r"cutaway|commercial|advertisement|hologram\s+ad|fantasy|imagination|daydream|dream\s+sequence|tv\s+screen",
    re.I,
)


def _is_non_diegetic_cutaway(panel: dict[str, Any] | None) -> bool:
    if not isinstance(panel, dict):
        return False
    text = f"{panel.get('beat_summary') or ''} {panel.get('scene_environment_lock') or ''}"
    return bool(_NON_DIEGETIC_CUTAWAY_CUES.search(text))


def _infer_expected_eye_color(head_text: str, palette_text: str = "") -> str:
    combined = f"{head_text} {palette_text}"
    if _BLUE_EYE_CUES.search(combined):
        return "blue"
    if _RED_EYE_CUES.search(combined):
        return "red"
    if _DARK_EYE_CUES.search(combined):
        return "dark_brown_grey"
    return "unspecified"


def build_character_visual_rubric(
    manifest: dict[str, Any],
    panel: dict[str, Any],
    project_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Compile a full-body per-character visual consistency rubric (face, neck/cybernetics, joints, costume) from `manifest.json`."""
    cmap = {
        str(c.get("id") or ""): c
        for c in (manifest.get("characters") or [])
        if isinstance(c, dict)
    }
    char_states = panel.get("character_states") if isinstance(panel.get("character_states"), dict) else {}
    rubric: list[dict[str, Any]] = []

    for cid in (panel.get("character_ids") or []):
        ch = cmap.get(str(cid))
        if not ch:
            continue
        slots = ch.get("slots") if isinstance(ch.get("slots"), dict) else {}
        head = str(slots.get("head") or "")
        upper = str(slots.get("upper") or "")
        lower = str(slots.get("lower") or "")
        anchor = str(slots.get("signature_anchor") or "")
        palette = str(slots.get("canonical_palette") or "")
        all_slots = f"{head} {upper} {lower} {anchor} {palette}"
        expected_eye = _infer_expected_eye_color(head, palette)

        # Infer structured full-body cybernetic / mechanical invariants!
        has_porcelain_seam_neck = bool(_PORCELAIN_SEAM_NECK_CUES.search(all_slots))
        has_matte_brass_joints = bool(_MATTE_BRASS_JOINT_CUES.search(all_slots))
        has_clean_neck_lock = bool(
            re.search(r"洁净素净.*颈|素净.*脖颈|无颈缝|clean\s+(?:smooth\s+)?(?:porcelain[\s-]*)?neck", all_slots, re.I)
            or (has_matte_brass_joints and not has_porcelain_seam_neck)
        )
        cybernetics_spec: dict[str, Any] = {
            "neck_style": (
                "porcelain_skin_with_narrow_center_seam_and_single_cyan_dot"
                if has_porcelain_seam_neck
                else ("clean_porcelain_skin_neck" if has_clean_neck_lock else "standard")
            ),
            "joints_material": "antique_matte_brass_non_glowing" if has_matte_brass_joints else "standard",
            "hands_style": (
                "smooth_porcelain_human_hands_with_subtle_wrist_ring"
                if (has_matte_brass_joints and not re.search(r"机械左手|全机械臂|mechanical\s+left\s+hand", all_slots, re.I))
                else "per_reference"
            ),
        }

        forbidden: list[str] = []
        if not re.search(r"发箍|发带|头饰|headband|hairband|tiara", f"{head} {anchor}", re.I):
            forbidden.append("unwanted headband / hairband / crown ornament")
        if re.search(r"无泪痣|洁净", head):
            forbidden.append("tear mole under eye")
        if expected_eye == "dark_brown_grey":
            forbidden.append("blue or cyan eyes (cross-character eye-color bleed)")
        if has_porcelain_seam_neck:
            forbidden.append("solid pitch-black cybernetic neck / black choker / multiple throat LEDs (must stay porcelain skin on sides with ONLY one slim center vertical seam + single tiny cyan dot)")
        elif has_clean_neck_lock:
            forbidden.append("ANY neck seam, black choker, dark throat collar, vertical throat bar, or glowing cyan LED dot on the neck (neck must be 100% clean unadorned smooth pale porcelain skin)")
        if has_matte_brass_joints:
            forbidden.append("glowing neon cyan rings on elbow/shoulder joints, extra shoulder sockets, or black armored robot fingers (must stay compact matte antique-brass elbow/wrist caps + smooth porcelain forearms/hands)")

        sleeve_lock = extract_character_sleeve_lock(ch)
        if sleeve_lock["sleeve_length"] != "unspecified":
            forbidden.extend(sleeve_lock["forbidden_drifts"])
        forbidden.append("tangled/fused arms, disconnected forearms, extra elbows/joints, or impossible shoulder-to-wrist anatomy")

        ref_path = ""
        if project_dir is not None:
            try:
                rp, _ = _resolve_character_portrait_ref(project_dir, manifest, str(cid))
                ref_path = str(rp)
            except Exception:
                ref_path = str(ch.get("reference_sheet_path") or "")
        else:
            srefs = ch.get("state_reference_paths") if isinstance(ch.get("state_reference_paths"), dict) else {}
            ref_path = str(srefs.get("portrait") or ch.get("reference_sheet_path") or "")

        state_key = str(char_states.get(str(cid)) or "")
        state_desc = ""
        if state_key and isinstance(ch.get("state_variants"), dict):
            state_desc = str(ch["state_variants"].get(state_key) or "")

        rubric.append(
            {
                "char_id": str(cid),
                "name": str(ch.get("name") or cid),
                "age_appearance": str(ch.get("age_appearance") or ""),
                "expected_eye_color": expected_eye,
                "head_anchor": head[:220],
                "costume_anchor": f"{upper[:160]} | {lower[:120]}".strip(" |"),
                "wardrobe_sleeve_lock": {
                    "sleeve_length": sleeve_lock["sleeve_length"],
                    "label_zh": sleeve_lock["label_zh"],
                    "canonical_phrase": sleeve_lock["canonical_phrase"],
                    "forbidden_negative": sleeve_lock["forbidden_negative"],
                    "has_exposed_joints": sleeve_lock["has_exposed_joints"],
                },
                "signature_anchor": anchor[:220],
                "body_cybernetics_spec": cybernetics_spec,
                "active_state": state_key,
                "active_state_visual": state_desc[:200],
                "forbidden_drifts": forbidden,
                "ref_path": ref_path,
                "full_sheet_path": str(ch.get("reference_sheet_path") or ref_path),
            }
        )
    return rubric


def build_scene_visual_rubric(
    manifest: dict[str, Any],
    panel: dict[str, Any],
    prev_panel: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile scene, lighting, architecture & cross-panel continuity expectations for a panel."""
    loc_id = str(panel.get("location_id") or "").strip()
    lmap = {
        str(l.get("id") or ""): l
        for l in (manifest.get("locations") or [])
        if isinstance(l, dict)
    }
    loc = lmap.get(loc_id) or {}
    same_loc_prev = bool(
        prev_panel
        and loc_id
        and str(prev_panel.get("location_id") or "").strip() == loc_id
        and not _is_non_diegetic_cutaway(panel)
        and not _is_non_diegetic_cutaway(prev_panel)
        and not _TIME_JUMP_CUES.search(f"{panel.get('beat_summary') or ''} {prev_panel.get('beat_summary') or ''}")
    )
    return {
        "location_id": loc_id,
        "location_name": str(loc.get("name") or loc_id or ""),
        "expected_time_of_day": str(loc.get("time_of_day") or ""),
        "expected_lighting": str(loc.get("lighting") or ""),
        "architecture_and_props": str(loc.get("architecture_and_props") or ""),
        "scene_environment_lock": str(panel.get("scene_environment_lock") or ""),
        "prev_panel_id": str(prev_panel.get("id") or "") if same_loc_prev else "",
        "enforce_cross_panel_scene_match": same_loc_prev,
    }


# ============================================================================
# Deterministic Zero-Cost Multi-Domain Visual Analyzers
# ============================================================================

def _clamp_bbox_px(img: Image.Image, bbox_norm: list[float] | tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    w, h = img.size
    nx0, ny0, nx1, ny1 = [max(0.0, min(1.0, float(v))) for v in bbox_norm]
    x0 = max(0, min(w - 1, int(round(min(nx0, nx1) * w))))
    y0 = max(0, min(h - 1, int(round(min(ny0, ny1) * h))))
    x1 = max(x0 + 1, min(w, int(round(max(nx0, nx1) * w))))
    y1 = max(y0 + 1, min(h, int(round(max(ny0, ny1) * h))))
    return x0, y0, x1, y1


def measure_cyan_blue_bleed_in_region(
    img: Image.Image,
    bbox_norm: list[float] | tuple[float, float, float, float],
) -> dict[str, Any]:
    """Deterministic HSV colorimetric detector for blue/cyan iris color bleed inside a character's eye/face bbox."""
    w, h = img.size
    x0, y0, x1, y1 = _clamp_bbox_px(img, bbox_norm)
    crop = img.crop((x0, y0, x1, y1)).convert("RGB")
    cw, ch = crop.size
    px = crop.load()
    cyan_xs: list[int] = []
    cyan_ys: list[int] = []
    total = max(1, cw * ch)

    for yy in range(ch):
        for xx in range(cw):
            r, g, b = px[xx, yy]
            if b <= r + 18 or b < 78:
                continue
            hh, ss, vv = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
            deg = hh * 360.0
            if 175.0 <= deg <= 238.0 and ss >= 0.36 and vv >= 0.30:
                cyan_xs.append(x0 + xx)
                cyan_ys.append(y0 + yy)

    cyan_count = len(cyan_xs)
    cyan_ratio = cyan_count / float(total)
    cyan_bbox_norm: list[float] | None = None
    if cyan_count >= 18:
        cx0 = max(0, min(cyan_xs) - 18)
        cy0 = max(0, min(cyan_ys) - 18)
        cx1 = min(w, max(cyan_xs) + 18)
        cy1 = min(h, max(cyan_ys) + 18)
        cyan_bbox_norm = [
            round(cx0 / float(w), 4),
            round(cy0 / float(h), 4),
            round(cx1 / float(w), 4),
            round(cy1 / float(h), 4),
        ]

    return {
        "cyan_pixel_count": cyan_count,
        "cyan_ratio": round(cyan_ratio, 5),
        "has_cyan_bleed": cyan_count >= 35 and cyan_ratio >= 0.0018,
        "cyan_bbox_norm": cyan_bbox_norm,
    }


def measure_cybernetic_neck_drift(
    img: Image.Image,
    neck_bbox_norm: list[float] | tuple[float, float, float, float],
) -> dict[str, Any]:
    """Detect solid pitch-black mechanical neck/choker drift on characters designed with porcelain skin neck + thin vertical seam.

    Canonical `ref_elsa.png` neck composition: ~72-82% warm porcelain skin (`V >= 0.60`), only ~10-18% dark center stripe (`V < 0.28`).
    When MOSS drifts into a solid black cybernetic turtleneck/choker, dark pixel ratio jumps to 34-75%!
    """
    x0, y0, x1, y1 = _clamp_bbox_px(img, neck_bbox_norm)
    crop = img.crop((x0, y0, x1, y1)).convert("RGB")
    cw, ch = crop.size
    px = crop.load()
    total = max(1, cw * ch)
    dark_px = 0
    skin_px = 0
    cyan_led_px = 0

    for yy in range(ch):
        for xx in range(cw):
            r, g, b = px[xx, yy]
            hh, ss, vv = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
            deg = hh * 360.0
            if vv < 0.28 and max(r, g, b) < 74:
                dark_px += 1
            elif vv >= 0.56 and ss <= 0.36 and r >= b - 8:
                skin_px += 1
            if 162.0 <= deg <= 212.0 and ss >= 0.35 and vv >= 0.45:
                cyan_led_px += 1

    dark_ratio = dark_px / float(total)
    skin_ratio = skin_px / float(total)
    cyan_ratio = cyan_led_px / float(total)
    # Empirically calibrated against canonical porcelain-seam necks (`dark_ratio <= 0.06`) vs drifted black necks/chokers (`>= 0.15`),
    # plus strict `has_clean_neck_drift` for characters whose standing design removes fragile micro neck seams / throat LEDs!
    has_black_neck_drift = (dark_ratio >= 0.145) or (dark_ratio >= 0.12 and skin_ratio < 0.35) or (cyan_ratio >= 0.06)
    has_clean_neck_drift = (dark_ratio >= 0.045) or (cyan_led_px >= 6) or (cyan_ratio >= 0.0008)
    return {
        "dark_pixel_count": dark_px,
        "dark_ratio": round(dark_ratio, 4),
        "skin_ratio": round(skin_ratio, 4),
        "cyan_led_pixel_count": cyan_led_px,
        "cyan_led_ratio": round(cyan_ratio, 4),
        "has_black_neck_drift": has_black_neck_drift,
        "has_clean_neck_drift": has_clean_neck_drift,
    }


def measure_cybernetic_joint_glow_drift(
    img: Image.Image,
    joints_bbox_norm: list[float] | tuple[float, float, float, float],
) -> dict[str, Any]:
    """Detect unauthorized glowing neon-cyan LED rings or pitch-black armored hands on antique matte-brass joint characters."""
    x0, y0, x1, y1 = _clamp_bbox_px(img, joints_bbox_norm)
    crop = img.crop((x0, y0, x1, y1)).convert("RGB")
    cw, ch = crop.size
    px = crop.load()
    total = max(1, cw * ch)
    neon_cyan_px = 0
    heavy_black_px = 0

    for yy in range(ch):
        for xx in range(cw):
            r, g, b = px[xx, yy]
            hh, ss, vv = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
            deg = hh * 360.0
            if 162.0 <= deg <= 210.0 and ss >= 0.42 and vv >= 0.48:
                neon_cyan_px += 1
            elif vv < 0.20 and max(r, g, b) < 54:
                heavy_black_px += 1

    neon_ratio = neon_cyan_px / float(total)
    black_ratio = heavy_black_px / float(total)
    return {
        "neon_cyan_pixels": neon_cyan_px,
        "neon_cyan_ratio": round(neon_ratio, 5),
        "heavy_black_ratio": round(black_ratio, 4),
        "has_joint_drift": (neon_cyan_px >= 18 and neon_ratio >= 0.0010) or (black_ratio >= 0.14),
    }


def measure_sleeve_length_consistency(
    img: Image.Image,
    sleeve_bbox_norm: list[float] | tuple[float, float, float, float],
    expected_sleeve_length: str = "unspecified",
    *,
    prev_img: Image.Image | None = None,
    prev_sleeve_bbox_norm: list[float] | tuple[float, float, float, float] | None = None,
) -> dict[str, Any]:
    """Deterministic pixel analyzer checking forearm/sleeve skin-vs-fabric coverage against locked sleeve length
    and (optionally) comparing against the previous same-scene panel's forearm region.

    - `short_sleeved` / `sleeveless`: forearm region should expose warm porcelain/human skin (`skin_ratio >= 0.22`)
      rather than being covered in heavy sleeve fabric (`fabric_ratio >= 0.65`, `skin_ratio < 0.20`).
    - `long_sleeved`: forearm region should be covered by sleeve fabric (`skin_ratio < 0.54`).
    """
    def _analyze_zone(target_im: Image.Image, box: list[float] | tuple[float, float, float, float]) -> tuple[float, float, int]:
        x0, y0, x1, y1 = _clamp_bbox_px(target_im, box)
        crop = target_im.crop((x0, y0, x1, y1)).convert("RGB")
        if max(crop.size) > 160:
            crop.thumbnail((160, 160), Image.Resampling.BILINEAR)
        cw, ch = crop.size
        px = crop.load()
        total = max(1, cw * ch)
        skin_px = 0
        for yy in range(ch):
            for xx in range(cw):
                r, g, b = px[xx, yy]
                _, ss, vv = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
                if vv >= 0.52 and 0.04 <= ss <= 0.42 and (r - b) >= 6 and r >= g - 8:
                    skin_px += 1
        skin_r = skin_px / float(total)
        return skin_r, 1.0 - skin_r, total

    skin_ratio, fabric_ratio, _tot = _analyze_zone(img, sleeve_bbox_norm)
    exp = str(expected_sleeve_length or "unspecified").strip().lower()
    drift_reason = ""
    has_sleeve_drift = False

    if exp in ("short_sleeved", "sleeveless") and skin_ratio < 0.20 and fabric_ratio >= 0.65:
        has_sleeve_drift = True
        drift_reason = "forearm_covered_expected_bare"
    elif exp == "long_sleeved" and skin_ratio >= 0.54:
        has_sleeve_drift = True
        drift_reason = "forearm_bare_expected_long_sleeve"

    prev_skin_ratio: float | None = None
    delta_skin_ratio: float | None = None
    if prev_img is not None and prev_sleeve_bbox_norm is not None:
        pskin, _pfab, _ptot = _analyze_zone(prev_img, prev_sleeve_bbox_norm)
        prev_skin_ratio = round(pskin, 4)
        delta_skin_ratio = round(abs(skin_ratio - pskin), 4)
        if delta_skin_ratio >= 0.38:
            has_sleeve_drift = True
            if not drift_reason:
                drift_reason = "cross_panel_same_scene_sleeve_shift"

    return {
        "expected_sleeve_length": exp,
        "skin_ratio": round(skin_ratio, 4),
        "fabric_ratio": round(fabric_ratio, 4),
        "prev_skin_ratio": prev_skin_ratio,
        "delta_skin_ratio": delta_skin_ratio,
        "drift_reason": drift_reason,
        "has_sleeve_drift": has_sleeve_drift,
    }


def measure_arm_tangle_anatomy_anomaly(
    img: Image.Image,
    arm_bbox_norm: list[float] | tuple[float, float, float, float],
) -> dict[str, Any]:
    """Detect tangled/fused arms, extra criss-crossed joints, and chaotic ink knots inside an arm/limb region.

    A clean single anime arm/forearm crosses 1-2 clean skin segments per scanline with light G-pen ink lines
    (`ink_ratio < 0.20`). Tangled/merged multi-limb distortions produce high dark-ink clutter and fragmented
    multi-segment crossings (`>= 3` disjoint skin/outline bands across many scanlines).
    """
    x0, y0, x1, y1 = _clamp_bbox_px(img, arm_bbox_norm)
    crop = img.crop((x0, y0, x1, y1)).convert("RGB")
    if max(crop.size) > 160:
        crop.thumbnail((160, 160), Image.Resampling.BILINEAR)
    cw, ch = crop.size
    px = crop.load()
    total = max(1, cw * ch)

    dark_ink_px = 0
    fragmented_rows = 0
    total_ink_transitions = 0
    for yy in range(ch):
        in_skin = False
        skin_runs = 0
        in_ink = False
        ink_runs = 0
        run_len_skin = 0
        for xx in range(cw):
            r, g, b = px[xx, yy]
            _, ss, vv = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
            is_ink = vv < 0.32 and max(r, g, b) < 84
            is_skin = vv >= 0.52 and 0.04 <= ss <= 0.42 and (r - b) >= 6 and r >= g - 8
            if is_ink:
                dark_ink_px += 1
                if not in_ink:
                    ink_runs += 1
                    in_ink = True
            else:
                in_ink = False

            if is_skin:
                run_len_skin += 1
                if not in_skin and run_len_skin >= 2:
                    skin_runs += 1
                    in_skin = True
            else:
                in_skin = False
                run_len_skin = 0

        total_ink_transitions += ink_runs
        if skin_runs >= 3 or ink_runs >= 5:
            fragmented_rows += 1

    ink_ratio = dark_ink_px / float(total)
    fragmented_row_ratio = fragmented_rows / float(max(1, ch))
    avg_ink_runs_per_row = total_ink_transitions / float(max(1, ch))
    has_arm_anatomy_anomaly = (
        (fragmented_row_ratio >= 0.24 and ink_ratio >= 0.10)
        or (avg_ink_runs_per_row >= 4.2 and ink_ratio >= 0.16)
        or (ink_ratio >= 0.34 and fragmented_row_ratio >= 0.15)
    )
    return {
        "ink_ratio": round(ink_ratio, 4),
        "fragmented_row_ratio": round(fragmented_row_ratio, 4),
        "avg_ink_runs_per_row": round(avg_ink_runs_per_row, 2),
        "has_arm_anatomy_anomaly": has_arm_anatomy_anomaly,
    }


def _rgb_to_lab_np(rgb_u8: Any) -> Any:
    """Fast vectorized sRGB [0..255] -> CIE Lab conversion (pure NumPy, 0 extra deps)."""
    import numpy as np

    arr = rgb_u8.astype(np.float32) / 255.0
    lin = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    x = (lin[..., 0] * 0.4124564 + lin[..., 1] * 0.3575761 + lin[..., 2] * 0.1804375) / 0.95047
    y = (lin[..., 0] * 0.2126729 + lin[..., 1] * 0.7151522 + lin[..., 2] * 0.0721750) / 1.00000
    z = (lin[..., 0] * 0.0193339 + lin[..., 1] * 0.1191920 + lin[..., 2] * 0.9503041) / 1.08883
    eps = 0.008856
    kappa = 903.3
    fx = np.where(x > eps, np.cbrt(np.maximum(x, 0.0)), (kappa * x + 16.0) / 116.0)
    fy = np.where(y > eps, np.cbrt(np.maximum(y, 0.0)), (kappa * y + 16.0) / 116.0)
    fz = np.where(z > eps, np.cbrt(np.maximum(z, 0.0)), (kappa * z + 16.0) / 116.0)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return np.stack([L, a, b], axis=-1)


def measure_style_and_skin_consistency(
    panel_img: Image.Image,
    ref_img: Image.Image | None = None,
    *,
    bbox_norm: tuple[float, float, float, float] | None = None,
) -> dict[str, Any]:
    """Deterministic Face Skin-Tone ΔE + 2D Cel Flatness Style-Drift Analyzer (0 GPU VRAM).

    Detects two classic commercial AI manga failure modes:
    1. `skin_tone_drift`: Character skin drifts 2-4 shades darker/tanned/olive-bronze compared to
       their canonical reference sheet (CIE Lab ΔE >= 15.0 or ΔL <= -11.5).
    2. `style_realism_drift`: Heavy semi-realistic micro-shading, airbrushed skin pores, or Western
       cross-hatching inside face/skin regions breaking flat 2D Japanese anime cel consistency.
    """
    import numpy as np

    def _extract_skin_stats(im: Image.Image, roi: tuple[float, float, float, float] | None) -> dict[str, Any]:
        rgb_im = im.convert("RGB")
        if roi is not None:
            w0, h0 = rgb_im.size
            x0 = max(0, int(round(roi[0] * w0)))
            y0 = max(0, int(round(roi[1] * h0)))
            x1 = max(x0 + 16, min(w0, int(round(roi[2] * w0))))
            y1 = max(y0 + 16, min(h0, int(round(roi[3] * h0))))
            rgb_im = rgb_im.crop((x0, y0, x1, y1))
        small = rgb_im.resize((160, 160), Image.Resampling.BILINEAR)
        arr = np.asarray(small, dtype=np.uint8)
        r = arr[..., 0].astype(np.float32)
        g = arr[..., 1].astype(np.float32)
        b = arr[..., 2].astype(np.float32)
        cmax = np.maximum(np.maximum(r, g), b)
        cmin = np.minimum(np.minimum(r, g), b)
        sat = np.where(cmax > 1.0, (cmax - cmin) / np.maximum(cmax, 1.0), 0.0)
        val = cmax / 255.0

        # Broad warm skin detector covering fair anime ivory through tanned/bronze drift
        skin_mask = (
            (r >= g - 4.0)
            & (g >= b - 2.0)
            & ((r - b) >= 8.0)
            & (sat >= 0.05)
            & (sat <= 0.58)
            & (val >= 0.30)
            & (val <= 0.99)
        )
        skin_ratio = float(skin_mask.mean())
        if skin_ratio < 0.015:
            return {"valid": False, "skin_ratio": round(skin_ratio, 4)}

        lab = _rgb_to_lab_np(arr)
        s_lab = lab[skin_mask]
        med_L = float(np.median(s_lab[:, 0]))
        med_a = float(np.median(s_lab[:, 1]))
        med_b = float(np.median(s_lab[:, 2]))

        # Compute local micro-gradient energy strictly on interior skin pixels (excluding outer ink outlines!)
        L_map = lab[..., 0]
        gx = np.abs(L_map[:, 1:] - L_map[:, :-1])
        gy = np.abs(L_map[1:, :] - L_map[:-1, :])
        # Erode skin_mask by 1px so black anime lineart borders are NOT mistaken for realistic shading!
        inner_skin = (
            skin_mask[1:-1, 1:-1]
            & skin_mask[:-2, 1:-1]
            & skin_mask[2:, 1:-1]
            & skin_mask[1:-1, :-2]
            & skin_mask[1:-1, 2:]
        )
        if int(inner_skin.sum()) >= 24:
            grad_mag = np.sqrt(gx[1:-1, 1:] ** 2 + gy[1:, 1:-1] ** 2)
            # Exclude hard cel-step boundaries (>14 Lab jump) and measure continuous mid-frequency micro-shading (1.2..12.0)
            in_grads = grad_mag[inner_skin]
            micro_band = in_grads[in_grads <= 14.0]
            micro_mean = float(micro_band.mean()) if micro_band.size > 0 else 0.0
            micro_p75 = float(np.percentile(micro_band, 75)) if micro_band.size > 0 else 0.0
            micro_frac = float((micro_band >= 2.2).mean()) if micro_band.size > 0 else 0.0
            L_std = float(np.std(L_map[1:-1, 1:-1][inner_skin]))
        else:
            micro_mean, micro_p75, micro_frac, L_std = 0.0, 0.0, 0.0, 0.0

        return {
            "valid": True,
            "skin_ratio": round(skin_ratio, 4),
            "L": round(med_L, 2),
            "a": round(med_a, 2),
            "b": round(med_b, 2),
            "micro_grad_mean": round(micro_mean, 3),
            "micro_grad_p75": round(micro_p75, 3),
            "micro_shading_frac": round(micro_frac, 3),
            "skin_L_std": round(L_std, 2),
        }

    cur_stats = _extract_skin_stats(panel_img, bbox_norm)
    if not cur_stats.get("valid"):
        return {
            "valid": False,
            "skin_delta_e": 0.0,
            "delta_L": 0.0,
            "cel_flatness_score": 100.0,
            "has_skin_tone_drift": False,
            "has_style_realism_drift": False,
        }

    ref_stats = _extract_skin_stats(ref_img, (0.05, 0.05, 0.95, 0.65)) if ref_img is not None else {"valid": False}
    skin_delta_e = 0.0
    delta_L = 0.0
    has_skin_drift = False
    if ref_stats.get("valid"):
        dL = float(cur_stats["L"]) - float(ref_stats["L"])
        da = float(cur_stats["a"]) - float(ref_stats["a"])
        db = float(cur_stats["b"]) - float(ref_stats["b"])
        skin_delta_e = float(np.sqrt(dL * dL + da * da + db * db))
        delta_L = dL
        # Catch pronounced dark/tan/olive skin drift vs canonical fair 2D reference sheet!
        has_skin_drift = (skin_delta_e >= 15.0) or (dL <= -11.5 and skin_delta_e >= 12.0)
    else:
        # Standalone check without ref: detect heavily muddied dark bronze-tan skin
        has_skin_drift = float(cur_stats["L"]) < 54.0 and float(cur_stats["b"]) > 22.0

    # 2D cel anime skin has clean flat regions (`micro_grad_mean ~ 0.3..1.8`, `micro_shading_frac < 0.30`),
    # whereas semi-realistic/oil/cross-hatched faces exhibit pervasive continuous skin micro-gradients!
    cur_mg = float(cur_stats["micro_grad_mean"])
    cur_mf = float(cur_stats["micro_shading_frac"])
    ref_mg = float(ref_stats.get("micro_grad_mean", 1.2)) if ref_stats.get("valid") else 1.2
    cel_flatness_score = max(0.0, min(100.0, round(100.0 - max(0.0, cur_mg - 1.2) * 18.0 - max(0.0, cur_mf - 0.25) * 70.0, 1)))
    has_realism_drift = (
        (cur_mg >= 2.8 and cur_mf >= 0.45)
        or (ref_stats.get("valid") and cur_mg >= max(2.4, ref_mg * 2.1) and cur_mf >= 0.38)
    )

    return {
        "valid": True,
        "panel_skin_lab": [cur_stats["L"], cur_stats["a"], cur_stats["b"]],
        "ref_skin_lab": [ref_stats["L"], ref_stats["a"], ref_stats["b"]] if ref_stats.get("valid") else None,
        "skin_delta_e": round(skin_delta_e, 2),
        "delta_L": round(delta_L, 2),
        "micro_grad_mean": cur_mg,
        "micro_shading_frac": cur_mf,
        "cel_flatness_score": cel_flatness_score,
        "has_skin_tone_drift": bool(has_skin_drift),
        "has_style_realism_drift": bool(has_realism_drift),
    }


def measure_cross_panel_scene_drift(
    prev_img: Image.Image,
    cur_img: Image.Image,
) -> dict[str, Any]:
    """Compare ambient border/background luminance & warm-cool color temperature across adjacent same-location panels.

    Samples the outer 22% environmental frame (top/left/right margins where walls, sky, windows, and lamps live)
    to catch jarring lighting/time-of-day jumps (e.g., dim indigo pre-dawn room -> bright white sunny noon room!).
    """
    def _env_stats(im: Image.Image) -> tuple[float, float, float]:
        small = im.convert("RGB").resize((128, 96), Image.Resampling.BILINEAR)
        px = small.load()
        lums: list[float] = []
        warmths: list[float] = []
        sats: list[float] = []
        for y in range(96):
            for x in range(128):
                # Focus on environmental frame (top 30% or outer 22% left/right strips)
                if y < 29 or x < 28 or x >= 100:
                    r, g, b = px[x, y]
                    _, ss, vv = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
                    lums.append(vv)
                    warmths.append((r - b) / 255.0)
                    sats.append(ss)
        n = max(1, len(lums))
        return sum(lums) / n, sum(warmths) / n, sum(sats) / n

    pv, pw, ps = _env_stats(prev_img)
    cv, cw, cs = _env_stats(cur_img)
    dv = abs(cv - pv)
    dw = abs(cw - pw)
    ds = abs(cs - ps)
    has_drift = (dv >= 0.28) or (dw >= 0.28 and dv >= 0.14)
    return {
        "prev_env_luminance": round(pv, 3),
        "cur_env_luminance": round(cv, 3),
        "delta_luminance": round(dv, 3),
        "prev_env_warmth": round(pw, 3),
        "cur_env_warmth": round(cw, 3),
        "delta_warmth": round(dw, 3),
        "delta_saturation": round(ds, 3),
        "has_scene_drift": has_drift,
    }


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    s = str(raw_text or "").strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.S)
    if m:
        s = m.group(1).strip()
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        s = s[start : end + 1]
    data = json.loads(s)
    if not isinstance(data, dict):
        raise ValueError("VLM response did not contain a JSON object")
    return data


def _image_file_to_b64_jpeg(path: Path, *, max_side: int = 1024) -> str:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        if max(rgb.size) > max_side:
            rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=88)
        return base64.b64encode(buf.getvalue()).decode("ascii")


_SEMANTIC_DIMENSIONS = {
    "story_action": "剧情动作贴合度",
    "hand_anatomy": "精细手部解剖",
    "costume_details": "服饰道具细节",
    "pose_repetition": "跨格姿态重复",
}


def _unverified_union(reports: list[dict[str, Any]]) -> list[str]:
    return list(dict.fromkeys(d for report in reports for d in report["unverified_dimensions"])) if reports else list(_SEMANTIC_DIMENSIONS.values())


async def _call_vlm_visual_critic(
    session: aiohttp.ClientSession,
    panel_img_path: Path,
    rubric: list[dict[str, Any]],
    scene_rubric: dict[str, Any],
    panel_meta: dict[str, Any],
    vlm_config: dict[str, Any],
    *,
    prev_panel_path: Path | None = None,
) -> dict[str, Any]:
    """Call an OpenAI-compatible (Ollama/OpenAI/vLLM) or Gemini Vision LLM to audit ALL 4 consistency domains."""
    provider = str(vlm_config.get("provider") or "openai_compat").lower().strip()
    api_key = str(vlm_config.get("api_key") or "").strip()
    base_url = str(vlm_config.get("base_url") or "").strip().rstrip("/")
    model = str(vlm_config.get("vision_model") or vlm_config.get("model") or "").strip()

    rubric_compact = [
        {k: v for k, v in r.items() if k not in ("ref_path", "full_sheet_path")}
        for r in rubric
    ]
    system_prompt = (
        "You are a ruthless commercial Japanese anime manga Art Director & Full-Scope Visual Continuity QA Critic. "
        "NEVER check faces alone! Audit ALL FOUR domains by comparing the Rendered Panel against Character Reference Sheet(s) "
        "AND (when provided) the Previous Same-Location Panel:\n"
        "  1. `face_head`: eye color / heterochromia bleed, jawline/age proportions, male gender presentation lock (catch feminized/bishoujo/otome male faces, glossy pink lips, rosy blush on men -> `gender_presentation_drift`), hair silhouette, unwanted headbands/hairclips, gaze direction.\n"
        "  2. `body_cybernetics`: EXACT mechanical/cybernetic anatomy (e.g., porcelain skin neck with ONLY a narrow center vertical seam & tiny cyan dot "
        "vs drifted solid pitch-black cybernetic turtleneck/choker; compact matte antique-brass elbow/wrist joints vs drifted glowing cyan neon rings, extra shoulder sockets, or black robot fingers; "
        "clean left/right arm & elbow anatomy with ZERO tangled/fused limbs, extra elbows, or disconnected forearms -> `arm_anatomy_error`).\n"
        "  3. `costume_props`: exact outfit silhouette, STRICT same-scene wardrobe & sleeve-length lock (`short-sleeved` vs `long-sleeved` vs `sleeveless` matching BOTH ref sheet AND Previous Same-Location Panel -> `sleeve_outfit_drift`), collar bow vs jewel brooch (`costume_drift`), skirt length, signature watch/glasses/bionic eye, props.\n"
        "  4. `scene_environment` & `artifact_hygiene`: lighting/time-of-day/wall/window/furniture consistency with Previous Same-Location Panel, solid opaque foreground integrity (catch backlit white-clad characters becoming ghostly/semi-transparent with background pillars/beams bleeding through hair or dress -> `foreground_translucency_bleed`), and zero garbled AI pseudo-text.\n"
        "Check the beat against the depicted action (story_action), individual fingers (hand_anatomy), "
        "costume and prop details (costume_details), and pose repetition against a previous panel (pose_repetition). "
        "List only dimensions actually checked with sufficient visible evidence in verified_dimensions. "
        "Describe findings only, without publication recommendations. "
        "Return STRICT JSON ONLY:\n"
        '{"score": 0-100, "passed": bool, "summary": "...", '
        '"verified_dimensions": ["..."], '
        '"domain_scores": {"face_head": 0-100, "body_cybernetics": 0-100, "costume_props": 0-100, "scene_environment": 0-100, "artifact_hygiene": 0-100}, '
        '"defects": [{'
        '"domain": "face_head|body_cybernetics|costume_props|scene_environment|artifact_hygiene", '
        '"defect_type": "eye_color_bleed|accessory_hallucination|cybernetic_neck_drift|cybernetic_joint_drift|costume_drift|sleeve_outfit_drift|small_face_distortion|anatomy_error|arm_anatomy_error|gaze_drift|scene_palette_drift|scene_prop_drift|text_artifact|style_drift|style_realism_drift|skin_tone_drift|gender_presentation_drift|foreground_translucency_bleed|other", '
        '"severity": "high|medium|low", "char_id": "...", "description": "...", '
        '"bbox_norm": [x0, y0, x1, y1], '
        '"repair_strategy": "localized_inpaint|localized_inpaint_charref|face_detailer|full_panel_rerender", '
        '"repair_prompt": "...", "repair_negative": "...", "recommended_denoise": 0.72}]}.\n'
        "RULES: For eye-color bleed, bbox_norm MUST cover BOTH eyes & nose bridge; for cybernetic neck drift, bbox_norm MUST cover the entire neck from chin to collar; "
        "for headband erasure, use a wide hair crown oval + `localized_inpaint`."
    )

    img_index_notes = ["Image 1: Current Rendered Panel to audit."]
    extra_imgs: list[tuple[str, str]] = []
    img_idx = 2
    if prev_panel_path is not None and prev_panel_path.is_file():
        img_index_notes.append(f"Image {img_idx}: Previous Same-Location Panel ({scene_rubric.get('prev_panel_id')}) for cross-panel body/joint & scene/lighting continuity.")
        extra_imgs.append(("prev_panel", _image_file_to_b64_jpeg(prev_panel_path, max_side=896)))
        img_idx += 1
    for r in rubric[:2]:
        # Prefer full 3-view sheet when auditing full-body/cybernetics!
        rp = Path(str(r.get("full_sheet_path") or r.get("ref_path") or ""))
        if rp.is_file():
            img_index_notes.append(f"Image {img_idx}: Canonical Reference Sheet for {r['name']} ({r['char_id']}).")
            extra_imgs.append((r["name"], _image_file_to_b64_jpeg(rp, max_side=896)))
            img_idx += 1

    user_text = (
        f"Panel ID: {panel_meta.get('id')}\n"
        f"Beat: {panel_meta.get('beat_summary')}\n"
        f"Expected gaze: {panel_meta.get('gaze_direction') or 'looking at another'}\n"
        f"Images provided:\n" + "\n".join(img_index_notes) + "\n\n"
        f"Character Full-Body & Cybernetics Rubric:\n{json.dumps(rubric_compact, ensure_ascii=False, indent=2)}\n\n"
        f"Scene & Cross-Panel Environment Rubric:\n{json.dumps(scene_rubric, ensure_ascii=False, indent=2)}\n\n"
        "Inspect ALL 4 domains carefully and return STRICT JSON."
    )

    panel_b64 = _image_file_to_b64_jpeg(panel_img_path, max_side=1024)

    if provider == "gemini":
        eff_model = model or "gemini-2.5-flash"
        url = (
            f"{base_url or 'https://generativelanguage.googleapis.com'}/v1beta/models/{eff_model}:generateContent"
            f"?key={api_key}"
        )
        parts: list[dict[str, Any]] = [
            {"text": f"{system_prompt}\n\n{user_text}"},
            {"inline_data": {"mime_type": "image/jpeg", "data": panel_b64}},
        ]
        for _lbl, eb64 in extra_imgs:
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": eb64}})
        body = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
        }
        async with session.post(url, json=body, timeout=aiohttp.ClientTimeout(total=90)) as resp:
            if resp.status >= 400:
                raise RuntimeError(f"Gemini VLM QA HTTP {resp.status}: {(await resp.text())[:300]}")
            data = await resp.json()
            txt = data["candidates"][0]["content"]["parts"][0]["text"]
            return _extract_json_object(txt)

    eff_base = base_url or "http://127.0.0.1:11434/v1"
    eff_model = model or "qwen2.5vl:7b"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    content: list[dict[str, Any]] = [
        {"type": "text", "text": user_text},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{panel_b64}"}},
    ]
    for _lbl, eb64 in extra_imgs:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{eb64}"}})
    payload = {
        "model": eff_model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
    }
    async with session.post(f"{eff_base}/chat/completions", headers=headers, json=payload, timeout=aiohttp.ClientTimeout(total=90)) as resp:
        if resp.status >= 400:
            raise RuntimeError(f"OpenAI-compat VLM QA HTTP {resp.status}: {(await resp.text())[:300]}")
        data = await resp.json()
        txt = data["choices"][0]["message"]["content"]
        return _extract_json_object(txt)


def _normalize_defect(raw: dict[str, Any]) -> dict[str, Any]:
    dtype = str(raw.get("defect_type") or "other").strip().lower()
    if dtype not in _DEFECT_TO_DOMAIN:
        dtype = "other"
    domain = str(raw.get("domain") or _DEFECT_TO_DOMAIN.get(dtype, "artifact_hygiene")).strip().lower()
    if domain not in ("face_head", "body_cybernetics", "costume_props", "scene_environment", "artifact_hygiene"):
        domain = _DEFECT_TO_DOMAIN.get(dtype, "artifact_hygiene")
    sev = str(raw.get("severity") or "medium").strip().lower()
    if sev not in ("high", "medium", "low"):
        sev = "medium"
    strat = str(raw.get("repair_strategy") or "").strip().lower()
    if strat not in ("localized_inpaint", "localized_inpaint_charref", "face_detailer", "full_panel_rerender"):
        if dtype == "small_face_distortion":
            strat = "face_detailer"
        elif dtype in ("eye_color_bleed", "cybernetic_neck_drift", "cybernetic_joint_drift", "costume_drift", "sleeve_outfit_drift", "arm_anatomy_error"):
            strat = "localized_inpaint_charref"
        elif dtype in ("accessory_hallucination", "text_artifact"):
            strat = "localized_inpaint"
        else:
            strat = "full_panel_rerender"
    bbox = raw.get("bbox_norm")
    clean_bbox: list[float] | None = None
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        vals = [max(0.0, min(1.0, float(v))) for v in bbox]
        x0, x1 = sorted((vals[0], vals[2]))
        y0, y1 = sorted((vals[1], vals[3]))
        if (x1 - x0) >= 0.015 and (y1 - y0) >= 0.015:
            clean_bbox = [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]
    default_den = 0.68 if strat == "face_detailer" else (0.78 if dtype in ("cybernetic_neck_drift", "cybernetic_joint_drift", "sleeve_outfit_drift", "arm_anatomy_error") else 0.74)
    den = float(raw.get("recommended_denoise") if raw.get("recommended_denoise") is not None else default_den)
    den = round(max(0.35, min(0.88, den)), 3)
    return {
        "domain": domain,
        "defect_type": dtype,
        "severity": sev,
        "char_id": str(raw.get("char_id") or "").strip(),
        "description": str(raw.get("description") or "").strip(),
        "bbox_norm": clean_bbox,
        "repair_strategy": strat,
        "repair_prompt": str(raw.get("repair_prompt") or "").strip(),
        "repair_negative": str(raw.get("repair_negative") or "").strip(),
        "recommended_denoise": den,
    }


_MONO_MODES = {
    "monochrome", "greyscale", "grayscale", "black_and_white", "black_white", "bw", "b&w",
    "monochrome_seinen", "shonen_action_ink", "bw_remaster_hd", "color_to_screentone", "黑白", "单色",
}
_TEXT_NEGATIVE = "speech bubble, text, watermark, chinese text, japanese text, logo, signature"


def expects_monochrome(manifest: dict[str, Any], panel: dict[str, Any], page: dict[str, Any] | None = None) -> bool:
    """Match explicit modes only. Spot colour, duotone and prompt negations are not B&W contracts."""
    override = panel.get("color_mode_override") or (page or {}).get("color_mode_override")
    if override:
        return str(getattr(override, "value", override)).lower() in _MONO_MODES
    for obj in (panel, page or {}, manifest, manifest.get("metadata") or {}):
        if not isinstance(obj, dict):
            continue
        style = obj.get("style")
        for spec in (obj, style if isinstance(style, dict) else {"preset": style}):
            for key in ("color_mode", "preset", "preset_id", "style_preset", "redraw_mode", "redraw_preset"):
                value = spec.get(key)
                if str(getattr(value, "value", value)).strip().lower().replace("-", "_") in _MONO_MODES:
                    return True
    return False


def load_qa_image(path: Path) -> Image.Image | None:
    """Flatten alpha onto paper. An unreadable render must still enter the audit."""
    try:
        with Image.open(path) as im:
            if "A" in im.getbands() or "transparency" in im.info:
                rgba = im.convert("RGBA")
                paper = Image.new("RGB", im.size, "white")
                paper.paste(rgba, mask=rgba.getchannel("A"))
                return paper
            return im.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


def _sobel(gray: np.ndarray) -> np.ndarray:
    p = np.pad(gray.astype(np.float32), 1, mode="edge")
    dx = p[:, 2:] - p[:, :-2]
    dy = p[2:] - p[:-2]
    return np.hypot(dx[2:] + 2 * dx[1:-1] + dx[:-2], dy[:, 2:] + 2 * dy[:, 1:-1] + dy[:, :-2]) / 4


def normalized_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Zero-variance inputs have no usable structure, even when identical."""
    x, y = a - a.mean(), b - b.mean()
    denom = float(np.sqrt(np.sum(x * x) * np.sum(y * y)))
    return float(np.clip(np.sum(x * y) / denom, -1, 1)) if denom > 1e-6 else 0.0


def measure_panel_signal(rgb: np.ndarray, gray: np.ndarray) -> dict[str, Any]:
    """Use the same (bounded resolution) signal and chroma tests in QA and continuity."""
    hist = np.bincount(gray.ravel(), minlength=256)
    prob = hist[hist > 0] / gray.size
    entropy = float(-np.sum(prob * np.log2(prob)))
    deviation = float(gray.std())
    edges = float((_sobel(gray) >= 32).mean())
    white, black = float((gray > 245).mean()), float((gray < 12).mean())
    hi = rgb.max(axis=2)
    chroma = hi - rgb.min(axis=2)
    colorful = float(((chroma >= 32) & (chroma >= 0.22 * hi)).mean())
    mean_chroma = float(chroma.mean())
    # Two-tone ink can have very low entropy. Require spatial sparsity as well.
    blank = (
        min(gray.shape) < 4 or (deviation < 3.0 and float(rgb.reshape(-1, 3).std(0).max()) < 6)
        or (entropy < 0.16 and edges < 0.008 and (deviation < 6 or entropy < 0.06))
        or (max(white, black) > 0.995 and edges < 0.012)
    )
    return {
        "gray_std": round(deviation, 3), "entropy": round(entropy, 4), "edge_density": round(edges, 5),
        "near_white_ratio": round(white, 5), "near_black_ratio": round(black, 5),
        "chroma_ratio": round(colorful, 5), "mean_chroma": round(mean_chroma, 3),
        "low_information": blank, "color_bleed": colorful >= 0.04 or mean_chroma >= 19,
    }


def _source_comparison(
    pdir: Path, page: dict[str, Any], panel: dict[str, Any], image: Image.Image,
) -> dict[str, Any]:
    """Compare aligned crops only. An unregistered full page cannot stand in for one of its panels."""
    crop = panel.get("source_crop")
    raw = panel.get("redraw_source_path") or panel.get("source_panel_path") or panel.get("source_crop_path")
    if not raw:
        if isinstance(crop, dict):
            raw = crop.get("path") or crop.get("image_path")
        elif isinstance(crop, (str, Path)):
            raw = crop
    pid = str(panel.get("id") or "")
    path = resolve_project_asset(pdir, raw, [pdir / "source_crops" / f"{pid}.png"])
    # resolve_project_asset can heal a missing source by basename to the render itself.
    render = resolve_project_asset(pdir, panel.get("image_path"), [pdir / "panels" / f"{pid}.png"])
    if path == render:
        path = None
    kind = "crop"
    box = None
    if path is None:
        original = panel.get("source_page_path") or page.get("source_manga_page_path") or page.get("source_page_path")
        path = resolve_project_asset(pdir, original)
        if path is None or path == render:
            return {"source_status": "missing" if raw or original else "absent"}
        box = panel.get("source_bbox") or (crop.get("bbox") if isinstance(crop, dict) else crop)
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            if len(page.get("panels") or []) != 1:
                return {"source_status": "unregistered_page"}
            box = None
            kind = "page"
    src = load_qa_image(path)
    if src is None:
        return {"source_status": "unreadable"}
    if box is not None:
        try:
            coords = [float(x) for x in box]
            if max(coords) <= 1:
                coords = [v * d for v, d in zip(coords, src.size * 2)]
            x0, y0, x1, y1 = map(round, coords)
            if not (0 <= x0 < x1 <= src.width and 0 <= y0 < y1 <= src.height):
                return {"source_status": "invalid_crop"}
            src = src.crop((x0, y0, x1, y1))
        except (ValueError, TypeError, OverflowError):
            return {"source_status": "invalid_crop"}

    return compare_source_structure(src, image, panel, kind)


def compare_source_structure(
    src: Image.Image, image: Image.Image, panel: dict[str, Any], kind: str = "crop",
) -> dict[str, Any]:
    """Use the same registration and mismatch criteria for batch selection and visual QA."""
    a, b = (np.asarray(im.convert("L").resize((64, 64), Image.Resampling.LANCZOS), dtype=np.float32)
            for im in (src, image))
    if a.std() < 3:
        return {"source_status": "low_information"}
    luma = normalized_correlation(a, b)
    grad = normalized_correlation(_sobel(a), _sobel(b))
    corr = 0.35 * luma + 0.65 * grad
    # A page-level cover illustration or a deliberately recomposed page is not pixel registered.
    illustrative = kind == "page" and (panel.get("role") == "cover" or panel.get("redraw_layout_mode") == "recompose")
    strict = kind == "crop" and panel.get("redraw_layout_mode") != "recompose"
    stretch = (src.width / src.height) / (image.width / image.height)
    mismatch = not illustrative and grad < 0.43 and luma < 0.80 and corr < (0.53 if strict else 0.24)
    return {
        "source_status": "reference_only" if illustrative else "compared", "source_kind": kind,
        "source_luma_corr": round(luma, 4), "source_edge_corr": round(grad, 4),
        "source_corr": round(corr, 4), "source_mismatch": mismatch,
        "source_aspect_factor": round(max(stretch, 1 / stretch), 3),
    }


def _spans(active: np.ndarray) -> list[tuple[int, int]]:
    """Half-open intervals of true values."""
    edges = np.flatnonzero(np.diff(np.pad(active, 1)))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _paper_regions(mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """Four-connected paper components via scanline runs, avoiding a per-pixel Python flood fill."""
    rows, xs = np.nonzero(np.diff(np.pad(mask, ((0, 0), (1, 1))), axis=1))
    # Bound work for noisy screentones.
    if len(xs) > 32000:
        return []
    parent: list[int] = []
    boxes: list[list[int]] = []

    def root(i: int) -> int:
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    last_y = -2
    prev = []
    current: list[tuple[int, int, int]] = []
    for y, left, right in zip(rows[::2].tolist(), xs[::2].tolist(), xs[1::2].tolist()):
        if y != last_y:
            prev, current = current if y == last_y + 1 else [], []
            last_y, cursor = y, 0
        while cursor < len(prev) and prev[cursor][1] <= left:
            cursor += 1
        label = None
        j = cursor
        while j < len(prev) and prev[j][0] < right:
            other = root(prev[j][2])
            if label is None:
                label = other
            elif label != other:
                parent[other] = label
                a, b = boxes[label], boxes[other]
                a[0], a[1], a[2] = min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2])
                a[4] += b[4]
            j += 1
        if label is None:
            label = len(parent)
            parent.append(label)
            boxes.append([left, y, right, y + 1, 0])
        bb = boxes[label]
        bb[0], bb[2], bb[3] = min(bb[0], left), max(bb[2], right), y + 1
        bb[4] += right - left
        current.append((left, right, label))
    return [tuple(b) for i, b in enumerate(boxes) if parent[i] == i and b[4] >= max(150, mask.size * 0.003)]


def _stroke_counts(ink: np.ndarray) -> np.ndarray:
    return (ink[:, 1:] & ~ink[:, :-1]).sum(axis=1) + ink[:, 0]


def _lettering_score(gray: np.ndarray) -> tuple[float, str]:
    """Seek repeated short strokes on bright paper, not arbitrary high-frequency texture."""
    h, w = gray.shape
    if min(h, w) < 20:
        return 0.0, ""
    best, clue = 0.0, ""
    # Enclosed paper islands. Only count ink bracketed by paper in BOTH directions.
    for threshold in (232, 199):
        paper = gray >= threshold
        if paper.mean() < 0.003:
            continue
        for x, y, r, b, area in _paper_regions(paper):
            width, height = r - x, b - y
            if min(width, height) < 15 or area < width * height * 0.48 or area > gray.size * 0.55:
                continue
            region = gray[y:b, x:r]
            m = region >= threshold
            enclosed = (np.maximum.accumulate(m, 0) & np.maximum.accumulate(m[::-1], 0)[::-1]
                        & np.maximum.accumulate(m, 1) & np.maximum.accumulate(m[:, ::-1], 1)[:, ::-1])
            ink = enclosed & (region < threshold - 90)
            if ink.sum() < 22 or ink.mean() > 0.32:
                continue
            yy, xx = np.nonzero(ink)
            patch = ink[yy.min():yy.max()+1, xx.min():xx.max()+1]
            if min(patch.shape) < 4 or patch.mean() < 0.035:
                continue
            runs = max(int(np.count_nonzero(_stroke_counts(patch) >= 4)),
                       int(np.count_nonzero(_stroke_counts(patch.T) >= 4)))
            centered = (min(xx.min(), width - 1 - xx.max()) >= max(2, width * 0.055)
                        and min(yy.min(), height - 1 - yy.max()) >= max(2, height * 0.055))
            # Broken / cropped dialogue at a panel edge can expose multiple separate lines.
            lines = [end - start for start, end in _spans(_stroke_counts(patch) >= 4) if end - start >= 6]
            clipped = (x == 0 or r == w) and len(lines) >= 3 and runs >= 30 and m.mean() >= 0.52
            compact = centered and area >= width * height * 0.54 and 0.09 <= patch.mean() <= 0.58
            bright = threshold == 232 and (region > 239).mean() >= 0.27
            if (compact or clipped) and runs >= 3 and (bright or (runs >= 7 and m.mean() >= 0.76)):
                best, clue = max(best, min(0.99, 0.76 + runs / 100)), "浅色封闭区内有重复密集墨迹"
    # Wide cover type or repeated rows of pseudo-characters on a light background.
    for band in (gray[:h//3], gray[-h//3:]):
        for part in (band, band[:, :w//3], band[:, -w//3:]):
            ink = part < 140
            runs = _stroke_counts(ink)
            dense = (runs >= max(5, part.shape[1] // 45)) & ((part > 214).mean(1) > 0.46)
            for top, bottom in _spans(dense):
                if bottom - top < max(6, h * 0.024):
                    continue
                block = ink[top:bottom]
                columns = block.any(0)
                if columns.mean() < 0.25 or block.mean() < 0.055:
                    continue
                if float((part[top:bottom] < 90).mean()) < 0.025:
                    continue
                col_spans = _spans(columns)
                if (len(col_spans) >= 3 and float(_stroke_counts(block.T).mean()) >= 0.85
                        and (part[top:bottom] > 232).mean() >= 0.44
                        and (runs[top:bottom].mean() >= 12 or (len(col_spans) >= 5 and runs[top:bottom].mean() >= 8) or block.mean() >= 0.16)):
                    best, clue = max(best, 0.90), "画面上下缘有成排高对比字形笔画"
    return round(best, 3), clue


def _corner_score(rgb: np.ndarray) -> tuple[float, str]:
    """Require separated, thin strokes of one dominant primary, not a solid patch of colour."""
    h, w = rgb.shape[:2]
    if min(h, w) < 20:
        return 0.0, ""
    for y, v in ((0, "上"), (h - h//4, "下")):
        for x, u in ((0, "左"), (w - w//3, "右")):
            patch = rgb[y:y+h//4, x:x+w//3].astype(np.int16)
            for i in range(3):
                channel = patch[..., i]
                gap = channel - np.maximum(patch[..., (i+1) % 3], patch[..., (i+2) % 3])
                colored = (channel > 110) & (gap > 86) & (gap > 0.44 * channel)
                if colored.sum() < 15 or ((gap[colored] >= 150).mean() < 0.28 and (gap[colored] > 0.8 * channel[colored]).mean() < 0.5):
                    continue
                for top, bottom in _spans(colored.any(1)):
                    # A saturated region continuing into the panel is typically scenery.
                    if (y and top == 0) or (not y and bottom == len(colored)):
                        continue
                    block = colored[top:bottom]
                    cols = np.flatnonzero(block.any(0))
                    block = block[:, cols[0]:cols[-1]+1]
                    bh, bw = block.shape
                    if not 4 <= bh <= h * 0.16 or bw < max(12, bh * 1.8) or not 0.06 < block.mean() < 0.62:
                        continue
                    strokes = _stroke_counts(block)
                    if (strokes >= 4).sum() >= max(3, bh * 0.3) and block.sum() / strokes.sum() < max(5, bh * 0.28):
                        return 0.94, u + v
    return 0.0, ""


def measure_panel_quality(
    image: Image.Image | None, *, manifest: dict[str, Any] | None = None,
    panel: dict[str, Any] | None = None, page: dict[str, Any] | None = None,
    pdir: Path | None = None, composed_page: bool = False,
) -> dict[str, Any]:
    """One CPU-only policy for rendered panels, Style Lock and anchor selection.

    Composed pages intentionally contain lettering. Skip the panel-only ink detector there.
    """
    panel = panel or {}
    mono = expects_monochrome(manifest or {}, panel, page)
    metrics: dict[str, Any] = {"monochrome_expected": mono, "source_corr": None,
                               "source_status": "absent", "baked_text_score": None, "watermark_score": None}
    checks: list[dict[str, Any]] = []
    defects: list[dict[str, Any]] = []

    def record(code: str, keys: tuple[str, ...], detail: str, priority: str = "",
               prompt: str = "", negative: str = "") -> None:
        checks.append({"code": code, "status": "fail" if priority else "pass", "detail": detail,
                       "metrics": {k: metrics[k] for k in keys}})
        if priority:
            defect = _normalize_defect({
                "defect_type": code, "severity": "high", "description": detail,
                "repair_strategy": "full_panel_rerender", "repair_prompt": prompt, "repair_negative": negative,
            })
            defect.update(priority=priority, repair_action="full_rerender", negative_additions=negative)
            defects.append(defect)

    result = {"metrics": metrics, "checks": checks, "defects": defects}
    blank_code = "blank_or_low_entropy_panel"
    blank_prompt = "Redraw a complete detailed manga panel with clear silhouettes, ink contours and scene depth."
    blank_negative = "blank panel, empty canvas, solid color, overexposed, underexposed"
    if image is None:
        metrics["decode_failed"] = True
        record(blank_code, ("decode_failed",), "分格文件损坏或无法解码，请重新渲染整格。", "P0", blank_prompt, blank_negative)
        return result

    small = image.copy()
    small.thumbnail((512, 512), Image.Resampling.LANCZOS)
    gray = np.asarray(small.convert("L"))
    rgb = np.asarray(small.convert("RGB"))
    metrics.update(measure_panel_signal(rgb, gray))
    blank = metrics["low_information"]
    reason = (f"灰度标准差 {metrics['gray_std']:.1f}，熵 {metrics['entropy']:.2f}，边缘占比 {metrics['edge_density']:.2%}。")
    record(blank_code, ("entropy", "gray_std", "edge_density", "near_white_ratio", "near_black_ratio"),
           ("画格空白、纯色或信息量极低，请整格重绘。" if blank else "") + reason,
           "P0" if blank else "", blank_prompt, blank_negative)
    if blank:
        return result
    bleed = mono and metrics["color_bleed"]
    record("monochrome_color_bleed" if mono else "chroma_measurement",
           ("monochrome_expected", "chroma_ratio", "mean_chroma"),
           f"高色度像素占比 {metrics['chroma_ratio']:.1%}，平均色差 {metrics['mean_chroma']:.1f}。"
           + ("黑白画格出现彩色串色，建议去色并重建网点或按黑白预设重绘。" if bleed else ""),
           ("P0" if metrics["chroma_ratio"] >= 0.15 else "P1") if bleed else "",
           "Strict monochrome black ink, neutral grayscale screentones on white paper.", "color, saturated colors, spot color")

    if pdir is not None:
        metrics.update(_source_comparison(pdir, page or {}, panel, small))
        if metrics["source_corr"] is not None:
            mismatch = metrics["source_mismatch"]
            code = "source_structure_mismatch" if metrics["source_status"] == "compared" else "source_page_reference"
            record(code, ("source_corr", "source_luma_corr", "source_edge_corr", "source_kind", "source_status"),
                   f"源图结构相关度 {metrics['source_corr']:.2f}，边缘相关度 {metrics['source_edge_corr']:.2f}。"
                   + ("构图与原图严重偏离，请绑定原裁切图、降低重绘强度并锁定轮廓。" if mismatch else "")
                   + ("仅有未配准的参考原页，未作保真判定。" if code == "source_page_reference" else ""),
                   "P0" if mismatch else "", "Preserve source composition, silhouettes, camera and object positions.",
                   "unrelated subject, changed composition, unrelated scenery")
            if metrics["source_kind"] == "crop" and not mismatch:
                stretch = metrics["source_aspect_factor"]
                record("source_aspect_drift", ("source_aspect_factor",),
                       f"原裁切图与成图的宽高比相差 {stretch:.2f} 倍。"
                       + ("存在严重拉伸或截断风险，请重新框选主体并按目标画幅裁切。" if stretch >= 2 else ""),
                       "P1" if stretch >= 2 else "", "Fit the entire subject within the target aspect ratio.",
                       "stretched anatomy, cropped face, cut off head")
        elif metrics["source_status"] != "absent":
            checks.append({"code": "source_structure_mismatch", "status": "skipped",
                           "detail": "缺少可配准的有效源图，请核对原页及裁切坐标。", "metrics": {"source_status": metrics["source_status"]}})
    if not composed_page:
        score, clue = _lettering_score(gray)
        metrics["baked_text_score"] = score
        record("ai_baked_text_or_bubble", ("baked_text_score",),
               clue + "，疑似烤字或伪气泡，请清除原生文字，改用独立排字层。" if score else "未检出成簇烤字或伪气泡。",
               "P1" if score else "", "Unlettered clean illustration, continuous background behind the subject.", _TEXT_NEGATIVE)
    score, corner = _corner_score(rgb)
    metrics.update(watermark_score=score, watermark_corner=corner)
    record("corner_watermark_artifact", ("watermark_score", "watermark_corner"),
           f"{corner}角检测到高饱和彩色笔画簇，疑似水印，请清除角标并补绘背景。" if score else "未检出边角彩字水印。",
           "P1" if score else "", "Clean uninterrupted background to all four corners.", _TEXT_NEGATIVE)
    return result


def _find_panel_and_prev(manifest: dict[str, Any], panel_id: str) -> tuple[int, dict[str, Any], dict[str, Any] | None]:
    prev_diegetic_pnl: dict[str, Any] | None = None
    for pg in sorted(manifest.get("pages") or [], key=lambda p: int(p.get("page") or 0)):
        for pnl in sorted(pg.get("panels") or [], key=lambda x: int(x.get("index_in_page") or 0)):
            if pnl.get("id") == panel_id:
                return int(pg.get("page") or 1), pnl, prev_diegetic_pnl
            if not _is_non_diegetic_cutaway(pnl):
                prev_diegetic_pnl = pnl
    raise FileNotFoundError(f"Panel '{panel_id}' not found in manifest.json")


def _find_panel_by_id(manifest: dict[str, Any], panel_id: str) -> dict[str, Any] | None:
    for pg in manifest.get("pages") or []:
        for pnl in pg.get("panels") or []:
            if pnl.get("id") == panel_id:
                return pnl
    return None


async def inspect_panel_visual_consistency(
    *,
    session: aiohttp.ClientSession | None,
    projects_dir: Path,
    project_id: str,
    panel_id: str,
    vlm_config: dict[str, Any] | None = None,
    character_regions: dict[str, list[float]] | None = None,
    body_zones: dict[str, dict[str, list[float]]] | None = None,
    prev_panel_id: str | None = None,
    audit_scope: Literal["full", "face", "body", "scene"] = "full",
    persist_qa: bool = True,
) -> dict[str, Any]:
    """Full-Scope 4-Domain Visual Consistency Inspector (Face + Full-Body/Cybernetics + Costume + Scene/Cross-Panel).

    Parameters:
      - `character_regions`: `{char_id: [x0, y0, x1, y1]}` normalized face/head bboxes
      - `body_zones`: `{char_id: {"neck": [x0,y0,x1,y1], "joints": [x0,y0,x1,y1], "hands": [x0,y0,x1,y1]}}`
        normalized full-body mechanical/cybernetic check regions
      - `prev_panel_id`: optional explicit previous same-scene panel ID (auto-detected from manifest if omitted!)
      - `audit_scope`: `"full"` (default — audits all 4 domains!), or narrow to `"face"`, `"body"`, or `"scene"`
    """
    pdir = _resolve_project_dir(projects_dir, project_id)
    mpath = pdir / "manifest.json"
    manifest = _read_json(mpath)
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    pg_num, pnl, auto_prev = _find_panel_and_prev(manifest, panel_id)
    prev_pnl = _find_panel_by_id(manifest, prev_panel_id) if prev_panel_id else auto_prev
    panel_path = resolve_project_asset(pdir, pnl.get("image_path"), [pdir / "panels" / f"{panel_id}.png"])
    if panel_path is None or not panel_path.is_file():
        raise FileNotFoundError(f"Panel '{panel_id}' has no rendered artwork yet in '{project_id}'")

    rubric = build_character_visual_rubric(manifest, pnl, pdir)
    rubric_by_id = {r["char_id"]: r for r in rubric}
    scene_rubric = build_scene_visual_rubric(manifest, pnl, prev_pnl)
    defects: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {"deterministic_checks": {}}
    inspector_mode = "deterministic_full_scope"

    img = load_qa_image(panel_path)
    iw, ih = img.size if img is not None else (0, 0)
    page = next(pg for pg in manifest["pages"] if int(pg.get("page") or 1) == pg_num)
    quality = measure_panel_quality(img, manifest=manifest, panel=pnl, page=page, pdir=pdir,
                                    composed_page=panel_path.parent == pdir / "pages")
    metrics.update(quality["metrics"])
    checks = quality["checks"]
    for check in checks:
        if check["status"] != "skipped":
            metrics["deterministic_checks"][check["code"]] = check["metrics"]

    # Explicit ROI-only requests measure the marked region, not publication readiness.
    region_only = bool((audit_scope == "body" and body_zones) or (audit_scope == "face" and character_regions))
    check_face = img is not None and audit_scope in ("full", "face")
    check_body = img is not None and audit_scope in ("full", "body")
    check_scene = img is not None and audit_scope in ("full", "scene")

    # 1. Domain: Face & Head deterministic checks (`character_regions`)
    if check_face:
        for cid, reg_bbox in (character_regions or {}).items():
            if not (isinstance(reg_bbox, (list, tuple)) and len(reg_bbox) == 4):
                continue
            rub = rubric_by_id.get(str(cid))
            nx0, ny0, nx1, ny1 = [max(0.0, min(1.0, float(v))) for v in reg_bbox]
            reg_w_px = abs(nx1 - nx0) * iw
            reg_h_px = abs(ny1 - ny0) * ih

            if iw >= 1200 and min(reg_w_px, reg_h_px) < 115.0:
                cname_zh = str((rub or {}).get("name") or cid)
                defects.append(
                    _normalize_defect(
                        {
                            "domain": "face_head",
                            "defect_type": "small_face_distortion",
                            "severity": "medium",
                            "char_id": str(cid),
                            "description": f"角色「{cname_zh}」在宽画幅分格中脸部占比偏小（约 {int(reg_w_px)}×{int(reg_h_px)}px），五官易出现细节模糊或走样，建议局部高清修脸。",
                            "bbox_norm": [nx0, ny0, nx1, ny1],
                            "repair_strategy": "face_detailer",
                            "repair_prompt": (rub or {}).get("head_anchor") or "",
                            "repair_negative": "square jaw, blocky chin, cartoon eyes, blurry face",
                            "recommended_denoise": 0.66,
                        }
                    )
                )

            if rub and rub.get("expected_eye_color") == "dark_brown_grey":
                cmet = measure_cyan_blue_bleed_in_region(img, [nx0, ny0, nx1, ny1])
                metrics["deterministic_checks"][f"eye_color_{cid}"] = cmet
                if cmet["has_cyan_bleed"]:
                    defects.append(
                        _normalize_defect(
                            {
                                "domain": "face_head",
                                "defect_type": "eye_color_bleed",
                                "severity": "high",
                                "char_id": str(cid),
                                "description": (
                                    f"角色「{rub['name']}」眼部区域检测到异常蓝青色串色（占比 {cmet['cyan_ratio']:.1%}），"
                                    "与角色设定集中的暖深褐眼眸不一致，建议定向修复双眼颜色。"
                                ),
                                "bbox_norm": [nx0, ny0, nx1, ny1],
                                "repair_strategy": "localized_inpaint_charref",
                                "repair_prompt": (
                                    f"Match Picture 1's exact clear warm DARK BROWN-GREY / chestnut-charcoal anime eyes on BOTH left and right eyes of {rub['name']} "
                                    "(identical warm dark brown-grey iris color in BOTH eyes, zero heterochromia, crisp 2D anime linework seamlessly blending with surrounding skin and bangs)."
                                ),
                                "repair_negative": "blue eyes, cyan eyes, turquoise eyes, aqua eyes, teal eyes, heterochromia, mismatched eye color, glowing blue iris",
                                "recommended_denoise": 0.72,
                            }
                        )
                    )

    # 2. Domain: Full-Body Cybernetics & Mechanical Joints deterministic checks (`body_zones`)
    if check_body:
        for cid, zmap in (body_zones or {}).items():
            if not isinstance(zmap, dict):
                continue
            rub = rubric_by_id.get(str(cid))
            cyb = (rub or {}).get("body_cybernetics_spec") or {}

            # 2A. Neck cybernetic drift (solid black robot neck/choker OR unauthorized neck seam/LED on clean-neck character!)
            neck_box = zmap.get("neck")
            if isinstance(neck_box, (list, tuple)) and len(neck_box) == 4:
                nmet = measure_cybernetic_neck_drift(img, neck_box)
                metrics["deterministic_checks"][f"cybernetic_neck_{cid}"] = nmet
                neck_style = cyb.get("neck_style")
                if neck_style == "porcelain_skin_with_narrow_center_seam_and_single_cyan_dot" and nmet["has_black_neck_drift"]:
                    defects.append(
                        _normalize_defect(
                            {
                                "domain": "body_cybernetics",
                                "defect_type": "cybernetic_neck_drift",
                                "severity": "high",
                                "char_id": str(cid),
                                "description": (
                                    f"角色「{rub['name']}」颈部区域漂移为大面积黑色机械领/黑脖颈（暗色占比 {nmet['dark_ratio']:.0%}），"
                                    "与设定的素净瓷白颈部皮肤不一致，建议局部修复还原。"
                                ),
                                "bbox_norm": [float(v) for v in neck_box],
                                "repair_strategy": "localized_inpaint_charref",
                                "repair_prompt": (
                                    f"Strictly match Picture 1's canonical neck design for {rub['name']}: smooth pale porcelain-fair human-like skin neck matching her face skin tone on both sides and collarbones, "
                                    "with ONLY one very narrow thin dark vertical seam line running down the center-front throat ending in ONE tiny pale-cyan oval standby LED dot at the throat hollow, "
                                    "resting cleanly above her white Peter-Pan collar and pale oat-beige cloth bow."
                                ),
                                "repair_negative": (
                                    "solid black neck, black metallic neck, black turtleneck, black choker, black collar band, thick dark cybernetic neck, "
                                    "multiple cyan dots, glowing neon neck circuits, heavy armor collar, mechanical ribbed neck"
                                ),
                                "recommended_denoise": 0.80,
                            }
                        )
                    )
                elif neck_style == "clean_porcelain_skin_neck" and nmet["has_clean_neck_drift"]:
                    defects.append(
                        _normalize_defect(
                            {
                                "domain": "body_cybernetics",
                                "defect_type": "cybernetic_neck_drift",
                                "severity": "high",
                                "char_id": str(cid),
                                "description": (
                                    f"角色「{rub['name']}」洁净脖颈设定中出现未设定的黑色颈缝、项圈或青色指示灯（暗色占比 {nmet['dark_ratio']:.0%}），"
                                    "建议局部修复为 100% 素净平滑皮肤脖颈。"
                                ),
                                "bbox_norm": [float(v) for v in neck_box],
                                "repair_strategy": "localized_inpaint_charref",
                                "repair_prompt": (
                                    f"100% clean, completely smooth, unadorned pale porcelain-fair human skin neck and throat for {rub['name']} matching her exact face skin tone and warm lighting, "
                                    "resting naturally above her white collar and pale oat-beige cloth bow (natural unblemished anime skin only — completely free of any seams, dark lines, bands, or glowing dots)."
                                ),
                                "repair_negative": (
                                    "neck seam, throat seam, vertical line on neck, black line on neck, black choker, black neck band, "
                                    "glowing cyan dot, blue LED on neck, cyan light bar on throat, glowing throat, robot neck, mechanical neck, necklace, collar mark"
                                ),
                                "recommended_denoise": 0.78,
                            }
                        )
                    )

            # 2B. Joints / elbows / hands cybernetic drift (unauthorized neon-cyan elbow rings or black armored robot hands!)
            for zone_key in ("joints", "elbows", "hands", "arms"):
                jbox = zmap.get(zone_key)
                if not (isinstance(jbox, (list, tuple)) and len(jbox) == 4):
                    continue
                jmet = measure_cybernetic_joint_glow_drift(img, jbox)
                metrics["deterministic_checks"][f"cybernetic_{zone_key}_{cid}"] = jmet
                if cyb.get("joints_material") == "antique_matte_brass_non_glowing" and jmet["has_joint_drift"]:
                    is_hands = zone_key == "hands"
                    zone_zh = {"joints": "关节", "elbows": "手肘", "hands": "手部", "arms": "手臂"}.get(zone_key, "肢体关节")
                    defects.append(
                        _normalize_defect(
                            {
                                "domain": "body_cybernetics",
                                "defect_type": "cybernetic_joint_drift",
                                "severity": "high",
                                "char_id": str(cid),
                                "description": (
                                    f"角色「{rub['name']}」{zone_zh}区域出现未设定的发光青色灯环或重黑装甲漂移"
                                    f"（偏色像素 {jmet['neon_cyan_pixels']}，暗黑占比 {jmet['heavy_black_ratio']:.0%}），"
                                    "建议修复为设定中的磨砂复古黄铜关节与素净瓷白手臂。"
                                ),
                                "bbox_norm": [float(v) for v in jbox],
                                "repair_strategy": "localized_inpaint_charref",
                                "repair_prompt": (
                                    (
                                        f"Smooth porcelain-fair slender human-like anime hands and fingers for {rub['name']} matching Picture 1, "
                                        "with ONLY a thin delicate antique matte-brass wrist joint ring (NO black mechanical fingers, NO robotic armor gloves)."
                                    )
                                    if is_hands
                                    else (
                                        f"Smooth porcelain-fair slender anime arms for {rub['name']} matching Picture 1, "
                                        "with compact non-glowing matte antique-brass spherical/barrel mechanical elbow hinges ONLY (strictly NO glowing cyan neon rings, NO blue LED lights on arms, NO black armor)."
                                    )
                                ),
                                "repair_negative": (
                                    "glowing cyan rings, neon blue elbow lights, glowing arm joints, black robot fingers, black mechanical gloves, "
                                    "bulky sci-fi armor, extra shoulder sockets, glowing LED rings on arms"
                                ),
                                "recommended_denoise": 0.80,
                            }
                        )
                    )

            # 2C. Arm / Limb Tangled-Joint & Disconnected-Forearm Anatomy Audit (`arm_anatomy` / `limbs`)
            for arm_key in ("arm_anatomy", "limbs"):
                abox = zmap.get(arm_key)
                if not (isinstance(abox, (list, tuple)) and len(abox) == 4):
                    continue
                amet = measure_arm_tangle_anatomy_anomaly(img, abox)
                metrics["deterministic_checks"][f"arm_anatomy_{cid}"] = amet
                if amet["has_arm_anatomy_anomaly"]:
                    cname_zh = str((rub or {}).get("name") or cid)
                    sl_lock = (rub or {}).get("wardrobe_sleeve_lock") or {}
                    sl_phrase = str(sl_lock.get("canonical_phrase") or "")
                    defects.append(
                        _normalize_defect(
                            {
                                "domain": "body_cybernetics",
                                "defect_type": "arm_anatomy_error",
                                "severity": "high",
                                "char_id": str(cid),
                                "description": (
                                    f"角色「{cname_zh}」手臂/关节区域检测到肢体缠绕、杂线粘连或多关节结构异常"
                                    f"（破碎扫描行占比 {amet['fragmented_row_ratio']:.0%}，线条密度 {amet['ink_ratio']:.0%}），"
                                    "建议局部重绘清晰分离的肩-肘-腕自然手臂结构。"
                                ),
                                "bbox_norm": [float(v) for v in abox],
                                "repair_strategy": "localized_inpaint_charref",
                                "repair_prompt": (
                                    f"Clean, anatomically accurate anime arms and elbows for {cname_zh} matching Picture 1: "
                                    "clear natural connection from shoulder to upper arm to elbow to forearm to wrist with crisp G-pen outlines"
                                    + (f", wearing {sl_phrase}" if sl_phrase else "")
                                    + " (strictly zero tangled arms, zero extra elbows, zero fused limbs)."
                                ),
                                "repair_negative": (
                                    "tangled arms, fused limbs, overlapping messy arms, extra elbow, extra joint, twisted forearm, "
                                    "disconnected arm, deformed elbow, spaghetti limbs, extra fingers"
                                ),
                                "recommended_denoise": 0.80,
                            }
                        )
                    )

            # 2D. Same-Scene Wardrobe / Sleeve-Length Pixel Consistency Audit (`sleeves` / `forearms`)
            for sl_key in ("sleeves", "forearms"):
                sbox = zmap.get(sl_key)
                if not (isinstance(sbox, (list, tuple)) and len(sbox) == 4):
                    continue
                sl_lock = (rub or {}).get("wardrobe_sleeve_lock") or {}
                exp_sl = str(sl_lock.get("sleeve_length") or "unspecified")
                prev_im_for_sl: Image.Image | None = None
                if scene_rubric.get("enforce_cross_panel_scene_match") and prev_pnl is not None:
                    p_art = resolve_project_asset(
                        pdir, prev_pnl.get("image_path"), [pdir / "panels" / f"{prev_pnl.get('id')}.png"]
                    )
                    if p_art is not None and p_art.is_file():
                        prev_im_for_sl = load_qa_image(p_art)
                sl_met = measure_sleeve_length_consistency(
                    img,
                    sbox,
                    exp_sl,
                    prev_img=prev_im_for_sl,
                    prev_sleeve_bbox_norm=zmap.get("prev_sleeves") or zmap.get("prev_forearms"),
                )
                metrics["deterministic_checks"][f"sleeve_outfit_{cid}"] = sl_met
                if sl_met["has_sleeve_drift"]:
                    cname_zh = str((rub or {}).get("name") or cid)
                    exp_zh = str(sl_lock.get("label_zh") or exp_sl)
                    sl_phrase = str(sl_lock.get("canonical_phrase") or f"{exp_sl.replace('_', '-')} outfit")
                    sl_neg = str(sl_lock.get("forbidden_negative") or "mismatched sleeve length")
                    defects.append(
                        _normalize_defect(
                            {
                                "domain": "costume_props",
                                "defect_type": "sleeve_outfit_drift",
                                "severity": "high",
                                "char_id": str(cid),
                                "description": (
                                    f"角色「{cname_zh}」袖长/前臂服饰与角色设定或同场景前格不一致（设定：{exp_zh}，"
                                    f"当前前臂裸露皮肤占比 {sl_met['skin_ratio']:.0%} / 布料覆盖占比 {sl_met['fabric_ratio']:.0%}），"
                                    "建议局部修复锁定一致的袖长剪裁。"
                                ),
                                "bbox_norm": [float(v) for v in sbox],
                                "repair_strategy": "localized_inpaint_charref",
                                "repair_prompt": (
                                    f"Strictly match Picture 1's canonical sleeve length and upper garment for {cname_zh}: "
                                    f"{sl_phrase}, seamlessly blending with surrounding manga linework and warm lighting."
                                ),
                                "repair_negative": sl_neg,
                                "recommended_denoise": 0.78,
                            }
                        )
                    )

        # 2E. Prompt-vs-Template Explicit Sleeve Contradiction Check (zero false positives: fires ONLY on explicit conflict)
        pnl_prompt_txt = f"{pnl.get('prompt_natural') or ''} {pnl.get('action_and_expression') or ''}".strip()
        cast_ids_pnl = [str(c) for c in (pnl.get("character_ids") or []) if c]
        if pnl_prompt_txt and cast_ids_pnl:
            panel_wide_sl = classify_prompt_sleeve_regime(pnl_prompt_txt)
            cmap_local = {
                str(c.get("id") or ""): c
                for c in (manifest.get("characters") or [])
                if isinstance(c, dict)
            }
            for rub in rubric:
                cid = rub["char_id"]
                sl_lock = rub.get("wardrobe_sleeve_lock") or {}
                exp_sl = str(sl_lock.get("sleeve_length") or "unspecified")
                if exp_sl == "unspecified":
                    continue
                ch_obj = cmap_local.get(cid)
                ch_sl = classify_character_sleeve_in_prompt(pnl_prompt_txt, ch_obj) if ch_obj else ""
                eff_sl = ch_sl or (panel_wide_sl if len(cast_ids_pnl) == 1 else "")
                if eff_sl and eff_sl != exp_sl and not any(
                    d["defect_type"] == "sleeve_outfit_drift" and d["char_id"] == cid for d in defects
                ):
                    metrics["deterministic_checks"][f"sleeve_prompt_conflict_{cid}"] = {
                        "expected_sleeve_length": exp_sl,
                        "prompt_sleeve_length": eff_sl,
                        "has_conflict": True,
                    }
                    defects.append(
                        _normalize_defect(
                            {
                                "domain": "costume_props",
                                "defect_type": "sleeve_outfit_drift",
                                "severity": "medium",
                                "char_id": cid,
                                "description": (
                                    f"角色「{rub['name']}」分格提示词出现「{eff_sl}」袖长描述，与设定锁定的「{sl_lock.get('label_zh') or exp_sl}」冲突，"
                                    "易造成同场景袖长漂移。"
                                ),
                                "bbox_norm": [0.0, 0.0, 1.0, 1.0],
                                "repair_strategy": "full_panel_rerender",
                                "repair_prompt": str(sl_lock.get("canonical_phrase") or ""),
                                "repair_negative": str(sl_lock.get("forbidden_negative") or "mismatched sleeve length"),
                                "recommended_denoise": 0.80,
                            }
                        )
                    )

    # 2D. Hard 2D Anime Style-Lock, Skin-Tone, Gender Presentation & Foreground Opacity deterministic checks!
    # NOTE (Style Lock v2): Audits ALL characters in `rubric` (removed legacy `break` that skipped character #2!).
    if check_face and not metrics["monochrome_expected"] and min(iw, ih) >= 4:
        from .style_lock import (
            IMMUTABLE_MALE_NEGATIVE_GUARD,
            IMMUTABLE_SOLID_CHARACTER_NEGATIVE_GUARD,
            is_hologram_character,
            is_male_character,
            measure_foreground_translucency_bleed,
        )

        cmap_ss = {
            str(c.get("id") or ""): c
            for c in (manifest.get("characters") or [])
            if isinstance(c, dict)
        }
        pnl_prompt_all = f"{pnl.get('prompt_natural') or ''} {pnl.get('action_and_expression') or ''}"
        pnl_neg_all = str(pnl.get("negative_prompt") or "")
        for rub in rubric:
            cid = rub["char_id"]
            rp_str = str(rub.get("ref_path") or "")
            ref_im_obj: Image.Image | None = None
            # Whole-frame warm pixels in a wide / multi-character shot cannot be
            # assigned to an individual. A supplied face ROI or solo closeup can.
            isolated = len(rubric) == 1 and pnl.get("role") in ("portrait", "closeup", "extreme_closeup")
            if rp_str and (isolated or cid in (character_regions or {})) and Path(rp_str).is_file():
                try:
                    with Image.open(rp_str) as r_tmp:
                        ref_im_obj = r_tmp.convert("RGB").copy()
                except Exception:
                    ref_im_obj = None
            if ref_im_obj is not None:
                c_roi = None
                if isinstance(character_regions, dict) and isinstance(character_regions.get(cid), (list, tuple)) and len(character_regions[cid]) == 4:
                    cand_roi = tuple(float(v) for v in character_regions[cid])
                    roi_area = max(0.0, cand_roi[2] - cand_roi[0]) * max(0.0, cand_roi[3] - cand_roi[1])
                    # Use per-character ROI when multiple characters share the panel OR the ROI covers a full portrait (>=15% area);
                    # tiny eye-only boxes (<15% area) on solo panels have too few cheek/neck pixels for skin-flatness stats.
                    if len(rubric) > 1 or roi_area >= 0.15:
                        c_roi = cand_roi  # type: ignore[assignment]
                ss_met = measure_style_and_skin_consistency(img, ref_im_obj, bbox_norm=c_roi)
                metrics["deterministic_checks"][f"style_skin_{cid}"] = ss_met
                if ss_met.get("has_skin_tone_drift"):
                    defects.append(
                        _normalize_defect(
                            {
                                "domain": "face_head",
                                "defect_type": "skin_tone_drift",
                                "severity": "high" if ss_met["skin_delta_e"] >= 20.0 else "medium",
                                "char_id": cid,
                                "description": (
                                    f"角色「{rub['name']}」肤色相对设定参考图发生明显偏移（Lab ΔE={ss_met['skin_delta_e']:.1f}，ΔL={ss_met['delta_L']:+.1f}），"
                                    "出现偏暗/古铜或橄榄棕肤色漂移，建议重新锁定 2D 清透赛璐璐肤色。"
                                ),
                                "bbox_norm": list(c_roi) if c_roi else [0.15, 0.05, 0.85, 0.65],
                                "repair_strategy": "localized_inpaint_charref",
                                "repair_prompt": (
                                    f"Match {rub['name']}'s exact fair-light warm pale-ivory 2D Japanese anime cel skin tone "
                                    "verbatim from reference Picture, clean flat-to-soft watercolor cel shading."
                                ),
                                "repair_negative": "darkened tanned skin drift, bronze olive skin, semi-realistic skin shading, oil painting",
                                "recommended_denoise": 0.72,
                            }
                        )
                    )
                if ss_met.get("has_style_realism_drift"):
                    defects.append(
                        _normalize_defect(
                            {
                                "domain": "artifact_hygiene",
                                "defect_type": "style_realism_drift",
                                "severity": "high" if ss_met["cel_flatness_score"] < 45.0 else "medium",
                                "char_id": cid,
                                "description": (
                                    f"角色「{rub['name']}」画风向半写实/厚涂排线漂移（2D 赛璐璐平涂分 {ss_met['cel_flatness_score']:.0f}/100，"
                                    f"微渐变噪声 {ss_met['micro_grad_mean']:.2f}），与全篇统一 2D 日漫手绘赛璐璐画风冲突。"
                                ),
                                "bbox_norm": [0.05, 0.05, 0.95, 0.95],
                                "repair_strategy": "full_panel_rerender",
                                "repair_prompt": (
                                    "Unified modern Japanese 2D cel-watercolor anime illustration, clean flat-to-soft anime cel shading, "
                                    "delicate thin dark-sepia G-pen outlines."
                                ),
                                "repair_negative": (
                                    "semi-realistic, realistic skin pores, heavy realistic cross-hatching, Western comic shading, "
                                    "oil painting, 3D subsurface scattering, photorealistic lighting"
                                ),
                                "recommended_denoise": 0.82,
                            }
                        )
                    )

            # Male Gender Presentation Drift check (catches feminizing prompt leaks / square-jaw negative bugs like p2_3!)
            ch_entry = cmap_ss.get(cid)
            if ch_entry and is_male_character(ch_entry):
                has_fem_leak = len(rubric) == 1 and bool(re.search(r"delicate\s+pointed\s+chin|stylized\s+anime\s+lips|glossy\s+pink\s+lips|rosy\s+blush", pnl_prompt_all, re.I))
                has_neg_jaw_block = bool(re.search(r"\bsquare\s+jaw\b|\bblocky\s+chin\b", pnl_neg_all, re.I))
                if has_fem_leak or has_neg_jaw_block:
                    metrics["deterministic_checks"][f"gender_presentation_{cid}"] = {
                        "has_feminizing_prompt_leak": has_fem_leak,
                        "has_anti_masculine_negative_leak": has_neg_jaw_block,
                    }
                    defects.append(
                        _normalize_defect(
                            {
                                "domain": "face_head",
                                "defect_type": "gender_presentation_drift",
                                "severity": "high",
                                "char_id": cid,
                                "description": (
                                    f"男性角色「{rub['name']}」检测到乙女/女性化脸型诱因（提示词含柔化下巴/唇部描写或负向词屏蔽了硬朗下颌线），"
                                    "易导致男性角色女性化漂移。"
                                ),
                                "bbox_norm": [0.15, 0.05, 0.85, 0.65],
                                "repair_strategy": "full_panel_rerender",
                                "repair_prompt": (
                                    f"Crisp masculine Japanese anime male portrait of {rub['name']}, defined clean male jawline, "
                                    "natural matte male lips, composed sharp anime male eyes."
                                ),
                                "repair_negative": IMMUTABLE_MALE_NEGATIVE_GUARD,
                                "recommended_denoise": 0.76,
                            }
                        )
                    )

        # Solid-Character Foreground Translucency / Backlit Ghosting Bleed check (`p22_3` & `p22_2` guard!)
        has_solid_cast = any(not is_hologram_character(cmap_ss.get(r["char_id"])) for r in rubric) if rubric else True
        if has_solid_cast:
            fg_cached_path = pdir / "animatic_cache" / "layers" / f"{panel_id}_fg.png"
            fg_alpha_qa = None
            if fg_cached_path.is_file():
                try:
                    import numpy as _np

                    with Image.open(fg_cached_path) as fim_qa:
                        fg_alpha_qa = _np.asarray(fim_qa.convert("RGBA"), dtype=_np.uint8)[..., 3]
                except Exception:
                    fg_alpha_qa = None
            tmet = measure_foreground_translucency_bleed(img, fg_alpha_qa)
            metrics["deterministic_checks"]["foreground_translucency"] = tmet
            if tmet.get("has_translucency_bleed"):
                defects.append(
                    _normalize_defect(
                        {
                            "domain": "artifact_hygiene",
                            "defect_type": "foreground_translucency_bleed",
                            "severity": "high",
                            "char_id": rubric[0]["char_id"] if rubric else "",
                            "description": (
                                f"前景角色检测到逆光半透明/背景穿透漂移（穿透分 {tmet['translucency_score']:.2f}，"
                                f"主体中心暗线占比 {tmet['center_dark_ink']:.1%}），建议以实心前景重绘并开启 BiRefNet 实心核心保护。"
                            ),
                            "bbox_norm": [0.10, 0.05, 0.90, 0.95],
                            "repair_strategy": "full_panel_rerender",
                            "repair_prompt": (
                                "100% solid opaque physical anime character with crisp dark-sepia G-pen outlines on hair and clothing, "
                                "zero background bleed-through."
                            ),
                            "repair_negative": IMMUTABLE_SOLID_CHARACTER_NEGATIVE_GUARD,
                            "recommended_denoise": 0.85,
                        }
                    )
                )

    # 3. Domain: Cross-Panel Scene & Environment Continuity deterministic check!
    prev_panel_path: Path | None = None
    if check_scene and scene_rubric.get("enforce_cross_panel_scene_match") and prev_pnl is not None:
        prev_pid = str(prev_pnl.get("id") or "")
        prev_panel_path = resolve_project_asset(pdir, prev_pnl.get("image_path"), [pdir / "panels" / f"{prev_pid}.png"])
        raw_prev = load_qa_image(prev_panel_path) if prev_panel_path is not None else None
        if raw_prev is not None:
            smet = measure_cross_panel_scene_drift(raw_prev, img)
            metrics["deterministic_checks"][f"scene_continuity_{prev_pid}_to_{panel_id}"] = smet
            if smet["has_scene_drift"]:
                loc_label = scene_rubric.get("location_name") or scene_rubric.get("location_id") or "同一场景"
                defects.append(
                    _normalize_defect(
                        {
                            "domain": "scene_environment",
                            "defect_type": "scene_palette_drift",
                            "severity": "high",
                            "char_id": "",
                            "description": (
                                f"同场景相邻分格（{prev_pid} → {panel_id} · {loc_label}）光影与色温跳变明显"
                                f"（环境亮度差 {smet['delta_luminance']:.2f}、冷暖色温差 {smet['delta_warmth']:.2f}），建议统一场景光线与氛围。"
                            ),
                            "bbox_norm": [0.0, 0.0, 1.0, 1.0],
                            "repair_strategy": "full_panel_rerender",
                            "repair_prompt": scene_rubric.get("scene_environment_lock") or scene_rubric.get("expected_lighting") or "",
                            "repair_negative": "different room, sudden time-of-day lighting jump, mismatched background palette",
                            "recommended_denoise": 0.85,
                        }
                    )
                )

    if not region_only or img is None:
        defects.extend(quality["defects"])
    elif quality["defects"]:
        for check in checks:
            if check["status"] == "fail":
                check["status"] = "outside_scope"
    measured = {ch["code"] for ch in checks}
    for code, values in metrics["deterministic_checks"].items():
        if code not in measured:
            checks.append({"code": code, "status": "measured", "metrics": values})

    # Optional existing critic. Fatal signal failures never require a model call.
    verified_dimensions: set[str] = set()
    vlm_summary = ""
    vlm_score: int | None = None
    vlm_domain_scores: dict[str, int] = {}
    if img is not None and not metrics.get("low_information") and vlm_config and session is not None and (vlm_config.get("base_url") or vlm_config.get("api_key") or vlm_config.get("provider")):
        vlm_res = await _call_vlm_visual_critic(
            session,
            panel_path,
            rubric,
            scene_rubric,
            pnl,
            vlm_config,
            prev_panel_path=prev_panel_path,
        )
        inspector_mode = "hybrid_vlm_full_scope"
        verified = vlm_res.get("verified_dimensions")
        if isinstance(verified, list) and audit_scope == "full":
            verified_dimensions = {key for key in _SEMANTIC_DIMENSIONS if key in verified}
            if not prev_panel_path:
                verified_dimensions.discard("pose_repetition")
            if not pnl.get("beat_summary"):
                verified_dimensions.discard("story_action")
        vlm_summary = str(vlm_res.get("summary") or "").strip()
        if vlm_res.get("score") is not None:
            vlm_score = max(0, min(100, int(round(float(vlm_res["score"])))))
        if isinstance(vlm_res.get("domain_scores"), dict):
            for dk, dv in vlm_res["domain_scores"].items():
                if dk in ("face_head", "body_cybernetics", "costume_props", "scene_environment", "artifact_hygiene"):
                    vlm_domain_scores[dk] = max(0, min(100, int(round(float(dv)))))
        for raw_d in (vlm_res.get("defects") or []):
            if isinstance(raw_d, dict):
                nd = _normalize_defect(raw_d)
                if audit_scope == "full" or (
                    (audit_scope == "face" and nd["domain"] == "face_head")
                    or (audit_scope == "body" and nd["domain"] in ("body_cybernetics", "costume_props"))
                    or (audit_scope == "scene" and nd["domain"] in ("scene_environment", "artifact_hygiene"))
                ):
                    defects.append(nd)

    # Compute per-domain & overall scores cleanly
    domain_scores: dict[str, int] = {
        "face_head": 100,
        "body_cybernetics": 100,
        "costume_props": 100,
        "scene_environment": 100,
        "artifact_hygiene": 100,
    }
    for d in defects:
        dom = d.get("domain") or "artifact_hygiene"
        deduct = 28 if d["severity"] == "high" else (15 if d["severity"] == "medium" else 6)
        domain_scores[dom] = max(0, domain_scores.get(dom, 100) - deduct)
        if d["defect_type"] == "monochrome_color_bleed":
            domain_scores["costume_props"] = max(0, domain_scores["costume_props"] - deduct)
        elif d["defect_type"] in ("ai_baked_text_or_bubble", "corner_watermark_artifact"):
            for affected in ("scene_environment", "face_head"):
                domain_scores[affected] = max(0, domain_scores[affected] - deduct)
    for dk, dv in vlm_domain_scores.items():
        domain_scores[dk] = min(domain_scores[dk], dv)

    penalty = sum(26 if d["severity"] == "high" else (14 if d["severity"] == "medium" else 5) for d in defects)
    # Keep unlocalized, unverified anatomy distinct from a clean, measured region.
    has_regions = any(k.startswith(("eye_color_", "cybernetic_", "arm_anatomy_", "sleeve_outfit_"))
                      for k in metrics["deterministic_checks"])
    ceiling = 100
    if metrics["source_status"] in ("missing", "unreadable", "invalid_crop", "low_information"):
        ceiling = min(ceiling, 88)
    codes = {d["defect_type"] for d in defects}
    if "source_structure_mismatch" in codes:
        ceiling = min(ceiling, 48)
        domain_scores["scene_environment"] = min(48, domain_scores["scene_environment"])
    if "blank_or_low_entropy_panel" in codes:
        ceiling = 0 if img is None else 10
        domain_scores = {k: min(ceiling, v) for k, v in domain_scores.items()}
    metrics["score_ceiling"] = ceiling
    domain_scores["scene_lighting"] = domain_scores["scene_environment"]
    det_score = min(ceiling, max(0, 100 - penalty))
    final_score = min(vlm_score, det_score) if vlm_score is not None else det_score
    passed = (final_score >= 82) and not any(d["severity"] == "high" for d in defects)

    unverified = [label for key, label in _SEMANTIC_DIMENSIONS.items() if key not in verified_dimensions]
    if defects:
        ordered = sorted(defects, key=lambda d: d.get("priority", "P2"))
        feedback = "检测到" + "；".join(d["description"] for d in ordered[:5])
    else:
        measured_count = sum(c["status"] not in ("skipped", "outside_scope") for c in checks)
        feedback = f"已执行 {measured_count} 项检查，" + ("已测基础项通过。" if passed else "已测项未达通过分数。")
        if vlm_summary and not re.search(r"发布|出版|上线|publish", vlm_summary, re.I):
            feedback += vlm_summary
        if not has_regions:
            feedback += "未标注的五官与肢体细节仍需人工复核。"
        if any(c["status"] == "skipped" for c in checks):
            feedback += "源图未能配准，无法验证重绘保真度。"
        if region_only:
            feedback += "本次仅评估指定局部。"

    if unverified:
        feedback += "未测维度建议人工抽检，包括" + "、".join(unverified) + "。"

    if persist_qa and not region_only:
        pnl["qa_score"] = final_score
        pnl["qa_feedback"] = feedback
        _write_json(mpath, manifest)
        try:
            save_workbench_panel_params(
                pdir,
                panel_id,
                {
                    "qa_score": final_score,
                    "qa_feedback": feedback,
                    "qa_domain_scores": domain_scores,
                    "qa_defects": defects,
                    "qa_checks": checks,
                    "qa_unverified_dimensions": unverified,
                    "qa_metrics": {k: v for k, v in metrics.items() if k != "deterministic_checks"},
                },
            )
        except Exception:
            pass

    return {
        "project_id": project_id,
        "panel_id": panel_id,
        "page": pg_num,
        "audit_scope": audit_scope,
        "inspector_mode": inspector_mode,
        "unverified_dimensions": unverified,
        "passed": passed,
        "score": final_score,
        "health_level": _health_level_for_score(final_score),
        "domain_scores": domain_scores,
        "summary": feedback,
        "defects": defects,
        "rubric": rubric,
        "scene_rubric": scene_rubric,
        "checks": checks,
        "negative_additions": list(dict.fromkeys(word.strip() for d in defects
                                                for word in d.get("negative_additions", "").split(",") if word.strip())),
        "metrics": metrics,
        "image_path": str(panel_path),
        "width": iw,
        "height": ih,
    }


async def inspect_page_visual_consistency(
    *,
    session: aiohttp.ClientSession | None,
    projects_dir: Path,
    project_id: str,
    page: int,
    vlm_config: dict[str, Any] | None = None,
    panel_character_regions: dict[str, dict[str, list[float]]] | None = None,
    panel_body_zones: dict[str, dict[str, dict[str, list[float]]]] | None = None,
    audit_scope: Literal["full", "face", "body", "scene"] = "full",
    persist_qa: bool = True,
) -> dict[str, Any]:
    """Audit EVERY rendered panel on a page across all 4 visual domains (including cross-panel scene continuity!)."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest = _read_json(pdir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")
    pg_dict = next((pg for pg in (manifest.get("pages") or []) if int(pg.get("page") or 0) == int(page)), None)
    if pg_dict is None:
        raise FileNotFoundError(f"Page {page} not found in '{project_id}'")

    panel_reports: list[dict[str, Any]] = []
    all_defects: list[dict[str, Any]] = []
    for pnl in sorted(pg_dict.get("panels") or [], key=lambda x: int(x.get("index_in_page") or 0)):
        pid = str(pnl.get("id") or "")
        art = resolve_project_asset(pdir, pnl.get("image_path"), [pdir / "panels" / f"{pid}.png"])
        if art is None or not art.is_file():
            continue
        rep = await inspect_panel_visual_consistency(
            session=session,
            projects_dir=projects_dir,
            project_id=project_id,
            panel_id=pid,
            vlm_config=vlm_config,
            character_regions=(panel_character_regions or {}).get(pid),
            body_zones=(panel_body_zones or {}).get(pid),
            audit_scope=audit_scope,
            persist_qa=persist_qa,
        )
        panel_reports.append(rep)
        for d in rep["defects"]:
            all_defects.append({"panel_id": pid, **d})

    avg_score = int(round(sum(r["score"] for r in panel_reports) / max(1, len(panel_reports))))
    domain_keys = ("face_head", "body_cybernetics", "costume_props", "scene_environment", "artifact_hygiene", "scene_lighting")
    agg_domain_scores: dict[str, int] = {}
    for dk in domain_keys:
        if panel_reports:
            agg_domain_scores[dk] = int(
                round(sum(int((r.get("domain_scores") or {}).get(dk, 100)) for r in panel_reports) / len(panel_reports))
            )
        else:
            agg_domain_scores[dk] = 0
    passed = bool(panel_reports) and all(r["passed"] for r in panel_reports)
    unverified = _unverified_union(panel_reports)
    if not panel_reports:
        page_summary = f"第 {int(page)} 页暂无已绘制分格，完成生图后可一键运行全页四维质检。"
    elif passed and not all_defects:
        page_summary = f"第 {int(page)} 页已测基础项通过（已检 {len(panel_reports)} 格，均分 {avg_score} 分）。"
    else:
        page_summary = (
            f"第 {int(page)} 页检测到 {len(all_defects)} 项视觉偏差（共 {len(panel_reports)} 格，均分 {avg_score} 分），"
            "可在右侧面板针对异常分格一键执行 AI 定向修复。"
        )
    if unverified and panel_reports:
        page_summary += "未测维度建议人工抽检。"
    return {
        "project_id": project_id,
        "page": int(page),
        "unverified_dimensions": unverified,
        "audit_scope": audit_scope,
        "panels_audited": len(panel_reports),
        "passed": passed,
        "score": avg_score,
        "average_score": avg_score,
        "health_level": _health_level_for_score(avg_score) if panel_reports else "pending",
        "checks": [{"panel_id": r["panel_id"], **c} for r in panel_reports for c in r["checks"]]
                  or [{"code": "rendered_panels", "status": "skipped", "detail": page_summary}],
        "domain_scores": agg_domain_scores,
        "summary": page_summary,
        "total_defects": len(all_defects),
        "defects": all_defects,
        "panel_reports": panel_reports,
    }


def _build_padded_ellipse_mask_data_url(
    img_w: int,
    img_h: int,
    bbox_norm: list[float],
    *,
    expand_frac: float = 0.08,
) -> tuple[str, tuple[int, int, int, int]]:
    nx0, ny0, nx1, ny1 = [max(0.0, min(1.0, float(v))) for v in bbox_norm]
    bw = max(0.02, nx1 - nx0)
    bh = max(0.02, ny1 - ny0)
    pad_x = bw * expand_frac
    pad_y = bh * expand_frac
    x0 = max(0, int(round((nx0 - pad_x) * img_w)))
    y0 = max(0, int(round((ny0 - pad_y) * img_h)))
    x1 = min(img_w, int(round((nx1 + pad_x) * img_w)))
    y1 = min(img_h, int(round((ny1 + pad_y) * img_h)))
    mask = Image.new("L", (img_w, img_h), 0)
    ImageDraw.Draw(mask).ellipse((x0, y0, max(x0 + 4, x1), max(y0 + 4, y1)), fill=255)
    return _pil_to_data_url(mask, "PNG"), (x0, y0, max(x0 + 4, x1), max(y0 + 4, y1))


def _defect_severity_penalty_sum(qa_report: dict[str, Any]) -> tuple[int, float]:
    """Return `(cyan_px_total, neck_and_joint_drift_metric)` for monotonic regression tracking."""
    checks = (qa_report.get("metrics") or {}).get("deterministic_checks") or {}
    cyan_total = 0
    cyber_total = 0.0
    for k, v in checks.items():
        if not isinstance(v, dict):
            continue
        if k.startswith("eye_color_"):
            cyan_total += int(v.get("cyan_pixel_count") or 0)
        elif k.startswith("cybernetic_neck_"):
            cyber_total += float(v.get("dark_ratio") or 0.0) + float(v.get("cyan_led_ratio") or 0.0) * 12.0
        elif k.startswith("cybernetic_"):
            cyber_total += float(v.get("neon_cyan_ratio") or 0.0) * 10.0 + float(v.get("heavy_black_ratio") or 0.0)
        elif k.startswith("arm_anatomy_"):
            cyber_total += float(v.get("fragmented_row_ratio") or 0.0) + float(v.get("ink_ratio") or 0.0)
        elif k.startswith("sleeve_outfit_"):
            if v.get("has_sleeve_drift"):
                cyber_total += 0.5 + abs(float(v.get("fabric_ratio") or 0.0) - float(v.get("skin_ratio") or 0.0)) * 0.3
    return cyan_total, round(cyber_total, 4)


async def repair_panel_defects(
    *,
    session: aiohttp.ClientSession,
    projects_dir: Path,
    project_id: str,
    panel_id: str,
    comfy_url: str = "http://127.0.0.1:8088",
    defects: list[dict[str, Any]] | None = None,
    vlm_config: dict[str, Any] | None = None,
    character_regions: dict[str, list[float]] | None = None,
    body_zones: dict[str, dict[str, list[float]]] | None = None,
    prev_panel_id: str | None = None,
    audit_scope: Literal["full", "face", "body", "scene"] = "full",
    max_rounds: int = 2,
    min_severity: Literal["low", "medium", "high"] = "medium",
    auto_rollback_on_regression: bool = True,
    seed: int = -1,
) -> dict[str, Any]:
    """Closed-Loop Full-Scope Self-Repair Agent across all 4 visual domains (Face, Body/Cybernetics, Costume, Scene)."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    mpath = pdir / "manifest.json"
    manifest = _read_json(mpath)
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    pg_num, pnl, _ = _find_panel_and_prev(manifest, panel_id)
    panel_path = resolve_project_asset(pdir, pnl.get("image_path"), [pdir / "panels" / f"{panel_id}.png"])
    if panel_path is None or not panel_path.is_file():
        raise FileNotFoundError(f"Panel '{panel_id}' has no rendered artwork yet in '{project_id}'")

    t0 = time.monotonic()
    _ensure_baseline_v1_archived(pdir, panel_id, panel_path)

    eff_regions: dict[str, list[float]] = {k: list(v) for k, v in (character_regions or {}).items()}
    eff_body_zones: dict[str, dict[str, list[float]]] = {
        cid: {zk: list(zb) for zk, zb in zmap.items()}
        for cid, zmap in (body_zones or {}).items()
        if isinstance(zmap, dict)
    }
    norm_explicit = [_normalize_defect(d) for d in (defects or []) if isinstance(d, dict)]
    for d in norm_explicit:
        if d["char_id"] and d["bbox_norm"]:
            if d["defect_type"] == "eye_color_bleed":
                eff_regions.setdefault(d["char_id"], list(d["bbox_norm"]))
            elif d["defect_type"] == "cybernetic_neck_drift":
                eff_body_zones.setdefault(d["char_id"], {}).setdefault("neck", list(d["bbox_norm"]))
            elif d["defect_type"] == "cybernetic_joint_drift":
                eff_body_zones.setdefault(d["char_id"], {}).setdefault("joints", list(d["bbox_norm"]))
            elif d["defect_type"] == "sleeve_outfit_drift":
                eff_body_zones.setdefault(d["char_id"], {}).setdefault("sleeves", list(d["bbox_norm"]))
            elif d["defect_type"] == "arm_anatomy_error":
                eff_body_zones.setdefault(d["char_id"], {}).setdefault("arm_anatomy", list(d["bbox_norm"]))

    baseline_qa = await inspect_panel_visual_consistency(
        session=session,
        projects_dir=projects_dir,
        project_id=project_id,
        panel_id=panel_id,
        vlm_config=vlm_config,
        character_regions=eff_regions or None,
        body_zones=eff_body_zones or None,
        prev_panel_id=prev_panel_id,
        audit_scope=audit_scope,
        persist_qa=False,
    )
    active_defects = norm_explicit if norm_explicit else list(baseline_qa["defects"])
    min_rank = _SEVERITY_RANK.get(min_severity, 2)
    actionable = [d for d in active_defects if _SEVERITY_RANK.get(d["severity"], 2) >= min_rank]

    gp_before = get_panel_generation_params(pdir, panel_id)
    before_version = int(gp_before.get("active_version") or 1)
    before_ver_entry = next(
        (v for v in (gp_before.get("versions") or []) if int(v.get("version") or 0) == before_version),
        None,
    )
    before_image_url = (
        str((before_ver_entry or {}).get("image_url") or "")
        or str(gp_before.get("image_url") or "")
        or _file_url_for(pdir, panel_path)
    )

    if not actionable:
        return {
            "status": "clean",
            "project_id": project_id,
            "panel_id": panel_id,
            "page": pg_num,
            "rounds_executed": 0,
            "repaired": False,
            "rolled_back": False,
            "score_before": baseline_qa["score"],
            "score_after": baseline_qa["score"],
            "domain_scores_before": baseline_qa["domain_scores"],
            "domain_scores_after": baseline_qa["domain_scores"],
            "passed": baseline_qa["passed"],
            "defects_before": active_defects,
            "defects_after": baseline_qa["defects"],
            "metrics_before": baseline_qa["metrics"],
            "metrics_after": baseline_qa["metrics"],
            "before_version": before_version,
            "after_version": before_version,
            "before_image_url": before_image_url,
            "after_image_url": before_image_url,
            "image_url": gp_before.get("image_url") or before_image_url,
            "versions": gp_before.get("versions") or [],
            "generation_params": gp_before,
            "actions": [],
            "elapsed_s": round(time.monotonic() - t0, 2),
        }

    wb_before = load_workbench_meta(pdir)
    pmeta_before = (wb_before.get("panels") or {}).get(panel_id) or {}
    best_version = int(pmeta_before.get("active_version") or 1)
    best_score = int(baseline_qa["score"])
    best_cyan, best_cyber = _defect_severity_penalty_sum(baseline_qa)

    actions_log: list[dict[str, Any]] = []
    rounds_run = 0
    rolled_back = False
    cap_rounds = max(1, min(3, int(max_rounds or 2)))
    latest_qa = baseline_qa
    pending_defects = list(actionable)

    style_prefix = (
        "Modern 2025 refined Japanese theatrical hand-drawn full-color 2D anime manga illustration, "
        "delicate crisp thin dark-sepia G-pen outlines, flat-to-soft anime cel-watercolor shading, seamless natural blend. "
    )

    for rnd in range(1, cap_rounds + 1):
        if not pending_defects:
            break
        rounds_run = rnd
        pending_defects.sort(key=lambda d: -_SEVERITY_RANK.get(d["severity"], 2))
        round_seed = (int(seed) + (rnd - 1) * 17) if int(seed) >= 0 else random.randint(10000, 999999)

        with Image.open(panel_path) as cur_im:
            iw, ih = cur_im.size

        for d_idx, defect in enumerate(pending_defects):
            strat = defect["repair_strategy"]
            cid = defect["char_id"]
            bbox = defect["bbox_norm"]
            step_seed = round_seed + d_idx * 13

            if strat == "face_detailer" and cid and bbox:
                hb = (
                    int(round(bbox[0] * iw)),
                    int(round(bbox[1] * ih)),
                    int(round(bbox[2] * iw)),
                    int(round(bbox[3] * ih)),
                )
                op_res = await refine_panel_character_face(
                    session=session,
                    projects_dir=projects_dir,
                    project_id=project_id,
                    panel_id=panel_id,
                    char_id=cid,
                    head_bbox=hb,
                    comfy_url=comfy_url,
                    expression_hint=defect["repair_prompt"] or defect["description"],
                    extra_negative=defect["repair_negative"],
                    denoise=min(0.74, defect["recommended_denoise"]),
                    seed=step_seed,
                )
            elif strat in ("localized_inpaint", "localized_inpaint_charref") and bbox:
                exp_frac = 0.14 if defect["defect_type"] in ("eye_color_bleed", "cybernetic_neck_drift") else 0.10
                mask_du, px_box = _build_padded_ellipse_mask_data_url(iw, ih, bbox, expand_frac=exp_frac)
                refs: list[dict[str, str]] = []
                use_cref = strat == "localized_inpaint_charref"
                if use_cref and cid:
                    try:
                        # For full-body cybernetics/joints/costume, prefer full 3-view sheet if available!
                        ch_entry = next((c for c in (manifest.get("characters") or []) if isinstance(c, dict) and c.get("id") == cid), None)
                        if defect["domain"] in ("body_cybernetics", "costume_props") and ch_entry and ch_entry.get("reference_sheet_path") and Path(str(ch_entry["reference_sheet_path"])).is_file():
                            rp = Path(str(ch_entry["reference_sheet_path"]))
                            cname = str(ch_entry.get("name") or cid)
                        else:
                            rp, cname = _resolve_character_portrait_ref(pdir, manifest, cid)
                        refs = [{"name": cname, "role": "character", "path": str(rp)}]
                    except Exception:
                        use_cref = False
                else:
                    use_cref = False

                from .style_lock import union_negative_prompts

                rprompt = style_prefix + (defect["repair_prompt"] or f"Fix {defect['description']} cleanly matching surrounding anime art.")
                rneg = union_negative_prompts(
                    str(pnl.get("negative_prompt") or ""),
                    "semi-realistic, 3d render, blurry, seam line, deformed face, deformed eyes, extra limbs, text, speech bubble",
                    str(defect.get("repair_negative") or ""),
                )
                op_res = await execute_panel_operation(
                    session=session,
                    projects_dir=projects_dir,
                    comfy_url=comfy_url,
                    payload={
                        "project_id": project_id,
                        "panel_id": panel_id,
                        "target_kind": "panel",
                        "mode": "inpaint",
                        "role": "medium",
                        "use_project_defaults": True,
                        "mask_image_data_url": mask_du,
                        "inpaint_crop_only": True,
                        "crop_padding": 150,
                        "feather_radius": 10 if defect["defect_type"] == "cybernetic_neck_drift" else 12,
                        "mask_expand": 6 if defect["defect_type"] == "cybernetic_neck_drift" else 8,
                        "denoise": defect["recommended_denoise"],
                        "moss_inpaint_use_charref": use_cref,
                        "moss_image_strength": 0.94,
                        "seed": step_seed,
                        "prompt_natural": rprompt,
                        "prompt_danbooru": rprompt,
                        "negative_prompt": rneg,
                        "references": refs,
                    },
                )
                op_res["mask_px_box"] = list(px_box)
            else:
                base_p = str(pnl.get("prompt_natural") or "")
                base_n = str(pnl.get("negative_prompt") or "")
                corr_p = f"{base_p} {defect['repair_prompt']}".strip()
                corr_n = f"{base_n}, {defect['repair_negative']}".strip(", ")
                op_res = await execute_panel_operation(
                    session=session,
                    projects_dir=projects_dir,
                    comfy_url=comfy_url,
                    payload={
                        "project_id": project_id,
                        "panel_id": panel_id,
                        "page": pg_num,
                        "target_kind": "panel",
                        "mode": "t2i",
                        "role": str(pnl.get("role") or "medium"),
                        "use_project_defaults": True,
                        "width": iw,
                        "height": ih,
                        "seed": step_seed,
                        "prompt_natural": corr_p,
                        "prompt_danbooru": corr_p,
                        "negative_prompt": corr_n,
                    },
                )
            actions_log.append(
                {
                    "round": rnd,
                    "domain": defect["domain"],
                    "defect_type": defect["defect_type"],
                    "char_id": cid,
                    "strategy": strat,
                    "seed": op_res.get("seed"),
                    "version": (op_res.get("version_entry") or {}).get("version"),
                }
            )
            if strat == "full_panel_rerender":
                break

        post_qa = await inspect_panel_visual_consistency(
            session=session,
            projects_dir=projects_dir,
            project_id=project_id,
            panel_id=panel_id,
            vlm_config=vlm_config,
            character_regions=eff_regions or None,
            body_zones=eff_body_zones or None,
            prev_panel_id=prev_panel_id,
            audit_scope=audit_scope,
            persist_qa=True,
        )
        post_cyan, post_cyber = _defect_severity_penalty_sum(post_qa)
        improved = (
            (post_qa["score"] > best_score)
            or (post_qa["score"] == best_score and post_cyan < best_cyan)
            or (post_qa["score"] == best_score and post_cyber < best_cyber - 0.04)
        )
        regressed = (
            (post_qa["score"] < best_score)
            or (best_cyan > 0 and post_cyan > int(best_cyan * 1.15))
            or (best_cyber > 0.25 and post_cyber > best_cyber * 1.18)
        )

        if regressed and auto_rollback_on_regression:
            rollback_panel_version(projects_dir, project_id, panel_id, best_version)
            rolled_back = True
            latest_qa = baseline_qa
            break

        if improved or post_qa["passed"]:
            wb_cur = load_workbench_meta(pdir)
            best_version = int(((wb_cur.get("panels") or {}).get(panel_id) or {}).get("active_version") or best_version)
            best_score = int(post_qa["score"])
            best_cyan, best_cyber = post_cyan, post_cyber
        latest_qa = post_qa
        if post_qa["passed"]:
            break
        pending_defects = [
            d for d in post_qa["defects"]
            if _SEVERITY_RANK.get(d["severity"], 2) >= min_rank
        ]

    try:
        save_workbench_panel_params(
            pdir,
            panel_id,
            {
                "qa_score": latest_qa["score"],
                "qa_feedback": latest_qa["summary"],
                "qa_domain_scores": latest_qa["domain_scores"],
                "qa_defects": latest_qa["defects"],
                "repair_history": actions_log,
            },
        )
    except Exception:
        pass

    gp_after = get_panel_generation_params(pdir, panel_id)
    after_version = int(gp_after.get("active_version") or before_version)
    after_image_url = str(gp_after.get("image_url") or _file_url_for(pdir, panel_path))

    return {
        "status": "rolled_back" if rolled_back else ("repaired" if latest_qa["passed"] or latest_qa["score"] >= baseline_qa["score"] else "partial"),
        "project_id": project_id,
        "panel_id": panel_id,
        "page": pg_num,
        "audit_scope": audit_scope,
        "rounds_executed": rounds_run,
        "repaired": bool(actions_log) and not rolled_back,
        "rolled_back": rolled_back,
        "score_before": baseline_qa["score"],
        "score_after": latest_qa["score"],
        "domain_scores_before": baseline_qa["domain_scores"],
        "domain_scores_after": latest_qa["domain_scores"],
        "passed": latest_qa["passed"],
        "defects_before": active_defects,
        "defects_after": latest_qa["defects"],
        "metrics_before": baseline_qa["metrics"],
        "metrics_after": latest_qa["metrics"],
        "before_version": before_version,
        "after_version": after_version,
        "before_image_url": before_image_url,
        "after_image_url": after_image_url,
        "image_url": after_image_url,
        "versions": gp_after.get("versions") or [],
        "generation_params": gp_after,
        "actions": actions_log,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


async def inspect_project_visual_consistency(
    *,
    session: aiohttp.ClientSession | None,
    projects_dir: Path,
    project_id: str,
    vlm_config: dict[str, Any] | None = None,
    audit_scope: Literal["full", "face", "body", "scene"] = "full",
    persist_qa: bool = True,
    pages: list[int] | None = None,
) -> dict[str, Any]:
    """Whole-Book 4-Domain Visual QA Overview across ALL rendered pages of a project.

    Powering the Full-Book Storyboard Filmstrip Wall & 1-click "Jump to Next Flagged Panel".
    """
    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest = _read_json(pdir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    raw_pages = sorted(manifest.get("pages") or [], key=lambda p: int(p.get("page") or 0))
    page_filter = {int(p) for p in pages} if pages else None
    domain_keys = ("face_head", "body_cybernetics", "costume_props", "scene_environment", "artifact_hygiene", "scene_lighting")

    pages_out: list[dict[str, Any]] = []
    flagged_panels: list[dict[str, Any]] = []
    audited_scores: list[int] = []
    audited_domains: list[dict[str, int]] = []

    for pg in raw_pages:
        pg_num = int(pg.get("page") or 1)
        if page_filter is not None and pg_num not in page_filter:
            continue
        panels = sorted(pg.get("panels") or [], key=lambda x: int(x.get("index_in_page") or 0))
        rendered_panels = [
            pnl
            for pnl in panels
            if resolve_project_asset(pdir, pnl.get("image_path"), [pdir / "panels" / f"{pnl.get('id')}.png"]) is not None
        ]
        comp_path = resolve_project_asset(
            pdir,
            pg.get("composed_image_path"),
            [pdir / "pages" / f"page_{pg_num:02d}.png"],
        )
        page_img_url = (
            f"{_file_url_for(pdir, comp_path)}?t={int(comp_path.stat().st_mtime * 1000)}"
            if comp_path is not None
            else f"/api/workbench/projects/{project_id}/pages/{pg_num}/preview?w=480&t={int(time.time() * 1000)}"
        )

        if rendered_panels:
            pg_rep = await inspect_page_visual_consistency(
                session=session,
                projects_dir=projects_dir,
                project_id=project_id,
                page=pg_num,
                vlm_config=vlm_config,
                audit_scope=audit_scope,
                persist_qa=persist_qa,
            )
            pg_score = int(pg_rep["score"])
            pg_domains = dict(pg_rep["domain_scores"])
            pg_flagged_ids: list[str] = []
            for pr in pg_rep.get("panel_reports") or []:
                if not pr.get("passed") or int(pr.get("score") or 100) < 82 or bool(pr.get("defects")):
                    pid = str(pr.get("panel_id") or "")
                    if pid:
                        pg_flagged_ids.append(pid)
                        flagged_panels.append(
                            {
                                "page": pg_num,
                                "panel_id": pid,
                                "score": int(pr.get("score") or 0),
                                "defects_count": len(pr.get("defects") or []),
                            }
                        )
            audited_scores.append(pg_score)
            audited_domains.append(pg_domains)
            pages_out.append(
                {
                    "page": pg_num,
                    "template_id": str(pg.get("template_id") or "custom"),
                    "page_mood": str(pg.get("page_mood") or "present"),
                    "summary": str(pg.get("summary") or ""),
                    "panels_count": len(panels),
                    "rendered_count": len(rendered_panels),
                    "score": pg_score,
                    "unverified_dimensions": pg_rep["unverified_dimensions"],
                    "health_level": _health_level_for_score(pg_score),
                    "domain_scores": pg_domains,
                    "defects_count": int(pg_rep.get("total_defects") or 0),
                    "page_image_url": page_img_url,
                    "flagged_panel_ids": pg_flagged_ids,
                }
            )
        else:
            pages_out.append(
                {
                    "page": pg_num,
                    "template_id": str(pg.get("template_id") or "custom"),
                    "page_mood": str(pg.get("page_mood") or "present"),
                    "summary": str(pg.get("summary") or ""),
                    "panels_count": len(panels),
                    "rendered_count": 0,
                    "score": None,
                    "health_level": "pending",
                    "unverified_dimensions": list(_SEMANTIC_DIMENSIONS.values()),
                    "domain_scores": None,
                    "defects_count": 0,
                    "page_image_url": page_img_url,
                    "flagged_panel_ids": [],
                }
            )

    avg_score = int(round(sum(audited_scores) / len(audited_scores))) if audited_scores else 0
    agg_domains: dict[str, int] = {}
    for dk in domain_keys:
        if audited_domains:
            agg_domains[dk] = int(round(sum(d.get(dk, 100) for d in audited_domains) / len(audited_domains)))
        else:
            agg_domains[dk] = 0

    passed = (len(flagged_panels) == 0) and avg_score >= 82
    if not audited_scores:
        summary = f"全书共 {len(raw_pages)} 页，目前尚无已绘制分格，完成生图后即可运行全书四维视觉质检。"
    elif not flagged_panels:
        summary = f"全书已测基础项通过（已检查 {len(audited_scores)}/{len(raw_pages)} 页，全书均分 {avg_score} 分，0 格待精修）。"
    else:
        summary = (
            f"全书四维视觉质检完成（已核验 {len(audited_scores)}/{len(raw_pages)} 页，均分 {avg_score} 分，"
            f"发现 {len(flagged_panels)} 格存在待修偏差，可一键跳转或整页修复）。"
        )

    unverified = _unverified_union(pages_out)
    if unverified and audited_scores:
        summary += "未测维度建议人工抽检。"
    return {
        "project_id": project_id,
        "audit_scope": audit_scope,
        "unverified_dimensions": unverified,
        "pages_audited": len(audited_scores),
        "total_pages": len(raw_pages),
        "average_score": avg_score,
        "score": avg_score,
        "health_level": _health_level_for_score(avg_score) if audited_scores else "pending",
        "checks": [{"code": "page_visual_consistency", "page": pg["page"],
                    "status": ("skipped" if not pg["rendered_count"] else "fail" if pg["flagged_panel_ids"] else "pass"),
                    "metrics": {"rendered_count": pg["rendered_count"], "score": pg["score"]}} for pg in pages_out]
                  or [{"code": "rendered_pages", "status": "skipped", "detail": summary}],
        "passed": passed,
        "domain_scores": agg_domains,
        "flagged_panels_count": len(flagged_panels),
        "flagged_panels": flagged_panels,
        "pages": pages_out,
        "summary": summary,
    }


async def repair_page_defects(
    *,
    session: aiohttp.ClientSession,
    projects_dir: Path,
    project_id: str,
    page: int,
    comfy_url: str = "http://127.0.0.1:8088",
    panel_ids: list[str] | None = None,
    max_panels: int = 6,
    max_rounds: int = 2,
    min_severity: Literal["low", "medium", "high"] = "medium",
    audit_scope: Literal["full", "face", "body", "scene"] = "full",
    auto_rollback_on_regression: bool = True,
    vlm_config: dict[str, Any] | None = None,
    panel_character_regions: dict[str, dict[str, list[float]]] | None = None,
    panel_body_zones: dict[str, dict[str, dict[str, list[float]]]] | None = None,
    seed: int = -1,
    on_panel_repaired: Any = None,
) -> dict[str, Any]:
    """Batch Page Auto-Repair: sequentially repairs all flagged panels on a page with regression auto-rollback."""
    t0 = time.monotonic()
    qa_before = await inspect_page_visual_consistency(
        session=session,
        projects_dir=projects_dir,
        project_id=project_id,
        page=page,
        vlm_config=vlm_config,
        panel_character_regions=panel_character_regions,
        panel_body_zones=panel_body_zones,
        audit_scope=audit_scope,
        persist_qa=False,
    )
    min_rank = _SEVERITY_RANK.get(min_severity, 2)
    explicit_set = {str(x).strip() for x in (panel_ids or []) if str(x).strip()} or None

    targets: list[dict[str, Any]] = []
    for pr in qa_before.get("panel_reports") or []:
        pid = str(pr.get("panel_id") or "")
        if not pid:
            continue
        if explicit_set is not None and pid not in explicit_set:
            continue
        actionable = [
            d for d in (pr.get("defects") or [])
            if _SEVERITY_RANK.get(str(d.get("severity") or "medium"), 2) >= min_rank
        ]
        if actionable:
            targets.append({"panel_id": pid, "defects": actionable})

    cap = max(1, min(12, int(max_panels or 6)))
    targets = targets[:cap]

    if not targets:
        return {
            "status": "clean",
            "project_id": project_id,
            "page": int(page),
            "panels_attempted": 0,
            "repaired_count": 0,
            "rolled_back_count": 0,
            "skipped_count": 0,
            "score_before": qa_before["score"],
            "score_after": qa_before["score"],
            "domain_scores_before": qa_before["domain_scores"],
            "domain_scores_after": qa_before["domain_scores"],
            "page_qa_after": qa_before,
            "results": [],
            "summary": f"第 {int(page)} 页所有分格均未发现需自动修复的视觉缺陷（当前 {qa_before['score']} 分）。",
            "elapsed_s": round(time.monotonic() - t0, 2),
        }

    results: list[dict[str, Any]] = []
    repaired_count = 0
    rolled_back_count = 0
    skipped_count = 0

    for idx_t, item in enumerate(targets):
        pid = item["panel_id"]
        step_seed = (int(seed) + idx_t * 31) if int(seed) >= 0 else -1
        res = await repair_panel_defects(
            session=session,
            projects_dir=projects_dir,
            project_id=project_id,
            panel_id=pid,
            comfy_url=comfy_url,
            defects=item["defects"],
            vlm_config=vlm_config,
            character_regions=(panel_character_regions or {}).get(pid),
            body_zones=(panel_body_zones or {}).get(pid),
            audit_scope=audit_scope,
            max_rounds=max_rounds,
            min_severity=min_severity,
            auto_rollback_on_regression=auto_rollback_on_regression,
            seed=step_seed,
        )
        results.append(res)
        if res.get("repaired"):
            repaired_count += 1
        elif res.get("rolled_back"):
            rolled_back_count += 1
        else:
            skipped_count += 1

        if on_panel_repaired is not None:
            try:
                await on_panel_repaired(res)
            except Exception:
                pass

    qa_after = await inspect_page_visual_consistency(
        session=session,
        projects_dir=projects_dir,
        project_id=project_id,
        page=page,
        vlm_config=vlm_config,
        panel_character_regions=panel_character_regions,
        panel_body_zones=panel_body_zones,
        audit_scope=audit_scope,
        persist_qa=True,
    )
    overall_status = (
        "repaired"
        if (repaired_count > 0 and (qa_after["passed"] or qa_after["score"] >= qa_before["score"]))
        else ("clean" if not targets else "partial")
    )
    summary = (
        f"第 {int(page)} 页批量定向修复完成：处理 {len(targets)} 格（修复成功 {repaired_count} 格"
        + (f"，自动回滚防退化 {rolled_back_count} 格" if rolled_back_count else "")
        + f"），整页四维均分 {qa_before['score']} → {qa_after['score']} 分。"
    )
    return {
        "status": overall_status,
        "project_id": project_id,
        "page": int(page),
        "panels_attempted": len(targets),
        "repaired_count": repaired_count,
        "rolled_back_count": rolled_back_count,
        "skipped_count": skipped_count,
        "score_before": qa_before["score"],
        "score_after": qa_after["score"],
        "domain_scores_before": qa_before["domain_scores"],
        "domain_scores_after": qa_after["domain_scores"],
        "page_qa_after": qa_after,
        "results": results,
        "summary": summary,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
