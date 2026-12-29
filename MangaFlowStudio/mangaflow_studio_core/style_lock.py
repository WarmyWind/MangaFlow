"""Consistency Engine v2 (Style Lock v2) for MangaFlowStudio.

Zero-VRAM, pure NumPy + Pillow visual consistency engine closing all 5 structural drift leaks:
  1. Project-level `style_bible` persistence (Master Style Anchor @ 512px, Scene-Chain Anchor @ 384px,
     strict LoRA/parameter lock, per-character immutable gender shields, BiRefNet opaque-core guard).
  2. Quantitative 0-VRAM Style Fingerprint (`flat_cel`, `airbrush`, `ink_p95`, `dark_ink`,
     `highlight_wash`, `sat_median`, `lab_l/a/b`) & full-book `audit_project_style_coherence()`.
  3. Opaque-Core Anti-Ghosting BiRefNet Mask Hardening (`harden_birefnet_fg_alpha`) preventing
     white/backlit character semi-transparency (`mid_alpha_ratio > 0.28` auto-skip + solid `255` core).
  4. Unified Guard Compiler & UNION-Merge `negative_prompt` across T2I, I2I, Inpaint, & Face Detailer.
  5. Reversible, Ink-Protected Per-Scene CIELAB Tone Harmonizer (`L* < 28` & `L* > 95` untouched!).
"""

from __future__ import annotations

import copy
import math
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from .lettering_export import atomic_copy_file, atomic_save_image, render_scene_page_image
from .project_service import (
    _file_url_for,
    _read_json,
    _resolve_project_dir,
    _write_json,
    get_project_io_lock,
    load_workbench_meta,
    resolve_project_asset,
)


# ============================================================================
# 1. Canonical Style Bible Defaults & Immutable Guard Lexicons
# ============================================================================

DEFAULT_STYLE_BIBLE: dict[str, Any] = {
    "master_style_anchor_path": "",
    "master_style_anchor_url": "",
    "enable_style_anchor_ref": True,
    "style_anchor_size": 512,
    "enable_scene_chain_ref": True,
    "scene_chain_size": 384,
    "strict_style_lock": True,
    "enforce_gender_shields": True,
    "opaque_core_birefnet_guard": True,
    "auto_skip_bg_dedetail_on_inpaint": True,
    "harmonize_scene_tone_strength": 0.22,
    "locked_loras": [],
    "style_signature": {},
}

IMMUTABLE_MALE_POSITIVE_LOCK = (
    "crisp masculine Japanese anime facial structure, defined clean male jawline, "
    "natural matte male lips, sharp composed male anime eyes"
)
IMMUTABLE_MALE_NEGATIVE_GUARD = (
    "feminine face, girlish man, bishoujo eyes, eyelash extensions, glossy pink lips, "
    "lipstick, rosy blush on man, otome airbrush, soft painterly portrait, androgynous, "
    "feminine eyelashes, dainty chin"
)
IMMUTABLE_SOLID_CHARACTER_NEGATIVE_GUARD = (
    "translucent body, semi-transparent character, ghostly figure, "
    "background bleeding through hair, bleached translucent dress, fading ghost silhouette"
)
IMMUTABLE_2D_STYLE_NEGATIVE_GUARD = (
    "semi-realistic, realistic skin pores, photorealistic lighting, heavy realistic skin shading, "
    "heavy realistic cross-hatching, Western comic shading, oil painting, 3D subsurface scattering, "
    "darkened tanned skin drift, bronze olive skin drift"
)

_FEMINIZING_PROMPT_STRIP_RE = re.compile(
    r"(?:slender\s+tapered\s+v[\s-]*shaped\s+japanese\s+anime\s+jawline\s+and\s+delicate\s+pointed\s+chin|"
    r"delicate\s+pointed\s+chin|stylized\s+anime\s+lips|glossy\s+pink\s+lips|rosy\s+blush|"
    r"soft\s+feminine\s+eyes|dainty\s+eyelashes)",
    re.I,
)
_MALE_NEG_CONFLICT_RE = re.compile(
    r"^(?:square\s+jaw|blocky\s+chin|masculine\s+jaw|strong\s+jaw|broad\s+jaw)$",
    re.I,
)
_SOLID_TRANSLUCENT_PROMPT_STRIP_RE = re.compile(
    r"(?:semi[\s-]*transparent\s+(?:body|figure|dress|hair|character)|"
    r"translucent\s+(?:body|figure|character|skin)|ghostly\s+transparent)",
    re.I,
)

_FINGERPRINT_CACHE: dict[tuple[str, int], dict[str, float]] = {}


# ============================================================================
# 2. Pure-NumPy sRGB <-> CIE Lab & Style Fingerprint Extraction (0 GPU VRAM!)
# ============================================================================

def rgb_u8_to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """Fast vectorized sRGB [0..255] -> CIE Lab (D65) float32 array."""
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


def lab_to_rgb_u8(lab: np.ndarray) -> np.ndarray:
    """Fast vectorized CIE Lab (D65) float32 -> sRGB [0..255] uint8 array."""
    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0
    eps = 0.008856
    kappa = 903.3
    x = np.where(fx ** 3 > eps, fx ** 3, (116.0 * fx - 16.0) / kappa) * 0.95047
    y = np.where(L > kappa * eps, ((L + 16.0) / 116.0) ** 3, L / kappa) * 1.00000
    z = np.where(fz ** 3 > eps, fz ** 3, (116.0 * fz - 16.0) / kappa) * 1.08883
    r_lin = x * 3.2404542 - y * 1.5371385 - z * 0.4985314
    g_lin = -x * 0.9692660 + y * 1.8760108 + z * 0.0415560
    b_lin = x * 0.0556434 - y * 0.2040259 + z * 1.0572252
    lin = np.clip(np.stack([r_lin, g_lin, b_lin], axis=-1), 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(np.maximum(lin, 1e-8), 1.0 / 2.4) - 0.055)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def compute_image_style_fingerprint(img_or_path: Image.Image | Path | str) -> dict[str, float]:
    """Compute a fast (~12ms) 0-VRAM quantitative 2D anime style fingerprint for a panel or ref sheet.

    Returns exact `#305` signature keys:
      `flat_cel`, `airbrush`, `ink_p95`, `dark_ink`, `highlight_wash`, `sat_median`, `lab_l`, `lab_a`, `lab_b`.
    """
    cache_key: tuple[str, int] | None = None
    if isinstance(img_or_path, (str, Path)):
        p = Path(img_or_path)
        st = p.stat()
        cache_key = (str(p.resolve()), int(st.st_mtime_ns))
        cached = _FINGERPRINT_CACHE.get(cache_key)
        if cached is not None:
            return dict(cached)
        with Image.open(p) as raw:
            im = raw.convert("RGB")
            im.thumbnail((256, 256), Image.Resampling.BILINEAR)
            arr = np.asarray(im, dtype=np.uint8)
    else:
        im = img_or_path.convert("RGB").copy()
        im.thumbnail((256, 256), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.uint8)

    lab = rgb_u8_to_lab(arr)
    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]

    # Spatial luminance gradients (proxy for crisp 2D G-pen ink lines vs continuous airbrush shading)
    gx = np.abs(L[:, 1:] - L[:, :-1])
    gy = np.abs(L[1:, :] - L[:-1, :])
    gmag = np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2)

    # Interior non-edge pixels (exclude hard ink line steps >= 10.0)
    non_edge = gmag < 10.0
    if bool(non_edge.any()):
        ne_g = gmag[non_edge]
        flat_cel = float((ne_g < 2.0).mean())
        # Smooth continuous mid-gradient airbrush / painterly shading band (1.4..7.5 Lab/px)
        airbrush = float(((ne_g >= 1.4) & (ne_g <= 7.5)).mean())
    else:
        flat_cel = 0.0
        airbrush = 0.0

    # Ink crispness & edge-gated true ink line density (invariant to dark night-sky fills!)
    ink_p95 = float(np.percentile(gmag, 95)) if gmag.size else 0.0
    p02_l = float(np.percentile(L, 2.0)) if L.size else 0.0
    p98_l = float(np.percentile(L, 98.0)) if L.size else 100.0
    l_span = max(1.0, p98_l - p02_l)
    # Normalize ink crispness on dim low-key scenes (e.g. midnight/TV rooms) so sharp dark ink isn't penalized
    dr_scale = max(0.45, min(1.0, l_span / 72.0))
    ink_p95_norm = ink_p95 / dr_scale

    # Edge-gated dark-stroke ink line density: counts ONLY dark pixels sitting on actual sharp contours
    # (never saturates at 1.0 on flat dark night skies or shadow fills!).
    L_inner = L[:-1, :-1]
    ink_stroke_raw = float(((L_inner < 38.0) & (gmag >= 9.0)).mean()) if gmag.size else 0.0
    ink_line_density = min(1.0, ink_stroke_raw * 6.5)

    # Legacy dark-area metric retained for backward compatibility in ref sheet telemetry
    dark_mask = L < 30.0
    dark_ink_raw = float(dark_mask.mean())
    dark_ink = min(1.0, dark_ink_raw * 3.0)

    # Saturation & highlight washout (detects pale bleached watercolor washout like p4_3 / p17_1)
    rf = arr[..., 0].astype(np.float32) / 255.0
    gf = arr[..., 1].astype(np.float32) / 255.0
    bf = arr[..., 2].astype(np.float32) / 255.0
    cmax = np.maximum(np.maximum(rf, gf), bf)
    cmin = np.minimum(np.minimum(rf, gf), bf)
    sat = np.where(cmax > 1e-4, (cmax - cmin) / np.maximum(cmax, 1e-4), 0.0)

    highlight_wash = float(((L > 90.0) & (sat < 0.10)).mean())
    sat_median = float(np.median(sat))

    sig = {
        "flat_cel": round(flat_cel, 4),
        "airbrush": round(airbrush, 4),
        "ink_p95": round(ink_p95, 2),
        "ink_p95_norm": round(ink_p95_norm, 2),
        "ink_line_density": round(ink_line_density, 4),
        "dark_ink": round(dark_ink, 4),
        "highlight_wash": round(highlight_wash, 4),
        "sat_median": round(sat_median, 4),
        "lab_l": round(float(np.median(L)), 2),
        "lab_a": round(float(np.median(a)), 2),
        "lab_b": round(float(np.median(b)), 2),
    }
    if cache_key is not None:
        if len(_FINGERPRINT_CACHE) > 2048:
            _FINGERPRINT_CACHE.clear()
        _FINGERPRINT_CACHE[cache_key] = dict(sig)
    return sig


# Convenient alias for callers expecting the shorter name
compute_style_fingerprint = compute_image_style_fingerprint


def is_portrait_ref_style_compatible(portrait_path: Path, turnaround_path: Path) -> bool:
    """Verify whether an auto-discovered `ref_<cid>_portrait.png` matches its canonical turnaround sheet's 2D cel style.

    Prevents silent oscillation onto airbrushed otome portrait sheets (like `ref_xiaowang_portrait.png` with 4.2x
    higher airbrush & softer ink than `ref_xiaowang.png`!).
    """
    if not portrait_path.is_file() or not turnaround_path.is_file():
        return True
    try:
        sp = compute_image_style_fingerprint(portrait_path)
        st = compute_image_style_fingerprint(turnaround_path)
    except Exception:
        return True
    # Reject portrait ref when it is drastically more airbrushed or washed out than canonical turnaround
    if sp["airbrush"] > max(0.22, st["airbrush"] * 2.1):
        return False
    if st["ink_p95"] >= 18.0 and sp["ink_p95"] < st["ink_p95"] * 0.55:
        return False
    if abs(sp["flat_cel"] - st["flat_cel"]) > 0.25:
        return False
    return True


def is_anchor_cast_compatible(
    anchor_char_ids: list[str] | set[str] | tuple[str, ...] | None,
    panel_char_ids: list[str] | set[str] | tuple[str, ...] | None,
) -> bool:
    """Cast-Subset Anchor Safety Gate (`#324`).

    Prevents `moss_image_charref_v2` from leaking extra uninvited characters out of a multi-character
    Master Style Anchor or Scene-Chain Anchor into solo or distinct-cast panels:
      - Compatible iff `anchor_char_ids` is empty (pure scenery / style-only frame)
        OR `set(anchor_char_ids).issubset(set(panel_char_ids))`.
    """
    a_set = {str(c).strip().lower() for c in (anchor_char_ids or []) if str(c).strip()}
    if not a_set:
        return True
    p_set = {str(c).strip().lower() for c in (panel_char_ids or []) if str(c).strip()}
    return a_set.issubset(p_set)


def resolve_panel_cast_ids_for_asset(
    pdir: Path,
    manifest: dict[str, Any] | None,
    asset_path: str | Path | None,
) -> list[str]:
    """Determine which `character_ids` appear inside an anchor image path (from manifest panels or filename)."""
    raw = str(asset_path or "").strip()
    if not raw:
        return []
    norm_low = raw.replace("\\", "/").lower()
    stem = Path(norm_low).stem
    resolved_target = resolve_project_asset(pdir, raw, [pdir / raw])
    resolved_str = str(resolved_target.resolve()).lower() if resolved_target is not None else ""

    if isinstance(manifest, dict):
        for pg in manifest.get("pages") or []:
            for pnl in pg.get("panels") or []:
                pid = str(pnl.get("id") or "").strip()
                if not pid:
                    continue
                if pid.lower() == stem:
                    return [str(c).strip() for c in (pnl.get("character_ids") or []) if str(c).strip()]
                p_img = resolve_project_asset(pdir, pnl.get("image_path"), [pdir / "panels" / f"{pid}.png"])
                if resolved_str and p_img is not None and str(p_img.resolve()).lower() == resolved_str:
                    return [str(c).strip() for c in (pnl.get("character_ids") or []) if str(c).strip()]
    return []


def select_cast_compatible_style_anchor(
    pdir: Path,
    manifest: dict[str, Any] | None,
    style_bible: dict[str, Any] | None,
    panel_char_ids: list[str] | set[str] | tuple[str, ...] | None,
    *,
    exclude_panel_id: str = "",
) -> dict[str, Any]:
    """Select a cast-compatible Master Style Anchor enforcing `is_anchor_cast_compatible` (`#324`).

    1. Evaluates pinned `style_bible.master_style_anchor_path` (and `manifest.style.style_reference_paths`).
    2. If compatible (pure scenery `[]` OR cast subset of `panel_char_ids`), returns it directly.
    3. If incompatible (e.g., pinned `[elsa, xiaowang]` anchor on solo `[xiaowang]` or `[parker]` panel),
       scans ranked project candidate panels (excluding `exclude_panel_id`) for a pure-scenery or
       cast-subset fallback anchor.
    4. If none exists, returns `path=""` and `skipped_reason="cast_subset_guard"` so MOSS safely skips
       attaching a multi-character anchor instead of pulling uninvited extra characters into the panel!
    """
    sb = style_bible if isinstance(style_bible, dict) else {}
    target_cids = [str(c).strip() for c in (panel_char_ids or []) if str(c).strip()]
    excl_low = str(exclude_panel_id or "").strip().lower()

    explicit_cands: list[str] = []
    if sb.get("master_style_anchor_path"):
        explicit_cands.append(str(sb["master_style_anchor_path"]).strip())
    if isinstance(manifest, dict):
        for sp in (manifest.get("style") or {}).get("style_reference_paths") or []:
            sp_s = str(sp or "").strip()
            if sp_s and sp_s not in explicit_cands:
                explicit_cands.append(sp_s)

    had_incompatible_explicit = False
    blocked_anchor_cids: list[str] = []
    from .visual_qa_agent import _internal_panel_split_score_detailed, load_qa_image

    def _is_split_anchor_asset(asset_p: Path) -> bool:
        try:
            im_a = load_qa_image(asset_p)
            if im_a is None:
                return False
            is_mono_proj = str(((manifest or {}).get("style") or {}).get("color_mode") or "").lower() == "monochrome"
            is_redraw_proj = str((manifest or {}).get("mode") or "").lower() == "manga2manga"
            sc, _, _ = _internal_panel_split_score_detailed(im_a, monochrome=is_mono_proj, faithful_redraw=is_redraw_proj)
            return sc >= 0.82
        except Exception:
            return False

    for idx_ex, raw_ap in enumerate(explicit_cands):
        res_ap = resolve_project_asset(pdir, raw_ap, [pdir / raw_ap])
        if res_ap is None or not res_ap.is_file():
            continue
        if _is_split_anchor_asset(res_ap):
            had_incompatible_explicit = True
            continue
        anc_cids = resolve_panel_cast_ids_for_asset(pdir, manifest, res_ap)
        if is_anchor_cast_compatible(anc_cids, target_cids):
            return {
                "path": str(res_ap),
                "rel_path": _rel_asset_str(pdir, res_ap),
                "name": f"Master Style Anchor ({res_ap.stem})",
                "anchor_char_ids": anc_cids,
                "fallback_used": bool(had_incompatible_explicit or idx_ex > 0),
                "skipped_reason": "",
            }
        had_incompatible_explicit = True
        if not blocked_anchor_cids:
            blocked_anchor_cids = anc_cids

    if had_incompatible_explicit and isinstance(manifest, dict):
        pid_to_cids: dict[str, list[str]] = {}
        for pg in manifest.get("pages") or []:
            for pnl in pg.get("panels") or []:
                pid = str(pnl.get("id") or "").strip()
                if pid:
                    pid_to_cids[pid] = [str(c).strip() for c in (pnl.get("character_ids") or []) if str(c).strip()]
        ranked = _rank_candidate_style_anchors(pdir, manifest)
        scenery_pick: dict[str, Any] | None = None
        subset_pick: dict[str, Any] | None = None
        for cand in ranked:
            cpid = str(cand.get("panel_id") or "")
            if excl_low and cpid.lower() == excl_low:
                continue
            cand_cids = pid_to_cids.get(cpid, [])
            if not is_anchor_cast_compatible(cand_cids, target_cids):
                continue
            cand_res = resolve_project_asset(pdir, cand.get("rel_path"), [pdir / str(cand.get("rel_path") or "")])
            if cand_res is None or not cand_res.is_file():
                continue
            pick_obj = {
                "path": str(cand_res),
                "rel_path": _rel_asset_str(pdir, cand_res),
                "name": f"Master Style Anchor ({cand_res.stem})",
                "anchor_char_ids": cand_cids,
                "fallback_used": True,
                "skipped_reason": "",
            }
            if not cand_cids:
                scenery_pick = pick_obj
                break
            if subset_pick is None:
                subset_pick = pick_obj
        chosen = scenery_pick or subset_pick
        if chosen is not None:
            return chosen
        # Fallback 3: Style-compatible 0-char location establishing ref (`references/ref_loc_*.png`)
        # Only used when a location ref actually exists AND matches the pinned anchor's 2D cel style!
        ref_dir = pdir / "references"
        if ref_dir.is_dir():
            anchor_ref_fp = sb.get("style_signature") if isinstance(sb.get("style_signature"), dict) else {}
            best_loc_pick: tuple[float, dict[str, Any]] | None = None
            for loc_p in sorted(ref_dir.glob("ref_loc_*.png")):
                if not loc_p.is_file():
                    continue
                try:
                    lfp = compute_image_style_fingerprint(loc_p)
                except Exception:
                    continue
                if lfp["highlight_wash"] > 0.45 and lfp["ink_line_density"] < 0.12:
                    continue
                if anchor_ref_fp and anchor_ref_fp.get("ink_p95_norm"):
                    anc_air = float(anchor_ref_fp.get("airbrush", 0.35))
                    anc_ink = float(anchor_ref_fp.get("ink_p95_norm", anchor_ref_fp.get("ink_p95", 20.0)))
                    if lfp["airbrush"] > max(0.32, anc_air * 1.95) and lfp["ink_p95_norm"] < anc_ink * 0.72:
                        continue
                    dist = (
                        abs(lfp["flat_cel"] - float(anchor_ref_fp.get("flat_cel", lfp["flat_cel"])))
                        + abs(lfp["airbrush"] - anc_air)
                    )
                else:
                    dist = lfp["airbrush"]
                cand_obj = {
                    "path": str(loc_p),
                    "rel_path": _rel_asset_str(pdir, loc_p),
                    "name": f"Master Style Anchor ({loc_p.stem})",
                    "anchor_char_ids": [],
                    "fallback_used": True,
                    "skipped_reason": "",
                }
                if best_loc_pick is None or dist < best_loc_pick[0]:
                    best_loc_pick = (dist, cand_obj)
            if best_loc_pick is not None:
                return best_loc_pick[1]
        return {
            "path": "",
            "rel_path": "",
            "name": "",
            "anchor_char_ids": blocked_anchor_cids,
            "fallback_used": False,
            "skipped_reason": "cast_subset_guard",
        }

    return {
        "path": "",
        "rel_path": "",
        "name": "",
        "anchor_char_ids": [],
        "fallback_used": False,
        "skipped_reason": "",
    }


# ============================================================================
# 3. Opaque-Core Anti-Ghosting BiRefNet Guard + Translucency Bleed Detector
# ============================================================================

def _fill_binary_holes_np(mask_bool: np.ndarray) -> np.ndarray:
    """Pure-NumPy/Python 4-connected exterior flood-fill to close interior alpha holes inside white outfits."""
    h, w = mask_bool.shape
    if h < 4 or w < 4:
        return mask_bool
    # Downsample to <=160px max side for ~3ms hole fill, then upsample back
    scale = min(1.0, 160.0 / float(max(h, w)))
    sw, sh = max(8, int(round(w * scale))), max(8, int(round(h * scale)))
    small = np.asarray(
        Image.fromarray((mask_bool.astype(np.uint8) * 255), mode="L").resize((sw, sh), Image.Resampling.NEAREST),
        dtype=np.uint8,
    ) > 127

    bg = ~small
    ext = np.zeros((sh, sw), dtype=np.uint8)
    stack: list[tuple[int, int]] = []
    for x in range(sw):
        if bg[0, x]:
            ext[0, x] = 1
            stack.append((0, x))
        if bg[sh - 1, x] and not ext[sh - 1, x]:
            ext[sh - 1, x] = 1
            stack.append((sh - 1, x))
    for y in range(1, sh - 1):
        if bg[y, 0] and not ext[y, 0]:
            ext[y, 0] = 1
            stack.append((y, 0))
        if bg[y, sw - 1] and not ext[y, sw - 1]:
            ext[y, sw - 1] = 1
            stack.append((y, sw - 1))

    while stack:
        cy, cx = stack.pop()
        if cy > 0 and bg[cy - 1, cx] and not ext[cy - 1, cx]:
            ext[cy - 1, cx] = 1
            stack.append((cy - 1, cx))
        if cy + 1 < sh and bg[cy + 1, cx] and not ext[cy + 1, cx]:
            ext[cy + 1, cx] = 1
            stack.append((cy + 1, cx))
        if cx > 0 and bg[cy, cx - 1] and not ext[cy, cx - 1]:
            ext[cy, cx - 1] = 1
            stack.append((cy, cx - 1))
        if cx + 1 < sw and bg[cy, cx + 1] and not ext[cy, cx + 1]:
            ext[cy, cx + 1] = 1
            stack.append((cy, cx + 1))

    filled_small = (~(ext > 0)).astype(np.uint8) * 255
    filled_full = np.asarray(
        Image.fromarray(filled_small, mode="L").resize((w, h), Image.Resampling.NEAREST),
        dtype=np.uint8,
    ) > 127
    return mask_bool | filled_full


def harden_birefnet_fg_alpha(
    fg_raw_l: Image.Image,
    *,
    feather_px: float = 3.0,
    collapse_threshold: float = 0.28,
) -> tuple[Image.Image, Image.Image, dict[str, Any]]:
    """Opaque-Core Anti-Ghosting BiRefNet Guard (permanently prevents `p22_3` backlit white-dress ghosting!).

    - Computes `mid_alpha_ratio = frac(20 < alpha < 220)` across non-trivial FG pixels BEFORE hardening.
    - If `mid_alpha_ratio > collapse_threshold` (`0.28`), sets `confidence_collapsed = True` so caller
      auto-skips Pass 2 rather than alpha-blending background spotlights through a white outfit!
    - Otherwise hardens the interior foreground core (`alpha > 110` -> morphological closing + interior hole-fill
      -> strictly **`255` solid opaque**) and restricts feathering ONLY to an outer `<= 3px` boundary ring!
    """
    arr = np.asarray(fg_raw_l.convert("L"), dtype=np.uint8)
    non_bg = arr > 20
    fg_cov = float((arr > 127).mean())
    if bool(non_bg.any()):
        # Measure uncertainty across the foreground-plus-halo footprint (and global image)
        mid_mask = (arr > 20) & (arr < 220)
        mid_alpha_ratio_global = float(mid_mask.mean())
        mid_alpha_ratio_fg = float(mid_mask.sum() / float(max(1, non_bg.sum())))
    else:
        mid_alpha_ratio_global = 0.0
        mid_alpha_ratio_fg = 0.0

    # Collapse if uncertain band exceeds threshold globally OR dominates (>55%) the subject mask itself!
    confidence_collapsed = (mid_alpha_ratio_global > collapse_threshold) or (
        fg_cov >= 0.04 and mid_alpha_ratio_fg > 0.55 and mid_alpha_ratio_global > 0.12
    )

    # Harden interior core to 100% opaque 255 via morphological closing + interior hole-fill
    core_bin = arr > 110
    core_img = Image.fromarray(core_bin.astype(np.uint8) * 255, mode="L")
    # Morphological closing (dilate 4px then erode 4px) bridges thin backlit gaps on white dresses/hair
    closed_img = core_img.filter(ImageFilter.MaxFilter(size=9)).filter(ImageFilter.MinFilter(size=9))
    closed_bool = np.asarray(closed_img, dtype=np.uint8) > 127
    solid_core_bool = _fill_binary_holes_np(closed_bool | core_bin)
    solid_core_u8 = (solid_core_bool.astype(np.uint8)) * 255

    # Feather ONLY outside the solid 255 core (max <= 3.0px outer ring!) so interior pixels stay 100% opaque!
    eff_feather = max(0.0, min(3.0, float(feather_px)))
    if eff_feather > 0.05:
        dilated_ring = Image.fromarray(solid_core_u8, mode="L").filter(ImageFilter.MaxFilter(size=5))
        outer_soft = np.asarray(dilated_ring.filter(ImageFilter.GaussianBlur(radius=eff_feather)), dtype=np.uint8)
        fg_hardened = np.maximum(solid_core_u8, outer_soft)
    else:
        fg_hardened = solid_core_u8

    fg_pil = Image.fromarray(fg_hardened, mode="L")
    bg_pil = Image.fromarray((255 - fg_hardened).astype(np.uint8), mode="L")

    diag = {
        "fg_ratio": round(fg_cov, 4),
        "core_ratio": round(float(solid_core_bool.mean()), 4),
        "mid_alpha_ratio": round(mid_alpha_ratio_global, 4),
        "mid_alpha_ratio_fg": round(mid_alpha_ratio_fg, 4),
        "confidence_collapsed": bool(confidence_collapsed),
        "feather_applied": round(eff_feather, 2),
    }
    return fg_pil, bg_pil, diag


def measure_foreground_translucency_bleed(
    panel_img: Image.Image,
    fg_alpha: np.ndarray | None = None,
) -> dict[str, Any]:
    """Deterministic 0-VRAM Foreground Translucency / Backlit Ghosting Detector (`p22_3` & `p22_2` guard!).

    Combines:
      1. BiRefNet alpha uncertainty (`mid_alpha_ratio`) when `fg_alpha` is provided.
      2. Pure-image backlit ghosting check inside the central portrait zone: detects when white/pale
         foreground subjects have bleached-out low-ink lines + strong warm/bright spotlight wash bleeding
         across interior pixels (`bleached_wash_ratio` & `center_ink_deficit`).
    """
    mid_alpha_ratio = 0.0
    if fg_alpha is not None and fg_alpha.size > 0:
        mid_alpha_ratio = float(((fg_alpha > 20) & (fg_alpha < 220)).mean())

    im = panel_img.convert("RGB").copy()
    im.thumbnail((256, 256), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.uint8)
    h, w = arr.shape[:2]
    # Center portrait band where white-clad backlit characters typically stand
    roi = arr[int(h * 0.14) : int(h * 0.88), int(w * 0.18) : int(w * 0.82)]
    lab = rgb_u8_to_lab(roi)
    L = lab[..., 0]
    b_ch = lab[..., 2]

    gx = np.abs(L[:, 1:] - L[:, :-1])
    gy = np.abs(L[1:, :] - L[:-1, :])
    gmag = np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2)

    # Bleached bright translucent interior: blinding backlit luminance (L* > 93) with non-skin chromaticity
    # (a* < 4.5) and either pure-white overexposure (L* > 95.5) or golden/warm spotlight bleed (L* > 92.5 & b* > 9.0),
    # distinguishing backlit ghosting (`p22_3`) from neutral light-gray backgrounds (L*~90) & anime skin (a* >= 5.5).
    a_ch = lab[..., 1]
    bleached_mask = (L > 95.5) & (a_ch < 4.5)
    high_lum_ratio = float(bleached_mask.mean())
    warm_haze_ratio = float(((L > 92.5) & (a_ch < 4.5) & (b_ch > 9.0)).mean())
    center_ink_p95 = float(np.percentile(gmag, 95)) if gmag.size else 0.0
    center_dark_ink = float((L < 28.0).mean())
    center_l_median = float(np.median(L)) if L.size else 50.0

    # Gate BiRefNet `mid_alpha_ratio` against dark non-backlit scenes (`L_median < 50` & low highlight ratio):
    # a dark night interior (`v2_final_weiwei/p1_1`, L=13.2, dark_ink=85%) can have noisy cached BiRefNet alpha
    # without ANY backlit white-dress ghosting!
    bright_backlit_context = (
        (center_l_median >= 50.0)
        or (high_lum_ratio >= 0.08)
        or (warm_haze_ratio >= 0.12)
    )
    eff_mid_alpha = mid_alpha_ratio if bright_backlit_context else 0.0

    # Score combines alpha uncertainty (in bright/backlit scenes) + bleached low-ink center signal
    bleed_score = 0.0
    if eff_mid_alpha > 0.22:
        bleed_score = max(bleed_score, min(1.0, eff_mid_alpha * 2.2))
    if high_lum_ratio >= 0.42 and center_ink_p95 < 14.5 and center_dark_ink < 0.025:
        bleed_score = max(bleed_score, min(1.0, high_lum_ratio * 0.95 + (14.5 - center_ink_p95) * 0.03))
    elif warm_haze_ratio >= 0.48 and center_ink_p95 < 13.0 and center_dark_ink < 0.02:
        bleed_score = max(bleed_score, min(1.0, warm_haze_ratio * 0.90))

    has_bleed = bool(eff_mid_alpha > 0.28 or bleed_score >= 0.52)
    return {
        "translucency_score": round(bleed_score, 4),
        "mid_alpha_ratio": round(mid_alpha_ratio, 4),
        "center_l_median": round(center_l_median, 2),
        "center_high_lum_ratio": round(high_lum_ratio, 4),
        "center_warm_haze_ratio": round(warm_haze_ratio, 4),
        "center_ink_p95": round(center_ink_p95, 2),
        "center_dark_ink": round(center_dark_ink, 4),
        "has_translucency_bleed": has_bleed,
    }


# ============================================================================
# 4. Unified Consistency Guard Compiler & Negative-Prompt UNION Merge
# ============================================================================

def union_negative_prompts(*parts: str) -> str:
    """Losslessly union multiple comma-separated negative prompt strings (case-insensitive dedupe, order preserved)."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in parts:
        for tok in str(raw or "").split(","):
            clean = tok.strip()
            if not clean:
                continue
            key = re.sub(r"\s+", " ", clean.lower())
            if key not in seen:
                seen.add(key)
                out.append(clean)
    return ", ".join(out)


def is_male_character(char_dict: dict[str, Any] | None) -> bool:
    if not isinstance(char_dict, dict):
        return False
    gt = str(char_dict.get("gender_tag") or "").lower()
    if any(k in gt for k in ("1boy", "male", "man", "boy")):
        return True
    if any(k in gt for k in ("1girl", "female", "woman", "girl")):
        return False
    txt = f"{char_dict.get('name') or ''} {char_dict.get('role_summary') or ''} {char_dict.get('age_appearance') or ''}"
    return bool(re.search(r"男主|成年男|少年男|老年男|暮年男|父亲|爸爸|大叔|独眼|小王|老张|帕克|\bmale\b|\bman\b|\bboy\b", txt, re.I))


def is_hologram_character(char_dict: dict[str, Any] | None) -> bool:
    if not isinstance(char_dict, dict):
        return False
    slots = char_dict.get("slots") if isinstance(char_dict.get("slots"), dict) else {}
    txt = " ".join(
        str(x or "")
        for x in (
            char_dict.get("id"),
            char_dict.get("name"),
            char_dict.get("role_summary"),
            slots.get("signature_anchor"),
            slots.get("upper"),
        )
    )
    return bool(re.search(r"origin[\s_]*v7|原点|全息投影体|holographic\s+body|hologram\s+avatar", txt, re.I))


def apply_unified_consistency_guards(
    prompt_text: str,
    negative_text: str,
    *,
    characters: list[dict[str, Any]] | None = None,
    style_bible: dict[str, Any] | None = None,
    mode: str = "t2i",
    is_anime_style: bool = True,
) -> tuple[str, str, dict[str, Any]]:
    """Apply Immutable Style Lock + Gender Shield + Solid-Character Anti-Ghosting across ALL modes (T2I/I2I/Inpaint)."""
    sb = {**DEFAULT_STYLE_BIBLE, **(style_bible or {})}
    chars = [c for c in (characters or []) if isinstance(c, dict)]
    has_male = any(is_male_character(c) for c in chars)
    has_only_male = bool(chars) and all(is_male_character(c) for c in chars)
    has_solid_char = bool(chars) and any(not is_hologram_character(c) for c in chars)

    out_pos = str(prompt_text or "").strip()
    neg_parts: list[str] = [str(negative_text or "").strip()]
    applied_guards: list[str] = []

    # 1. Immutable 2D Anime Style Shield (runs on ALL modes: t2i, i2i, inpaint — NEVER skipped on inpaint!)
    # Respect explicit `is_anime_like=False` for Western Superhero, Franco-Belgian Ligne Claire & Painterly Fantasy templates.
    eff_anime = bool(is_anime_style) and (sb.get("is_anime_like") is not False)
    if bool(sb.get("strict_style_lock", True)) and eff_anime:
        neg_parts.append(IMMUTABLE_2D_STYLE_NEGATIVE_GUARD)
        applied_guards.append("immutable_2d_style_shield")

    # 2. Immutable Male Anti-Feminization Shield (prevents `p2_3` & `p14_4` otome/bishoujo drift!)
    if bool(sb.get("enforce_gender_shields", True)) and has_male:
        if has_only_male:
            # Strip feminizing phrases from solo/all-male positive prompts (`delicate pointed chin`, `stylized anime lips`)
            out_pos = _FEMINIZING_PROMPT_STRIP_RE.sub("clean masculine anime facial structure", out_pos)
        if IMMUTABLE_MALE_POSITIVE_LOCK.lower() not in out_pos.lower():
            if not out_pos.lstrip().startswith("{"):
                out_pos = f"{out_pos}. {IMMUTABLE_MALE_POSITIVE_LOCK}" if out_pos else IMMUTABLE_MALE_POSITIVE_LOCK
        # Strip contradictory anti-masculine terms (`square jaw`, `blocky chin`) from male negative prompt!
        cleaned_neg_tokens: list[str] = []
        for tok in neg_parts[0].split(","):
            t = tok.strip()
            if t and not _MALE_NEG_CONFLICT_RE.match(t):
                cleaned_neg_tokens.append(t)
        neg_parts[0] = ", ".join(cleaned_neg_tokens)
        neg_parts.append(IMMUTABLE_MALE_NEGATIVE_GUARD)
        applied_guards.append("male_gender_shield")

    # 3. Solid-Physical Anti-Ghosting Shield (prevents `p22_3` ghostly semi-transparent Elsa!)
    if bool(sb.get("opaque_core_birefnet_guard", True)) and has_solid_char:
        out_pos = _SOLID_TRANSLUCENT_PROMPT_STRIP_RE.sub("100% solid opaque physical anime figure", out_pos)
        neg_parts.append(IMMUTABLE_SOLID_CHARACTER_NEGATIVE_GUARD)
        applied_guards.append("solid_anti_ghosting_shield")

    out_neg = union_negative_prompts(*neg_parts)
    return out_pos, out_neg, {
        "guards_applied": applied_guards,
        "has_male": has_male,
        "has_solid_char": has_solid_char,
        "mode": mode,
    }


# ============================================================================
# 5. Project Style Bible Persistence & Candidate Anchor Selection
# ============================================================================

def _rel_asset_str(pdir: Path, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(pdir.resolve())).replace("\\", "/")
    except Exception:
        return str(path)


# Rendering-medium features ONLY (lighting/palette `lab_l` & `sat_median` are decoupled into
# same-location atmosphere checks so legitimate night↔day scene cuts never false-trigger style drift!).
_MEDIUM_FEATURE_FLOORS = {
    "flat_cel": 0.09,
    "airbrush": 0.075,
    "ink_p95_norm": 7.5,
    "ink_line_density": 0.16,
    "highlight_wash": 0.11,
}
_FEATURE_FLOORS = _MEDIUM_FEATURE_FLOORS


def _fp_val(fp: dict[str, float], key: str, default: float = 0.0) -> float:
    """Read fingerprint feature with backward-compatible fallback for older cached style_signature dicts."""
    if key in fp:
        return float(fp[key])
    if key == "ink_p95_norm" and "ink_p95" in fp:
        return float(fp["ink_p95"])
    if key == "ink_line_density" and "dark_ink" in fp:
        return float(fp["dark_ink"])
    return float(default)


def _style_distribution(fps: list[dict[str, float]]) -> tuple[dict[str, float], dict[str, float]]:
    """Median absolute deviation resists a few washed-out or heavily painted frames."""
    center, scales = {}, {}
    for k, floor in _FEATURE_FLOORS.items():
        values = np.asarray([_fp_val(fp, k) for fp in fps], dtype=np.float32)
        center[k] = float(np.median(values))
        scales[k] = max(floor, 1.4826 * float(np.median(np.abs(values - center[k]))))
    return center, scales


def _compute_ref_content_fingerprint(path: Path) -> dict[str, float]:
    """Compute style fingerprint excluding blank white turnaround canvas (`L>96.5 & S<0.05`) for fair ref comparison."""
    with Image.open(path) as raw:
        im = raw.convert("RGB")
        im.thumbnail((256, 256), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.uint8)
    full_fp = compute_image_style_fingerprint(path)
    lab = rgb_u8_to_lab(arr)
    L = lab[..., 0]
    rf = arr[..., 0].astype(np.float32) / 255.0
    gf = arr[..., 1].astype(np.float32) / 255.0
    bf = arr[..., 2].astype(np.float32) / 255.0
    cmax = np.maximum(np.maximum(rf, gf), bf)
    cmin = np.minimum(np.minimum(rf, gf), bf)
    sat = np.where(cmax > 1e-4, (cmax - cmin) / np.maximum(cmax, 1e-4), 0.0)
    gx = np.abs(L[:, 1:] - L[:, :-1])
    gy = np.abs(L[1:, :] - L[:-1, :])
    gmag = np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2)
    L_in = L[:-1, :-1]
    sat_in = sat[:-1, :-1]
    content_mask = ~((L_in > 96.5) & (sat_in < 0.05))
    if float(content_mask.mean()) < 0.08:
        return {**full_fp, "content_ink_line_density": full_fp["ink_line_density"], "content_airbrush": full_fp["airbrush"]}
    ne = content_mask & (gmag < 10.0)
    c_air = float(((gmag[ne] >= 1.4) & (gmag[ne] <= 7.5)).mean()) if bool(ne.any()) else full_fp["airbrush"]
    c_ink = min(1.0, float(((L_in[content_mask] < 38.0) & (gmag[content_mask] >= 9.0)).mean()) * 5.0)
    return {
        **full_fp,
        "content_ink_line_density": round(c_ink, 4),
        "content_airbrush": round(c_air, 4),
    }


def _analyze_style_panel(
    pdir: Path, manifest: dict[str, Any], pg: dict[str, Any], pnl: dict[str, Any], path: Path,
) -> dict[str, Any]:
    from .visual_qa_agent import load_qa_image, measure_panel_quality, resolve_panel_source_image

    image = load_qa_image(path)
    quality = measure_panel_quality(image, manifest=manifest, page=pg, panel=pnl, pdir=pdir)
    fp = compute_image_style_fingerprint(image) if image is not None else {}
    # For faithful `manga2manga` redraws (`source_status == "compared"` & `source_corr >= 0.55` & no mismatch),
    # capture the source crop's style fingerprint so Style Lock measures redraw transform consistency rather
    # than falsely penalizing faithfully preserved halftone skies or original thick/sparse panel lineart!
    source_fp: dict[str, float] | None = None
    qm = quality.get("metrics") if isinstance(quality, dict) else {}
    if (
        isinstance(qm, dict)
        and qm.get("source_status") == "compared"
        and not bool(qm.get("source_mismatch"))
        and float(qm.get("source_corr") or 0.0) >= 0.55
    ):
        src_im, _skind, _serr = resolve_panel_source_image(pdir, pg, pnl)
        if src_im is not None and min(src_im.size) >= 4:
            try:
                source_fp = compute_image_style_fingerprint(src_im)
            except Exception:
                source_fp = None
    wb = load_workbench_meta(pdir)
    panel_meta = (wb.get("panels") or {}).get(str(pnl.get("id") or "")) if isinstance(wb, dict) else {}
    panel_meta = panel_meta if isinstance(panel_meta, dict) else {}
    qa_score = panel_meta.get("qa_score", pnl.get("qa_score"))
    qa_passed = panel_meta.get("qa_passed", pnl.get("qa_passed"))
    if qa_passed is None and qa_score is not None:
        qa_passed = float(qa_score) >= 80.0
    style_p0 = bool(panel_meta.get("style_p0") or pnl.get("style_p0"))
    return {
        "fp": fp, "source_fp": source_fp, "quality": quality, "panel_id": pnl["id"], "page": int(pg.get("page") or 1),
        "location_id": str(pnl.get("location_id") or "").strip(),
        "character_ids": [str(c).strip() for c in (pnl.get("character_ids") or []) if str(c).strip()],
        "beat_summary": str(pnl.get("beat_summary") or ""),
        "path": path, "rel_path": _rel_asset_str(pdir, path),
        "thumb_url": f"{_file_url_for(pdir, path)}?t={path.stat().st_mtime_ns // 1_000_000}",
        "image": image,
        "qa_score": float(qa_score) if qa_score is not None else None,
        "qa_passed": bool(qa_passed) if qa_passed is not None else None,
        "style_p0": style_p0,
    }


def _rank_candidate_style_anchors(
    pdir: Path, manifest: dict[str, Any], *, include_rejected: bool = False, prefer_low_cast: bool = False,
) -> list[dict[str, Any]]:
    """Automatic selection only sees eligible renders. The workbench can also display exclusions."""
    records = []
    for pg in manifest.get("pages") or []:
        for pnl in pg.get("panels") or []:
            pid = pnl.get("id")
            if not pid:
                continue
            path = resolve_project_asset(pdir, pnl.get("image_path"), [pdir / "panels" / f"{pid}.png"])
            if path is None:
                continue
            record = _analyze_style_panel(pdir, manifest, pg, pnl, path)
            record.pop("image")
            records.append(record)
    return _rank_style_records(records, include_rejected=include_rejected, prefer_low_cast=prefer_low_cast)


def _rank_style_records(
    records: list[dict[str, Any]], *, include_rejected: bool = False, prefer_low_cast: bool = False,
) -> list[dict[str, Any]]:
    clean = [
        r["fp"] for r in records
        if not r["quality"]["defects"]
        and r.get("qa_passed") is not False
        and (r.get("qa_score") is None or float(r["qa_score"]) >= 80.0)
        and not r.get("style_p0")
    ]
    if clean:
        medians, stds = _style_distribution(clean)
    candidates = []
    for record in records:
        fp = record["fp"]
        excluded = [d["defect_type"] for d in record["quality"]["defects"]]
        if record.get("qa_passed") is False or (record.get("qa_score") is not None and float(record["qa_score"]) < 80.0):
            excluded.append("visual_qa_failed")
        if record.get("style_p0"):
            excluded.append("style_p0_outlier")
        score = 0.0
        strict_eligible = not excluded
        cast_n = len(record.get("character_ids") or [])
        if strict_eligible:
            z_dist = math.sqrt(sum(((_fp_val(fp, k) - medians[k]) / stds[k]) ** 2 for k in medians) / len(medians))
            quality_bonus = (fp["flat_cel"] * 12.0 - max(0.0, fp["airbrush"] - 0.20) * 40.0
                             - max(0.0, fp["highlight_wash"] - 0.22) * 35.0)
            cast_bonus = (6.0 if cast_n == 0 else (3.0 if cast_n == 1 else 0.0)) if prefer_low_cast else 0.0
            score = max(10.0, min(99.5, round(92.0 - z_dist * 12.0 + quality_bonus * 0.5 + cast_bonus, 1)))
        if record.get("qa_score") is not None:
            score = min(score or 100.0, float(record["qa_score"]))
        candidates.append({
            "panel_id": record["panel_id"], "page": record["page"], "rel_path": record["rel_path"],
            "url": record["thumb_url"], "style_signature": fp, "score": score,
            "cast_count": cast_n,
            "eligible": strict_eligible, "excluded_reasons": excluded,
            "qa_score": record.get("qa_score"), "qa_passed": record.get("qa_passed"),
        })
    strict = [c for c in candidates if c["eligible"]]
    if strict:
        ordered = sorted(candidates if include_rejected else strict, key=lambda c: (-c["score"], c["page"], c["panel_id"]))
    else:
        # A fully failed book still gets a deterministic least-bad fallback, ordered by QA first.
        if not include_rejected:
            return []
        ordered = sorted(candidates, key=lambda c: (-(c.get("qa_score") if c.get("qa_score") is not None else c["score"]), -c["score"], c["page"], c["panel_id"]))
    return ordered


def ensure_project_style_anchor(
    projects_dir: Path,
    project_id: str,
    *,
    prefer_low_cast: bool = True,
    refresh_if_better: bool = False,
) -> dict[str, Any]:
    """Pin a healthy cast-safe representative anchor. Never overrides a manual user pin.

    - `prefer_low_cast=True`: prioritizes clean 0-char or 1-char high-QA panels so downstream solo panels
      are not blocked by `cast_subset_guard`.
    - `refresh_if_better=True`: upgrades an existing *auto-picked* anchor if a newer eligible candidate
      significantly outscores it (or replaces a multi-char anchor with a clean 0/1-char anchor).
    """
    pdir = _resolve_project_dir(projects_dir, project_id)
    with get_project_io_lock(project_id):
        manifest = _read_json(pdir / "manifest.json")
        if not isinstance(manifest, dict):
            raise FileNotFoundError(f"manifest.json not found in {project_id}")
        sb = load_project_style_bible(pdir, manifest)
        if not sb.get("enable_style_anchor_ref"):
            return sb
        cur_anchor = str(sb.get("master_style_anchor_path") or "").strip()
        if cur_anchor and not refresh_if_better:
            return sb
        if cur_anchor and not bool(sb.get("anchor_auto_picked")):
            # Respect explicit user pin even when refresh_if_better=True
            return sb
        ranked = _rank_candidate_style_anchors(pdir, manifest, prefer_low_cast=prefer_low_cast)
        if not ranked:
            return sb
        best = ranked[0]
        if cur_anchor:
            cur_cand = next((c for c in ranked if c["rel_path"] == cur_anchor), None)
            if cur_cand is not None:
                cur_cast = int(cur_cand.get("cast_count", 0))
                best_cast = int(best.get("cast_count", 0))
                better_cast = prefer_low_cast and cur_cast >= 2 and best_cast <= 1 and best["score"] >= cur_cand["score"] - 3.0
                better_score = best["score"] >= cur_cand["score"] + 5.0
                if not (better_cast or better_score):
                    return sb
        return update_project_style_lock(projects_dir, project_id, {
            "master_style_anchor_path": best["rel_path"],
            "_auto_picked": True,
        })["style_bible"]


def load_project_style_bible(pdir: Path, manifest: dict[str, Any] | None = None, wb_meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load merged, normalized `style_bible` for a project (without mutating disk)."""
    meta = wb_meta if isinstance(wb_meta, dict) else load_workbench_meta(pdir)
    raw_sb = meta.get("style_bible") if isinstance(meta.get("style_bible"), dict) else {}
    defaults = meta.get("defaults") if isinstance(meta.get("defaults"), dict) else {}
    sb: dict[str, Any] = {**copy.deepcopy(DEFAULT_STYLE_BIBLE), **copy.deepcopy(raw_sb)}

    # Fall back to manifest.style.style_reference_paths[0] if master_style_anchor_path not explicitly set
    anchor_raw = str(sb.get("master_style_anchor_path") or "").strip()
    if not anchor_raw and isinstance(manifest, dict):
        s_refs = (manifest.get("style") or {}).get("style_reference_paths") or []
        if s_refs:
            anchor_raw = str(s_refs[0] or "").strip()

    resolved_anchor = resolve_project_asset(pdir, anchor_raw, [pdir / anchor_raw] if anchor_raw else None) if anchor_raw else None
    if resolved_anchor is not None and resolved_anchor.is_file():
        sb["master_style_anchor_path"] = _rel_asset_str(pdir, resolved_anchor)
        sb["master_style_anchor_url"] = f"{_file_url_for(pdir, resolved_anchor)}?t={int(resolved_anchor.stat().st_mtime * 1000)}"
        if not isinstance(sb.get("style_signature"), dict) or not sb["style_signature"]:
            try:
                sb["style_signature"] = compute_image_style_fingerprint(resolved_anchor)
            except Exception:
                sb["style_signature"] = {}
    else:
        sb["master_style_anchor_path"] = ""
        sb["master_style_anchor_url"] = ""

    if not isinstance(sb.get("locked_loras"), list) or not sb["locked_loras"]:
        if isinstance(defaults.get("loras"), list):
            sb["locked_loras"] = [dict(x) for x in defaults["loras"] if isinstance(x, dict)]
        else:
            sb["locked_loras"] = []

    sb["style_anchor_size"] = max(256, min(1024, int(sb.get("style_anchor_size") or 512)))
    sb["scene_chain_size"] = max(256, min(768, int(sb.get("scene_chain_size") or 384)))
    sb["harmonize_scene_tone_strength"] = round(
        max(0.0, min(0.45, float(sb.get("harmonize_scene_tone_strength") if sb.get("harmonize_scene_tone_strength") is not None else 0.22))),
        3,
    )
    m_style = (manifest.get("style") or {}) if isinstance(manifest, dict) else {}
    active_tpl_id = str(
        meta.get("active_style_template_id")
        or sb.get("active_style_template_id")
        or m_style.get("style_template_id")
        or ""
    ).strip()
    active_tpl_name = str(
        meta.get("style_template_name")
        or sb.get("style_template_name")
        or ""
    ).strip()
    sb["active_style_template_id"] = active_tpl_id
    sb["style_template_name"] = active_tpl_name
    if "is_anime_like" not in sb or sb["is_anime_like"] is None:
        sb["is_anime_like"] = bool(m_style.get("is_anime_like", True))
    return sb


def get_project_style_lock(projects_dir: Path, project_id: str) -> dict[str, Any]:
    """GET `/api/workbench/projects/{project_id}/style-lock` payload."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest = _read_json(pdir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")
    wb_meta = load_workbench_meta(pdir)
    sb = load_project_style_bible(pdir, manifest, wb_meta)
    candidates = _rank_candidate_style_anchors(pdir, manifest, include_rejected=True)
    # Strip internal signature from candidate list to match compact `#305` contract
    compact_cands = [
        {k: c[k] for k in ("panel_id", "page", "rel_path", "url", "score", "eligible", "excluded_reasons", "qa_score", "qa_passed")}
        for c in candidates[:10]
    ]
    polish_bak_dir = pdir / "history" / "_polish_backup"
    polish_has_backup = bool(polish_bak_dir.is_dir() and any(polish_bak_dir.glob("*.png")))
    last_qg = wb_meta.get("last_quality_gate") if isinstance(wb_meta.get("last_quality_gate"), dict) else None
    return {
        "ok": True,
        "project_id": project_id,
        "style_template_id": sb.get("active_style_template_id") or "",
        "style_template_name": sb.get("style_template_name") or "",
        "style_bible": sb,
        "candidate_anchors": compact_cands,
        "polish_has_backup": polish_has_backup,
        "last_quality_gate": last_qg,
    }


def update_project_style_lock(
    projects_dir: Path,
    project_id: str,
    patch: dict[str, Any],
) -> dict[str, Any]:
    """POST `/api/workbench/projects/{project_id}/style-lock` — persist partial Style Bible updates or auto-pick anchor."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    mpath = pdir / "manifest.json"
    manifest = _read_json(mpath)
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")
    wb_meta = load_workbench_meta(pdir)
    sb = load_project_style_bible(pdir, manifest, wb_meta)

    if bool(patch.get("auto_pick_anchor")):
        cands = _rank_candidate_style_anchors(pdir, manifest, prefer_low_cast=True)
        if cands:
            sb["master_style_anchor_path"] = cands[0]["rel_path"]
            sb["master_style_anchor_url"] = cands[0]["url"]
            sb["style_signature"] = cands[0]["style_signature"]
            sb["anchor_auto_picked"] = True

    if "master_style_anchor_path" in patch and patch["master_style_anchor_path"] is not None:
        raw_ap = str(patch["master_style_anchor_path"] or "").strip()
        if not raw_ap:
            sb["master_style_anchor_path"] = ""
            sb["master_style_anchor_url"] = ""
            sb["style_signature"] = {}
            sb["anchor_auto_picked"] = False
        else:
            # Allow panel_id shorthand (e.g. "p2_1" -> "panels/p2_1.png") OR rel/abs path
            cand_fallbacks = [pdir / raw_ap, pdir / "panels" / f"{raw_ap}.png", pdir / "references" / raw_ap]
            res_ap = resolve_project_asset(pdir, raw_ap, cand_fallbacks)
            if res_ap is None or not res_ap.is_file():
                raise FileNotFoundError(f"Master style anchor image not found: '{raw_ap}'")
            sb["master_style_anchor_path"] = _rel_asset_str(pdir, res_ap)
            sb["master_style_anchor_url"] = f"{_file_url_for(pdir, res_ap)}?t={int(res_ap.stat().st_mtime * 1000)}"
            sb["style_signature"] = compute_image_style_fingerprint(res_ap)
            sb["anchor_auto_picked"] = bool(patch.get("_auto_picked", False))

    for bool_key in (
        "enable_style_anchor_ref",
        "enable_scene_chain_ref",
        "strict_style_lock",
        "enforce_gender_shields",
        "opaque_core_birefnet_guard",
        "auto_skip_bg_dedetail_on_inpaint",
    ):
        if bool_key in patch and patch[bool_key] is not None:
            sb[bool_key] = bool(patch[bool_key])

    if "style_anchor_size" in patch and patch["style_anchor_size"] is not None:
        sb["style_anchor_size"] = max(256, min(1024, int(round(int(patch["style_anchor_size"]) / 16.0) * 16)))
    if "scene_chain_size" in patch and patch["scene_chain_size"] is not None:
        sb["scene_chain_size"] = max(256, min(768, int(round(int(patch["scene_chain_size"]) / 16.0) * 16)))
    if "harmonize_scene_tone_strength" in patch and patch["harmonize_scene_tone_strength"] is not None:
        sb["harmonize_scene_tone_strength"] = round(max(0.0, min(0.45, float(patch["harmonize_scene_tone_strength"]))), 3)
    if isinstance(patch.get("locked_loras"), list):
        sb["locked_loras"] = [dict(x) for x in patch["locked_loras"] if isinstance(x, dict)]
        wb_meta.setdefault("defaults", {})["loras"] = copy.deepcopy(sb["locked_loras"])

    sb["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    wb_meta["style_bible"] = sb
    _write_json(pdir / "workbench_meta.json", wb_meta)

    # Mirror pinned anchor into manifest.style.style_reference_paths for seamless compatibility
    style_obj = manifest.setdefault("style", {})
    if sb.get("master_style_anchor_path"):
        abs_anchor = str((pdir / sb["master_style_anchor_path"]).resolve())
        existing_sr = [str(x) for x in (style_obj.get("style_reference_paths") or []) if str(x).strip() and str(x) != abs_anchor]
        style_obj["style_reference_paths"] = [abs_anchor, *existing_sr[:2]]
        _write_json(mpath, manifest)

    return get_project_style_lock(projects_dir, project_id)


# ============================================================================
# 6. Full-Book 0-VRAM Forensic Style Coherence Audit
# ============================================================================

def compute_coherence_score(
    *,
    mean_drift_sigma: float,
    p0_count: int,
    p1_count: int,
    panel_count: int,
    max_intra_page_jump: float,
) -> float:
    """Scale-invariant 0..100 book style coherence score.

    Applies a mathematically grounded Gaussian natural-variance deadband (`0.50σ`) so genuinely
    consistent multi-panel books with normal shot variety (closeups vs establishing) are not
    artificially capped below 90, while keeping P0/P1 and intra-page style-jump penalties strict.
    """
    n = max(1, int(panel_count))
    p0_ratio = max(0, int(p0_count)) / float(n)
    p1_ratio = max(0, int(p1_count)) / float(n)
    excess_drift = max(0.0, float(mean_drift_sigma) - 0.50)
    raw = (
        100.0
        - excess_drift * 16.0
        - p0_ratio * 85.0
        - p1_ratio * 22.0
        - max(0.0, float(max_intra_page_jump) - 1.5) * 4.5
    )
    return round(max(15.0, min(100.0, raw)), 1)


def audit_project_style_coherence(projects_dir: Path, project_id: str) -> dict[str, Any]:
    """Pure 0-VRAM CPU forensic style coherence audit across all panels & reference sheets (`#305`)."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest = _read_json(pdir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")
    wb_meta = load_workbench_meta(pdir)
    sb = load_project_style_bible(pdir, manifest, wb_meta)
    panels_meta = wb_meta.get("panels") if isinstance(wb_meta.get("panels"), dict) else {}

    # 1. Audit Reference Sheets (`references/ref_*.png`), separating character sheets vs location sheets
    #    and excluding blank white turnaround canvas margins so white-bg char sheets aren't compared
    #    against full-bleed night backgrounds!
    ref_dir = pdir / "references"
    ref_sheets_out: list[dict[str, Any]] = []
    ref_fps: list[tuple[Path, dict[str, float]]] = []
    if ref_dir.is_dir():
        for rp in sorted(ref_dir.glob("ref_*.png")):
            try:
                ref_fps.append((rp, _compute_ref_content_fingerprint(rp)))
            except Exception:
                continue

    char_refs = [(rp, fp) for rp, fp in ref_fps if not rp.name.startswith("ref_loc_")]
    loc_refs = [(rp, fp) for rp, fp in ref_fps if rp.name.startswith("ref_loc_")]

    def _group_spread(grp: list[tuple[Path, dict[str, float]]]) -> float:
        vals = [fp["content_ink_line_density"] for _, fp in grp if fp["content_ink_line_density"] > 0.02]
        if len(vals) < 2:
            return 1.0
        return round(max(vals) / max(0.04, min(vals)), 2)

    ref_char_spread = _group_spread(char_refs)
    ref_loc_spread = _group_spread(loc_refs)
    ref_style_spread = round(max(ref_char_spread, ref_loc_spread), 2)

    for grp in (char_refs, loc_refs):
        if not grp:
            continue
        med_ink = float(np.median([fp["content_ink_line_density"] for _, fp in grp]))
        med_air = float(np.median([fp["content_airbrush"] for _, fp in grp]))
        med_raw_air = float(np.median([fp["airbrush"] for _, fp in grp]))
        is_loc_grp = grp is loc_refs
        for rp, fp in grp:
            warning = ""
            if fp["content_ink_line_density"] > max(0.82, med_ink * 1.9):
                warning = "heavy_ink_outlier"
            elif (
                (not is_loc_grp and (fp["airbrush"] > max(0.22, med_raw_air * 1.9) or fp["content_airbrush"] > max(0.32, med_air * 1.85)))
                or (is_loc_grp and fp["content_airbrush"] > max(0.58, med_air * 1.55) and fp["ink_p95_norm"] < 14.0)
            ):
                warning = "airbrush_otome_outlier"
            elif fp["highlight_wash"] > (0.45 if is_loc_grp else 0.90) and fp["content_ink_line_density"] < 0.12:
                warning = "pale_wash_outlier"
            ref_sheets_out.append(
                {
                    "name": rp.name,
                    "kind": "location" if is_loc_grp else "character",
                    "url": f"{_file_url_for(pdir, rp)}?t={int(rp.stat().st_mtime * 1000)}",
                    "flat_cel": fp["flat_cel"],
                    "ink_p95": fp["ink_p95"],
                    "ink_line_density": fp["ink_line_density"],
                    "dark_ink": fp["dark_ink"],
                    "airbrush": fp["airbrush"],
                    "highlight_wash": fp["highlight_wash"],
                    "style_warning": warning,
                }
            )

    # 2. Fingerprint ALL generated panels + collect metadata/translucency telemetry
    panel_entries: list[dict[str, Any]] = []
    stripped_neg_count = 0
    char_map = {str(c.get("id") or ""): c for c in (manifest.get("characters") or []) if isinstance(c, dict)}

    for pg in sorted(manifest.get("pages") or [], key=lambda x: int(x.get("page") or 0)):
        pg_num = int(pg.get("page") or 1)
        for pnl in sorted(pg.get("panels") or [], key=lambda x: int(x.get("index_in_page") or 0)):
            pid = str(pnl.get("id") or "")
            if not pid:
                continue
            rp = resolve_project_asset(pdir, pnl.get("image_path"), [pdir / "panels" / f"{pid}.png"])
            if rp is None or not rp.is_file():
                continue
            record = _analyze_style_panel(pdir, manifest, pg, pnl, rp)
            rgb_im = record.pop("image")
            # `measure_panel_signal` also reports chroma on legitimate color art. The
            # coherence contract exposes `color_bleed` only for monochrome projects.
            if isinstance(record.get("quality"), dict):
                q_metrics = record["quality"].get("metrics")
                if isinstance(q_metrics, dict) and not bool(q_metrics.get("monochrome_expected")):
                    q_metrics["color_bleed"] = False
            fg_cached_p = pdir / "animatic_cache" / "layers" / f"{pid}_fg.png"
            fg_alpha_arr = None
            if fg_cached_p.is_file():
                try:
                    with Image.open(fg_cached_p) as fim:
                        fg_alpha_arr = np.asarray(fim.convert("RGBA"), dtype=np.uint8)[..., 3]
                except (OSError, ValueError):
                    pass  # A stale optional alpha cache cannot suppress auditing the render.
            trans = (measure_foreground_translucency_bleed(rgb_im, fg_alpha_arr)
                     if rgb_im is not None and min(rgb_im.size) >= 4 else {"translucency_score": 0.0})

            pmeta = panels_meta.get(pid) if isinstance(panels_meta.get(pid), dict) else {}
            neg_txt = str(pmeta.get("negative_prompt") or pnl.get("negative_prompt") or "").strip()
            is_stripped_neg = bool(neg_txt) and len(neg_txt) < 220
            if is_stripped_neg:
                stripped_neg_count += 1

            # Check if male character panel lacks anti-feminization shield or uses incompatible portrait ref
            pnl_chars = [char_map[str(c)] for c in (pnl.get("character_ids") or []) if str(c) in char_map]
            has_male_char = any(is_male_character(c) for c in pnl_chars)
            missing_male_neg = bool(
                has_male_char and neg_txt and not re.search(r"feminine|girlish|bishoujo|otome", neg_txt, re.I)
            )
            portrait_mismatch = False
            # Only flag ref_portrait_mismatch if the panel actually USED the mismatched portrait ref
            # (or has no recorded ref metadata yet while character explicitly binds it in state_reference_paths).
            # Never penalize panels after the renderer already auto-skipped the drifted portrait ref!
            recorded_refs = pmeta.get("references") if isinstance(pmeta.get("references"), list) else None
            for c_obj in pnl_chars:
                cid = str(c_obj.get("id") or "")
                p_ref = pdir / "references" / f"ref_{cid}_portrait.png"
                t_ref = pdir / "references" / f"ref_{cid}.png"
                if not (p_ref.is_file() and t_ref.is_file() and not is_portrait_ref_style_compatible(p_ref, t_ref)):
                    continue
                if recorded_refs is not None:
                    used_portrait = any(
                        p_ref.name.lower() in str((r or {}).get("path") or "").replace("\\", "/").lower()
                        for r in recorded_refs
                    )
                    if used_portrait:
                        portrait_mismatch = True
                        break
                else:
                    s_paths = c_obj.get("state_reference_paths") if isinstance(c_obj.get("state_reference_paths"), dict) else {}
                    if s_paths.get("portrait") and p_ref.name.lower() in str(s_paths.get("portrait")).replace("\\", "/").lower():
                        # Skip flagging if Style Lock already enforced turnaround fallback on rendered versions
                        ver_list = pmeta.get("versions") if isinstance(pmeta.get("versions"), list) else []
                        if not ver_list:
                            portrait_mismatch = True
                            break

            panel_entries.append(
                {
                    **record,
                    "trans": trans,
                    "is_stripped_neg": is_stripped_neg,
                    "missing_male_neg": missing_male_neg,
                    "portrait_mismatch": portrait_mismatch,
                    "has_male_char": has_male_char,
                }
            )

    if not panel_entries:
        return {
            "ok": True,
            "project_id": project_id,
            "coherence_score": 0.0,
            "status": "pending",
            "anchor_path": sb.get("master_style_anchor_path") or "",
            "panel_count": 0,
            "summary": {
                "mean_drift_sigma": 0.0,
                "max_intra_page_jump": 0.0,
                "p0_count": 0,
                "p1_count": 0,
                "source_compared_count": 0,
                "mean_source_corr": None,
                "source_structure_mismatch_count": 0,
                "monochrome_color_bleed_count": 0,
                "color_bleed_count": 0,
                "blank_or_low_entropy_panel_count": 0,
                "stripped_neg_count": 0,
                "ref_style_spread": ref_style_spread,
            },
            "ref_sheets": ref_sheets_out,
            "outliers": [],
        }

    # Resolve reference style center: Master Style Anchor if set, else book median
    feat_keys = tuple(_FEATURE_FLOORS)
    # Defects should not redefine what is normal, even on a short page.
    clean_fps = [e["fp"] for e in panel_entries if not e["quality"]["defects"]]
    available = clean_fps or [e["fp"] for e in panel_entries if e["fp"]]
    book_center, stds = _style_distribution(available or [dict.fromkeys(feat_keys, 0.0)])
    center = dict(book_center)
    anchor_path_rel = str(sb.get("master_style_anchor_path") or "")
    anchor_fp = sb.get("style_signature") if (anchor_path_rel and isinstance(sb.get("style_signature"), dict) and sb["style_signature"]) else None
    anchor_src_fp: dict[str, float] | None = None
    if anchor_fp is None:
        cands = _rank_style_records(panel_entries)
        if cands:
            anchor_path_rel = cands[0]["rel_path"]
    else:
        center = {k: _fp_val(anchor_fp, k, center[k]) for k in feat_keys}
        for e in panel_entries:
            if e.get("rel_path") == anchor_path_rel and e.get("source_fp"):
                anchor_src_fp = e["source_fp"]
                break

    # Coordinate-consistent source baseline for faithful `manga2manga` panels (aligns with anchor source when pinned)
    src_fps_all = [e["source_fp"] for e in panel_entries if isinstance(e.get("source_fp"), dict) and e["source_fp"]]
    src_center: dict[str, float] | None = None
    if anchor_src_fp is not None:
        src_center = {k: _fp_val(anchor_src_fp, k, 0.0) for k in feat_keys}
    elif len(src_fps_all) >= 2:
        src_center, _ = _style_distribution(src_fps_all)

    # In `manga2manga`, prevent source-inherited spread (e.g., 1 halftone sky panel on a 4-panel page)
    # from inflating MAD `stds[k]` and hiding a genuinely over-blurred or drifted sibling panel!
    if src_center is not None and len(src_fps_all) >= 2:
        paired_clean = [
            (e["fp"], e["source_fp"])
            for e in panel_entries
            if not e["quality"]["defects"] and e.get("fp") and isinstance(e.get("source_fp"), dict) and e["source_fp"]
        ]
        if len(paired_clean) >= 2:
            for k, floor in _FEATURE_FLOORS.items():
                if k == "highlight_wash":
                    continue
                deltas = np.asarray([_fp_val(p_fp, k) - _fp_val(s_fp, k) for p_fp, s_fp in paired_clean], dtype=np.float32)
                d_med = float(np.median(deltas))
                res_mad = 1.4826 * float(np.median(np.abs(deltas - d_med)))
                stds[k] = max(floor, min(stds[k], res_mad))

    # Precompute per-location median luminance for same-location atmosphere continuity checks
    by_loc_l: dict[str, list[float]] = {}
    for e in panel_entries:
        loc_id = str(e.get("location_id") or "").strip()
        is_mono_e = bool((e.get("quality", {}).get("metrics") or {}).get("monochrome_expected"))
        if loc_id and not is_mono_e and e["fp"]:
            by_loc_l.setdefault(loc_id, []).append(float(e["fp"].get("lab_l", 50.0)))
    loc_med_l = {loc: float(np.median(vals)) for loc, vals in by_loc_l.items() if len(vals) >= 2}

    # Compute per-panel rendering-medium drift sigma & intra-page sibling medium jump sigma
    by_page: dict[int, list[dict[str, Any]]] = {}
    for e in panel_entries:
        fp_e = e["fp"] or center
        s_fp = e.get("source_fp") if isinstance(e.get("source_fp"), dict) else None
        z_vals = []
        for k in feat_keys:
            val_k = _fp_val(fp_e, k, center[k])
            z_k = (val_k - center[k]) / stds[k]
            # Faithful `manga2manga` source-inherited texture adjustment: subtract ONLY the same-sign
            # deviation already present in the original artist's source crop (never dampens `highlight_wash`
            # or opposite-sign AI drift/blur/hallucinations!).
            if k != "highlight_wash" and s_fp is not None and src_center is not None:
                z_src = (_fp_val(s_fp, k, src_center[k]) - src_center[k]) / stds[k]
                if z_k * z_src > 0.0:
                    explained = math.copysign(min(abs(z_k), abs(z_src) * 0.90), z_k)
                    z_k -= explained
            # Intentional crisp-ink high-key scenes (e.g. bright wedding/snow/B&W sky with strong lineart)
            # are NOT bleached highlight washout — damp washout Z when ink crispness is strong!
            if k == "highlight_wash" and z_k > 1.2:
                is_mono_e = bool((e.get("quality", {}).get("metrics") or {}).get("monochrome_expected"))
                has_crisp_ink = _fp_val(fp_e, "ink_p95_norm") >= max(16.0, center["ink_p95_norm"] * 0.78) and _fp_val(fp_e, "ink_line_density") >= max(0.24, center["ink_line_density"] * 0.65)
                if is_mono_e or (has_crisp_ink and float(fp_e.get("highlight_wash", 0.0)) < 0.42 and _fp_val(fp_e, "flat_cel") < center["flat_cel"] + 0.18):
                    z_k *= 0.45
            z_vals.append(z_k)
        vec = np.array(z_vals, dtype=np.float32)
        e["z_vec"] = vec
        e["drift_sigma"] = round(float(np.sqrt(np.mean(vec * vec))), 2)
        by_page.setdefault(e["page"], []).append(e)

    # Compute intra-page sibling jump excluding defective OR severe P0-drift outlier siblings as reference targets
    # so a single broken outlier panel flags ITSELF with the full jump instead of cascade-penalizing healthy siblings!
    max_intra_page_jump = 0.0
    for _pg, grp in by_page.items():
        for i in range(len(grp)):
            max_sib = 0.0
            for j in range(len(grp)):
                if i == j:
                    continue
                sib_is_severe_outlier = (
                    bool(grp[j]["quality"]["defects"])
                    or float(grp[j]["drift_sigma"]) >= 1.95
                    or bool(grp[j]["trans"].get("has_translucency_bleed"))
                )
                if sib_is_severe_outlier:
                    continue
                d_sib = float(np.sqrt(np.mean((grp[i]["z_vec"] - grp[j]["z_vec"]) ** 2)))
                if d_sib > max_sib:
                    max_sib = d_sib
            grp[i]["intra_page_jump"] = round(max_sib, 2)
            if max_sib > max_intra_page_jump:
                max_intra_page_jump = max_sib

    outliers: list[dict[str, Any]] = []
    p0_count = 0
    p1_count = 0
    for e in panel_entries:
        fp = e["fp"] or center
        s_fp = e.get("source_fp") if isinstance(e.get("source_fp"), dict) else None
        trans = e["trans"]
        ds = float(e["drift_sigma"])
        findings = e["quality"]["defects"]
        flags = [d["defect_type"] for d in findings]
        is_mono_e = bool((e.get("quality", {}).get("metrics") or {}).get("monochrome_expected"))

        # Calibrated `airbrush_otome_drift`: requires elevated continuous smooth gradient
        # AND either weakened ink crispness / dropped cel flatness OR extreme >2.2σ outlier.
        # On faithful `manga2manga` halftone/gradient sources (`src_air >= 0.55`), skip false flag ONLY
        # when the redraw did not introduce airbrush smoothing beyond the source's own halftone (`<= src_air + 0.08`).
        air_val = _fp_val(fp, "airbrush", center["airbrush"])
        air_z = (air_val - center["airbrush"]) / max(0.05, stds["airbrush"])
        ink_n = _fp_val(fp, "ink_p95_norm", center["ink_p95_norm"])
        ink_weakened = (ink_n < center["ink_p95_norm"] * 0.84) or (_fp_val(fp, "flat_cel") < center["flat_cel"] - 0.14)
        src_inherited_halftone = bool(
            s_fp is not None
            and _fp_val(s_fp, "airbrush") >= 0.55
            and air_val <= _fp_val(s_fp, "airbrush") + 0.08
        )
        if (
            not is_mono_e
            and not src_inherited_halftone
            and air_val > max(0.24, center["airbrush"] + 1.60 * stds["airbrush"])
            and (ink_weakened or air_z >= 2.2)
        ):
            flags.append("airbrush_otome_drift")

        # Highlight washout: strict on full-color unfinished/bleached frames (`opm_v3/p1_2`),
        # while avoiding false positives on crisp-ink high-key bridal/B&W panels.
        hw_val = float(fp.get("highlight_wash", 0.0))
        hw_crisp_exempt = is_mono_e or (
            hw_val < 0.42
            and ink_n >= max(18.0, center["ink_p95_norm"] * 0.80)
            and _fp_val(fp, "ink_line_density") >= max(0.26, center["ink_line_density"] * 0.68)
            and _fp_val(fp, "flat_cel") < center["flat_cel"] + 0.16
        )
        if not hw_crisp_exempt and hw_val > max(0.32, center["highlight_wash"] + 1.6 * stds["highlight_wash"]):
            flags.append("highlight_washout")

        ink_p95_excess = ink_n > center["ink_p95_norm"] + 2.2 * stds["ink_p95_norm"]
        if ink_p95_excess and s_fp is not None and src_center is not None:
            if (_fp_val(s_fp, "ink_p95_norm") - src_center["ink_p95_norm"]) >= (ink_n - center["ink_p95_norm"]) * 0.70:
                ink_p95_excess = False
        ink_line_excess = _fp_val(fp, "ink_line_density") > max(0.86, center["ink_line_density"] + 2.0 * stds["ink_line_density"])
        if ink_line_excess and s_fp is not None and src_center is not None:
            if (_fp_val(s_fp, "ink_line_density") - src_center["ink_line_density"]) >= 0.15:
                ink_line_excess = False
        if ink_p95_excess or ink_line_excess:
            flags.append("heavy_ink_outlier")

        # Same-location scene atmosphere jump (ONLY within identical location_id!)
        loc_id = str(e.get("location_id") or "").strip()
        if loc_id in loc_med_l and not is_mono_e:
            if abs(float(fp.get("lab_l", 50.0)) - loc_med_l[loc_id]) >= 28.0:
                flags.append("same_scene_lighting_jump")

        if trans.get("has_translucency_bleed"):
            flags.append("translucency_bleed_risk")
        if e["is_stripped_neg"]:
            flags.append("stripped_negative_prompt")
        if e["portrait_mismatch"]:
            flags.append("ref_portrait_mismatch")
        if e["intra_page_jump"] >= 1.95:
            flags.append("intra_page_style_jump")

        is_p0 = bool(
            any(d["priority"] == "P0" for d in findings)
            or trans.get("has_translucency_bleed")
            or ds >= 1.95
            or ("airbrush_otome_drift" in flags and e["has_male_char"] and (ds >= 1.40 or ink_n < center["ink_p95_norm"] * 0.78))
            or ("airbrush_otome_drift" in flags and "ref_portrait_mismatch" in flags)
        )
        is_p1 = (not is_p0) and bool(ds >= 1.35 or len(flags) >= 1)
        if is_p0 or is_p1:
            sev = "P0" if is_p0 else "P1"
            if is_p0:
                p0_count += 1
            else:
                p1_count += 1
            outliers.append(
                {
                    "panel_id": e["panel_id"],
                    "page": e["page"],
                    "drift_sigma": ds,
                    "intra_page_jump": e["intra_page_jump"],
                    "severity": sev,
                    "flags": flags or ["style_signature_drift"],
                    "metrics": {**e["fp"], **e["quality"]["metrics"], "translucency_score": trans["translucency_score"]},
                    "diagnostics": [d["description"] for d in findings],
                    "thumb_url": e["thumb_url"],
                }
            )

    outliers.sort(key=lambda o: (0 if o["severity"] == "P0" else 1, -float(o["drift_sigma"]), int(o["page"])))
    mean_drift = round(float(np.mean([e["drift_sigma"] for e in panel_entries])), 2)
    quality_metrics = [e["quality"]["metrics"] for e in panel_entries]
    source_corr = [m["source_corr"] for m in quality_metrics if m["source_status"] == "compared"]
    defect_types = [d["defect_type"] for e in panel_entries for d in e["quality"]["defects"]]
    coherence_score = compute_coherence_score(
        mean_drift_sigma=mean_drift,
        p0_count=p0_count,
        p1_count=p1_count,
        panel_count=len(panel_entries),
        max_intra_page_jump=max_intra_page_jump,
    )

    return {
        "ok": True,
        "project_id": project_id,
        "coherence_score": coherence_score,
        "anchor_path": anchor_path_rel,
        "panel_count": len(panel_entries),
        "summary": {
            "mean_drift_sigma": mean_drift,
            "max_intra_page_jump": round(max_intra_page_jump, 2),
            "p0_count": p0_count,
            "p1_count": p1_count,
            "stripped_neg_count": stripped_neg_count,
            "source_compared_count": len(source_corr),
            "mean_source_corr": round(float(np.mean(source_corr)), 4) if source_corr else None,
            "source_skipped_count": sum(m["source_status"] not in ("absent", "compared") for m in quality_metrics),
            "color_bleed_count": sum(1 for m in quality_metrics if bool(m.get("color_bleed"))),
            **{f"{code}_count": defect_types.count(code) for code in (
                "source_structure_mismatch", "monochrome_color_bleed", "blank_or_low_entropy_panel",
                "ai_baked_text_or_bubble", "corner_watermark_artifact", "source_aspect_drift",
                "internal_panel_split",
            )},
            "ref_style_spread": ref_style_spread,
        },
        "ref_sheets": ref_sheets_out,
        "outliers": outliers[:30],
    }


# ============================================================================
# 7. Reversible Ink-Protected Per-Scene CIELAB Tone Harmonizer (0 GPU VRAM!)
# ============================================================================

def harmonize_image_cielab_ink_protected(
    src_img: Image.Image,
    target_lab_median: tuple[float, float, float],
    *,
    strength: float = 0.22,
) -> tuple[Image.Image, dict[str, float]]:
    """Subtle, ink-protected CIELAB tone harmonization protecting dark 2D ink (`L* < 28`) & highlights (`L* > 95`)!

    Shifts ONLY midtone luminance & color temperature gently toward `target_lab_median` so sibling panels
    in the same scene share cohesive atmosphere while black G-pen ink lines & pure white sparkles stay 100% crisp.
    """
    eff_s = max(0.0, min(0.45, float(strength)))
    rgb_in = np.asarray(src_img.convert("RGB"), dtype=np.uint8)
    if eff_s <= 1e-4:
        return src_img.convert("RGB").copy(), {"delta_l": 0.0, "delta_a": 0.0, "delta_b": 0.0, "ink_preserved_ratio": 1.0}

    lab = rgb_u8_to_lab(rgb_in)
    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]

    # Strict protection mask: 0.0 for dark hand-drawn ink (L* < 28) AND 0.0 for pure paper/specular highlights (L* > 95)!
    mid_mask = (L >= 28.0) & (L <= 95.0)
    if not bool(mid_mask.any()):
        return src_img.convert("RGB").copy(), {"delta_l": 0.0, "delta_a": 0.0, "delta_b": 0.0, "ink_preserved_ratio": 1.0}

    cur_l = float(np.median(L[mid_mask]))
    cur_a = float(np.median(a[mid_mask]))
    cur_b = float(np.median(b[mid_mask]))

    dl = max(-12.0, min(12.0, (float(target_lab_median[0]) - cur_l) * eff_s))
    da = max(-10.0, min(10.0, (float(target_lab_median[1]) - cur_a) * eff_s))
    db = max(-10.0, min(10.0, (float(target_lab_median[2]) - cur_b) * eff_s))

    # Smooth protection ramp strictly zero inside L* <= 28 and L* >= 95
    ink_w = np.clip((L - 28.0) / 10.0, 0.0, 1.0)
    hi_w = np.clip((95.0 - L) / 6.0, 0.0, 1.0)
    prot_w = (ink_w * hi_w).astype(np.float32)

    out_lab = lab.copy()
    out_lab[..., 0] = np.clip(L + dl * prot_w, 0.0, 100.0)
    out_lab[..., 1] = np.clip(a + da * prot_w, -128.0, 127.0)
    out_lab[..., 2] = np.clip(b + db * prot_w, -128.0, 127.0)
    out_rgb = lab_to_rgb_u8(out_lab)

    # Hard pixel-exact copy back for strict dark ink (L* < 28) & pure highlights (L* > 95) -> guaranteed 0.00 drift!
    strict_protect = (L < 28.0) | (L > 95.0)
    out_rgb[strict_protect] = rgb_in[strict_protect]

    return Image.fromarray(out_rgb, mode="RGB"), {
        "delta_l": round(dl, 2),
        "delta_a": round(da, 2),
        "delta_b": round(db, 2),
        "ink_preserved_ratio": round(float((L < 28.0).mean()), 4),
    }


def harmonize_project_scene_tone(
    projects_dir: Path,
    project_id: str,
    *,
    pages: list[int] | None = None,
    strength: float | None = None,
    backup: bool = True,
    revert: bool = False,
    recompose: bool = True,
) -> dict[str, Any]:
    """Reversible, ink-protected per-page / per-scene CIELAB tone harmonization (`POST /harmonize-scene-tone`)."""
    from .scene_store import load_page_scene

    pdir = _resolve_project_dir(projects_dir, project_id)
    mpath = pdir / "manifest.json"
    manifest = _read_json(mpath)
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")
    wb_meta = load_workbench_meta(pdir)
    sb = load_project_style_bible(pdir, manifest, wb_meta)

    eff_strength = round(
        max(
            0.0,
            min(
                0.45,
                float(strength if strength is not None else sb.get("harmonize_scene_tone_strength", 0.22)),
            ),
        ),
        3,
    )
    target_pages_set = {int(p) for p in pages} if pages else None
    backup_dir = pdir / "history" / "_harmonize_backup"
    affected_pages: set[int] = set()
    processed_panels: list[dict[str, Any]] = []

    with get_project_io_lock(project_id):
        if revert:
            if backup_dir.is_dir():
                for pg in manifest.get("pages") or []:
                    pg_num = int(pg.get("page") or 1)
                    if target_pages_set is not None and pg_num not in target_pages_set:
                        continue
                    for pnl in pg.get("panels") or []:
                        pid = str(pnl.get("id") or "")
                        bak_p = backup_dir / f"{pid}.png"
                        dst_p = resolve_project_asset(pdir, pnl.get("image_path"), [pdir / "panels" / f"{pid}.png"])
                        if bak_p.is_file() and dst_p is not None:
                            atomic_copy_file(bak_p, dst_p)
                            affected_pages.add(pg_num)
                            processed_panels.append({"panel_id": pid, "page": pg_num, "action": "reverted"})
        else:
            # Optional anchor tone blend (25% anchor + 75% scene median)
            anchor_lab: tuple[float, float, float] | None = None
            ap_rel = str(sb.get("master_style_anchor_path") or "").strip()
            if ap_rel:
                ap_res = resolve_project_asset(pdir, ap_rel, [pdir / ap_rel])
                if ap_res is not None and ap_res.is_file():
                    afp = compute_image_style_fingerprint(ap_res)
                    anchor_lab = (afp["lab_l"], afp["lab_a"], afp["lab_b"])

            for pg in sorted(manifest.get("pages") or [], key=lambda x: int(x.get("page") or 0)):
                pg_num = int(pg.get("page") or 1)
                if target_pages_set is not None and pg_num not in target_pages_set:
                    continue

                # Group panels on this page by location_id so same-scene panels harmonize cleanly together
                by_loc: dict[str, list[tuple[str, Path, dict[str, float]]]] = {}
                for pnl in pg.get("panels") or []:
                    pid = str(pnl.get("id") or "")
                    rp = resolve_project_asset(pdir, pnl.get("image_path"), [pdir / "panels" / f"{pid}.png"])
                    if rp is None or not rp.is_file():
                        continue
                    loc_key = str(pnl.get("location_id") or f"_pg_{pg_num}")
                    fp = compute_image_style_fingerprint(rp)
                    by_loc.setdefault(loc_key, []).append((pid, rp, fp))

                for _loc_key, items in by_loc.items():
                    if not items:
                        continue
                    med_l = float(np.median([x[2]["lab_l"] for x in items]))
                    med_a = float(np.median([x[2]["lab_a"] for x in items]))
                    med_b = float(np.median([x[2]["lab_b"] for x in items]))
                    if anchor_lab is not None:
                        tgt_lab = (
                            med_l * 0.75 + anchor_lab[0] * 0.25,
                            med_a * 0.75 + anchor_lab[1] * 0.25,
                            med_b * 0.75 + anchor_lab[2] * 0.25,
                        )
                    else:
                        tgt_lab = (med_l, med_a, med_b)

                    for pid, rp, _fp in items:
                        if backup:
                            backup_dir.mkdir(parents=True, exist_ok=True)
                            bak_p = backup_dir / f"{pid}.png"
                            if not bak_p.is_file():
                                atomic_copy_file(rp, bak_p)
                        with Image.open(rp) as src_im:
                            harm_im, h_info = harmonize_image_cielab_ink_protected(src_im, tgt_lab, strength=eff_strength)
                        atomic_save_image(harm_im, rp, fmt="PNG")
                        affected_pages.add(pg_num)
                        processed_panels.append({"panel_id": pid, "page": pg_num, "action": "harmonized", **h_info})

        # Recompose affected pages so live Canvas & exported pages reflect harmonized/reverted tone!
        page_urls: dict[int, str] = {}
        if recompose and affected_pages:
            pages_dir = pdir / "pages"
            pages_dir.mkdir(parents=True, exist_ok=True)
            for pg_num in sorted(affected_pages):
                pg_dict = next((p for p in (manifest.get("pages") or []) if int(p.get("page") or 0) == pg_num), None)
                if pg_dict is None:
                    continue
                scene = load_page_scene(projects_dir, project_id, pg_num, refresh_panels=True)
                comp_im = render_scene_page_image(pdir, pg_dict, scene, manifest.get("style") or {}, resolve_project_asset)
                out_png = pages_dir / f"page_{pg_num:02d}.png"
                atomic_save_image(comp_im, out_png, fmt="PNG")
                pg_dict["composed_image_path"] = str(out_png)
                page_urls[pg_num] = f"{_file_url_for(pdir, out_png)}?t={int(out_png.stat().st_mtime * 1000)}"
            _write_json(mpath, manifest)

    return {
        "ok": True,
        "project_id": project_id,
        "reverted": bool(revert),
        "strength": eff_strength,
        "affected_pages": sorted(affected_pages),
        "panels_processed": len(processed_panels),
        "panels": processed_panels,
        "page_urls": page_urls,
        "has_backup": backup_dir.is_dir() and any(backup_dir.glob("*.png")),
    }
