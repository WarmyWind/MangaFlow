"""Deterministic 0-VRAM Commercial Manga Polish & Harmonization Engine for MangaFlowStudio.

Elevates raw AI-rendered manga panels to commercial print/webtoon finish without GPU cost,
without dulling colors, and without compromising honest visual QA checks:
  1. C1-Smooth Filmic Highlight Roll-Off & Shadow Grounding (or print-grade B&W ink/paper
     calibration via `normalize_monochrome_image` on monochrome pages).
  2. Anchor-Locked Ink-Protected Per-Scene CIELAB Tonal & Contrast Harmonization
     (`L* < 28` dark ink & `L* > 95` specular sparkles strictly pixel-preserved).
  3. Edge-Gated G-Pen Ink Micro-Contrast (touches ONLY dark contour edges, leaving flat
     2D cel skin interiors 100% smooth with zero realism noise).
  4. Fully atomic, idempotent, and reversible via `history/_polish_backup/{panel_id}.png`.
"""

from __future__ import annotations

import hashlib
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from mangaflow.postprocess.ink_normalize import normalize_monochrome_image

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
from .style_lock import (
    compute_image_style_fingerprint,
    harmonize_image_cielab_ink_protected,
    lab_to_rgb_u8,
    load_project_style_bible,
    rgb_u8_to_lab,
)
from .visual_qa_agent import expects_monochrome, load_qa_image, measure_panel_signal


def _file_sha1_short(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def apply_highlight_rolloff_and_value_anchor(
    src_img: Image.Image,
    *,
    monochrome: bool = False,
    knee_l: float = 86.0,
    ceiling_l: float = 96.2,
) -> tuple[Image.Image, dict[str, Any]]:
    """Apply C1-smooth filmic highlight roll-off + gentle shadow black-floor grounding (or B&W calibration).

    - Full-color panels: compresses blown highlight shoulders (`L* > 86`) monotonically with slope 1.0
      at the knee and gentle chroma preservation (`1.04–1.06x`), preventing chalky white washout while
      keeping colors vibrant; gently grounds milky black floors (`P02(L*) > 16`) without crushing midtones.
    - Monochrome panels: runs `normalize_monochrome_image()` for pure neutral `#FFFFFF` paper and
      rich `#0A0A0A` India ink with zero color cast.
    """
    rgb_im = src_img.convert("RGB")
    if monochrome:
        cal = normalize_monochrome_image(rgb_im, sharpen=True)
        return cal, {"mode": "monochrome_calibrated", "rolloff_applied": False, "shadow_grounded": False}

    arr = np.asarray(rgb_im, dtype=np.uint8)
    lab = rgb_u8_to_lab(arr)
    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]

    # Measure highlight washout & shadow floor
    rf = arr[..., 0].astype(np.float32) / 255.0
    gf = arr[..., 1].astype(np.float32) / 255.0
    bf = arr[..., 2].astype(np.float32) / 255.0
    cmax = np.maximum(np.maximum(rf, gf), bf)
    cmin = np.minimum(np.minimum(rf, gf), bf)
    sat = np.where(cmax > 1e-4, (cmax - cmin) / np.maximum(cmax, 1e-4), 0.0)

    wash_before = float(((L > 90.0) & (sat < 0.10)).mean())
    p02_l = float(np.percentile(L, 2.0))
    p50_l = float(np.percentile(L, 50.0))
    p95_l = float(np.percentile(L, 95.0))

    out_L = L.copy()
    out_a = a.copy()
    out_b = b.copy()

    # Stage 1A: C1-smooth highlight shoulder compression strictly above `knee_l`
    # f(t) = t - (1 - s) * t^2 on t = (L - knee)/(100 - knee) in [0, 1]
    # Guarantees f(0)=0, f'(0)=1 (smooth join), f'(t) > 0 everywhere (monotonic), f(1)=s!
    rolloff_applied = False
    roll_alpha = 0.0
    if p95_l > 88.0 or wash_before > 0.10:
        eff_ceil = 94.8 if wash_before > 0.22 else float(ceiling_l)
        eff_knee = max(78.0, min(90.0, float(knee_l)))
        span = max(4.0, 100.0 - eff_knee)
        s_ratio = max(0.56, min(0.95, (eff_ceil - eff_knee) / span))
        severity = max((p95_l - 86.0) / 12.0, (wash_before - 0.08) / 0.24)
        roll_alpha = float(np.clip(severity, 0.0, 1.0))
        if roll_alpha > 0.04:
            hi_mask = out_L > eff_knee
            if bool(hi_mask.any()):
                t = np.clip((out_L[hi_mask] - eff_knee) / span, 0.0, 1.0)
                f_t = t - (1.0 - s_ratio) * (t * t)
                rolled = eff_knee + f_t * span
                out_L[hi_mask] = out_L[hi_mask] * (1.0 - roll_alpha) + rolled * roll_alpha
                # Preserve subtle luminous color inside compressed highlights instead of dull gray
                chroma_boost = 1.0 + 0.055 * roll_alpha * t
                out_a[hi_mask] = np.clip(out_a[hi_mask] * chroma_boost, -128.0, 127.0)
                out_b[hi_mask] = np.clip(out_b[hi_mask] * chroma_boost, -128.0, 127.0)
                rolloff_applied = True

    # Stage 1B: Gentle shadow black-floor grounding when blacks sit milky/elevated
    shadow_grounded = False
    shadow_pull = 0.0
    if p02_l > 16.0 and p50_l > 34.0 and (p95_l - p02_l) > 24.0:
        shadow_pull = min(6.0, (p02_l - 12.0) * 0.42)
        if shadow_pull >= 0.8:
            toe_w = np.clip((30.0 - out_L) / 30.0, 0.0, 1.0)
            out_L = np.clip(out_L - shadow_pull * (toe_w * toe_w), 0.0, 100.0)
            shadow_grounded = True

    if not rolloff_applied and not shadow_grounded:
        return rgb_im.copy(), {
            "mode": "full_color_unchanged",
            "rolloff_applied": False,
            "roll_alpha": 0.0,
            "shadow_grounded": False,
            "wash_before": round(wash_before, 4),
            "wash_after": round(wash_before, 4),
        }

    out_lab = np.stack([np.clip(out_L, 0.0, 100.0), out_a, out_b], axis=-1)
    out_rgb = lab_to_rgb_u8(out_lab)
    wash_after = float(((out_L > 90.0) & (sat < 0.10)).mean())
    return Image.fromarray(out_rgb, mode="RGB"), {
        "mode": "full_color_filmic",
        "rolloff_applied": rolloff_applied,
        "roll_alpha": round(roll_alpha, 3),
        "shadow_grounded": shadow_grounded,
        "shadow_pull": round(shadow_pull, 2),
        "wash_before": round(wash_before, 4),
        "wash_after": round(wash_after, 4),
    }


def enhance_manga_ink_microcontrast(
    src_img: Image.Image,
    *,
    strength: float = 0.32,
) -> tuple[Image.Image, dict[str, Any]]:
    """Edge-gated G-pen ink line micro-contrast enhancement.

    Strictly restricted to dark high-gradient contour edges (`L* < 42` & `gmag >= 6.5`),
    leaving smooth 2D cel-shaded skin & sky interiors 100% untouched (zero realism noise!).
    """
    eff_s = max(0.0, min(0.70, float(strength)))
    rgb_im = src_img.convert("RGB")
    if eff_s <= 0.01:
        return rgb_im.copy(), {"ink_enhanced": False, "ink_edge_ratio": 0.0}

    arr = np.asarray(rgb_im, dtype=np.uint8)
    lab = rgb_u8_to_lab(arr)
    L = lab[..., 0]

    # Spatial gradient magnitude on full resolution
    gx = np.abs(np.diff(L, axis=1, prepend=L[:, :1]))
    gy = np.abs(np.diff(L, axis=0, prepend=L[:1, :]))
    gmag = np.hypot(gx, gy)

    # Local 3x3 luminance baseline for restrained edge-only unsharp detail
    l_u8 = np.clip(np.round(L * 2.55), 0, 255).astype(np.uint8)
    blur_l = np.asarray(Image.fromarray(l_u8, mode="L").filter(ImageFilter.BoxBlur(1)), dtype=np.float32) / 2.55

    # Ink contour gate: strictly 0 on bright/skin pixels (L* >= 42) and flat fills (gmag <= 6.5)
    dark_w = np.clip((42.0 - L) / 16.0, 0.0, 1.0)
    edge_w = np.clip((gmag - 6.5) / 10.0, 0.0, 1.0)
    ink_gate = (dark_w * edge_w).astype(np.float32)

    ink_edge_ratio = float((ink_gate > 0.15).mean())
    if ink_edge_ratio < 0.002:
        return rgb_im.copy(), {"ink_enhanced": False, "ink_edge_ratio": round(ink_edge_ratio, 4)}

    # Subtle G-pen contour crispness + edge-gated luminance micro-detail
    ink_darken = (4.2 * eff_s) * ink_gate
    high_edge_w = np.clip((gmag - 9.0) / 12.0, 0.0, 1.0) * np.clip((88.0 - L) / 18.0, 0.0, 1.0)
    edge_unsharp = np.clip((L - blur_l) * (0.26 * eff_s), -4.0, 4.0) * high_edge_w

    out_lab = lab.copy()
    out_lab[..., 0] = np.clip(L - ink_darken + edge_unsharp, 0.0, 100.0)
    out_rgb = lab_to_rgb_u8(out_lab)

    # Preserve pure flat interior pixels untouched byte-for-byte
    flat_keep = (ink_gate <= 0.01) & (high_edge_w <= 0.01)
    out_rgb[flat_keep] = arr[flat_keep]
    return Image.fromarray(out_rgb, mode="RGB"), {
        "ink_enhanced": True,
        "ink_edge_ratio": round(ink_edge_ratio, 4),
    }


def _align_midtone_contrast_ink_protected(
    src_img: Image.Image,
    target_l_iqr: float,
    *,
    strength: float = 0.25,
) -> tuple[Image.Image, dict[str, float]]:
    """Gently align midtone luminance spread (IQR) toward target within ±12%, preserving dark ink & highlights."""
    eff_s = max(0.0, min(0.45, float(strength)))
    rgb_in = np.asarray(src_img.convert("RGB"), dtype=np.uint8)
    if eff_s <= 1e-4 or target_l_iqr < 6.0:
        return src_img.convert("RGB").copy(), {"contrast_gain": 1.0}

    lab = rgb_u8_to_lab(rgb_in)
    L = lab[..., 0]
    mid_mask = (L >= 28.0) & (L <= 95.0)
    if int(mid_mask.sum()) < 64:
        return src_img.convert("RGB").copy(), {"contrast_gain": 1.0}

    mid_vals = L[mid_mask]
    cur_iqr = float(np.percentile(mid_vals, 75.0) - np.percentile(mid_vals, 25.0))
    if cur_iqr < 4.0:
        return src_img.convert("RGB").copy(), {"contrast_gain": 1.0}

    raw_ratio = float(target_l_iqr) / cur_iqr
    gain = float(np.clip(1.0 + (raw_ratio - 1.0) * eff_s, 0.88, 1.12))
    if abs(gain - 1.0) < 0.015:
        return src_img.convert("RGB").copy(), {"contrast_gain": 1.0}

    med_l = float(np.median(mid_vals))
    ink_w = np.clip((L - 28.0) / 10.0, 0.0, 1.0)
    hi_w = np.clip((95.0 - L) / 6.0, 0.0, 1.0)
    prot_w = (ink_w * hi_w).astype(np.float32)

    out_lab = lab.copy()
    delta_l = (L - med_l) * (gain - 1.0) * prot_w
    out_lab[..., 0] = np.clip(L + delta_l, 0.0, 100.0)
    out_rgb = lab_to_rgb_u8(out_lab)
    strict_protect = (L < 28.0) | (L > 95.0)
    out_rgb[strict_protect] = rgb_in[strict_protect]
    return Image.fromarray(out_rgb, mode="RGB"), {"contrast_gain": round(gain, 3)}


def polish_single_panel_image(
    src_img: Image.Image,
    *,
    target_lab: tuple[float, float, float] | None = None,
    target_l_iqr: float | None = None,
    harmonize_strength: float = 0.22,
    monochrome: bool = False,
    apply_highlight_rolloff: bool = True,
    apply_ink_microcontrast: bool = True,
) -> tuple[Image.Image, dict[str, Any]]:
    """Run the full 3-stage deterministic commercial polish pass on a single PIL image (0 VRAM)."""
    cur = src_img.convert("RGB")
    diag: dict[str, Any] = {"monochrome": bool(monochrome)}

    # Stage 1: Filmic highlight roll-off & value grounding (or print B&W calibration)
    if apply_highlight_rolloff or monochrome:
        cur, s1 = apply_highlight_rolloff_and_value_anchor(cur, monochrome=monochrome)
        diag["stage1_exposure"] = s1

    # Stage 2: Anchor-locked ink-protected CIELAB tone + gentle contrast harmonization (full-color only)
    if not monochrome and target_lab is not None and float(harmonize_strength) > 0.005:
        cur, s2 = harmonize_image_cielab_ink_protected(cur, target_lab, strength=harmonize_strength)
        if target_l_iqr is not None and target_l_iqr >= 6.0:
            cur, c_info = _align_midtone_contrast_ink_protected(cur, target_l_iqr, strength=harmonize_strength * 0.85)
            s2 = {**s2, **c_info}
        diag["stage2_harmonize"] = s2

    # Stage 3: Edge-gated G-pen ink micro-contrast (full-color only; monochrome already sharpened in Stage 1)
    if not monochrome and apply_ink_microcontrast:
        cur, s3 = enhance_manga_ink_microcontrast(cur, strength=0.30)
        diag["stage3_ink"] = s3

    return cur, diag


def _midtone_lab_iqr(img: Image.Image) -> float:
    small = img.convert("RGB").copy()
    small.thumbnail((256, 256), Image.Resampling.BILINEAR)
    lab = rgb_u8_to_lab(np.asarray(small, dtype=np.uint8))
    L = lab[..., 0]
    mid = L[(L >= 28.0) & (L <= 95.0)]
    if mid.size < 32:
        return 24.0
    return float(np.percentile(mid, 75.0) - np.percentile(mid, 25.0))


def polish_project_panels(
    projects_dir: Path,
    project_id: str,
    *,
    pages: list[int] | None = None,
    panel_ids: list[str] | None = None,
    harmonize_strength: float | None = None,
    backup: bool = True,
    revert: bool = False,
    recompose: bool = False,
) -> dict[str, Any]:
    """Deterministic 0-VRAM Commercial Manga Polish across a project's rendered panels.

    Contract:
      Returns `{ok, project_id, panels_processed, actions, skipped, reverted, affected_pages, has_backup, page_urls}`.
    Idempotent & reversible:
      Stores raw unpolished panel backups in `history/_polish_backup/{panel_id}.png` and records
      hashes in `history/_polish_backup/_polish_state.json` so re-running polish always starts
      from the latest raw render (never double-cooking an already-polished panel!).
    """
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
                float(harmonize_strength if harmonize_strength is not None else sb.get("harmonize_scene_tone_strength", 0.24)),
            ),
        ),
        3,
    )
    target_pages_set = {int(p) for p in pages} if pages else None
    target_panels_set = {str(x).strip() for x in panel_ids if str(x).strip()} if panel_ids else None

    backup_dir = pdir / "history" / "_polish_backup"
    state_path = backup_dir / "_polish_state.json"
    polish_state = _read_json(state_path) if state_path.is_file() else {}
    if not isinstance(polish_state, dict):
        polish_state = {}

    actions: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    affected_pages: set[int] = set()
    page_urls: dict[int, str] = {}

    with get_project_io_lock(project_id):
        if revert:
            if backup_dir.is_dir():
                for pg in manifest.get("pages") or []:
                    pg_num = int(pg.get("page") or 1)
                    if target_pages_set is not None and pg_num not in target_pages_set:
                        continue
                    for pnl in pg.get("panels") or []:
                        pid = str(pnl.get("id") or "")
                        if target_panels_set is not None and pid not in target_panels_set:
                            continue
                        bak_p = backup_dir / f"{pid}.png"
                        dst_p = resolve_project_asset(pdir, pnl.get("image_path"), [pdir / "panels" / f"{pid}.png"])
                        if bak_p.is_file() and dst_p is not None:
                            atomic_copy_file(bak_p, dst_p)
                            polish_state.pop(pid, None)
                            affected_pages.add(pg_num)
                            actions.append({"panel_id": pid, "page": pg_num, "action": "reverted"})
                if state_path.is_file() or polish_state:
                    _write_json(state_path, polish_state)
        else:
            # Resolve optional Master Style Anchor target Lab + midtone contrast IQR + ink baseline
            anchor_lab: tuple[float, float, float] | None = None
            anchor_iqr: float | None = None
            anchor_ink_p95: float | None = None
            ap_rel = str(sb.get("master_style_anchor_path") or "").strip()
            if ap_rel:
                ap_res = resolve_project_asset(pdir, ap_rel, [pdir / ap_rel])
                if ap_res is not None and ap_res.is_file():
                    anc_im = load_qa_image(ap_res)
                    if anc_im is not None:
                        afp = compute_image_style_fingerprint(anc_im)
                        anchor_lab = (afp["lab_l"], afp["lab_a"], afp["lab_b"])
                        anchor_iqr = _midtone_lab_iqr(anc_im)
                        anchor_ink_p95 = float(afp.get("ink_p95_norm", afp.get("ink_p95", 0.0)))

            # Pass 1: Collect raw source paths (preferring pristine backup if panel wasn't regenerated since last polish)
            page_records: list[tuple[int, dict[str, Any], list[dict[str, Any]]]] = []
            for pg in sorted(manifest.get("pages") or [], key=lambda x: int(x.get("page") or 0)):
                pg_num = int(pg.get("page") or 1)
                if target_pages_set is not None and pg_num not in target_pages_set:
                    continue
                entries: list[dict[str, Any]] = []
                for pnl in sorted(pg.get("panels") or [], key=lambda x: int(x.get("index_in_page") or 0)):
                    pid = str(pnl.get("id") or "")
                    if not pid:
                        continue
                    if target_panels_set is not None and pid not in target_panels_set:
                        continue
                    dst_p = resolve_project_asset(pdir, pnl.get("image_path"), [pdir / "panels" / f"{pid}.png"])
                    if dst_p is None or not dst_p.is_file():
                        skipped.append({"panel_id": pid, "page": pg_num, "reason": "missing_image"})
                        continue
                    cur_sha = _file_sha1_short(dst_p)
                    bak_p = backup_dir / f"{pid}.png"
                    prev_entry = polish_state.get(pid) if isinstance(polish_state.get(pid), dict) else {}
                    # Use clean raw backup ONLY when current file is our previous polished output!
                    if bak_p.is_file() and prev_entry.get("polished_sha") == cur_sha:
                        raw_src_p = bak_p
                    else:
                        raw_src_p = dst_p
                    raw_im = load_qa_image(raw_src_p)
                    if raw_im is None or min(raw_im.size) < 16:
                        skipped.append({"panel_id": pid, "page": pg_num, "reason": "unreadable_image"})
                        continue
                    small = raw_im.copy()
                    small.thumbnail((512, 512), Image.Resampling.LANCZOS)
                    sig = measure_panel_signal(np.asarray(small.convert("RGB")), np.asarray(small.convert("L")))
                    if sig["low_information"]:
                        skipped.append({"panel_id": pid, "page": pg_num, "reason": "low_information_blank"})
                        continue
                    mono = expects_monochrome(manifest, pnl, pg)
                    fp = compute_image_style_fingerprint(raw_im)
                    iqr = _midtone_lab_iqr(raw_im)
                    entries.append({
                        "panel_id": pid,
                        "page": pg_num,
                        "pnl": pnl,
                        "dst_path": dst_p,
                        "raw_src_path": raw_src_p,
                        "raw_im": raw_im,
                        "mono": mono,
                        "loc_key": str(pnl.get("location_id") or f"_pg_{pg_num}"),
                        "fp": fp,
                        "iqr": iqr,
                    })
                page_records.append((pg_num, pg, entries))

            # Compute per-location clean medians across selected pages so same-scene panels harmonize seamlessly
            loc_groups: dict[str, list[dict[str, Any]]] = {}
            for _pg_num, _pg, entries in page_records:
                for ent in entries:
                    if not ent["mono"]:
                        loc_groups.setdefault(ent["loc_key"], []).append(ent)

            loc_targets: dict[str, tuple[tuple[float, float, float], float, float, float]] = {}
            for loc_key, items in loc_groups.items():
                # Exclude severely washed-out outliers from setting the group's median target
                healthy = [x for x in items if x["fp"]["highlight_wash"] < 0.28] or items
                med_l = float(np.median([x["fp"]["lab_l"] for x in healthy]))
                med_a = float(np.median([x["fp"]["lab_a"] for x in healthy]))
                med_b = float(np.median([x["fp"]["lab_b"] for x in healthy]))
                med_iqr = float(np.median([x["iqr"] for x in healthy]))
                med_ink = float(np.median([float(x["fp"].get("ink_p95_norm", x["fp"].get("ink_p95", 0.0))) for x in healthy]))
                med_sat = float(np.median([float(x["fp"].get("sat_median", 0.0)) for x in healthy]))
                if anchor_lab is not None:
                    # Blend gently with Master Style Anchor ONLY when scene brightness is compatible
                    # (preserve deliberate night vs daylight mood by anchoring mainly chroma a*/b* across big ΔL cuts!)
                    dl_anchor = abs(med_l - anchor_lab[0])
                    l_w = 0.28 if dl_anchor <= 18.0 else 0.08
                    ab_w = 0.26
                    tgt_lab = (
                        med_l * (1.0 - l_w) + anchor_lab[0] * l_w,
                        med_a * (1.0 - ab_w) + anchor_lab[1] * ab_w,
                        med_b * (1.0 - ab_w) + anchor_lab[2] * ab_w,
                    )
                    tgt_iqr = med_iqr * 0.72 + (anchor_iqr or med_iqr) * 0.28
                    tgt_ink = med_ink * 0.72 + (anchor_ink_p95 or med_ink) * 0.28
                else:
                    tgt_lab = (med_l, med_a, med_b)
                    tgt_iqr = med_iqr
                    tgt_ink = med_ink
                loc_targets[loc_key] = (tgt_lab, tgt_iqr, tgt_ink, med_sat)

            # Pass 2: Backup pristine raw render & apply deterministic 3-stage polish
            for pg_num, _pg, entries in page_records:
                for ent in entries:
                    pid = ent["panel_id"]
                    dst_p: Path = ent["dst_path"]
                    bak_p = backup_dir / f"{pid}.png"
                    if backup and ent["raw_src_path"] == dst_p:
                        backup_dir.mkdir(parents=True, exist_ok=True)
                        atomic_copy_file(dst_p, bak_p)

                    tgt_lab, tgt_iqr, tgt_ink, grp_sat = loc_targets.get(ent["loc_key"], (None, None, 0.0, 0.0))  # type: ignore[assignment]
                    ent_fp = ent["fp"]
                    ent_ink = float(ent_fp.get("ink_p95_norm", ent_fp.get("ink_p95", 0.0)))
                    ent_line = float(ent_fp.get("ink_line_density", 0.0))
                    # Skip Stage 3 ink micro-contrast on panels ALREADY at or above target ink density so
                    # polish never pushes crisp/dense inked panels into `heavy_ink_outlier` drift!
                    allow_ink_boost = not (
                        ent_line >= 0.78
                        or (tgt_ink > 0.0 and ent_ink >= tgt_ink * 1.08)
                    )
                    # Gently warm desaturated sparse color panels (e.g. smoky sky crops) toward vivid scene siblings
                    panel_harm_s = eff_strength
                    if (
                        not ent["mono"]
                        and eff_strength > 0.01
                        and len(loc_groups.get(ent["loc_key"], [])) >= 2
                        and float(ent_fp.get("sat_median", 0.0)) < 0.14
                        and grp_sat >= 0.22
                    ):
                        panel_harm_s = min(0.42, max(eff_strength * 1.5, 0.34))

                    polished_im, diag = polish_single_panel_image(
                        ent["raw_im"],
                        target_lab=tgt_lab,
                        target_l_iqr=tgt_iqr,
                        harmonize_strength=panel_harm_s,
                        monochrome=ent["mono"],
                        apply_ink_microcontrast=allow_ink_boost,
                    )
                    if not ent["mono"] and not allow_ink_boost:
                        diag["stage3_ink"] = {"ink_enhanced": False, "skipped_reason": "already_crisp_ink"}
                    atomic_save_image(polished_im, dst_p, fmt="PNG")
                    if backup:
                        backup_dir.mkdir(parents=True, exist_ok=True)
                        polish_state[pid] = {
                            "polished_sha": _file_sha1_short(dst_p),
                            "strength": eff_strength,
                            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        }
                    affected_pages.add(pg_num)
                    actions.append({"panel_id": pid, "page": pg_num, "action": "polished", **diag})

            if backup and polish_state:
                backup_dir.mkdir(parents=True, exist_ok=True)
                _write_json(state_path, polish_state)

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
        "panels_processed": len(actions),
        "actions": actions,
        "skipped": skipped,
        "affected_pages": sorted(affected_pages),
        "page_urls": page_urls,
        "has_backup": backup_dir.is_dir() and any(backup_dir.glob("*.png")),
    }
