"""Async One-Click Manga Generation Orchestrator with real-time per-page SSE progress streaming."""

from __future__ import annotations

import asyncio
import io
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

import aiohttp
from PIL import Image

from .continuity_engine import audit_manifest_continuity, get_continuity_llm_directive
from .offline_planner import (
    append_offline_novel_pages,
    build_offline_comic_manifest,
    build_offline_novel_manifest,
    compile_studio_panels,
)
from .panel_ops import (
    _ensure_baseline_v1_archived,
    _sparse_manga_source,
    bind_panel_source,
    build_defect_repair_overrides,
    composite_masked_inpaint,
    crop_for_masked_inpaint,
    normalize_panel_output,
    pick_moss_panel_size,
    record_panel_render,
    run_comfyui_bg_dedetail,
    run_comfyui_generation,
    run_external_api_generation,
)
from .pro_presets import resolve_comic_redraw_loras
from .project_service import (
    DEFAULT_ANIMA_MODEL,
    DEFAULT_BG_DEDETAIL_SETTINGS,
    DEFAULT_MOSS_MODEL,
    DEFAULT_MOSS_SETTINGS,
    LEGACY_AGY_PROVIDERS,
    _read_json,
    _resolve_project_dir,
    _write_json,
    atomic_write_bytes,
    coerce_provider_id,
    compose_project_artifacts,
    get_project_config,
    load_workbench_meta,
    normalize_legacy_manifest_dict,
    resolve_project_asset,
    update_project_config,
)
from .scene_store import rebuild_scene_from_manifest
from .upload_service import resolve_source_path
from .visual_qa_agent import compare_source_structure, inspect_panel_visual_consistency
from .vram_manager import VramIdleScheduler
from .workflow_protocol import (
    CANONICAL_GATE_MAP,
    normalize_workflow_gates_config,
    should_pause_at_gate,
    update_project_workflow_gates,
)


def _slugify(title: str) -> str:
    clean = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_-]+", "_", title.strip()).strip("_")
    return (clean[:36] or "manga") + "_" + time.strftime("%m%d_%H%M")


def _reserve_project_dir(root: Path, title: str, explicit: str = "") -> Path:
    """Claim an unused directory atomically, including concurrent same-second jobs."""
    base = explicit or _slugify(title)
    if (not re.fullmatch(r"[0-9A-Za-z\u4e00-\u9fff_-]+", base)
            or re.fullmatch(r"con|prn|aux|nul|com[1-9]|lpt[1-9]", base, re.I)):
        raise ValueError("Invalid project_id")
    candidate = root / base
    for attempt in range(1000):
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            suffix = time.strftime("%Y%m%d_%H%M%S")
            candidate = root / f"{base}_{suffix}{'_' + str(attempt) if attempt else ''}"
    raise FileExistsError(f"Unable to reserve a project directory for {base}")


def _bind_render_panel(
    work_dir: Path, manifest: Any, page: Any, panel: Any, params: dict[str, Any],
    denoise_override: float | None,
) -> bytes | None:
    return bind_panel_source(
        work_dir, {"mode": manifest.mode, "style": manifest.style.model_dump(mode="json"),
                   "metadata": manifest.metadata},
        {"color_mode_override": page.color_mode_override}, panel.model_dump(mode="json"),
        params, denoise_override=denoise_override,
    )


def _resolve_scene_environment_lock(manifest: Any, pnl: Any) -> str:
    """Resolve continuous scene lighting/environment lock from panel or canonical LocationBible."""
    explicit = str(getattr(pnl, "scene_environment_lock", "") or "").strip()
    if explicit:
        return explicit
    loc_id = str(getattr(pnl, "location_id", "") or "").strip()
    if not loc_id:
        return ""
    for loc in (getattr(manifest, "locations", None) or []):
        if str(getattr(loc, "id", "") or "").strip() == loc_id:
            parts = [
                str(getattr(loc, "time_of_day", "") or "").strip(),
                str(getattr(loc, "lighting", "") or "").strip(),
            ]
            lock = ", ".join(p for p in parts if p)
            if not lock:
                lock = str(getattr(loc, "architecture_and_props", "") or "").strip()[:120]
            return lock
    return ""


def _safe_ensure_style_anchor(
    projects_dir: Path,
    project_id: str,
    *,
    prefer_low_cast: bool = True,
    refresh_if_better: bool = False,
) -> dict[str, Any]:
    """Pin or refresh the project Master Style Anchor using the shared style_lock contract."""
    from .style_lock import ensure_project_style_anchor

    try:
        return ensure_project_style_anchor(
            projects_dir,
            project_id,
            prefer_low_cast=prefer_low_cast,
            refresh_if_better=refresh_if_better,
        )
    except TypeError:
        return ensure_project_style_anchor(projects_dir, project_id)


def _safe_polish_project_panels(
    projects_dir: Path,
    project_id: str,
    *,
    pages: list[int] | None = None,
    panel_ids: list[str] | None = None,
    harmonize_strength: float | None = None,
    revert: bool = False,
    recompose: bool = False,
) -> dict[str, Any]:
    """Invoke shared zero-VRAM `commercial_polish.polish_project_panels` when installed."""
    try:
        from .commercial_polish import polish_project_panels
    except Exception:
        return {"ok": True, "panels_processed": 0, "actions": [], "skipped": []}
    try:
        return polish_project_panels(
            projects_dir,
            project_id,
            pages=pages,
            panel_ids=panel_ids,
            harmonize_strength=harmonize_strength,
            revert=revert,
            recompose=recompose,
        )
    except TypeError:
        return polish_project_panels(
            projects_dir,
            project_id,
            pages=pages,
            panel_ids=panel_ids,
            harmonize_strength=harmonize_strength,
            recompose=recompose,
        )


def _safe_evaluate_panel_candidate(
    image: Image.Image,
    *,
    pdir: Path,
    manifest: dict[str, Any],
    page: dict[str, Any],
    panel: dict[str, Any],
    anchor_signature: dict[str, float] | None = None,
    prev_panel_image: Image.Image | None = None,
) -> dict[str, Any]:
    """In-memory candidate scorer backed by shared `visual_qa_agent.evaluate_panel_candidate`."""
    from . import visual_qa_agent as vqa

    fn = getattr(vqa, "evaluate_panel_candidate", None)
    if callable(fn):
        return fn(
            image,
            pdir=pdir,
            manifest=manifest,
            page=page,
            panel=panel,
            anchor_signature=anchor_signature,
            prev_panel_image=prev_panel_image,
        )
    # Lightweight deterministic fallback before peer lands `evaluate_panel_candidate`
    mq = vqa.measure_panel_quality(image, manifest=manifest, panel=panel, page=page, pdir=pdir)
    defects = list(mq.get("defects") or [])
    p0_types = {
        "ai_baked_text_or_bubble", "corner_watermark_artifact", "blank_or_low_entropy_panel",
        "monochrome_color_bleed", "source_structure_mismatch", "clone_defect",
    }
    p0_flags = sorted({str(d.get("defect_type") or "") for d in defects if str(d.get("defect_type") or "") in p0_types})
    p1_flags = sorted({str(d.get("defect_type") or "") for d in defects if str(d.get("defect_type") or "") not in p0_types})
    score = float(mq.get("score") if mq.get("score") is not None else 100.0)
    drift_sigma = 0.0
    if anchor_signature:
        try:
            from .style_lock import compute_style_fingerprint, fingerprint_distance

            fp = compute_style_fingerprint(image)
            drift_sigma = float(fingerprint_distance(fp, anchor_signature))
        except Exception:
            drift_sigma = 0.0
    return {
        "vqa_score": score,
        "passed": bool(score >= 85.0 and not p0_flags),
        "composite_score": round(max(0.0, score - max(0.0, drift_sigma - 1.5) * 4.0), 2),
        "drift_sigma": round(drift_sigma, 3),
        "p0_flags": p0_flags,
        "p1_flags": p1_flags,
        "polish_only_sufficient": bool(not p0_flags and set(p1_flags).issubset({"highlight_washout", "style_drift"})),
        "repair_route": "full_panel_rerender" if (p0_flags or score < 90.0) else ("polish_only" if p1_flags else "none"),
        "defects": defects,
        "metrics": mq.get("metrics") or {},
    }


def _safe_diagnose_project(
    projects_dir: Path,
    project_id: str,
    *,
    target_score: float = 90.0,
) -> dict[str, Any]:
    """Full-project 0-VRAM quality & style diagnosis backed by shared `visual_qa_agent.diagnose_project_for_repair`."""
    from . import visual_qa_agent as vqa

    fn = getattr(vqa, "diagnose_project_for_repair", None)
    if callable(fn):
        return fn(projects_dir, project_id, target_score=target_score)

    # Fallback synthesis over existing deterministic project VQA + Style Lock audit
    from .style_lock import audit_project_style_coherence

    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest = _read_json(pdir / "manifest.json") or {}
    style_audit = audit_project_style_coherence(projects_dir, project_id)
    style_score = float(style_audit.get("coherence_score") if style_audit.get("coherence_score") is not None else 100.0)
    style_by_pid = {
        str(x.get("panel_id") or ""): x
        for x in (style_audit.get("panels") or [])
        if isinstance(x, dict)
    }
    anchor_sig = (style_audit.get("style_bible") or {}).get("style_signature")
    plans: list[dict[str, Any]] = []
    scores: list[float] = []
    p0_total = 0
    p1_total = 0
    for pg in (manifest.get("pages") or []):
        for pnl in (pg.get("panels") or []):
            pid = str(pnl.get("id") or "")
            img_p = resolve_project_asset(pdir, pnl.get("image_path"), [pdir / "panels" / f"{pid}.png"])
            if img_p is None or not img_p.is_file():
                continue
            im = vqa.load_qa_image(img_p)
            if im is None:
                continue
            ev = _safe_evaluate_panel_candidate(
                im, pdir=pdir, manifest=manifest, page=pg, panel=pnl, anchor_signature=anchor_sig,
            )
            st_row = style_by_pid.get(pid) or {}
            drift_s = float(st_row.get("drift_sigma") if st_row.get("drift_sigma") is not None else ev.get("drift_sigma") or 0.0)
            ev["drift_sigma"] = drift_s
            src_cmp = vqa._source_comparison(pdir, pg, pnl, im)
            if src_cmp.get("source_mismatch"):
                ev["p0_flags"] = sorted(set(ev.get("p0_flags") or []) | {"source_structure_mismatch"})
                ev["defects"] = list(ev.get("defects") or []) + [{"defect_type": "source_structure_mismatch", "severity": "high"}]
                ev["vqa_score"] = min(float(ev.get("vqa_score") or 100.0), 62.0)
                ev["repair_route"] = "full_panel_rerender"
            if drift_s >= 2.2:
                ev["p1_flags"] = sorted(set(ev.get("p1_flags") or []) | {"style_drift"})
            p0_total += len(ev.get("p0_flags") or [])
            p1_total += len(ev.get("p1_flags") or [])
            scores.append(float(ev.get("vqa_score") or 100.0))
            plans.append({
                "panel_id": pid,
                "page": int(pg.get("page") or 1),
                "vqa_score": float(ev.get("vqa_score") or 100.0),
                "drift_sigma": drift_s,
                "p0_flags": list(ev.get("p0_flags") or []),
                "p1_flags": list(ev.get("p1_flags") or []),
                "polish_only_sufficient": bool(ev.get("polish_only_sufficient")),
                "repair_route": str(ev.get("repair_route") or "none"),
                "defects": list(ev.get("defects") or []),
                "metrics": {**(ev.get("metrics") or {}), **src_cmp},
            })
    avg_vqa = round(sum(scores) / len(scores), 2) if scores else 100.0
    ready = bool(avg_vqa >= target_score and style_score >= target_score and p0_total == 0)
    return {
        "vqa_score": avg_vqa,
        "style_coherence_score": style_score,
        "ready_for_release": ready,
        "anchor_panel_id": str(style_audit.get("anchor_panel_id") or ""),
        "p0_count": p0_total,
        "p1_count": p1_total,
        "panel_plans": plans,
        "vqa_report": {"average_score": avg_vqa, "panels_audited": len(scores)},
        "style_audit": style_audit,
    }


def _candidate_rank(ev: dict[str, Any]) -> tuple[int, int, int, float, float]:
    """Deterministic zero-regression rank key (higher is strictly better)."""
    p0_n = len(ev.get("p0_flags") or [])
    p1_n = len(ev.get("p1_flags") or [])
    passed = 1 if bool(ev.get("passed")) else 0
    comp = float(ev.get("composite_score") if ev.get("composite_score") is not None else ev.get("vqa_score") or 0.0)
    drift = float(ev.get("drift_sigma") or 0.0)
    return (-p0_n, passed, -p1_n, round(comp, 3), -round(drift, 3))


def _is_strict_repair_improvement(
    base_ev: dict[str, Any],
    cand_ev: dict[str, Any],
    *,
    used_inpaint: bool = False,
    target_defects: set[str] | None = None,
    base_project_sl: float | None = None,
    cand_project_sl: float | None = None,
    base_page_jump: float | None = None,
    cand_page_jump: float | None = None,
) -> bool:
    """Enforce zero-regression strict improvement before committing any quality-gate repair candidate.

    Never commits on a score tie (`74 == 74`) or cosmetic drift jitter when defects remain unresolved.
    When `vqa >= 90` and `p0 == 0` but project `style_coherence_score < 90.0`, accepts strict
    style-coherence improvement (`cand_drift < base_drift - 0.15`, OR `cand_page_jump < base_page_jump - 0.15`,
    OR `cand_project_sl > base_project_sl + 0.5`) without regressing VQA or P0.
    """
    base_p0 = len(base_ev.get("p0_flags") or [])
    cand_p0 = len(cand_ev.get("p0_flags") or [])
    base_vqa = float(base_ev.get("vqa_score") or 0.0)
    cand_vqa = float(cand_ev.get("vqa_score") or 0.0)
    base_passed = bool(base_ev.get("passed"))
    cand_passed = bool(cand_ev.get("passed"))
    base_drift = float(base_ev.get("drift_sigma") or 0.0)
    cand_drift = float(cand_ev.get("drift_sigma") or 0.0)

    # Strict non-regression invariants
    if cand_p0 > base_p0:
        return False
    if cand_vqa < base_vqa:
        return False
    if base_passed and not cand_passed:
        return False

    def _high_defect_count(ev: dict[str, Any]) -> int:
        return sum(
            1
            for d in (ev.get("defects") or [])
            if isinstance(d, dict) and str(d.get("severity") or "").lower() == "high"
        )

    def _defect_types(ev: dict[str, Any]) -> set[str]:
        out: set[str] = set()
        for d in (ev.get("defects") or []):
            if isinstance(d, dict):
                dt = str(d.get("defect_type") or d.get("type") or "").strip().lower()
                if dt:
                    out.add(dt)
        for f in (ev.get("p0_flags") or []) + (ev.get("p1_flags") or []):
            if str(f).strip():
                out.add(str(f).strip().lower())
        return out

    if used_inpaint:
        # Localized inpaint MUST strictly raise VQA AND clear all targeted localized defects!
        if cand_vqa <= base_vqa:
            return False
        if target_defects:
            cand_types = _defect_types(cand_ev)
            if target_defects & cand_types:
                return False
        return True

    if cand_p0 < base_p0:
        return True
    if cand_vqa > base_vqa:
        return True
    base_high = _high_defect_count(base_ev)
    cand_high = _high_defect_count(cand_ev)
    if cand_vqa == base_vqa and cand_high < base_high and cand_drift < base_drift - 0.15:
        return True
    if cand_vqa == base_vqa and base_p0 == cand_p0 == 0:
        if cand_project_sl is not None and base_project_sl is not None and cand_project_sl >= base_project_sl + 0.4 - 1e-6:
            return True
        if cand_drift < base_drift - 0.15:
            return True
        if base_page_jump is not None and cand_page_jump is not None and cand_page_jump < base_page_jump - 0.15:
            return True
    return False


def _make_bbox_mask_bytes(img_size: tuple[int, int], bbox_norm: list[float], *, pad_frac: float = 0.04) -> bytes:
    """Create a white-on-black PNG inpaint mask covering `bbox_norm` expanded by `pad_frac`."""
    from PIL import ImageDraw

    w, h = img_size
    x0, y0, x1, y1 = [max(0.0, min(1.0, float(v))) for v in bbox_norm[:4]]
    x0, x1 = min(x0, x1), max(x0, x1)
    y0, y1 = min(y0, y1), max(y0, y1)
    px0 = max(0, int(round((x0 - pad_frac) * w)))
    py0 = max(0, int(round((y0 - pad_frac) * h)))
    px1 = min(w, int(round((x1 + pad_frac) * w)))
    py1 = min(h, int(round((y1 + pad_frac) * h)))
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rectangle((px0, py0, max(px0 + 4, px1), max(py0 + 4, py1)), fill=255)
    buf = io.BytesIO()
    mask.save(buf, format="PNG")
    return buf.getvalue()


def _is_faithful_sparse_redraw_panel(
    work_dir: Path,
    manifest_dict: dict[str, Any],
    pnl_dict: dict[str, Any],
    plan: dict[str, Any],
) -> bool:
    """Protect minimalist/white-space manga2manga panels whose sparse output faithfully reproduces a sparse source."""
    if str(manifest_dict.get("mode") or "") != "manga2manga":
        return False
    dtypes = {
        str(d.get("defect_type") or d.get("type") or "").strip().lower()
        for d in (plan.get("defects") or [])
        if isinstance(d, dict)
    } | {str(f).strip().lower() for f in (plan.get("p0_flags") or [])} | {
        str(f).strip().lower() for f in (plan.get("p1_flags") or [])
    }
    dtypes.discard("")
    if not dtypes:
        return False
    allowed_sparse = {
        "blank_or_low_entropy_panel",
        "highlight_washout",
        "translucency_bleed_risk",
        "foreground_translucency_bleed",
    }
    if float(plan.get("drift_sigma") or 0.0) < 1.5:
        allowed_sparse.add("style_drift")
    if not dtypes.issubset(allowed_sparse):
        return False
    src_raw = pnl_dict.get("redraw_source_path") or pnl_dict.get("source_panel_path")
    src_path = resolve_project_asset(work_dir, src_raw, [work_dir / "source_crops" / f"{pnl_dict.get('id')}.png"])
    if src_path is None or not src_path.is_file() or not _sparse_manga_source(str(src_path)):
        return False
    metrics = plan.get("metrics") if isinstance(plan.get("metrics"), dict) else {}
    src_corr = metrics.get("source_corr")
    if src_corr is None:
        pid = str(pnl_dict.get("id") or "")
        ren_path = resolve_project_asset(work_dir, pnl_dict.get("image_path"), [work_dir / "panels" / f"{pid}.png"])
        if ren_path is not None and ren_path.is_file():
            try:
                with Image.open(src_path) as sim, Image.open(ren_path) as rim:
                    src_corr = compare_source_structure(sim.convert("RGB"), rim.convert("RGB"), pnl_dict).get("source_corr")
            except Exception:
                src_corr = None
    return src_corr is not None and float(src_corr) >= 0.85


class WorkbenchJobManager:
    """Tracks one-click manga generation jobs and streams live per-page progress over SSE."""

    def __init__(self, projects_dir: Path, comfy_url: str) -> None:
        self.projects_dir = projects_dir
        self.comfy_url = comfy_url
        self.jobs: dict[str, dict[str, Any]] = {}
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._subscribers: dict[str, list[asyncio.Queue[dict[str, Any]]]] = {}
        self.vram_scheduler = VramIdleScheduler()

    async def _render_comfy_panel(
        self, job_id: str, session: aiohttp.ClientSession, base: str, params: dict[str, Any],
        source: bytes | None, layout: str, on_progress: Any,
    ) -> tuple[bytes, int]:
        """Choose a version in memory before writing the panel, seed or version history."""
        pid = params["panel_id"]
        moss = str(params.get("architecture") or "").lower() == "moss_image"

        async def generate(options: dict[str, Any]) -> tuple[bytes, int]:
            png, seed = await run_comfyui_generation(
                session, base, options, source_image_bytes=source, on_progress=on_progress,
            )
            if moss and options.get("bg_dedetail_enabled") and options.get("mode") != "inpaint":
                try:
                    png, meta = await run_comfyui_bg_dedetail(session, base, png, options)
                    if meta.get("skipped"):
                        self._log(job_id, f"{pid} 背景降细节已跳过：{meta.get('message') or meta.get('skip_reason')}")
                    else:
                        self._log(job_id, f"{pid} 仅背景降细节完成（前景保护 {float(meta.get('fg_ratio') or 0):.1%}，耗时 {meta.get('elapsed_s', 0)}s）")
                except Exception as exc:
                    self._log(job_id, f"警告：{pid} 背景降细节失败（保留 Pass 1 原图）：{exc}")
            return png, seed

        original = await generate(params)
        rm_id = str(params.get("redraw_mode_id") or "").lower().strip()
        rm_val = str(params.get("redraw_mode") or "").lower().strip()
        is_commercial_sketch_redraw = (
            not bool(params.get("monochrome"))
            and (rm_id == "webcomic_to_anime_color" or rm_val in ("remaster", "artist_style"))
        )
        if not (moss and source and params.get("_moss_source_edit") and layout != "recompose"):
            return original

        def _mean_chroma(png: bytes) -> float:
            import numpy as np
            with Image.open(io.BytesIO(png)) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.float32)
            return float(np.mean(arr.max(axis=2) - arr.min(axis=2)))

        def measure(png: bytes) -> dict[str, Any]:
            output = normalize_panel_output(png, params["monochrome"])
            with Image.open(io.BytesIO(source)) as src, Image.open(io.BytesIO(output)) as image:
                return compare_source_structure(src, image, {"redraw_layout_mode": layout})

        try:
            first = measure(original[0])
            corr_threshold = 0.35 if is_commercial_sketch_redraw else 0.45
            if (first.get("source_status") != "compared" or not first.get("source_mismatch")
                    or first["source_corr"] >= corr_threshold or self.jobs[job_id].get("cancel_requested")):
                return original
            score = first["source_corr"]
            orig_chroma = _mean_chroma(original[0])
            retry_denoise = 0.80 if is_commercial_sketch_redraw else 0.72
            self._log(job_id, f"{pid} source_structure_mismatch，source_corr={score:.4f}，尝试一次 VAEEncode 重绘（denoise={retry_denoise:.2f}）")
            retry = {**params, "seed": original[1], "denoise": retry_denoise, "_moss_structure_retry": True}
            candidate = await generate(retry)
            new_score = measure(candidate[0])["source_corr"]
            cand_chroma = _mean_chroma(candidate[0])
            major_structure_rescue = (score < 0.25 and new_score >= 0.50)
            chroma_floor = 4.5 if major_structure_rescue else 12.0
            grayscale_collapse = (not bool(params.get("monochrome"))) and cand_chroma < chroma_floor and orig_chroma >= 14.0
            verbatim_copy = (not major_structure_rescue) and new_score > 0.975 and orig_chroma >= 14.0 and cand_chroma < orig_chroma * 0.5
            improved = (new_score > score) and not grayscale_collapse and not verbatim_copy
            self._log(
                job_id,
                f"{pid} source_corr {score:.4f} → {new_score:.4f} (chroma {orig_chroma:.1f}→{cand_chroma:.1f})，保留{'重试版' if improved else '首版'}",
            )
            if improved:
                params["denoise"] = retry["denoise"]
                return candidate
        except Exception as exc:
            self._log(job_id, f"{pid} 源图对比或重试失败，保留首版：{exc}")
        return original

    def shutdown(self) -> None:
        self.vram_scheduler.cancel()

    def _track_task(self, job_id: str, task: asyncio.Task[Any]) -> None:
        self._tasks[job_id] = task

        def finished(_task: asyncio.Task[Any]) -> None:
            self._tasks.pop(job_id, None)
            # Keep recent job snapshots for reconnects. Never evict an active job or SSE stream.
            ended = [key for key, job in self.jobs.items()
                     if job["status"] != "running" and key not in self._tasks]
            for key in ended[:-100]:
                if not self._subscribers.get(key):
                    self.jobs.pop(key, None)

        task.add_done_callback(finished)

    def _has_active_comfy_jobs(self) -> bool:
        return any(
            j.get("status") == "running" and j.get("provider") == "comfyui" and j.get("mode") != "animatic_mp4"
            for j in self.jobs.values()
        )

    def _schedule_vram_release_if_idle(self, session: aiohttp.ClientSession, comfy_url: str) -> None:
        if not self._has_active_comfy_jobs():
            self.vram_scheduler.schedule_after_comfy_job(
                comfy_url or self.comfy_url,
                has_active_comfy_jobs=self._has_active_comfy_jobs,
                session_getter=lambda: session if not session.closed else None,
            )

    def subscribe(self, job_id: str) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        self._subscribers.setdefault(job_id, []).append(q)
        return q

    def unsubscribe(self, job_id: str, q: asyncio.Queue[dict[str, Any]]) -> None:
        subs = self._subscribers.get(job_id)
        if subs and q in subs:
            subs.remove(q)
            if not subs:
                self._subscribers.pop(job_id, None)

    def _emit(self, job_id: str, event_type: str, data: dict[str, Any]) -> None:
        job = self.jobs.get(job_id)
        if not job:
            return
        evt = {
            "event": event_type,
            "job_id": job_id,
            "timestamp": time.strftime("%H:%M:%S"),
            "data": data,
        }
        job["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        job["events"].append(evt)
        if len(job["events"]) > 150:
            job["events"] = job["events"][-150:]
        for q in list(self._subscribers.get(job_id, [])):
            try:
                q.put_nowait(evt)
            except asyncio.QueueFull:
                pass

    def _log(self, job_id: str, msg: str) -> None:
        job = self.jobs.get(job_id)
        if not job:
            return
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        job["logs"].append(line)
        if len(job["logs"]) > 200:
            job["logs"] = job["logs"][-200:]
        self._emit(job_id, "log", {"message": line})

    def _pause_job_at_gate(
        self,
        job_id: str,
        work_dir: Path,
        manifest: Any,
        gate_id: str,
    ) -> None:
        """Persist manifest + awaiting_gate and cleanly pause a job at a Human-in-the-Loop confirmation gate."""
        job = self.jobs[job_id]
        (work_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        gate_state = update_project_workflow_gates(
            self.projects_dir,
            job["project_id"],
            {"awaiting_gate": gate_id},
        )
        gate_info = CANONICAL_GATE_MAP.get(gate_id) or {}
        gate_title = str(gate_info.get("title") or gate_id)
        job["status"] = "paused"
        job["phase"] = "awaiting_confirmation"
        job["stage"] = "awaiting_confirmation"
        job["awaiting_gate"] = gate_id
        job["workflow_gates"] = gate_state
        job["stage_label"] = f"已暂停等待确认：{gate_title}"
        self._log(job_id, f"已在确认闸口暂停：{gate_title} ({gate_id})，等待用户确认后继续。")
        self._emit(
            job_id,
            "workflow_gate_paused",
            {
                "job_id": job_id,
                "project_id": job["project_id"],
                "gate_id": gate_id,
                "gate_title": gate_title,
                "stage": gate_info.get("stage", ""),
                "action_surface": gate_info.get("action_surface", "canvas"),
                "pending_gates": gate_state.get("pending_gates") or [],
                "next_gate": gate_state.get("next_gate"),
                "awaiting_gate": gate_id,
                "stage_label": job["stage_label"],
                "overall_pct": job["overall_pct"],
            },
        )

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        return self.jobs.get(job_id)

    def list_jobs(self) -> list[dict[str, Any]]:
        return sorted(self.jobs.values(), key=lambda j: j.get("created_at", ""), reverse=True)

    def cancel_job(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if not job or job.get("status") != "running":
            return False
        job["cancel_requested"] = True
        task = self._tasks.get(job_id)
        if task and not task.done():
            task.cancel()
        job["status"] = "cancelled"
        self._emit(job_id, "job_cancelled", {"status": "cancelled"})
        return True

    def start_job(self, session: aiohttp.ClientSession, payload: dict[str, Any]) -> dict[str, Any]:
        mode = str(payload.get("mode") or "novel2manga")
        mode = {"novel_to_manga": "novel2manga", "comic_to_manga": "manga2manga"}.get(mode, mode)
        if mode not in ("novel2manga", "manga2manga"):
            raise ValueError("mode must be 'novel2manga' or 'manga2manga'")

        resolved_style_tpl: dict[str, Any] | None = None
        if str(payload.get("style_template_id") or "").strip():
            from .style_template_library import hydrate_payload_with_style_template

            payload, resolved_style_tpl = hydrate_payload_with_style_template(payload)

        title = str(payload.get("title") or ("小说漫改" if mode == "novel2manga" else "漫画重绘")).strip()
        job_id = uuid.uuid4().hex[:10]
        raw_provider = str(payload.get("provider") or "comfyui").strip().lower()
        if raw_provider in LEGACY_AGY_PROVIDERS:
            raise ValueError("不支持 provider='agy_image_generator'，工作台仅支持 'comfyui' 与 'external_api' 生图。")
        provider = "external_api" if raw_provider in ("external_api", "nano_banana", "openai", "openai_compat") else "comfyui"
        architecture = str(payload.get("architecture") or ("anima" if provider == "comfyui" else provider))
        default_model = (
            DEFAULT_MOSS_MODEL
            if (provider == "comfyui" and architecture == "moss_image")
            else (DEFAULT_ANIMA_MODEL if provider == "comfyui" else "gemini-3.1-flash-image")
        )

        work_dir = _reserve_project_dir(self.projects_dir, title, str(payload.get("project_id") or ""))
        project_id = work_dir.name
        job: dict[str, Any] = {
            "id": job_id,
            "project_id": project_id,
            "title": title,
            "mode": mode,
            "provider": provider,
            "architecture": architecture,
            "model": str(payload.get("model") or default_model),
            "style": str(payload.get("style") or "monochrome_seinen"),
            "style_template_id": resolved_style_tpl["id"] if resolved_style_tpl else "",
            "style_template_name": resolved_style_tpl["name"] if resolved_style_tpl else "",
            "status": "running",  # running | paused | done | failed | cancelled
            "phase": "initializing",
            "stage": "initializing",
            "awaiting_gate": None,
            "stage_label": "正在初始化工作流…",
            "overall_pct": 2,
            "work_dir": str(work_dir),
            "desu_zip": None,
            "pdf_url": None,
            "pages": [],
            "logs": [],
            "events": [],
            "error": None,
            "cancel_requested": False,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self.jobs[job_id] = job
        self._emit(job_id, "job_started", {"job_id": job_id, "project_id": project_id, "title": title, "mode": mode})
        self._track_task(job_id, asyncio.create_task(self._run_pipeline(job_id, session, payload, work_dir)))
        return job

    def _init_pages_snapshot(self, job_id: str, manifest: Any) -> None:
        job = self.jobs[job_id]
        pid = job["project_id"]
        pages_snap = []
        for pg in sorted(manifest.pages, key=lambda x: x.page):
            ordered_panels = sorted(pg.panels, key=lambda x: x.index_in_page)
            panels_snap = [
                {
                    "id": pnl.id,
                    "index_in_page": pnl.index_in_page,
                    "role": pnl.role.value,
                    "status": "done" if (pnl.image_path and Path(pnl.image_path).is_file()) else "pending",
                    "step": 0,
                    "max_steps": 0,
                    "pct": 100 if (pnl.image_path and Path(pnl.image_path).is_file()) else 0,
                    "image_url": "",
                }
                for pnl in ordered_panels
            ]
            done_n = sum(1 for x in panels_snap if x["status"] == "done")
            pages_snap.append(
                {
                    "page": pg.page,
                    "summary": pg.summary,
                    "status": "done" if done_n == len(panels_snap) and panels_snap else "pending",
                    "total_panels": len(panels_snap),
                    "completed_panels": done_n,
                    "progress_pct": int(round(100 * done_n / max(1, len(panels_snap)))),
                    "preview_url": f"/api/workbench/projects/{pid}/pages/{pg.page}/preview?t={int(time.time() * 1000)}",
                    "panels": panels_snap,
                }
            )
        job["pages"] = pages_snap
        self._emit(job_id, "manifest_ready", {"pages": pages_snap, "project_id": pid, "title": job["title"]})

    def _recalc_overall(self, job: dict[str, Any], base_pct: int = 20, span_pct: int = 72) -> None:
        total = sum(p["total_panels"] for p in job["pages"])
        if total <= 0:
            return
        acc = 0.0
        for p in job["pages"]:
            p_acc = 0.0
            for pnl in p["panels"]:
                p_acc += 100.0 if pnl["status"] == "done" else float(pnl.get("pct") or 0)
            p["completed_panels"] = sum(1 for pnl in p["panels"] if pnl["status"] == "done")
            p["progress_pct"] = int(round(p_acc / max(1, len(p["panels"]))))
            if p["completed_panels"] == p["total_panels"] and p["total_panels"] > 0:
                p["status"] = "done"
            elif any(pnl["status"] in ("drawing", "done") for pnl in p["panels"]):
                p["status"] = "drawing"
            acc += p_acc
        job["overall_pct"] = min(98, base_pct + int(round((acc / (total * 100.0)) * span_pct)))

    def _extract_style_overrides(self, payload: dict[str, Any]) -> dict[str, Any]:
        style_overrides: dict[str, Any] = {}
        if isinstance(payload.get("style_overrides"), dict):
            for k, v in payload["style_overrides"].items():
                if v is not None:
                    style_overrides[k] = v
        if payload.get("color_mode"):
            style_overrides["color_mode"] = payload["color_mode"]
        if payload.get("reading_direction"):
            style_overrides["reading_direction"] = payload["reading_direction"]
        if payload.get("text_orientation"):
            style_overrides["text_orientation"] = payload["text_orientation"]
        if payload.get("extra_positive"):
            style_overrides["extra_positive"] = payload["extra_positive"]
        if payload.get("extra_negative"):
            style_overrides["extra_negative"] = payload["extra_negative"]
        if "enable_pop_out" in payload and payload["enable_pop_out"] is not None:
            style_overrides["enable_pop_out"] = bool(payload["enable_pop_out"])
        if "bg_focus_strength" in payload and payload["bg_focus_strength"] is not None:
            style_overrides["bg_focus_strength"] = max(0.0, min(1.0, float(payload["bg_focus_strength"])))
        if isinstance(payload.get("loras"), list) and payload["loras"]:
            style_overrides["loras"] = [
                {"name": l["name"], "strength": float(l.get("strength", 0.7))}
                for l in payload["loras"]
                if isinstance(l, dict) and l.get("name") and l.get("enabled", True) is not False
            ]
        if isinstance(payload.get("style_reference_paths"), list) and payload["style_reference_paths"]:
            style_overrides["style_reference_paths"] = [
                str(resolve_source_path(str(p), self.projects_dir))
                for p in payload["style_reference_paths"]
            ]
        return style_overrides

    async def _plan_manifest(self, job_id: str, payload: dict[str, Any], work_dir: Path) -> Any:
        job = self.jobs[job_id]
        mode = job["mode"]
        style_preset = str(payload.get("style") or "monochrome_seinen")
        style_overrides = self._extract_style_overrides(payload)

        planner_mode = str(payload.get("planner_mode") or "auto").lower()
        use_llm = planner_mode == "llm"
        llm_cfg_dict = payload.get("llm_config") if isinstance(payload.get("llm_config"), dict) else None
        if planner_mode == "auto" and llm_cfg_dict and (llm_cfg_dict.get("api_key") or llm_cfg_dict.get("base_url")):
            use_llm = True

        if use_llm and llm_cfg_dict:
            try:
                from mangaflow.core.config import AuthConfig, LLMConfig, MangaFlowConfig
                from mangaflow.core.styles import build_style_spec
                from mangaflow.pipeline.runner import MangaPipelineRunner

                self._log(job_id, f"使用 LLM 导演规划分镜 ({llm_cfg_dict.get('provider')}/{llm_cfg_dict.get('text_model')})…")
                cfg = MangaFlowConfig()
                cfg.llm = LLMConfig(
                    provider=llm_cfg_dict.get("provider", "openai_compat"),
                    base_url=llm_cfg_dict.get("base_url", "http://127.0.0.1:11434/v1"),
                    text_model=llm_cfg_dict.get("text_model", "qwen2.5:14b"),
                    vision_model=llm_cfg_dict.get("vision_model", llm_cfg_dict.get("text_model", "qwen2.5vl:7b")),
                    auth=AuthConfig(
                        mode="api_key" if llm_cfg_dict.get("api_key") else "none",
                        api_key=str(llm_cfg_dict.get("api_key") or ""),
                    ),
                )
                style = build_style_spec(style_preset, style_overrides)
                runner = MangaPipelineRunner(cfg, work_dir)
                if mode == "novel2manga":
                    story_text = self._resolve_story_text(payload)
                    planned = await runner.run_novel2manga(
                        story_text=f"{story_text}\n\n{get_continuity_llm_directive()}",
                        title=job["title"],
                        style=style,
                        target_pages=int(payload.get("pages") or 3),
                        include_cover=bool(payload.get("cover")),
                        cover_full_color=bool(payload.get("cover_full_color")),
                        language=str(payload.get("language") or "zh"),
                        plan_only=True,
                        run_qa=False,
                    )
                    planned.project_id = job["project_id"]
                    compile_studio_panels(planned, planned.pages)
                    return planned
                src_paths = self._resolve_comic_paths(payload)
                from .pro_presets import get_comic_redraw_mode

                cur_rm = get_comic_redraw_mode(str(payload.get("redraw_mode") or ""))
                eff_rm = str(cur_rm["legacy_redraw_mode"]) if cur_rm else str(payload.get("redraw_mode") or "auto")
                p_start = int(payload["page_start"]) if payload.get("page_start") is not None else None
                p_end = int(payload["page_end"]) if payload.get("page_end") is not None else None
                eff_max_p = (
                    max(1, p_end - (p_start or 1) + 1)
                    if (p_start is not None and p_end is not None and p_end >= p_start)
                    else int(payload.get("pages") or 3)
                )
                from mangaflow.core.models import RedrawMode
                from .panel_ops import clean_redraw_source

                layout = str(payload.get("redraw_layout_mode") or "preserve")
                group_size = max(1, min(5, int(payload.get("panels_per_page") or 4)))
                if layout != "preserve" and p_end is None:
                    eff_max_p *= group_size
                page_range = str(payload.get("page_range") or "").strip() or None
                if not page_range and (p_start or p_end):
                    page_range = f"{p_start or 1}-{p_end or (p_start or 1) + eff_max_p - 1}"
                if cur_rm and cur_rm.get("color_mode") and cur_rm["id"] != "style_transfer_2d":
                    style = build_style_spec(style_preset, {**style_overrides, "color_mode": cur_rm["color_mode"]})
                planned = await runner.run_manga2manga(
                    source_pages=src_paths, title=job["title"], target_style=style,
                    redraw_mode=RedrawMode(eff_rm), layout_mode=layout,
                    source_reading_direction=style.reading_direction, panels_per_page=group_size,
                    max_pages=eff_max_p, page_range=page_range,
                    target_language=str(payload.get("language") or "zh"),
                    plan_only=True, run_qa=False,
                )
                planned.project_id = job["project_id"]
                bindings = {}
                eff_rm_id = str(cur_rm.get("id") if cur_rm else (payload.get("redraw_mode") or eff_rm))
                for page in planned.pages:
                    for panel in page.panels:
                        if not panel.redraw_source_path:
                            raise ValueError(f"Missing source crop for {panel.id}")
                        crop = Path(panel.redraw_source_path)
                        clean = crop.with_stem(crop.stem + "_clean")
                        clean.write_bytes(clean_redraw_source(crop, redraw_mode=eff_rm_id))
                        panel.redraw_source_path = str(clean)
                        bindings[panel.id] = {"raw_panel_path": str(crop), "source_panel_path": str(clean)}
                planned.metadata.update(
                    source_panels=bindings,
                    redraw_mode=payload.get("redraw_mode", eff_rm),
                    redraw_mode_id=(cur_rm.get("id") if cur_rm else str(payload.get("redraw_mode") or "")),
                )
                compile_studio_panels(planned, planned.pages)
                return planned
            except Exception as exc:
                self._log(job_id, f"LLM 规划不可用 ({exc})，自动切换离线快速分镜引擎…")

        self._log(job_id, "使用本地离线分镜规划引擎生成角色设定、多边形分格与双语提示词…")
        if mode == "novel2manga":
            story_text = self._resolve_story_text(payload)
            return build_offline_novel_manifest(
                project_id=job["project_id"],
                title=job["title"],
                story_text=story_text,
                style_preset=style_preset,
                style_overrides=style_overrides,
                pages_count=int(payload.get("pages") or 3),
                include_cover=bool(payload.get("cover")),
                cover_full_color=bool(payload.get("cover_full_color")),
                pacing_mode=str(payload.get("pacing_mode") or "balanced"),
                language=str(payload.get("language") or "zh"),
                work_dir=work_dir,
            )
        src_paths = self._resolve_comic_paths(payload)
        p_start = int(payload["page_start"]) if payload.get("page_start") is not None else None
        p_end = int(payload["page_end"]) if payload.get("page_end") is not None else None
        fidelity_val = float(payload["fidelity"]) if payload.get("fidelity") is not None else None
        return await asyncio.to_thread(
            build_offline_comic_manifest,
            project_id=job["project_id"],
            title=job["title"],
            source_inputs=src_paths,
            style_preset=style_preset,
            style_overrides=style_overrides,
            redraw_mode=str(payload.get("redraw_mode") or "auto"),
            redraw_layout_mode=str(payload.get("redraw_layout_mode") or "preserve"),
            max_pages=int(payload.get("pages") or 3),
            panels_per_page=int(payload.get("panels_per_page") or 4),
            page_start=p_start,
            page_end=p_end,
            page_range=str(payload.get("page_range") or "").strip() or None,
            fidelity=fidelity_val,
            language=str(payload.get("language") or "zh"),
            work_dir=work_dir,
        )

    def _resolve_story_text(self, payload: dict[str, Any]) -> str:
        story = str(payload.get("story") or "").strip()
        source_path = str(payload.get("source_path") or "").strip()
        if source_path:
            p = resolve_source_path(source_path, self.projects_dir)
            try:
                from mangaflow.core.novel_loader import select_novel_excerpt

                chapter = payload.get("chapter")
                chapter_range = payload.get("chapter_range")
                max_chars = int(payload.get("max_chars") or 6000)
                story, _meta = select_novel_excerpt(
                    p,
                    chapter=int(chapter) if chapter else None,
                    chapter_range=str(chapter_range) if chapter_range else None,
                    max_chars=max_chars,
                )
            except Exception:
                story = p.read_text(encoding="utf-8", errors="replace")[:6000]
        if not story:
            raise ValueError("请上传参考小说文件或输入故事文本")
        return story

    def _resolve_comic_paths(self, payload: dict[str, Any]) -> list[Path]:
        raw_inputs = payload.get("inputs") or []
        if not raw_inputs and payload.get("source_path"):
            raw_inputs = [payload["source_path"]]
        resolved = [resolve_source_path(str(x), self.projects_dir) for x in raw_inputs if str(x).strip()]
        if not resolved:
            raise ValueError("请上传参考漫画文件（PDF/MOBI/CBZ/EPUB/图片）")
        return resolved

    async def _run_pipeline(
        self,
        job_id: str,
        session: aiohttp.ClientSession,
        payload: dict[str, Any],
        work_dir: Path,
    ) -> None:
        job = self.jobs[job_id]
        try:
            job["stage"] = "planning"
            job["stage_label"] = "正在解析参考源并规划分镜…"
            job["overall_pct"] = 8
            self._emit(job_id, "stage_change", {"stage": job["stage"], "label": job["stage_label"], "overall_pct": job["overall_pct"]})

            manifest = await self._plan_manifest(job_id, payload, work_dir)
            style_overrides = self._extract_style_overrides(payload)

            provider = job["provider"]
            architecture = str(payload.get("architecture") or ("anima" if provider == "comfyui" else provider))
            is_moss = architecture == "moss_image"
            redraw_mode_id = str(
                (manifest.metadata or {}).get("redraw_mode_id")
                or (manifest.metadata or {}).get("redraw_mode")
                or payload.get("redraw_mode")
                or ""
            ).strip()
            init_loras = list(payload.get("loras") or [])
            if not init_loras and job["mode"] == "manga2manga" and is_moss:
                init_loras = resolve_comic_redraw_loras(redraw_mode_id, architecture=architecture)
            auto_visual_qa = bool(payload.get("auto_visual_qa", True))
            auto_quality_gate = bool(payload.get("auto_quality_gate", True))
            max_repair_retries = max(
                0,
                min(4, int(payload["max_repair_retries"] if payload.get("max_repair_retries") is not None else 2)),
            )
            gen_defaults = {
                "provider": provider,
                "model": str(
                    payload.get("model")
                    or (
                        DEFAULT_MOSS_MODEL
                        if (provider == "comfyui" and is_moss)
                        else (DEFAULT_ANIMA_MODEL if provider == "comfyui" else "gemini-3.1-flash-image")
                    )
                ),
                "architecture": architecture,
                "clip_name": str(payload.get("clip_name") or ("qwen3.5_9b_int8_convrot.safetensors" if is_moss else "qwen_3_06b_base.safetensors")),
                "clip_device": str(payload.get("clip_device") or "default"),
                "vae_name": str(payload.get("vae_name") or ("flux2-vae.safetensors" if is_moss else "qwen_image_vae.safetensors")),
                "vae_tiled": bool(payload.get("vae_tiled", False)),
                "loras": init_loras,
                "steps": int(payload.get("steps") or (36 if is_moss else 28)),
                "cfg": float(payload.get("cfg") or (3.0 if is_moss else 4.5)),
                "sampler_name": str(payload.get("sampler_name") or ("euler" if is_moss else "er_sde")),
                "scheduler": str(payload.get("scheduler") or "simple"),
                "denoise": float(payload.get("denoise") if payload.get("denoise") is not None else 0.65),
                "flow_shift": float(payload["flow_shift"]) if payload.get("flow_shift") is not None else (DEFAULT_MOSS_SETTINGS["flow_shift"] if is_moss else None),
                "moss_use_json_layout": bool(payload.get("moss_use_json_layout", DEFAULT_MOSS_SETTINGS["moss_use_json_layout"])),
                "moss_depth_control_lora": str(payload.get("moss_depth_control_lora") or ""),
                "anima_lllite_model": str(payload.get("anima_lllite_model") or ""),
                "moss_skip_neg_layer": payload.get("moss_skip_neg_layer", DEFAULT_MOSS_SETTINGS["moss_skip_neg_layer"]),
                "moss_kv_cache": bool(payload.get("moss_kv_cache", DEFAULT_MOSS_SETTINGS["moss_kv_cache"])),
                "moss_charref_lora": str(payload.get("moss_charref_lora") if payload.get("moss_charref_lora") is not None else DEFAULT_MOSS_SETTINGS["moss_charref_lora"]),
                "moss_charref_strength": float(payload.get("moss_charref_strength") if payload.get("moss_charref_strength") is not None else DEFAULT_MOSS_SETTINGS["moss_charref_strength"]),
                "moss_image_strength": float(payload.get("moss_image_strength") if payload.get("moss_image_strength") is not None else DEFAULT_MOSS_SETTINGS["moss_image_strength"]),
                "moss_charref_crop_single_view": bool(payload.get("moss_charref_crop_single_view", DEFAULT_MOSS_SETTINGS["moss_charref_crop_single_view"])),
                "moss_edit_node_mode": str(payload.get("moss_edit_node_mode") or DEFAULT_MOSS_SETTINGS["moss_edit_node_mode"]),
                "moss_edit_format": str(payload.get("moss_edit_format") or DEFAULT_MOSS_SETTINGS["moss_edit_format"]),
                **{
                    k: (payload.get(k) if payload.get(k) is not None else v)
                    for k, v in DEFAULT_BG_DEDETAIL_SETTINGS.items()
                },
                "api_type": str(payload.get("api_type") or "nano_banana"),
                "api_key": str(payload.get("api_key") or ""),
                "base_url": str(payload.get("base_url") or ""),
                "protocol": str(payload.get("protocol") or "interactions"),
                "image_size": str(payload.get("image_size") or "2K"),
                "style_overrides": style_overrides,
                "auto_visual_qa": auto_visual_qa,
                "auto_quality_gate": auto_quality_gate,
                "max_repair_retries": max_repair_retries,
            }
            qa_scores_run: list[dict[str, Any]] = []
            src_path_str = str(payload.get("source_path") or "").strip()
            init_cursor = len(manifest.source_story or "") if not src_path_str else min(len(manifest.source_story or ""), int(payload.get("max_chars") or 3000))
            init_wb_meta: dict[str, Any] = {
                "defaults": gen_defaults,
                "style_bible": {
                    "enable_style_anchor_ref": True,
                    "style_anchor_size": 512,
                    "enable_scene_chain_ref": True,
                    "scene_chain_size": 384,
                    "strict_style_lock": True,
                    "is_anime_like": bool(getattr(manifest.style, "is_anime_like", True)),
                    "active_style_template_id": str(job.get("style_template_id") or getattr(manifest.style, "style_template_id", "") or ""),
                    "style_template_name": str(job.get("style_template_name") or ""),
                    "locked_loras": list(init_loras),
                },
                "script": {
                    "source_path": src_path_str,
                    "cursor_char_offset": init_cursor,
                    "cursor_chapter": payload.get("chapter"),
                },
                "panels": {},
            }
            if job.get("style_template_id"):
                init_wb_meta["active_style_template_id"] = job["style_template_id"]
                init_wb_meta["style_template_name"] = job.get("style_template_name") or ""
                manifest.metadata["active_style_template_id"] = job["style_template_id"]
                manifest.metadata["style_template_name"] = job.get("style_template_name") or ""
            if isinstance(payload.get("lettering_fonts"), dict) and payload["lettering_fonts"]:
                init_wb_meta["lettering_fonts"] = {
                    **payload["lettering_fonts"],
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
            if isinstance(payload.get("workflow_gates"), dict):
                init_wb_meta["workflow_gates"] = normalize_workflow_gates_config(
                    payload["workflow_gates"],
                    mode=job["mode"],
                    pages=len(manifest.pages) or int(payload.get("pages") or 4),
                    default_auto_approve=True,
                )
            _write_json(work_dir / "workbench_meta.json", init_wb_meta)

            manifest.metadata["active_image_provider"] = provider
            manifest.metadata["active_image_model"] = gen_defaults["model"]
            manifest.metadata["active_comfy_architecture"] = architecture
            (work_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

            self._init_pages_snapshot(job_id, manifest)
            self._log(job_id, f"分镜规划完成：共 {len(manifest.pages)} 页 / {len(manifest.all_panels())} 格")
            cont_rep = audit_manifest_continuity(manifest)
            if not cont_rep.get("ok"):
                self._log(job_id, f"剧情连贯性预检提示：{cont_rep.get('summary')}")
                for ci in (cont_rep.get("issues") or [])[:4]:
                    self._log(job_id, f"  · [{ci.get('panel_id')}] {ci.get('title')}：{ci.get('suggestion')}")

            for pre_gate in ("gate_3_bible", "gate_4_references", "gate_5_storyboard"):
                do_pause, _gstate = should_pause_at_gate(work_dir, pre_gate)
                if do_pause:
                    self._pause_job_at_gate(job_id, work_dir, manifest, pre_gate)
                    return

            panels_dir = work_dir / "panels"
            panels_dir.mkdir(parents=True, exist_ok=True)

            job["stage"] = "drawing"
            job["stage_label"] = f"正在使用 {provider} ({architecture}) 逐页绘制漫画…"
            job["overall_pct"] = 20
            self._emit(job_id, "stage_change", {"stage": "drawing", "label": job["stage_label"], "overall_pct": 20})

            for pg_idx, pg in enumerate(sorted(manifest.pages, key=lambda x: x.page)):
                page_snap = job["pages"][pg_idx]
                page_snap["status"] = "drawing"
                self._emit(job_id, "page_progress", {"page": page_snap, "overall_pct": job["overall_pct"]})

                ordered_panels = sorted(pg.panels, key=lambda x: x.index_in_page)
                for pnl_idx, pnl in enumerate(ordered_panels):
                    if job["cancel_requested"]:
                        return
                    pnl_snap = page_snap["panels"][pnl_idx]
                    pnl_snap["status"] = "drawing"
                    pnl_snap["pct"] = 5
                    job["stage_label"] = f"正在绘制第 {pg.page} 页 · 第 {pnl.index_in_page}/{len(pg.panels)} 格 ({pnl.id})"
                    self._emit(
                        job_id,
                        "panel_progress",
                        {"page": pg.page, "panel": pnl_snap, "stage_label": job["stage_label"], "overall_pct": job["overall_pct"]},
                    )

                    from .style_lock import load_project_style_bible

                    sb_live = load_project_style_bible(work_dir, manifest.model_dump(mode="json") if hasattr(manifest, "model_dump") else None)
                    panel_refs = self._collect_panel_references(work_dir, manifest, pnl, style_bible=sb_live)
                    char_map_job = {c.id: c for c in (manifest.characters or [])}
                    panel_chars_meta = [
                        {
                            "id": cid,
                            "name": char_map_job[cid].name,
                            "gender_tag": char_map_job[cid].gender_tag,
                            "role_summary": char_map_job[cid].role_summary,
                            "age_appearance": char_map_job[cid].age_appearance,
                            "slots": char_map_job[cid].slots.model_dump(mode="json") if hasattr(char_map_job[cid].slots, "model_dump") else {},
                        }
                        for cid in (getattr(pnl, "character_ids", None) or [])
                        if cid in char_map_job
                    ]
                    gw, gh = int(pnl.gen_size[0]), int(pnl.gen_size[1])
                    if architecture == "moss_image" and pnl.rect and len(pnl.rect) >= 4 and pnl.rect[2] > 0 and pnl.rect[3] > 0:
                        rect_ar = float(pnl.rect[2]) / float(pnl.rect[3])
                        gen_ar = float(gw) / max(1.0, float(gh))
                        if gh < 704 or gen_ar > 2.22 or max(gen_ar / rect_ar, rect_ar / gen_ar) > 1.16:
                            gw, gh = pick_moss_panel_size(pnl.rect[2], pnl.rect[3])
                            pnl.gen_size = (gw, gh)
                    moss_json_prompt = self._compile_moss_prompt_if_needed(manifest, pnl, gen_defaults)
                    panel_params = {
                        **gen_defaults,
                        "panel_id": pnl.id,
                        "role": pnl.role.value,
                        "gaze_direction": str(getattr(pnl, "gaze_direction", "looking at another") or "looking at another"),
                        "has_dialogue": any(
                            getattr(getattr(t, "kind", None), "value", str(getattr(t, "kind", ""))) in ("speech", "shout", "whisper")
                            for t in (pnl.texts or [])
                        ),
                        "width": gw,
                        "height": gh,
                        "aspect_ratio": pnl.aspect_ratio,
                        "seed": pnl.seed if pnl.seed > 0 else -1,
                        "prompt_natural": pnl.prompt_natural,
                        "prompt_danbooru": pnl.prompt_danbooru,
                        "moss_json_prompt": moss_json_prompt,
                        "negative_prompt": pnl.negative_prompt,
                        "style_prompt_natural": str(getattr(manifest.style, "style_prompt_natural", "") or ""),
                        "style_tags_danbooru": str(getattr(manifest.style, "style_tags_danbooru", "") or ""),
                        "style_negative_prompt": str(getattr(manifest.style, "style_negative_prompt", "") or ""),
                        "is_anime_like": bool(getattr(manifest.style, "is_anime_like", True)),
                        "redraw_mode": pnl.redraw_mode.value,
                        "redraw_mode_id": redraw_mode_id,
                        "scene_environment_lock": _resolve_scene_environment_lock(manifest, pnl),
                        "beat_summary": str(getattr(pnl, "beat_summary", "") or ""),
                        "mode": "t2i",
                        "references": panel_refs,
                        "character_ids": list(getattr(pnl, "character_ids", None) or []),
                        "characters_meta": panel_chars_meta,
                        "style_bible": sb_live,
                        "api_key": str(payload.get("api_key") or ""),
                    }
                    src_bytes = _bind_render_panel(
                        work_dir, manifest, pg, pnl, panel_params,
                        None if payload.get("fidelity") is not None else payload.get("denoise"),
                    )

                    async def _on_step(step_info: dict[str, Any], _pg=pg.page, _ps=page_snap, _pn=pnl_snap) -> None:
                        _pn["step"] = step_info.get("step", 0)
                        _pn["max_steps"] = step_info.get("max_steps", 0)
                        _pn["pct"] = max(5, min(95, int(step_info.get("pct") or 0)))
                        self._recalc_overall(job)
                        self._emit(
                            job_id,
                            "panel_progress",
                            {"page": _pg, "panel": _pn, "page_pct": _ps["progress_pct"], "overall_pct": job["overall_pct"]},
                        )

                    if provider == "external_api":
                        raw_png, actual_seed = await run_external_api_generation(
                            session,
                            panel_params,
                            source_image_bytes=src_bytes,
                            reference_paths=[r["path"] for r in panel_refs if r.get("path")],
                        )
                    else:
                        raw_png, actual_seed = await self._render_comfy_panel(
                            job_id, session, str(payload.get("comfy_url") or self.comfy_url),
                            panel_params, src_bytes, pnl.redraw_layout_mode, _on_step,
                        )

                    out_img = panels_dir / f"{pnl.id}.png"
                    atomic_write_bytes(out_img, normalize_panel_output(raw_png, panel_params["monochrome"]))
                    pnl.image_path = str(out_img)
                    pnl.seed = actual_seed
                    pnl.status = "generated"
                    record_panel_render(
                        work_dir,
                        pnl.id,
                        out_img,
                        params=panel_params,
                        action="generate" if job["mode"] == "novel2manga" else "redraw",
                        provider=provider,
                        model=gen_defaults["model"],
                        seed=actual_seed,
                    )

                    # Automatic Style Lock Anchor Pinning immediately after Panel 1 so Panel 2..N
                    # automatically inherit the 512px Master Style Anchor without manual intervention!
                    if pg_idx == 0 and pnl_idx == 0:
                        try:
                            (work_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
                            anc_res = await asyncio.to_thread(
                                _safe_ensure_style_anchor,
                                self.projects_dir,
                                job["project_id"],
                                prefer_low_cast=True,
                                refresh_if_better=False,
                            )
                            anc_pid = str(anc_res.get("anchor_panel_id") or pnl.id)
                            self._log(job_id, f"已自动锁定首格画风锚点：{anc_pid}（后续分格自动注入 512px Style Anchor）")
                        except Exception as anc_exc:
                            self._log(job_id, f"提示：首格画风锚点锁定跳过：{anc_exc}")

                    pnl_snap["status"] = "done"
                    pnl_snap["pct"] = 100
                    pnl_snap["image_url"] = f"/api/workbench/projects/{job['project_id']}/files/panels/{pnl.id}.png?t={int(time.time() * 1000)}"
                    if auto_visual_qa:
                        try:
                            qa_rep = await inspect_panel_visual_consistency(
                                session=None,
                                projects_dir=self.projects_dir,
                                project_id=job["project_id"],
                                panel_id=pnl.id,
                                audit_scope="full",
                                persist_qa=True,
                            )
                            pnl.qa_score = qa_rep["score"]
                            pnl.qa_feedback = qa_rep["summary"]
                            pnl_snap["qa_score"] = qa_rep["score"]
                            pnl_snap["qa_domain_scores"] = qa_rep["domain_scores"]
                            pnl_snap["qa_passed"] = qa_rep["passed"]
                            qa_scores_run.append(
                                {"panel_id": pnl.id, "score": qa_rep["score"], "passed": qa_rep["passed"]}
                            )
                            self._log(
                                job_id,
                                f"第 {pg.page} 页 · {pnl.id} 四维自动质检：{qa_rep['score']} 分 ({'通过' if qa_rep['passed'] else '待精修'})",
                            )
                        except Exception as qa_exc:
                            self._log(job_id, f"警告：{pnl.id} 四维自动质检跳过：{qa_exc}")
                    page_snap["preview_url"] = f"/api/workbench/projects/{job['project_id']}/pages/{pg.page}/preview?t={int(time.time() * 1000)}"
                    self._recalc_overall(job)
                    self._log(job_id, f"第 {pg.page} 页 · {pnl.id} 绘制完成 (seed={actual_seed})")
                    self._emit(
                        job_id,
                        "panel_completed",
                        {"page": page_snap, "panel": pnl_snap, "overall_pct": job["overall_pct"]},
                    )

                page_snap["status"] = "done"
                page_snap["progress_pct"] = 100
                self._emit(job_id, "page_completed", {"page": page_snap, "overall_pct": job["overall_pct"]})

                # After Page 1 completes, refresh Master Style Anchor if Page 1 has an even cleaner low-cast hero panel
                if pg_idx == 0 and len(ordered_panels) > 1:
                    try:
                        (work_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
                        anc_res = await asyncio.to_thread(
                            _safe_ensure_style_anchor,
                            self.projects_dir,
                            job["project_id"],
                            prefer_low_cast=True,
                            refresh_if_better=True,
                        )
                        if anc_res.get("anchor_panel_id"):
                            self._log(job_id, f"第 1 页画风锚点复核完成：{anc_res['anchor_panel_id']}")
                    except Exception:
                        pass

                if pg_idx == 0 and len(manifest.pages) > 1:
                    do_pause_p1, _gstate_p1 = should_pause_at_gate(work_dir, "gate_6_page1_anchor")
                    if do_pause_p1:
                        try:
                            rebuild_scene_from_manifest(self.projects_dir, job["project_id"], int(pg.page))
                        except Exception:
                            pass
                        self._pause_job_at_gate(job_id, work_dir, manifest, "gate_6_page1_anchor")
                        return

            if qa_scores_run:
                job["qa_summary"] = {
                    "average_score": int(round(sum(x["score"] for x in qa_scores_run) / len(qa_scores_run))),
                    "panels_audited": len(qa_scores_run),
                    "flagged_panels": [x["panel_id"] for x in qa_scores_run if not x["passed"]],
                }
            (work_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
            if auto_quality_gate and not job["cancel_requested"]:
                await self._run_auto_quality_gate(
                    job_id,
                    session,
                    work_dir,
                    manifest,
                    sorted(manifest.pages, key=lambda x: x.page),
                    payload,
                    gen_defaults,
                )
            await self._finalize_compose(job_id, work_dir)
        except asyncio.CancelledError:
            job["status"] = "cancelled"
            job["stage_label"] = "任务已中止"
            self._emit(job_id, "job_cancelled", {"status": "cancelled", "stage_label": job["stage_label"]})
        except Exception as exc:
            job["status"] = "failed"
            job["error"] = str(exc)
            job["stage_label"] = f"生成失败：{exc}"
            self._log(job_id, f"生成失败：{exc}")
            self._emit(job_id, "job_failed", {"error": str(exc), "stage_label": job["stage_label"]})
        finally:
            if job.get("provider") == "comfyui":
                self._schedule_vram_release_if_idle(session, str(payload.get("comfy_url") or self.comfy_url))

    async def _run_auto_quality_gate(
        self,
        job_id: str,
        session: aiohttp.ClientSession,
        work_dir: Path,
        manifest: Any,
        target_page_objs: list[Any],
        payload: dict[str, Any],
        eff_defaults: dict[str, Any],
        *,
        allow_anchor_refresh: bool = True,
    ) -> dict[str, Any]:
        """Bounded, zero-regression Automatic Self-Healing Quality Gate (Style Lock + Visual QA + Polish + Targeted Repair)."""
        job = self.jobs[job_id]
        project_id = job["project_id"]
        provider = coerce_provider_id(eff_defaults.get("provider"), eff_defaults)
        architecture = str(eff_defaults.get("architecture") or ("anima" if provider == "comfyui" else provider)).lower()
        comfy_url = str(payload.get("comfy_url") or self.comfy_url)
        target_score = float(
            payload.get("quality_gate_target_score")
            or eff_defaults.get("quality_gate_target_score")
            or 90.0
        )
        max_repair_retries = max(
            0,
            min(
                4,
                int(
                    payload["max_repair_retries"]
                    if payload.get("max_repair_retries") is not None
                    else eff_defaults.get("max_repair_retries", 2)
                ),
            ),
        )
        max_total_repairs = max(
            0,
            min(
                16,
                int(
                    payload["max_total_repairs"]
                    if payload.get("max_total_repairs") is not None
                    else eff_defaults.get("max_total_repairs", 6)
                ),
            ),
        )
        target_panel_ids = {pnl.id for pg in target_page_objs for pnl in (pg.panels or [])}
        panels_dir = work_dir / "panels"
        redraw_mode_id = str(
            (manifest.metadata or {}).get("redraw_mode_id")
            or (manifest.metadata or {}).get("redraw_mode")
            or payload.get("redraw_mode")
            or ""
        ).strip()

        job["stage"] = "quality_gate"
        job["stage_label"] = "正在执行自动质量门禁（画风锁 + 视觉质检 + 零回退自愈）…"
        job["overall_pct"] = max(int(job.get("overall_pct") or 88), 90)
        self._emit(
            job_id,
            "stage_change",
            {"stage": "quality_gate", "label": job["stage_label"], "overall_pct": job["overall_pct"]},
        )
        self._log(job_id, f"启动自动质量门禁（目标 VQA >= {target_score:.0f} 且 Style Lock >= {target_score:.0f}，单格上限 {max_repair_retries} 次重试）…")

        # Step 1: Ensure Master Style Anchor is pinned (and refreshed to the most median-representative
        # clean panel across all rendered pages when this job auto-selected the anchor!)
        try:
            anc_ref = await asyncio.to_thread(
                _safe_ensure_style_anchor,
                self.projects_dir,
                project_id,
                prefer_low_cast=True,
                refresh_if_better=bool(allow_anchor_refresh),
            )
            if allow_anchor_refresh and anc_ref.get("anchor_panel_id"):
                self._log(job_id, f"质量门禁全书画风锚点校准：{anc_ref['anchor_panel_id']}")
        except Exception as exc:
            self._log(job_id, f"质量门禁锚点检查提示：{exc}")

        # Step 2: 0-VRAM Full-Project Diagnosis
        diag_init = await asyncio.to_thread(
            _safe_diagnose_project,
            self.projects_dir,
            project_id,
            target_score=target_score,
        )
        vqa_before = float(diag_init.get("vqa_score") or 0.0)
        style_before = float(diag_init.get("style_coherence_score") or 0.0)
        diag_cur = diag_init
        polish_actions: list[dict[str, Any]] = []
        polish_reverted = False
        repaired_panels: list[dict[str, Any]] = []
        total_gpu_repairs = 0

        manifest_dict = manifest.model_dump(mode="json") if hasattr(manifest, "model_dump") else {}
        panel_obj_map: dict[str, tuple[Any, Any]] = {}
        for pg in manifest.pages:
            for pnl in pg.panels:
                panel_obj_map[pnl.id] = (pg, pnl)
        panel_snap_map: dict[str, dict[str, Any]] = {}
        for pg_s in (job.get("pages") or []):
            for pn_s in (pg_s.get("panels") or []):
                panel_snap_map[str(pn_s.get("id") or "")] = pn_s

        def _has_actionable_defect(plan: dict[str, Any]) -> bool:
            return bool(plan.get("defects") or plan.get("p0_flags") or plan.get("p1_flags"))

        def _record_gate_telemetry(final_diag: dict[str, Any]) -> dict[str, Any]:
            vqa_after = float(final_diag.get("vqa_score") or 0.0)
            style_after = float(final_diag.get("style_coherence_score") or 0.0)
            plans_f = list(final_diag.get("panel_plans") or [])
            # Sync `ready_for_release` honestly: if every remaining flagged plan is an exempt faithful
            # sparse redraw panel (`_is_faithful_sparse_redraw_panel`) while final VQA >= target_score,
            # Style Lock >= target_score, and project `p0_count == 0`, release-readiness is True!
            non_exempt_blocking: list[dict[str, Any]] = []
            for pl in plans_f:
                pid_pl = str(pl.get("panel_id") or "")
                is_blocking = bool(pl.get("p0_flags")) or float(pl.get("vqa_score") or 100.0) < target_score
                if not is_blocking:
                    continue
                if pid_pl in panel_obj_map and _is_faithful_sparse_redraw_panel(
                    work_dir,
                    manifest_dict,
                    panel_obj_map[pid_pl][1].model_dump(mode="json"),
                    pl,
                ):
                    continue
                non_exempt_blocking.append(pl)
            eff_ready = bool(final_diag.get("ready_for_release")) or (
                vqa_after >= target_score
                and style_after >= target_score
                and int(final_diag.get("p0_count") or 0) == 0
                and len(non_exempt_blocking) == 0
            )
            flagged = [
                str(p.get("panel_id") or "")
                for p in non_exempt_blocking
                if p.get("p0_flags") or float(p.get("vqa_score") or 100.0) < 85.0
            ]
            # Preserve existing `qa_summary` keys (`average_score`, `panels_audited`, `flagged_panels`) for UI & tests
            prev_qa = job.get("qa_summary") if isinstance(job.get("qa_summary"), dict) else {}
            job["qa_summary"] = {
                "average_score": int(round(vqa_after)) if plans_f else int(prev_qa.get("average_score") or round(vqa_after)),
                "panels_audited": max(len(plans_f), int(prev_qa.get("panels_audited") or 0)),
                "flagged_panels": flagged,
                "style_coherence_score": round(style_after, 2),
                "ready_for_release": eff_ready,
            }
            job["style_audit_summary"] = {
                "coherence_score": round(style_after, 2),
                "anchor_panel_id": str(final_diag.get("anchor_panel_id") or ""),
                "p0_count": int(final_diag.get("p0_count") or 0),
                "p1_count": int(final_diag.get("p1_count") or 0),
            }
            updated_ts = time.strftime("%Y-%m-%dT%H:%M:%S")
            gate_summary = {
                "updated_at": updated_ts,
                "enabled": True,
                "before_vqa": round(vqa_before, 2),
                "after_vqa": round(vqa_after, 2),
                "before_sl": round(style_before, 2),
                "after_sl": round(style_after, 2),
                "vqa_before": round(vqa_before, 2),
                "vqa_after": round(vqa_after, 2),
                "style_before": round(style_before, 2),
                "style_after": round(style_after, 2),
                "ready_for_release": eff_ready,
                "anchor_panel_id": str(final_diag.get("anchor_panel_id") or ""),
                "gpu_repairs_run": total_gpu_repairs,
                "repaired_panels": repaired_panels,
                "polish_applied": bool(polish_actions),
                "polish_reverted": bool(polish_reverted),
                "polish_actions": polish_actions,
            }
            job["quality_gate"] = gate_summary
            # Persist `last_quality_gate` into `workbench_meta.json` so Studio UI reload retains full gate telemetry.
            try:
                from .project_service import _write_json, load_workbench_meta

                wb_meta_q = load_workbench_meta(work_dir)
                wb_meta_q["last_quality_gate"] = {
                    "updated_at": updated_ts,
                    "enabled": True,
                    "before_vqa": round(vqa_before, 2),
                    "after_vqa": round(vqa_after, 2),
                    "before_sl": round(style_before, 2),
                    "after_sl": round(style_after, 2),
                    "anchor_panel_id": str(final_diag.get("anchor_panel_id") or ""),
                    "repaired_panels": repaired_panels,
                    "polish_applied": bool(polish_actions),
                    "polish_reverted": bool(polish_reverted),
                    "ready_for_release": eff_ready,
                }
                _write_json(work_dir / "workbench_meta.json", wb_meta_q)
            except Exception as wb_exc:
                LOGGER.warning("Failed to persist last_quality_gate into workbench_meta.json: %s", wb_exc)
            self._log(
                job_id,
                f"自动质量门禁完成：VQA {vqa_before:.1f} → {vqa_after:.1f}，"
                f"Style Lock {style_before:.1f} → {style_after:.1f}，"
                f"GPU 修复 {total_gpu_repairs} 次，达标={'是' if gate_summary['ready_for_release'] else '否'}",
            )
            self._emit(job_id, "quality_gate_completed", gate_summary)
            return gate_summary

        if diag_cur.get("ready_for_release"):
            return _record_gate_telemetry(diag_cur)

        # Step 3: 0-VRAM Polish-Only Fast Path (handles mild washout / minor tone drift with 0 GPU retries!)
        polish_only_ids: list[str] = []
        for plan in (diag_cur.get("panel_plans") or []):
            pid = str(plan.get("panel_id") or "")
            if pid not in target_panel_ids or pid not in panel_obj_map:
                continue
            route = str(plan.get("repair_route") or "").lower()
            if route != "polish_only" and not bool(plan.get("polish_only_sufficient")):
                continue
            if not _has_actionable_defect(plan) and float(plan.get("drift_sigma") or 0.0) < 1.6:
                continue
            pnl_dict = panel_obj_map[pid][1].model_dump(mode="json")
            if _is_faithful_sparse_redraw_panel(work_dir, manifest_dict, pnl_dict, plan):
                continue
            polish_only_ids.append(pid)

        if polish_only_ids and not job["cancel_requested"]:
            try:
                before_sl = float(diag_cur.get("style_coherence_score") or 0.0)
                before_vqa = float(diag_cur.get("vqa_score") or 0.0)
                p_res = await asyncio.to_thread(
                    _safe_polish_project_panels,
                    self.projects_dir,
                    project_id,
                    panel_ids=polish_only_ids,
                    recompose=False,
                )
                if p_res.get("actions"):
                    diag_post = await asyncio.to_thread(
                        _safe_diagnose_project,
                        self.projects_dir,
                        project_id,
                        target_score=target_score,
                    )
                    after_sl = float(diag_post.get("style_coherence_score") or 0.0)
                    after_vqa = float(diag_post.get("vqa_score") or 0.0)
                    if after_sl < before_sl - 0.05 or after_vqa < before_vqa:
                        await asyncio.to_thread(
                            _safe_polish_project_panels,
                            self.projects_dir,
                            project_id,
                            panel_ids=polish_only_ids,
                            revert=True,
                            recompose=False,
                        )
                        polish_reverted = True
                        self._log(
                            job_id,
                            f"零回退保护：0-VRAM 润色后 Style Lock {before_sl:.1f}→{after_sl:.1f} / VQA {before_vqa:.1f}→{after_vqa:.1f} 未提升，已自动回滚。",
                        )
                    else:
                        polish_actions.extend(list(p_res["actions"]))
                        self._log(job_id, f"0-VRAM 商业润色已处理 {int(p_res.get('panels_processed') or 0)} 格 ({', '.join(polish_only_ids[:4])})")
                        diag_cur = diag_post
                        if diag_cur.get("ready_for_release"):
                            return _record_gate_telemetry(diag_cur)
            except Exception as exc:
                self._log(job_id, f"警告：0-VRAM 商业润色跳过：{exc}")

        # Step 4: Bounded Targeted Defect-Aware Regeneration (Best-Of-Attempts, Zero Regression!)
        # Includes a second pass when VQA hits >= target_score (P0=0) while Style Lock is still < target_score
        # so P1 intra-page style-jump / style-signature outliers (e.g., Anima B&W 88.9) get actively healed to 90+!
        from .style_lock import _FEATURE_FLOORS, compute_image_style_fingerprint, load_project_style_bible

        char_map_job = {c.id: c for c in (manifest.characters or [])}
        attempted_pids: set[str] = set()

        def _fp_dist(fp_a: dict[str, float], fp_b: dict[str, float]) -> float:
            sq = 0.0
            n_k = 0
            for k, floor in _FEATURE_FLOORS.items():
                if k in fp_a and k in fp_b:
                    d = (float(fp_a[k]) - float(fp_b[k])) / max(1e-4, float(floor))
                    sq += d * d
                    n_k += 1
            return float((sq / max(1, n_k)) ** 0.5) if n_k else 0.0

        def _build_repair_queue(diag_obj: dict[str, Any], *, exclude_pids: set[str] | None = None) -> list[dict[str, Any]]:
            excl = exclude_pids or set()
            sl_below = float(diag_obj.get("style_coherence_score") or 100.0) < target_score
            q: list[dict[str, Any]] = []
            for plan in (diag_obj.get("panel_plans") or []):
                pid = str(plan.get("panel_id") or "")
                if pid in excl or pid not in target_panel_ids or pid not in panel_obj_map:
                    continue
                route = str(plan.get("repair_route") or "").lower()
                if route in ("none", "pass", "skip"):
                    continue
                if not _has_actionable_defect(plan) and not (sl_below and route == "full_panel_rerender"):
                    continue
                pnl_dict = panel_obj_map[pid][1].model_dump(mode="json")
                if _is_faithful_sparse_redraw_panel(work_dir, manifest_dict, pnl_dict, plan):
                    continue
                has_p0 = bool(plan.get("p0_flags"))
                has_p1 = bool(plan.get("p1_flags"))
                sc = float(plan.get("vqa_score") or 100.0)
                drift_s = float(plan.get("drift_sigma") or 0.0)
                if (
                    has_p0
                    or has_p1
                    or sc < target_score
                    or drift_s >= 2.2
                    or sl_below
                    or route in ("localized_inpaint", "full_panel_rerender")
                ):
                    q.append(plan)
            q.sort(
                key=lambda p: (
                    0 if p.get("p0_flags") else 1,
                    float(p.get("vqa_score") or 100.0),
                    -float(p.get("drift_sigma") or 0.0),
                )
            )
            return q

        def _max_page_sibling_jump(img_obj: Image.Image, sibling_fps: list[dict[str, float]]) -> float | None:
            if not sibling_fps:
                return None
            try:
                fp = compute_image_style_fingerprint(img_obj)
                return max(float(_fp_dist(fp, sfp)) for sfp in sibling_fps)
            except Exception:
                return None

        for _repair_round in range(2):
            if job["cancel_requested"] or total_gpu_repairs >= max_total_repairs or max_repair_retries <= 0:
                break
            if _repair_round == 1:
                (work_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
                diag_cur = await asyncio.to_thread(
                    _safe_diagnose_project,
                    self.projects_dir,
                    project_id,
                    target_score=target_score,
                )
                if (
                    diag_cur.get("ready_for_release")
                    or int(diag_cur.get("p0_count") or 0) > 0
                    or float(diag_cur.get("style_coherence_score") or 100.0) >= target_score
                ):
                    break
            repair_queue = _build_repair_queue(diag_cur, exclude_pids=attempted_pids if _repair_round == 1 else None)
            if not repair_queue:
                break

            sb_anchor_check = load_project_style_bible(work_dir, manifest_dict)
            anchor_sig = sb_anchor_check.get("style_signature") if isinstance(sb_anchor_check.get("style_signature"), dict) else None
            cur_project_sl = float(diag_cur.get("style_coherence_score") or 100.0)

            for plan in repair_queue:
                if job["cancel_requested"] or total_gpu_repairs >= max_total_repairs or max_repair_retries <= 0:
                    break
                pid = str(plan.get("panel_id") or "")
                attempted_pids.add(pid)
                pg, pnl = panel_obj_map[pid]
                cur_path = resolve_project_asset(work_dir, pnl.image_path, [panels_dir / f"{pid}.png"])
                if cur_path is None or not cur_path.is_file():
                    continue
                cur_bytes = cur_path.read_bytes()
                with Image.open(io.BytesIO(cur_bytes)) as _cim:
                    cur_img = _cim.convert("RGB")

                # Resolve previous rendered panel AND sibling fingerprints on the same page for continuity & jump scoring
                prev_panel_img: Image.Image | None = None
                sibling_fps: list[dict[str, float]] = []
                ordered_pg = sorted(pg.panels, key=lambda x: x.index_in_page)
                for idx_o, o_pnl in enumerate(ordered_pg):
                    if o_pnl.id == pid:
                        if idx_o > 0:
                            prev_p = resolve_project_asset(
                                work_dir, ordered_pg[idx_o - 1].image_path, [panels_dir / f"{ordered_pg[idx_o - 1].id}.png"]
                            )
                            if prev_p is not None and prev_p.is_file():
                                with Image.open(prev_p) as _pim:
                                    prev_panel_img = _pim.convert("RGB")
                        continue
                    sib_p = resolve_project_asset(work_dir, o_pnl.image_path, [panels_dir / f"{o_pnl.id}.png"])
                    if sib_p is not None and sib_p.is_file():
                        try:
                            with Image.open(sib_p) as _sim:
                                sibling_fps.append(compute_image_style_fingerprint(_sim.convert("RGB")))
                        except Exception:
                            pass

                pg_dict = pg.model_dump(mode="json") if hasattr(pg, "model_dump") else {}
                pnl_dict = pnl.model_dump(mode="json") if hasattr(pnl, "model_dump") else {}
                base_ev = _safe_evaluate_panel_candidate(
                    cur_img,
                    pdir=work_dir,
                    manifest=manifest_dict,
                    page=pg_dict,
                    panel=pnl_dict,
                    anchor_signature=anchor_sig,
                    prev_panel_image=prev_panel_img,
                )
                base_page_jump = _max_page_sibling_jump(cur_img, sibling_fps)
                is_style_only_repair = bool(
                    not base_ev.get("p0_flags")
                    and float(base_ev.get("vqa_score") or 0.0) >= target_score
                    and cur_project_sl < target_score
                )
                best_ev = base_ev
                best_rank = _candidate_rank(best_ev)
                best_page_jump = base_page_jump
                best_bytes = cur_bytes
                best_seed = int(pnl.seed or 0)
                best_params: dict[str, Any] | None = None
                best_action = ""
                best_post_sl = cur_project_sl
                best_post_diag: dict[str, Any] | None = None
                base_proj_vqa = float(diag_cur.get("vqa_score") or 0.0)
                base_vqa = float(base_ev.get("vqa_score") or plan.get("vqa_score") or 0.0)
                localized_target_defects = (
                    {
                        str(d.get("defect_type") or d.get("type") or "").strip().lower()
                        for d in (plan.get("defects") or [])
                        if isinstance(d, dict)
                    }
                    | {str(f).strip().lower() for f in (plan.get("p0_flags") or []) + (plan.get("p1_flags") or [])}
                ) & {"ai_baked_text_or_bubble", "corner_watermark_artifact", "text_artifact"}

                # Check if localized cropped inpaint is suitable for Attempt 1 (small localized artifact < 25% area)
                inpaint_bbox: list[float] | None = None
                global_p0 = {"style_drift", "intra_page_style_jump", "source_structure_mismatch", "blank_or_low_entropy_panel", "highlight_washout"}
                if str(plan.get("repair_route") or "").lower() == "localized_inpaint" and not (set(plan.get("p0_flags") or []) & global_p0):
                    for d_item in (plan.get("defects") or []):
                        if isinstance(d_item, dict) and isinstance(d_item.get("bbox_norm"), (list, tuple)) and len(d_item["bbox_norm"]) == 4:
                            bx = [max(0.0, min(1.0, float(v))) for v in d_item["bbox_norm"]]
                            area = abs(bx[2] - bx[0]) * abs(bx[3] - bx[1])
                            if 0.002 <= area < 0.25:
                                inpaint_bbox = [min(bx[0], bx[2]), min(bx[1], bx[3]), max(bx[0], bx[2]), max(bx[1], bx[3])]
                                break

                panel_chars_meta = [
                    {
                        "id": cid,
                        "name": char_map_job[cid].name,
                        "gender_tag": char_map_job[cid].gender_tag,
                        "role_summary": char_map_job[cid].role_summary,
                        "age_appearance": char_map_job[cid].age_appearance,
                        "slots": char_map_job[cid].slots.model_dump(mode="json") if hasattr(char_map_job[cid].slots, "model_dump") else {},
                    }
                    for cid in (getattr(pnl, "character_ids", None) or [])
                    if cid in char_map_job
                ]
                scene_env_lock = _resolve_scene_environment_lock(manifest, pnl)
                gw, gh = int(pnl.gen_size[0]), int(pnl.gen_size[1])
                moss_json_prompt = self._compile_moss_prompt_if_needed(manifest, pnl, eff_defaults)

                for attempt in range(1, max_repair_retries + 1):
                    if job["cancel_requested"] or total_gpu_repairs >= max_total_repairs:
                        break
                    sb_live = load_project_style_bible(work_dir, manifest_dict)
                    panel_refs = self._collect_panel_references(work_dir, manifest, pnl, style_bible=sb_live)
                    base_panel_params: dict[str, Any] = {
                        **eff_defaults,
                        "panel_id": pid,
                        "role": pnl.role.value,
                        "gaze_direction": str(getattr(pnl, "gaze_direction", "looking at another") or "looking at another"),
                        "has_dialogue": any(
                            getattr(getattr(t, "kind", None), "value", str(getattr(t, "kind", ""))) in ("speech", "shout", "whisper")
                            for t in (pnl.texts or [])
                        ),
                        "width": gw,
                        "height": gh,
                        "aspect_ratio": pnl.aspect_ratio,
                        "seed": int(pnl.seed or 0),
                        "prompt_natural": pnl.prompt_natural,
                        "prompt_danbooru": pnl.prompt_danbooru,
                        "moss_json_prompt": moss_json_prompt,
                        "negative_prompt": pnl.negative_prompt,
                        "style_prompt_natural": str(getattr(manifest.style, "style_prompt_natural", "") or ""),
                        "style_tags_danbooru": str(getattr(manifest.style, "style_tags_danbooru", "") or ""),
                        "style_negative_prompt": str(getattr(manifest.style, "style_negative_prompt", "") or ""),
                        "is_anime_like": bool(getattr(manifest.style, "is_anime_like", True)),
                        "redraw_mode": pnl.redraw_mode.value,
                        "redraw_mode_id": redraw_mode_id,
                        "scene_environment_lock": scene_env_lock,
                        "beat_summary": str(getattr(pnl, "beat_summary", "") or ""),
                        "mode": "t2i",
                        "references": panel_refs,
                        "character_ids": list(getattr(pnl, "character_ids", None) or []),
                        "characters_meta": panel_chars_meta,
                        "style_bible": sb_live,
                        "api_key": str(payload.get("api_key") or eff_defaults.get("api_key") or ""),
                    }
                    repair_ov = build_defect_repair_overrides(
                        plan,
                        base_panel_params,
                        attempt,
                        is_redraw=(manifest.mode == "manga2manga"),
                        scene_env_lock=scene_env_lock,
                    )
                    retry_params = {**base_panel_params, **repair_ov}
                    if repair_ov.get("moss_use_json_layout") is False:
                        retry_params["moss_use_json_layout"] = False
                        retry_params["moss_json_prompt"] = ""
                    used_inpaint = bool(attempt == 1 and inpaint_bbox is not None)
                    self._log(
                        job_id,
                        f"质量门禁自动修复 {pid}（第 {attempt}/{max_repair_retries} 次，策略={'局部重绘' if used_inpaint else '整格锚定重绘'}，缺陷={plan.get('p0_flags') or plan.get('p1_flags')}）",
                    )

                    try:
                        if used_inpaint and inpaint_bbox is not None:
                            mask_bytes_full = _make_bbox_mask_bytes(cur_img.size, inpaint_bbox, pad_frac=0.04)
                            with Image.open(io.BytesIO(mask_bytes_full)) as _mim:
                                mask_full_img = _mim.convert("L")
                            crop_orig, crop_mask, crop_box = crop_for_masked_inpaint(cur_img, mask_full_img, padding=64)
                            cbuf, mbuf = io.BytesIO(), io.BytesIO()
                            crop_orig.save(cbuf, format="PNG")
                            crop_mask.save(mbuf, format="PNG")
                            inp_params = {
                                **retry_params,
                                "mode": "inpaint",
                                "denoise": 0.72,
                                "width": max(512, int(round(crop_orig.width / 16.0) * 16)),
                                "height": max(512, int(round(crop_orig.height / 16.0) * 16)),
                                "source_panel_path": "",
                                "redraw_source_path": "",
                                "moss_json_prompt": "",
                                "edit_instruction": str(repair_ov.get("repair_prompt") or "clean seamless 2D anime background restoration"),
                            }
                            from .visual_qa_agent import expects_monochrome

                            inp_params["monochrome"] = expects_monochrome(manifest_dict, pnl_dict, pg_dict)
                            if provider == "external_api":
                                patch_png, cand_seed = await run_external_api_generation(
                                    session,
                                    inp_params,
                                    source_image_bytes=cbuf.getvalue(),
                                    mask_image_bytes=mbuf.getvalue(),
                                    reference_paths=[r["path"] for r in panel_refs if r.get("path")],
                                )
                            else:
                                patch_png, cand_seed = await run_comfyui_generation(
                                    session,
                                    comfy_url,
                                    inp_params,
                                    source_image_bytes=cbuf.getvalue(),
                                    mask_image_bytes=mbuf.getvalue(),
                                )
                            with Image.open(io.BytesIO(patch_png)) as _pim2:
                                blended_crop = composite_masked_inpaint(crop_orig, _pim2.convert("RGB"), crop_mask, feather_radius=8)
                            comp_full = cur_img.copy()
                            comp_full.paste(blended_crop, (crop_box[0], crop_box[1]))
                            fbuf = io.BytesIO()
                            comp_full.save(fbuf, format="PNG")
                            cand_bytes = normalize_panel_output(fbuf.getvalue(), bool(inp_params.get("monochrome")))
                            # Preserve full panel dimensions (not the cropped inpaint box) when archiving metadata
                            eff_commit_params = {**inp_params, "width": gw, "height": gh}
                        else:
                            src_bytes = _bind_render_panel(
                                work_dir, manifest, pg, pnl, retry_params, retry_params.get("denoise"),
                            )
                            if provider == "external_api":
                                raw_png, cand_seed = await run_external_api_generation(
                                    session,
                                    retry_params,
                                    source_image_bytes=src_bytes,
                                    reference_paths=[r["path"] for r in panel_refs if r.get("path")],
                                )
                            else:
                                raw_png, cand_seed = await run_comfyui_generation(
                                    session,
                                    comfy_url,
                                    retry_params,
                                    source_image_bytes=src_bytes,
                                )
                            cand_bytes = normalize_panel_output(raw_png, bool(retry_params.get("monochrome")))
                            eff_commit_params = retry_params
                        total_gpu_repairs += 1
                    except Exception as rep_exc:
                        self._log(job_id, f"警告：{pid} 第 {attempt} 次自愈失败（保留更优版本）：{rep_exc}")
                        continue

                    if cand_bytes == cur_bytes:
                        break

                    with Image.open(io.BytesIO(cand_bytes)) as _cand_im:
                        cand_img = _cand_im.convert("RGB")
                    cand_ev = _safe_evaluate_panel_candidate(
                        cand_img,
                        pdir=work_dir,
                        manifest=manifest_dict,
                        page=pg_dict,
                        panel=pnl_dict,
                        anchor_signature=anchor_sig,
                        prev_panel_image=prev_panel_img,
                    )
                    cand_page_jump = _max_page_sibling_jump(cand_img, sibling_fps) if is_style_only_repair else None
                    cand_rank = _candidate_rank(cand_ev)
                    strictly_improved = _is_strict_repair_improvement(
                        base_ev,
                        cand_ev,
                        used_inpaint=used_inpaint,
                        target_defects=localized_target_defects,
                        base_page_jump=base_page_jump if is_style_only_repair else None,
                        cand_page_jump=cand_page_jump,
                    )
                    beats_best = (
                        cand_rank > best_rank
                        or (
                            is_style_only_repair
                            and cand_rank[:3] >= best_rank[:3]
                            and cand_page_jump is not None
                            and best_page_jump is not None
                            and cand_page_jump < best_page_jump - 0.10
                        )
                    )
                    if is_style_only_repair:
                        # Measure true full-project Style Lock per attempt so SL-only auto-heal:
                        # 1) accepts genuine >= +0.4 SL improvements (fixing float-boundary rejection of 87.0->87.5),
                        # 2) keeps running up to `max_repair_retries` (2/2) whenever project SL is still < target_score,
                        # 3) always commits the strictly highest-SL non-regressing candidate across attempts!
                        if (
                            not cand_ev.get("p0_flags")
                            and float(cand_ev.get("vqa_score") or 0.0) >= base_vqa
                            and (not base_ev.get("passed") or bool(cand_ev.get("passed")))
                        ):
                            atomic_write_bytes(cur_path, cand_bytes)
                            try:
                                cand_sl_diag = await asyncio.to_thread(
                                    _safe_diagnose_project,
                                    self.projects_dir,
                                    project_id,
                                    target_score=target_score,
                                )
                                cand_post_sl = float(cand_sl_diag.get("style_coherence_score") or 0.0)
                                cand_post_vqa = float(cand_sl_diag.get("vqa_score") or 0.0)
                                cand_post_p0 = int(cand_sl_diag.get("p0_count") or 0)
                            except Exception:
                                cand_sl_diag = None
                                cand_post_sl = cur_project_sl
                                cand_post_vqa = 0.0
                                cand_post_p0 = 1
                            finally:
                                atomic_write_bytes(cur_path, cur_bytes)
                            if (
                                cand_sl_diag is not None
                                and cand_post_p0 == 0
                                and cand_post_vqa >= base_proj_vqa
                                and cand_post_sl >= cur_project_sl + 0.4 - 1e-6
                                and cand_post_sl > best_post_sl + 1e-6
                            ):
                                best_post_sl = cand_post_sl
                                best_post_diag = cand_sl_diag
                                best_rank = cand_rank
                                best_ev = cand_ev
                                best_page_jump = cand_page_jump
                                best_bytes = cand_bytes
                                best_seed = cand_seed
                                best_params = eff_commit_params
                                best_action = "auto_repair_inpaint" if used_inpaint else "auto_repair"
                            if best_post_sl >= target_score:
                                break
                    else:
                        if strictly_improved and beats_best:
                            best_rank = cand_rank
                            best_ev = cand_ev
                            best_page_jump = cand_page_jump
                            best_bytes = cand_bytes
                            best_seed = cand_seed
                            best_params = eff_commit_params
                            best_action = "auto_repair_inpaint" if used_inpaint else "auto_repair"
                        if (
                            strictly_improved
                            and bool(cand_ev.get("passed"))
                            and not cand_ev.get("p0_flags")
                            and float(cand_ev.get("vqa_score") or 0.0) >= target_score
                        ):
                            break

                if best_params is not None:
                    # For style-only repairs (VQA already >= 90, P0=0), commit the best verified attempt
                    # (`best_post_sl >= cur_project_sl + 0.4`, already full-project diagnosed inside the loop!).
                    commit_ok = True
                    if is_style_only_repair:
                        if best_post_diag is not None and best_post_sl >= cur_project_sl + 0.4 - 1e-6:
                            cur_project_sl = best_post_sl
                            diag_cur = best_post_diag
                        else:
                            atomic_write_bytes(cur_path, cur_bytes)
                            commit_ok = False
                            self._log(
                                job_id,
                                f"质量门禁零回退保护：{pid} 画风自愈后全书 SL {cur_project_sl:.1f}→{best_post_sl:.1f} 未达 +0.4 提升，保留原图。",
                            )
                    if commit_ok:
                        if not is_style_only_repair:
                            _ensure_baseline_v1_archived(work_dir, pid, cur_path)
                            atomic_write_bytes(cur_path, best_bytes)
                        else:
                            # Archive original baseline bytes cleanly before recording new version
                            atomic_write_bytes(cur_path, cur_bytes)
                            _ensure_baseline_v1_archived(work_dir, pid, cur_path)
                            atomic_write_bytes(cur_path, best_bytes)
                        pnl.seed = best_seed
                        pnl.image_path = str(cur_path)
                        pnl.status = "generated"
                        new_vqa = float(best_ev.get("vqa_score") or 0.0)
                        pnl.qa_score = int(round(new_vqa))
                        record_panel_render(
                            work_dir,
                            pid,
                            cur_path,
                            params=best_params,
                            action=best_action,
                            provider=provider,
                            model=str(eff_defaults.get("model") or ""),
                            seed=best_seed,
                        )
                        try:
                            wb_rep = load_workbench_meta(work_dir)
                            pm_rep = wb_rep.setdefault("panels", {}).setdefault(pid, {})
                            rhist = pm_rep.setdefault("repair_history", [])
                            if isinstance(rhist, list):
                                rhist.append({
                                    "action": best_action,
                                    "vqa_before": round(base_vqa, 2),
                                    "vqa_after": round(new_vqa, 2),
                                    "seed": best_seed,
                                    "defects": list(plan.get("p0_flags") or []) + list(plan.get("p1_flags") or []),
                                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                })
                            pm_rep["qa_score"] = int(round(new_vqa))
                            _write_json(work_dir / "workbench_meta.json", wb_rep)
                        except Exception:
                            pass
                        if pid in panel_snap_map:
                            panel_snap_map[pid]["image_url"] = f"/api/workbench/projects/{project_id}/files/panels/{pid}.png?t={int(time.time() * 1000)}"
                            panel_snap_map[pid]["qa_score"] = int(round(new_vqa))
                            panel_snap_map[pid]["qa_passed"] = bool(best_ev.get("passed"))
                        repaired_panels.append({
                            "panel_id": pid,
                            "action": best_action,
                            "vqa_before": round(base_vqa, 2),
                            "vqa_after": round(new_vqa, 2),
                            "seed": best_seed,
                        })
                        self._log(job_id, f"质量门禁已提交 {pid} 优胜版本：VQA {base_vqa:.1f} → {new_vqa:.1f} (seed={best_seed})")
                else:
                    self._log(job_id, f"质量门禁零回退保护：{pid} 候选未超越基线，保留原图。")

        # Step 5: Persist manifest + Final 0-VRAM Post-Repair Polish (only if still below target) + Final Re-Audit
        (work_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        diag_mid = await asyncio.to_thread(
            _safe_diagnose_project,
            self.projects_dir,
            project_id,
            target_score=target_score,
        )
        diag_final = diag_mid
        if not diag_mid.get("ready_for_release") and not job["cancel_requested"]:
            post_polish_ids: list[str] = []
            style_below = float(diag_mid.get("style_coherence_score") or 100.0) < target_score
            for plan in (diag_mid.get("panel_plans") or []):
                pid = str(plan.get("panel_id") or "")
                if pid not in target_panel_ids or pid not in panel_obj_map:
                    continue
                pnl_dict = panel_obj_map[pid][1].model_dump(mode="json")
                if _is_faithful_sparse_redraw_panel(work_dir, manifest_dict, pnl_dict, plan):
                    continue
                if (
                    style_below
                    or float(plan.get("drift_sigma") or 0.0) >= 1.6
                    or bool(plan.get("polish_only_sufficient"))
                    or ("highlight_washout" in set(plan.get("p1_flags") or []))
                ):
                    post_polish_ids.append(pid)
            if post_polish_ids:
                try:
                    mid_sl = float(diag_mid.get("style_coherence_score") or 0.0)
                    mid_vqa = float(diag_mid.get("vqa_score") or 0.0)
                    p_res2 = await asyncio.to_thread(
                        _safe_polish_project_panels,
                        self.projects_dir,
                        project_id,
                        panel_ids=post_polish_ids,
                        recompose=False,
                    )
                    if p_res2.get("actions"):
                        diag_cand = await asyncio.to_thread(
                            _safe_diagnose_project,
                            self.projects_dir,
                            project_id,
                            target_score=target_score,
                        )
                        cand_sl = float(diag_cand.get("style_coherence_score") or 0.0)
                        cand_vqa = float(diag_cand.get("vqa_score") or 0.0)
                        if cand_sl < mid_sl - 0.05 or cand_vqa < mid_vqa:
                            await asyncio.to_thread(
                                _safe_polish_project_panels,
                                self.projects_dir,
                                project_id,
                                panel_ids=post_polish_ids,
                                revert=True,
                                recompose=False,
                            )
                            self._log(
                                job_id,
                                f"零回退保护：后置商业润色导致 Style Lock {mid_sl:.1f}→{cand_sl:.1f} / VQA {mid_vqa:.1f}→{cand_vqa:.1f}，已自动回滚。",
                            )
                        else:
                            polish_actions.extend(list(p_res2["actions"]))
                            diag_final = diag_cand
                except Exception as exc:
                    self._log(job_id, f"警告：后置商业润色跳过：{exc}")

        (work_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        return _record_gate_telemetry(diag_final)

    async def _finalize_compose(self, job_id: str, work_dir: Path) -> None:
        job = self.jobs[job_id]
        job["stage"] = "composing"
        job["stage_label"] = "正在写植嵌字、合页并导出出版级 PDF…"
        job["overall_pct"] = 94
        self._emit(job_id, "stage_change", {"stage": "composing", "label": job["stage_label"], "overall_pct": 94})
        self._log(job_id, "开始合页排版与导出出版级 PDF / 工程包…")

        result = await asyncio.to_thread(compose_project_artifacts, self.projects_dir, job["project_id"])
        job["desu_zip"] = result.get("desu_zip")
        job["pdf_url"] = result.get("pdf_url")
        for pg in job["pages"]:
            pg["status"] = "done"
            pg["progress_pct"] = 100
            pg["preview_url"] = f"/api/workbench/projects/{job['project_id']}/files/pages/page_{pg['page']:02d}.png?t={int(time.time() * 1000)}"
        job["status"] = "done"
        job["stage"] = "done"
        job["stage_label"] = "漫画生成完成！"
        job["overall_pct"] = 100
        self._log(job_id, f"全部完成！PDF：{job['pdf_url']}")
        self._emit(
            job_id,
            "job_completed",
            {
                "project_id": job["project_id"],
                "desu_zip": job["desu_zip"],
                "pdf_url": job["pdf_url"],
                "pages": job["pages"],
                "qa_summary": job.get("qa_summary"),
                "style_audit_summary": job.get("style_audit_summary"),
                "quality_gate": job.get("quality_gate"),
                "stage_label": job["stage_label"],
                "overall_pct": 100,
            },
        )

    # ========================================================================
    # Project-Centric Incremental Continuation & Specific-Page Regeneration
    # ========================================================================

    def _collect_panel_references(
        self,
        work_dir: Path,
        manifest: Any,
        pnl: Any,
        *,
        style_bible: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Collect state-aware CharRefs + Cast-Safe Master Style Anchor (512px) + Scene-Chain Anchor (384px)."""
        from .style_lock import (
            is_anchor_cast_compatible,
            is_portrait_ref_style_compatible,
            select_cast_compatible_style_anchor,
        )

        refs: list[dict[str, Any]] = []
        seen: set[str] = set()
        sb = style_bible or {}
        char_map = {c.id: c for c in (manifest.characters or [])}
        char_states = getattr(pnl, "character_states", None) or {}
        cur_panel_cids = [str(c).strip() for c in (getattr(pnl, "character_ids", None) or []) if str(c).strip()]
        pnl_role_low = str(getattr(getattr(pnl, "role", None), "value", getattr(pnl, "role", "medium")) or "medium").lower()
        prefer_portrait = pnl_role_low in ("closeup", "medium", "impact", "insert")
        for cid in cur_panel_cids:
            ch = char_map.get(cid)
            if ch is None:
                continue
            sv = str(char_states.get(cid) or "").strip()
            sv_paths = ch.state_reference_paths or {}
            sv_raw = sv_paths.get(sv) if sv else None
            turnaround_p = resolve_project_asset(work_dir, ch.reference_sheet_path, [work_dir / "references" / f"ref_{cid}.png"])
            portrait_raw = sv_paths.get("portrait") if (prefer_portrait and not sv_raw) else None
            if not portrait_raw and prefer_portrait and not sv_raw:
                auto_portrait = work_dir / "references" / f"ref_{cid}_portrait.png"
                if auto_portrait.is_file():
                    portrait_raw = str(auto_portrait)
            if portrait_raw and turnaround_p is not None and turnaround_p.is_file():
                res_port = resolve_project_asset(work_dir, str(portrait_raw), [work_dir / "references" / f"ref_{cid}_portrait.png"])
                if res_port is not None and not is_portrait_ref_style_compatible(res_port, turnaround_p):
                    portrait_raw = None
            sv_slug = re.sub(r"[^0-9A-Za-z_-]+", "_", sv).strip("_").lower() if sv else ""
            fallbacks: list[Path] = []
            if sv_slug:
                fallbacks.append(work_dir / "references" / f"ref_{cid}_{sv_slug}.png")
            if portrait_raw and prefer_portrait and not sv_raw:
                fallbacks.append(work_dir / "references" / f"ref_{cid}_portrait.png")
            fallbacks.append(work_dir / "references" / f"ref_{cid}.png")
            resolved = resolve_project_asset(work_dir, sv_raw or portrait_raw or ch.reference_sheet_path, fallbacks)
            if resolved is None:
                continue
            rstr = str(resolved)
            if rstr in seen:
                continue
            seen.add(rstr)
            refs.append(
                {
                    "name": f"{ch.name} ({sv})" if sv else ch.name,
                    "role": "character",
                    "path": rstr,
                }
            )
        # Attach Master Style Anchor ONLY if cast-compatible (pure scenery or cast subset of `cur_panel_cids`)!
        manifest_dict = manifest.model_dump(mode="json") if hasattr(manifest, "model_dump") else (manifest if isinstance(manifest, dict) else None)
        if len(refs) < 4:
            anchor_pick = select_cast_compatible_style_anchor(
                work_dir,
                manifest_dict,
                sb,
                cur_panel_cids,
                exclude_panel_id=str(getattr(pnl, "id", "") or ""),
            )
            if anchor_pick.get("path") and str(anchor_pick["path"]) not in seen:
                seen.add(str(anchor_pick["path"]))
                refs.append(
                    {
                        "name": str(anchor_pick.get("name") or f"Master Style Anchor ({Path(anchor_pick['path']).stem})"),
                        "role": "style",
                        "path": str(anchor_pick["path"]),
                        "anchor_char_ids": list(anchor_pick.get("anchor_char_ids") or []),
                    }
                )
        # Attach Previous Rendered Same-Scene Panel (`role="scene_chain"`) ONLY if cast-compatible!
        if len(refs) < 4 and bool(sb.get("enable_scene_chain_ref", True)) and getattr(pnl, "location_id", None):
            cur_loc = str(pnl.location_id)
            prev_p: Path | None = None
            prev_id = ""
            prev_cids: list[str] = []
            for pg_s in sorted(manifest.pages or [], key=lambda x: int(x.page)):
                for p_s in sorted(pg_s.panels or [], key=lambda x: int(x.index_in_page)):
                    if p_s.id == pnl.id:
                        break
                    if str(getattr(p_s, "location_id", "") or "") == cur_loc:
                        p_s_cids = [str(c).strip() for c in (getattr(p_s, "character_ids", None) or []) if str(c).strip()]
                        if not is_anchor_cast_compatible(p_s_cids, cur_panel_cids):
                            continue
                        cp = resolve_project_asset(work_dir, getattr(p_s, "image_path", None), [work_dir / "panels" / f"{p_s.id}.png"])
                        if cp is not None and cp.is_file():
                            prev_p = cp
                            prev_id = p_s.id
                            prev_cids = p_s_cids
                else:
                    continue
                break
            if prev_p is not None and str(prev_p) not in seen:
                seen.add(str(prev_p))
                refs.append(
                    {
                        "name": f"Scene Chain ({prev_id})",
                        "role": "scene_chain",
                        "path": str(prev_p),
                        "anchor_char_ids": prev_cids,
                    }
                )
        return refs

    def _compile_moss_prompt_if_needed(self, manifest: Any, pnl: Any, gen_defaults: dict[str, Any]) -> str:
        if str(gen_defaults.get("architecture") or "").lower() != "moss_image":
            return ""
        try:
            from mangaflow.director.prompt_compiler import compile_moss_panel_prompt

            return compile_moss_panel_prompt(
                pnl,
                manifest,
                width=pnl.gen_size[0],
                height=pnl.gen_size[1],
                use_json_layout=bool(gen_defaults.get("moss_use_json_layout", True)),
            )
        except Exception:
            return str(pnl.prompt_natural or "")

    def start_continue_job(
        self,
        session: aiohttp.ClientSession,
        project_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Continue generating the next N pages of an existing project, automatically inheriting all saved settings & bible."""
        work_dir = _resolve_project_dir(self.projects_dir, project_id)
        cfg = get_project_config(self.projects_dir, project_id)
        overrides = payload.get("overrides") if isinstance(payload.get("overrides"), dict) else {}
        if overrides.get("provider") and str(overrides["provider"]).strip().lower() in LEGACY_AGY_PROVIDERS:
            raise ValueError("不支持 provider='agy_image_generator'，工作台仅支持 'comfyui' 与 'external_api' 生图。")
        eff_defaults = {**cfg["generation_defaults"], **{k: v for k, v in overrides.items() if v is not None}}
        provider = coerce_provider_id(eff_defaults.get("provider"), eff_defaults)
        eff_defaults["provider"] = provider
        architecture = str(eff_defaults.get("architecture") or ("anima" if provider == "comfyui" else provider))

        pages_to_add = max(1, min(20, int(payload.get("pages_to_add") or payload.get("pages") or 2)))
        job_id = uuid.uuid4().hex[:10]
        job: dict[str, Any] = {
            "id": job_id,
            "project_id": project_id,
            "title": cfg["title"],
            "mode": "continue_pages",
            "provider": provider,
            "architecture": architecture,
            "model": str(eff_defaults.get("model") or DEFAULT_ANIMA_MODEL),
            "style": str((cfg.get("style") or {}).get("preset") or "monochrome_seinen"),
            "status": "running",
            "stage": "initializing",
            "stage_label": f"沿用项目配置，准备继续生成 {pages_to_add} 页…",
            "overall_pct": 4,
            "work_dir": str(work_dir),
            "desu_zip": None,
            "pdf_url": None,
            "pages": [],
            "logs": [],
            "events": [],
            "error": None,
            "cancel_requested": False,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self.jobs[job_id] = job
        self._emit(job_id, "job_started", {"job_id": job_id, "project_id": project_id, "title": cfg["title"], "mode": "continue_pages"})
        self._track_task(job_id, asyncio.create_task(
            self._run_project_pages_pipeline(
                job_id,
                session,
                project_id=project_id,
                work_dir=work_dir,
                action="continue",
                payload=payload,
                eff_defaults=eff_defaults,
            )
        ))
        return job

    def start_regenerate_pages_job(
        self,
        session: aiohttp.ClientSession,
        project_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Regenerate specific page(s) of an existing project using saved settings or temporary overrides."""
        work_dir = _resolve_project_dir(self.projects_dir, project_id)
        cfg = get_project_config(self.projects_dir, project_id)
        raw_pages = payload.get("pages") or []
        target_pages = sorted({int(p) for p in raw_pages if int(p) >= 1})
        if not target_pages:
            raise ValueError("请至少选择一个需要重新生成的页码 (pages)")

        overrides = payload.get("overrides") if isinstance(payload.get("overrides"), dict) else {}
        if overrides.get("provider") and str(overrides["provider"]).strip().lower() in LEGACY_AGY_PROVIDERS:
            raise ValueError("不支持 provider='agy_image_generator'，工作台仅支持 'comfyui' 与 'external_api' 生图。")
        eff_defaults = {**cfg["generation_defaults"], **{k: v for k, v in overrides.items() if v is not None}}
        provider = coerce_provider_id(eff_defaults.get("provider"), eff_defaults)
        eff_defaults["provider"] = provider
        architecture = str(eff_defaults.get("architecture") or ("anima" if provider == "comfyui" else provider))

        job_id = uuid.uuid4().hex[:10]
        job: dict[str, Any] = {
            "id": job_id,
            "project_id": project_id,
            "title": cfg["title"],
            "mode": "regenerate_pages",
            "provider": provider,
            "architecture": architecture,
            "model": str(eff_defaults.get("model") or DEFAULT_ANIMA_MODEL),
            "style": str((cfg.get("style") or {}).get("preset") or "monochrome_seinen"),
            "status": "running",
            "stage": "initializing",
            "stage_label": f"准备重新生成第 {', '.join(str(p) for p in target_pages)} 页…",
            "overall_pct": 4,
            "work_dir": str(work_dir),
            "desu_zip": None,
            "pdf_url": None,
            "pages": [],
            "logs": [],
            "events": [],
            "error": None,
            "cancel_requested": False,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self.jobs[job_id] = job
        self._emit(job_id, "job_started", {"job_id": job_id, "project_id": project_id, "title": cfg["title"], "mode": "regenerate_pages"})
        self._track_task(job_id, asyncio.create_task(
            self._run_project_pages_pipeline(
                job_id,
                session,
                project_id=project_id,
                work_dir=work_dir,
                action="regenerate",
                payload={**payload, "pages": target_pages},
                eff_defaults=eff_defaults,
            )
        ))
        return job

    def start_render_panels_job(
        self,
        session: aiohttp.ClientSession,
        project_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Step 5 decomposed renderer: render `pending` panels, specific `pages`, or specific `panel_ids`."""
        work_dir = _resolve_project_dir(self.projects_dir, project_id)
        cfg = get_project_config(self.projects_dir, project_id)
        raw_pages = [int(p) for p in (payload.get("pages") or []) if int(p) >= 1]
        raw_panel_ids = [str(x).strip() for x in (payload.get("panel_ids") or []) if str(x).strip()]
        raw_scope = str(payload.get("scope") or "").strip().lower()
        if raw_scope in ("pending", "pages", "panels"):
            scope = raw_scope
        elif raw_panel_ids:
            scope = "panels"
        elif raw_pages:
            scope = "pages"
        else:
            scope = "pending"
        if scope == "pages" and not raw_pages:
            raise ValueError("scope='pages' 需要至少提供一个页码 (pages)")
        if scope == "panels" and not raw_panel_ids:
            raise ValueError("scope='panels' 需要至少提供一个分格 ID (panel_ids)")

        overrides = payload.get("overrides") if isinstance(payload.get("overrides"), dict) else {}
        if overrides.get("provider") and str(overrides["provider"]).strip().lower() in LEGACY_AGY_PROVIDERS:
            raise ValueError("不支持 provider='agy_image_generator'，工作台仅支持 'comfyui' 与 'external_api' 生图。")
        eff_defaults = {**cfg["generation_defaults"], **{k: v for k, v in overrides.items() if v is not None}}
        provider = coerce_provider_id(eff_defaults.get("provider"), eff_defaults)
        eff_defaults["provider"] = provider
        architecture = str(eff_defaults.get("architecture") or ("anima" if provider == "comfyui" else provider))

        label = (
            f"分步绘制指定分格 ({', '.join(raw_panel_ids[:4])})…"
            if scope == "panels"
            else (
                f"分步绘制第 {', '.join(str(p) for p in raw_pages)} 页…"
                if scope == "pages"
                else "分步绘制全部待完成分格…"
            )
        )
        job_id = uuid.uuid4().hex[:10]
        job: dict[str, Any] = {
            "id": job_id,
            "project_id": project_id,
            "title": cfg["title"],
            "mode": "render_panels",
            "provider": provider,
            "architecture": architecture,
            "model": str(eff_defaults.get("model") or DEFAULT_ANIMA_MODEL),
            "style": str((cfg.get("style") or {}).get("preset") or "monochrome_seinen"),
            "status": "running",
            "stage": "initializing",
            "stage_label": label,
            "overall_pct": 4,
            "work_dir": str(work_dir),
            "desu_zip": None,
            "pdf_url": None,
            "pages": [],
            "logs": [],
            "events": [],
            "error": None,
            "cancel_requested": False,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self.jobs[job_id] = job
        self._emit(job_id, "job_started", {"job_id": job_id, "project_id": project_id, "title": cfg["title"], "mode": "render_panels"})
        self._track_task(job_id, asyncio.create_task(
            self._run_project_pages_pipeline(
                job_id,
                session,
                project_id=project_id,
                work_dir=work_dir,
                action="render_panels",
                payload={**payload, "scope": scope, "pages": raw_pages, "panel_ids": raw_panel_ids},
                eff_defaults=eff_defaults,
            )
        ))
        return job

    async def _run_project_pages_pipeline(
        self,
        job_id: str,
        session: aiohttp.ClientSession,
        *,
        project_id: str,
        work_dir: Path,
        action: str,  # "continue" | "regenerate"
        payload: dict[str, Any],
        eff_defaults: dict[str, Any],
    ) -> None:
        job = self.jobs[job_id]
        try:
            from mangaflow.core.models import ProjectManifest
            # Optionally persist overrides back into project's default config
            overrides = payload.get("overrides") if isinstance(payload.get("overrides"), dict) else {}
            if payload.get("save_overrides_as_default") and (overrides or payload.get("style_overrides")):
                cfg_patch: dict[str, Any] = {}
                if overrides:
                    cfg_patch["generation_defaults"] = overrides
                if isinstance(payload.get("style_overrides"), dict):
                    cfg_patch["style"] = payload["style_overrides"]
                update_project_config(self.projects_dir, project_id, cfg_patch)
                self._log(job_id, "已将本次覆盖参数同步保存为项目默认配置。")

            mpath = work_dir / "manifest.json"
            manifest = ProjectManifest.model_validate(normalize_legacy_manifest_dict(_read_json(mpath)))
            if isinstance(payload.get("workflow_gates"), dict):
                update_project_workflow_gates(self.projects_dir, project_id, payload["workflow_gates"])
            wb_meta = load_workbench_meta(work_dir)
            script_meta = wb_meta.setdefault("script", {})

            if action in ("continue", "render_panels"):
                for pre_gate in ("gate_3_bible", "gate_4_references", "gate_5_storyboard"):
                    do_pause, _gstate = should_pause_at_gate(work_dir, pre_gate)
                    if do_pause:
                        self._pause_job_at_gate(job_id, work_dir, manifest, pre_gate)
                        return

            target_page_objs: list[Any] = []
            panel_id_filter: set[str] | None = None
            only_pending_panels = False
            if action == "render_panels":
                scope = str(payload.get("scope") or "pending").lower()
                if scope == "panels":
                    panel_id_filter = {str(x).strip() for x in (payload.get("panel_ids") or []) if str(x).strip()}
                    target_page_objs = [
                        pg
                        for pg in sorted(manifest.pages, key=lambda x: x.page)
                        if any(p.id in panel_id_filter for p in pg.panels)
                    ]
                    if not target_page_objs:
                        raise ValueError(f"未在项目 '{project_id}' 中找到目标分格：{sorted(panel_id_filter)}")
                elif scope == "pages":
                    req_pages = {int(p) for p in (payload.get("pages") or [])}
                    target_page_objs = [pg for pg in sorted(manifest.pages, key=lambda x: x.page) if pg.page in req_pages]
                    if not target_page_objs:
                        raise ValueError(f"未在项目 '{project_id}' 中找到目标页码：{sorted(req_pages)}")
                    only_pending_panels = bool(payload.get("only_pending", False))
                else:
                    only_pending_panels = True
                    target_page_objs = [
                        pg
                        for pg in sorted(manifest.pages, key=lambda x: x.page)
                        if any(
                            resolve_project_asset(work_dir, p.image_path, [work_dir / "panels" / f"{p.id}.png"]) is None
                            for p in pg.panels
                        )
                    ]
                    if not target_page_objs:
                        # All panels already rendered — still finalize cleanly!
                        target_page_objs = sorted(manifest.pages, key=lambda x: x.page)
            elif action == "continue":
                continue_mode = str(payload.get("continue_mode") or "auto").lower()
                has_explicit_batch = (payload.get("pages_to_add") is not None) or (payload.get("pages") is not None)
                pages_to_add = max(1, min(20, int(payload.get("pages_to_add") or payload.get("pages") or 2)))
                pending_objs = [
                    pg
                    for pg in sorted(manifest.pages, key=lambda x: x.page)
                    if not (
                        pg.panels
                        and all(
                            resolve_project_asset(work_dir, p.image_path, [work_dir / "panels" / f"{p.id}.png"]) is not None
                            for p in pg.panels
                        )
                    )
                ]
                if continue_mode in ("auto", "render_pending") and pending_objs and not str(payload.get("story_excerpt") or "").strip():
                    if continue_mode == "render_pending" or bool(payload.get("resume_from_gate")) or not has_explicit_batch:
                        target_page_objs = pending_objs
                    else:
                        target_page_objs = pending_objs[:pages_to_add]
                    self._log(
                        job_id,
                        f"沿用现有分镜与人设，继续绘制待完成页面：第 {', '.join(str(p.page) for p in target_page_objs)} 页",
                    )
                else:
                    # Append new pages continuing from project script cursor (or custom story_excerpt)
                    custom_excerpt = str(payload.get("story_excerpt") or "").strip()
                    full_story = manifest.source_story or ""
                    if not full_story and script_meta.get("source_path") and Path(str(script_meta["source_path"])).is_file():
                        try:
                            from mangaflow.core.novel_loader import load_novel_text

                            full_story = load_novel_text(Path(str(script_meta["source_path"])))
                            manifest.source_story = full_story[:120000]
                        except Exception:
                            pass
                    if custom_excerpt:
                        excerpt = custom_excerpt
                    else:
                        cursor = max(0, int(script_meta.get("cursor_char_offset") or manifest.metadata.get("cursor_char_offset") or 0))
                        chunk_size = max(600, pages_to_add * 900)
                        if cursor >= len(full_story) and full_story:
                            excerpt = full_story[-min(len(full_story), chunk_size) :]
                        else:
                            excerpt = full_story[cursor : cursor + chunk_size]
                            new_cursor = min(len(full_story), cursor + len(excerpt))
                            script_meta["cursor_char_offset"] = new_cursor
                            manifest.metadata["cursor_char_offset"] = new_cursor
                            _write_json(work_dir / "workbench_meta.json", wb_meta)
                    self._log(job_id, f"沿用项目角色与画风配置，新增规划 {pages_to_add} 页分镜…")
                    target_page_objs = append_offline_novel_pages(
                        manifest,
                        pages_to_add=pages_to_add,
                        story_excerpt=excerpt or f"{manifest.title} 续篇剧情。",
                        work_dir=work_dir,
                    )
            else:
                req_pages = {int(p) for p in (payload.get("pages") or [])}
                target_page_objs = [pg for pg in sorted(manifest.pages, key=lambda x: x.page) if pg.page in req_pages]
                if not target_page_objs:
                    raise ValueError(f"在项目 '{project_id}' 中未找到指定页码: {sorted(req_pages)}")
                if payload.get("recompile_prompts"):
                    try:
                        from mangaflow.director.novel_adapter import NovelToMangaDirector

                        NovelToMangaDirector.recompile_all_prompts(manifest)
                    except Exception:
                        pass

            # Snapshot ONLY the target pages in this job for crisp live progress tracking
            pages_snap = []
            for pg in target_page_objs:
                ordered = sorted(pg.panels, key=lambda x: x.index_in_page)
                panels_snap = [
                    {
                        "id": pnl.id,
                        "index_in_page": pnl.index_in_page,
                        "role": pnl.role.value,
                        "status": "pending",
                        "step": 0,
                        "max_steps": 0,
                        "pct": 0,
                        "image_url": "",
                    }
                    for pnl in ordered
                ]
                pages_snap.append(
                    {
                        "page": pg.page,
                        "summary": pg.summary,
                        "status": "pending",
                        "total_panels": len(panels_snap),
                        "completed_panels": 0,
                        "progress_pct": 0,
                        "preview_url": f"/api/workbench/projects/{project_id}/pages/{pg.page}/preview?t={int(time.time() * 1000)}",
                        "panels": panels_snap,
                    }
                )
            job["pages"] = pages_snap
            self._emit(job_id, "manifest_ready", {"pages": pages_snap, "project_id": project_id, "title": manifest.title})

            provider = coerce_provider_id(eff_defaults.get("provider"), eff_defaults)
            architecture = str(eff_defaults.get("architecture") or "anima").lower()
            redraw_mode_id_proj = str(
                (manifest.metadata or {}).get("redraw_mode_id")
                or (manifest.metadata or {}).get("redraw_mode")
                or payload.get("redraw_mode")
                or ""
            ).strip()
            if (
                manifest.mode == "manga2manga"
                and architecture == "moss_image"
                and not eff_defaults.get("loras")
            ):
                auto_rd_loras = resolve_comic_redraw_loras(redraw_mode_id_proj, architecture="moss_image")
                if auto_rd_loras:
                    eff_defaults = {**eff_defaults, "loras": auto_rd_loras}
                    wb_meta.setdefault("defaults", {})["loras"] = auto_rd_loras
                    wb_meta.setdefault("style_bible", {})["locked_loras"] = list(auto_rd_loras)
                    _write_json(work_dir / "workbench_meta.json", wb_meta)
            auto_visual_qa = bool(
                payload["auto_visual_qa"]
                if payload.get("auto_visual_qa") is not None
                else eff_defaults.get("auto_visual_qa", True)
            )
            is_manual_single_panel = (
                action == "render_panels"
                and str(payload.get("scope") or "").lower() == "panels"
            )
            auto_quality_gate = bool(
                payload["auto_quality_gate"]
                if payload.get("auto_quality_gate") is not None
                else (False if is_manual_single_panel else eff_defaults.get("auto_quality_gate", True))
            )
            qa_scores_run: list[dict[str, Any]] = []
            # Ensure manifest.json reflects any newly appended pages before per-panel rendering & auto_visual_qa
            mpath.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
            panels_dir = work_dir / "panels"
            panels_dir.mkdir(parents=True, exist_ok=True)
            from .style_lock import load_project_style_bible

            had_anchor_before = bool(
                (load_project_style_bible(work_dir) or {}).get("master_style_anchor_path")
            )
            first_rendered_pinned = had_anchor_before

            job["stage"] = "drawing"
            job["stage_label"] = f"正在使用 {provider} ({architecture}) 绘制 {len(target_page_objs)} 页…"
            job["overall_pct"] = 18
            self._emit(job_id, "stage_change", {"stage": "drawing", "label": job["stage_label"], "overall_pct": 18})

            for pg_idx, pg in enumerate(target_page_objs):
                page_snap = job["pages"][pg_idx]
                page_snap["status"] = "drawing"
                self._emit(job_id, "page_progress", {"page": page_snap, "overall_pct": job["overall_pct"]})

                ordered_panels = sorted(pg.panels, key=lambda x: x.index_in_page)
                for pnl_idx, pnl in enumerate(ordered_panels):
                    if job["cancel_requested"]:
                        return
                    pnl_snap = page_snap["panels"][pnl_idx]
                    # Skip already-drawn panels inside a pending page during `continue` or filtered `render_panels`
                    existing_art = resolve_project_asset(work_dir, pnl.image_path, [panels_dir / f"{pnl.id}.png"])
                    if panel_id_filter is not None and pnl.id not in panel_id_filter:
                        pnl_snap["status"] = "done" if existing_art is not None else "pending"
                        pnl_snap["pct"] = 100 if existing_art is not None else 0
                        if existing_art is not None:
                            pnl_snap["image_url"] = f"/api/workbench/projects/{project_id}/files/panels/{pnl.id}.png?t={int(time.time() * 1000)}"
                        self._recalc_overall(job)
                        continue
                    if (action == "continue" or only_pending_panels) and not payload.get("force") and existing_art is not None:
                        pnl_snap["status"] = "done"
                        pnl_snap["pct"] = 100
                        pnl_snap["image_url"] = f"/api/workbench/projects/{project_id}/files/panels/{pnl.id}.png?t={int(time.time() * 1000)}"
                        self._recalc_overall(job)
                        continue

                    if (action == "regenerate" or action == "render_panels") and existing_art is not None:
                        _ensure_baseline_v1_archived(work_dir, pnl.id, existing_art)

                    pnl_snap["status"] = "drawing"
                    pnl_snap["pct"] = 5
                    job["stage_label"] = f"正在绘制第 {pg.page} 页 · 第 {pnl.index_in_page}/{len(ordered_panels)} 格 ({pnl.id})"
                    self._emit(
                        job_id,
                        "panel_progress",
                        {"page": pg.page, "panel": pnl_snap, "stage_label": job["stage_label"], "overall_pct": job["overall_pct"]},
                    )

                    from .style_lock import load_project_style_bible

                    sb_live = load_project_style_bible(work_dir, manifest.model_dump(mode="json") if hasattr(manifest, "model_dump") else None)
                    panel_refs = self._collect_panel_references(work_dir, manifest, pnl, style_bible=sb_live)
                    char_map_job = {c.id: c for c in (manifest.characters or [])}
                    panel_chars_meta = [
                        {
                            "id": cid,
                            "name": char_map_job[cid].name,
                            "gender_tag": char_map_job[cid].gender_tag,
                            "role_summary": char_map_job[cid].role_summary,
                            "age_appearance": char_map_job[cid].age_appearance,
                            "slots": char_map_job[cid].slots.model_dump(mode="json") if hasattr(char_map_job[cid].slots, "model_dump") else {},
                        }
                        for cid in (getattr(pnl, "character_ids", None) or [])
                        if cid in char_map_job
                    ]
                    # Merge per-panel workbench overrides (e.g. Step 4 edited prompts/seed/steps/loras) (QA-V2-R1-04)
                    saved_pnl = (wb_meta.get("panels") or {}).get(pnl.id) or {}
                    eff_nat = str(saved_pnl.get("prompt_natural") or pnl.prompt_natural or "")
                    eff_dan = str(saved_pnl.get("prompt_danbooru") or pnl.prompt_danbooru or "")
                    eff_neg = str(
                        saved_pnl["negative_prompt"]
                        if saved_pnl.get("negative_prompt") is not None
                        else (pnl.negative_prompt or "")
                    )
                    if saved_pnl.get("prompt_natural"):
                        pnl.prompt_natural = eff_nat
                    if saved_pnl.get("prompt_danbooru"):
                        pnl.prompt_danbooru = eff_dan
                    if saved_pnl.get("negative_prompt") is not None:
                        pnl.negative_prompt = eff_neg

                    has_custom_nat = bool(str(saved_pnl.get("prompt_natural") or "").strip())
                    # Respect user's Step 4 / Inspector custom prompt_natural verbatim on MOSS-Image instead of overwriting with auto JSON (QA-V2-R1-04)
                    moss_json_prompt = "" if has_custom_nat else self._compile_moss_prompt_if_needed(manifest, pnl, eff_defaults)
                    saved_seed = saved_pnl.get("seed")
                    explicit_seed = (
                        int(saved_seed)
                        if (saved_seed is not None and int(saved_seed) > 0)
                        else (int(pnl.seed) if int(pnl.seed or 0) > 0 else -1)
                    )
                    seed_val = (
                        -1
                        if action == "regenerate" and payload.get("randomize_seed", True)
                        else explicit_seed
                    )
                    panel_ov_keys = (
                        "model", "loras", "steps", "cfg", "sampler_name", "scheduler",
                        "clip_name", "clip_device", "vae_name", "vae_tiled", "denoise",
                        "api_type", "base_url", "api_key", "protocol",
                        *DEFAULT_BG_DEDETAIL_SETTINGS.keys(),
                    )
                    panel_overrides = {
                        k: saved_pnl[k]
                        for k in panel_ov_keys
                        if k in saved_pnl and saved_pnl[k] is not None
                    }
                    eff_w = int(saved_pnl.get("width") or pnl.gen_size[0])
                    eff_h = int(saved_pnl.get("height") or pnl.gen_size[1])
                    if (
                        architecture == "moss_image"
                        and not saved_pnl.get("width")
                        and not saved_pnl.get("height")
                        and pnl.rect
                        and len(pnl.rect) >= 4
                        and pnl.rect[2] > 0
                        and pnl.rect[3] > 0
                    ):
                        rect_ar = float(pnl.rect[2]) / float(pnl.rect[3])
                        gen_ar = float(eff_w) / max(1.0, float(eff_h))
                        if eff_h < 704 or gen_ar > 2.22 or max(gen_ar / rect_ar, rect_ar / gen_ar) > 1.16:
                            eff_w, eff_h = pick_moss_panel_size(pnl.rect[2], pnl.rect[3])
                            pnl.gen_size = (eff_w, eff_h)
                    explicit_job_overrides = {
                        k: v for k, v in overrides.items() if v is not None
                    }
                    panel_params = {
                        **eff_defaults,
                        **panel_overrides,
                        **explicit_job_overrides,
                        "panel_id": pnl.id,
                        "role": pnl.role.value,
                        "gaze_direction": str(getattr(pnl, "gaze_direction", "looking at another") or "looking at another"),
                        "has_dialogue": any(
                            getattr(getattr(t, "kind", None), "value", str(getattr(t, "kind", ""))) in ("speech", "shout", "whisper")
                            for t in (pnl.texts or [])
                        ),
                        "width": eff_w,
                        "height": eff_h,
                        "aspect_ratio": pnl.aspect_ratio,
                        "seed": seed_val,
                        "prompt_natural": eff_nat,
                        "prompt_danbooru": eff_dan,
                        "moss_json_prompt": moss_json_prompt,
                        "negative_prompt": eff_neg,
                        "redraw_mode": pnl.redraw_mode.value,
                        "style_prompt_natural": str(getattr(manifest.style, "style_prompt_natural", "") or ""),
                        "style_tags_danbooru": str(getattr(manifest.style, "style_tags_danbooru", "") or ""),
                        "style_negative_prompt": str(getattr(manifest.style, "style_negative_prompt", "") or ""),
                        "is_anime_like": bool(getattr(manifest.style, "is_anime_like", True)),
                        "redraw_mode_id": str(
                            (manifest.metadata or {}).get("redraw_mode_id")
                            or (manifest.metadata or {}).get("redraw_mode")
                            or ""
                        ),
                        "scene_environment_lock": _resolve_scene_environment_lock(manifest, pnl),
                        "beat_summary": str(getattr(pnl, "beat_summary", "") or ""),
                        "mode": "t2i",
                        "references": panel_refs,
                        "character_ids": list(getattr(pnl, "character_ids", None) or []),
                        "characters_meta": panel_chars_meta,
                        "style_bible": sb_live,
                        "api_key": str(payload.get("api_key") or eff_defaults.get("api_key") or ""),
                    }
                    src_bytes = _bind_render_panel(
                        work_dir, manifest, pg, pnl, panel_params,
                        explicit_job_overrides.get("denoise", panel_overrides.get("denoise")),
                    )

                    async def _on_step(step_info: dict[str, Any], _pg=pg.page, _ps=page_snap, _pn=pnl_snap) -> None:
                        _pn["step"] = step_info.get("step", 0)
                        _pn["max_steps"] = step_info.get("max_steps", 0)
                        _pn["pct"] = max(5, min(95, int(step_info.get("pct") or 0)))
                        self._recalc_overall(job)
                        self._emit(
                            job_id,
                            "panel_progress",
                            {"page": _pg, "panel": _pn, "page_pct": _ps["progress_pct"], "overall_pct": job["overall_pct"]},
                        )

                    if provider == "external_api":
                        raw_png, actual_seed = await run_external_api_generation(
                            session,
                            panel_params,
                            source_image_bytes=src_bytes,
                            reference_paths=[r["path"] for r in panel_refs if r.get("path")],
                        )
                    else:
                        raw_png, actual_seed = await self._render_comfy_panel(
                            job_id, session, str(payload.get("comfy_url") or self.comfy_url),
                            panel_params, src_bytes, pnl.redraw_layout_mode, _on_step,
                        )

                    out_img = panels_dir / f"{pnl.id}.png"
                    atomic_write_bytes(out_img, normalize_panel_output(raw_png, panel_params["monochrome"]))
                    pnl.image_path = str(out_img)
                    pnl.seed = actual_seed
                    pnl.status = "generated"
                    record_panel_render(
                        work_dir,
                        pnl.id,
                        out_img,
                        params=panel_params,
                        action="regenerate" if action == "regenerate" else "continue",
                        provider=provider,
                        model=str(eff_defaults.get("model") or ""),
                        seed=actual_seed,
                    )

                    if not first_rendered_pinned:
                        try:
                            mpath.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
                            anc_res = await asyncio.to_thread(
                                _safe_ensure_style_anchor,
                                self.projects_dir,
                                project_id,
                                prefer_low_cast=True,
                                refresh_if_better=False,
                            )
                            if anc_res.get("anchor_panel_id"):
                                first_rendered_pinned = True
                                self._log(job_id, f"已自动锁定画风锚点：{anc_res['anchor_panel_id']}")
                        except Exception:
                            pass

                    pnl_snap["status"] = "done"
                    pnl_snap["pct"] = 100
                    pnl_snap["image_url"] = f"/api/workbench/projects/{project_id}/files/panels/{pnl.id}.png?t={int(time.time() * 1000)}"
                    if auto_visual_qa:
                        try:
                            qa_rep = await inspect_panel_visual_consistency(
                                session=None,
                                projects_dir=self.projects_dir,
                                project_id=project_id,
                                panel_id=pnl.id,
                                audit_scope="full",
                                persist_qa=True,
                            )
                            pnl.qa_score = qa_rep["score"]
                            pnl.qa_feedback = qa_rep["summary"]
                            pnl_snap["qa_score"] = qa_rep["score"]
                            pnl_snap["qa_domain_scores"] = qa_rep["domain_scores"]
                            pnl_snap["qa_passed"] = qa_rep["passed"]
                            qa_scores_run.append(
                                {"panel_id": pnl.id, "score": qa_rep["score"], "passed": qa_rep["passed"]}
                            )
                            self._log(
                                job_id,
                                f"第 {pg.page} 页 · {pnl.id} 四维自动质检：{qa_rep['score']} 分 ({'通过' if qa_rep['passed'] else '待精修'})",
                            )
                        except Exception as qa_exc:
                            self._log(job_id, f"警告：{pnl.id} 四维自动质检跳过：{qa_exc}")
                    page_snap["preview_url"] = f"/api/workbench/projects/{project_id}/pages/{pg.page}/preview?t={int(time.time() * 1000)}"
                    self._recalc_overall(job)
                    self._log(job_id, f"第 {pg.page} 页 · {pnl.id} 绘制完成 (seed={actual_seed})")
                    self._emit(
                        job_id,
                        "panel_completed",
                        {"page": page_snap, "panel": pnl_snap, "overall_pct": job["overall_pct"]},
                    )

                page_snap["status"] = "done"
                page_snap["progress_pct"] = 100
                self._emit(job_id, "page_completed", {"page": page_snap, "overall_pct": job["overall_pct"]})

                if pg_idx == 0 and not had_anchor_before and len(ordered_panels) > 1:
                    try:
                        mpath.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
                        await asyncio.to_thread(
                            _safe_ensure_style_anchor,
                            self.projects_dir,
                            project_id,
                            prefer_low_cast=True,
                            refresh_if_better=True,
                        )
                    except Exception:
                        pass

                if action in ("continue", "render_panels") and int(pg.page) == 1 and pg_idx < len(target_page_objs) - 1:
                    do_pause_p1, _gstate_p1 = should_pause_at_gate(work_dir, "gate_6_page1_anchor")
                    if do_pause_p1:
                        try:
                            rebuild_scene_from_manifest(self.projects_dir, project_id, int(pg.page))
                        except Exception:
                            pass
                        self._pause_job_at_gate(job_id, work_dir, manifest, "gate_6_page1_anchor")
                        return

            if qa_scores_run:
                job["qa_summary"] = {
                    "average_score": int(round(sum(x["score"] for x in qa_scores_run) / len(qa_scores_run))),
                    "panels_audited": len(qa_scores_run),
                    "flagged_panels": [x["panel_id"] for x in qa_scores_run if not x["passed"]],
                }
            mpath.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
            if auto_quality_gate and not job["cancel_requested"]:
                await self._run_auto_quality_gate(
                    job_id,
                    session,
                    work_dir,
                    manifest,
                    target_page_objs,
                    payload,
                    eff_defaults,
                    allow_anchor_refresh=(not had_anchor_before),
                )
            for pg in target_page_objs:
                try:
                    rebuild_scene_from_manifest(self.projects_dir, project_id, int(pg.page))
                except Exception:
                    pass
            await self._finalize_compose(job_id, work_dir)
        except asyncio.CancelledError:
            job["status"] = "cancelled"
            job["stage_label"] = "任务已中止"
            self._emit(job_id, "job_cancelled", {"status": "cancelled", "stage_label": job["stage_label"]})
        except Exception as exc:
            job["status"] = "failed"
            job["error"] = str(exc)
            job["stage_label"] = f"生成失败：{exc}"
            self._log(job_id, f"生成失败：{exc}")
            self._emit(job_id, "job_failed", {"error": str(exc), "stage_label": job["stage_label"]})
        finally:
            if job.get("provider") == "comfyui":
                self._schedule_vram_release_if_idle(session, str(payload.get("comfy_url") or self.comfy_url))

    def start_animatic_mp4_job(self, project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Start a tracked Zero-VRAM real MP4 Dynamic Animatic + AI Voiceover export job."""
        pdir = _resolve_project_dir(self.projects_dir, project_id)
        manifest = _read_json(pdir / "manifest.json")
        if not isinstance(manifest, dict):
            raise FileNotFoundError(f"manifest.json not found in {project_id}")

        job_id = uuid.uuid4().hex[:10]
        aspect = "9:16" if str(payload.get("aspect") or "16:9").strip() == "9:16" else "16:9"
        resolution = "1080p" if str(payload.get("resolution") or "720p").strip() == "1080p" else "720p"
        lang = str(payload.get("lang") or payload.get("language") or "").strip() or None

        job: dict[str, Any] = {
            "id": job_id,
            "job_id": job_id,
            "project_id": project_id,
            "title": str(manifest.get("title") or project_id),
            "mode": "animatic_mp4",
            "provider": "cpu_ffmpeg",
            "architecture": "zero_vram",
            "model": "gflow-edge-tts+libx264",
            "aspect": aspect,
            "resolution": resolution,
            "render_mode": "panel_cinematic" if str(payload.get("render_mode") or "living_manga").strip().lower() == "panel_cinematic" else "living_manga",
            "lang": lang or "zh",
            "status": "running",
            "stage": "tts",
            "stage_label": "正在准备动态漫画 MP4 导出…",
            "progress": 2,
            "overall_pct": 2,
            "current_beat": 0,
            "total_beats": 0,
            "mp4_url": None,
            "mp4_path": None,
            "srt_url": None,
            "srt_path": None,
            "mp4_size_bytes": 0,
            "duration_sec": 0.0,
            "tts_beats_synthesized": 0,
            "gflow_clips_used": 0,
            "pages": [],
            "logs": [],
            "events": [],
            "error": None,
            "cancel_requested": False,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self.jobs[job_id] = job
        self._emit(job_id, "job_started", {"job_id": job_id, "project_id": project_id, "mode": "animatic_mp4"})
        self._track_task(job_id, asyncio.create_task(self._run_animatic_mp4_job(job_id, project_id, payload)))
        return job

    async def _run_animatic_mp4_job(self, job_id: str, project_id: str, payload: dict[str, Any]) -> None:
        from .animatic_video import render_project_animatic_mp4_sync

        job = self.jobs[job_id]
        loop = asyncio.get_running_loop()

        def _on_progress(info: dict[str, Any]) -> None:
            def _apply() -> None:
                job["stage"] = str(info.get("stage") or job["stage"])
                job["stage_label"] = str(info.get("stage_label") or job["stage_label"])
                job["progress"] = int(info.get("progress") or 0)
                job["overall_pct"] = int(info.get("overall_pct") or job["progress"])
                job["current_beat"] = int(info.get("current_beat") or 0)
                job["total_beats"] = int(info.get("total_beats") or 0)
                if info.get("eta_sec") is not None:
                    job["eta_sec"] = int(info["eta_sec"])
                if info.get("elapsed_sec") is not None:
                    job["elapsed_sec"] = float(info["elapsed_sec"])
                self._emit(job_id, "job_progress", dict(info))
            try:
                loop.call_soon_threadsafe(_apply)
            except Exception:
                pass

        try:
            res = await asyncio.to_thread(
                render_project_animatic_mp4_sync,
                self.projects_dir,
                project_id,
                aspect=str(payload.get("aspect") or "16:9"),
                resolution=str(payload.get("resolution") or "720p"),
                fps=int(payload.get("fps") or 24),
                lang=str(payload.get("lang") or payload.get("language") or "").strip() or None,
                page_start=int(payload["page_start"]) if payload.get("page_start") is not None else None,
                page_end=int(payload["page_end"]) if payload.get("page_end") is not None else None,
                enable_tts=bool(payload.get("enable_tts", True)),
                enable_sfx=bool(payload.get("enable_sfx", True)),
                tts_provider=str(payload.get("tts_provider") or "edge"),
                burn_subtitles=bool(payload.get("burn_subtitles", True)),
                use_gflow_clips=bool(payload.get("use_gflow_clips", True)),
                bgm_path=str(payload.get("bgm_path") or ""),
                bgm_preset=str(payload.get("bgm_preset") or ""),
                bgm_volume=float(payload["bgm_volume"]) if payload.get("bgm_volume") is not None else 0.25,
                duck_music=bool(payload.get("duck_music", True)),
                render_mode=str(payload.get("render_mode") or "living_manga"),
                auto_pick_hero_panels=bool(payload.get("auto_pick_hero_panels", True)),
                voice_overrides=payload.get("voice_overrides") if isinstance(payload.get("voice_overrides"), dict) else None,
                on_progress=_on_progress,
                is_cancelled=lambda: bool(job.get("cancel_requested")),
            )
            job.update(
                {
                    "status": "done",
                    "stage": "done",
                    "stage_label": "动态漫画 MP4 导出完成！",
                    "progress": 100,
                    "overall_pct": 100,
                    "mp4_url": res["mp4_url"],
                    "mp4_path": res["mp4_path"],
                    "mp4_filename": res["mp4_filename"],
                    "mp4_size_bytes": res["mp4_size_bytes"],
                    "srt_url": res["srt_url"],
                    "srt_path": res["srt_path"],
                    "srt_filename": res["srt_filename"],
                    "duration_sec": res["duration_sec"],
                    "total_beats": res["total_beats"],
                    "current_beat": res["total_beats"],
                    "pages_included": res.get("pages_included") or [],
                    "tts_beats_synthesized": res["tts_beats_synthesized"],
                    "gflow_clips_used": res["gflow_clips_used"],
                    "sfx_cues_used": int(res.get("sfx_cues_used") or 0),
                    "archetypes_used": res.get("archetypes_used") or {},
                    "render_mode": res["render_mode"],
                    "living_panels_animated": res["living_panels_animated"],
                    "aspect": res["aspect"],
                    "resolution": res["resolution"],
                    "lang": res["lang"],
                    "bgm_preset": res.get("bgm_preset") or "",
                    "result": res,
                }
            )
            self._log(job_id, f"MP4 导出完成：{res['mp4_filename']} ({res['mp4_size_bytes'] // 1024} KB, {res['duration_sec']}s)")
            self._emit(job_id, "job_completed", {"status": "done", "result": res})
        except asyncio.CancelledError:
            job["status"] = "cancelled"
            job["stage_label"] = "MP4 导出任务已中止"
            self._emit(job_id, "job_cancelled", {"status": "cancelled", "stage_label": job["stage_label"]})
        except Exception as exc:
            job["status"] = "failed"
            job["error"] = str(exc)
            job["stage_label"] = f"MP4 导出失败：{exc}"
            self._log(job_id, f"MP4 导出失败：{exc}")
            self._emit(job_id, "job_failed", {"error": str(exc), "stage_label": job["stage_label"]})
