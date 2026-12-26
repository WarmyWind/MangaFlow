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
    bind_panel_source,
    normalize_panel_output,
    pick_moss_panel_size,
    record_panel_render,
    run_comfyui_bg_dedetail,
    run_comfyui_generation,
    run_external_api_generation,
)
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
        if not (moss and source and params.get("_moss_source_edit") and layout != "recompose"):
            return original

        def measure(png: bytes) -> dict[str, Any]:
            output = normalize_panel_output(png, params["monochrome"])
            with Image.open(io.BytesIO(source)) as src, Image.open(io.BytesIO(output)) as image:
                return compare_source_structure(src, image, {"redraw_layout_mode": layout})

        try:
            first = measure(original[0])
            if (first.get("source_status") != "compared" or not first.get("source_mismatch")
                    or first["source_corr"] >= 0.45 or self.jobs[job_id].get("cancel_requested")):
                return original
            score = first["source_corr"]
            self._log(job_id, f"{pid} source_structure_mismatch，source_corr={score:.4f}，尝试一次 VAEEncode 重绘（denoise=0.72）")
            retry = {**params, "seed": original[1], "denoise": 0.72, "_moss_structure_retry": True}
            candidate = await generate(retry)
            new_score = measure(candidate[0])["source_corr"]
            improved = new_score > score
            self._log(job_id, f"{pid} source_corr {score:.4f} → {new_score:.4f}，保留{'重试版' if improved else '首版'}")
            if improved:
                params["denoise"] = retry["denoise"]
                return candidate
        except Exception as exc:
            self._log(job_id, f"{pid} 源图对比或重试失败，保留首版：{exc}")
        return original

    def shutdown(self) -> None:
        self.vram_scheduler.cancel()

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

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        return self.jobs.get(job_id)

    def list_jobs(self) -> list[dict[str, Any]]:
        return sorted(self.jobs.values(), key=lambda j: j.get("created_at", ""), reverse=True)

    def cancel_job(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if not job:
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
            "status": "running",  # running | done | failed | cancelled
            "stage": "initializing",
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
        self._tasks[job_id] = asyncio.create_task(self._run_pipeline(job_id, session, payload, work_dir))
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
                for page in planned.pages:
                    for panel in page.panels:
                        if not panel.redraw_source_path:
                            raise ValueError(f"Missing source crop for {panel.id}")
                        crop = Path(panel.redraw_source_path)
                        clean = crop.with_stem(crop.stem + "_clean")
                        clean.write_bytes(clean_redraw_source(crop))
                        panel.redraw_source_path = str(clean)
                        bindings[panel.id] = {"raw_panel_path": str(crop), "source_panel_path": str(clean)}
                planned.metadata.update(source_panels=bindings, redraw_mode=payload.get("redraw_mode", eff_rm))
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
                "loras": payload.get("loras") or [],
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
                "auto_visual_qa": bool(payload.get("auto_visual_qa", False)),
            }
            auto_visual_qa = bool(payload.get("auto_visual_qa", False))
            qa_scores_run: list[dict[str, Any]] = []
            src_path_str = str(payload.get("source_path") or "").strip()
            init_cursor = len(manifest.source_story or "") if not src_path_str else min(len(manifest.source_story or ""), int(payload.get("max_chars") or 3000))
            _write_json(
                work_dir / "workbench_meta.json",
                {
                    "defaults": gen_defaults,
                    "script": {
                        "source_path": src_path_str,
                        "cursor_char_offset": init_cursor,
                        "cursor_chapter": payload.get("chapter"),
                    },
                    "panels": {},
                },
            )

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
                        if (gh < 680 and rect_ar < 2.25) or max(gen_ar / rect_ar, rect_ar / gen_ar) > 1.16:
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
                        "redraw_mode": pnl.redraw_mode.value,
                        "mode": "t2i",
                        "references": panel_refs,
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

            if qa_scores_run:
                job["qa_summary"] = {
                    "average_score": int(round(sum(x["score"] for x in qa_scores_run) / len(qa_scores_run))),
                    "panels_audited": len(qa_scores_run),
                    "flagged_panels": [x["panel_id"] for x in qa_scores_run if not x["passed"]],
                }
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
        self._tasks[job_id] = asyncio.create_task(
            self._run_project_pages_pipeline(
                job_id,
                session,
                project_id=project_id,
                work_dir=work_dir,
                action="continue",
                payload=payload,
                eff_defaults=eff_defaults,
            )
        )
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
        self._tasks[job_id] = asyncio.create_task(
            self._run_project_pages_pipeline(
                job_id,
                session,
                project_id=project_id,
                work_dir=work_dir,
                action="regenerate",
                payload={**payload, "pages": target_pages},
                eff_defaults=eff_defaults,
            )
        )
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
        self._tasks[job_id] = asyncio.create_task(
            self._run_project_pages_pipeline(
                job_id,
                session,
                project_id=project_id,
                work_dir=work_dir,
                action="render_panels",
                payload={**payload, "scope": scope, "pages": raw_pages, "panel_ids": raw_panel_ids},
                eff_defaults=eff_defaults,
            )
        )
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
            wb_meta = load_workbench_meta(work_dir)
            script_meta = wb_meta.setdefault("script", {})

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
            auto_visual_qa = bool(
                payload["auto_visual_qa"]
                if payload.get("auto_visual_qa") is not None
                else eff_defaults.get("auto_visual_qa", False)
            )
            qa_scores_run: list[dict[str, Any]] = []
            # Ensure manifest.json reflects any newly appended pages before per-panel rendering & auto_visual_qa
            mpath.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
            panels_dir = work_dir / "panels"
            panels_dir.mkdir(parents=True, exist_ok=True)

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
                        if (eff_h < 680 and rect_ar < 2.25) or max(gen_ar / rect_ar, rect_ar / gen_ar) > 1.16:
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

            if qa_scores_run:
                job["qa_summary"] = {
                    "average_score": int(round(sum(x["score"] for x in qa_scores_run) / len(qa_scores_run))),
                    "panels_audited": len(qa_scores_run),
                    "flagged_panels": [x["panel_id"] for x in qa_scores_run if not x["passed"]],
                }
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
        self._tasks[job_id] = asyncio.create_task(self._run_animatic_mp4_job(job_id, project_id, payload))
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
