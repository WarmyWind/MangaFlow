"""AIOHTTP application factory & routes for MangaFlowStudio Core Daemon (Static Frontend + REST + SSE + WebSocket + Command Bus)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import uuid
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import WSMsgType, web

from . import FRONTEND_DIST, WORKSPACE_ROOT, __version__
from .animatic import build_animatic_timeline
from .animatic_video import (
    GflowBusyError,
    auto_populate_living_panels,
    compute_page_audio_waveform,
    get_animatic_living_panels,
    get_animatic_voice_cast,
    get_gflow_status,
    list_animatic_clips,
    set_animatic_living_panel,
    set_animatic_voice_cast,
    upgrade_beat_gflow_video,
)
from .bgm_studio import (
    compute_page_ambient_palette,
    compute_project_studio_telemetry,
    ensure_bgm_preset_mp3,
    export_project_share_poster,
    list_bgm_presets,
)
from .commercial_polish import polish_project_panels
from .living_layers import ensure_panel_25d_layers
from .sfx_studio import ensure_comic_sfx_mp3, list_comic_sfx_presets
from .style_lock import (
    audit_project_style_coherence,
    get_project_style_lock,
    harmonize_project_scene_tone,
    update_project_style_lock,
)
from .style_template_library import (
    apply_style_template_to_project,
    clone_style_template,
    create_style_template,
    delete_style_template,
    get_style_template,
    get_style_template_preview_path,
    list_style_templates,
    save_style_template_from_project,
    save_style_template_preview,
    update_style_template,
)
from .workflow_protocol import (
    build_workflow_guide,
    load_project_workflow_gates,
    update_project_workflow_gates,
)
from .character_templates import (
    add_template_reference_image,
    apply_template_to_project,
    compile_template_prompt,
    create_character_template,
    delete_character_template,
    delete_template_reference_image,
    get_character_template,
    get_template_image_path,
    list_character_templates,
    regenerate_template_image,
    search_character_templates,
    set_primary_template_image,
    update_character_template,
)
from .commands import (
    WorkbenchCommandBus,
    export_gemini_tools,
    export_mcp_tools,
    export_openai_tools,
)
from .continuity_engine import lint_and_suggest_drift_clean
from .doctor import run_studio_doctor
from .event_bus import WorkbenchEventHub
from .font_registry import (
    get_default_lettering_fonts,
    get_font_file_path,
    get_font_mime_type,
    get_public_fonts_catalog,
)
from .job_manager import WorkbenchJobManager
from .localization import (
    get_project_localization_status,
    localize_project_pages,
    set_project_active_language,
    update_bubble_translation,
)
from .lora_hub import (
    LoraDownloadManager,
    fetch_cached_preview,
    get_lora_hub_config,
    make_ssl_context,
    recommend_loras,
    resolve_comfy_loras_dir,
    search_civitai_loras,
    search_huggingface_loras,
    update_lora_hub_config,
)
from .models_catalog import (
    discover_workspace_sources,
    fetch_comfyui_catalog,
    get_backend_capabilities,
    get_style_presets_catalog,
    get_templates_catalog,
)
from .panel_ops import (
    BG_DEDETAIL_PARAM_KEYS,
    ComfyConnectionError,
    _decode_data_url,
    apply_panel_bg_dedetail,
    execute_panel_operation,
)
from .pipeline_steps import (
    bind_location_reference,
    get_pipeline_status,
    list_page_templates_with_slots,
    run_bg_dedetail_postprocess,
    run_step_bible_extract,
    run_step_continuity_audit,
    run_step_export,
    run_step_postprocess,
    run_step_prompts_compile,
    run_step_qa_validate,
    run_step_ref_generate,
    run_step_storyboard_plan,
    update_storyboard_page,
)
from .pro_presets import (
    apply_pro_preset_to_project,
    list_comic_redraw_modes,
    list_director_chips,
    list_pro_presets,
    list_starter_stories,
)
from .project_service import (
    IncompleteArtwork,
    _resolve_project_dir,
    apply_director_chips_to_panel,
    bind_character_reference,
    compare_panel_versions,
    compose_project_artifacts,
    create_project,
    export_project_collector_bundle,
    export_project_publishing_suite,
    get_panel_generation_params,
    get_project_config,
    get_project_detail,
    get_project_source_pages_info,
    list_all_projects,
    reletter_project_offline,
    render_live_page_preview_bytes,
    resolve_project_source_page,
    rollback_panel_version,
    save_edited_page_png,
    save_workbench_panel_params,
    update_project_config,
    update_project_style_overrides,
)
from .scene_store import (
    SceneRevisionConflict,
    add_page_sticker,
    apply_layout_template_to_page,
    apply_project_lettering_font,
    apply_smart_bubbles_to_page,
    build_canvas_scene_payload,
    delete_page_sticker,
    load_page_scene,
    rebuild_scene_from_manifest,
    save_page_scene,
    set_panel_fx,
    swap_page_panels,
    update_page_style,
)
from .upload_service import (
    ALLOWED_NOVEL_EXTS,
    handle_multipart_upload,
    inspect_comic_source,
    inspect_novel_source,
    render_comic_source_page_thumbnail,
    resolve_source_path,
)
from .visual_fx import (
    list_sfx_and_fx_presets,
    normalize_panel_fx_layers,
    normalize_sticker,
)
from .visual_qa_agent import (
    inspect_page_visual_consistency,
    inspect_panel_visual_consistency,
    inspect_project_visual_consistency,
    repair_page_defects,
    repair_panel_defects,
)
from .vram_manager import (
    get_vram_status,
    release_vram,
    set_vram_policy,
)

LOGGER = logging.getLogger("mangaflow_studio.routes")

KEY_COMFY_URL = web.AppKey("comfy_url", str)
KEY_PROJECTS_DIR = web.AppKey("projects_dir", Path)
KEY_DAEMON_TOKEN = web.AppKey("daemon_token", str)
KEY_DAEMON_MODE = web.AppKey("daemon_mode", str)
KEY_FRONTEND_DIST = web.AppKey("frontend_dist", Path)
KEY_SESSION = web.AppKey("session", aiohttp.ClientSession)
KEY_JOB_MANAGER = web.AppKey("wb_job_manager", WorkbenchJobManager)
KEY_EVENT_HUB = web.AppKey("wb_event_hub", WorkbenchEventHub)
KEY_COMMAND_BUS = web.AppKey("wb_command_bus", WorkbenchCommandBus)
KEY_LORA_DOWNLOADER = web.AppKey("wb_lora_downloader", LoraDownloadManager)
KEY_SHUTDOWN_CB = web.AppKey("wb_shutdown_cb", Any)


def _no_cache_json(payload: Any, status: int = 200) -> web.Response:
    return web.json_response(payload, status=status, headers={"Cache-Control": "no-store"})


def _json_error(message: str, status: int) -> web.Response:
    return _no_cache_json({"error": message}, status=status)


def _check_origin(request: web.Request) -> None:
    origin = request.headers.get("Origin")
    if origin and origin != f"{request.scheme}://{request.host}":
        raise web.HTTPForbidden(
            text=json.dumps({"error": "Cross-origin studio request denied."}),
            content_type="application/json",
        )


def _check_ipc_auth(request: web.Request) -> None:
    """Protect WebSocket & mutating Daemon routes: require valid Bearer/query token OR exact same-origin Origin."""
    _check_origin(request)
    expected_token = str(request.app.get(KEY_DAEMON_TOKEN, ""))
    if not expected_token:
        return
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Bearer "):
        provided = auth[7:].strip()
        if secrets.compare_digest(provided, expected_token):
            return
        raise web.HTTPUnauthorized(
            text=json.dumps({"error": "Invalid daemon Bearer token."}),
            content_type="application/json",
        )
    qtok = request.query.get("token", "")
    if qtok:
        if secrets.compare_digest(qtok, expected_token):
            return
        raise web.HTTPUnauthorized(
            text=json.dumps({"error": "Invalid daemon query token."}),
            content_type="application/json",
        )
    origin = request.headers.get("Origin", "")
    expected_origin = f"{request.scheme}://{request.host}"
    if origin and origin == expected_origin:
        return
    raise web.HTTPUnauthorized(
        text=json.dumps({"error": "Missing daemon Bearer token or exact same-origin header."}),
        content_type="application/json",
    )


async def _read_json_body(request: web.Request, *, allow_empty: bool = False) -> dict[str, Any]:
    raw = await request.text()
    if not raw.strip():
        if allow_empty:
            return {}
        raise web.HTTPBadRequest(
            text=json.dumps({"error": "Request body must be a JSON object."}),
            content_type="application/json",
        )
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, ValueError) as exc:
        raise web.HTTPBadRequest(
            text=json.dumps({"error": f"Invalid JSON body: {exc}"}),
            content_type="application/json",
        ) from exc
    if not isinstance(parsed, dict):
        raise web.HTTPBadRequest(
            text=json.dumps({"error": "JSON body must be an object."}),
            content_type="application/json",
        )
    return parsed


# ============================================================================
# Daemon Discovery, WebSocket & Unified Command Bus Routes
# ============================================================================

async def wb_health(request: web.Request) -> web.Response:
    """Unauthenticated lightweight health check for Tauri 2 sidecar & local probes."""
    return _no_cache_json(
        {
            "status": "ok",
            "studio": "MangaFlowStudio",
            "version": __version__,
            "pid": os.getpid(),
            "mode": request.app.get(KEY_DAEMON_MODE, "server"),
        }
    )


async def wb_daemon_shutdown(request: web.Request) -> web.Response:
    """Graceful shutdown hook for Tauri 2 / desktop shell: best-effort ComfyUI VRAM release + loop stop."""
    _check_ipc_auth(request)
    vram_res = await release_vram(request.app[KEY_COMFY_URL], session=request.app[KEY_SESSION], timeout=2.0)
    cb = request.app.get(KEY_SHUTDOWN_CB)
    if callable(cb):
        asyncio.get_running_loop().call_later(0.08, cb)
    return _no_cache_json({"ok": True, "status": "shutting_down", "vram_released": bool(vram_res.get("comfyui_unloaded"))})


async def wb_daemon_ping(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
    return _no_cache_json(
        {
            "status": "ok",
            "studio": "MangaFlowStudio",
            "version": __version__,
            "pid": os.getpid(),
            "mode": request.app.get(KEY_DAEMON_MODE, "server"),
            "ws_clients": hub.client_count,
            "projects_dir": str(request.app[KEY_PROJECTS_DIR]),
        }
    )


async def wb_websocket(request: web.Request) -> web.WebSocketResponse:
    """Bidirectional local WebSocket channel pushing AI/CLI/MCP changes live to Desktop canvas."""
    _check_ipc_auth(request)
    ws = web.WebSocketResponse(heartbeat=25, max_msg_size=32 * 1024 * 1024)
    await ws.prepare(request)

    hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
    hub.register(ws)
    try:
        await ws.send_str(
            json.dumps(
                {
                    "type": "connected",
                    "origin": "daemon",
                    "data": {
                        "studio": "MangaFlowStudio",
                        "version": __version__,
                        "pid": os.getpid(),
                        "mode": request.app.get(KEY_DAEMON_MODE, "server"),
                        "ws_clients": hub.client_count,
                    },
                },
                ensure_ascii=False,
            )
        )
        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                try:
                    data = json.loads(msg.data)
                    if data.get("type") == "ping":
                        await ws.send_str(json.dumps({"type": "pong"}))
                except Exception:
                    pass
            elif msg.type == WSMsgType.ERROR:
                break
    finally:
        hub.unregister(ws)
    return ws


async def wb_tools_schema(request: web.Request) -> web.Response:
    fmt = request.query.get("format", "all").lower()
    if fmt == "openai":
        return _no_cache_json({"format": "openai", "tools": export_openai_tools()})
    if fmt == "gemini":
        return _no_cache_json({"format": "gemini", "tools": export_gemini_tools()})
    if fmt == "mcp":
        return _no_cache_json({"format": "mcp", "tools": export_mcp_tools()})
    return _no_cache_json(
        {
            "format": "all",
            "count": len(export_mcp_tools()),
            "openai": export_openai_tools(),
            "gemini": export_gemini_tools(),
            "mcp": export_mcp_tools(),
        }
    )


async def wb_tools_invoke(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    payload = await _read_json_body(request)
    name = str(payload.get("name") or "").strip()
    arguments = payload.get("arguments") if isinstance(payload.get("arguments"), dict) else {}
    origin = str(payload.get("origin") or "ai")
    if not name:
        return _no_cache_json({"ok": False, "error": "Tool 'name' is required."}, status=400)
    bus: WorkbenchCommandBus = request.app[KEY_COMMAND_BUS]
    try:
        result = await bus.execute(name, arguments, origin=origin)
        return _no_cache_json({"ok": True, "name": name, "origin": origin, "result": result})
    except FileNotFoundError as exc:
        return _no_cache_json({"ok": False, "name": name, "error": str(exc)}, status=404)
    except (ValueError, KeyError) as exc:
        return _no_cache_json({"ok": False, "name": name, "error": str(exc)}, status=400)
    except Exception as exc:
        LOGGER.exception("CommandBus execution failed for '%s'", name)
        return _no_cache_json({"ok": False, "name": name, "error": str(exc)}, status=500)


# ============================================================================
# Studio Bootstrap, Catalog, Upload & Inspection Routes
# ============================================================================

async def wb_bootstrap(request: web.Request) -> web.Response:
    comfy_cat = await fetch_comfyui_catalog(request.app[KEY_SESSION], request.app[KEY_COMFY_URL])
    caps = get_backend_capabilities(comfy_cat)
    projects = await asyncio.to_thread(list_all_projects, request.app[KEY_PROJECTS_DIR])
    sources = discover_workspace_sources()
    jm: WorkbenchJobManager = request.app[KEY_JOB_MANAGER]
    hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
    return _no_cache_json(
        {
            "daemon": {
                "studio": "MangaFlowStudio",
                "version": __version__,
                "pid": os.getpid(),
                "mode": request.app.get(KEY_DAEMON_MODE, "server"),
                "ws_clients": hub.client_count,
                "tools_count": len(export_mcp_tools()),
                "projects_dir": str(request.app[KEY_PROJECTS_DIR]),
            },
            "backends": caps,
            "styles": get_style_presets_catalog(),
            "pro_presets": list_pro_presets(),
            "style_templates": await asyncio.to_thread(list_style_templates),
            "redraw_modes": list_comic_redraw_modes(),
            "bgm_presets": list_bgm_presets(),
            "comic_sfx_presets": list_comic_sfx_presets(),
            "starter_stories": list_starter_stories(),
            "sfx_presets": list_sfx_and_fx_presets(),
            "director_chips": list_director_chips(),
            "page_templates": list_page_templates_with_slots(),
            "templates": get_templates_catalog(),
            "workspace_sources": sources,
            "projects": projects,
            "jobs": jm.list_jobs()[:20],
        }
    )


async def wb_comfy_catalog(request: web.Request) -> web.Response:
    url = request.query.get("url") or request.app[KEY_COMFY_URL]
    cat = await fetch_comfyui_catalog(request.app[KEY_SESSION], url)
    return _no_cache_json(cat)


async def wb_studio_doctor(request: web.Request) -> web.Response:
    """1-Click Studio Doctor environment & asset health diagnostic (read-only, zero raw secrets)."""
    url = request.query.get("comfy_url") or request.app[KEY_COMFY_URL]
    res = await run_studio_doctor(
        session=request.app[KEY_SESSION],
        comfy_url=url,
        frontend_dist=request.app[KEY_FRONTEND_DIST],
        projects_dir=request.app[KEY_PROJECTS_DIR],
    )
    return _no_cache_json(res)


# ============================================================================
# Commercial Manga Lettering Font Library & One-Click Font Switcher
# ============================================================================

async def wb_fonts_list(request: web.Request) -> web.Response:
    """List all bundled, user-installed, and verified system CJK fonts ordered by recommendation."""
    fonts = await asyncio.to_thread(get_public_fonts_catalog)
    defaults = await asyncio.to_thread(get_default_lettering_fonts)
    return _no_cache_json({"fonts": fonts, "defaults": defaults, "count": len(fonts)})


async def wb_font_file_get(request: web.Request) -> web.StreamResponse:
    """Stream a whitelisted font binary for browser/WebView2 `@font-face` (zero path traversal)."""
    font_id = str(request.match_info.get("font_id") or "")
    try:
        fpath = await asyncio.to_thread(get_font_file_path, font_id)
    except ValueError as exc:
        return _json_error(str(exc), status=400)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)

    mime = get_font_mime_type(fpath)
    return web.FileResponse(
        fpath,
        headers={
            "Content-Type": mime,
            "Cache-Control": "public, max-age=86400",
            "X-Content-Type-Options": "nosniff",
        },
    )


async def wb_project_lettering_font(request: web.Request) -> web.Response:
    """Batch-switch dialogue/narration/SFX fonts on one page or across the whole project and recompose."""
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request)
    try:
        page_raw = payload.get("page")
        page_num = int(page_raw) if page_raw is not None and str(page_raw).strip() != "" else None
        res = await asyncio.to_thread(
            apply_project_lettering_font,
            request.app[KEY_PROJECTS_DIR],
            pid,
            speech_font=str(payload.get("speech_font") or ""),
            narration_font=str(payload.get("narration_font") or ""),
            sfx_font=str(payload.get("sfx_font") or ""),
            font_family=str(payload.get("font_family") or ""),
            scope=str(payload.get("scope") or "project"),
            page=page_num,
            recompose=bool(payload.get("recompose", True)),
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {
                "project_id": pid,
                "page": page_num,
                "reason": "lettering_font_updated",
                "lettering_fonts": res.get("lettering_fonts"),
                "affected_pages": res.get("affected_pages"),
                "reload_page": True,
                "reload_project": True,
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Failed updating lettering font for %s", pid)
        return _json_error(str(exc), status=500)


# ============================================================================
# LoRA Hub: Recommendations, Live Search (Civitai / HF), Downloads & Config
# ============================================================================

async def wb_loras_recommend(request: web.Request) -> web.Response:
    architecture = str(request.query.get("architecture") or "").strip()
    style_preset = str(request.query.get("style_preset") or "").strip()
    category = str(request.query.get("category") or "").strip()
    query = str(request.query.get("q") or "").strip()
    dl: LoraDownloadManager = request.app[KEY_LORA_DOWNLOADER]
    res = await asyncio.to_thread(
        recommend_loras,
        architecture=architecture,
        style_preset=style_preset,
        category=category,
        query=query,
        download_manager=dl,
    )
    return _no_cache_json(res)


async def wb_loras_search(request: web.Request) -> web.Response:
    query = str(request.query.get("q") or "").strip()
    architecture = str(request.query.get("architecture") or "").strip()
    try:
        limit = max(1, min(int(request.query.get("limit") or "12"), 24))
    except ValueError:
        limit = 12
    raw_source = str(request.query.get("source") or "").strip().lower()
    if not raw_source:
        cfg = await asyncio.to_thread(get_lora_hub_config)
        raw_source = str(cfg.get("default_search_source") or "huggingface")
    if raw_source not in ("civitai", "huggingface"):
        return _json_error(f"Unsupported search source '{raw_source}'. Use 'civitai' or 'huggingface'.", status=400)
    try:
        if raw_source == "civitai":
            res = await search_civitai_loras(
                request.app[KEY_SESSION],
                query,
                architecture=architecture,
                limit=limit,
            )
        else:
            res = await search_huggingface_loras(
                request.app[KEY_SESSION],
                query,
                architecture=architecture,
                limit=limit,
            )
        return _no_cache_json(res)
    except Exception as exc:
        LOGGER.warning("LoRA search (%s) failed: %s", raw_source, exc)
        return _json_error(str(exc), status=502)


async def wb_loras_downloads(request: web.Request) -> web.Response:
    dl: LoraDownloadManager = request.app[KEY_LORA_DOWNLOADER]
    loras_dir = await asyncio.to_thread(resolve_comfy_loras_dir)
    return _no_cache_json({"loras_dir": str(loras_dir), "downloads": dl.list_tasks()})


async def wb_loras_download_start(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    payload = await _read_json_body(request)
    dl: LoraDownloadManager = request.app[KEY_LORA_DOWNLOADER]
    try:
        task = await dl.start_download(
            request.app[KEY_SESSION],
            lora_id=str(payload.get("lora_id") or ""),
            download_url=str(payload.get("download_url") or ""),
            filename=str(payload.get("filename") or ""),
            subdir=str(payload.get("subdir") or ""),
            name=str(payload.get("name") or ""),
            architecture=str(payload.get("architecture") or ""),
            hf_token=str(payload["hf_token"]) if payload.get("hf_token") else None,
            civitai_api_key=str(payload["civitai_api_key"]) if payload.get("civitai_api_key") else None,
        )
        return _no_cache_json(task, status=202)
    except ValueError as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.warning("Failed starting LoRA download: %s", exc)
        return _json_error(str(exc), status=400)


async def wb_loras_config_get(request: web.Request) -> web.Response:
    cfg = await asyncio.to_thread(get_lora_hub_config)
    return _no_cache_json(cfg)


async def wb_loras_config_post(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    payload = await _read_json_body(request)
    try:
        cfg = await asyncio.to_thread(update_lora_hub_config, payload)
        return _no_cache_json(cfg)
    except ValueError as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.warning("Failed updating LoRA Hub config: %s", exc)
        return _json_error(str(exc), status=400)


async def wb_loras_preview(request: web.Request) -> web.Response:
    """Allowlisted, disk-cached HTTPS image preview proxy for LoRA cards (strict SSRF guard)."""
    raw_url = str(request.query.get("url") or "").strip()
    if not raw_url:
        return _json_error("Query parameter 'url' is required.", status=400)
    try:
        img_bytes, content_type = await fetch_cached_preview(request.app[KEY_SESSION], raw_url)
        return web.Response(
            body=img_bytes,
            content_type=content_type,
            headers={
                "Cache-Control": "public, max-age=86400",
                "X-Content-Type-Options": "nosniff",
            },
        )
    except ValueError as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.warning("LoRA preview fetch failed for %s: %s", raw_url[:120], exc)
        return _json_error(str(exc), status=502)


# ============================================================================
# Character Template Library (人设模板库): Global Reusable Character Profiles
# ============================================================================

async def wb_char_templates_list(request: web.Request) -> web.Response:
    q = str(request.query.get("q") or "").strip()
    tag = str(request.query.get("tag") or "").strip()
    tags_raw = str(request.query.get("tags") or "").strip()
    tag_mode = str(request.query.get("tag_mode") or "all").strip().lower()
    if tag_mode not in ("all", "any"):
        return _json_error("Invalid tag_mode: use 'all' or 'any'.", status=400)
    res = await asyncio.to_thread(
        search_character_templates,
        query=q,
        tag=tag,
        tags=tags_raw or None,
        tag_mode=tag_mode,
    )
    return _no_cache_json(res)


async def wb_char_templates_create(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    payload = await _read_json_body(request, allow_empty=True)
    try:
        tpl = await asyncio.to_thread(
            create_character_template,
            payload,
            projects_dir=request.app[KEY_PROJECTS_DIR],
        )
        return _no_cache_json(tpl, status=201)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Failed creating character template")
        return _json_error(str(exc), status=500)


async def wb_char_templates_get(request: web.Request) -> web.Response:
    tpl_id = request.match_info["tpl_id"]
    try:
        tpl = await asyncio.to_thread(get_character_template, tpl_id)
        return _no_cache_json(tpl)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except ValueError as exc:
        return _json_error(str(exc), status=400)


async def wb_char_templates_update(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    tpl_id = request.match_info["tpl_id"]
    payload = await _read_json_body(request)
    try:
        tpl = await asyncio.to_thread(update_character_template, tpl_id, payload)
        return _no_cache_json(tpl)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)


async def wb_char_templates_delete(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    tpl_id = request.match_info["tpl_id"]
    try:
        res = await asyncio.to_thread(delete_character_template, tpl_id)
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except ValueError as exc:
        return _json_error(str(exc), status=400)


async def wb_char_templates_image_get(request: web.Request) -> web.StreamResponse:
    tpl_id = request.match_info["tpl_id"]
    filename = request.match_info["filename"]
    try:
        fpath = await asyncio.to_thread(get_template_image_path, tpl_id, filename)
        return web.FileResponse(
            fpath,
            headers={
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except ValueError as exc:
        return _json_error(str(exc), status=400)


async def wb_char_templates_image_upload(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    tpl_id = request.match_info["tpl_id"]
    try:
        kind = "costume"
        label = ""
        set_primary = False
        img_bytes = b""

        if request.content_type and request.content_type.startswith("multipart/"):
            reader = await request.multipart()
            while True:
                part = await reader.next()
                if part is None:
                    break
                if part.filename or part.name in ("image", "file"):
                    img_bytes = await part.read()
                elif part.name == "kind":
                    kind = (await part.text()).strip() or "costume"
                elif part.name == "label":
                    label = (await part.text()).strip()
                elif part.name == "set_primary":
                    set_primary = (await part.text()).strip().lower() in ("1", "true", "yes", "on")
            if not img_bytes:
                return _json_error("No reference image file provided", status=400)
        else:
            payload = await _read_json_body(request)
            data_url = str(payload.get("image_data_url") or "")
            if not data_url:
                return _json_error("image_data_url or multipart file required", status=400)
            img_bytes = _decode_data_url(data_url)
            kind = str(payload.get("kind") or "costume")
            label = str(payload.get("label") or "")
            set_primary = bool(payload.get("set_primary", False))

        res = await asyncio.to_thread(
            add_template_reference_image,
            tpl_id,
            img_bytes,
            kind=kind,
            label=label,
            set_primary=set_primary,
        )
        return _no_cache_json(res, status=201)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)


async def wb_char_templates_image_delete(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    tpl_id = request.match_info["tpl_id"]
    img_id = request.match_info["img_id"]
    try:
        tpl = await asyncio.to_thread(delete_template_reference_image, tpl_id, img_id)
        return _no_cache_json(tpl)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except ValueError as exc:
        return _json_error(str(exc), status=400)


async def wb_char_templates_image_primary(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    tpl_id = request.match_info["tpl_id"]
    img_id = request.match_info["img_id"]
    try:
        tpl = await asyncio.to_thread(set_primary_template_image, tpl_id, img_id)
        return _no_cache_json(tpl)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except ValueError as exc:
        return _json_error(str(exc), status=400)


async def wb_char_templates_apply(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    tpl_id = request.match_info["tpl_id"]
    payload = await _read_json_body(request)
    project_id = str(payload.get("project_id") or "").strip()
    if not project_id:
        return _json_error("project_id is required", status=400)
    try:
        res = await asyncio.to_thread(
            apply_template_to_project,
            request.app[KEY_PROJECTS_DIR],
            tpl_id,
            project_id,
            target_character_id=str(payload.get("target_character_id") or ""),
            mode=str(payload.get("mode") or "add"),
            apply_generation_params=bool(payload.get("apply_generation_params", False)),
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {
                "project_id": project_id,
                "reason": "character_template_applied",
                "template_id": tpl_id,
                "character_id": res.get("character_id"),
                "reload_project": True,
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Failed applying character template %s to %s", tpl_id, project_id)
        return _json_error(str(exc), status=500)


async def wb_char_templates_compile_prompt(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    tpl_id = request.match_info["tpl_id"]
    payload = await _read_json_body(request, allow_empty=True)
    try:
        base_tpl = await asyncio.to_thread(get_character_template, tpl_id)
        merged_tpl = {
            **base_tpl,
            **{
                k: v
                for k, v in payload.items()
                if k in ("name", "gender_tag", "age_appearance", "slots", "consistency_notes", "lora_trigger")
                and v is not None
            },
        }
        compiled = compile_template_prompt(
            merged_tpl,
            image_kind=str(payload.get("image_kind") or "turnaround"),
            custom_instruction=str(payload.get("custom_instruction") or ""),
        )
        return _no_cache_json(compiled)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except ValueError as exc:
        return _json_error(str(exc), status=400)


async def wb_char_templates_regenerate(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    tpl_id = request.match_info["tpl_id"]
    payload = await _read_json_body(request, allow_empty=True)
    try:
        res = await regenerate_template_image(
            session=request.app[KEY_SESSION],
            comfy_url=request.app[KEY_COMFY_URL],
            template_id=tpl_id,
            payload=payload,
        )
        return _no_cache_json(res)
    except ComfyConnectionError as exc:
        return _no_cache_json({"error": str(exc), "code": "COMFYUI_OFFLINE"}, status=503)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Failed regenerating character template image for %s", tpl_id)
        return _json_error(str(exc), status=500)


async def wb_upload(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    category = request.query.get("category", "auto")
    try:
        res = await handle_multipart_upload(request, request.app[KEY_PROJECTS_DIR], category=category)
        return _no_cache_json(res)
    except web.HTTPException:
        raise
    except Exception as exc:
        LOGGER.exception("Upload failed")
        return _json_error(str(exc), status=400)


async def wb_inspect_source(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    payload = await _read_json_body(request)
    raw_path = str(payload.get("path") or "").strip()
    kind = str(payload.get("kind") or "auto").lower()
    if not raw_path:
        return _json_error("path required", status=400)
    try:
        p = resolve_source_path(raw_path, request.app[KEY_PROJECTS_DIR])
        if kind == "novel" or (kind == "auto" and p.is_file() and p.suffix.lower() in ALLOWED_NOVEL_EXTS):
            if payload.get("preview_excerpt") is True:
                from mangaflow.core.novel_loader import select_novel_excerpt

                story, _ = await asyncio.to_thread(
                    select_novel_excerpt, p,
                    chapter=int(payload["chapter"]) if payload.get("chapter") else None,
                    chapter_range=payload.get("chapter_range") or None,
                    max_chars=6000,  # Match JobManager._resolve_story_text's default.
                )
                return _no_cache_json({"story": story})
            return _no_cache_json(inspect_novel_source(p))
        p_start = int(payload["page_start"]) if payload.get("page_start") is not None else None
        p_end = int(payload["page_end"]) if payload.get("page_end") is not None else None
        return _no_cache_json(await asyncio.to_thread(inspect_comic_source, [p], page_start=p_start, page_end=p_end))
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except Exception as exc:
        return _json_error(str(exc), status=400)


async def wb_redraw_modes_list(_request: web.Request) -> web.Response:
    """List the 4 curated Commercial Comic-to-Manga Redraw modes."""
    modes = list_comic_redraw_modes()
    return _no_cache_json({"ok": True, "modes": modes, "redraw_modes": modes})


async def wb_comic_source_preview(request: web.Request) -> web.Response:
    """Serve a fast disk-cached JPEG thumbnail for a single 1-indexed page of a comic PDF/MOBI/CBZ/EPUB or image dir."""
    raw_path = str(request.query.get("path") or "").strip()
    if not raw_path:
        return _json_error("path query parameter is required", status=400)
    try:
        page = max(1, int(request.query.get("page") or 1))
        width = max(120, min(1200, int(request.query.get("w") or 320)))
    except ValueError:
        return _json_error("page and w must be integers", status=400)
    try:
        src_p = resolve_source_path(raw_path, request.app[KEY_PROJECTS_DIR])
        thumb_p = await asyncio.to_thread(
            render_comic_source_page_thumbnail,
            src_p,
            request.app[KEY_PROJECTS_DIR],
            page=page,
            width=width,
        )
        return web.FileResponse(
            thumb_p,
            headers={
                "Content-Type": "image/jpeg",
                "Cache-Control": "public, max-age=3600",
            },
        )
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except ValueError as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Failed rendering comic source preview for %s page %s", raw_path, page)
        return _json_error(str(exc), status=500)


async def wb_project_source_page_get(request: web.Request) -> web.Response:
    """Serve the original comic source page (`source_pages/source_page_XX.png`) for Canvas Side-by-Side Source Compare."""
    pid = request.match_info["project_id"]
    page_num = int(request.match_info["page_num"])
    raw_w = request.query.get("w")
    try:
        pdir = _resolve_project_dir(request.app[KEY_PROJECTS_DIR], pid)
        sp = resolve_project_source_page(pdir, page_num)
        if sp is None or not sp.is_file():
            return _json_error(f"Source page {page_num} not found in project '{pid}'", status=404)
        if raw_w:
            max_w = max(160, min(2400, int(raw_w)))
            import io as _io
            from PIL import Image as _PILImage

            def _resize_bytes() -> bytes:
                with _PILImage.open(sp) as im:
                    rgb = im.convert("RGB")
                    if rgb.width > max_w:
                        nh = max(1, int(round(rgb.height * (max_w / float(rgb.width)))))
                        rgb = rgb.resize((max_w, nh), _PILImage.Resampling.LANCZOS)
                    buf = _io.BytesIO()
                    rgb.save(buf, format="JPEG", quality=88)
                    return buf.getvalue()

            data = await asyncio.to_thread(_resize_bytes)
            return web.Response(body=data, content_type="image/jpeg", headers={"Cache-Control": "no-store"})
        return web.FileResponse(sp, headers={"Cache-Control": "no-store"})
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except ValueError as exc:
        return _json_error(str(exc), status=400)


# ============================================================================
# Projects, Scene Graph, Pages, Panels & Export Routes
# ============================================================================

async def wb_list_projects(request: web.Request) -> web.Response:
    return _no_cache_json({"projects": await asyncio.to_thread(list_all_projects, request.app[KEY_PROJECTS_DIR])})


async def wb_create_project(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    payload = await _read_json_body(request)
    try:
        cfg = await asyncio.to_thread(create_project, request.app[KEY_PROJECTS_DIR], payload)
        return _no_cache_json(cfg, status=201)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Failed creating project")
        return _json_error(str(exc), status=500)


async def wb_project_config_get(request: web.Request) -> web.Response:
    pid = request.match_info["project_id"]
    try:
        cfg = await asyncio.to_thread(get_project_config, request.app[KEY_PROJECTS_DIR], pid)
        return _no_cache_json(cfg)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)


async def wb_project_config_put(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request)
    try:
        cfg = await asyncio.to_thread(update_project_config, request.app[KEY_PROJECTS_DIR], pid, payload)
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {"project_id": pid, "reason": "project_config_updated", "reload_project": True},
            origin="desktop",
        )
        return _no_cache_json(cfg)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Failed updating project config for %s", pid)
        return _json_error(str(exc), status=500)


async def wb_character_ref_upload(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    char_id = request.match_info["char_id"]
    try:
        if request.content_type and request.content_type.startswith("multipart/"):
            reader = await request.multipart()
            img_bytes = b""
            while True:
                part = await reader.next()
                if part is None:
                    break
                if part.filename:
                    img_bytes = await part.read()
                    break
            if not img_bytes:
                return _json_error("No reference image file provided", status=400)
        else:
            payload = await _read_json_body(request)
            data_url = str(payload.get("image_data_url") or "")
            if not data_url:
                return _json_error("image_data_url or multipart file required", status=400)
            img_bytes = _decode_data_url(data_url)
        res = await asyncio.to_thread(bind_character_reference, request.app[KEY_PROJECTS_DIR], pid, char_id, img_bytes)
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)


async def wb_project_continue(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request, allow_empty=True)
    jm: WorkbenchJobManager = request.app[KEY_JOB_MANAGER]
    try:
        job = jm.start_continue_job(request.app[KEY_SESSION], pid, payload)
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast("job_event", {"action": "started", "job": job}, origin="desktop")
        return _no_cache_json(job, status=202)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Failed starting continue job for %s", pid)
        return _json_error(str(exc), status=500)


async def wb_project_pages_generate(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request)
    jm: WorkbenchJobManager = request.app[KEY_JOB_MANAGER]
    try:
        job = jm.start_regenerate_pages_job(request.app[KEY_SESSION], pid, payload)
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast("job_event", {"action": "started", "job": job}, origin="desktop")
        return _no_cache_json(job, status=202)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Failed starting page regeneration job for %s", pid)
        return _json_error(str(exc), status=500)


async def wb_project_detail(request: web.Request) -> web.Response:
    pid = request.match_info["project_id"]
    try:
        detail = await asyncio.to_thread(get_project_detail, request.app[KEY_PROJECTS_DIR], pid)
        return _no_cache_json(detail)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Failed loading project %s", pid)
        return _json_error(str(exc), status=500)


async def wb_project_file(request: web.Request) -> web.StreamResponse:
    pid = request.match_info["project_id"]
    rel = request.match_info["rel_path"].lstrip("/")
    try:
        pdir = _resolve_project_dir(request.app[KEY_PROJECTS_DIR], pid)
    except FileNotFoundError:
        raise web.HTTPNotFound()
    target = (pdir / rel).resolve()
    if not target.is_relative_to(pdir) or not target.is_file():
        raise web.HTTPNotFound()
    if target.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".pdf", ".zip", ".cbz", ".json", ".html", ".mp4", ".srt", ".mp3", ".wav"}:
        raise web.HTTPForbidden()
    return web.FileResponse(target, headers={"Cache-Control": "no-store"})


async def wb_project_export_file_get(request: web.Request) -> web.StreamResponse:
    """Safe HTTP Range-capable file download/stream route for exported MP4/SRT/PDF/CBZ/HTML artifacts."""
    pid = request.match_info["project_id"]
    raw_name = str(request.query.get("name") or "").strip()
    if not raw_name or "/" in raw_name or "\\" in raw_name or ".." in raw_name:
        return _json_error("Invalid export file name.", status=400)
    try:
        pdir = _resolve_project_dir(request.app[KEY_PROJECTS_DIR], pid)
    except FileNotFoundError:
        raise web.HTTPNotFound()
    for sub in ("pages", "export", "animatic_clips"):
        cand = (pdir / sub / raw_name).resolve()
        if cand.is_relative_to(pdir.resolve()) and cand.is_file():
            if cand.suffix.lower() not in {".mp4", ".srt", ".pdf", ".cbz", ".png", ".html", ".zip", ".mp3"}:
                raise web.HTTPForbidden()
            return web.FileResponse(cand, headers={"Cache-Control": "no-store"})
    raise web.HTTPNotFound()


async def wb_page_preview(request: web.Request) -> web.Response:
    pid = request.match_info["project_id"]
    page_num = int(request.match_info["page_num"])
    max_w = max(240, min(1400, int(request.query.get("w", "720"))))
    try:
        png_bytes = await asyncio.to_thread(
            render_live_page_preview_bytes, request.app[KEY_PROJECTS_DIR], pid, page_num, max_w
        )
        return web.Response(body=png_bytes, content_type="image/png", headers={"Cache-Control": "no-store"})
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        return _json_error(str(exc), status=500)


async def wb_page_scene_get(request: web.Request) -> web.Response:
    pid = request.match_info["project_id"]
    page_num = int(request.match_info["page_num"])
    try:
        payload = await asyncio.to_thread(build_canvas_scene_payload, request.app[KEY_PROJECTS_DIR], pid, page_num)
        return _no_cache_json(payload)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)


async def wb_page_scene_put(request: web.Request) -> web.Response:
    """Persist human bubble/lettering/sticker/FX edits from Desktop canvas back to canonical `scene/page_XX.json`."""
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    page_num = int(request.match_info["page_num"])
    payload = await _read_json_body(request)
    try:
        scene = await asyncio.to_thread(load_page_scene, request.app[KEY_PROJECTS_DIR], pid, page_num)
        # Legacy clients without a revision still get protection between this read and commit.
        expected = payload.get("base_revision", payload.get("revision"))
        if expected is not None:
            if type(expected) is not int or expected < 0:
                return _json_error("base_revision must be a non-negative integer", status=400)
            if expected != int(scene.get("revision") or 0):
                raise SceneRevisionConflict(int(scene.get("revision") or 0))
        if isinstance(payload.get("bubbles"), list):
            marked_bubbles: list[dict[str, Any]] = []
            for b in payload["bubbles"]:
                if isinstance(b, dict):
                    nb = dict(b)
                    if "manual_position" not in nb:
                        nb["manual_position"] = True
                    marked_bubbles.append(nb)
            scene["bubbles"] = marked_bubbles
        if isinstance(payload.get("stickers"), list):
            norm_stickers: list[dict[str, Any]] = []
            for st in payload["stickers"]:
                if isinstance(st, dict):
                    ns = normalize_sticker(st)
                    if not ns["id"]:
                        ns["id"] = f"st_{uuid.uuid4().hex[:8]}"
                    norm_stickers.append(ns)
            scene["stickers"] = norm_stickers
        if isinstance(payload.get("panels"), list):
            cw_p = float(scene.get("canvas_width") or 1240)
            ch_p = float(scene.get("canvas_height") or 1754)
            panel_patches = {
                str(p.get("id") or ""): p
                for p in payload["panels"]
                if isinstance(p, dict) and p.get("id")
            }
            if panel_patches:
                for sp in scene.get("panels") or []:
                    spid = str(sp.get("id") or "")
                    patch = panel_patches.get(spid)
                    if not patch:
                        continue
                    if "fx_layers" in patch:
                        sp["fx_layers"] = normalize_panel_fx_layers(patch.get("fx_layers"))
                    if isinstance(patch.get("polygon_norm"), list) and len(patch["polygon_norm"]) >= 3:
                        pn_clean = [
                            [round(max(0.0, min(1.0, float(pt[0]))), 4), round(max(0.0, min(1.0, float(pt[1]))), 4)]
                            for pt in patch["polygon_norm"]
                            if isinstance(pt, (list, tuple)) and len(pt) >= 2
                        ]
                        if len(pn_clean) >= 3:
                            poly_px = [[round(pt[0] * cw_p, 2), round(pt[1] * ch_p, 2)] for pt in pn_clean]
                            xs_p = [pt[0] for pt in poly_px]
                            ys_p = [pt[1] for pt in poly_px]
                            rx_p = max(0, int(min(xs_p)))
                            ry_p = max(0, int(min(ys_p)))
                            rw_p = max(1, int(round(max(xs_p))) - rx_p)
                            rh_p = max(1, int(round(max(ys_p))) - ry_p)
                            sp["polygon_norm"] = pn_clean
                            sp["polygon"] = poly_px
                            sp["base_polygon"] = [list(pt) for pt in poly_px]
                            sp["rect"] = [rx_p, ry_p, rw_p, rh_p]
                            sp["base_rect"] = [rx_p, ry_p, rw_p, rh_p]
                    elif isinstance(patch.get("polygon"), list) and len(patch["polygon"]) >= 3:
                        poly_px = [[float(pt[0]), float(pt[1])] for pt in patch["polygon"] if isinstance(pt, (list, tuple)) and len(pt) >= 2]
                        if len(poly_px) >= 3:
                            xs_p = [pt[0] for pt in poly_px]
                            ys_p = [pt[1] for pt in poly_px]
                            rx_p = max(0, int(min(xs_p)))
                            ry_p = max(0, int(min(ys_p)))
                            rw_p = max(1, int(round(max(xs_p))) - rx_p)
                            rh_p = max(1, int(round(max(ys_p))) - ry_p)
                            sp["polygon"] = poly_px
                            sp["base_polygon"] = [list(pt) for pt in poly_px]
                            sp["polygon_norm"] = [
                                [round(max(0.0, min(1.0, pt[0] / cw_p)), 4), round(max(0.0, min(1.0, pt[1] / ch_p)), 4)]
                                for pt in poly_px
                            ]
                            sp["rect"] = [rx_p, ry_p, rw_p, rh_p]
                            sp["base_rect"] = [rx_p, ry_p, rw_p, rh_p]
        updated = await asyncio.to_thread(save_page_scene, request.app[KEY_PROJECTS_DIR], pid, page_num, scene)
        return _no_cache_json(
            {
                "ok": True,
                "revision": updated["revision"],
                "bubbles_count": len(updated.get("bubbles") or []),
                "stickers_count": len(updated.get("stickers") or []),
                "bubbles": updated["bubbles"],
                "stickers": updated.get("stickers", []),
            }
        )
    except SceneRevisionConflict as exc:
        return _no_cache_json({"error": str(exc), "code": "scene_conflict", "revision": exc.revision}, status=409)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)


async def wb_page_save(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    page_num = int(request.match_info["page_num"])
    payload = await _read_json_body(request)
    data_url = str(payload.get("image_data_url") or "")
    if not data_url:
        return _json_error("image_data_url required", status=400)
    try:
        res = await asyncio.to_thread(save_edited_page_png, request.app[KEY_PROJECTS_DIR], pid, page_num, data_url)
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)


async def wb_project_compose(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    try:
        res = await asyncio.to_thread(compose_project_artifacts, request.app[KEY_PROJECTS_DIR], pid)
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Compose failed for %s", pid)
        return _json_error(str(exc), status=500)


async def wb_project_reletter(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    try:
        res = await asyncio.to_thread(reletter_project_offline, request.app[KEY_PROJECTS_DIR], pid)
        detail = await asyncio.to_thread(get_project_detail, request.app[KEY_PROJECTS_DIR], pid)
        for pg in detail.get("pages") or []:
            rebuild_scene_from_manifest(request.app[KEY_PROJECTS_DIR], pid, int(pg["page"]))
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast("scene_patch", {"project_id": pid, "reason": "reletter", "reload_page": True}, origin="desktop")
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Reletter failed for %s", pid)
        return _json_error(str(exc), status=500)


async def wb_project_style_update(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request)
    try:
        overrides = payload.get("style_overrides") if isinstance(payload.get("style_overrides"), dict) else dict(payload)
        res = await asyncio.to_thread(update_project_style_overrides, request.app[KEY_PROJECTS_DIR], pid, overrides)
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)


async def wb_panel_save_params(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    panel_id = request.match_info["panel_id"]
    payload = await _read_json_body(request)
    try:
        pdir = _resolve_project_dir(request.app[KEY_PROJECTS_DIR], pid)
        save_workbench_panel_params(pdir, panel_id, payload)
        full_params = get_panel_generation_params(pdir, panel_id)
        return _no_cache_json({"panel_id": panel_id, "generation_params": full_params})
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)


async def wb_panel_rollback(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    panel_id = request.match_info["panel_id"]
    payload = await _read_json_body(request)
    ver = int(payload.get("version") or 1)
    try:
        res = await asyncio.to_thread(rollback_panel_version, request.app[KEY_PROJECTS_DIR], pid, panel_id, ver)
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "panel_updated",
            {
                "project_id": pid,
                "panel_id": panel_id,
                "image_data_url": res.get("image_data_url"),
                "image_url": res.get("image_url"),
                "generation_params": res.get("generation_params"),
                "action": "rollback",
                "version": ver,
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)


async def wb_panel_bg_dedetail(request: web.Request) -> web.Response:
    """Single-panel BiRefNet foreground-protected background-only de-detailing."""
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    panel_id = request.match_info["panel_id"]
    payload = await _read_json_body(request, allow_empty=True)
    overrides = payload.get("overrides") if isinstance(payload.get("overrides"), dict) else {}
    merged_ov = {**payload, **overrides}
    merged_ov.pop("overrides", None)
    try:
        res = await apply_panel_bg_dedetail(
            request.app[KEY_SESSION],
            request.app[KEY_PROJECTS_DIR],
            pid,
            panel_id,
            request.app[KEY_COMFY_URL],
            overrides=merged_ov,
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {
                "project_id": pid,
                "page": res.get("page"),
                "panel_id": panel_id,
                "reason": "panel_bg_dedetail",
                "skipped": bool(res.get("skipped")),
                "fg_ratio": res.get("fg_ratio"),
                "active_version": res.get("active_version"),
                "reload_page": not bool(res.get("skipped")),
                "reload_project": not bool(res.get("skipped")),
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except ComfyConnectionError as exc:
        return _no_cache_json({"error": str(exc), "code": "COMFYUI_OFFLINE"}, status=503)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Panel bg_dedetail failed for %s/%s", pid, panel_id)
        return _json_error(str(exc), status=500)


async def wb_panel_generate(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    payload = await _read_json_body(request)
    try:
        res = await execute_panel_operation(
            session=request.app[KEY_SESSION],
            projects_dir=request.app[KEY_PROJECTS_DIR],
            comfy_url=request.app[KEY_COMFY_URL],
            payload=payload,
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        target_kind = str(res.get("target_kind") or "panel")
        if res.get("status") == "done" and res.get("project_id") and res.get("project_id") != "_scratch":
            if target_kind == "panel" and res.get("panel_id"):
                await hub.broadcast(
                    "panel_updated",
                    {
                        "project_id": res["project_id"],
                        "panel_id": res["panel_id"],
                        "image_data_url": res.get("image_data_url"),
                        "image_url": res.get("image_url"),
                        "generation_params": res.get("generation_params"),
                        "seed": res.get("seed"),
                        "action": str(payload.get("mode") or "t2i"),
                    },
                    origin="desktop",
                )
            else:
                await hub.broadcast(
                    "scene_patch",
                    {"project_id": res["project_id"], "reason": f"inpaint_{target_kind}", "reload_project": True},
                    origin="desktop",
                )
        return _no_cache_json(res)
    except ComfyConnectionError as exc:
        return _no_cache_json({"error": str(exc), "code": "COMFYUI_OFFLINE"}, status=503)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Panel operation failed")
        return _json_error(str(exc), status=500)


# ============================================================================
# Pro Arbitrary-Image Masked Inpaint Endpoints (v2.0 Feature 1)
# ============================================================================

async def wb_inpaint_run(request: web.Request) -> web.Response:
    """Arbitrary-image masked inpaint endpoint supporting panel, character_ref, location_ref, page, and standalone targets."""
    _check_ipc_auth(request)
    payload = await _read_json_body(request)
    payload = {**payload, "mode": "inpaint"}
    try:
        res = await execute_panel_operation(
            session=request.app[KEY_SESSION],
            projects_dir=request.app[KEY_PROJECTS_DIR],
            comfy_url=request.app[KEY_COMFY_URL],
            payload=payload,
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        target_kind = str(res.get("target_kind") or "panel")
        if res.get("status") == "done" and res.get("project_id") and res.get("project_id") != "_scratch":
            if target_kind == "panel" and res.get("panel_id"):
                await hub.broadcast(
                    "panel_updated",
                    {
                        "project_id": res["project_id"],
                        "panel_id": res["panel_id"],
                        "image_data_url": res.get("image_data_url"),
                        "image_url": res.get("image_url"),
                        "generation_params": res.get("generation_params"),
                        "seed": res.get("seed"),
                        "action": "inpaint",
                    },
                    origin="desktop",
                )
            else:
                await hub.broadcast(
                    "scene_patch",
                    {"project_id": res["project_id"], "reason": f"inpaint_{target_kind}", "reload_project": True},
                    origin="desktop",
                )
        return _no_cache_json(res)
    except ComfyConnectionError as exc:
        return _no_cache_json({"error": str(exc), "code": "COMFYUI_OFFLINE"}, status=503)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Inpaint run failed")
        return _json_error(str(exc), status=500)


async def wb_inpaint_output_file(request: web.Request) -> web.StreamResponse:
    """Safely serve standalone inpaint output PNGs from `_inpaint_outputs/`."""
    fname = Path(request.match_info["filename"]).name
    if not fname or fname in (".", ".."):
        raise web.HTTPNotFound()
    out_root = (request.app[KEY_PROJECTS_DIR] / "_inpaint_outputs").resolve()
    target = (out_root / fname).resolve()
    if not target.is_relative_to(out_root) or not target.is_file():
        raise web.HTTPNotFound()
    return web.FileResponse(target, headers={"Cache-Control": "no-store"})


# ============================================================================
# 7-Step Decomposed Pipeline Endpoints (v2.0 Feature 2)
# ============================================================================

async def wb_pipeline_status(request: web.Request) -> web.Response:
    pid = request.match_info["project_id"]
    try:
        res = await asyncio.to_thread(get_pipeline_status, request.app[KEY_PROJECTS_DIR], pid)
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)


async def wb_pipeline_bible_extract(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request, allow_empty=True)
    try:
        res = await asyncio.to_thread(
            run_step_bible_extract,
            request.app[KEY_PROJECTS_DIR],
            pid,
            planner_mode=str(payload.get("planner_mode") or "auto"),
            llm_config=payload.get("llm_config") if isinstance(payload.get("llm_config"), dict) else None,
            overwrite=bool(payload.get("overwrite", False)),
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast("scene_patch", {"project_id": pid, "reason": "bible_extract", "reload_project": True}, origin="desktop")
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Pipeline bible extract failed for %s", pid)
        return _json_error(str(exc), status=500)


async def wb_pipeline_refs_generate(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request, allow_empty=True)
    try:
        res = await run_step_ref_generate(
            session=request.app[KEY_SESSION],
            projects_dir=request.app[KEY_PROJECTS_DIR],
            comfy_url=request.app[KEY_COMFY_URL],
            project_id=pid,
            target_type=str(payload.get("target_type") or "all"),
            target_id=str(payload["target_id"]) if payload.get("target_id") else None,
            sheet_layout=str(payload.get("sheet_layout") or "turnaround_3view"),
            params_override=payload.get("params_override") if isinstance(payload.get("params_override"), dict) else None,
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        if res.get("generated"):
            await hub.broadcast("scene_patch", {"project_id": pid, "reason": "ref_generate", "reload_project": True}, origin="desktop")
        return _no_cache_json(res)
    except ComfyConnectionError as exc:
        return _no_cache_json({"error": str(exc), "code": "COMFYUI_OFFLINE"}, status=503)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Pipeline reference generation failed for %s", pid)
        return _json_error(str(exc), status=500)


async def wb_location_ref_upload(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    loc_id = request.match_info["loc_id"]
    try:
        if request.content_type and request.content_type.startswith("multipart/"):
            reader = await request.multipart()
            img_bytes = b""
            while True:
                part = await reader.next()
                if part is None:
                    break
                if part.filename:
                    img_bytes = await part.read()
                    break
            if not img_bytes:
                return _json_error("No image file provided", status=400)
        else:
            payload = await _read_json_body(request)
            data_url = str(payload.get("image_data_url") or "")
            if not data_url:
                return _json_error("image_data_url required", status=400)
            img_bytes = _decode_data_url(data_url)
        res = await asyncio.to_thread(bind_location_reference, request.app[KEY_PROJECTS_DIR], pid, loc_id, img_bytes)
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast("scene_patch", {"project_id": pid, "reason": "location_ref_upload", "reload_project": True}, origin="desktop")
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Failed uploading location ref %s/%s", pid, loc_id)
        return _json_error(str(exc), status=400)


async def wb_pipeline_storyboard_plan(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request, allow_empty=True)
    try:
        res = await asyncio.to_thread(
            run_step_storyboard_plan,
            request.app[KEY_PROJECTS_DIR],
            pid,
            pages=int(payload.get("pages") or 3),
            include_cover=bool(payload.get("include_cover", False)),
            cover_full_color=bool(payload.get("cover_full_color", False)),
            redraw_mode=str(payload.get("redraw_mode") or "auto"),
            redraw_layout_mode=str(payload.get("redraw_layout_mode") or "preserve"),
            panels_per_page=int(payload.get("panels_per_page") or 4),
            page_start=int(payload["page_start"]) if payload.get("page_start") is not None else None,
            page_end=int(payload["page_end"]) if payload.get("page_end") is not None else None,
            page_range=str(payload.get("page_range") or "") or None,
            fidelity=float(payload["fidelity"]) if payload.get("fidelity") is not None else None,
            planner_mode=str(payload.get("planner_mode") or "auto"),
            pacing_mode=str(payload.get("pacing_mode") or "auto"),
            llm_config=payload.get("llm_config") if isinstance(payload.get("llm_config"), dict) else None,
            append=bool(payload.get("append", False)),
            story_excerpt=str(payload.get("story_excerpt") or ""),
            source_inputs=payload.get("source_inputs") if isinstance(payload.get("source_inputs"), list) else None,
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast("scene_patch", {"project_id": pid, "reason": "storyboard_plan", "reload_project": True}, origin="desktop")
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Pipeline storyboard plan failed for %s", pid)
        return _json_error(str(exc), status=500)


async def wb_pipeline_storyboard_page_put(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    page_num = int(request.match_info["page_num"])
    payload = await _read_json_body(request)
    try:
        res = await asyncio.to_thread(
            update_storyboard_page,
            request.app[KEY_PROJECTS_DIR],
            pid,
            page_num,
            template_id=str(payload["template_id"]) if payload.get("template_id") else None,
            summary=str(payload["summary"]) if payload.get("summary") is not None else None,
            panels=payload.get("panels") if isinstance(payload.get("panels"), list) else None,
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast("scene_patch", {"project_id": pid, "page": page_num, "reason": "storyboard_update", "reload_page": True}, origin="desktop")
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)


async def wb_pipeline_prompts_compile(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request, allow_empty=True)
    try:
        res = await asyncio.to_thread(
            run_step_prompts_compile,
            request.app[KEY_PROJECTS_DIR],
            pid,
            page=int(payload["page"]) if payload.get("page") is not None else None,
            panel_id=str(payload["panel_id"]) if payload.get("panel_id") else None,
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast("scene_patch", {"project_id": pid, "reason": "prompts_compile", "reload_project": True}, origin="desktop")
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)


async def wb_pipeline_panels_render(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request, allow_empty=True)
    jm: WorkbenchJobManager = request.app[KEY_JOB_MANAGER]
    try:
        job = jm.start_render_panels_job(request.app[KEY_SESSION], pid, payload)
        return _no_cache_json(job, status=202)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Pipeline panel render job failed for %s", pid)
        return _json_error(str(exc), status=400)


async def wb_pipeline_postprocess(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request, allow_empty=True)
    act = str(payload.get("action") or "reletter").lower()
    try:
        if act == "bg_dedetail":
            nested_ov = payload.get("overrides") if isinstance(payload.get("overrides"), dict) else {}
            bg_ov: dict[str, Any] = {**nested_ov}
            for k in BG_DEDETAIL_PARAM_KEYS:
                if k in payload and payload[k] is not None:
                    bg_ov[k] = payload[k]
            res = await run_bg_dedetail_postprocess(
                request.app[KEY_SESSION],
                request.app[KEY_PROJECTS_DIR],
                pid,
                request.app[KEY_COMFY_URL],
                pages=payload.get("pages") if isinstance(payload.get("pages"), list) else None,
                panel_ids=payload.get("panel_ids") if isinstance(payload.get("panel_ids"), list) else None,
                overrides=bg_ov,
            )
        else:
            res = await asyncio.to_thread(
                run_step_postprocess,
                request.app[KEY_PROJECTS_DIR],
                pid,
                action=act,
                pages=payload.get("pages") if isinstance(payload.get("pages"), list) else None,
                screentone_lpi=int(payload.get("screentone_lpi") or 65),
                screentone_contrast=float(payload.get("screentone_contrast") or 1.15),
                screentone_preset=str(payload["screentone_preset"]) if payload.get("screentone_preset") else None,
            )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {"project_id": pid, "reason": f"postprocess_{res.get('action')}", "reload_page": True, "reload_project": True},
            origin="desktop",
        )
        return _no_cache_json(res)
    except ComfyConnectionError as exc:
        return _no_cache_json({"error": str(exc), "code": "COMFYUI_OFFLINE"}, status=503)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Pipeline postprocess failed for %s", pid)
        return _json_error(str(exc), status=500)


async def wb_pipeline_qa_validate(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    try:
        res = await asyncio.to_thread(run_step_qa_validate, request.app[KEY_PROJECTS_DIR], pid)
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)


async def wb_project_continuity(request: web.Request) -> web.Response:
    pid = request.match_info["project_id"]
    try:
        res = await asyncio.to_thread(run_step_continuity_audit, request.app[KEY_PROJECTS_DIR], pid)
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)


async def wb_pipeline_export(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request, allow_empty=True)
    try:
        raw_fmts = payload.get("formats")
        if not raw_fmts and payload.get("format"):
            raw_fmts = [str(payload["format"])]
        res = await asyncio.to_thread(
            run_step_export,
            request.app[KEY_PROJECTS_DIR],
            pid,
            export_render_queue=bool(payload.get("export_render_queue", True)),
            formats=raw_fmts if isinstance(raw_fmts, list) else None,
            webtoon_width=int(payload.get("webtoon_width") or 800),
            webtoon_gutter=int(payload["webtoon_gutter"]) if payload.get("webtoon_gutter") is not None else 36,
            webtoon_max_height=int(payload.get("webtoon_max_height") or 16000),
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast("scene_patch", {"project_id": pid, "reason": "export", "reload_project": True}, origin="desktop")
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Pipeline export failed for %s", pid)
        return _json_error(str(exc), status=500)


# ============================================================================
# Full 4-Domain Visual QA, Anti-Micro-Drift Linter, Pro Presets & Publishing Export Suite
# ============================================================================

async def wb_visual_qa_panel(request: web.Request) -> web.Response:
    """Run Full-Scope 4-Domain Visual QA on a single panel."""
    _check_ipc_auth(request)
    payload = await _read_json_body(request)
    project_id = str(payload.get("project_id") or "").strip()
    panel_id = str(payload.get("panel_id") or "").strip()
    if not project_id or not panel_id:
        return _json_error("project_id and panel_id are required", status=400)
    audit_scope = str(payload.get("audit_scope") or "full").strip().lower()
    if audit_scope not in ("full", "face", "body", "scene"):
        return _json_error("audit_scope must be 'full', 'face', 'body', or 'scene'", status=400)
    try:
        res = await inspect_panel_visual_consistency(
            session=request.app[KEY_SESSION],
            projects_dir=request.app[KEY_PROJECTS_DIR],
            project_id=project_id,
            panel_id=panel_id,
            vlm_config=payload.get("vlm_config") if isinstance(payload.get("vlm_config"), dict) else None,
            character_regions=payload.get("character_regions") if isinstance(payload.get("character_regions"), dict) else None,
            body_zones=payload.get("body_zones") if isinstance(payload.get("body_zones"), dict) else None,
            prev_panel_id=str(payload["prev_panel_id"]) if payload.get("prev_panel_id") else None,
            audit_scope=audit_scope,  # type: ignore[arg-type]
            persist_qa=bool(payload.get("persist_qa", True)),
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Visual QA panel audit failed for %s/%s", project_id, panel_id)
        return _json_error(str(exc), status=500)


async def wb_visual_qa_page(request: web.Request) -> web.Response:
    """Run Full-Scope 4-Domain Visual QA across every panel on a page."""
    _check_ipc_auth(request)
    payload = await _read_json_body(request)
    project_id = str(payload.get("project_id") or "").strip()
    if not project_id:
        return _json_error("project_id is required", status=400)
    try:
        page_num = int(payload.get("page") or 1)
    except (ValueError, TypeError):
        return _json_error("page must be an integer >= 1", status=400)
    if page_num < 1:
        return _json_error("page must be >= 1", status=400)
    audit_scope = str(payload.get("audit_scope") or "full").strip().lower()
    if audit_scope not in ("full", "face", "body", "scene"):
        return _json_error("audit_scope must be 'full', 'face', 'body', or 'scene'", status=400)
    try:
        res = await inspect_page_visual_consistency(
            session=request.app[KEY_SESSION],
            projects_dir=request.app[KEY_PROJECTS_DIR],
            project_id=project_id,
            page=page_num,
            vlm_config=payload.get("vlm_config") if isinstance(payload.get("vlm_config"), dict) else None,
            panel_character_regions=payload.get("panel_character_regions") if isinstance(payload.get("panel_character_regions"), dict) else None,
            panel_body_zones=payload.get("panel_body_zones") if isinstance(payload.get("panel_body_zones"), dict) else None,
            audit_scope=audit_scope,  # type: ignore[arg-type]
            persist_qa=bool(payload.get("persist_qa", True)),
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Visual QA page audit failed for %s page %s", project_id, page_num)
        return _json_error(str(exc), status=500)


async def wb_visual_qa_repair(request: web.Request) -> web.Response:
    """Run closed-loop Visual QA Self-Repair with auto-rollback & broadcast `scene_patch` event."""
    _check_ipc_auth(request)
    payload = await _read_json_body(request)
    project_id = str(payload.get("project_id") or "").strip()
    panel_id = str(payload.get("panel_id") or "").strip()
    if not project_id or not panel_id:
        return _json_error("project_id and panel_id are required", status=400)
    audit_scope = str(payload.get("audit_scope") or "full").strip().lower()
    if audit_scope not in ("full", "face", "body", "scene"):
        return _json_error("audit_scope must be 'full', 'face', 'body', or 'scene'", status=400)
    min_severity = str(payload.get("min_severity") or "medium").strip().lower()
    if min_severity not in ("low", "medium", "high"):
        return _json_error("min_severity must be 'low', 'medium', or 'high'", status=400)
    try:
        res = await repair_panel_defects(
            session=request.app[KEY_SESSION],
            projects_dir=request.app[KEY_PROJECTS_DIR],
            project_id=project_id,
            panel_id=panel_id,
            comfy_url=request.app[KEY_COMFY_URL],
            defects=payload.get("defects") if isinstance(payload.get("defects"), list) else None,
            vlm_config=payload.get("vlm_config") if isinstance(payload.get("vlm_config"), dict) else None,
            character_regions=payload.get("character_regions") if isinstance(payload.get("character_regions"), dict) else None,
            body_zones=payload.get("body_zones") if isinstance(payload.get("body_zones"), dict) else None,
            prev_panel_id=str(payload["prev_panel_id"]) if payload.get("prev_panel_id") else None,
            audit_scope=audit_scope,  # type: ignore[arg-type]
            max_rounds=max(1, min(3, int(payload.get("max_rounds") or 2))),
            min_severity=min_severity,  # type: ignore[arg-type]
            auto_rollback_on_regression=bool(payload.get("auto_rollback_on_regression", True)),
            seed=int(payload["seed"]) if payload.get("seed") is not None else -1,
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {
                "project_id": project_id,
                "page": res.get("page"),
                "panel_id": panel_id,
                "reason": "panel_auto_repair",
                "status": res.get("status"),
                "score_before": res.get("score_before"),
                "score_after": res.get("score_after"),
                "repaired": bool(res.get("repaired")),
                "rolled_back": bool(res.get("rolled_back")),
                "reload_page": True,
                "reload_project": True,
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except ComfyConnectionError as exc:
        return _no_cache_json({"error": str(exc), "code": "COMFYUI_OFFLINE"}, status=503)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Visual QA repair failed for %s/%s", project_id, panel_id)
        return _json_error(str(exc), status=500)


async def wb_characters_drift_lint(request: web.Request) -> web.Response:
    """Run Anti-Micro-Drift character design linter on project cast, saved template, or draft character slots."""
    _check_ipc_auth(request)
    payload = await _read_json_body(request, allow_empty=True)
    project_id = str(payload.get("project_id") or "").strip()
    character_id = str(payload.get("character_id") or "").strip()
    template_id = str(payload.get("template_id") or "").strip()
    apply_clean = bool(payload.get("apply_clean", False))

    try:
        target_chars: list[dict[str, Any]] = []
        source_mode = "draft"
        full_project_chars: list[dict[str, Any]] = []
        if isinstance(payload.get("characters"), list):
            target_chars = [c for c in payload["characters"] if isinstance(c, dict)]
        elif isinstance(payload.get("character"), dict):
            target_chars = [payload["character"]]
        elif template_id:
            source_mode = "template"
            tpl = await asyncio.to_thread(get_character_template, template_id)
            target_chars = [
                {
                    "id": tpl.get("id") or template_id,
                    "name": tpl.get("name") or template_id,
                    "slots": tpl.get("slots") or {},
                    "consistency_notes": tpl.get("consistency_notes") or "",
                }
            ]
        elif project_id:
            source_mode = "project"
            cfg = await asyncio.to_thread(get_project_config, request.app[KEY_PROJECTS_DIR], project_id)
            full_project_chars = list(cfg.get("characters") or [])
            if character_id:
                target_chars = [c for c in full_project_chars if str(c.get("id") or "") == character_id]
                if not target_chars:
                    return _json_error(f"Character '{character_id}' not found in '{project_id}'", status=404)
            else:
                target_chars = full_project_chars
        else:
            return _json_error("Provide 'project_id', 'template_id', 'character', or 'characters'.", status=400)

        res = await asyncio.to_thread(lint_and_suggest_drift_clean, target_chars)

        if apply_clean and res.get("changes"):
            if source_mode == "project" and project_id:
                cleaned_by_id = {str(c.get("id") or ""): c for c in res["cleaned_characters"]}
                merged_cast = [
                    cleaned_by_id.get(str(orig.get("id") or ""), orig) for orig in full_project_chars
                ]
                await asyncio.to_thread(
                    update_project_config,
                    request.app[KEY_PROJECTS_DIR],
                    project_id,
                    {"characters": merged_cast},
                )
                res["applied"] = True
                res["post_clean_warnings_count"] = len(
                    (await asyncio.to_thread(lint_and_suggest_drift_clean, res["cleaned_characters"]))["warnings"]
                )
                hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
                await hub.broadcast(
                    "scene_patch",
                    {
                        "project_id": project_id,
                        "reason": "characters_drift_cleaned",
                        "reload_project": True,
                    },
                    origin="desktop",
                )
            elif source_mode == "template" and template_id and res["cleaned_characters"]:
                c0 = res["cleaned_characters"][0]
                await asyncio.to_thread(
                    update_character_template,
                    template_id,
                    {
                        "slots": c0.get("slots"),
                        "consistency_notes": c0.get("consistency_notes"),
                    },
                )
                res["applied"] = True
                res["post_clean_warnings_count"] = len(
                    (await asyncio.to_thread(lint_and_suggest_drift_clean, res["cleaned_characters"]))["warnings"]
                )

        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Character drift-lint failed")
        return _json_error(str(exc), status=500)


async def wb_pro_presets_list(request: web.Request) -> web.Response:
    """List curated Beginner-to-Pro commercial Manga Style Presets."""
    return _no_cache_json(list_pro_presets())


async def wb_starter_stories_list(request: web.Request) -> web.Response:
    """List curated Chinese starter short-story templates paired with recommended Pro Style Presets."""
    return _no_cache_json(list_starter_stories())


async def wb_visual_qa_project(request: web.Request) -> web.Response:
    """Whole-Book 4-Domain Visual QA Overview across ALL rendered pages of a project."""
    _check_ipc_auth(request)
    payload = await _read_json_body(request)
    project_id = str(payload.get("project_id") or "").strip()
    if not project_id:
        return _json_error("project_id is required", status=400)
    audit_scope = str(payload.get("audit_scope") or "full").strip().lower()
    if audit_scope not in ("full", "face", "body", "scene"):
        return _json_error("audit_scope must be 'full', 'face', 'body', or 'scene'", status=400)
    raw_pages = payload.get("pages")
    page_list: list[int] | None = None
    if isinstance(raw_pages, list) and raw_pages:
        try:
            page_list = [int(p) for p in raw_pages if int(p) >= 1]
        except (ValueError, TypeError):
            return _json_error("pages must be a list of positive integers", status=400)
    try:
        res = await inspect_project_visual_consistency(
            session=request.app[KEY_SESSION],
            projects_dir=request.app[KEY_PROJECTS_DIR],
            project_id=project_id,
            vlm_config=payload.get("vlm_config") if isinstance(payload.get("vlm_config"), dict) else None,
            audit_scope=audit_scope,  # type: ignore[arg-type]
            persist_qa=bool(payload.get("persist_qa", True)),
            pages=page_list,
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Whole-book Visual QA failed for %s", project_id)
        return _json_error(str(exc), status=500)


async def wb_visual_qa_page_repair(request: web.Request) -> web.Response:
    """Batch Page Auto-Repair: sequentially repair flagged panels on a page with live WS `scene_patch` broadcasts."""
    _check_ipc_auth(request)
    payload = await _read_json_body(request)
    project_id = str(payload.get("project_id") or "").strip()
    if not project_id:
        return _json_error("project_id is required", status=400)
    try:
        page_num = int(payload.get("page") or 1)
    except (ValueError, TypeError):
        return _json_error("page must be an integer >= 1", status=400)
    if page_num < 1:
        return _json_error("page must be >= 1", status=400)
    audit_scope = str(payload.get("audit_scope") or "full").strip().lower()
    if audit_scope not in ("full", "face", "body", "scene"):
        return _json_error("audit_scope must be 'full', 'face', 'body', or 'scene'", status=400)
    min_severity = str(payload.get("min_severity") or "medium").strip().lower()
    if min_severity not in ("low", "medium", "high"):
        return _json_error("min_severity must be 'low', 'medium', or 'high'", status=400)

    hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]

    async def _on_panel_repaired(panel_res: dict[str, Any]) -> None:
        await hub.broadcast(
            "scene_patch",
            {
                "project_id": project_id,
                "page": page_num,
                "panel_id": panel_res.get("panel_id"),
                "reason": "page_auto_repair_panel",
                "status": panel_res.get("status"),
                "score_before": panel_res.get("score_before"),
                "score_after": panel_res.get("score_after"),
                "repaired": bool(panel_res.get("repaired")),
                "rolled_back": bool(panel_res.get("rolled_back")),
                "reload_page": True,
                "reload_project": True,
            },
            origin="desktop",
        )

    try:
        res = await repair_page_defects(
            session=request.app[KEY_SESSION],
            projects_dir=request.app[KEY_PROJECTS_DIR],
            project_id=project_id,
            page=page_num,
            comfy_url=request.app[KEY_COMFY_URL],
            panel_ids=payload.get("panel_ids") if isinstance(payload.get("panel_ids"), list) else None,
            max_panels=max(1, min(12, int(payload.get("max_panels") or 6))),
            max_rounds=max(1, min(3, int(payload.get("max_rounds") or 2))),
            min_severity=min_severity,  # type: ignore[arg-type]
            audit_scope=audit_scope,  # type: ignore[arg-type]
            auto_rollback_on_regression=bool(payload.get("auto_rollback_on_regression", True)),
            vlm_config=payload.get("vlm_config") if isinstance(payload.get("vlm_config"), dict) else None,
            panel_character_regions=payload.get("panel_character_regions") if isinstance(payload.get("panel_character_regions"), dict) else None,
            panel_body_zones=payload.get("panel_body_zones") if isinstance(payload.get("panel_body_zones"), dict) else None,
            seed=int(payload["seed"]) if payload.get("seed") is not None else -1,
            on_panel_repaired=_on_panel_repaired,
        )
        await hub.broadcast(
            "scene_patch",
            {
                "project_id": project_id,
                "page": page_num,
                "reason": "page_auto_repair_complete",
                "status": res.get("status"),
                "score_before": res.get("score_before"),
                "score_after": res.get("score_after"),
                "repaired_count": res.get("repaired_count", 0),
                "reload_page": True,
                "reload_project": True,
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except ComfyConnectionError as exc:
        return _no_cache_json({"error": str(exc), "code": "COMFYUI_OFFLINE"}, status=503)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Batch page visual QA repair failed for %s page %s", project_id, page_num)
        return _json_error(str(exc), status=500)


async def wb_page_smart_bubbles(request: web.Request) -> web.Response:
    """1-Click Smart Bubble Auto-Layout avoiding portrait head zones and panel edge clipping."""
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    page_num = int(request.match_info["page_num"])
    payload = await _read_json_body(request, allow_empty=True)
    try:
        res = await asyncio.to_thread(
            apply_smart_bubbles_to_page,
            request.app[KEY_PROJECTS_DIR],
            pid,
            page_num,
            force_all=bool(payload.get("force_all", False)),
            bubble_id=str(payload["bubble_id"]) if payload.get("bubble_id") else None,
            recompose=bool(payload.get("recompose", True)),
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {
                "project_id": pid,
                "page": page_num,
                "reason": "smart_bubbles",
                "relocated_count": res.get("relocated_count", 0),
                "reload_page": True,
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Smart bubbles auto-layout failed for %s page %s", pid, page_num)
        return _json_error(str(exc), status=500)


async def wb_project_apply_pro_preset(request: web.Request) -> web.Response:
    """One-click apply a curated Pro Preset to a project (style, fonts, BiRefNet BG, engine defaults, pacing)."""
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request)
    preset_id = str(payload.get("preset_id") or "").strip()
    if not preset_id:
        return _json_error("preset_id is required", status=400)
    try:
        res = await asyncio.to_thread(
            apply_pro_preset_to_project,
            request.app[KEY_PROJECTS_DIR],
            pid,
            preset_id,
            apply_fonts=bool(payload.get("apply_fonts", True)),
            recompile_prompts=bool(payload.get("recompile_prompts", False)),
            recompose=bool(payload.get("recompose", False)),
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {
                "project_id": pid,
                "reason": "pro_preset_applied",
                "preset_id": preset_id,
                "reload_project": True,
                "reload_page": bool(payload.get("recompose", False)),
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Applying pro preset %s to %s failed", preset_id, pid)
        return _json_error(str(exc), status=500)


async def wb_project_export_suite(request: web.Request) -> web.Response:
    """Pro Publishing Export Suite: export publication PDF, mobile Webtoon long-strip PNG(s), and universal CBZ archive."""
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request, allow_empty=True)
    raw_formats = payload.get("formats")
    if not raw_formats and payload.get("format"):
        raw_formats = [str(payload["format"])]
    try:
        res = await asyncio.to_thread(
            export_project_publishing_suite,
            request.app[KEY_PROJECTS_DIR],
            pid,
            allow_draft=payload.get("allow_draft") is True,
            formats=raw_formats if isinstance(raw_formats, list) else ["pdf", "webtoon", "cbz"],
            webtoon_width=int(payload.get("webtoon_width") or 800),
            webtoon_gutter=int(payload["webtoon_gutter"]) if payload.get("webtoon_gutter") is not None else 36,
            webtoon_max_height=int(payload.get("webtoon_max_height") or 16000),
            recompose=bool(payload.get("recompose", True)),
            language=str(payload["language"]) if payload.get("language") else None,
            aspect=str(payload.get("aspect") or "16:9"),
            bgm_preset=str(payload["bgm_preset"]).strip() if payload.get("bgm_preset") else None,
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {
                "project_id": pid,
                "reason": "export_suite",
                "language": res.get("language"),
                "formats": res.get("formats_exported"),
                "pdf_url": res.get("pdf_url"),
                "webtoon_url": res.get("webtoon_url"),
                "cbz_url": res.get("cbz_url"),
                "animatic_html_url": res.get("animatic_html_url"),
                "reload_project": True,
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except IncompleteArtwork as exc:
        return _no_cache_json({"error": str(exc), "code": "incomplete_artwork", "artwork": exc.report}, status=409)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Export suite failed for %s", pid)
        return _json_error(str(exc), status=500)


# ============================================================================
# Milestone 4 Wave A: Visual FX Studio, Live Layout Director, Director Chips & A/B Compare
# ============================================================================

async def wb_sfx_presets_list(request: web.Request) -> web.Response:
    return _no_cache_json(list_sfx_and_fx_presets())


async def wb_page_templates_list(request: web.Request) -> web.Response:
    templates = list_page_templates_with_slots()
    return _no_cache_json({"templates": templates, "count": len(templates)})


async def wb_director_chips_list(request: web.Request) -> web.Response:
    return _no_cache_json(list_director_chips())


async def wb_panel_set_fx(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    panel_id = request.match_info["panel_id"]
    payload = await _read_json_body(request)
    fx_layers = payload.get("fx_layers")
    if not isinstance(fx_layers, list):
        return _json_error("fx_layers must be a list", status=400)
    page_raw = payload.get("page")
    page_num = int(page_raw) if page_raw is not None and str(page_raw).strip() != "" else None
    try:
        res = await asyncio.to_thread(
            set_panel_fx,
            request.app[KEY_PROJECTS_DIR],
            pid,
            panel_id,
            fx_layers,
            page=page_num,
            recompose=bool(payload.get("recompose", True)),
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {
                "project_id": pid,
                "page": res.get("page"),
                "panel_id": panel_id,
                "reason": "panel_fx_updated",
                "fx_layers": res.get("fx_layers"),
                "reload_page": True,
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Setting panel FX failed for %s/%s", pid, panel_id)
        return _json_error(str(exc), status=500)


async def wb_page_sticker_add(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    page_num = int(request.match_info["page_num"])
    payload = await _read_json_body(request)
    kind = str(payload.get("kind") or "").strip()
    if not kind:
        return _json_error("kind is required", status=400)
    try:
        res = await asyncio.to_thread(
            add_page_sticker,
            request.app[KEY_PROJECTS_DIR],
            pid,
            page_num,
            kind=kind,
            panel_id=str(payload["panel_id"]) if payload.get("panel_id") else None,
            x=float(payload["x"]) if payload.get("x") is not None else None,
            y=float(payload["y"]) if payload.get("y") is not None else None,
            pos_x=float(payload["pos_x"]) if payload.get("pos_x") is not None else None,
            pos_y=float(payload["pos_y"]) if payload.get("pos_y") is not None else None,
            size=float(payload["size"]) if payload.get("size") is not None else None,
            rotation=float(payload.get("rotation") or 0.0),
            color=str(payload.get("color") or ""),
            opacity=float(payload.get("opacity", 1.0)),
            recompose=bool(payload.get("recompose", True)),
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {
                "project_id": pid,
                "page": page_num,
                "reason": "sticker_added",
                "sticker": res.get("sticker"),
                "reload_page": True,
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError, TypeError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Adding sticker failed for %s page %s", pid, page_num)
        return _json_error(str(exc), status=500)


async def wb_page_sticker_delete(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    page_num = int(request.match_info["page_num"])
    sticker_id = str(request.match_info["sticker_id"] or "").strip()
    recompose_q = str(request.query.get("recompose", "true")).lower()
    recompose = recompose_q not in ("0", "false", "no")
    try:
        res = await asyncio.to_thread(
            delete_page_sticker,
            request.app[KEY_PROJECTS_DIR],
            pid,
            page_num,
            sticker_id,
            recompose=recompose,
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {
                "project_id": pid,
                "page": page_num,
                "reason": "sticker_deleted",
                "deleted_sticker_id": sticker_id,
                "reload_page": True,
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except (FileNotFoundError, KeyError) as exc:
        return _json_error(str(exc), status=404)
    except ValueError as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Deleting sticker %s failed for %s page %s", sticker_id, pid, page_num)
        return _json_error(str(exc), status=500)


async def wb_page_layout_template(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    page_num = int(request.match_info["page_num"])
    payload = await _read_json_body(request)
    template_id = str(payload.get("template_id") or "").strip()
    if not template_id:
        return _json_error("template_id is required", status=400)
    try:
        res = await asyncio.to_thread(
            apply_layout_template_to_page,
            request.app[KEY_PROJECTS_DIR],
            pid,
            page_num,
            template_id,
            recompose=bool(payload.get("recompose", True)),
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {
                "project_id": pid,
                "page": page_num,
                "reason": "layout_template_applied",
                "template_id": template_id,
                "reload_page": True,
                "reload_project": True,
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Switching layout template failed for %s page %s", pid, page_num)
        return _json_error(str(exc), status=500)


async def wb_page_swap_panels(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    page_num = int(request.match_info["page_num"])
    payload = await _read_json_body(request)
    panel_a_id = str(payload.get("panel_a_id") or "").strip()
    panel_b_id = str(payload.get("panel_b_id") or "").strip()
    if not panel_a_id or not panel_b_id:
        return _json_error("panel_a_id and panel_b_id are required", status=400)
    try:
        res = await asyncio.to_thread(
            swap_page_panels,
            request.app[KEY_PROJECTS_DIR],
            pid,
            page_num,
            panel_a_id,
            panel_b_id,
            recompose=bool(payload.get("recompose", True)),
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {
                "project_id": pid,
                "page": page_num,
                "reason": "panels_swapped",
                "panel_a_id": panel_a_id,
                "panel_b_id": panel_b_id,
                "reload_page": True,
                "reload_project": True,
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Swapping panels %s <-> %s failed for %s page %s", panel_a_id, panel_b_id, pid, page_num)
        return _json_error(str(exc), status=500)


async def wb_page_style_update(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    page_num = int(request.match_info["page_num"])
    payload = await _read_json_body(request)
    try:
        res = await asyncio.to_thread(
            update_page_style,
            request.app[KEY_PROJECTS_DIR],
            pid,
            page_num,
            page_mood=str(payload["page_mood"]) if payload.get("page_mood") is not None else None,
            border_width=int(payload["border_width"]) if payload.get("border_width") is not None else None,
            gutter_scale=float(payload["gutter_scale"]) if payload.get("gutter_scale") is not None else None,
            panel_bleed_map=payload.get("panel_bleed_map") if isinstance(payload.get("panel_bleed_map"), dict) else None,
            recompose=bool(payload.get("recompose", True)),
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {
                "project_id": pid,
                "page": page_num,
                "reason": "page_style_updated",
                "page_mood": res.get("page_mood"),
                "border_width": res.get("border_width"),
                "gutter_scale": res.get("gutter_scale"),
                "reload_page": True,
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError, TypeError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Updating page style failed for %s page %s", pid, page_num)
        return _json_error(str(exc), status=500)


async def wb_panel_director_chips(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    panel_id = request.match_info["panel_id"]
    payload = await _read_json_body(request)
    chips = payload.get("chips")
    if not isinstance(chips, list):
        return _json_error("chips must be a list of director chip IDs", status=400)
    try:
        res = await asyncio.to_thread(
            apply_director_chips_to_panel,
            request.app[KEY_PROJECTS_DIR],
            pid,
            panel_id,
            [str(c) for c in chips],
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "panel_params_updated",
            {
                "project_id": pid,
                "page": res.get("page"),
                "panel_id": panel_id,
                "generation_params": res.get("generation_params"),
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Applying director chips failed for %s/%s", pid, panel_id)
        return _json_error(str(exc), status=500)


async def wb_panel_compare_versions(request: web.Request) -> web.Response:
    pid = request.match_info["project_id"]
    panel_id = request.match_info["panel_id"]
    if request.method.upper() == "POST":
        _check_ipc_auth(request)
        payload = await _read_json_body(request)
        raw_a = payload.get("version_a")
        raw_b = payload.get("version_b")
    else:
        raw_a = request.query.get("version_a")
        raw_b = request.query.get("version_b")
    try:
        va = int(raw_a)  # type: ignore[arg-type]
        vb = int(raw_b)  # type: ignore[arg-type]
        if va < 1 or vb < 1:
            return _json_error("version_a and version_b must be integers >= 1", status=400)
    except (TypeError, ValueError):
        return _json_error("version_a and version_b are required integers >= 1", status=400)
    try:
        res = await asyncio.to_thread(
            compare_panel_versions,
            request.app[KEY_PROJECTS_DIR],
            pid,
            panel_id,
            va,
            vb,
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Comparing versions failed for %s/%s", pid, panel_id)
        return _json_error(str(exc), status=500)


# ============================================================================
# Milestone 4 Wave B: Living Motion Manga Animatic Timeline & Global Multi-Language Localization
# ============================================================================

async def wb_project_animatic_timeline(request: web.Request) -> web.Response:
    pid = request.match_info["project_id"]
    lang = str(request.query.get("language") or "").strip() or None
    pages_raw = str(request.query.get("pages") or "").strip()
    page_list: list[int] | None = None
    if pages_raw:
        try:
            page_list = [int(x.strip()) for x in pages_raw.split(",") if x.strip()]
        except ValueError:
            return _json_error("pages query param must be comma-separated integers", status=400)
    try:
        res = await asyncio.to_thread(
            build_animatic_timeline,
            request.app[KEY_PROJECTS_DIR],
            pid,
            language=lang,
            pages=page_list,
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Building animatic timeline failed for %s", pid)
        return _json_error(str(exc), status=500)


async def wb_project_localization_status(request: web.Request) -> web.Response:
    pid = request.match_info["project_id"]
    try:
        res = await asyncio.to_thread(get_project_localization_status, request.app[KEY_PROJECTS_DIR], pid)
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Reading localization status failed for %s", pid)
        return _json_error(str(exc), status=500)


async def wb_project_localize_pages(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request)
    target_lang = str(payload.get("target_lang") or "").strip()
    if not target_lang:
        return _json_error("target_lang is required (zh | en | ja | ko)", status=400)
    raw_pages = payload.get("pages")
    page_list: list[int] | None = None
    if isinstance(raw_pages, list) and raw_pages:
        try:
            page_list = [int(p) for p in raw_pages if int(p) >= 1]
        except (ValueError, TypeError):
            return _json_error("pages must be a list of positive integers", status=400)
    try:
        res = await asyncio.to_thread(
            localize_project_pages,
            request.app[KEY_PROJECTS_DIR],
            pid,
            target_lang,
            pages=page_list,
            use_llm=bool(payload.get("use_llm", True)),
            llm_config=payload.get("llm_config") if isinstance(payload.get("llm_config"), dict) else None,
            glossary=payload.get("glossary") if isinstance(payload.get("glossary"), dict) else None,
            activate=bool(payload.get("activate", True)),
            recompose=bool(payload.get("recompose", True)),
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {
                "project_id": pid,
                "reason": "project_localized",
                "target_lang": res.get("target_lang"),
                "active_language": res.get("active_language"),
                "available_languages": res.get("available_languages"),
                "reload_page": True,
                "reload_project": True,
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Localizing project %s -> %s failed", pid, target_lang)
        return _json_error(str(exc), status=500)


async def wb_project_set_language(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request)
    lang = str(payload.get("language") or "").strip()
    if not lang:
        return _json_error("language is required (zh | en | ja | ko)", status=400)
    try:
        res = await asyncio.to_thread(
            set_project_active_language,
            request.app[KEY_PROJECTS_DIR],
            pid,
            lang,
            recompose=bool(payload.get("recompose", True)),
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {
                "project_id": pid,
                "reason": "language_switched",
                "active_language": res.get("active_language"),
                "available_languages": res.get("available_languages"),
                "reload_page": True,
                "reload_project": True,
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Switching language for %s -> %s failed", pid, lang)
        return _json_error(str(exc), status=500)


async def wb_page_translation_update(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    page_num = int(request.match_info["page_num"])
    bubble_id = str(request.match_info["bubble_id"] or "").strip()
    payload = await _read_json_body(request)
    lang = str(payload.get("language") or "").strip()
    if not lang:
        return _json_error("language is required (zh | en | ja | ko)", status=400)
    if "text" not in payload or payload["text"] is None:
        return _json_error("text is required", status=400)
    try:
        res = await asyncio.to_thread(
            update_bubble_translation,
            request.app[KEY_PROJECTS_DIR],
            pid,
            page_num,
            bubble_id,
            lang,
            str(payload["text"]),
            recompose=bool(payload.get("recompose", True)),
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {
                "project_id": pid,
                "page": page_num,
                "bubble_id": bubble_id,
                "language": res.get("language"),
                "reason": "translation_updated",
                "reload_page": True,
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except (FileNotFoundError, KeyError) as exc:
        return _json_error(str(exc), status=404)
    except ValueError as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Updating translation failed for %s p%s/%s", pid, page_num, bubble_id)
        return _json_error(str(exc), status=500)


# ============================================================================
# Milestone 5: GPU VRAM Guard, gflow Status, Voice Casting, Zero-VRAM MP4 & Single-Shot Cloud Video
# ============================================================================

async def wb_vram_status(request: web.Request) -> web.Response:
    comfy_url = request.query.get("comfy_url") or request.app[KEY_COMFY_URL]
    res = await get_vram_status(comfy_url, session=request.app[KEY_SESSION])
    return _no_cache_json(res)


async def wb_vram_release(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    payload = await _read_json_body(request, allow_empty=True)
    comfy_url = str(payload.get("comfy_url") or request.app[KEY_COMFY_URL])
    res = await release_vram(comfy_url, session=request.app[KEY_SESSION])
    return _no_cache_json(res)


async def wb_vram_policy_put(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    payload = await _read_json_body(request)
    try:
        updated = set_vram_policy(
            auto_release_enabled=payload["auto_release_enabled"] if "auto_release_enabled" in payload else None,
            idle_timeout_sec=int(payload["idle_timeout_sec"]) if payload.get("idle_timeout_sec") is not None else None,
        )
        status = await get_vram_status(request.app[KEY_COMFY_URL], session=request.app[KEY_SESSION])
        return _no_cache_json(
            {
                "ok": True,
                "auto_release_enabled": updated["auto_release_enabled"],
                "idle_timeout_sec": updated["idle_timeout_sec"],
                "status": status,
            }
        )
    except (ValueError, TypeError) as exc:
        return _json_error(str(exc), status=400)


async def wb_gflow_status(request: web.Request) -> web.Response:
    force_refresh = str(request.query.get("refresh") or "").strip().lower() in ("1", "true", "yes")
    res = await asyncio.to_thread(get_gflow_status, force_refresh=force_refresh)
    return _no_cache_json(res)


async def wb_animatic_voices_get(request: web.Request) -> web.Response:
    pid = request.match_info["project_id"]
    lang = str(request.query.get("lang") or request.query.get("language") or "").strip() or None
    try:
        res = await asyncio.to_thread(get_animatic_voice_cast, request.app[KEY_PROJECTS_DIR], pid, lang=lang)
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except ValueError as exc:
        return _json_error(str(exc), status=400)


async def wb_animatic_voices_put(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request)
    voices = payload.get("voices")
    if voices is None:
        return _json_error("voices is required (dict or list of speaker voice configs)", status=400)
    lang = str(payload.get("lang") or payload.get("language") or "").strip() or None
    try:
        res = await asyncio.to_thread(
            set_animatic_voice_cast, request.app[KEY_PROJECTS_DIR], pid, voices, lang=lang
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except ValueError as exc:
        return _json_error(str(exc), status=400)


async def wb_project_export_animatic_mp4(request: web.Request) -> web.Response:
    """Start tracked Zero-VRAM real MP4 Dynamic Animatic + AI Voiceover export job (HTTP 202)."""
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request, allow_empty=True)
    jm: WorkbenchJobManager = request.app[KEY_JOB_MANAGER]
    try:
        job = jm.start_animatic_mp4_job(pid, payload)
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast("job_event", {"action": "started", "job": job}, origin="desktop")
        return _no_cache_json(job, status=202)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Failed starting animatic MP4 export for %s", pid)
        return _json_error(str(exc), status=500)


async def wb_animatic_beat_gflow_video(request: web.Request) -> web.Response:
    """Single-shot cloud AI motion-clip upgrade (`gflow video i2v`) with dry-run gate, concurrency=1 lock & zero auto-retry."""
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request)
    panel_id = str(payload.get("panel_id") or "").strip()
    if not panel_id:
        return _json_error("panel_id is required", status=400)
    try:
        res = await asyncio.to_thread(
            upgrade_beat_gflow_video,
            request.app[KEY_PROJECTS_DIR],
            pid,
            panel_id=panel_id,
            page=int(payload["page"]) if payload.get("page") is not None else None,
            model=str(payload.get("model") or "veo-lite"),
            duration=int(payload.get("duration") or 4),
            aspect=str(payload.get("aspect") or "16:9"),
            prompt=str(payload.get("prompt") or ""),
            max_credits=int(payload["max_credits"]) if payload.get("max_credits") is not None else 30,
            confirm_spend=payload.get("confirm_spend") is True,
        )
        if res.get("ok") and not res.get("requires_confirmation"):
            hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
            await hub.broadcast(
                "scene_patch",
                {
                    "project_id": pid,
                    "panel_id": panel_id,
                    "reason": "animatic_clip_upgraded",
                    "clip_url": res.get("clip_url"),
                    "reload_project": True,
                },
                origin="desktop",
            )
        return _no_cache_json(res, status=200 if res.get("ok") else 400)
    except GflowBusyError as exc:
        return _no_cache_json({"ok": False, "error": str(exc), "code": "GFLOW_BUSY"}, status=409)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError, TypeError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("gflow beat upgrade failed for %s/%s", pid, panel_id)
        return _json_error(str(exc), status=500)


async def wb_animatic_clips_list(request: web.Request) -> web.Response:
    pid = request.match_info["project_id"]
    try:
        res = await asyncio.to_thread(list_animatic_clips, request.app[KEY_PROJECTS_DIR], pid)
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)


async def wb_animatic_living_panels_get(request: web.Request) -> web.Response:
    pid = request.match_info["project_id"]
    try:
        res = await asyncio.to_thread(get_animatic_living_panels, request.app[KEY_PROJECTS_DIR], pid)
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)


async def wb_animatic_living_panel_put(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request)
    panel_id = str(payload.get("panel_id") or "").strip()
    if not panel_id:
        return _json_error("panel_id is required", status=400)
    try:
        res = await asyncio.to_thread(
            set_animatic_living_panel,
            request.app[KEY_PROJECTS_DIR],
            pid,
            panel_id=panel_id,
            page=int(payload["page"]) if payload.get("page") is not None else None,
            mode=str(payload.get("mode") or "living_fx"),
            preset=str(payload["preset"]) if payload.get("preset") is not None else None,
            atmosphere=str(payload["atmosphere"]) if payload.get("atmosphere") is not None else None,
            intensity=float(payload["intensity"]) if payload.get("intensity") is not None else None,
            loop=bool(payload["loop"]) if payload.get("loop") is not None else None,
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {
                "project_id": pid,
                "page": res.get("page"),
                "panel_id": panel_id,
                "mode": res["panel"]["mode"],
                "preset": res["panel"]["preset"],
                "reason": "living_panel_updated",
                "reload_project": True,
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError, TypeError) as exc:
        return _json_error(str(exc), status=400)


async def wb_animatic_living_panels_auto_populate(request: web.Request) -> web.Response:
    """1-Click Whole-Book Smart Mood-Matched Living Panels assignment (never overwrites gflow_video clips)."""
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request, allow_empty=True)
    try:
        res = await asyncio.to_thread(
            auto_populate_living_panels,
            request.app[KEY_PROJECTS_DIR],
            pid,
            overwrite=bool(payload.get("overwrite", False)),
            max_per_page=int(payload.get("max_per_page") or 1),
            target_ratio=float(payload["target_ratio"]) if payload.get("target_ratio") is not None else 0.20,
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {
                "project_id": pid,
                "reason": "living_panels_auto_populated",
                "assigned_count": res.get("assigned_count", 0),
                "configured_living_count": res.get("configured_living_count", 0),
                "reload_project": True,
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError, TypeError) as exc:
        return _json_error(str(exc), status=400)


# ============================================================================
# Milestone 7: Built-In Procedural Manga BGM Studio, 2100 Telemetry & Auto-Palette
# ============================================================================

async def wb_bgm_catalog(_request: web.Request) -> web.Response:
    """List the 6 built-in commercial procedural loopable Manga BGM presets."""
    presets = list_bgm_presets()
    return _no_cache_json({"ok": True, "presets": presets, "bgm_presets": presets})


async def wb_bgm_preview(request: web.Request) -> web.StreamResponse:
    """HTTP 206 Range-capable `.mp3` preview stream for a built-in commercial procedural BGM preset."""
    preset_id = str(request.match_info.get("preset_id") or "").strip().lower()
    if not preset_id:
        return _json_error("preset_id is required", status=400)
    try:
        mp3_path = await asyncio.to_thread(ensure_bgm_preset_mp3, preset_id)
        return web.FileResponse(
            mp3_path,
            headers={
                "Content-Type": "audio/mpeg",
                "Cache-Control": "public, max-age=86400",
            },
        )
    except ValueError as exc:
        return _json_error(str(exc), status=404)
    except Exception as exc:
        LOGGER.exception("Failed serving BGM preview for %s", preset_id)
        return _json_error(str(exc), status=500)


async def wb_sfx_catalog(_request: web.Request) -> web.Response:
    """List the 8 built-in 0-VRAM procedural comic SFX cues with HTTP 206 preview URLs."""
    cues = list_comic_sfx_presets()
    return _no_cache_json({"ok": True, "cues": cues, "sfx_presets": cues})


async def wb_sfx_preview(request: web.Request) -> web.StreamResponse:
    """HTTP 206 Range-capable `.mp3` preview stream for a built-in procedural comic SFX cue."""
    sfx_id = str(request.match_info.get("sfx_id") or "").strip().lower()
    if not sfx_id:
        return _json_error("sfx_id is required", status=400)
    try:
        mp3_path = await asyncio.to_thread(ensure_comic_sfx_mp3, sfx_id)
        return web.FileResponse(
            mp3_path,
            headers={
                "Content-Type": "audio/mpeg",
                "Cache-Control": "public, max-age=86400",
            },
        )
    except ValueError as exc:
        return _json_error(str(exc), status=404)
    except Exception as exc:
        LOGGER.exception("Failed serving comic SFX preview for %s", sfx_id)
        return _json_error(str(exc), status=500)


async def wb_animatic_panel_layers(request: web.Request) -> web.Response:
    """Decompose or serve disk-cached 0-VRAM 2.5D layers (`bg_url`, `fg_url`, `glow_mask_url`) for a panel."""
    if request.method == "POST":
        _check_ipc_auth(request)
        payload = await _read_json_body(request, allow_empty=True)
        force = bool(payload.get("force", False))
    else:
        force = str(request.query.get("force") or "").strip().lower() in ("1", "true", "yes")
    pid = request.match_info["project_id"]
    panel_id = request.match_info["panel_id"]
    try:
        res = await asyncio.to_thread(
            ensure_panel_25d_layers,
            request.app[KEY_PROJECTS_DIR],
            pid,
            panel_id,
            force=force,
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Failed decomposing 2.5D layers for %s/%s", pid, panel_id)
        return _json_error(str(exc), status=500)


async def wb_project_telemetry(request: web.Request) -> web.Response:
    """Return 2100 Studio Telemetry (pages, panels, bubbles, living panels, clips, languages, recommended BGM, exports)."""
    pid = request.match_info["project_id"]
    try:
        res = await asyncio.to_thread(compute_project_studio_telemetry, request.app[KEY_PROJECTS_DIR], pid)
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)


async def wb_page_ambient_palette(request: web.Request) -> web.Response:
    """Return cached 3-stop RGB ambient cinema palette + suggested living_fx & bgm_preset for a page."""
    pid = request.match_info["project_id"]
    page_num = int(request.match_info["page_num"])
    try:
        res = await asyncio.to_thread(compute_page_ambient_palette, request.app[KEY_PROJECTS_DIR], pid, page_num)
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)


async def wb_page_audio_waveform(request: web.Request) -> web.Response:
    """Return normalized 0..1 audio amplitude peaks per panel from cached TTS .mp3 files (with text-rhythm fallback)."""
    pid = request.match_info["project_id"]
    page_num = int(request.match_info["page_num"])
    lang = str(request.query.get("lang") or "").strip() or None
    try:
        bins = int(request.query.get("bins") or 24)
    except ValueError:
        return _json_error("bins must be an integer", status=400)
    try:
        res = await asyncio.to_thread(
            compute_page_audio_waveform,
            request.app[KEY_PROJECTS_DIR],
            pid,
            page_num,
            lang=lang,
            bins=bins,
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)


async def wb_project_export_collector_bundle(request: web.Request) -> web.Response:
    """1-Click Collector's Edition Master Bundle (`{project_id}_collector_bundle.zip`) with instant download URL."""
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request, allow_empty=True)
    try:
        res = await asyncio.to_thread(
            export_project_collector_bundle,
            request.app[KEY_PROJECTS_DIR],
            pid,
            include_pages_png=bool(payload.get("include_pages_png", False)),
            include_source_pages=bool(payload.get("include_source_pages", False)),
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {
                "project_id": pid,
                "reason": "collector_bundle_exported",
                "download_url": res.get("download_url"),
                "filename": res.get("filename"),
                "size_bytes": res.get("size_bytes"),
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Failed building collector bundle for %s", pid)
        return _json_error(str(exc), status=500)


async def wb_project_export_share_poster(request: web.Request) -> web.Response:
    """Render a crisp `1200x1600` 2100 Commercial Share Poster PNG (0 GPU VRAM) for Xiaohongshu / Bilibili / X."""
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request, allow_empty=True)
    try:
        res = await asyncio.to_thread(
            export_project_share_poster,
            request.app[KEY_PROJECTS_DIR],
            pid,
            page=int(payload.get("page") or 1),
            theme=str(payload.get("theme") or "obsidian"),
            title_override=str(payload.get("title_override") or ""),
            tagline=str(payload.get("tagline") or ""),
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {
                "project_id": pid,
                "reason": "share_poster_exported",
                "download_url": res.get("download_url"),
                "filename": res.get("filename"),
                "size_bytes": res.get("size_bytes"),
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError, TypeError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Failed exporting share poster for %s", pid)
        return _json_error(str(exc), status=500)


# ============================================================================
# Milestone 10: Style Lock v2 (Style Bible, 0-VRAM Coherence Audit & Ink-Protected Tone Harmonizer)
# ============================================================================

async def wb_project_style_lock_get(request: web.Request) -> web.Response:
    """Return persistent Style Bible v2 settings & ranked candidate Master Style Anchor panels."""
    pid = request.match_info["project_id"]
    try:
        res = await asyncio.to_thread(get_project_style_lock, request.app[KEY_PROJECTS_DIR], pid)
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)


async def wb_project_style_lock_post(request: web.Request) -> web.Response:
    """Persist partial Style Bible v2 updates (or auto-pick Master Style Anchor) with live WS sync."""
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request, allow_empty=True)
    try:
        res = await asyncio.to_thread(
            update_project_style_lock,
            request.app[KEY_PROJECTS_DIR],
            pid,
            payload,
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {
                "project_id": pid,
                "reason": "style_lock_updated",
                "master_style_anchor_path": (res.get("style_bible") or {}).get("master_style_anchor_path", ""),
                "reload_project": True,
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError, TypeError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Failed updating style lock for %s", pid)
        return _json_error(str(exc), status=500)


async def wb_project_style_coherence_audit(request: web.Request) -> web.Response:
    """Run zero-VRAM forensic Style Coherence Audit across all panels & reference sheets."""
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    try:
        res = await asyncio.to_thread(audit_project_style_coherence, request.app[KEY_PROJECTS_DIR], pid)
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Style coherence audit failed for %s", pid)
        return _json_error(str(exc), status=500)


async def wb_project_harmonize_scene_tone(request: web.Request) -> web.Response:
    """Run reversible, ink-protected per-scene CIELAB tone harmonization (or revert to original backups)."""
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request, allow_empty=True)
    raw_pages = payload.get("pages")
    pages_arg: list[int] | None = None
    if isinstance(raw_pages, list) and raw_pages:
        try:
            pages_arg = [int(x) for x in raw_pages]
        except (TypeError, ValueError):
            return _json_error("pages must be a list of 1-based integers", status=400)
    strength_arg: float | None = None
    if payload.get("strength") is not None:
        try:
            strength_arg = float(payload["strength"])
        except (TypeError, ValueError):
            return _json_error("strength must be a float in [0.0, 0.45]", status=400)
    try:
        res = await asyncio.to_thread(
            harmonize_project_scene_tone,
            request.app[KEY_PROJECTS_DIR],
            pid,
            pages=pages_arg,
            strength=strength_arg,
            backup=bool(payload.get("backup", True)),
            revert=bool(payload.get("revert", False)),
            recompose=bool(payload.get("recompose", True)),
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {
                "project_id": pid,
                "reason": "scene_tone_harmonized",
                "reverted": bool(res.get("reverted")),
                "affected_pages": res.get("affected_pages", []),
                "panels_processed": res.get("panels_processed", 0),
                "reload_page": True,
                "reload_project": True,
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError, TypeError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Scene tone harmonization failed for %s", pid)
        return _json_error(str(exc), status=500)


async def wb_project_polish(request: web.Request) -> web.Response:
    """Run reversible 0-VRAM Commercial Manga Polish (highlight roll-off + tone harmonize + ink crispness) or revert."""
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request, allow_empty=True)
    raw_pages = payload.get("pages")
    pages_arg: list[int] | None = None
    if isinstance(raw_pages, list) and raw_pages:
        try:
            pages_arg = [int(x) for x in raw_pages]
        except (TypeError, ValueError):
            return _json_error("pages must be a list of 1-based integers", status=400)
    raw_panels = payload.get("panel_ids")
    panels_arg: list[str] | None = None
    if isinstance(raw_panels, list) and raw_panels:
        panels_arg = [str(x).strip() for x in raw_panels if str(x).strip()]
    strength_arg: float | None = None
    if payload.get("harmonize_strength") is not None:
        try:
            strength_arg = float(payload["harmonize_strength"])
        except (TypeError, ValueError):
            return _json_error("harmonize_strength must be a float in [0.0, 0.45]", status=400)
    recompose_flag = bool(payload.get("recompose", True))
    try:
        res = await asyncio.to_thread(
            polish_project_panels,
            request.app[KEY_PROJECTS_DIR],
            pid,
            pages=pages_arg,
            panel_ids=panels_arg,
            harmonize_strength=strength_arg,
            backup=bool(payload.get("backup", True)),
            revert=bool(payload.get("revert", False)),
            recompose=recompose_flag,
        )
        if recompose_flag and res.get("affected_pages"):
            hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
            await hub.broadcast(
                "scene_patch",
                {
                    "project_id": pid,
                    "reason": "commercial_polished",
                    "reverted": bool(res.get("reverted")),
                    "affected_pages": res.get("affected_pages", []),
                    "panels_processed": res.get("panels_processed", 0),
                    "has_backup": bool(res.get("has_backup")),
                    "reload_page": True,
                    "reload_project": True,
                },
                origin="desktop",
            )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError, TypeError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Commercial polish failed for %s", pid)
        return _json_error(str(exc), status=500)


# ============================================================================
# Async Generation Jobs & Live SSE Progress
# ============================================================================

async def wb_start_job(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    payload = await _read_json_body(request)
    jm: WorkbenchJobManager = request.app[KEY_JOB_MANAGER]
    try:
        job = jm.start_job(request.app[KEY_SESSION], payload)
        return _no_cache_json(job, status=202)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)
    except Exception as exc:
        LOGGER.exception("Failed to start generation job")
        return _json_error(str(exc), status=400)


async def wb_list_jobs(request: web.Request) -> web.Response:
    jm: WorkbenchJobManager = request.app[KEY_JOB_MANAGER]
    return _no_cache_json({"jobs": jm.list_jobs()[:30]})


async def wb_get_job(request: web.Request) -> web.Response:
    jm: WorkbenchJobManager = request.app[KEY_JOB_MANAGER]
    job = jm.get_job(request.match_info["job_id"])
    if not job:
        return _json_error("Job not found", status=404)
    return _no_cache_json(job)


async def wb_cancel_job(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    jm: WorkbenchJobManager = request.app[KEY_JOB_MANAGER]
    job = jm.get_job(request.match_info["job_id"])
    if job and job.get("status") != "running":
        return _no_cache_json({"status": job["status"]})
    ok = jm.cancel_job(request.match_info["job_id"])
    if not ok:
        return _json_error("Job not found", status=404)
    return _no_cache_json({"status": "cancelled"})


async def wb_job_events_sse(request: web.Request) -> web.StreamResponse:
    """Real-time Server-Sent Events stream pushing per-page & per-panel drawing progress."""
    job_id = request.match_info["job_id"]
    jm: WorkbenchJobManager = request.app[KEY_JOB_MANAGER]
    job = jm.get_job(job_id)
    if not job:
        return _json_error("Job not found", status=404)

    resp = web.StreamResponse(
        status=200,
        reason="OK",
        headers={
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
    await resp.prepare(request)

    async def _send(event_name: str, data_obj: Any) -> None:
        chunk = f"event: {event_name}\ndata: {json.dumps(data_obj, ensure_ascii=False)}\n\n".encode("utf-8")
        await resp.write(chunk)

    await _send("snapshot", job)
    if job["status"] in ("done", "failed", "cancelled", "paused"):
        await resp.write_eof()
        return resp

    q = jm.subscribe(job_id)
    try:
        while True:
            try:
                evt = await asyncio.wait_for(q.get(), timeout=15.0)
                await _send(evt["event"], evt)
                if evt["event"] in ("job_completed", "job_failed", "job_cancelled", "workflow_gate_paused"):
                    break
            except asyncio.TimeoutError:
                await resp.write(b": keepalive\n\n")
                if job["status"] in ("done", "failed", "cancelled", "paused"):
                    await _send("snapshot", job)
                    break
    except (ConnectionResetError, asyncio.CancelledError):
        pass
    finally:
        jm.unsubscribe(job_id, q)
    try:
        await resp.write_eof()
    except Exception:
        pass
    return resp


async def wb_style_templates_list(request: web.Request) -> web.Response:
    """List built-in + custom commercial comic/manga Style Templates with live local LoRA/model readiness."""
    category = str(request.query.get("category") or "").strip() or None
    architecture = str(request.query.get("architecture") or "").strip() or None
    color_mode = str(request.query.get("color_mode") or "").strip() or None
    search = str(request.query.get("search") or "").strip() or None
    include_builtin = str(request.query.get("include_builtin") or "true").strip().lower() not in ("0", "false", "no")
    include_custom = str(request.query.get("include_custom") or "true").strip().lower() not in ("0", "false", "no")
    res = await asyncio.to_thread(
        list_style_templates,
        category=category,
        architecture=architecture,
        color_mode=color_mode,
        search=search,
        include_builtin=include_builtin,
        include_custom=include_custom,
    )
    return _no_cache_json(res)


async def wb_style_templates_get(request: web.Request) -> web.Response:
    tpl_id = request.match_info["tpl_id"]
    try:
        tpl = await asyncio.to_thread(get_style_template, tpl_id)
        return _no_cache_json({"ok": True, "template": tpl})
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except ValueError as exc:
        return _json_error(str(exc), status=400)


async def wb_style_templates_create(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    payload = await _read_json_body(request)
    try:
        tpl = await asyncio.to_thread(create_style_template, payload)
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {"reason": "style_template_created", "template_id": tpl["id"]},
            origin="desktop",
        )
        return _no_cache_json({"ok": True, "template": tpl}, status=201)
    except ValueError as exc:
        return _json_error(str(exc), status=400)


async def wb_style_templates_update(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    tpl_id = request.match_info["tpl_id"]
    payload = await _read_json_body(request)
    try:
        tpl = await asyncio.to_thread(update_style_template, tpl_id, payload)
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {"reason": "style_template_updated", "template_id": tpl["id"]},
            origin="desktop",
        )
        return _no_cache_json({"ok": True, "template": tpl})
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except ValueError as exc:
        return _json_error(str(exc), status=400)


async def wb_style_templates_delete(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    tpl_id = request.match_info["tpl_id"]
    try:
        res = await asyncio.to_thread(delete_style_template, tpl_id)
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {"reason": "style_template_deleted", "template_id": tpl_id},
            origin="desktop",
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except ValueError as exc:
        return _json_error(str(exc), status=400)


async def wb_style_templates_clone(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    tpl_id = request.match_info["tpl_id"]
    payload = await _read_json_body(request, allow_empty=True)
    try:
        tpl = await asyncio.to_thread(
            clone_style_template,
            tpl_id,
            new_name=str(payload.get("new_name") or payload.get("name") or "").strip(),
            overrides=payload.get("overrides") if isinstance(payload.get("overrides"), dict) else None,
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {"reason": "style_template_cloned", "template_id": tpl["id"], "source_template_id": tpl_id},
            origin="desktop",
        )
        return _no_cache_json({"ok": True, "template": tpl}, status=201)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except ValueError as exc:
        return _json_error(str(exc), status=400)


async def wb_style_templates_from_project(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request, allow_empty=True)
    try:
        tpl = await asyncio.to_thread(
            save_style_template_from_project,
            request.app[KEY_PROJECTS_DIR],
            pid,
            payload,
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {"project_id": pid, "reason": "style_template_saved_from_project", "template_id": tpl["id"]},
            origin="desktop",
        )
        return _no_cache_json({"ok": True, "template": tpl}, status=201)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except ValueError as exc:
        return _json_error(str(exc), status=400)


async def wb_style_templates_apply(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    tpl_id = request.match_info["tpl_id"]
    payload = await _read_json_body(request)
    pid = str(payload.get("project_id") or "").strip()
    if not pid:
        return _json_error("project_id is required", status=400)
    try:
        res = await asyncio.to_thread(
            apply_style_template_to_project,
            request.app[KEY_PROJECTS_DIR],
            pid,
            tpl_id,
            apply_fonts=bool(payload.get("apply_fonts", True)),
            recompile_prompts=bool(payload.get("recompile_prompts", True)),
            recompose=bool(payload.get("recompose", False)),
            sync_generation_defaults=bool(payload.get("sync_generation_defaults", True)),
            sync_style_lock=bool(payload.get("sync_style_lock", True)),
        )
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {
                "project_id": pid,
                "reason": "style_template_applied",
                "template_id": tpl_id,
                "template_name": (res.get("template") or {}).get("name", ""),
                "reload_project": True,
                "reload_page": bool(payload.get("recompose", False)),
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except ValueError as exc:
        return _json_error(str(exc), status=400)


async def wb_style_templates_preview_get(request: web.Request) -> web.StreamResponse:
    tpl_id = request.match_info["tpl_id"]
    try:
        p = await asyncio.to_thread(get_style_template_preview_path, tpl_id)
        return web.FileResponse(p, headers={"Cache-Control": "no-store"})
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except ValueError as exc:
        return _json_error(str(exc), status=400)


async def wb_style_templates_preview_post(request: web.Request) -> web.Response:
    _check_ipc_auth(request)
    tpl_id = request.match_info["tpl_id"]
    try:
        if request.content_type and request.content_type.startswith("multipart/"):
            reader = await request.multipart()
            img_bytes = b""
            while True:
                part = await reader.next()
                if part is None:
                    break
                if part.filename:
                    img_bytes = await part.read()
                    break
            if not img_bytes:
                return _json_error("No preview image file provided", status=400)
        else:
            payload = await _read_json_body(request)
            data_url = str(payload.get("image_data_url") or "")
            if not data_url:
                return _json_error("image_data_url required", status=400)
            img_bytes = _decode_data_url(data_url)
        tpl = await asyncio.to_thread(save_style_template_preview, tpl_id, img_bytes)
        return _no_cache_json({"ok": True, "template": tpl})
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except ValueError as exc:
        return _json_error(str(exc), status=400)


async def wb_workflow_guide(request: web.Request) -> web.Response:
    """Return canonical HIL confirmation gates guide, genre model/LoRA recommendations, and Agent prompt template."""
    mode = str(request.query.get("mode") or "all").strip().lower()
    try:
        pages = int(request.query.get("pages") or 4)
    except ValueError:
        return _json_error("pages must be an integer", status=400)
    res = await asyncio.to_thread(build_workflow_guide, mode=mode, pages=pages)
    return _no_cache_json(res)


async def wb_project_workflow_gates_get(request: web.Request) -> web.Response:
    """Return per-project persisted HIL confirmation gate status."""
    pid = request.match_info["project_id"]
    try:
        res = await asyncio.to_thread(load_project_workflow_gates, request.app[KEY_PROJECTS_DIR], pid)
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)


async def wb_project_workflow_gates_post(request: web.Request) -> web.Response:
    """Update/confirm per-project HIL confirmation gates and broadcast live Desktop sync."""
    _check_ipc_auth(request)
    pid = request.match_info["project_id"]
    payload = await _read_json_body(request, allow_empty=True)
    try:
        res = await asyncio.to_thread(update_project_workflow_gates, request.app[KEY_PROJECTS_DIR], pid, payload)
        hub: WorkbenchEventHub = request.app[KEY_EVENT_HUB]
        await hub.broadcast(
            "scene_patch",
            {
                "project_id": pid,
                "reason": "workflow_gates_updated",
                "auto_approve": bool(res.get("auto_approve")),
                "confirmed_gates": list(res.get("confirmed_gates") or []),
                "pending_gates": list(res.get("pending_gates") or []),
                "awaiting_gate": res.get("awaiting_gate"),
                "reload_project": True,
            },
            origin="desktop",
        )
        return _no_cache_json(res)
    except FileNotFoundError as exc:
        return _json_error(str(exc), status=404)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), status=400)


# ============================================================================
# Frontend Static Bundle Serving (`frontend/dist/`)
# ============================================================================

async def serve_frontend_spa(request: web.Request) -> web.StreamResponse:
    dist_dir: Path = request.app[KEY_FRONTEND_DIST]
    rel = request.match_info.get("tail", "").lstrip("/")
    if rel.startswith("api/"):
        raise web.HTTPNotFound()
    if rel:
        candidate = (dist_dir / rel).resolve()
        if candidate.is_relative_to(dist_dir.resolve()) and candidate.is_file():
            headers = {"Cache-Control": "public, max-age=31536000, immutable"} if rel.startswith("assets/") else {"Cache-Control": "no-store"}
            return web.FileResponse(candidate, headers=headers)
    index_file = dist_dir / "index.html"
    if index_file.is_file():
        return web.FileResponse(index_file, headers={"Cache-Control": "no-store"})
    return web.Response(
        status=503,
        content_type="text/html",
        text=(
            "<!doctype html><meta charset='utf-8'><title>MangaFlowStudio</title>"
            "<body style='font-family:system-ui;background:#0c0e14;color:#e5e7eb;padding:40px'>"
            "<h2>MangaFlowStudio Frontend Not Built Yet</h2>"
            "<p>Run <code>npm install && npm run build</code> inside <code>MangaFlowStudio/frontend/</code>.</p>"
            "</body>"
        ),
    )


# ============================================================================
# Application Factory
# ============================================================================

def create_studio_app(
    *,
    comfy_url: str = "http://127.0.0.1:8088",
    projects_dir: str | Path | None = None,
    daemon_token: str = "",
    daemon_mode: str = "server",
    frontend_dist: str | Path | None = None,
    shutdown_callback: Any = None,
) -> web.Application:
    """Build the complete MangaFlowStudio aiohttp application (API + SSE + WS + Command Bus + Static UI)."""
    app = web.Application(client_max_size=128 * 1024 * 1024)
    resolved_projects = Path(projects_dir).resolve() if projects_dir else (WORKSPACE_ROOT / "mangaflow_outputs").resolve()
    resolved_projects.mkdir(parents=True, exist_ok=True)
    resolved_dist = Path(frontend_dist).resolve() if frontend_dist else FRONTEND_DIST.resolve()

    app[KEY_COMFY_URL] = comfy_url.rstrip("/")
    app[KEY_PROJECTS_DIR] = resolved_projects
    app[KEY_DAEMON_TOKEN] = daemon_token
    app[KEY_DAEMON_MODE] = daemon_mode
    app[KEY_FRONTEND_DIST] = resolved_dist
    app[KEY_SHUTDOWN_CB] = shutdown_callback

    job_manager = WorkbenchJobManager(resolved_projects, app[KEY_COMFY_URL])
    event_hub = WorkbenchEventHub()
    lora_downloader = LoraDownloadManager(event_hub=event_hub)
    command_bus = WorkbenchCommandBus(
        projects_dir=resolved_projects,
        comfy_url=app[KEY_COMFY_URL],
        session_getter=lambda: app[KEY_SESSION],
        job_manager=job_manager,
        event_hub=event_hub,
        lora_downloader=lora_downloader,
    )

    app[KEY_JOB_MANAGER] = job_manager
    app[KEY_EVENT_HUB] = event_hub
    app[KEY_COMMAND_BUS] = command_bus
    app[KEY_LORA_DOWNLOADER] = lora_downloader

    async def _on_startup(application: web.Application) -> None:
        connector = aiohttp.TCPConnector(ssl=make_ssl_context())
        application[KEY_SESSION] = aiohttp.ClientSession(
            connector=connector,
            timeout=aiohttp.ClientTimeout(total=360),
        )

    async def _on_cleanup(application: web.Application) -> None:
        jm_ref = application.get(KEY_JOB_MANAGER)
        if jm_ref is not None:
            jm_ref.shutdown()
        dl_mgr = application.get(KEY_LORA_DOWNLOADER)
        if dl_mgr is not None:
            await dl_mgr.shutdown()
        sess = application.get(KEY_SESSION)
        if sess is not None and not sess.closed:
            await sess.close()

    app.on_startup.append(_on_startup)
    app.on_cleanup.append(_on_cleanup)

    # Daemon discovery, health, graceful shutdown, WebSocket live sync, and Unified Command Bus IPC
    app.router.add_get("/api/workbench/health", wb_health)
    app.router.add_get("/api/workbench/daemon/ping", wb_daemon_ping)
    app.router.add_post("/api/workbench/daemon/shutdown", wb_daemon_shutdown)
    app.router.add_get("/api/workbench/ws", wb_websocket)
    app.router.add_get("/api/workbench/tools/schema", wb_tools_schema)
    app.router.add_post("/api/workbench/tools/invoke", wb_tools_invoke)

    # GPU VRAM Guard & Read-Only gflow Cloud Audio/Video Preflight
    app.router.add_get("/api/workbench/vram/status", wb_vram_status)
    app.router.add_post("/api/workbench/vram/release", wb_vram_release)
    app.router.add_put("/api/workbench/vram/policy", wb_vram_policy_put)
    app.router.add_get("/api/workbench/gflow/status", wb_gflow_status)

    # Studio UI bootstrap, catalogs, Doctor, Pro Presets, Starter Stories & lettering font library
    app.router.add_get("/api/workbench/bootstrap", wb_bootstrap)
    app.router.add_get("/api/workbench/comfy/catalog", wb_comfy_catalog)
    app.router.add_get("/api/workbench/doctor", wb_studio_doctor)
    app.router.add_get("/api/workbench/pro-presets", wb_pro_presets_list)
    app.router.add_get("/api/workbench/redraw-modes", wb_redraw_modes_list)
    app.router.add_get("/api/workbench/workflow/guide", wb_workflow_guide)
    app.router.add_get("/api/workflow/guide", wb_workflow_guide)
    app.router.add_get("/api/workbench/bgm/catalog", wb_bgm_catalog)
    app.router.add_get("/api/workbench/bgm/preview/{preset_id}", wb_bgm_preview)
    app.router.add_get("/api/workbench/sfx/catalog", wb_sfx_catalog)
    app.router.add_get("/api/workbench/sfx/preview/{sfx_id}", wb_sfx_preview)
    app.router.add_get("/api/workbench/starter-stories", wb_starter_stories_list)
    app.router.add_get("/api/workbench/sfx-presets", wb_sfx_presets_list)
    app.router.add_get("/api/workbench/page-templates", wb_page_templates_list)
    app.router.add_get("/api/workbench/director-chips", wb_director_chips_list)
    app.router.add_get("/api/workbench/fonts", wb_fonts_list)
    app.router.add_get("/api/workbench/fonts/{font_id}/file", wb_font_file_get)
    app.router.add_post("/api/workbench/uploads", wb_upload)
    app.router.add_post("/api/workbench/inspect-source", wb_inspect_source)
    app.router.add_get("/api/workbench/comic-source/preview", wb_comic_source_preview)

    # Full 4-Domain Visual QA, Self-Repair & Anti-Micro-Drift Character Linter
    app.router.add_post("/api/workbench/visual-qa/panel", wb_visual_qa_panel)
    app.router.add_post("/api/workbench/visual-qa/page", wb_visual_qa_page)
    app.router.add_post("/api/workbench/visual-qa/project", wb_visual_qa_project)
    app.router.add_post("/api/workbench/visual-qa/repair", wb_visual_qa_repair)
    app.router.add_post("/api/workbench/visual-qa/page-repair", wb_visual_qa_page_repair)
    app.router.add_post("/api/workbench/characters/drift-lint", wb_characters_drift_lint)

    # LoRA Hub: curated recommendations, live Civitai/HuggingFace search, atomic downloads & settings
    app.router.add_get("/api/workbench/loras/recommend", wb_loras_recommend)
    app.router.add_get("/api/workbench/loras/search", wb_loras_search)
    app.router.add_get("/api/workbench/loras/downloads", wb_loras_downloads)
    app.router.add_post("/api/workbench/loras/download", wb_loras_download_start)
    app.router.add_get("/api/workbench/loras/config", wb_loras_config_get)
    app.router.add_post("/api/workbench/loras/config", wb_loras_config_post)
    app.router.add_get("/api/workbench/loras/preview", wb_loras_preview)

    # Character Template Library (人设模板库): global reusable character profiles + multi-image gallery + live regeneration
    app.router.add_get("/api/workbench/character-templates", wb_char_templates_list)
    app.router.add_post("/api/workbench/character-templates", wb_char_templates_create)
    app.router.add_get("/api/workbench/character-templates/{tpl_id}", wb_char_templates_get)
    app.router.add_put("/api/workbench/character-templates/{tpl_id}", wb_char_templates_update)
    app.router.add_delete("/api/workbench/character-templates/{tpl_id}", wb_char_templates_delete)
    app.router.add_get("/api/workbench/character-templates/{tpl_id}/images/{filename}", wb_char_templates_image_get)
    app.router.add_post("/api/workbench/character-templates/{tpl_id}/images", wb_char_templates_image_upload)
    app.router.add_delete("/api/workbench/character-templates/{tpl_id}/images/{img_id}", wb_char_templates_image_delete)
    app.router.add_post("/api/workbench/character-templates/{tpl_id}/images/{img_id}/primary", wb_char_templates_image_primary)
    app.router.add_post("/api/workbench/character-templates/{tpl_id}/apply", wb_char_templates_apply)
    app.router.add_post("/api/workbench/character-templates/{tpl_id}/compile-prompt", wb_char_templates_compile_prompt)
    app.router.add_post("/api/workbench/character-templates/{tpl_id}/regenerate", wb_char_templates_regenerate)

    # Style Template Library (画风模板库 — 12 Mainstream Built-ins + Custom Portable CRUD)
    app.router.add_get("/api/workbench/style-templates", wb_style_templates_list)
    app.router.add_post("/api/workbench/style-templates", wb_style_templates_create)
    app.router.add_post("/api/workbench/style-templates/from-project/{project_id}", wb_style_templates_from_project)
    app.router.add_get("/api/workbench/style-templates/{tpl_id}", wb_style_templates_get)
    app.router.add_put("/api/workbench/style-templates/{tpl_id}", wb_style_templates_update)
    app.router.add_delete("/api/workbench/style-templates/{tpl_id}", wb_style_templates_delete)
    app.router.add_post("/api/workbench/style-templates/{tpl_id}/clone", wb_style_templates_clone)
    app.router.add_post("/api/workbench/style-templates/{tpl_id}/apply", wb_style_templates_apply)
    app.router.add_get("/api/workbench/style-templates/{tpl_id}/preview", wb_style_templates_preview_get)
    app.router.add_post("/api/workbench/style-templates/{tpl_id}/preview", wb_style_templates_preview_post)

    # Projects, persistent settings, incremental continuation, canonical scene graph, pages, panels & export
    app.router.add_get("/api/workbench/projects", wb_list_projects)
    app.router.add_post("/api/workbench/projects", wb_create_project)
    app.router.add_get("/api/workbench/projects/{project_id}", wb_project_detail)
    app.router.add_get("/api/workbench/projects/{project_id}/telemetry", wb_project_telemetry)
    app.router.add_get("/api/workbench/projects/{project_id}/config", wb_project_config_get)
    app.router.add_put("/api/workbench/projects/{project_id}/config", wb_project_config_put)
    app.router.add_post("/api/workbench/projects/{project_id}/characters/{char_id}/reference", wb_character_ref_upload)
    app.router.add_post("/api/workbench/projects/{project_id}/locations/{loc_id}/reference", wb_location_ref_upload)
    app.router.add_post("/api/workbench/projects/{project_id}/continue", wb_project_continue)
    app.router.add_post("/api/workbench/projects/{project_id}/pages/generate", wb_project_pages_generate)

    # 7-Step Decomposed Pipeline routes (v2.0)
    app.router.add_get("/api/workbench/projects/{project_id}/pipeline/status", wb_pipeline_status)
    app.router.add_post("/api/workbench/projects/{project_id}/pipeline/bible/extract", wb_pipeline_bible_extract)
    app.router.add_post("/api/workbench/projects/{project_id}/pipeline/references/generate", wb_pipeline_refs_generate)
    app.router.add_post("/api/workbench/projects/{project_id}/pipeline/storyboard/plan", wb_pipeline_storyboard_plan)
    app.router.add_put(r"/api/workbench/projects/{project_id}/pipeline/storyboard/pages/{page_num:\d+}", wb_pipeline_storyboard_page_put)
    app.router.add_post("/api/workbench/projects/{project_id}/pipeline/prompts/compile", wb_pipeline_prompts_compile)
    app.router.add_post("/api/workbench/projects/{project_id}/pipeline/panels/render", wb_pipeline_panels_render)
    app.router.add_post("/api/workbench/projects/{project_id}/pipeline/postprocess", wb_pipeline_postprocess)
    app.router.add_post("/api/workbench/projects/{project_id}/pipeline/qa/validate", wb_pipeline_qa_validate)
    app.router.add_get("/api/workbench/projects/{project_id}/continuity", wb_project_continuity)
    app.router.add_post("/api/workbench/projects/{project_id}/pipeline/export", wb_pipeline_export)

    app.router.add_get("/api/workbench/projects/{project_id}/files/{rel_path:.*}", wb_project_file)
    app.router.add_get(r"/api/workbench/projects/{project_id}/source-page/{page_num:\d+}", wb_project_source_page_get)
    app.router.add_get(r"/api/workbench/projects/{project_id}/pages/{page_num:\d+}/preview", wb_page_preview)
    app.router.add_get(r"/api/workbench/projects/{project_id}/pages/{page_num:\d+}/palette", wb_page_ambient_palette)
    app.router.add_get(r"/api/workbench/projects/{project_id}/pages/{page_num:\d+}/waveform", wb_page_audio_waveform)
    app.router.add_get(r"/api/workbench/projects/{project_id}/pages/{page_num:\d+}/scene", wb_page_scene_get)
    app.router.add_put(r"/api/workbench/projects/{project_id}/pages/{page_num:\d+}/scene", wb_page_scene_put)
    app.router.add_post(r"/api/workbench/projects/{project_id}/pages/{page_num:\d+}/save", wb_page_save)
    app.router.add_post(r"/api/workbench/projects/{project_id}/pages/{page_num:\d+}/smart-bubbles", wb_page_smart_bubbles)
    app.router.add_post(r"/api/workbench/projects/{project_id}/pages/{page_num:\d+}/stickers", wb_page_sticker_add)
    app.router.add_delete(r"/api/workbench/projects/{project_id}/pages/{page_num:\d+}/stickers/{sticker_id}", wb_page_sticker_delete)
    app.router.add_post(r"/api/workbench/projects/{project_id}/pages/{page_num:\d+}/layout-template", wb_page_layout_template)
    app.router.add_post(r"/api/workbench/projects/{project_id}/pages/{page_num:\d+}/swap-panels", wb_page_swap_panels)
    app.router.add_post(r"/api/workbench/projects/{project_id}/pages/{page_num:\d+}/style", wb_page_style_update)
    app.router.add_post("/api/workbench/projects/{project_id}/compose", wb_project_compose)
    app.router.add_post("/api/workbench/projects/{project_id}/export", wb_project_export_suite)
    app.router.add_post("/api/workbench/projects/{project_id}/export/collector-bundle", wb_project_export_collector_bundle)
    app.router.add_post("/api/workbench/projects/{project_id}/export/share-poster", wb_project_export_share_poster)
    app.router.add_get("/api/workbench/projects/{project_id}/export/file", wb_project_export_file_get)
    app.router.add_post("/api/workbench/projects/{project_id}/export/animatic-mp4", wb_project_export_animatic_mp4)
    app.router.add_get("/api/workbench/projects/{project_id}/animatic-timeline", wb_project_animatic_timeline)
    app.router.add_get("/api/workbench/projects/{project_id}/animatic/voices", wb_animatic_voices_get)
    app.router.add_put("/api/workbench/projects/{project_id}/animatic/voices", wb_animatic_voices_put)
    app.router.add_post("/api/workbench/projects/{project_id}/animatic/beat-gflow-video", wb_animatic_beat_gflow_video)
    app.router.add_get("/api/workbench/projects/{project_id}/animatic/clips", wb_animatic_clips_list)
    app.router.add_get("/api/workbench/projects/{project_id}/animatic/living-panels", wb_animatic_living_panels_get)
    app.router.add_post("/api/workbench/projects/{project_id}/animatic/living-panels/auto-populate", wb_animatic_living_panels_auto_populate)
    app.router.add_put("/api/workbench/projects/{project_id}/animatic/living-panel", wb_animatic_living_panel_put)
    app.router.add_get("/api/workbench/projects/{project_id}/animatic/panel-layers/{panel_id}", wb_animatic_panel_layers)
    app.router.add_post("/api/workbench/projects/{project_id}/animatic/panel-layers/{panel_id}", wb_animatic_panel_layers)
    app.router.add_get("/api/workbench/projects/{project_id}/localization", wb_project_localization_status)
    app.router.add_post("/api/workbench/projects/{project_id}/localize", wb_project_localize_pages)
    app.router.add_post("/api/workbench/projects/{project_id}/language", wb_project_set_language)
    app.router.add_put(r"/api/workbench/projects/{project_id}/pages/{page_num:\d+}/translations/{bubble_id}", wb_page_translation_update)
    app.router.add_post("/api/workbench/projects/{project_id}/apply-pro-preset", wb_project_apply_pro_preset)
    app.router.add_post("/api/workbench/projects/{project_id}/reletter", wb_project_reletter)
    app.router.add_post("/api/workbench/projects/{project_id}/lettering/font", wb_project_lettering_font)
    app.router.add_post("/api/workbench/projects/{project_id}/style", wb_project_style_update)
    app.router.add_get("/api/workbench/projects/{project_id}/style-lock", wb_project_style_lock_get)
    app.router.add_post("/api/workbench/projects/{project_id}/style-lock", wb_project_style_lock_post)
    app.router.add_get("/api/workbench/projects/{project_id}/workflow/gates", wb_project_workflow_gates_get)
    app.router.add_post("/api/workbench/projects/{project_id}/workflow/gates", wb_project_workflow_gates_post)
    app.router.add_get("/api/projects/{project_id}/workflow/gates", wb_project_workflow_gates_get)
    app.router.add_post("/api/projects/{project_id}/workflow/gates", wb_project_workflow_gates_post)
    app.router.add_post("/api/workbench/projects/{project_id}/style-coherence-audit", wb_project_style_coherence_audit)
    app.router.add_post("/api/workbench/projects/{project_id}/harmonize-scene-tone", wb_project_harmonize_scene_tone)
    app.router.add_post("/api/workbench/projects/{project_id}/polish", wb_project_polish)
    app.router.add_post("/api/projects/{project_id}/polish", wb_project_polish)
    app.router.add_post("/api/workbench/projects/{project_id}/panels/{panel_id}/params", wb_panel_save_params)
    app.router.add_post("/api/workbench/projects/{project_id}/panels/{panel_id}/fx", wb_panel_set_fx)
    app.router.add_post("/api/workbench/projects/{project_id}/panels/{panel_id}/director-chips", wb_panel_director_chips)
    app.router.add_post("/api/workbench/projects/{project_id}/panels/{panel_id}/compare-versions", wb_panel_compare_versions)
    app.router.add_get("/api/workbench/projects/{project_id}/panels/{panel_id}/compare-versions", wb_panel_compare_versions)
    app.router.add_post("/api/workbench/projects/{project_id}/panels/{panel_id}/rollback", wb_panel_rollback)
    app.router.add_post("/api/workbench/projects/{project_id}/panels/{panel_id}/bg-dedetail", wb_panel_bg_dedetail)

    app.router.add_post("/api/workbench/panels/generate", wb_panel_generate)
    app.router.add_post("/api/workbench/inpaint/run", wb_inpaint_run)
    app.router.add_get("/api/workbench/inpaint/outputs/{filename}", wb_inpaint_output_file)

    app.router.add_post("/api/workbench/jobs", wb_start_job)
    app.router.add_get("/api/workbench/jobs", wb_list_jobs)
    app.router.add_get("/api/workbench/jobs/{job_id}", wb_get_job)
    app.router.add_post("/api/workbench/jobs/{job_id}/cancel", wb_cancel_job)
    app.router.add_get("/api/workbench/jobs/{job_id}/events", wb_job_events_sse)

    # Static Frontend Bundle (SPA fallback, registered last)
    app.router.add_get("/", serve_frontend_spa)
    app.router.add_get("/{tail:.*}", serve_frontend_spa)

    return app
