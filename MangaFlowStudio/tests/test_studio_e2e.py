"""Comprehensive automated E2E + Round 1 regression test suite for MangaFlowStudio v1.0.

Zero real ComfyUI GPU calls — uses in-process mock ComfyUI & External API HTTP/WS servers.
Covers: QA-R1-01..14, UX-R1-01..13, 22 Command Bus tools, MCP stdio, CLI, Desktop smoke, & Playwright UI.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from PIL import Image

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from mangaflow_studio_core import FRONTEND_DIST, event_bus
from mangaflow_studio_core.commands import (
    COMMAND_SPECS,
    export_gemini_tools,
    export_mcp_tools,
    export_openai_tools,
)
from mangaflow_studio_core.daemon import EmbeddedDaemonServer
from mangaflow_studio_core.models_catalog import (
    COMFYUI_ARCHITECTURES,
    fetch_comfyui_catalog,
    get_backend_capabilities,
    get_style_presets_catalog,
)
from mangaflow_studio_core.offline_planner import build_offline_comic_manifest
from mangaflow_studio_core.project_service import get_project_detail, list_all_projects
from mangaflow_studio_core.scene_store import build_canvas_scene_payload


def _make_png_bytes(color: tuple[int, int, int], size: tuple[int, int] = (256, 256)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


class MockComfyServer:
    """In-process mock ComfyUI server supporting /system_stats, /object_info, /upload/image, /prompt, /ws, /history, /view."""

    def __init__(self, fill_color: tuple[int, int, int] = (60, 120, 210), *, textured: bool = False) -> None:
        self.fill_color = fill_color
        self.textured = textured
        self.prompts: dict[str, dict[str, Any]] = {}
        self.submitted_workflows: list[dict[str, Any]] = []
        self.free_calls: list[dict[str, Any]] = []
        self._runner: web.AppRunner | None = None
        self.base_url: str = ""

    async def start(self) -> str:
        app = web.Application()
        app.router.add_get("/system_stats", self._system_stats)
        app.router.add_get("/object_info/{node}", self._object_info)
        app.router.add_post("/upload/image", self._upload_image)
        app.router.add_post("/prompt", self._prompt)
        app.router.add_post("/free", self._free)
        app.router.add_get("/ws", self._ws)
        app.router.add_get("/history/{prompt_id}", self._history)
        app.router.add_get("/view", self._view)

        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(self._runner, host="127.0.0.1", port=0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.base_url = f"http://127.0.0.1:{port}"
        return self.base_url

    async def stop(self) -> None:
        if self._runner:
            await self._runner.cleanup()

    async def _free(self, req: web.Request) -> web.Response:
        try:
            body = await req.json()
        except Exception:
            body = {}
        self.free_calls.append(body if isinstance(body, dict) else {})
        return web.json_response({"ok": True})

    async def _system_stats(self, _req: web.Request) -> web.Response:
        return web.json_response(
            {
                "devices": [
                    {
                        "name": "Mock RTX 3090 24GB",
                        "vram_total": 24 * 1024**3,
                        "vram_free": 18 * 1024**3,
                    }
                ]
            }
        )

    async def _object_info(self, req: web.Request) -> web.Response:
        node = req.match_info["node"]
        mapping: dict[str, Any] = {
            "UNETLoader": {
                "UNETLoader": {
                    "input": {
                        "required": {
                            "unet_name": [[
                                "oneObsessionBranch_matureAnimaV1.safetensors",
                                "anima_turboV11.safetensors",
                                "moss_image_sft_int8_convrot.safetensors",
                            ]]
                        }
                    }
                }
            },
            "CheckpointLoaderSimple": {
                "CheckpointLoaderSimple": {
                    "input": {"required": {"ckpt_name": [["illustriousXL_v2.safetensors"]]}}
                }
            },
            "LoraLoaderModelOnly": {
                "LoraLoaderModelOnly": {
                    "input": {
                        "required": {
                            "lora_name": [[
                                r"Anima\画风\azur_lane_style.safetensors",
                                "styles/seinen_ink_v2.safetensors",
                                "MOSS-Manga-Alpha-LoRA.safetensors",
                            ]]
                        }
                    }
                }
            },
            "KSampler": {
                "KSampler": {
                    "input": {
                        "required": {
                            "sampler_name": [["er_sde", "euler", "euler_ancestral", "dpmpp_2m"]],
                            "scheduler": [["simple", "normal", "sgm_uniform", "karras"]],
                        }
                    }
                }
            },
            "VAELoader": {
                "VAELoader": {
                    "input": {"required": {"vae_name": [["qwen_image_vae.safetensors", "flux2-vae.safetensors"]]}}
                }
            },
            "CLIPLoader": {
                "CLIPLoader": {
                    "input": {
                        "required": {
                            "clip_name": [["qwen_3_06b_base.safetensors", "qwen3.5_9b_int8_convrot.safetensors"]]
                        }
                    }
                }
            },
            "UpscaleModelLoader": {
                "UpscaleModelLoader": {
                    "input": {"required": {"model_name": [["4x-AnimeSharp.pth"]]}}
                }
            },
        }
        return web.json_response(mapping.get(node, {}))

    async def _upload_image(self, req: web.Request) -> web.Response:
        reader = await req.multipart()
        fname = "uploaded.png"
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.filename:
                fname = part.filename
                await part.read()
        return web.json_response({"name": fname, "subfolder": "", "type": "input"})

    async def _prompt(self, req: web.Request) -> web.Response:
        body = await req.json()
        pid = f"mock_prompt_{len(self.prompts) + 1}"
        self.prompts[pid] = body.get("prompt") or {}
        self.submitted_workflows.append(body.get("prompt") or {})
        return web.json_response({"prompt_id": pid})

    async def _ws(self, req: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(req)
        await asyncio.sleep(0.03)
        await ws.send_json({"type": "progress", "data": {"value": 1, "max": 2}})
        await asyncio.sleep(0.02)
        await ws.send_json({"type": "progress", "data": {"value": 2, "max": 2}})
        if self.prompts:
            last_pid = list(self.prompts.keys())[-1]
            await ws.send_json({"type": "executing", "data": {"prompt_id": last_pid, "node": None}})
        await asyncio.sleep(0.12)
        await ws.close()
        return ws

    async def _history(self, req: web.Request) -> web.Response:
        pid = req.match_info["prompt_id"]
        if pid not in self.prompts:
            return web.json_response({})
        return web.json_response(
            {
                pid: {
                    "outputs": {
                        "9": {
                            "images": [
                                {"filename": f"{pid}.png", "subfolder": "", "type": "output"}
                            ]
                        }
                    }
                }
            }
        )

    async def _view(self, _req: web.Request) -> web.Response:
        if self.textured:
            from PIL import ImageDraw

            im = Image.new("RGB", (320, 320), self.fill_color)
            d = ImageDraw.Draw(im)
            r, g, b = self.fill_color
            c_dark = (max(0, r - 24), max(0, g - 24), max(0, b - 24))
            c_hi = (min(255, r + 32), min(255, g + 30), min(255, b + 28))
            d.rectangle((0, 210, 319, 319), fill=c_dark)
            d.ellipse((96, 68, 224, 196), fill=c_hi, outline=(18, 20, 26), width=4)
            d.rectangle((86, 196, 234, 315), fill=c_dark, outline=(18, 20, 26), width=4)
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            return web.Response(body=buf.getvalue(), content_type="image/png")
        return web.Response(body=_make_png_bytes(self.fill_color), content_type="image/png")


class MockExternalApiServer:
    """In-process mock OpenAI-compatible Images API server."""

    def __init__(self, fill_color: tuple[int, int, int] = (40, 180, 120)) -> None:
        self.fill_color = fill_color
        self._runner: web.AppRunner | None = None
        self.base_url: str = ""

    async def start(self) -> str:
        app = web.Application()
        app.router.add_post("/v1/images/generations", self._gen)
        app.router.add_post("/v1/images/edits", self._edit)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(self._runner, host="127.0.0.1", port=0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.base_url = f"http://127.0.0.1:{port}/v1"
        return self.base_url

    async def stop(self) -> None:
        if self._runner:
            await self._runner.cleanup()

    async def _free(self, req: web.Request) -> web.Response:
        try:
            body = await req.json()
        except Exception:
            body = {}
        self.free_calls.append(body if isinstance(body, dict) else {})
        return web.json_response({"ok": True})

    async def _gen(self, _req: web.Request) -> web.Response:
        b64 = base64.b64encode(_make_png_bytes(self.fill_color)).decode("ascii")
        return web.json_response({"data": [{"b64_json": b64}]})

    async def _edit(self, req: web.Request) -> web.Response:
        reader = await req.multipart()
        while (part := await reader.next()) is not None:
            await part.read()
        b64 = base64.b64encode(_make_png_bytes(self.fill_color)).decode("ascii")
        return web.json_response({"data": [{"b64_json": b64}]})


# ============================================================================
# 1. Catalog, Architectures, Windows+POSIX LoRAs, and 22 Command Bus Schemas
# ============================================================================

def test_models_catalog_comfy_mock_and_architectures() -> None:
    async def _run() -> None:
        mock = MockComfyServer()
        url = await mock.start()
        try:
            async with aiohttp.ClientSession() as session:
                cat = await fetch_comfyui_catalog(session, url)
            assert cat["online"] is True
            assert cat["vram"]["total_gb"] == 24.0
            assert "oneObsessionBranch_matureAnimaV1.safetensors" in cat["unets"]
            assert "moss_image_sft_int8_convrot.safetensors" in cat["unets"]
            assert "illustriousXL_v2.safetensors" in cat["checkpoints"]

            by_name = {item["name"]: item for item in cat["lora_items"]}
            win_lora = by_name[r"Anima\画风\azur_lane_style.safetensors"]
            assert win_lora["family"] == "Anima"
            assert win_lora["category"] == "画风"
            assert win_lora["display_name"] == "azur lane style"
            assert win_lora["is_anima"] is True

            posix_lora = by_name["styles/seinen_ink_v2.safetensors"]
            assert posix_lora["family"] == "styles"
            assert posix_lora["is_anima"] is False

            caps = get_backend_capabilities(cat)
            assert "agy_image_generator" not in caps
            assert set(k for k in ("comfyui", "external_api") if k in caps) == {"comfyui", "external_api"}
            arch_ids = [a["id"] for a in caps["comfyui"]["architectures"]]
            assert arch_ids == ["anima", "moss_image", "sdxl", "flux", "custom"]
            assert [a["id"] for a in COMFYUI_ARCHITECTURES] == ["anima", "moss_image", "sdxl", "flux", "custom"]

            styles = get_style_presets_catalog()
            assert len(styles) >= 14
        finally:
            await mock.stop()

    asyncio.run(_run())


def test_command_bus_schemas_22_tools_and_gemini_sanitization() -> None:
    """Covers all 110 unified commands (102 prior + 8 R9 Style Template tools) AND QA-R1-11 Gemini schema sanitization."""
    assert len(COMMAND_SPECS) == 110
    openai_tools = export_openai_tools()
    gemini_tools = export_gemini_tools()
    mcp_tools = export_mcp_tools()

    assert len(openai_tools) == 110
    assert len(gemini_tools[0]["function_declarations"]) == 110
    assert len(mcp_tools) == 110

    tool_names = {t["name"] for t in mcp_tools}
    assert "lora_recommend" in tool_names
    assert "lora_download" in tool_names
    assert "character_template_list" in tool_names
    assert "character_template_save" in tool_names
    assert "character_template_apply" in tool_names
    assert "project_set_lettering_font" in tool_names
    assert "panel_bg_dedetail" in tool_names
    assert "project_audit_continuity" in tool_names
    assert "characters_drift_lint" in tool_names
    assert "pro_preset_list" in tool_names
    assert "project_apply_pro_preset" in tool_names
    assert "page_export_webtoon" in tool_names
    assert "page_export_cbz" in tool_names
    assert "project_visual_qa" in tool_names
    assert "page_smart_bubbles" in tool_names
    assert "page_auto_repair" in tool_names
    assert "studio_doctor" in tool_names
    for wave_a_tool in (
        "sfx_preset_list",
        "panel_set_fx",
        "page_add_sticker",
        "page_delete_sticker",
        "page_apply_layout_template",
        "page_swap_panels",
        "page_update_style",
        "director_chips_catalog",
        "panel_apply_director_chips",
        "panel_compare_versions",
    ):
        assert wave_a_tool in tool_names, f"Missing Wave A Command Bus tool: {wave_a_tool}"
    for wave_b_tool in (
        "project_animatic_timeline",
        "page_export_animatic_html",
        "project_localization_status",
        "project_localize_pages",
        "project_set_language",
        "project_update_translation",
    ):
        assert wave_b_tool in tool_names, f"Missing Wave B Command Bus tool: {wave_b_tool}"
    for m5_tool in (
        "vram_status",
        "vram_release",
        "vram_set_policy",
        "gflow_status",
        "animatic_voice_cast",
        "animatic_set_voice_cast",
        "project_export_animatic_mp4",
        "animatic_beat_gflow_video",
        "animatic_list_clips",
        "animatic_list_living_panels",
        "animatic_set_living_panel",
    ):
        assert m5_tool in tool_names, f"Missing Milestone 5 Command Bus tool: {m5_tool}"

    pp_tool = next(t for t in mcp_tools if t["name"] == "step_postprocess")
    assert "bg_dedetail" in pp_tool["inputSchema"]["properties"]["action"]["enum"]

    # Recursively assert Gemini schema has ZERO $defs, $ref, anyOf, or schema-level title!
    def _assert_gemini_clean(node: Any, path: str = "", *, is_properties_map: bool = False) -> None:
        if isinstance(node, list):
            for i, item in enumerate(node):
                _assert_gemini_clean(item, f"{path}[{i}]")
        elif isinstance(node, dict):
            if is_properties_map:
                for prop_name, prop_schema in node.items():
                    _assert_gemini_clean(prop_schema, f"{path}.{prop_name}", is_properties_map=False)
                return
            for forbidden in ("$defs", "$ref", "anyOf", "title"):
                assert forbidden not in node, f"Forbidden Gemini key '{forbidden}' found at {path}"
            for k, v in node.items():
                _assert_gemini_clean(v, f"{path}.{k}", is_properties_map=(k == "properties"))

    _assert_gemini_clean(gemini_tools)

    novel_tool = next(t for t in mcp_tools if t["name"] == "novel_to_manga")
    props = novel_tool["inputSchema"]["properties"]
    assert "enable_pop_out" in props
    assert "bg_focus_strength" in props
    assert "style_overrides" in props
    assert set(props["provider"]["enum"]) == {"comfyui", "external_api"}
    assert set(props["architecture"]["enum"]) == {"anima", "moss_image", "sdxl", "flux", "custom"}

    inpaint_tool = next(t for t in mcp_tools if t["name"] == "panel_inpaint")
    ip = inpaint_tool["inputSchema"]["properties"]
    for req_field in ("mask_expand", "inpaint_crop_only", "crop_padding", "steps", "cfg", "sampler_name", "scheduler", "target_kind", "source_image_path"):
        assert req_field in ip, f"Missing v2.0 custom inpaint param '{req_field}' on panel_inpaint"


def test_event_bus_safe_home_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom() -> Path:
        raise RuntimeError("No home")

    monkeypatch.setattr(Path, "home", staticmethod(_boom))
    d = event_bus._resolve_daemon_dir()
    assert d.name == ".mangaflow"


# ============================================================================
# 2. UX-R1-01 / QA-R1-13 (Relocated Project) & QA-R1-09 (Offline Redraw Layouts)
# ============================================================================

def test_relocated_project_asset_healing(tmp_path: Path) -> None:
    """UX-R1-01 + QA-R1-13: Copied project with stale absolute paths resolves 100% of local assets."""
    orig_dir = tmp_path / "original_outputs" / "proj_a"
    (orig_dir / "panels").mkdir(parents=True)
    (orig_dir / "references").mkdir(parents=True)
    (orig_dir / "history" / "p1_1").mkdir(parents=True)
    (orig_dir / "pages").mkdir(parents=True)

    (orig_dir / "panels" / "p1_1.png").write_bytes(_make_png_bytes((50, 90, 200)))
    (orig_dir / "references" / "ref_c1.png").write_bytes(_make_png_bytes((200, 120, 80)))
    (orig_dir / "references" / "ref_loc1_wide.png").write_bytes(_make_png_bytes((120, 180, 120)))
    (orig_dir / "history" / "p1_1" / "v001.png").write_bytes(_make_png_bytes((50, 90, 200)))
    (orig_dir / "pages" / "page_01.png").write_bytes(_make_png_bytes((245, 245, 245)))

    # Write manifest & versions pointing at ORIGINAL absolute paths (still existing on disk!)
    manifest = {
        "project_id": "proj_a",
        "title": "迁移测试作品",
        "mode": "novel2manga",
        "language": "zh",
        "style": {"preset": "monochrome_seinen", "page_width": 1240, "page_height": 1754},
        "characters": [
            {"id": "c1", "name": "爱尔莎", "reference_sheet_path": str(orig_dir / "references" / "ref_c1.png")}
        ],
        "locations": [
            {"id": "loc1", "name": "天台", "time_of_day": "night", "reference_sheet_paths": {"wide": str(orig_dir / "references" / "ref_loc1_wide.png")}}
        ],
        "pages": [
            {
                "page": 1,
                "template_id": "full_bleed",
                "summary": "P1",
                "composed_image_path": str(orig_dir / "pages" / "page_01.png"),
                "panels": [
                    {
                        "id": "p1_1",
                        "page": 1,
                        "index_in_page": 1,
                        "role": "medium",
                        "character_ids": ["c1"],
                        "location_id": "loc1",
                        "rect": [44, 44, 1152, 1666],
                        "polygon": [[44, 44], [1196, 44], [1196, 1710], [44, 1710]],
                        "image_path": str(orig_dir / "panels" / "p1_1.png"),
                        "status": "generated",
                        "texts": [{"kind": "narration", "text": "边缘防溢出旁白测试文本内容", "pos": [0.99, 0.99], "reading_order": 1}],
                    }
                ],
            }
        ],
    }
    (orig_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    (orig_dir / "history" / "p1_1" / "versions.json").write_text(
        json.dumps([{"version": 1, "archived_path": str(orig_dir / "history" / "p1_1" / "v001.png"), "seed": 42}]),
        encoding="utf-8",
    )

    # Copy project to a brand-new projects_dir while original still exists!
    copied_root = tmp_path / "copied_outputs"
    shutil.copytree(orig_dir, copied_root / "proj_a_copy")

    projs = list_all_projects(copied_root)
    assert len(projs) == 1
    assert projs[0]["completed_panels"] == 1
    assert projs[0]["thumb_url"].startswith("/api/workbench/projects/proj_a_copy/files/")

    detail = get_project_detail(copied_root, "proj_a_copy")
    assert detail["pages"][0]["completed_panels"] == 1
    assert detail["characters"][0]["ref_url"].endswith("/references/ref_c1.png")
    assert detail["locations"][0]["ref_url"].endswith("/references/ref_loc1_wide.png")
    pnl = detail["pages"][0]["panels"][0]
    assert pnl["image_url"].startswith("/api/workbench/projects/proj_a_copy/files/panels/p1_1.png")
    assert len(pnl["references"]) == 2
    assert pnl["versions"][0]["image_url"].endswith("/history/p1_1/v001.png")

    # Verify scene_store resolves image_url AND clamps bubble strictly inside panel/page margins (UX-R1-05)
    scene_payload = build_canvas_scene_payload(copied_root, "proj_a_copy", 1)
    sp = scene_payload["scene"]["panels"][0]
    assert sp["image_url"].startswith("/api/workbench/projects/proj_a_copy/files/panels/p1_1.png")
    b = scene_payload["scene"]["bubbles"][0]
    assert b["x"] + b["width"] / 2.0 <= 1240 - 35
    assert b["y"] + b["height"] / 2.0 <= 1754 - 35


def test_offline_comic_redraw_layout_modes(tmp_path: Path) -> None:
    """QA-R1-09: repanel and recompose must produce distinct multi-panel manga templates vs preserve."""
    from PIL import ImageDraw

    src_img = tmp_path / "source_scan.png"
    scan = Image.new("RGB", (800, 1120), (255, 255, 255))
    draw = ImageDraw.Draw(scan)
    for idx, box in enumerate(((32, 32, 384, 536), (416, 32, 768, 536), (32, 576, 384, 1088), (416, 576, 768, 1088))):
        draw.rectangle(box, fill=(90 + idx * 30, 110 + idx * 20, 140 + idx * 15), outline=(10, 10, 10), width=6)
    scan.save(src_img, format="PNG")

    m_preserve = build_offline_comic_manifest(
        project_id="c_preserve",
        title="Preserve",
        source_inputs=[src_img],
        style_preset="full_color_anime",
        redraw_layout_mode="preserve",
        max_pages=1,
        work_dir=tmp_path / "out_preserve",
    )
    m_repanel = build_offline_comic_manifest(
        project_id="c_repanel",
        title="Repanel",
        source_inputs=[src_img],
        style_preset="full_color_anime",
        redraw_layout_mode="repanel",
        max_pages=1,
        work_dir=tmp_path / "out_repanel",
    )
    m_recompose = build_offline_comic_manifest(
        project_id="c_recompose",
        title="Recompose",
        source_inputs=[src_img],
        style_preset="full_color_anime",
        redraw_layout_mode="recompose",
        max_pages=1,
        work_dir=tmp_path / "out_recompose",
    )

    assert m_preserve.pages[0].template_id == "preserve"
    assert m_repanel.pages[0].template_id != "preserve"
    assert len(m_repanel.pages[0].panels) >= 3
    assert m_recompose.pages[0].template_id != "preserve"
    assert m_recompose.pages[0].template_id != m_repanel.pages[0].template_id
    assert len(m_recompose.pages[0].panels) >= 4


# ============================================================================
# 3. Full Daemon + Built Frontend + Auth (QA-R1-03) + 404/400 (QA-R1-08) +
#    Complete Params (QA-R1-01) + Full Rollback (QA-R1-04) + SSE + WS + AGY
# ============================================================================

def test_full_studio_daemon_workflow_ws_inpaint_auth_and_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def _run() -> None:
        mock_comfy = MockComfyServer(fill_color=(30, 80, 220))
        comfy_url = await mock_comfy.start()
        mock_ext = MockExternalApiServer(fill_color=(40, 190, 110))
        ext_url = await mock_ext.start()

        daemon_file = tmp_path / "daemon.json"
        monkeypatch.setattr(event_bus, "DAEMON_FILE", daemon_file)
        projects_dir = tmp_path / "outputs"

        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=projects_dir,
            mode="desktop",
            register_discovery=True,
        )
        info = daemon.start()
        base = info["url"]
        token = info["token"]
        auth_headers = {"Authorization": f"Bearer {token}"}

        try:
            async with aiohttp.ClientSession() as session:
                # 1. Built React frontend served at `/`
                assert (FRONTEND_DIST / "index.html").is_file()
                async with session.get(f"{base}/") as r:
                    assert r.status == 200
                    assert "MangaFlowStudio" in await r.text()

                # 2. QA-R1-03: Strict Bearer/Same-Origin Auth on WS & ALL mutating REST routes!
                async with session.get(f"{base}/api/workbench/daemon/ping") as r:
                    assert r.status == 401
                async with session.post(f"{base}/api/workbench/jobs", json={"mode": "novel2manga"}) as r:
                    assert r.status == 401
                async with session.post(f"{base}/api/workbench/projects/x/panels/p1_1/params", json={"steps": 20}) as r:
                    assert r.status == 401
                with pytest.raises(aiohttp.WSServerHandshakeError) as ws_err:
                    await session.ws_connect(f"{base}/api/workbench/ws")
                assert ws_err.value.status == 401

                # Same-origin OR Bearer token succeeds
                async with session.get(f"{base}/api/workbench/daemon/ping", headers=auth_headers) as r:
                    assert r.status == 200
                async with session.get(f"{base}/api/workbench/daemon/ping", headers={"Origin": base}) as r:
                    assert r.status == 200

                # 3. QA-R1-08: Zero HTTP 500 tracebacks on missing projects (404) & malformed JSON (400)
                async with session.post(
                    f"{base}/api/workbench/projects/nonexistent_proj_404/compose",
                    headers=auth_headers,
                    data="{}",
                ) as r:
                    assert r.status == 404
                async with session.post(
                    f"{base}/api/workbench/projects/nonexistent_proj_404/reletter",
                    headers=auth_headers,
                    data="{}",
                ) as r:
                    assert r.status == 404
                async with session.post(
                    f"{base}/api/workbench/tools/invoke",
                    headers={**auth_headers, "Content-Type": "application/json"},
                    data="{not valid json",
                ) as r:
                    assert r.status == 400
                async with session.post(
                    f"{base}/api/workbench/jobs",
                    headers={**auth_headers, "Content-Type": "application/json"},
                    data="broken_json",
                ) as r:
                    assert r.status == 400

                # 4. Run Novel2Manga job with MOSS-Image + style_overrides
                job_payload = {
                    "mode": "novel2manga",
                    "title": "星际雨夜",
                    "project_id": "demo_star_rain",
                    "story": "雨夜的站台上，林晓说道：「我们一定还会再见的！」陈默转身看向远处闪烁的霓虹灯。",
                    "pages": 1,
                    "style": "full_color_anime",
                    "enable_pop_out": False,
                    "bg_focus_strength": 0.35,
                    "provider": "comfyui",
                    "architecture": "moss_image",
                    "model": "moss_image_sft_int8_convrot.safetensors",
                    "loras": [{"name": "MOSS-Manga-Alpha-LoRA.safetensors", "strength": 0.75, "enabled": True}],
                    "steps": 12,
                    "cfg": 3.0,
                    "planner_mode": "offline",
                }
                async with session.post(f"{base}/api/workbench/jobs", headers=auth_headers, json=job_payload) as r:
                    assert r.status == 202
                    job_id = (await r.json())["id"]

                sse_events: list[str] = []
                async with session.get(f"{base}/api/workbench/jobs/{job_id}/events") as r:
                    assert r.status == 200
                    async for raw_line in r.content:
                        line = raw_line.decode("utf-8", errors="ignore").strip()
                        if line.startswith("event: "):
                            sse_events.append(line[7:].strip())
                        if "job_completed" in sse_events or "job_failed" in sse_events:
                            break

                async with session.get(f"{base}/api/workbench/jobs/{job_id}") as r:
                    final_job = await r.json()
                assert final_job["status"] == "done", f"Job failed: {final_job}"
                assert final_job["pdf_url"] is not None

                manifest = json.loads((projects_dir / "demo_star_rain" / "manifest.json").read_text(encoding="utf-8"))
                assert manifest["style"]["enable_pop_out"] is False
                assert abs(float(manifest["style"]["bg_focus_strength"]) - 0.35) < 1e-3
                assert manifest["metadata"]["active_comfy_architecture"] == "moss_image"

                # 5. Authenticated WebSocket + bubble CRUD + Human PUT scene
                ws = await session.ws_connect(f"{base}/api/workbench/ws", headers=auth_headers)
                assert (await ws.receive_json())["type"] == "connected"

                async def _invoke(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
                    async with session.post(
                        f"{base}/api/workbench/tools/invoke",
                        headers=auth_headers,
                        json={"name": name, "arguments": arguments, "origin": "ai"},
                    ) as resp:
                        body = await resp.json()
                        assert resp.status == 200, body
                        assert body["ok"] is True
                        return body["result"]

                added = await _invoke(
                    "bubble_add",
                    {"project_id": "demo_star_rain", "page": 1, "text": "测试竖排对白", "kind": "shout"},
                )
                bid = added["bubble"]["id"]
                assert (await ws.receive_json())["type"] == "bubble_added"

                await _invoke(
                    "bubble_update",
                    {"project_id": "demo_star_rain", "page": 1, "bubble_id": bid, "text": "AI 修改后的呐喊！", "font_size": 36},
                )
                assert (await ws.receive_json())["type"] == "bubble_updated"

                await _invoke(
                    "bubble_move",
                    {"project_id": "demo_star_rain", "page": 1, "bubble_id": bid, "x": 420, "y": 310},
                )
                assert (await ws.receive_json())["type"] == "bubble_moved"

                await _invoke("bubble_delete", {"project_id": "demo_star_rain", "page": 1, "bubble_id": bid})
                assert (await ws.receive_json())["type"] == "bubble_deleted"

                # 6. QA-R1-01 + QA-R1-04: Regenerate with DIFFERENT steps & LoRA -> returns COMPLETE generation_params
                #    (with versions & references!), then Rollback to v1 reverts BOTH image AND parameters!
                mock_comfy.fill_color = (230, 35, 35)
                regen_v2 = await _invoke(
                    "panel_regenerate",
                    {
                        "project_id": "demo_star_rain",
                        "panel_id": "p1_1",
                        "steps": 44,
                        "loras": [{"name": r"Anima\画风\azur_lane_style.safetensors", "strength": 0.9, "enabled": True}],
                        "prompt_natural": "v2 dramatic crimson scene",
                    },
                )
                assert regen_v2["status"] == "done"
                gp_v2 = regen_v2["generation_params"]
                # QA-R1-01 regression check: references & versions MUST be present lists!
                assert isinstance(gp_v2["references"], list)
                assert isinstance(gp_v2["versions"], list)
                assert len(gp_v2["versions"]) == 2
                assert gp_v2["steps"] == 44
                assert gp_v2["active_version"] == 2
                ws_regen = await ws.receive_json()
                assert ws_regen["type"] == "panel_updated"
                assert isinstance(ws_regen["data"]["generation_params"]["versions"], list)
                assert isinstance(ws_regen["data"]["generation_params"]["references"], list)

                # Inpaint (v3) preserves corners outside mask
                mock_comfy.fill_color = (250, 220, 20)
                inpaint_v3 = await _invoke(
                    "panel_inpaint",
                    {
                        "project_id": "demo_star_rain",
                        "panel_id": "p1_1",
                        "prompt": "bright yellow lantern",
                        "bbox": [0.25, 0.25, 0.75, 0.75],
                        "feather_radius": 2,
                    },
                )
                assert inpaint_v3["status"] == "done"
                assert isinstance(inpaint_v3["generation_params"]["versions"], list)
                assert len(inpaint_v3["generation_params"]["versions"]) == 3
                assert (await ws.receive_json())["type"] == "panel_updated"

                inpainted_im = Image.open(projects_dir / "demo_star_rain" / "panels" / "p1_1.png").convert("RGB")
                corner_px = inpainted_im.getpixel((5, 5))
                center_px = inpainted_im.getpixel((inpainted_im.width // 2, inpainted_im.height // 2))
                assert corner_px[0] > 180 and corner_px[1] < 80, f"Outside mask drifted: {corner_px}"
                assert center_px[0] > 200 and center_px[1] > 180, f"Inside mask not painted: {center_px}"

                # QA-R1-04: Rollback to v1 reverts BOTH image (blue!) AND steps (12!) AND LoRA (MOSS-Manga-Alpha)!
                rb_res = await _invoke("panel_rollback", {"project_id": "demo_star_rain", "panel_id": "p1_1", "version": 1})
                assert rb_res["version"] == 1
                rb_gp = rb_res["generation_params"]
                assert rb_gp["steps"] == 12
                assert rb_gp["active_version"] == 1
                assert any(l["name"] == "MOSS-Manga-Alpha-LoRA.safetensors" for l in rb_gp["loras"])
                assert all(l["name"] != r"Anima\画风\azur_lane_style.safetensors" for l in rb_gp["loras"])
                assert (await ws.receive_json())["type"] == "panel_updated"

                restored_im = Image.open(projects_dir / "demo_star_rain" / "panels" / "p1_1.png").convert("RGB")
                assert restored_im.getpixel((restored_im.width // 2, restored_im.height // 2))[2] > 180

                # 7. Legacy AGY provider rejected cleanly (400) & External API single-panel regen works!
                async with session.post(
                    f"{base}/api/workbench/panels/generate",
                    headers=auth_headers,
                    json={"project_id": "demo_star_rain", "panel_id": "p1_1", "provider": "agy_image_generator"},
                ) as r_bad:
                    assert r_bad.status == 400

                ext_regen = await _invoke(
                    "panel_regenerate",
                    {
                        "project_id": "demo_star_rain",
                        "panel_id": "p1_1",
                        "provider": "external_api",
                        "api_type": "openai_compat",
                        "model": "gpt-image-1",
                        "base_url": ext_url,
                        "api_key": "test-key",
                    },
                )
                assert ext_regen["status"] == "done"
                assert ext_regen["provider"] == "external_api"
                assert isinstance(ext_regen["generation_params"]["versions"], list)
                assert (await ws.receive_json())["type"] == "panel_updated"

                # 8. Comic2Manga multipart upload + mock External API redraw
                form = aiohttp.FormData()
                form.add_field("category", "comic")
                form.add_field("files", _make_png_bytes((240, 240, 240), (600, 800)), filename="sample_page.png", content_type="image/png")
                async with session.post(
                    f"{base}/api/workbench/uploads?category=comic",
                    headers=auth_headers,
                    data=form,
                ) as r:
                    assert r.status == 200
                    comic_path = (await r.json())["files"][0]["path"]

                comic_job_payload = {
                    "mode": "manga2manga",
                    "title": "黑白转全彩测试",
                    "project_id": "demo_comic_colorize",
                    "inputs": [comic_path],
                    "pages": 1,
                    "redraw_mode": "colorize",
                    "redraw_layout_mode": "repanel",
                    "style": "full_color_anime",
                    "provider": "external_api",
                    "api_type": "openai_compat",
                    "model": "gpt-image-1",
                    "base_url": ext_url,
                    "api_key": "test-key",
                    "planner_mode": "offline",
                }
                async with session.post(f"{base}/api/workbench/jobs", headers=auth_headers, json=comic_job_payload) as r:
                    assert r.status == 202
                    cjob_id = (await r.json())["id"]

                for _ in range(60):
                    async with session.get(f"{base}/api/workbench/jobs/{cjob_id}") as r:
                        st = await r.json()
                    if st["status"] in ("done", "failed"):
                        break
                    await asyncio.sleep(0.1)
                assert st["status"] == "done", st

                await ws.close()
        finally:
            daemon.stop()
            await mock_comfy.stop()
            await mock_ext.stop()

    asyncio.run(_run())


# ============================================================================
# 4. MCP Stdio Server (Live Daemon + Headless), CLI `ctl`, & Desktop Smoke
# ============================================================================

def _mcp_exchange(proc: subprocess.Popen[bytes], payload: dict[str, Any]) -> dict[str, Any]:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
    proc.stdin.flush()
    line = proc.stdout.readline().decode("utf-8")
    assert line, "MCP server closed stdout unexpectedly"
    return json.loads(line)


def test_mcp_stdio_headless_and_live_daemon(tmp_path: Path) -> None:
    projects_dir = tmp_path / "projects"
    proj_dir = projects_dir / "mcp_demo"
    (proj_dir / "panels").mkdir(parents=True)
    panel_img = proj_dir / "panels" / "p1_1.png"
    panel_img.write_bytes(_make_png_bytes((100, 140, 220)))
    manifest = {
        "project_id": "mcp_demo",
        "title": "MCP 测试工程",
        "mode": "novel2manga",
        "language": "zh",
        "style": {"preset": "monochrome_seinen", "page_width": 1240, "page_height": 1754},
        "characters": [],
        "locations": [],
        "pages": [
            {
                "page": 1,
                "template_id": "full_bleed",
                "summary": "MCP Test",
                "panels": [
                    {
                        "id": "p1_1",
                        "page": 1,
                        "index_in_page": 1,
                        "role": "medium",
                        "rect": [44, 44, 1152, 1666],
                        "polygon": [[44, 44], [1196, 44], [1196, 1710], [44, 1710]],
                        "image_path": str(panel_img),
                        "status": "generated",
                        "texts": [],
                    }
                ],
            }
        ],
    }
    (proj_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    env = {
        **os.environ,
        "USERPROFILE": str(fake_home),
        "HOME": str(fake_home),
        "PYTHONPATH": str(STUDIO_ROOT),
    }

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "mangaflow_studio_core.mcp_server",
            "--headless",
            "--projects-dir",
            str(projects_dir),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(STUDIO_ROOT),
        env=env,
    )
    try:
        assert _mcp_exchange(proc, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})["result"]["serverInfo"]["name"] == "mangaflow-studio"
        assert _mcp_exchange(proc, {"jsonrpc": "2.0", "id": 2, "method": "ping"})["result"] == {}
        assert len(_mcp_exchange(proc, {"jsonrpc": "2.0", "id": 3, "method": "tools/list"})["result"]["tools"]) == 110
        assert len(_mcp_exchange(proc, {"jsonrpc": "2.0", "id": 4, "method": "resources/list"})["result"]["resources"]) == 5

        call_res = _mcp_exchange(
            proc,
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "project_list", "arguments": {}}},
        )
        parsed = json.loads(call_res["result"]["content"][0]["text"])
        assert parsed["transport"] == "headless"
        assert parsed["result"]["total"] == 1

        snap_res = _mcp_exchange(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "page_snapshot",
                    "arguments": {"project_id": "mcp_demo", "page": 1, "include_base64": True},
                },
            },
        )
        blocks = snap_res["result"]["content"]
        assert len(blocks) == 2
        assert blocks[1]["type"] == "image"
        assert blocks[1]["mimeType"] == "image/png"
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait(timeout=10)

    daemon_file = fake_home / ".mangaflow" / "daemon.json"
    orig_daemon_file = event_bus.DAEMON_FILE
    event_bus.DAEMON_FILE = daemon_file
    daemon = EmbeddedDaemonServer(
        host="127.0.0.1",
        port=0,
        projects_dir=projects_dir,
        mode="desktop",
        register_discovery=True,
    )
    daemon.start()
    try:
        proc2 = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "mangaflow_studio_core.mcp_server",
                "--projects-dir",
                str(projects_dir),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(STUDIO_ROOT),
            env=env,
        )
        try:
            call_live = _mcp_exchange(
                proc2,
                {
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "tools/call",
                    "params": {"name": "project_list", "arguments": {}},
                },
            )
            parsed_live = json.loads(call_live["result"]["content"][0]["text"])
            assert parsed_live["transport"] == "daemon"
            assert parsed_live["ok"] is True
        finally:
            if proc2.stdin:
                proc2.stdin.close()
            proc2.wait(timeout=10)
    finally:
        daemon.stop()
        event_bus.DAEMON_FILE = orig_daemon_file


def test_cli_ctl_and_desktop_headless_smoke(tmp_path: Path) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    env = {
        **os.environ,
        "USERPROFILE": str(fake_home),
        "HOME": str(fake_home),
        "PYTHONPATH": str(STUDIO_ROOT),
    }

    r1 = subprocess.run(
        [sys.executable, "-m", "mangaflow_studio_core.ctl", "list-tools", "--format", "openai"],
        cwd=str(STUDIO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=20,
    )
    assert r1.returncode == 0, r1.stderr
    assert len(json.loads(r1.stdout)) == 110

    r2 = subprocess.run(
        [
            sys.executable,
            "-m",
            "mangaflow_studio_core.ctl",
            "--headless",
            "--projects-dir",
            str(projects_dir),
            "project_list",
        ],
        cwd=str(STUDIO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=20,
    )
    assert r2.returncode == 0, r2.stderr
    data = json.loads(r2.stdout)
    assert data["transport"] == "headless" and data["ok"] is True

    r3 = subprocess.run(
        [
            sys.executable,
            str(STUDIO_ROOT / "desktop" / "desktop_app.py"),
            "--headless-smoke",
            "--projects-dir",
            str(projects_dir),
        ],
        cwd=str(STUDIO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=25,
    )
    assert r3.returncode == 0, r3.stderr
    desktop_info = json.loads(r3.stdout.strip().splitlines()[-1])
    assert desktop_info["is_desktop"] is True
    assert desktop_info["studio"] == "MangaFlowStudio"
    assert not (fake_home / ".mangaflow" / "daemon.json").exists()


# ============================================================================
# 4B. Round 2 QA Regression Suite (QA-R1-04 legacy v1, QA-R2-01 AGY baseline, QA-R2-02 SSE, QA-R2-03 Inpaint)
# ============================================================================

def test_round2_qa_regressions(tmp_path: Path) -> None:
    """Covers QA-R1-04 (legacy v1 rollback without v2 leak), legacy AGY manifest coercion,
    MOSS-Image low-VRAM clip_device='cpu' + vae_tiled workflow, QA-R2-02 (job_completed SSE carries stage_label & pages),
    and QA-R2-03 (inpaint prompt dedupe)."""
    from mangaflow_studio_core.job_manager import WorkbenchJobManager
    from mangaflow_studio_core.panel_ops import _build_comfyui_workflow, execute_panel_operation
    from mangaflow_studio_core.project_service import (
        coerce_provider_id,
        get_panel_generation_params,
        get_project_config,
        rollback_panel_version,
    )

    async def _run() -> None:
        mock_comfy = MockComfyServer(fill_color=(120, 80, 200))
        comfy_url = await mock_comfy.start()
        try:
            projects_dir = tmp_path / "r2_projects"
            pdir = projects_dir / "legacy_proj"
            (pdir / "panels").mkdir(parents=True)
            (pdir / "history" / "p1_1").mkdir(parents=True)

            # --- 1. QA-R1-04: Legacy v1 (NO nested generation_params, 1024x1024) + v2 (768x512, custom steps/cfg/sampler/scheduler/loras)
            v1_img = pdir / "history" / "p1_1" / "v001.png"
            v2_img = pdir / "history" / "p1_1" / "v002.png"
            v1_bytes = _make_png_bytes((20, 180, 90), (1024, 1024))
            v2_bytes = _make_png_bytes((200, 40, 40), (768, 512))
            v1_img.write_bytes(v1_bytes)
            v2_img.write_bytes(v2_bytes)
            (pdir / "panels" / "p1_1.png").write_bytes(v2_bytes)

            # Write legacy v1 (top-level fields only, NO generation_params!) + v2 (full custom params)
            (pdir / "history" / "p1_1" / "versions.json").write_text(
                json.dumps(
                    [
                        {
                            "version": 1,
                            "action": "generate",
                            "provider": "comfyui",
                            "model": "oneObsessionBranch_matureAnimaV1.safetensors",
                            "seed": 11111,
                            "prompt": "legacy v1 original prompt",
                            "archived_path": str(v1_img),
                        },
                        {
                            "version": 2,
                            "action": "regenerate",
                            "provider": "comfyui",
                            "model": "anima_turboV11.safetensors",
                            "seed": 22222,
                            "prompt": "v2 custom prompt",
                            "archived_path": str(v2_img),
                            "generation_params": {
                                "provider": "comfyui",
                                "model": "anima_turboV11.safetensors",
                                "architecture": "anima",
                                "loras": [{"name": r"Anima\画风\azur_lane_style.safetensors", "strength": 0.9, "enabled": True}],
                                "steps": 14,
                                "cfg": 2.2,
                                "sampler_name": "dpmpp_2m",
                                "scheduler": "karras",
                                "seed": 22222,
                                "width": 768,
                                "height": 512,
                                "denoise": 0.42,
                                "prompt_natural": "v2 custom prompt",
                                "prompt_danbooru": "v2 custom prompt",
                            },
                        },
                    ],
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            (pdir / "manifest.json").write_text(
                json.dumps(
                    {
                        "project_id": "legacy_proj",
                        "title": "Legacy Rollback Test",
                        "mode": "novel2manga",
                        "language": "zh",
                        "style": {"preset": "monochrome_seinen", "page_width": 1240, "page_height": 1754},
                        "metadata": {"active_image_provider": "comfyui", "active_image_model": "oneObsessionBranch_matureAnimaV1.safetensors"},
                        "characters": [],
                        "locations": [],
                        "pages": [
                            {
                                "page": 1,
                                "template_id": "full_bleed",
                                "summary": "Page 1",
                                "panels": [
                                    {
                                        "id": "p1_1",
                                        "page": 1,
                                        "index_in_page": 1,
                                        "role": "medium",
                                        "rect": [44, 44, 1152, 1666],
                                        "polygon": [[44, 44], [1196, 44], [1196, 1710], [44, 1710]],
                                        "gen_size": [768, 512],
                                        "image_path": str(pdir / "panels" / "p1_1.png"),
                                        "status": "generated",
                                        "seed": 22222,
                                        "texts": [],
                                    }
                                ],
                            }
                        ],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            (pdir / "workbench_meta.json").write_text(
                json.dumps(
                    {
                        "defaults": {},
                        "panels": {
                            "p1_1": {
                                "provider": "comfyui",
                                "model": "anima_turboV11.safetensors",
                                "steps": 14,
                                "cfg": 2.2,
                                "sampler_name": "dpmpp_2m",
                                "scheduler": "karras",
                                "width": 768,
                                "height": 512,
                                "seed": 22222,
                                "loras": [{"name": r"Anima\画风\azur_lane_style.safetensors", "strength": 0.9, "enabled": True}],
                                "active_version": 2,
                            }
                        },
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            rb = rollback_panel_version(projects_dir, "legacy_proj", "p1_1", 1)
            gp = rb["generation_params"]
            gp_reload = get_panel_generation_params(pdir, "p1_1")
            for check_gp in (gp, gp_reload):
                assert check_gp["active_version"] == 1
                assert check_gp["model"] == "oneObsessionBranch_matureAnimaV1.safetensors"
                assert check_gp["seed"] == 11111
                assert check_gp["steps"] == 28, f"Leaked v2 steps: {check_gp['steps']}"
                assert abs(check_gp["cfg"] - 4.5) < 1e-6, f"Leaked v2 cfg: {check_gp['cfg']}"
                assert check_gp["sampler_name"] == "er_sde", f"Leaked v2 sampler: {check_gp['sampler_name']}"
                assert check_gp["scheduler"] == "simple", f"Leaked v2 scheduler: {check_gp['scheduler']}"
                assert check_gp["width"] == 1024 and check_gp["height"] == 1024, f"Leaked v2 dims: {check_gp['width']}x{check_gp['height']}"
                assert check_gp["loras"] == [], f"Leaked v2 loras: {check_gp['loras']}"

            # --- 2. Legacy AGY manifest coercion & MOSS-Image low-VRAM (clip_device='cpu', vae_tiled=True) workflow
            assert coerce_provider_id("agy_image_generator") == "comfyui"
            assert coerce_provider_id("agy_image_generator", {"api_key": "sk-test"}) == "external_api"
            assert coerce_provider_id("external_api") == "external_api"

            legacy_agy_dir = projects_dir / "legacy_agy_proj"
            (legacy_agy_dir / "panels").mkdir(parents=True)
            (legacy_agy_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "project_id": "legacy_agy_proj",
                        "title": "旧版AGY项目迁移测试",
                        "mode": "novel2manga",
                        "language": "zh",
                        "style": {"preset": "monochrome_seinen", "page_width": 1240, "page_height": 1754},
                        "metadata": {"active_image_provider": "agy_image_generator", "active_image_model": "agy-nano-banana"},
                        "characters": [],
                        "locations": [],
                        "pages": [],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            legacy_cfg = get_project_config(projects_dir, "legacy_agy_proj")
            assert legacy_cfg["generation_defaults"]["provider"] == "comfyui"
            assert not legacy_cfg["generation_defaults"]["model"].startswith("agy-")

            moss_wf = _build_comfyui_workflow(
                prompt="test moss",
                negative="blurry",
                width=1264,
                height=848,
                seed=42,
                steps=36,
                cfg=3.0,
                sampler_name="euler",
                scheduler="simple",
                model_name="moss_image_sft_int8_convrot.safetensors",
                architecture="moss_image",
                clip_name="qwen3.5_9b_int8_convrot.safetensors",
                clip_device="cpu",
                vae_name="flux2-vae.safetensors",
                vae_tiled=True,
            )
            assert moss_wf["2"]["inputs"]["device"] == "cpu"
            assert moss_wf["8"]["class_type"] == "VAEDecodeTiled"

            # --- 3. QA-R2-03: Inpaint edit_instruction MUST NOT be prepended twice
            mask_b64 = "data:image/png;base64," + base64.b64encode(_make_png_bytes((255, 255, 255), (256, 256))).decode("ascii")
            src_b64 = "data:image/png;base64," + base64.b64encode(_make_png_bytes((80, 90, 100), (256, 256))).decode("ascii")
            instr = "让角色改为微笑表情"
            async with aiohttp.ClientSession() as session:
                mock_comfy.submitted_workflows.clear()
                await execute_panel_operation(
                    session=session,
                    projects_dir=projects_dir,
                    comfy_url=comfy_url,
                    payload={
                        "project_id": "legacy_proj",
                        "panel_id": "p1_1",
                        "mode": "inpaint",
                        "provider": "comfyui",
                        "architecture": "anima",
                        "model": "oneObsessionBranch_matureAnimaV1.safetensors",
                        "edit_instruction": instr,
                        "prompt_natural": "1girl, classroom",
                        "prompt_danbooru": "1girl, classroom",
                        "source_image_data_url": src_b64,
                        "mask_image_data_url": mask_b64,
                        "width": 512,
                        "height": 512,
                    },
                )
                wf1 = json.dumps(mock_comfy.submitted_workflows[-1], ensure_ascii=False)
                assert wf1.count(instr) == 1, f"Expected edit_instruction exactly once in ComfyUI workflow, got {wf1.count(instr)}"

                # Even if caller already prepended instr, backend guard keeps count == 1!
                await execute_panel_operation(
                    session=session,
                    projects_dir=projects_dir,
                    comfy_url=comfy_url,
                    payload={
                        "project_id": "legacy_proj",
                        "panel_id": "p1_1",
                        "mode": "inpaint",
                        "provider": "comfyui",
                        "architecture": "anima",
                        "model": "oneObsessionBranch_matureAnimaV1.safetensors",
                        "edit_instruction": instr,
                        "prompt_natural": f"{instr}, 1girl, classroom",
                        "prompt_danbooru": f"{instr}, 1girl, classroom",
                        "source_image_data_url": src_b64,
                        "mask_image_data_url": mask_b64,
                        "width": 512,
                        "height": 512,
                    },
                )
                wf2 = json.dumps(mock_comfy.submitted_workflows[-1], ensure_ascii=False)
                assert wf2.count(instr) == 1, f"Duplicate edit_instruction leaked into workflow: {wf2.count(instr)}"

                # --- 4. QA-R2-02: job_completed SSE event carries updated stage_label & pages
                jm = WorkbenchJobManager(projects_dir, comfy_url)
                job = jm.start_job(
                    session,
                    {
                        "mode": "novel2manga",
                        "title": "SSE完成态测试",
                        "story": "陈墨说道：「准备出发！」微风吹过操场。",
                        "pages": 1,
                        "provider": "comfyui",
                        "architecture": "anima",
                        "planner_mode": "offline",
                    },
                )
                q = jm.subscribe(job["id"])
                completed_evt: dict[str, Any] | None = None
                try:
                    deadline = time.monotonic() + 20
                    while time.monotonic() < deadline:
                        evt = await asyncio.wait_for(q.get(), timeout=10.0)
                        if evt["event"] == "job_completed":
                            completed_evt = evt
                            break
                finally:
                    jm.unsubscribe(job["id"], q)
                assert completed_evt is not None, "Did not receive job_completed SSE event"
                assert completed_evt["data"].get("stage_label") == "漫画生成完成！"
                assert isinstance(completed_evt["data"].get("pages"), list) and len(completed_evt["data"]["pages"]) == 1
        finally:
            await mock_comfy.stop()

    asyncio.run(_run())


# ============================================================================
# 5. Headless Chromium Playwright Full Interactive Smoke (Mock ComfyUI)
# ============================================================================

def test_playwright_frontend_ui_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests React + Fabric v6 UI against live Daemon + Mock ComfyUI:
    regenerate (QA-R1-01), SSE stability (QA-R1-02), AGY queue (QA-R1-05),
    provider reset (QA-R1-07), Inpaint Invert & 0 warnings (QA-R1-12), themes, 1480x920 & 1180x760.
    """
    async def _run() -> None:
        mock_comfy = MockComfyServer(fill_color=(45, 130, 210))
        comfy_url = await mock_comfy.start()

        projects_dir = tmp_path / "ui_projects"
        proj_dir = projects_dir / "ui_smoke_proj"
        (proj_dir / "panels").mkdir(parents=True)
        panel_img = proj_dir / "panels" / "p1_1.png"
        panel_img.write_bytes(_make_png_bytes((75, 110, 195), (512, 768)))
        wide_panel_img = proj_dir / "panels" / "p1_2.png"
        wide_panel_img.write_bytes(_make_png_bytes((60, 140, 180), (1536, 640)))
        manifest = {
            "project_id": "ui_smoke_proj",
            "title": "UI 烟雾测试工程",
            "mode": "novel2manga",
            "language": "zh",
            "style": {
                "preset": "monochrome_seinen",
                "page_width": 1240,
                "page_height": 1754,
                "enable_pop_out": True,
                "bg_focus_strength": 0.65,
            },
            "metadata": {
                "active_image_provider": "comfyui",
                "active_image_model": "oneObsessionBranch_matureAnimaV1.safetensors",
            },
            "characters": [],
            "locations": [],
            "pages": [
                {
                    "page": 1,
                    "template_id": "classic_2_weighted_top",
                    "summary": "UI Smoke Page",
                    "panels": [
                        {
                            "id": "p1_1",
                            "page": 1,
                            "index_in_page": 1,
                            "role": "medium",
                            "rect": [44, 44, 1152, 920],
                            "polygon": [[44, 44], [1196, 44], [1196, 964], [44, 964]],
                            "image_path": str(panel_img),
                            "status": "generated",
                            "texts": [{"kind": "speech", "text": "初始竖排对白", "pos": [0.75, 0.22], "reading_order": 1}],
                        },
                        {
                            "id": "p1_2",
                            "page": 1,
                            "index_in_page": 2,
                            "role": "establishing",
                            "rect": [44, 988, 1152, 722],
                            "polygon": [[44, 988], [1196, 988], [1196, 1710], [44, 1710]],
                            "gen_size": [1536, 640],
                            "image_path": str(wide_panel_img),
                            "status": "generated",
                            "texts": [],
                        },
                    ],
                }
            ],
        }
        (proj_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

        from mangaflow_studio_core import character_templates as _char_tpls, lora_hub as _lora_hub, routes as _studio_routes

        stub_preview_png = _make_png_bytes((110, 145, 210), (240, 300))

        async def _stub_fetch_cached_preview(_session: aiohttp.ClientSession, raw_url: str) -> tuple[bytes, str]:
            _lora_hub.validate_preview_url(raw_url)
            return stub_preview_png, "image/png"

        monkeypatch.setattr(_char_tpls, "CHARACTER_TEMPLATES_DIR", tmp_path / "ui_char_templates")
        monkeypatch.setattr(_lora_hub, "STUDIO_PREFS_FILE", tmp_path / "ui_studio_prefs.json")
        monkeypatch.setattr(_lora_hub, "PREVIEW_CACHE_DIR", tmp_path / "ui_preview_cache")
        monkeypatch.setattr(_studio_routes, "fetch_cached_preview", _stub_fetch_cached_preview)
        monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "ui_daemon.json")
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=projects_dir,
            mode="desktop",
            register_discovery=False,
        )
        info = daemon.start()
        try:
            res = await asyncio.to_thread(
                subprocess.run,
                ["node", str(STUDIO_ROOT / "tests" / "ui_smoke.mjs")],
                cwd=str(STUDIO_ROOT),
                env={
                    **os.environ,
                    "STUDIO_URL": info["url"],
                    "STUDIO_TOKEN": info["token"],
                    "STUDIO_PROJECT_ID": "ui_smoke_proj",
                },
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=180,
            )
            assert res.returncode == 0, f"Playwright UI smoke failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            parsed = json.loads(res.stdout.strip().splitlines()[-1])
            assert parsed["ok"] is True
            assert parsed["consoleErrors"] == 0
            assert parsed["canvasWarnings"] == 0
            assert parsed["sseEventRequests"] <= 3
        finally:
            daemon.stop()
            await mock_comfy.stop()

    asyncio.run(_run())


def test_project_persistent_config_continue_and_page_regenerate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies persistent project creation, config/bible editing, char ref upload, incremental page continuation,
    specific-page regeneration with overrides, and ComfyUI v0.49+ native MOSS-Image workflow injection."""

    class NativeMossMockComfyServer(MockComfyServer):
        async def _object_info(self, req: web.Request) -> web.Response:
            node = req.match_info["node"]
            if node in (
                "ModelSamplingAuraFlow",
                "SkipLayerGuidanceDiTSimple",
                "TextEncodeMOSSImageEdit",
                "FluxKontextImageScale",
            ):
                return web.json_response({node: {"input": {"required": {}}}})
            if node == "LoraLoaderModelOnly":
                return web.json_response(
                    {
                        "LoraLoaderModelOnly": {
                            "input": {
                                "required": {
                                    "lora_name": [[
                                        "moss_image_charref_v2.safetensors",
                                        "MOSS-Manga-Alpha-LoRA.safetensors",
                                    ]]
                                }
                            }
                        }
                    }
                )
            return await super()._object_info(req)

    async def _run() -> None:
        mock_comfy = NativeMossMockComfyServer(fill_color=(120, 120, 120))
        comfy_url = await mock_comfy.start()
        projects_dir = tmp_path / "proj_persist"
        projects_dir.mkdir(parents=True)
        monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "persist_daemon.json")
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=projects_dir,
            mode="server",
            register_discovery=False,
        )
        info = daemon.start()
        headers = {"Authorization": f"Bearer {info['token']}"}
        base = info["url"]
        try:
            async with aiohttp.ClientSession(headers=headers) as session:
                # 1) Create standalone persistent project with MOSS-Image defaults & character bible
                async with session.post(
                    f"{base}/api/workbench/projects",
                    json={
                        "project_id": "elsa_moss_proj",
                        "title": "电路板测试项目",
                        "mode": "novel2manga",
                        "source_story": "“求求你不要扔掉我。”爱尔莎跪在垃圾场高崖上。\n\n男主沉默地看着远处，终究心软带她回家。\n\n第二天在办公室水房，老张炫耀着新款女仆机器人。\n\n回到家里，爱尔莎因倒开水短路倒在了地上。",
                        "style_preset": "monochrome_seinen",
                        "characters": [
                            {
                                "id": "char_elsa",
                                "name": "爱尔莎",
                                "gender_tag": "1girl",
                                "slots": {"head": "white bob hair", "upper": "white collared dress"},
                            }
                        ],
                        "generation_defaults": {
                            "provider": "comfyui",
                            "architecture": "moss_image",
                            "model": "moss_image_sft_int8_convrot.safetensors",
                            "steps": 40,
                            "cfg": 3.0,
                            "moss_charref_lora": "moss_image_charref_v2.safetensors",
                            "moss_image_strength": 1.20,
                        },
                    },
                ) as resp:
                    assert resp.status == 201
                    created = await resp.json()
                assert created["project_id"] == "elsa_moss_proj"
                assert created["generation_defaults"]["architecture"] == "moss_image"
                assert created["generation_defaults"]["moss_image_strength"] == 1.20

                # 2) Upload character reference sheet for Elsa & verify persistence
                ref_bytes = _make_png_bytes((240, 240, 240), (900, 600))
                form = aiohttp.FormData()
                form.add_field("image", ref_bytes, filename="elsa_ref.png", content_type="image/png")
                async with session.post(
                    f"{base}/api/workbench/projects/elsa_moss_proj/characters/char_elsa/reference",
                    data=form,
                ) as resp:
                    assert resp.status == 200
                    ref_res = await resp.json()
                assert Path(ref_res["reference_sheet_path"]).is_file()

                # 3) Update persistent config (add 2nd character + keep settings)
                async with session.put(
                    f"{base}/api/workbench/projects/elsa_moss_proj/config",
                    json={
                        "title": "电路板测试项目·精修",
                        "characters": [
                            {
                                "id": "char_elsa",
                                "name": "爱尔莎",
                                "gender_tag": "1girl",
                                "slots": {"head": "white bob hair with blunt bangs", "upper": "white dress"},
                            },
                            {
                                "id": "char_protagonist",
                                "name": "男主",
                                "gender_tag": "1boy",
                                "slots": {"head": "messy black hair", "upper": "white shirt with loose tie"},
                            },
                        ],
                    },
                ) as resp:
                    assert resp.status == 200
                    upd = await resp.json()
                assert upd["title"] == "电路板测试项目·精修"
                assert len(upd["characters"]) == 2
                # Preserved uploaded ref path even when PUT omitted reference_sheet_path!
                assert upd["characters"][0]["ref_url"].endswith("/references/ref_char_elsa.png")

                # 4) Incrementally continue batch 1 (2 pages) inheriting all project settings!
                async with session.post(
                    f"{base}/api/workbench/projects/elsa_moss_proj/continue",
                    json={"pages_to_add": 2},
                ) as resp:
                    assert resp.status == 202
                    job1 = await resp.json()
                for _ in range(80):
                    async with session.get(f"{base}/api/workbench/jobs/{job1['id']}") as jr:
                        st1 = await jr.json()
                    if st1["status"] in ("done", "failed"):
                        break
                    await asyncio.sleep(0.1)
                assert st1["status"] == "done", st1

                # Verify ComfyUI received native v0.49 MOSS-Image CharRef + AuraFlow + SLG workflow!
                assert len(mock_comfy.submitted_workflows) >= 1
                sample_wf = mock_comfy.submitted_workflows[0]
                node_types = {n["class_type"] for n in sample_wf.values()}
                assert "ModelSamplingAuraFlow" in node_types
                assert "SkipLayerGuidanceDiTSimple" in node_types
                assert "TextEncodeMOSSImageEdit" in node_types
                assert "FluxKontextImageScale" in node_types
                assert sample_wf["4"]["inputs"]["edit_format"] == "ai-toolkit"
                assert sample_wf["4"]["inputs"]["image_strength"] == 1.20

                # 5) Continue batch 2 (+1 more page = Page 3) with ZERO config re-entry!
                async with session.post(
                    f"{base}/api/workbench/projects/elsa_moss_proj/continue",
                    json={"pages_to_add": 1},
                ) as resp:
                    assert resp.status == 202
                    job2 = await resp.json()
                for _ in range(80):
                    async with session.get(f"{base}/api/workbench/jobs/{job2['id']}") as jr:
                        st2 = await jr.json()
                    if st2["status"] in ("done", "failed"):
                        break
                    await asyncio.sleep(0.1)
                assert st2["status"] == "done", st2

                async with session.get(f"{base}/api/workbench/projects/elsa_moss_proj/config") as cr:
                    cfg_after = await cr.json()
                assert cfg_after["progress"]["total_pages"] == 3
                assert cfg_after["progress"]["completed_pages"] == [1, 2, 3]

                # 6) Regenerate ONLY Page 2 with temporary override + save_overrides_as_default=True
                before_wf_count = len(mock_comfy.submitted_workflows)
                async with session.post(
                    f"{base}/api/workbench/projects/elsa_moss_proj/pages/generate",
                    json={
                        "pages": [2],
                        "overrides": {"steps": 32},
                        "save_overrides_as_default": True,
                    },
                ) as resp:
                    assert resp.status == 202
                    job3 = await resp.json()
                for _ in range(80):
                    async with session.get(f"{base}/api/workbench/jobs/{job3['id']}") as jr:
                        st3 = await jr.json()
                    if st3["status"] in ("done", "failed"):
                        break
                    await asyncio.sleep(0.1)
                assert st3["status"] == "done", st3
                assert len(mock_comfy.submitted_workflows) > before_wf_count
                assert mock_comfy.submitted_workflows[-1]["7"]["inputs"]["steps"] == 32

                async with session.get(f"{base}/api/workbench/projects/elsa_moss_proj/config") as cr2:
                    cfg_final = await cr2.json()
                assert cfg_final["generation_defaults"]["steps"] == 32
        finally:
            daemon.stop()
            await mock_comfy.stop()

    asyncio.run(_run())


# ============================================================================
# 6. MangaFlowStudio v2.0 — Feature 1 (Arbitrary-Image Custom-Param Masked Inpaint)
#    & Feature 2 (7-Step Decomposed Pipeline Workbench) E2E Tests
# ============================================================================

def test_v2_feature1_arbitrary_image_inpaint_custom_params_and_crop_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies Feature 1:
    - Custom inpaint params (model, loras, steps, cfg, sampler, scheduler, seed, mask_expand, feather) -> ComfyUI WF
    - mask_expand=0 omits GrowMask node cleanly
    - inpaint_crop_only=True + crop_padding preserves 100% of unmasked pixels bit-identically
    - Standalone arbitrary image inpaint (no project required) & GET /inpaint/outputs/{filename}
    - Character reference sheet inpaint (target_kind='character_ref') + history backup
    - 401 auth enforcement on unauthenticated POST /api/workbench/inpaint/run
    """
    async def _run() -> None:
        # Distinct bright-green mock ComfyUI output so pixel diff against red original is unmistakable!
        mock_comfy = MockComfyServer(fill_color=(20, 230, 60))
        comfy_url = await mock_comfy.start()
        projects_dir = tmp_path / "v2_inpaint_projects"
        projects_dir.mkdir(parents=True)
        monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "v2_inpaint_daemon.json")
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=projects_dir,
            mode="server",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        auth_headers = {"Authorization": f"Bearer {info['token']}"}
        try:
            async with aiohttp.ClientSession() as anon_session:
                async with anon_session.post(f"{base}/api/workbench/inpaint/run", json={}) as unauth_r:
                    assert unauth_r.status == 401

            async with aiohttp.ClientSession(headers=auth_headers) as session:
                # Build 256x256 pure-red source image and a crisp center-only white mask [96..160, 96..160]
                orig_img = Image.new("RGB", (256, 256), (220, 30, 30))
                mask_img = Image.new("L", (256, 256), 0)
                for y in range(96, 160):
                    for x in range(96, 160):
                        mask_img.putpixel((x, y), 255)
                sbuf, mbuf = io.BytesIO(), io.BytesIO()
                orig_img.save(sbuf, format="PNG")
                mask_img.save(mbuf, format="PNG")
                src_url = "data:image/png;base64," + base64.b64encode(sbuf.getvalue()).decode("ascii")
                mask_url = "data:image/png;base64," + base64.b64encode(mbuf.getvalue()).decode("ascii")

                # 1) Standalone arbitrary image + ALL custom params + Crop-Only + feather=0
                mock_comfy.submitted_workflows.clear()
                async with session.post(
                    f"{base}/api/workbench/inpaint/run",
                    json={
                        "target_kind": "standalone",
                        "target_id": "arb_test",
                        "provider": "comfyui",
                        "architecture": "anima",
                        "model": "anima_turboV11.safetensors",
                        "loras": [{"name": r"Anima\画风\azur_lane_style.safetensors", "strength": 0.85, "enabled": True}],
                        "steps": 19,
                        "cfg": 6.5,
                        "sampler_name": "dpmpp_2m",
                        "scheduler": "karras",
                        "seed": 77777,
                        "denoise": 0.78,
                        "feather_radius": 0,
                        "mask_expand": 16,
                        "inpaint_crop_only": True,
                        "crop_padding": 32,
                        "edit_instruction": "改为翠绿宝石",
                        "prompt_natural": "detailed manga illustration",
                        "prompt_danbooru": "detailed manga illustration",
                        "source_image_data_url": src_url,
                        "mask_image_data_url": mask_url,
                    },
                ) as resp:
                    assert resp.status == 200, await resp.text()
                    res1 = await resp.json()

                assert res1["status"] == "done"
                assert res1["target_kind"] == "standalone"
                assert res1["seed"] == 77777
                assert res1["crop_box"] == [64, 64, 192, 192]
                assert res1["before_data_url"].startswith("data:image/png;base64,")
                assert res1["image_url"].startswith("/api/workbench/inpaint/outputs/")

                # Verify standalone output is served over GET /api/workbench/inpaint/outputs/{filename}
                async with session.get(f"{base}{res1['image_url']}") as img_r:
                    assert img_r.status == 200
                    out_bytes = await img_r.read()

                # Strict PIL pixel verification: outside mask = bit-identical red (220,30,30); inside mask = green (20,230,60)!
                out_im = Image.open(io.BytesIO(out_bytes)).convert("RGB")
                assert out_im.size == (256, 256)
                assert out_im.getpixel((10, 10)) == (220, 30, 30)
                assert out_im.getpixel((240, 240)) == (220, 30, 30)
                assert out_im.getpixel((128, 128)) == (20, 230, 60)

                # Verify custom ComfyUI workflow JSON honored ALL custom parameters!
                wf1 = mock_comfy.submitted_workflows[-1]
                assert wf1["1"]["inputs"]["unet_name"] == "anima_turboV11.safetensors"
                assert wf1["lora_0"]["inputs"]["lora_name"] == r"Anima\画风\azur_lane_style.safetensors"
                assert abs(wf1["lora_0"]["inputs"]["strength_model"] - 0.85) < 1e-6
                assert wf1["15"]["class_type"] == "GrowMask"
                assert wf1["15"]["inputs"]["expand"] == 16
                assert wf1["7"]["inputs"]["steps"] == 19
                assert abs(wf1["7"]["inputs"]["cfg"] - 6.5) < 1e-6
                assert wf1["7"]["inputs"]["sampler_name"] == "dpmpp_2m"
                assert wf1["7"]["inputs"]["scheduler"] == "karras"
                assert wf1["7"]["inputs"]["seed"] == 77777
                assert abs(wf1["7"]["inputs"]["denoise"] - 0.78) < 1e-6

                # 2) Verify mask_expand=0 cleanly skips GrowMask and wires ImageToMask directly into SetLatentNoiseMask
                async with session.post(
                    f"{base}/api/workbench/inpaint/run",
                    json={
                        "target_kind": "standalone",
                        "provider": "comfyui",
                        "mask_expand": 0,
                        "prompt_danbooru": "clean test",
                        "source_image_data_url": src_url,
                        "mask_image_data_url": mask_url,
                    },
                ) as resp2:
                    assert resp2.status == 200
                wf2 = mock_comfy.submitted_workflows[-1]
                assert "15" not in wf2
                assert wf2["16"]["inputs"]["mask"] == ["14", 0]

                # 3) Character reference sheet inpaint (target_kind='character_ref') + archive backup + Command Bus invoke
                async with session.post(
                    f"{base}/api/workbench/projects",
                    json={
                        "project_id": "ref_inpaint_proj",
                        "title": "设定图重绘测试",
                        "characters": [{"id": "char_1", "name": "林夏"}],
                    },
                ) as cp:
                    assert cp.status == 201
                char_ref_path = projects_dir / "ref_inpaint_proj" / "references" / "ref_char_1.png"
                char_ref_path.write_bytes(sbuf.getvalue())

                async with session.post(
                    f"{base}/api/workbench/tools/invoke",
                    json={
                        "name": "panel_inpaint",
                        "arguments": {
                            "project_id": "ref_inpaint_proj",
                            "target_kind": "character_ref",
                            "target_id": "char_1",
                            "prompt": "silver hair clip",
                            "bbox": [0.25, 0.25, 0.75, 0.75],
                            "mask_expand": 12,
                            "steps": 22,
                            "cfg": 5.0,
                            "inpaint_crop_only": True,
                            "feather_radius": 0,
                        },
                    },
                ) as tr:
                    assert tr.status == 200, await tr.text()
                    tres = await tr.json()
                assert tres["ok"] is True
                assert tres["result"]["target_kind"] == "character_ref"
                assert (projects_dir / "ref_inpaint_proj" / "history" / "ref_char_1" / "v001.png").is_file()
                reloaded_ref = Image.open(char_ref_path).convert("RGB")
                assert reloaded_ref.getpixel((10, 10)) == (220, 30, 30)
                assert reloaded_ref.getpixel((128, 128)) == (20, 230, 60)
        finally:
            daemon.stop()
            await mock_comfy.stop()

    asyncio.run(_run())


def test_v2_feature2_seven_step_decomposed_pipeline_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full 7-step decomposed pipeline E2E via live Daemon REST API & Command Bus (zero real GPU calls)."""
    async def _run() -> None:
        mock_comfy = MockComfyServer(fill_color=(90, 140, 210))
        comfy_url = await mock_comfy.start()
        projects_dir = tmp_path / "v2_pipeline_projects"
        projects_dir.mkdir(parents=True)
        monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "v2_pipe_daemon.json")
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=projects_dir,
            mode="server",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        headers = {"Authorization": f"Bearer {info['token']}"}
        pid = "seven_step_demo"
        try:
            async with aiohttp.ClientSession() as anon:
                async with anon.post(f"{base}/api/workbench/projects/{pid}/pipeline/bible/extract", json={}) as r401:
                    assert r401.status == 401

            async with aiohttp.ClientSession(headers=headers) as session:
                # STEP 1: Create project with script & style
                async with session.post(
                    f"{base}/api/workbench/projects",
                    json={
                        "project_id": pid,
                        "title": "星海分步测试",
                        "mode": "novel2manga",
                        "source_story": "林晓站在天台上，低声说道：「今晚的星空好亮。」\n\n陈墨转身笑道：「走吧，教室里还有秘密等着我们！」",
                        "style_preset": "monochrome_seinen",
                        "generation_defaults": {
                            "provider": "comfyui",
                            "architecture": "anima",
                            "model": "oneObsessionBranch_matureAnimaV1.safetensors",
                            "steps": 24,
                        },
                    },
                ) as r1:
                    assert r1.status == 201

                async with session.get(f"{base}/api/workbench/projects/{pid}/pipeline/status") as rs:
                    assert rs.status == 200
                    st0 = await rs.json()
                assert st0["total_steps"] == 7
                assert len(st0["steps"]) == 7
                assert len(st0["templates"]) >= 10

                # STEP 2A: Extract Bible (zero pages created!)
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/pipeline/bible/extract",
                    json={"planner_mode": "offline", "overwrite": True},
                ) as r2a:
                    assert r2a.status == 200, await r2a.text()
                    b_res = await r2a.json()
                assert len(b_res["characters"]) >= 1
                assert len(b_res["locations"]) >= 1
                assert len(b_res["pipeline_status"]["pages"]) == 0

                # STEP 2B: Generate single Character ref via MockComfy (verifies 1264x848 3:2 + 3-view turnaround without back view in neg!)
                first_char_id = b_res["characters"][0]["id"]
                first_loc_id = b_res["locations"][0]["id"]
                mock_comfy.submitted_workflows.clear()
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/pipeline/references/generate",
                    json={"target_type": "character", "target_id": first_char_id},
                ) as r2b:
                    assert r2b.status == 200, await r2b.text()
                    ref_res = await r2b.json()
                assert len(ref_res["generated"]) == 1
                assert Path(ref_res["generated"][0]["path"]).is_file()
                ref_wf = mock_comfy.submitted_workflows[-1]
                assert ref_wf["6"]["inputs"]["width"] == 1264
                assert ref_wf["6"]["inputs"]["height"] == 848
                ref_pos = str(ref_wf["4"]["inputs"].get("text") or ref_wf["4"]["inputs"].get("prompt") or "")
                ref_neg = str(ref_wf["5"]["inputs"].get("text") or ref_wf["5"]["inputs"].get("prompt") or "")
                assert "back view" in ref_pos.lower()
                assert "back view" not in ref_neg.lower()
                assert "from behind" not in ref_neg.lower()

                loc_form = aiohttp.FormData()
                loc_form.add_field("image", _make_png_bytes((60, 80, 110), (640, 360)), filename="loc.png", content_type="image/png")
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/locations/{first_loc_id}/reference",
                    data=loc_form,
                ) as r2c:
                    assert r2c.status == 200
                    loc_res = await r2c.json()
                assert Path(loc_res["reference_sheet_path"]).is_file()

                # STEP 3A: Plan-Only Storyboard (2 pages, ZERO panels rendered, edited Bible preserved!)
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/pipeline/storyboard/plan",
                    json={"pages": 2, "include_cover": False},
                ) as r3a:
                    assert r3a.status == 200, await r3a.text()
                    sb_res = await r3a.json()
                assert len(sb_res["pages"]) == 2
                assert all(pg["completed_panels"] == 0 for pg in sb_res["pages"])
                assert sb_res["pipeline_status"]["characters"][0]["ref_url"] != ""

                # STEP 3B: Switch Page 1 template to 2-panel classic_2_weighted_top + edit beat & dialogue
                async with session.put(
                    f"{base}/api/workbench/projects/{pid}/pipeline/storyboard/pages/1",
                    json={
                        "template_id": "classic_2_weighted_top",
                        "summary": "定制天台开场页",
                        "panels": [
                            {
                                "id": "p1_1",
                                "role": "establishing",
                                "beat_summary": "天台夜景全景特写",
                                "texts": [{"kind": "speech", "speaker": "林晓", "text": "这就是分步工作流！"}],
                            }
                        ],
                    },
                ) as r3b:
                    assert r3b.status == 200, await r3b.text()
                    sb_upd = await r3b.json()
                assert sb_upd["page"]["template_id"] == "classic_2_weighted_top"
                assert len(sb_upd["page"]["panels"]) == 2
                assert sb_upd["page"]["panels"][0]["beat_summary"] == "天台夜景全景特写"

                # STEP 4: Compile Bilingual Prompts via Command Bus!
                async with session.post(
                    f"{base}/api/workbench/tools/invoke",
                    json={"name": "step_prompts_compile", "arguments": {"project_id": pid}},
                ) as r4:
                    assert r4.status == 200, await r4.text()
                    pr_res = await r4.json()
                assert pr_res["ok"] is True
                assert pr_res["result"]["compiled_count"] >= 4

                # STEP 5A: Render ONLY single panel p1_1 via scope='panels'
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/pipeline/panels/render",
                    json={"scope": "panels", "panel_ids": ["p1_1"]},
                ) as r5a:
                    assert r5a.status == 202
                    j5a = await r5a.json()
                for _ in range(80):
                    async with session.get(f"{base}/api/workbench/jobs/{j5a['id']}") as jr:
                        st5a = await jr.json()
                    if st5a["status"] in ("done", "failed"):
                        break
                    await asyncio.sleep(0.1)
                assert st5a["status"] == "done", st5a
                assert (projects_dir / pid / "panels" / "p1_1.png").is_file()
                assert not (projects_dir / pid / "panels" / "p1_2.png").is_file()

                # STEP 5B: Render ALL remaining pending panels via scope='pending'
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/pipeline/panels/render",
                    json={"scope": "pending"},
                ) as r5b:
                    assert r5b.status == 202
                    j5b = await r5b.json()
                for _ in range(80):
                    async with session.get(f"{base}/api/workbench/jobs/{j5b['id']}") as jr:
                        st5b = await jr.json()
                    if st5b["status"] in ("done", "failed"):
                        break
                    await asyncio.sleep(0.1)
                assert st5b["status"] == "done", st5b

                # STEP 6: Postprocess — Reletter + Screentone (rollbackable!) + Ink Normalize
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/pipeline/postprocess",
                    json={"action": "reletter"},
                ) as r6a:
                    assert r6a.status == 200, await r6a.text()

                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/pipeline/postprocess",
                    json={"action": "screentone", "pages": [1], "screentone_lpi": 60, "screentone_contrast": 1.2},
                ) as r6b:
                    assert r6b.status == 200, await r6b.text()
                    st_res = await r6b.json()
                assert "p1_1" in st_res["affected_panels"]
                # Verify pre-screentone artwork was archived so rollback works!
                p1_status = st_res["pipeline_status"]["pages"][0]["panels"][0]
                assert p1_status["versions_count"] >= 2

                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/panels/p1_1/rollback",
                    json={"version": 1},
                ) as rb_r:
                    assert rb_r.status == 200

                # STEP 7A: QA Validate & STEP 7B: Export (PDF + ZIP + render_queue.json)
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/pipeline/export",
                    json={"export_render_queue": True},
                ) as r7b:
                    assert r7b.status == 200, await r7b.text()
                    exp_res = await r7b.json()
                assert exp_res["pdf_url"] is not None
                assert exp_res["desu_zip_url"] is not None
                assert exp_res["render_queue_url"] is not None

                # Verify real PDF magic bytes and ZIP archive!
                async with session.get(f"{base}{exp_res['pdf_url']}") as pdf_r:
                    assert pdf_r.status == 200
                    pdf_bytes = await pdf_r.read()
                assert pdf_bytes.startswith(b"%PDF-")

                async with session.post(f"{base}/api/workbench/projects/{pid}/pipeline/qa/validate", json={}) as r7a:
                    assert r7a.status == 200
                    qa_res = await r7a.json()
                assert qa_res["passed"] is True
                assert qa_res["score"] >= 80
        finally:
            daemon.stop()
            await mock_comfy.stop()

    asyncio.run(_run())


def test_v2_round1_qa_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Covers v2.0 Round 1 QA fixes:
    - QA-V2-R1-03: manga2manga PDF source_path never corrupts source_story + Step 3 plans comic pages cleanly
    - QA-V2-R1-04: Step 4 save_panel_params syncs to manifest.json AND flows edited prompt+seed into Step 5 render
    - QA-V2-R1-07: inspect_novel_source returns full_text (not 400-char excerpt)
    - QA-V2-R1-11: Step 6 screentone re-composes pages/page_XX.png immediately
    - QA-V2-R1-12: Step 7 export preserves active_image_provider=='comfyui' & active_image_model
    """
    from mangaflow_studio_core.upload_service import inspect_novel_source

    async def _run() -> None:
        # 1. QA-V2-R1-07: Multi-chapter novel > 2000 chars returns full_text cleanly
        novel_file = tmp_path / "long_novel.txt"
        ch1 = "第一章 星海启程\n" + ("林晓望着窗外的银河，低声说道：「今天一定要出发。」\n" * 45)
        ch2 = "第二章 暗夜回响\n" + ("陈墨推开教室大门，笑道：「我们找到线索了！」\n" * 45)
        novel_file.write_text(ch1 + "\n" + ch2, encoding="utf-8")
        insp = inspect_novel_source(novel_file)
        assert insp["total_chars"] > 2000
        assert len(insp.get("full_text") or "") == insp["total_chars"]
        assert insp["chapter_count"] >= 2

        # Create a real 2-page comic PDF for QA-V2-R1-03
        comic_pdf = tmp_path / "sample_comic.pdf"
        pg1 = Image.new("RGB", (600, 800), (245, 245, 245))
        pg2 = Image.new("RGB", (600, 800), (235, 240, 248))
        pg1.save(comic_pdf, format="PDF", save_all=True, append_images=[pg2])

        mock_comfy = MockComfyServer(fill_color=(110, 145, 195))
        comfy_url = await mock_comfy.start()
        projects_dir = tmp_path / "v2_r1_projects"
        projects_dir.mkdir(parents=True)
        monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "v2_r1_daemon.json")
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=projects_dir,
            mode="server",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        headers = {"Authorization": f"Bearer {info['token']}"}
        try:
            async with aiohttp.ClientSession(headers=headers) as session:
                # 2. QA-V2-R1-03: manga2manga PDF project -> zero binary garbage in source_story + Step 3 runs comic planner!
                async with session.post(
                    f"{base}/api/workbench/projects",
                    json={
                        "project_id": "m2m_pdf_proj",
                        "title": "PDF漫改测试",
                        "mode": "manga2manga",
                        "source_path": str(comic_pdf),
                        "style_preset": "full_color_anime",
                    },
                ) as cp:
                    assert cp.status == 201, await cp.text()
                    c_cfg = await cp.json()
                assert c_cfg["script"]["source_story"] == "", "Binary PDF bytes leaked into source_story!"
                assert "%PDF-" not in c_cfg["script"]["source_story"]

                async with session.post(
                    f"{base}/api/workbench/projects/m2m_pdf_proj/pipeline/storyboard/plan",
                    json={"pages": 2, "redraw_mode": "colorize", "redraw_layout_mode": "repanel"},
                ) as sp:
                    assert sp.status == 200, await sp.text()
                    sb = await sp.json()
                assert len(sb["pages"]) == 2
                m_m2m = json.loads((projects_dir / "m2m_pdf_proj" / "manifest.json").read_text(encoding="utf-8"))
                assert m_m2m["mode"] == "manga2manga"
                assert len(m_m2m["source_pages"]) == 2
                assert m_m2m["pages"][0]["panels"][0].get("redraw_source_path")

                # Empty manga2manga without comic file must return 400 (never silently run novel planner!)
                async with session.post(
                    f"{base}/api/workbench/projects",
                    json={"project_id": "m2m_empty", "title": "空漫画测试", "mode": "manga2manga"},
                ) as cp_e:
                    assert cp_e.status == 201
                async with session.post(
                    f"{base}/api/workbench/projects/m2m_empty/pipeline/storyboard/plan",
                    json={"pages": 1},
                ) as sp_e:
                    assert sp_e.status == 400

                # 3. QA-V2-R1-04 + QA-V2-R1-11 + QA-V2-R1-12: Step 4 edit -> Step 5 render -> Step 6 screentone preview -> Step 7 export preserves ComfyUI!
                pid = "step4567_reg"
                async with session.post(
                    f"{base}/api/workbench/projects",
                    json={
                        "project_id": pid,
                        "title": "端到端回归测试",
                        "mode": "novel2manga",
                        "source_story": "林晓低声说道：「记住这句台词。」窗外落叶飘过。",
                        "style_preset": "monochrome_seinen",
                        "generation_defaults": {
                            "provider": "comfyui",
                            "architecture": "anima",
                            "model": "oneObsessionBranch_matureAnimaV1.safetensors",
                            "steps": 22,
                        },
                    },
                ) as r_cr:
                    assert r_cr.status == 201

                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/pipeline/storyboard/plan",
                    json={"pages": 1},
                ) as r_sb:
                    assert r_sb.status == 200

                # Step 4 edit prompt & explicit seed on p1_1
                custom_prompt = "UNIQUE_STEP4_PROMPT_TOKEN_XYZ, 1girl, rooftop, starry sky"
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/panels/p1_1/params",
                    json={
                        "prompt_danbooru": custom_prompt,
                        "prompt_natural": custom_prompt,
                        "seed": 88888,
                        "steps": 17,
                    },
                ) as r_sp:
                    assert r_sp.status == 200

                # Verify manifest.json synced immediately (QA-V2-R1-04)
                m_after_s4 = json.loads((projects_dir / pid / "manifest.json").read_text(encoding="utf-8"))
                p1_1_m = m_after_s4["pages"][0]["panels"][0]
                assert p1_1_m["prompt_danbooru"] == custom_prompt
                assert p1_1_m["seed"] == 88888

                # Step 5 batch render p1_1 -> verify MockComfy received EXACT edited prompt, seed=88888, steps=17!
                mock_comfy.submitted_workflows.clear()
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/pipeline/panels/render",
                    json={"scope": "panels", "panel_ids": ["p1_1"]},
                ) as r_rn:
                    assert r_rn.status == 202
                    j_rn = await r_rn.json()
                for _ in range(80):
                    async with session.get(f"{base}/api/workbench/jobs/{j_rn['id']}") as jr:
                        st_rn = await jr.json()
                    if st_rn["status"] in ("done", "failed"):
                        break
                    await asyncio.sleep(0.1)
                assert st_rn["status"] == "done", st_rn
                wf_s5 = mock_comfy.submitted_workflows[-1]
                assert custom_prompt in json.dumps(wf_s5, ensure_ascii=False)
                assert wf_s5["7"]["inputs"]["seed"] == 88888
                assert wf_s5["7"]["inputs"]["steps"] == 17

                # Render remaining panels so page 1 is complete
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/pipeline/panels/render",
                    json={"scope": "pending"},
                ) as r_all:
                    assert r_all.status == 202
                    j_all = await r_all.json()
                for _ in range(80):
                    async with session.get(f"{base}/api/workbench/jobs/{j_all['id']}") as jr:
                        st_all = await jr.json()
                    if st_all["status"] in ("done", "failed"):
                        break
                    await asyncio.sleep(0.1)
                assert st_all["status"] == "done", st_all

                # Step 6 screentone -> verify pages/page_01.png re-composed immediately (QA-V2-R1-11)
                page1_png = projects_dir / pid / "pages" / "page_01.png"
                before_bytes = page1_png.read_bytes() if page1_png.is_file() else b""
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/pipeline/postprocess",
                    json={"action": "screentone", "pages": [1], "screentone_lpi": 55, "screentone_contrast": 1.3},
                ) as r_sc:
                    assert r_sc.status == 200
                    sc_res = await r_sc.json()
                assert page1_png.is_file()
                assert page1_png.read_bytes() != before_bytes
                assert "?t=" in sc_res["pipeline_status"]["pages"][0]["composed_url"]

                # Step 7 export -> verify active_image_provider remains "comfyui" (QA-V2-R1-12)!
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/pipeline/export",
                    json={"export_render_queue": True},
                ) as r_ex:
                    assert r_ex.status == 200
                    ex_res = await r_ex.json()
                assert ex_res["pdf_url"] is not None
                m_final = json.loads((projects_dir / pid / "manifest.json").read_text(encoding="utf-8"))
                assert m_final["metadata"]["active_image_provider"] == "comfyui"
                assert m_final["metadata"]["active_image_model"] == "oneObsessionBranch_matureAnimaV1.safetensors"
                assert ex_res["pipeline_status"]["generation_defaults"]["provider"] == "comfyui"
        finally:
            daemon.stop()
            await mock_comfy.stop()

    asyncio.run(_run())


def test_v2_round2_qa_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Covers v2.0 Round 2 QA fixes:
    - QA-V2-R1-04 (MOSS-Image): Step 4 custom prompt_natural + seed flows verbatim into Step 5 batch/page render
      for BOTH plain MOSS (CLIPTextEncode) and CharRef MOSS (TextEncodeMOSSImageEdit)!
    - QA-V2-R2-02: Step 3 manga2manga redraw_mode='artist_style' persists RedrawMode.ARTIST_STYLE cleanly!
    """
    class NativeMossMockComfyServer(MockComfyServer):
        async def _object_info(self, req: web.Request) -> web.Response:
            node = req.match_info["node"]
            if node in (
                "ModelSamplingAuraFlow",
                "SkipLayerGuidanceDiTSimple",
                "TextEncodeMOSSImageEdit",
                "FluxKontextImageScale",
            ):
                return web.json_response({node: {"input": {"required": {}}}})
            return await super()._object_info(req)

    async def _run() -> None:
        mock_comfy = NativeMossMockComfyServer(fill_color=(115, 135, 175))
        comfy_url = await mock_comfy.start()
        projects_dir = tmp_path / "v2_r2_projects"
        projects_dir.mkdir(parents=True)
        monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "v2_r2_daemon.json")
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=projects_dir,
            mode="server",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        headers = {"Authorization": f"Bearer {info['token']}"}
        try:
            async with aiohttp.ClientSession(headers=headers) as session:
                # 1. QA-V2-R1-04 on moss_image (with character reference -> TextEncodeMOSSImageEdit node "4")
                pid = "moss_step4_custom"
                async with session.post(
                    f"{base}/api/workbench/projects",
                    json={
                        "project_id": pid,
                        "title": "MOSS提示词定制回归",
                        "mode": "novel2manga",
                        "source_story": "爱尔莎抬头望向霓虹雨夜，轻声道：「我们开始吧。」",
                        "style_preset": "monochrome_seinen",
                        "characters": [
                            {
                                "id": "char_elsa",
                                "name": "爱尔莎",
                                "gender_tag": "1girl",
                                "slots": {"head": "silver bob hair", "upper": "dark coat"},
                            }
                        ],
                        "generation_defaults": {
                            "provider": "comfyui",
                            "architecture": "moss_image",
                            "model": "moss_image_sft_int8_convrot.safetensors",
                            "steps": 30,
                            "cfg": 3.0,
                        },
                    },
                ) as cr:
                    assert cr.status == 201, await cr.text()

                # Upload character ref so native TextEncodeMOSSImageEdit is exercised!
                ref_form = aiohttp.FormData()
                ref_form.add_field("file", _make_png_bytes((200, 200, 200), (512, 512)), filename="elsa.png", content_type="image/png")
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/characters/char_elsa/reference",
                    data=ref_form,
                ) as rr:
                    assert rr.status == 200, await rr.text()

                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/pipeline/storyboard/plan",
                    json={"pages": 1},
                ) as sb:
                    assert sb.status == 200, await sb.text()

                # Edit Step 4 custom prompt_natural + explicit seed on p1_1
                custom_moss_prompt = "CUSTOM_MOSS_STEP4_PROMPT_999, dramatic rain neon rooftop, silver hair girl"
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/panels/p1_1/params",
                    json={
                        "prompt_natural": custom_moss_prompt,
                        "seed": 55555,
                    },
                ) as sp:
                    assert sp.status == 200, await sp.text()

                # Run Step 5 batch/page render (scope="pages", pages=[1])
                mock_comfy.submitted_workflows.clear()
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/pipeline/panels/render",
                    json={"scope": "pages", "pages": [1]},
                ) as rn:
                    assert rn.status == 202, await rn.text()
                    job = await rn.json()
                for _ in range(80):
                    async with session.get(f"{base}/api/workbench/jobs/{job['id']}") as jr:
                        st = await jr.json()
                    if st["status"] in ("done", "failed"):
                        break
                    await asyncio.sleep(0.1)
                assert st["status"] == "done", st
                assert len(mock_comfy.submitted_workflows) >= 1
                wf_p1_1 = mock_comfy.submitted_workflows[0]
                node4_inputs = wf_p1_1["4"]["inputs"]
                sent_prompt = str(node4_inputs.get("prompt") or node4_inputs.get("text") or "")
                assert custom_moss_prompt in sent_prompt, f"MOSS Step 5 ignored Step 4 prompt_natural! node4={node4_inputs}"
                assert wf_p1_1["7"]["inputs"]["seed"] == 55555

                # 2. QA-V2-R2-02: Step 3 manga2manga redraw_mode="artist_style" persists RedrawMode.ARTIST_STYLE cleanly!
                comic_img = tmp_path / "comic_page_01.png"
                comic_img.write_bytes(_make_png_bytes((230, 230, 235), (600, 800)))
                async with session.post(
                    f"{base}/api/workbench/projects",
                    json={
                        "project_id": "m2m_artist_style_proj",
                        "title": "跨画风转绘回归",
                        "mode": "manga2manga",
                        "source_path": str(comic_img),
                        "style_preset": "full_color_anime",
                    },
                ) as c2:
                    assert c2.status == 201, await c2.text()
                async with session.post(
                    f"{base}/api/workbench/projects/m2m_artist_style_proj/pipeline/storyboard/plan",
                    json={"pages": 1, "redraw_mode": "artist_style", "redraw_layout_mode": "preserve"},
                ) as sb2:
                    assert sb2.status == 200, await sb2.text()
                m_as = json.loads(
                    (projects_dir / "m2m_artist_style_proj" / "manifest.json").read_text(encoding="utf-8")
                )
                assert m_as["pages"][0]["panels"][0]["redraw_mode"] == "artist_style"
        finally:
            daemon.stop()
            await mock_comfy.stop()

    asyncio.run(_run())


def test_v3_blackbox_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Covers MangaFlowStudio v3.0 real-user black-box fixes:
    - BB-UX-R1-05 + BB-QA-R1-05: Offline ComfyUI returns clean HTTP 503 Chinese message (not 500!)
    - BB-UX-R1-07 + BB-QA-R1-12: Offline novel extractor extracts real names (爱尔莎/老张/小王), zero garbage (他摇/沙发上),
      genre-appropriate locations, sentence-boundary slicing (zero leading commas/periods), clean balanced speech quotes
    - BB-UX-R1-09 + BB-QA-R1-07: Step 7 QA reports passed=False with error blocker when panels are unrendered + Chinese report
    - BB-UX-R1-08 + BB-QA-R1-06 + BB-UX-R1-15: Vertical CJK presentation forms + kinsoku, directional tail_dir,
      atomic image writes & Step 6 screentone -> Step 7 PDF export concurrency safety!
    """
    from mangaflow_studio_core.lettering_export import (
        ELLIPSIS_TOKEN,
        _draw_bubble_on_image,
        _draw_vertical_corner_bracket,
        layout_vertical_columns,
        normalize_bubble_text,
        sanitize_bubble_text,
        solve_panel_bubble_layout,
    )
    from mangaflow_studio_core.pipeline_steps import _is_hard_validator_blocker, _localize_validator_issue
    from mangaflow_studio_core.offline_planner import (
        _extract_character_names,
        build_offline_novel_manifest,
        infer_locations_from_story,
    )

    # 1. Vertical CJK kinsoku + text sanitizer + full-width CJK punct + pixel-level ellipsis, corner brackets & 2-pass tail verification
    assert normalize_bubble_text(",,,...梦的起点…") == "……梦的起点……"
    assert sanitize_bubble_text("修不好的。” 这就是维修铺的老店主说的。", kind="speech") == "修不好的。"
    assert sanitize_bubble_text("·那个家伙....", kind="speech") == "那个家伙……"
    assert sanitize_bubble_text("…… .那个家伙", kind="speech") == "……那个家伙"
    # BB-QA-R3-03: Full-width CJK punctuation normalization while preserving ASCII codes/hyphens!
    assert sanitize_bubble_text("做吗?", kind="speech") == "做吗？"
    assert sanitize_bubble_text("型号PR3-7150坏了吗!", kind="speech") == "型号PR3-7150坏了吗！"
    assert sanitize_bubble_text("等等,真的吗;时间12:30", kind="speech") == "等等，真的吗；时间12:30"
    assert sanitize_bubble_text("BOOM!", kind="sfx") == "BOOM!"
    cols = layout_vertical_columns("「梦的起点……你听到了吗！」", max_chars_per_col=6)
    flat_tokens = [tok for col in cols for tok in col]
    assert "「" in flat_tokens and "」" in flat_tokens and flat_tokens.count(ELLIPSIS_TOKEN) == 2
    for col in cols:
        assert col[0] not in ("。", "！", "？", "，", "」", "﹂"), f"Kinsoku violation: column starts with {col[0]!r}"

    # 1a. BB-QA-R3-02 Pixel proof: Vector vertical corner brackets 「 (┐) and 」 (└) have bold >= 2px arms on BOTH edges!
    from PIL import ImageDraw as _IDraw

    op_img = Image.new("RGB", (120, 120), (255, 255, 255))
    _draw_vertical_corner_bracket(_IDraw.Draw(op_img), "「", 60.0, 60.0, 32, "#111111")
    # Measure horizontal top-cap thickness at x=60 and vertical right-hook thickness at y=66
    op_top_thickness = sum(1 for y in range(45, 75) if sum(op_img.getpixel((60, y))) < 300)
    op_right_thickness = sum(1 for x in range(55, 80) if sum(op_img.getpixel((x, 66))) < 300)
    op_left_hook = sum(1 for x in range(40, 56) if sum(op_img.getpixel((x, 66))) < 300)
    assert op_top_thickness >= 2, f"Opening 「 top horizontal cap too thin: {op_top_thickness}px"
    assert op_right_thickness >= 2, f"Opening 「 right vertical hook too thin: {op_right_thickness}px"
    assert op_left_hook == 0, f"Opening 「 should NOT have a left vertical arm ({op_left_hook} dark px)"

    cl_img = Image.new("RGB", (120, 120), (255, 255, 255))
    _draw_vertical_corner_bracket(_IDraw.Draw(cl_img), "」", 60.0, 60.0, 32, "#111111")
    cl_bot_thickness = sum(1 for y in range(45, 75) if sum(cl_img.getpixel((60, y))) < 300)
    cl_left_thickness = sum(1 for x in range(40, 62) if sum(cl_img.getpixel((x, 54))) < 300)
    cl_right_hook = sum(1 for x in range(62, 80) if sum(cl_img.getpixel((x, 54))) < 300)
    assert cl_bot_thickness >= 2, f"Closing 」 bottom horizontal cap too thin: {cl_bot_thickness}px"
    assert cl_left_thickness >= 2, f"Closing 」 left vertical hook too thin: {cl_left_thickness}px"
    assert cl_right_hook == 0, f"Closing 」 should NOT have a right vertical arm ({cl_right_hook} dark px)"

    # Double brackets 『 (╗) and 』 (╚) also draw bold crisp strokes
    dbl_op = Image.new("RGB", (120, 120), (255, 255, 255))
    _draw_vertical_corner_bracket(_IDraw.Draw(dbl_op), "『", 60.0, 60.0, 32, "#111111")
    dbl_cl = Image.new("RGB", (120, 120), (255, 255, 255))
    _draw_vertical_corner_bracket(_IDraw.Draw(dbl_cl), "』", 60.0, 60.0, 32, "#111111")
    assert sum(1 for y in range(45, 75) if sum(dbl_op.getpixel((60, y))) < 300) >= 4
    assert sum(1 for y in range(45, 75) if sum(dbl_cl.getpixel((60, y))) < 300) >= 4

    # 1b. BB-QA-R2-02 Pixel proof: Vertical ellipsis draws real dark ink dots (never invisible blank whitespace!)
    ell_img = Image.new("RGB", (400, 400), (255, 255, 255))
    _draw_bubble_on_image(
        ell_img,
        {
            "kind": "speech",
            "text": "……",
            "orientation": "vertical",
            "x": 200,
            "y": 200,
            "font_size": 30,
            "tail_dir": "none",
        },
        [20, 20, 360, 360],
    )
    dark_in_center = sum(
        1
        for y in range(160, 240)
        for x in range(180, 220)
        if sum(ell_img.getpixel((x, y))) < 300
    )
    assert dark_in_center >= 18, f"BB-QA-R2-02 regression: Vertical ellipsis rendered invisible ({dark_in_center} dark px)!"

    # 1c. BB-QA-R2-02 Pixel proof: 2-pass speech tail NEVER slices dark stroke pixels into interior text zone!
    tail_img = Image.new("RGB", (500, 500), (255, 255, 255))
    from mangaflow_studio_core.lettering_export import _draw_seamless_speech_bubble

    _draw_seamless_speech_bubble(
        _IDraw.Draw(tail_img),
        cx=250,
        cy=230,
        rx=90,
        ry=110,
        tail_dir="bl",
        fill="#ffffff",
        stroke="#111111",
        stroke_w=3,
        panel_rect=[20, 20, 460, 460],
        img_w=500,
        img_h=500,
    )
    # Check interior ellipse (0.68 radius safe text box) has ZERO dark pixels!
    interior_dark = 0
    for y in range(160, 300):
        for x in range(195, 305):
            if ((x - 250) / 60.0) ** 2 + ((y - 230) / 74.0) ** 2 <= 1.0:
                if sum(tail_img.getpixel((x, y))) < 600:
                    interior_dark += 1
    assert interior_dark == 0, f"BB-QA-R2-02 regression: Speech tail border sliced into interior text zone ({interior_dark} dark px)!"

    # 1d. BB-QA-R2-02 + BB-QA-R3-03 Geometry & RTL Reading-Order proof:
    # 4 colliding bubbles solved in RTL mode -> 0 overlaps, 0 panel overflows, AND 0 BUBBLE_READING_ORDER_INVERTED errors/warnings!
    panel_box = [44.0, 44.0, 560.0, 740.0]
    colliding = [
        {"id": "b1", "panel_id": "p1_1", "kind": "speech", "text": "黑盒终验中文竖排测试!", "orientation": "vertical", "x": 320.0, "y": 260.0, "font_size": 28, "reading_order": 1},
        {"id": "b2", "panel_id": "p1_1", "kind": "speech", "text": "新台词……绝不重叠!", "orientation": "vertical", "x": 320.0, "y": 260.0, "font_size": 28, "reading_order": 2},
        {"id": "b3", "panel_id": "p1_1", "kind": "speech", "text": "型号PR3-7150还能修吗?", "orientation": "vertical", "x": 320.0, "y": 260.0, "font_size": 26, "reading_order": 3},
        {"id": "b4", "panel_id": "p1_1", "kind": "narration", "text": "旁白框也必须严丝合缝留在格内。", "orientation": "vertical", "x": 320.0, "y": 260.0, "font_size": 24, "reading_order": 4},
    ]
    solved = solve_panel_bubble_layout(colliding, panel_box, 1240.0, 1754.0, reading_direction="rtl", gap=12.0)
    assert len(solved) == 4
    # Strict RTL monotonicity: x(order 1) >= x(order 2) >= ... >= x(order N) ALWAYS holds!
    solved_xs = [float(sb["pos"][0]) for sb in sorted(solved, key=lambda s: int(s["reading_order"]))]
    assert solved_xs == sorted(solved_xs, reverse=True), f"RTL reading order not monotonic: {solved_xs}"
    for sb in solved:
        assert sb["x"] - sb["width"] / 2 >= panel_box[0] - 1.0
        assert sb["x"] + sb["width"] / 2 <= panel_box[0] + panel_box[2] + 1.0
        assert sb["y"] - sb["height"] / 2 >= panel_box[1] - 1.0
        assert sb["y"] + sb["height"] / 2 <= panel_box[1] + panel_box[3] + 1.0
    for i in range(len(solved)):
        for j in range(i + 1, len(solved)):
            a, b = solved[i], solved[j]
            ov_x = abs(a["x"] - b["x"]) < (a["width"] + b["width"]) / 2.0
            ov_y = abs(a["y"] - b["y"]) < (a["height"] + b["height"]) / 2.0
            assert not (ov_x and ov_y), f"BB-QA-R2-02 regression: Bubbles still overlap after solver: {a} vs {b}"

    # Validate solved RTL bubble order directly against mangaflow.core.validator.validate_manifest!
    from mangaflow.core.models import BubbleKind as _BK, PageSpec as _PgS, PanelRole as _PR, PanelSpec as _PnS, ProjectManifest as _PM, TextOverlay as _TO
    from mangaflow.core.styles import build_style_spec as _build_style
    from mangaflow.core.validator import validate_manifest as _val_mf

    rtl_test_mf = _PM(
        project_id="rtl_order_check",
        title="RTL顺序校验",
        mode="novel2manga",
        language="zh",
        style=_build_style("monochrome_seinen"),
        pages=[
            _PgS(
                page=1,
                template_id="single",
                panels=[
                    _PnS(
                        id="p1_1",
                        page=1,
                        index_in_page=1,
                        role=_PR.MEDIUM,
                        rect=(44, 44, 560, 740),
                        polygon=[(44.0, 44.0), (604.0, 44.0), (604.0, 784.0), (44.0, 784.0)],
                        texts=[
                            _TO(
                                kind=_BK(sb["kind"]),
                                text=sb["text"],
                                pos=(float(sb["pos"][0]), float(sb["pos"][1])),
                                reading_order=int(sb["reading_order"]),
                            )
                            for sb in solved
                        ],
                    )
                ],
            )
        ],
    )
    rtl_report = _val_mf(rtl_test_mf)
    rtl_order_issues = [
        iss for iss in (rtl_report.errors + rtl_report.warnings) if iss.code == "BUBBLE_READING_ORDER_INVERTED"
    ]
    assert len(rtl_order_issues) == 0, f"BB-QA-R3-03 regression: RTL order inverted after solver: {rtl_order_issues}"
    cjk_hw_issues = [iss for iss in rtl_report.warnings if iss.code == "CJK_HALFWIDTH_PUNCT"]
    assert len(cjk_hw_issues) == 0, f"BB-QA-R3-03 regression: half-width punct survived sanitize: {cjk_hw_issues}"

    # Verify distinct localized Chinese QA titles (zero duplicate vague "嵌字排版建议"!) & blocker gating
    t_ord, _ = _localize_validator_issue("BUBBLE_READING_ORDER_INVERTED", "p1_1", "")
    t_many, _ = _localize_validator_issue("TOO_MANY_BUBBLES", "p1_1", "")
    t_hw, _ = _localize_validator_issue("CJK_HALFWIDTH_PUNCT", "p1_1", "")
    assert len({t_ord, t_many, t_hw}) == 3
    assert "嵌字排版建议" not in {t_ord, t_many, t_hw}
    assert not _is_hard_validator_blocker("BUBBLE_READING_ORDER_INVERTED")
    assert not _is_hard_validator_blocker("TOO_MANY_BUBBLES")
    assert not _is_hard_validator_blocker("CJK_HALFWIDTH_PUNCT")
    assert _is_hard_validator_blocker("NO_PAGES")
    assert _is_hard_validator_blocker("EMPTY_PAGES")
    assert _is_hard_validator_blocker("MISSING_PANEL_IMAGE")
    assert _is_hard_validator_blocker("PANEL_RECT_INVALID")

    # 2. Offline character & location extraction + sentence-boundary slicing on sci-fi prose + real novel check (BB-UX-R1-07 + BB-QA-R2-03)
    sample_story = (
        "他摇了摇头，靠在沙发上盯着桌上发热的电路板。邻居的大姐说道：「这东西没用了。」爱尔莎坐在旁边的地毯上，轻声说道：「求求你不要扔掉我...」\n\n"
        "”坐在一旁的少女回答。“第二天在办公室水房，老张炫耀着新款女仆机器人，小王笑着说道：「这台芯片升级过吧！」\n\n"
        "回到公寓客厅里，爱尔莎因倒开水短路倒在了地上，低声问道：「主人，我的程序出故障了吗？」"
    )
    names = _extract_character_names(sample_story)
    assert "爱尔莎" in names, f"Failed to extract 爱尔莎: {names}"
    for garbage in ("他摇", "在沙发", "沙发上", "坐在一旁", "少女", "机器人", "的大姐"):
        assert garbage not in names, f"Garbage name leaked into extractor: {names}"
    assert all(not n.startswith(("的", "地", "得")) for n in names), f"Possessive fragment leaked: {names}"

    from mangaflow_studio_core import WORKSPACE_ROOT

    real_novel = WORKSPACE_ROOT / "她的爱已经烧录进了电路板.txt"
    if real_novel.is_file():
        real_names = _extract_character_names(real_novel.read_text(encoding="utf-8", errors="replace"))
        assert all(not n.startswith(("的", "地", "得")) for n in real_names), f"BB-QA-R2-03 regression on real novel: {real_names}"
        assert "的大姐" not in real_names
    locs = infer_locations_from_story(sample_story, "她的爱已经烧录进了电路板", True)
    loc_names = [l["name"] for l in locs]
    assert any(k in loc_names for k in ("实验工作室", "现代办公区", "公寓客厅")), f"Unexpected locations: {loc_names}"
    assert "教室" not in loc_names

    plan_dir = tmp_path / "offline_plan_check"
    mf_plan = build_offline_novel_manifest(
        project_id="circuit_plan",
        title="她的爱已经烧录进了电路板",
        story_text=sample_story,
        style_preset="monochrome_seinen",
        pages_count=2,
        work_dir=plan_dir,
    )
    for pg in mf_plan.pages:
        for pnl in pg.panels:
            assert not pnl.beat_summary.startswith((",", ".", "，", "。", "”")), f"Bad leading punct in beat: {pnl.beat_summary}"
            for tx in pnl.texts:
                assert not tx.text.startswith((",", ".", "，", "。", "”")), f"Bad leading punct in bubble: {tx.text}"
                if tx.kind.value == "speech":
                    assert "坐在一旁的少女回答" not in tx.text, f"Narrator tag leaked into speech bubble: {tx.text}"

    async def _run() -> None:
        # 3. Offline ComfyUI returns clean HTTP 503 with Chinese message (BB-UX-R1-05 + BB-QA-R1-05)
        offline_dir = tmp_path / "offline_comfy_projects"
        offline_dir.mkdir(parents=True)
        monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "offline_daemon.json")
        # Bind & immediately close a socket to guarantee a dead loopback port
        import socket as _sock
        with _sock.socket() as _s:
            _s.bind(("127.0.0.1", 0))
            dead_port = _s.getsockname()[1]

        off_daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=f"http://127.0.0.1:{dead_port}",
            projects_dir=offline_dir,
            mode="server",
            register_discovery=False,
        )
        off_info = off_daemon.start()
        off_base = off_info["url"]
        off_headers = {"Authorization": f"Bearer {off_info['token']}"}
        try:
            async with aiohttp.ClientSession(headers=off_headers) as session:
                src_b64 = "data:image/png;base64," + base64.b64encode(_make_png_bytes((120, 120, 120), (128, 128))).decode("ascii")
                msk_b64 = "data:image/png;base64," + base64.b64encode(_make_png_bytes((255, 255, 255), (128, 128))).decode("ascii")
                async with session.post(
                    f"{off_base}/api/workbench/inpaint/run",
                    json={
                        "target_kind": "standalone",
                        "target_id": "offline_test",
                        "provider": "comfyui",
                        "architecture": "anima",
                        "edit_instruction": "微笑",
                        "source_image_data_url": src_b64,
                        "mask_image_data_url": msk_b64,
                    },
                ) as resp503:
                    assert resp503.status == 503, f"Expected HTTP 503 for offline ComfyUI, got {resp503.status}: {await resp503.text()}"
                    body503 = await resp503.json()
                assert body503.get("code") == "COMFYUI_OFFLINE"
                assert "ComfyUI 本地服务未连接" in body503.get("error", "")
        finally:
            off_daemon.stop()

        # 4. Step 7 QA honest blocker gating + Concurrent Step 6 screentone & Step 7 PDF export (BB-UX-R1-08/09 + BB-QA-R1-06/07)
        mock_comfy = MockComfyServer(fill_color=(140, 150, 165))
        comfy_url = await mock_comfy.start()
        projects_dir = tmp_path / "v3_projects"
        projects_dir.mkdir(parents=True)
        monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "v3_daemon.json")
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=projects_dir,
            mode="server",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        headers = {"Authorization": f"Bearer {info['token']}"}
        try:
            async with aiohttp.ClientSession(headers=headers) as session:
                pid = "v3_qa_export_proj"
                async with session.post(
                    f"{base}/api/workbench/projects",
                    json={
                        "project_id": pid,
                        "title": "电路板质检测试",
                        "mode": "novel2manga",
                        "source_story": sample_story,
                        "style_preset": "monochrome_seinen",
                    },
                ) as r_cr:
                    assert r_cr.status == 201

                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/pipeline/storyboard/plan",
                    json={"pages": 1},
                ) as r_sb:
                    assert r_sb.status == 200

                # Before rendering ANY panels: QA MUST fail with error blocker & Step 7 MUST NOT be 'done'!
                async with session.post(f"{base}/api/workbench/projects/{pid}/pipeline/qa/validate", json={}) as r_qa0:
                    assert r_qa0.status == 200
                    qa0 = await r_qa0.json()
                assert qa0["passed"] is False, f"Unrendered project wrongly passed QA: {qa0}"
                assert qa0["errors_count"] >= 1
                assert qa0.get("missing_panels_count", 0) >= 1
                assert "未通过" in qa0["summary"]
                # Verify zero raw bracketed English codes leaked into localized QA report
                qa_dump = json.dumps(qa0["checks"], ensure_ascii=False)
                assert "[CJK_SINGLE_ELLIPSIS]" not in qa_dump

                async with session.get(f"{base}/api/workbench/projects/{pid}/pipeline/status") as r_st0:
                    st0 = await r_st0.json()
                step7_0 = next(s for s in st0["steps"] if s["id"] == "qa_export")
                assert step7_0["status"] != "done"

                # Now render all panels, set directional tail_dir='bl' on bubble 1, then fire concurrent Step 6 + Step 7!
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/pipeline/panels/render",
                    json={"scope": "pending"},
                ) as r_rn:
                    assert r_rn.status == 202
                    job = await r_rn.json()
                for _ in range(80):
                    async with session.get(f"{base}/api/workbench/jobs/{job['id']}") as jr:
                        jst = await jr.json()
                    if jst["status"] in ("done", "failed"):
                        break
                    await asyncio.sleep(0.1)
                assert jst["status"] == "done", jst

                # Verify Canvas/PDF tail_dir parity on speech bubbles hydrated from manifest (v3.2 Item 4)
                async with session.get(f"{base}/api/workbench/projects/{pid}/pages/1/scene") as r_sc:
                    sc_data = await r_sc.json()
                bubbles = sc_data["scene"]["bubbles"]
                speech_bubbles = [b for b in bubbles if b.get("kind") == "speech" and b.get("tail_target")]
                if speech_bubbles:
                    assert speech_bubbles[0].get("tail_dir") in ("bl", "br", "tl", "tr"), f"Missing auto tail_dir on Canvas speech bubble: {speech_bubbles[0]}"
                if bubbles:
                    p1_rect = sc_data["scene"]["panels"][0]["rect"]
                    bubbles[0]["tail_dir"] = "bl"
                    bubbles[0]["text"] = "「梦的起点……你听到了吗?」"
                    # Intentionally append inverted-order RTL bubbles (left x=0.16 before center x=0.50 + half-width ?)
                    # and verify save_page_scene normalizes BOTH strict RTL reading_order AND full-width CJK punctuation!
                    p1_id = sc_data["scene"]["panels"][0]["id"]
                    bubbles.extend([
                        {
                            "id": "b_inv_left",
                            "panel_id": p1_id,
                            "kind": "speech",
                            "text": "还能做吗?",
                            "x": p1_rect[0] + p1_rect[2] * 0.16,
                            "y": p1_rect[1] + p1_rect[3] * 0.24,
                            "width": 120,
                            "height": 140,
                            "font_size": 24,
                            "orientation": "vertical",
                            "reading_order": 2,
                        },
                        {
                            "id": "b_inv_mid",
                            "panel_id": p1_id,
                            "kind": "speech",
                            "text": "型号PR3-7150别怕!",
                            "x": p1_rect[0] + p1_rect[2] * 0.50,
                            "y": p1_rect[1] + p1_rect[3] * 0.26,
                            "width": 120,
                            "height": 140,
                            "font_size": 24,
                            "orientation": "vertical",
                            "reading_order": 3,
                        },
                    ])
                    async with session.put(
                        f"{base}/api/workbench/projects/{pid}/pages/1/scene",
                        json={"bubbles": bubbles},
                    ) as r_put:
                        assert r_put.status == 200

                    # Verify manifest.json received strict RTL order AND sanitized full-width CJK punct!
                    m_saved = json.loads((projects_dir / pid / "manifest.json").read_text(encoding="utf-8"))
                    p1_texts = m_saved["pages"][0]["panels"][0]["texts"]
                    xs_saved = [float(t["pos"][0]) for t in sorted(p1_texts, key=lambda x: int(x["reading_order"]))]
                    assert xs_saved == sorted(xs_saved, reverse=True), f"save_page_scene failed RTL order sync: {p1_texts}"
                    joined_texts = " ".join(str(t["text"]) for t in p1_texts)
                    assert "还能做吗？" in joined_texts
                    assert "型号PR3-7150别怕！" in joined_texts
                    assert "?" not in joined_texts and "!" not in joined_texts

                # Verify Step 7 QA passes cleanly on a fully rendered project (BB-QA-R3-03)
                async with session.post(f"{base}/api/workbench/projects/{pid}/pipeline/qa/validate", json={}) as r_qa1:
                    assert r_qa1.status == 200
                    qa1 = await r_qa1.json()
                assert qa1["passed"] is True, f"Fully rendered project unexpectedly failed Step 7 QA: {qa1}"
                assert qa1["errors_count"] == 0
                assert all("BUBBLE_READING_ORDER_INVERTED" not in c["id"] for c in qa1["checks"])
                assert all("CJK_HALFWIDTH_PUNCT" not in c["id"] for c in qa1["checks"])

                # Concurrent Step 6 screentone + Step 7 export MUST serialize cleanly via per-project IO lock (zero truncated PNG crash!)
                async def _do_postprocess() -> int:
                    async with session.post(
                        f"{base}/api/workbench/projects/{pid}/pipeline/postprocess",
                        json={"action": "screentone", "pages": [1]},
                    ) as r:
                        return r.status

                async def _do_export() -> dict[str, Any]:
                    async with session.post(
                        f"{base}/api/workbench/projects/{pid}/pipeline/export",
                        json={"export_render_queue": True},
                    ) as r:
                        assert r.status == 200, await r.text()
                        return await r.json()

                s6_code, exp_res = await asyncio.gather(_do_postprocess(), _do_export())
                assert s6_code == 200
                assert exp_res["pdf_url"] is not None
                # Verify composed PNG & exported PDF are intact and valid
                p1_png = projects_dir / pid / "pages" / "page_01.png"
                assert p1_png.is_file()
                with Image.open(p1_png) as im_check:
                    im_check.load()
                    assert im_check.width >= 1000
                async with session.get(f"{base}{exp_res['pdf_url']}") as pr:
                    assert pr.status == 200
                    pdf_bytes = await pr.read()
                assert pdf_bytes.startswith(b"%PDF-")
        finally:
            daemon.stop()
            await mock_comfy.stop()

    asyncio.run(_run())


# ============================================================================
# 10. LoRA Hub: Recommendations, Masked Config, Atomic Download, Civitai Auth & Security
# ============================================================================

def _make_valid_safetensors_bytes(payload_size: int = 256) -> bytes:
    header = json.dumps(
        {"__metadata__": {"format": "pt", "source": "mangaflow_test"}, "lora.weight": {"dtype": "F16", "shape": [4, 4], "data_offsets": [0, 32]}},
        separators=(",", ":"),
    ).encode("utf-8")
    return len(header).to_bytes(8, "little", signed=False) + header + (b"\x00" * max(32, payload_size))


def test_lora_hub_recommend_config_atomic_download_civitai_auth_and_security(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end verification of LoRA Hub catalog scoring, masked prefs, Civitai auth injection,
    multi-version baseModel selection, atomic .safetensors download, HTML rejection, and path traversal blocks.
    """
    from mangaflow_studio_core import lora_hub

    # Strictly isolate user prefs, preview cache & daemon file inside tmp_path (NEVER touch real ~/.mangaflow!)
    isolated_prefs = tmp_path / "isolated_prefs" / "studio_prefs.json"
    monkeypatch.setattr(lora_hub, "STUDIO_PREFS_FILE", isolated_prefs)
    monkeypatch.setattr(lora_hub, "PREVIEW_CACHE_DIR", tmp_path / "isolated_preview_cache")
    monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "lora_daemon.json")
    monkeypatch.delenv("CIVITAI_API_KEY", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)
    monkeypatch.delenv("COMFYUI_LORAS_DIR", raising=False)

    # Unit-test Civitai multi-version baseModel selector
    multi_versions = [
        {"id": 101, "baseModel": "Illustrious", "files": [{"name": "style_il.safetensors", "sizeKB": 120000, "primary": True}]},
        {"id": 102, "baseModel": "MOSS Image", "files": [{"name": "style_moss.safetensors", "sizeKB": 135000, "primary": True}]},
        {"id": 103, "baseModel": "Anima", "files": [{"name": "style_anima.safetensors", "sizeKB": 140000, "primary": True}]},
    ]
    v_moss, f_moss = lora_hub._pick_civitai_version_and_file(multi_versions, "moss_image")
    assert v_moss is not None and v_moss["id"] == 102 and f_moss is not None and f_moss["name"] == "style_moss.safetensors"
    v_anima, f_anima = lora_hub._pick_civitai_version_and_file(multi_versions, "anima")
    assert v_anima is not None and v_anima["id"] == 103 and f_anima is not None and f_anima["name"] == "style_anima.safetensors"

    # Pre-seed one installed MOSS curated LoRA inside temp loras_dir
    loras_dir = tmp_path / "comfy_models_loras"
    preinstalled = loras_dir / "MOSS" / "Style" / "MOSS-Image-Anime-LoRA-ComfyUI.safetensors"
    preinstalled.parent.mkdir(parents=True, exist_ok=True)
    preinstalled.write_bytes(_make_valid_safetensors_bytes(512))

    secret_civitai_key = "721d_super_secret_civitai_key_da6fc"
    secret_hf_token = "hf_secret_unit_test_token_98765"

    async def _run() -> None:
        captured_civitai_reqs: list[dict[str, Any]] = []

        async def _serve_valid(_req: web.Request) -> web.Response:
            return web.Response(body=_make_valid_safetensors_bytes(4096), content_type="application/octet-stream")

        async def _serve_civitai_gated(req: web.Request) -> web.Response:
            auth_hdr = req.headers.get("Authorization", "")
            tok_q = req.query.get("token", "")
            captured_civitai_reqs.append({"auth": auth_hdr, "token": tok_q})
            if auth_hdr != f"Bearer {secret_civitai_key}" or tok_q != secret_civitai_key:
                return web.Response(status=401, text="Unauthorized")
            return web.Response(body=_make_valid_safetensors_bytes(2048), content_type="application/octet-stream")

        async def _serve_bad_html(_req: web.Request) -> web.Response:
            return web.Response(
                status=200,
                text="<!DOCTYPE html><html><body>Login Required</body></html>",
                content_type="text/html",
            )

        remote_app = web.Application()
        remote_app.router.add_get("/valid.safetensors", _serve_valid)
        remote_app.router.add_get("/civitai/api/download/models/999", _serve_civitai_gated)
        remote_app.router.add_get("/bad_html.safetensors", _serve_bad_html)
        remote_runner = web.AppRunner(remote_app, access_log=None)
        await remote_runner.setup()
        remote_site = web.TCPSite(remote_runner, host="127.0.0.1", port=0)
        await remote_site.start()
        remote_port = remote_site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        remote_base = f"http://127.0.0.1:{remote_port}"

        projects_dir = tmp_path / "lora_projects"
        projects_dir.mkdir(parents=True, exist_ok=True)
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url="http://127.0.0.1:8088",
            projects_dir=projects_dir,
            mode="server",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        headers = {"Authorization": f"Bearer {info['token']}"}

        try:
            async with aiohttp.ClientSession(headers=headers) as session:
                # 1. Configure loras_dir + Civitai API Key + HF Token -> masked in response, NEVER leaks raw key!
                async with session.post(
                    f"{base}/api/workbench/loras/config",
                    json={
                        "loras_dir": str(loras_dir),
                        "civitai_api_key": secret_civitai_key,
                        "hf_token": secret_hf_token,
                    },
                ) as r_cfg:
                    assert r_cfg.status == 200, await r_cfg.text()
                    cfg_txt = await r_cfg.text()
                    cfg = json.loads(cfg_txt)
                assert secret_civitai_key not in cfg_txt
                assert secret_hf_token not in cfg_txt
                assert cfg["civitai_api_key_set"] is True
                assert cfg["civitai_api_key_masked"] == "721d...da6fc"
                assert cfg["hf_token_set"] is True
                assert cfg["hf_token_masked"] == "hf_s...98765"
                assert cfg["allow_relaxed_ssl"] is False
                assert cfg["default_search_source"] == "civitai"
                assert Path(cfg["loras_dir"]).resolve() == loras_dir.resolve()

                async with session.get(f"{base}/api/workbench/loras/config") as r_cfg_get:
                    assert r_cfg_get.status == 200
                    cfg_get_txt = await r_cfg_get.text()
                assert secret_civitai_key not in cfg_get_txt
                assert secret_hf_token not in cfg_get_txt

                # 2. Recommend curated MOSS-Image LoRAs for full_color_anime -> accurate installed detection & scoring
                async with session.get(
                    f"{base}/api/workbench/loras/recommend",
                    params={"architecture": "moss_image", "style_preset": "full_color_anime"},
                ) as r_rec:
                    assert r_rec.status == 200
                    rec_txt = await r_rec.text()
                    rec = json.loads(rec_txt)
                assert secret_civitai_key not in rec_txt
                items = rec["items"]
                assert len(items) >= 10
                assert all(it["architecture"] == "moss_image" for it in items)
                scores = [it["match_score"] for it in items]
                assert scores == sorted(scores, reverse=True)
                by_id = {it["id"]: it for it in items}
                assert "moss_seinen_anime" in by_id
                assert "civitai_moss_90s_aesthetic" in by_id
                assert "civitai_moss_90s_melancholy" in by_id
                assert "civitai_moss_emotional_watercolor" in by_id
                assert by_id["moss_seinen_anime"]["installed"] is True
                assert by_id["moss_seinen_anime"]["installed_rel_path"] == os.path.normpath(
                    "MOSS/Style/MOSS-Image-Anime-LoRA-ComfyUI.safetensors"
                )
                assert by_id["moss_gouache_handdrawn"]["installed"] is False
                # Honest gouache description & scoring: true Japanese anime LoRAs outrank Western editorial gouache!
                assert "欧风扁平水粉" in by_id["moss_gouache_handdrawn"]["title_zh"]
                assert by_id["moss_seinen_anime"]["match_score"] > by_id["moss_gouache_handdrawn"]["match_score"]
                assert by_id["civitai_moss_90s_aesthetic"]["match_score"] > by_id["moss_gouache_handdrawn"]["match_score"]

                # Verified preview_url & preview_proxy_url present on curated MOSS items!
                for cid in (
                    "moss_seinen_anime",
                    "civitai_moss_90s_aesthetic",
                    "civitai_moss_retro_scifi",
                    "civitai_moss_emotional_watercolor",
                    "civitai_moss_90s_melancholy",
                    "civitai_moss_ghibli",
                    "civitai_moss_copic_inking",
                    "civitai_moss_softglow",
                    "moss_nausicaa_ghibli",
                    "moss_edit_charref_v2_sft",
                    "moss_charref_v2",
                    "moss_pose_control_sft",
                    "moss_scribble_control_sft",
                    "moss_manga_colorize",
                    "moss_gouache_handdrawn",
                ):
                    assert by_id[cid]["preview_url"].startswith("https://"), f"Missing preview_url for {cid}"
                    assert by_id[cid]["preview_proxy_url"].startswith("/api/workbench/loras/preview?url="), (
                        f"Missing preview_proxy_url for {cid}"
                    )

                # Preview proxy SSRF guard: reject non-HTTPS, loopback/private IPs, & disallowed hosts with HTTP 400!
                for bad_preview_url in (
                    "http://127.0.0.1/secret",
                    "https://127.0.0.1/secret.png",
                    "http://localhost:8088/system_stats",
                    "https://evil.example.com/image.png",
                    "https://image.civitai.com.evil.com/fake.jpg",
                    "http://image.civitai.com/downgraded.jpg",
                    "file:///C:/Windows/win.ini",
                ):
                    async with session.get(
                        f"{base}/api/workbench/loras/preview",
                        params={"url": bad_preview_url},
                    ) as r_ssrf:
                        assert r_ssrf.status == 400, f"SSRF preview URL not rejected (got {r_ssrf.status}): {bad_preview_url}"

                # Civitai thumbnail normalization & SFW preference unit check
                sfw_ver = {
                    "images": [
                        {"url": "https://image.civitai.com/abc/original=true/vid.mp4", "type": "video", "nsfwLevel": 1},
                        {"url": "https://image.civitai.com/abc/original=true/nsfw.jpeg", "type": "image", "nsfwLevel": 8},
                        {"url": "https://image.civitai.com/abc/original=true/soft.jpeg", "type": "image", "nsfwLevel": 2},
                        {"url": "https://image.civitai.com/abc/original=true/clean.jpeg", "type": "image", "nsfwLevel": 1},
                    ]
                }
                assert lora_hub._pick_safe_civitai_preview(sfw_ver) == "https://image.civitai.com/abc/width=640/clean.jpeg"

                # 3. Atomic valid .safetensors download completes into temp loras_dir
                async with session.post(
                    f"{base}/api/workbench/loras/download",
                    json={
                        "download_url": f"{remote_base}/valid.safetensors",
                        "filename": "atomic_valid_test.safetensors",
                        "subdir": "MOSS/Style",
                        "name": "Atomic Valid Test",
                    },
                ) as r_dl1:
                    assert r_dl1.status == 202, await r_dl1.text()
                    t1 = await r_dl1.json()
                assert t1["comfy_rel_path"] == os.path.normpath("MOSS/Style/atomic_valid_test.safetensors")

                # 4. Civitai gated download injects Bearer + ?token= without exposing raw key in task status
                async with session.post(
                    f"{base}/api/workbench/loras/download",
                    json={
                        "download_url": f"{remote_base}/civitai/api/download/models/999",
                        "filename": "civitai_gated_test.safetensors",
                        "subdir": "MOSS/Style",
                    },
                ) as r_dl2:
                    assert r_dl2.status == 202, await r_dl2.text()
                    t2 = await r_dl2.json()

                # 5. HTML error payload disguised as HTTP 200 is cleanly rejected (magic header validation!)
                async with session.post(
                    f"{base}/api/workbench/loras/download",
                    json={
                        "download_url": f"{remote_base}/bad_html.safetensors",
                        "filename": "bad_html_payload.safetensors",
                        "subdir": "MOSS/Style",
                    },
                ) as r_dl3:
                    assert r_dl3.status == 202, await r_dl3.text()
                    t3 = await r_dl3.json()

                # Wait for all 3 background downloads to reach terminal states
                dl_map: dict[str, dict[str, Any]] = {}
                for _ in range(60):
                    async with session.get(f"{base}/api/workbench/loras/downloads") as r_list:
                        assert r_list.status == 200
                        list_txt = await r_list.text()
                        assert secret_civitai_key not in list_txt
                        assert secret_hf_token not in list_txt
                        dl_map = {d["id"]: d for d in json.loads(list_txt)["downloads"]}
                    if all(
                        dl_map.get(tid, {}).get("status") in ("done", "error")
                        for tid in (t1["id"], t2["id"], t3["id"])
                    ):
                        break
                    await asyncio.sleep(0.08)

                assert dl_map[t1["id"]]["status"] == "done", dl_map[t1["id"]]
                assert dl_map[t1["id"]]["progress_pct"] == 100.0
                assert (loras_dir / "MOSS" / "Style" / "atomic_valid_test.safetensors").is_file()

                assert dl_map[t2["id"]]["status"] == "done", dl_map[t2["id"]]
                assert (loras_dir / "MOSS" / "Style" / "civitai_gated_test.safetensors").is_file()
                assert len(captured_civitai_reqs) == 1
                assert captured_civitai_reqs[0]["auth"] == f"Bearer {secret_civitai_key}"
                assert captured_civitai_reqs[0]["token"] == secret_civitai_key
                assert "token=" not in dl_map[t2["id"]]["url"]

                assert dl_map[t3["id"]]["status"] == "error", dl_map[t3["id"]]
                assert "safetensors" in str(dl_map[t3["id"]]["error"]).lower()
                assert not (loras_dir / "MOSS" / "Style" / "bad_html_payload.safetensors").exists()
                assert list((loras_dir / "MOSS" / "Style").glob("*.part")) == []

                # 6. Path traversal & invalid filename blocking (HTTP 400)
                for bad_payload in (
                    {"download_url": f"{remote_base}/valid.safetensors", "filename": "../escape.safetensors"},
                    {"download_url": f"{remote_base}/valid.safetensors", "filename": r"sub\escape.safetensors"},
                    {"download_url": f"{remote_base}/valid.safetensors", "filename": "ok.safetensors", "subdir": "../../outside"},
                    {"download_url": f"{remote_base}/valid.safetensors", "filename": "ok.safetensors", "subdir": "/abs/path"},
                    {"download_url": f"{remote_base}/valid.safetensors", "filename": "evil.exe", "subdir": "MOSS/Style"},
                ):
                    async with session.post(f"{base}/api/workbench/loras/download", json=bad_payload) as r_bad:
                        assert r_bad.status == 400, f"Traversal payload was not blocked: {bad_payload}"

                # 7. Unified Command Bus tools: lora_recommend & lora_download(wait=True)
                async with session.post(
                    f"{base}/api/workbench/tools/invoke",
                    json={"name": "lora_recommend", "arguments": {"architecture": "anima"}, "origin": "ai"},
                ) as r_cmd1:
                    assert r_cmd1.status == 200
                    cmd1 = await r_cmd1.json()
                assert cmd1["ok"] is True
                assert any(x["id"] == "anima_highres_aesthetic" for x in cmd1["result"]["items"])

                async with session.post(
                    f"{base}/api/workbench/tools/invoke",
                    json={
                        "name": "lora_download",
                        "arguments": {
                            "download_url": f"{remote_base}/valid.safetensors",
                            "filename": "cmd_bus_lora.safetensors",
                            "subdir": "Anima/画风",
                            "wait": True,
                        },
                        "origin": "ai",
                    },
                ) as r_cmd2:
                    assert r_cmd2.status == 200, await r_cmd2.text()
                    cmd2 = await r_cmd2.json()
                assert cmd2["ok"] is True
                assert cmd2["result"]["status"] == "done"
                assert (loras_dir / "Anima" / "画风" / "cmd_bus_lora.safetensors").is_file()

                # 8. Clear Civitai API Key cleanly
                async with session.post(
                    f"{base}/api/workbench/loras/config",
                    json={"clear_civitai_api_key": True},
                ) as r_clr:
                    assert r_clr.status == 200
                    clr = await r_clr.json()
                assert clr["civitai_api_key_set"] is False
                assert clr["civitai_api_key_masked"] == ""
                assert clr["default_search_source"] == "huggingface"
        finally:
            daemon.stop()
            await remote_runner.cleanup()

    asyncio.run(_run())


# ============================================================================
# 11. Character Template Library (人设模板库): Portable Save, Multi-Image,
#     Keyword + Tag Search, Cross-Project Apply, Live Regen & Security Guards
# ============================================================================

def test_character_templates_library_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end verification of portable Character Templates:
    - Snapshot from project character (turnaround + state_variant images, slots, consistency_notes, model + LoRAs)
    - Upload extra costume image, set primary, update metadata/slots/params
    - Commercial keyword (multi-word AND across slots/notes/ref-labels/model/LoRA) + single/multi-tag (AND/OR) + combined search
    - Apply template to Project B (add + apply_generation_params=True + overwrite) & Command Bus tools
    - Live regeneration with mocked MOSS-Image ComfyUI + use_primary_as_charref=True
    - Strict path traversal guards (400/404) and auth (401)
    """
    from mangaflow_studio_core import character_templates

    # Strictly isolate global template storage inside tmp_path (NEVER touch real ~/.mangaflow/character_templates!)
    isolated_tpl_root = tmp_path / "isolated_char_templates"
    monkeypatch.setattr(character_templates, "CHARACTER_TEMPLATES_DIR", isolated_tpl_root)
    monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "char_tpl_daemon.json")

    class MossCharRefMockComfy(MockComfyServer):
        async def _object_info(self, req: web.Request) -> web.Response:
            node = req.match_info["node"]
            if node in (
                "ModelSamplingAuraFlow",
                "SkipLayerGuidanceDiTSimple",
                "TextEncodeMOSSImageEdit",
                "FluxKontextImageScale",
            ):
                return web.json_response({node: {"input": {"required": {}}}})
            if node == "LoraLoaderModelOnly":
                return web.json_response(
                    {
                        "LoraLoaderModelOnly": {
                            "input": {
                                "required": {
                                    "lora_name": [[
                                        "moss_image_charref_v2.safetensors",
                                        "MOSS/Style/MOSS-Image-Watercolor.safetensors",
                                    ]]
                                }
                            }
                        }
                    }
                )
            return await super()._object_info(req)

    async def _run() -> None:
        mock_comfy = MossCharRefMockComfy(fill_color=(180, 210, 240))
        comfy_url = await mock_comfy.start()
        projects_dir = tmp_path / "char_tpl_projects"
        projects_dir.mkdir(parents=True, exist_ok=True)
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=projects_dir,
            mode="server",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        headers = {"Authorization": f"Bearer {info['token']}"}

        try:
            # 0. Auth enforcement on mutating template endpoint
            async with aiohttp.ClientSession() as anon:
                async with anon.post(f"{base}/api/workbench/character-templates", json={"name": "unauth"}) as r401:
                    assert r401.status == 401

            async with aiohttp.ClientSession(headers=headers) as session:
                # 1. Create Source Project A with Elsa + primary turnaround ref + state_variant ref + MOSS LoRA defaults
                async with session.post(
                    f"{base}/api/workbench/projects",
                    json={
                        "project_id": "src_proj_a",
                        "title": "源项目A·茉莉白",
                        "mode": "novel2manga",
                        "style_preset": "watercolor_shojo",
                        "characters": [
                            {
                                "id": "char_elsa",
                                "name": "爱尔莎（旧型号茉莉白）",
                                "role_summary": "温柔旧型号家政机器人少女",
                                "gender_tag": "1girl",
                                "age_appearance": "18岁纤细少女",
                                "slots": {
                                    "head": "jasmine-white bob hair with soft inward bangs, warm amber eyes",
                                    "upper": "茉莉白蕾丝领连衣裙, ivory collared dress",
                                    "lower": "white knee socks, pale brown mary janes",
                                    "signature_anchor": "faint pale-gray charging port on left neck",
                                    "canonical_palette": "jasmine white hair, warm amber eyes, cream ivory dress",
                                    "monochrome_translation": "pure white hair with soft ink shading",
                                },
                                "state_variants": {"jk_rooftop": "navy sailor uniform with red ribbon on windy rooftop"},
                                "lora_name": "elsa_char_v1.safetensors",
                                "lora_strength": 0.8,
                                "lora_trigger": "elsa_jasmine",
                            }
                        ],
                        "generation_defaults": {
                            "provider": "comfyui",
                            "architecture": "moss_image",
                            "model": "moss_image_sft_int8_convrot.safetensors",
                            "steps": 38,
                            "cfg": 3.0,
                            "sampler_name": "euler",
                            "scheduler": "simple",
                            "flow_shift": 5.0,
                            "loras": [
                                {"name": "MOSS/Style/MOSS-Image-Watercolor.safetensors", "strength": 0.72, "enabled": True}
                            ],
                            "moss_charref_lora": "moss_image_charref_v2.safetensors",
                            "moss_charref_strength": 0.92,
                        },
                    },
                ) as rp_a:
                    assert rp_a.status == 201, await rp_a.text()

                # Write primary turnaround & secondary state_variant images into Project A
                proj_a_refs = projects_dir / "src_proj_a" / "references"
                prim_ref_file = proj_a_refs / "ref_char_elsa.png"
                prim_ref_file.write_bytes(_make_png_bytes((240, 245, 250), (1264, 848)))
                sv_ref_file = proj_a_refs / "ref_char_elsa_jk_rooftop.png"
                sv_ref_file.write_bytes(_make_png_bytes((200, 220, 245), (1024, 1024)))
                m_a_path = projects_dir / "src_proj_a" / "manifest.json"
                m_a = json.loads(m_a_path.read_text(encoding="utf-8"))
                m_a["characters"][0]["reference_sheet_path"] = str(prim_ref_file)
                m_a["characters"][0]["state_reference_paths"] = {"jk_rooftop": str(sv_ref_file)}
                m_a_path.write_text(json.dumps(m_a, ensure_ascii=False, indent=2), encoding="utf-8")

                # 2. Save Elsa from Project A -> Global Portable Template
                async with session.post(
                    f"{base}/api/workbench/character-templates",
                    json={
                        "from_project_id": "src_proj_a",
                        "from_character_id": "char_elsa",
                        "tags": ["科幻", "少女", "机器人", "手绘水彩"],
                        "consistency_notes": "左颈下方保留淡灰色圆形充电接口，齐肩茉莉白短发两侧微内扣，不可改成双马尾。",
                    },
                ) as r_save:
                    assert r_save.status == 201, await r_save.text()
                    tpl_elsa = await r_save.json()

                tpl_id = tpl_elsa["id"]
                assert tpl_elsa["name"] == "爱尔莎（旧型号茉莉白）"
                assert len(tpl_elsa["reference_images"]) == 2
                kinds = {img["kind"] for img in tpl_elsa["reference_images"]}
                assert kinds == {"turnaround", "state_variant"}
                assert tpl_elsa["primary_image_url"].startswith(f"/api/workbench/character-templates/{tpl_id}/images/")
                assert tpl_elsa["generation_params"]["architecture"] == "moss_image"
                assert tpl_elsa["generation_params"]["model"] == "moss_image_sft_int8_convrot.safetensors"
                assert tpl_elsa["generation_params"]["steps"] == 38
                assert tpl_elsa["generation_params"]["loras"][0]["name"] == "MOSS/Style/MOSS-Image-Watercolor.safetensors"
                assert abs(tpl_elsa["generation_params"]["loras"][0]["strength"] - 0.72) < 1e-6
                assert "充电接口" in tpl_elsa["consistency_notes"]
                assert tpl_elsa["slots"]["head"].startswith("jasmine-white bob hair")

                # Portability check: deleting source Project A ref files MUST NOT break saved template images!
                prim_ref_file.unlink()
                sv_ref_file.unlink()
                async with session.get(f"{base}{tpl_elsa['primary_image_url']}") as r_img_ok:
                    assert r_img_ok.status == 200
                    assert len(await r_img_ok.read()) > 100

                # 3. Upload extra `costume` reference image + switch primary + edit slots/params
                form = aiohttp.FormData()
                form.add_field("kind", "costume")
                form.add_field("label", "JK校服参考")
                form.add_field("set_primary", "false")
                form.add_field("image", _make_png_bytes((250, 210, 220), (800, 1000)), filename="jk_costume.png", content_type="image/png")
                async with session.post(f"{base}/api/workbench/character-templates/{tpl_id}/images", data=form) as r_up:
                    assert r_up.status == 201, await r_up.text()
                    up_res = await r_up.json()
                costume_img = up_res["image"]
                assert costume_img["kind"] == "costume"
                assert costume_img["label"] == "JK校服参考"
                assert costume_img["width"] == 800 and costume_img["height"] == 1000
                assert len(up_res["template"]["reference_images"]) == 3

                orig_primary_id = next(x["id"] for x in tpl_elsa["reference_images"] if x["is_primary"])
                async with session.post(f"{base}/api/workbench/character-templates/{tpl_id}/images/{costume_img['id']}/primary") as r_prim:
                    assert r_prim.status == 200
                    p_tpl = await r_prim.json()
                assert next(x for x in p_tpl["reference_images"] if x["id"] == costume_img["id"])["is_primary"] is True
                # Restore turnaround as primary
                async with session.post(f"{base}/api/workbench/character-templates/{tpl_id}/images/{orig_primary_id}/primary") as r_prim2:
                    assert r_prim2.status == 200

                async with session.put(
                    f"{base}/api/workbench/character-templates/{tpl_id}",
                    json={
                        "slots": {"lower": "white knee socks, vintage leather loafers"},
                        "consistency_notes": "左颈下方保留淡灰色圆形充电接口，齐肩茉莉白短发微内扣，眼神温柔清澈。",
                        "generation_params": {"cfg": 3.5},
                    },
                ) as r_upd:
                    assert r_upd.status == 200
                    upd_elsa = await r_upd.json()
                assert upd_elsa["slots"]["lower"] == "white knee socks, vintage leather loafers"
                assert upd_elsa["slots"]["head"].startswith("jasmine-white bob hair")
                assert abs(upd_elsa["generation_params"]["cfg"] - 3.5) < 1e-6

                # 4. Seed 2 additional templates to thoroughly test Keyword + Tag + Combined Search!
                async with session.post(
                    f"{base}/api/workbench/character-templates",
                    json={
                        "name": "陆川（侦探风衣）",
                        "tags": ["科幻", "少年", "黑白青年"],
                        "gender_tag": "1boy",
                        "slots": {"head": "sharp dark eyes, messy black hair", "upper": "深蓝双排扣长风衣"},
                        "consistency_notes": "右眉尾有一道细浅旧疤，神情冷静克制。",
                        "generation_params": {
                            "provider": "comfyui",
                            "architecture": "anima",
                            "model": "oneObsessionBranch_matureAnimaV1.safetensors",
                            "loras": [{"name": "Anima/画风/azur_lane_style.safetensors", "strength": 0.65, "enabled": True}],
                        },
                    },
                ) as r_t2:
                    assert r_t2.status == 201
                    tpl_kenji = await r_t2.json()

                async with session.post(
                    f"{base}/api/workbench/character-templates",
                    json={
                        "name": "早川樱",
                        "tags": ["日常", "少女", "手绘水彩"],
                        "gender_tag": "1girl",
                        "slots": {"head": "chestnut ponytail with crimson ribbon", "upper": "浅粉樱花和服"},
                        "consistency_notes": "发尾始终系着红色绸带。",
                        "generation_params": {
                            "provider": "comfyui",
                            "architecture": "moss_image",
                            "model": "moss_image_sft_int8_convrot.safetensors",
                        },
                    },
                ) as r_t3:
                    assert r_t3.status == 201
                    tpl_sakura = await r_t3.json()

                # 4a. Unfiltered list returns global all_tags counts + total_count=3
                async with session.get(f"{base}/api/workbench/character-templates") as r_all:
                    assert r_all.status == 200
                    all_data = await r_all.json()
                assert all_data["total_count"] == 3
                assert all_data["matched_count"] == 3
                tag_count_map = {x["tag"]: x["count"] for x in all_data["all_tags"]}
                assert tag_count_map["科幻"] == 2
                assert tag_count_map["少女"] == 2
                assert tag_count_map["手绘水彩"] == 2
                assert tag_count_map["日常"] == 1

                # 4b. Keyword search by outfit/slots, reference image label, consistency_notes, model & LoRA name, and multi-word AND!
                for q_str, expected_ids in (
                    ("深蓝双排扣长风衣", {tpl_kenji["id"]}),
                    ("JK校服参考", {tpl_id}),
                    ("充电接口", {tpl_id}),
                    ("Watercolor", {tpl_id}),
                    ("azur_lane_style", {tpl_kenji["id"]}),
                    ("matureAnimaV1", {tpl_kenji["id"]}),
                    ("茉莉白 充电接口", {tpl_id}),
                    ("茉莉白 风衣", set()),
                ):
                    async with session.get(f"{base}/api/workbench/character-templates", params={"q": q_str}) as rq:
                        assert rq.status == 200
                        qd = await rq.json()
                    got_ids = {t["id"] for t in qd["templates"]}
                    assert got_ids == expected_ids, f"Query '{q_str}' expected {expected_ids}, got {got_ids}"
                    assert qd["total_count"] == 3
                    assert qd["matched_count"] == len(expected_ids)

                # 4c. Single Tag, Multi-Tag AND (all), Multi-Tag OR (any), and Combined Keyword + Tag!
                async with session.get(f"{base}/api/workbench/character-templates", params={"tag": "科幻"}) as rt1:
                    d1 = await rt1.json()
                assert {t["id"] for t in d1["templates"]} == {tpl_id, tpl_kenji["id"]}

                async with session.get(
                    f"{base}/api/workbench/character-templates",
                    params={"tags": "科幻,手绘水彩", "tag_mode": "all"},
                ) as rt2:
                    d2 = await rt2.json()
                assert {t["id"] for t in d2["templates"]} == {tpl_id}

                async with session.get(
                    f"{base}/api/workbench/character-templates",
                    params={"tags": "黑白青年,日常", "tag_mode": "any"},
                ) as rt3:
                    d3 = await rt3.json()
                assert {t["id"] for t in d3["templates"]} == {tpl_kenji["id"], tpl_sakura["id"]}

                async with session.get(
                    f"{base}/api/workbench/character-templates",
                    params={"q": "moss_image 充电接口", "tags": "少女,手绘水彩", "tag_mode": "all"},
                ) as rt4:
                    d4 = await rt4.json()
                assert {t["id"] for t in d4["templates"]} == {tpl_id}

                # 4d. Command Bus `character_template_list` with query + tags + tag_mode
                async with session.post(
                    f"{base}/api/workbench/tools/invoke",
                    json={
                        "name": "character_template_list",
                        "arguments": {"query": "风衣", "tags": ["科幻", "黑白青年"], "tag_mode": "all"},
                    },
                ) as r_cmd_list:
                    assert r_cmd_list.status == 200
                    cl_res = await r_cmd_list.json()
                assert cl_res["ok"] is True
                assert cl_res["result"]["matched_count"] == 1
                assert cl_res["result"]["templates"][0]["id"] == tpl_kenji["id"]

                # 5. Apply template to second Project B (`mode="add"` + `apply_generation_params=True`)
                async with session.post(
                    f"{base}/api/workbench/projects",
                    json={
                        "project_id": "dst_proj_b",
                        "title": "目标新项目B",
                        "mode": "novel2manga",
                        "generation_defaults": {
                            "provider": "comfyui",
                            "architecture": "anima",
                            "model": "oneObsessionBranch_matureAnimaV1.safetensors",
                            "steps": 24,
                        },
                    },
                ) as rp_b:
                    assert rp_b.status == 201

                async with session.post(
                    f"{base}/api/workbench/character-templates/{tpl_id}/apply",
                    json={
                        "project_id": "dst_proj_b",
                        "mode": "add",
                        "apply_generation_params": True,
                    },
                ) as r_app:
                    assert r_app.status == 200, await r_app.text()
                    app_res = await r_app.json()

                assert app_res["ok"] is True
                applied_cid = app_res["character_id"]
                assert app_res["applied_generation_params"] is True
                assert app_res["character"]["name"] == "爱尔莎（旧型号茉莉白）"
                assert Path(app_res["character"]["reference_sheet_path"]).is_file()
                assert "充电接口" in app_res["character"]["role_summary"]
                # Both secondary costume (`JK校服参考`) & state_variant (`jk_rooftop`) copied into Project B!
                assert len(app_res["state_reference_paths"]) == 2
                for sv_p in app_res["state_reference_paths"].values():
                    assert Path(sv_p).is_file()
                # Project B generation_defaults synced to MOSS-Image + Watercolor LoRA!
                b_defs = app_res["project_config"]["generation_defaults"]
                assert b_defs["architecture"] == "moss_image"
                assert b_defs["model"] == "moss_image_sft_int8_convrot.safetensors"
                assert b_defs["steps"] == 38
                assert abs(b_defs["cfg"] - 3.5) < 1e-6
                assert b_defs["loras"][0]["name"] == "MOSS/Style/MOSS-Image-Watercolor.safetensors"

                # Also verify Command Bus `character_template_apply` (`mode="overwrite"`)
                async with session.post(
                    f"{base}/api/workbench/tools/invoke",
                    json={
                        "name": "character_template_apply",
                        "arguments": {
                            "template_id": tpl_sakura["id"],
                            "project_id": "dst_proj_b",
                            "target_character_id": applied_cid,
                            "mode": "overwrite",
                            "apply_generation_params": False,
                        },
                    },
                ) as r_cmd_app:
                    assert r_cmd_app.status == 200, await r_cmd_app.text()
                    ca_res = await r_cmd_app.json()
                assert ca_res["ok"] is True
                assert ca_res["result"]["character"]["name"] == "早川樱"

                # 6. Compile prompt + Regenerate template image (mocked MOSS ComfyUI + use_primary_as_charref=True!)
                async with session.post(
                    f"{base}/api/workbench/character-templates/{tpl_id}/compile-prompt",
                    json={"image_kind": "costume", "custom_instruction": "换上冬季驼色羊毛大衣"},
                ) as r_comp:
                    assert r_comp.status == 200
                    comp = await r_comp.json()
                assert "充电接口" in comp["prompt_natural"]
                assert "冬季驼色羊毛大衣" in comp["prompt_natural"]

                mock_comfy.submitted_workflows.clear()
                async with session.post(
                    f"{base}/api/workbench/character-templates/{tpl_id}/regenerate",
                    json={
                        "image_kind": "costume",
                        "label": "冬季羊毛大衣参考",
                        "custom_instruction": "换上冬季驼色羊毛大衣，保持同一张脸与茉莉白短发",
                        "use_primary_as_charref": True,
                        "set_primary": False,
                        "seed": 555123,
                    },
                ) as r_regen:
                    assert r_regen.status == 200, await r_regen.text()
                    reg_res = await r_regen.json()
                assert reg_res["status"] == "done"
                assert reg_res["seed"] == 555123
                assert reg_res["used_primary_as_charref"] is True
                assert reg_res["image"]["label"] == "冬季羊毛大衣参考"
                assert len(reg_res["template"]["reference_images"]) == 4
                assert reg_res["template"]["generation_params"]["seed"] == 555123
                # Confirm MOSS CharRef workflow node was submitted!
                regen_wf = mock_comfy.submitted_workflows[-1]
                wf_nodes = {n["class_type"] for n in regen_wf.values()}
                assert "TextEncodeMOSSImageEdit" in wf_nodes

                # 7. Path traversal guards on image fetch & delete MUST return 400 or 404!
                for bad_img_url in (
                    f"{base}/api/workbench/character-templates/{tpl_id}/images/..%2Ftemplate.json",
                    f"{base}/api/workbench/character-templates/{tpl_id}/images/..%2F..%2Fsecret.png",
                    f"{base}/api/workbench/character-templates/..%2Fother/images/foo.png",
                    f"{base}/api/workbench/character-templates/{tpl_id}/images/nonexistent.png",
                ):
                    async with session.get(bad_img_url) as r_bad_img:
                        assert r_bad_img.status in (400, 404), f"Traversal image URL not blocked ({r_bad_img.status}): {bad_img_url}"

                for bad_del_url in (
                    f"{base}/api/workbench/character-templates/..%2Fother",
                    f"{base}/api/workbench/character-templates/nonexistent_tpl_999",
                ):
                    async with session.delete(bad_del_url) as r_bad_del:
                        assert r_bad_del.status in (400, 404), f"Invalid delete URL not blocked ({r_bad_del.status}): {bad_del_url}"

                # 8. Delete single image + delete template cleanly
                async with session.delete(
                    f"{base}/api/workbench/character-templates/{tpl_id}/images/{costume_img['id']}"
                ) as r_del_img:
                    assert r_del_img.status == 200
                    assert len((await r_del_img.json())["reference_images"]) == 3

                async with session.delete(f"{base}/api/workbench/character-templates/{tpl_kenji['id']}") as r_del_tpl:
                    assert r_del_tpl.status == 200
                    assert (await r_del_tpl.json())["ok"] is True
                assert not (isolated_tpl_root / tpl_kenji["id"]).exists()
        finally:
            daemon.stop()
            await mock_comfy.stop()

    asyncio.run(_run())


def test_commercial_font_library_and_wysiwyg_lettering_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Commercial Manga Font Library + WYSIWYG Pillow rendering + One-Click Font Switcher E2E:
    - Isolated `USER_FONTS_DIR` auto-registration alongside bundled SIL OFL & Windows system fonts
    - Strict path traversal guards on `get_font_file_path` and `GET /api/workbench/fonts/{font_id}/file`
    - Real Pillow pixel-diff verification proving different `font_family` values render distinct CJK glyphs
    - `POST /api/workbench/projects/{pid}/lettering/font` (page & project scope, auth, persistence, PNG/PDF recompose)
    - Unified Command Bus `project_set_lettering_font` + WebSocket `scene_patch` live broadcast
    """
    from mangaflow_studio_core import font_registry
    from mangaflow_studio_core.lettering_export import _draw_bubble_on_image

    # 1. Isolate USER_FONTS_DIR and seed a custom user font
    user_fonts_dir = tmp_path / "isolated_user_fonts"
    user_fonts_dir.mkdir(parents=True)
    monkeypatch.setattr(font_registry, "USER_FONTS_DIR", user_fonts_dir)

    bundled_chill = font_registry.BUNDLED_FONTS_DIR / "ChillRoundM.ttf"
    assert bundled_chill.is_file(), "Bundled ChillRoundM.ttf missing"
    assert not (font_registry.BUNDLED_FONTS_DIR / "ChillRoundM.otf").exists(), "Duplicate ChillRoundM.otf should be removed"
    custom_font_file = user_fonts_dir / "MyMangaCustom.ttf"
    shutil.copy2(bundled_chill, custom_font_file)

    public_fonts = font_registry.get_public_fonts_catalog()
    assert len(public_fonts) >= 4
    # Priority ordering: bundled commercial fonts appear first
    assert public_fonts[0]["id"] == "chill_round" and public_fonts[0]["bundled"] is True
    assert public_fonts[1]["id"] == "lxgw_wenkai" and public_fonts[1]["bundled"] is True
    assert public_fonts[2]["id"] == "smiley_sans" and public_fonts[2]["bundled"] is True
    # Custom user font auto-registered
    user_font_ids = {f["id"] for f in public_fonts if f["source"] == "user"}
    assert "user_mymangacustom" in user_font_ids
    # Security: internal OS absolute `file_path` must NEVER leak in public API metadata
    for f in public_fonts:
        assert "file_path" not in f
        assert f["file_url"] == f"/api/workbench/fonts/{f['id']}/file"
        assert f["css_family"] and f["fallback_stack"]

    # 2. Smart font resolution (id, css_family, filename, legacy CSS stacks, & kind defaults)
    assert font_registry.resolve_font_path("chill_round").name == "ChillRoundM.ttf"
    assert font_registry.resolve_font_path("MF_LXGWWenKai").name == "LXGWWenKai-Medium.ttf"
    assert font_registry.resolve_font_path("SmileySans-Oblique.ttf").name == "SmileySans-Oblique.ttf"
    assert font_registry.resolve_font_path("YouYuan, sans-serif").name == "ChillRoundM.ttf"
    assert font_registry.resolve_font_path('"ChillRound", sans-serif').name == "ChillRoundM.ttf"
    assert font_registry.resolve_font_path("", kind="speech").name == "ChillRoundM.ttf"
    assert font_registry.resolve_font_path("", kind="narration").name == "LXGWWenKai-Medium.ttf"
    assert font_registry.resolve_font_path("", kind="sfx").name == "SmileySans-Oblique.ttf"
    # Legacy CSS stacks resolve to valid existing CJK font files
    assert font_registry.resolve_font_path("Noto Serif SC, Songti SC, serif").is_file()
    assert font_registry.resolve_font_path('"KaiTi", "STKaiti", serif').is_file()

    # Path traversal guards on direct helper
    for bad_id in ("../ChillRoundM.ttf", "..\\secret", "a/b", "", "nonexistent_font_xyz"):
        with pytest.raises((ValueError, FileNotFoundError)):
            font_registry.get_font_file_path(bad_id)

    # 3. Real Pillow rendering pixel-diff proof across different `font_family` specs!
    def _render_sample_bytes(font_spec: str) -> bytes:
        im = Image.new("RGB", (360, 420), (255, 255, 255))
        _draw_bubble_on_image(
            im,
            {
                "kind": "speech",
                "text": "求求你，不要扔掉我。",
                "orientation": "vertical",
                "x": 180.0,
                "y": 210.0,
                "font_size": 32,
                "font_family": font_spec,
                "tail_dir": "none",
            },
            [10.0, 10.0, 340.0, 400.0],
        )
        return im.tobytes()

    px_chill = _render_sample_bytes("chill_round")
    px_wenkai = _render_sample_bytes("lxgw_wenkai")
    px_smiley = _render_sample_bytes("smiley_sans")
    assert px_chill != px_wenkai, "ChillRoundM and LXGWWenKai rendered identical pixels!"
    assert px_chill != px_smiley, "ChillRoundM and SmileySans rendered identical pixels!"
    assert px_wenkai != px_smiley, "LXGWWenKai and SmileySans rendered identical pixels!"
    # Variable font axis weight check (if NotoSerifSC-VF.ttf is installed on this Windows host)
    if any(f["id"] == "noto_serif_sc" for f in public_fonts):
        px_noto = _render_sample_bytes("noto_serif_sc")
        assert px_noto != px_chill, "NotoSerifSC-VF rendered identical pixels to ChillRoundM!"

    # 4. Live Daemon REST API + Auth + Batch Page/Project Switch + Recompose + WS Broadcast
    projects_dir = tmp_path / "font_e2e_projects"
    pid = "font_demo_proj"
    pdir = projects_dir / pid
    (pdir / "panels").mkdir(parents=True)
    (pdir / "pages").mkdir(parents=True)
    for pnl_id in ("p1_1", "p2_1"):
        (pdir / "panels" / f"{pnl_id}.png").write_bytes(_make_png_bytes((235, 240, 248), (800, 1000)))

    manifest = {
        "project_id": pid,
        "title": "字体切换端到端测试",
        "mode": "novel2manga",
        "language": "zh",
        "style": {"preset": "monochrome_seinen", "page_width": 1240, "page_height": 1754},
        "characters": [],
        "locations": [],
        "pages": [
            {
                "page": 1,
                "template_id": "full_bleed",
                "summary": "第一页",
                "panels": [
                    {
                        "id": "p1_1",
                        "page": 1,
                        "index_in_page": 1,
                        "role": "medium",
                        "rect": [44, 44, 1152, 1666],
                        "polygon": [[44, 44], [1196, 44], [1196, 1710], [44, 1710]],
                        "image_path": str(pdir / "panels" / "p1_1.png"),
                        "status": "generated",
                        "texts": [
                            {"kind": "speech", "text": "求求你，不要扔掉我。", "pos": [0.78, 0.22], "reading_order": 1},
                            {"kind": "narration", "text": "雨夜的巷口微微闪烁。", "pos": [0.22, 0.78], "reading_order": 2},
                        ],
                    }
                ],
            },
            {
                "page": 2,
                "template_id": "full_bleed",
                "summary": "第二页",
                "panels": [
                    {
                        "id": "p2_1",
                        "page": 2,
                        "index_in_page": 1,
                        "role": "medium",
                        "rect": [44, 44, 1152, 1666],
                        "polygon": [[44, 44], [1196, 44], [1196, 1710], [44, 1710]],
                        "image_path": str(pdir / "panels" / "p2_1.png"),
                        "status": "generated",
                        "texts": [
                            {"kind": "speech", "text": "我绝对不会放手的！", "pos": [0.76, 0.24], "reading_order": 1},
                            {"kind": "sfx", "text": "轰隆！", "pos": [0.30, 0.65], "reading_order": 2},
                        ],
                    }
                ],
            },
        ],
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "font_e2e_daemon.json")

    async def _run() -> None:
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            projects_dir=projects_dir,
            mode="server",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        token = info["token"]
        headers = {"Authorization": f"Bearer {token}"}
        try:
            async with aiohttp.ClientSession() as anon:
                # GET /api/workbench/fonts works without custom auth header
                async with anon.get(f"{base}/api/workbench/fonts") as r_list:
                    assert r_list.status == 200
                    f_payload = await r_list.json()
                assert f_payload["count"] >= 4
                assert f_payload["defaults"]["speech_font"] == "chill_round"
                assert all("file_path" not in item for item in f_payload["fonts"])

                # GET /api/workbench/fonts/{font_id}/file streams binary font WITHOUT custom header (for @font-face!)
                async with anon.get(f"{base}/api/workbench/fonts/chill_round/file") as r_bin:
                    assert r_bin.status == 200
                    assert r_bin.headers.get("Content-Type", "").startswith("font/ttf")
                    assert "max-age=86400" in r_bin.headers.get("Cache-Control", "")
                    body = await r_bin.read()
                    assert len(body) == bundled_chill.stat().st_size

                # Check .ttc MIME type if msyh exists on Windows
                if any(f["id"] == "msyh" for f in f_payload["fonts"]):
                    async with anon.get(f"{base}/api/workbench/fonts/msyh/file") as r_ttc:
                        assert r_ttc.status == 200
                        assert r_ttc.headers.get("Content-Type", "").startswith("font/collection")

                # Path traversal & nonexistent font_id blocked (400 / 404)
                for bad_url in (
                    f"{base}/api/workbench/fonts/..%2F..%2Fsecret/file",
                    f"{base}/api/workbench/fonts/nonexistent_font_999/file",
                ):
                    async with anon.get(bad_url) as r_bad:
                        assert r_bad.status in (400, 404)

                # Unauthenticated POST lettering/font MUST return 401
                async with anon.post(
                    f"{base}/api/workbench/projects/{pid}/lettering/font",
                    json={"speech_font": "lxgw_wenkai", "scope": "project"},
                ) as r401:
                    assert r401.status == 401

            async with aiohttp.ClientSession(headers=headers) as session:
                # Initial scene hydration uses bundled defaults (ChillRoundM for speech, LXGWWenKai for narration)
                async with session.get(f"{base}/api/workbench/projects/{pid}/pages/1/scene") as r_sc1:
                    assert r_sc1.status == 200
                    sc1 = (await r_sc1.json())["scene"]
                sp_b1 = next(b for b in sc1["bubbles"] if b["kind"] == "speech")
                nr_b1 = next(b for b in sc1["bubbles"] if b["kind"] == "narration")
                assert "MF_ChillRound" in sp_b1["font_family"]
                assert "MF_LXGWWenKai" in nr_b1["font_family"]

                # Batch switch PAGE 1 ONLY to ChillRound + SmileySans -> recomposes page_01.png
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/lettering/font",
                    json={
                        "speech_font": "chill_round",
                        "narration_font": "lxgw_wenkai",
                        "scope": "page",
                        "page": 1,
                        "recompose": True,
                    },
                ) as r_p1_a:
                    assert r_p1_a.status == 200, await r_p1_a.text()
                    res_p1_a = await r_p1_a.json()
                assert res_p1_a["affected_pages"] == [1]
                page1_png = pdir / "pages" / "page_01.png"
                assert page1_png.is_file()
                bytes_before = page1_png.read_bytes()

                # Switch PAGE 1 speech to SmileySans -> page_01.png pixels MUST visibly change while page 2 stays untouched!
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/lettering/font",
                    json={
                        "speech_font": "smiley_sans",
                        "narration_font": "chill_round",
                        "scope": "page",
                        "page": 1,
                        "recompose": True,
                    },
                ) as r_p1_b:
                    assert r_p1_b.status == 200, await r_p1_b.text()
                    res_p1_b = await r_p1_b.json()
                assert res_p1_b["affected_pages"] == [1]
                assert res_p1_b["updated_bubbles"] == 2
                bytes_after = page1_png.read_bytes()
                assert bytes_after != bytes_before, "Recomposed page_01.png pixels did not change after font switch!"

                # Verify workbench_meta.json persisted lettering_fonts
                wb_meta = json.loads((pdir / "workbench_meta.json").read_text(encoding="utf-8"))
                assert wb_meta["lettering_fonts"]["speech_font"] == "smiley_sans"
                assert wb_meta["lettering_fonts"]["narration_font"] == "chill_round"

                # Connect WS and invoke `project_set_lettering_font` via Command Bus across WHOLE project!
                ws_url = f"{info['ws_url']}?token={token}"
                async with session.ws_connect(ws_url) as ws:
                    _ = await ws.receive_json()  # connected
                    async with session.post(
                        f"{base}/api/workbench/tools/invoke",
                        json={
                            "name": "project_set_lettering_font",
                            "arguments": {
                                "project_id": pid,
                                "speech_font": "lxgw_wenkai",
                                "narration_font": "chill_round",
                                "sfx_font": "smiley_sans",
                                "scope": "project",
                                "recompose": True,
                            },
                            "origin": "ai",
                        },
                    ) as r_cmd:
                        assert r_cmd.status == 200, await r_cmd.text()
                        cmd_res = await r_cmd.json()
                    assert cmd_res["ok"] is True
                    assert cmd_res["result"]["affected_pages"] == [1, 2]
                    assert cmd_res["result"]["updated_bubbles"] == 4
                    assert cmd_res["result"]["pdf_url"]
                    assert (pdir / "pages" / "page_02.png").is_file()
                    assert (pdir / "pages" / f"{pid}.pdf").is_file()

                    ws_evt = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    assert ws_evt["type"] == "scene_patch"
                    assert ws_evt["data"]["reason"] == "lettering_font_updated"

                # Verify both pages' scene JSONs & manifest.json reflect updated fonts
                for pg_n in (1, 2):
                    async with session.get(f"{base}/api/workbench/projects/{pid}/pages/{pg_n}/scene") as r_sc:
                        sc = (await r_sc.json())["scene"]
                    sp = next(b for b in sc["bubbles"] if b["kind"] == "speech")
                    assert "MF_LXGWWenKai" in sp["font_family"]
                fresh_manifest = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
                p1_texts = fresh_manifest["pages"][0]["panels"][0]["texts"]
                assert any("MF_LXGWWenKai" in str(t.get("font_family") or "") for t in p1_texts)

                # Verify reletter preserves project's saved lettering_fonts (even after Pydantic manifest save)
                async with session.post(f"{base}/api/workbench/projects/{pid}/reletter", json={}) as r_rel:
                    assert r_rel.status == 200, await r_rel.text()
                async with session.get(f"{base}/api/workbench/projects/{pid}/pages/1/scene") as r_sc_after:
                    sc_after = (await r_sc_after.json())["scene"]
                sp_after = next(b for b in sc_after["bubbles"] if b["kind"] == "speech")
                assert "MF_LXGWWenKai" in sp_after["font_family"]
        finally:
            daemon.stop()

    asyncio.run(_run())


# ============================================================================
# 14. BiRefNet Foreground-Protected Background-Only De-detailing E2E Test
# ============================================================================

def test_birefnet_bg_only_dedetail_e2e(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end verification of BiRefNet foreground-protected background-only de-detailing:
    1) Foreground center pixels are 100% lossless (error <= 1);
    2) Four corner background pixels are replaced by the simplified cyan background;
    3) POST /free {"unload_models": true} is called strictly between BiRefNet Pass 1 and MOSS Pass 2;
    4) Version history archives v1 -> v2 (action='bg_dedetail') and rollback restores v1 pixel-perfectly;
    5) Missing LoRAs degrade gracefully without crashing, and extreme fg_ratio (<0.02 / >0.94) safely skips;
    6) Step 6 action='bg_dedetail', Command Bus panel_bg_dedetail, project_config persistence, and MOSS auto-chain all work.
    """
    from PIL import ImageDraw

    def _make_character_scene_png(size: tuple[int, int] = (256, 256)) -> bytes:
        im = Image.new("RGB", size, (120, 20, 110))  # rich magenta background
        draw = ImageDraw.Draw(im)
        # Centered foreground character box [64..192, 64..192] with fine detail stripe
        draw.rectangle([64, 64, 191, 191], fill=(230, 150, 40))
        draw.rectangle([112, 112, 144, 144], fill=(250, 240, 220))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()

    def _make_mask_png(mode: str, size: tuple[int, int] = (256, 256)) -> bytes:
        if mode == "empty":
            m = Image.new("RGB", size, (0, 0, 0))
        elif mode == "full":
            m = Image.new("RGB", size, (255, 255, 255))
        else:
            m = Image.new("RGB", size, (0, 0, 0))
            ImageDraw.Draw(m).rectangle([64, 64, 191, 191], fill=(255, 255, 255))
        buf = io.BytesIO()
        m.save(buf, format="PNG")
        return buf.getvalue()

    class MockBiRefNetComfyServer:
        def __init__(self) -> None:
            self.mask_mode: str = "center"  # "center" | "empty" | "full"
            self.bg_color: tuple[int, int, int] = (15, 225, 235)  # pure cyan simplified background
            self.t2i_png: bytes = _make_character_scene_png()
            self.available_loras: list[str] = [
                r"MOSS\Style\moss_context_detaile_tweaker_20261018_rank2.safetensors",
                r"MOSS\Style\dayama_MOSS_LoKr_v2.safetensors",
            ]
            self.prompts: dict[str, dict[str, Any]] = {}
            self.prompt_outputs: dict[str, bytes] = {}
            self.events: list[tuple[str, Any]] = []
            self._runner: web.AppRunner | None = None
            self.base_url: str = ""

        async def start(self) -> str:
            app = web.Application()
            app.router.add_get("/system_stats", self._system_stats)
            app.router.add_get("/object_info/{node}", self._object_info)
            app.router.add_post("/upload/image", self._upload_image)
            app.router.add_post("/prompt", self._prompt)
            app.router.add_post("/free", self._free)
            app.router.add_get("/ws", self._ws)
            app.router.add_get("/history/{prompt_id}", self._history)
            app.router.add_get("/view", self._view)

            self._runner = web.AppRunner(app, access_log=None)
            await self._runner.setup()
            site = web.TCPSite(self._runner, host="127.0.0.1", port=0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
            self.base_url = f"http://127.0.0.1:{port}"
            return self.base_url

        async def stop(self) -> None:
            if self._runner:
                await self._runner.cleanup()

        async def _system_stats(self, _req: web.Request) -> web.Response:
            return web.json_response(
                {"devices": [{"name": "Mock RTX 3090", "vram_total": 24 * 1024**3, "vram_free": 18 * 1024**3}]}
            )

        async def _object_info(self, req: web.Request) -> web.Response:
            node = req.match_info["node"]
            if node == "LoadBackgroundRemovalModel":
                return web.json_response(
                    {
                        "LoadBackgroundRemovalModel": {
                            "input": {
                                "required": {
                                    "bg_removal_name": ["COMBO", {"options": ["birefnet.safetensors"]}]
                                }
                            }
                        }
                    }
                )
            if node == "LoraLoaderModelOnly":
                return web.json_response(
                    {
                        "LoraLoaderModelOnly": {
                            "input": {
                                "required": {
                                    "lora_name": ["COMBO", {"options": list(self.available_loras)}]
                                }
                            }
                        }
                    }
                )
            if node in ("ModelSamplingAuraFlow", "SkipLayerGuidanceDiTSimple", "RemoveBackground", "GrowMask"):
                return web.json_response({node: {"input": {"required": {}}}})
            return web.json_response({})

        async def _upload_image(self, req: web.Request) -> web.Response:
            reader = await req.multipart()
            fname = "up.png"
            while (part := await reader.next()) is not None:
                if part.filename:
                    fname = part.filename
                    await part.read()
            return web.json_response({"name": fname, "subfolder": "", "type": "input"})

        async def _free(self, req: web.Request) -> web.Response:
            body = await req.json()
            self.events.append(("free", body))
            return web.json_response({"ok": True})

        async def _prompt(self, req: web.Request) -> web.Response:
            body = await req.json()
            wf = body.get("prompt") or {}
            pid = f"bgdd_{len(self.prompts) + 1}"
            self.prompts[pid] = wf
            class_types = {str(n.get("class_type") or "") for n in wf.values() if isinstance(n, dict)}
            if "LoadBackgroundRemovalModel" in class_types:
                kind = "birefnet_mask"
                self.prompt_outputs[pid] = _make_mask_png(self.mask_mode)
            elif "SetLatentNoiseMask" in class_types:
                kind = "moss_bg_repaint"
                self.prompt_outputs[pid] = _make_png_bytes(self.bg_color, (256, 256))
            else:
                kind = "moss_t2i"
                self.prompt_outputs[pid] = self.t2i_png
            self.events.append((kind, wf))
            return web.json_response({"prompt_id": pid})

        async def _ws(self, req: web.Request) -> web.WebSocketResponse:
            ws = web.WebSocketResponse()
            await ws.prepare(req)
            await asyncio.sleep(0.02)
            if self.prompts:
                last_pid = list(self.prompts.keys())[-1]
                await ws.send_json({"type": "executing", "data": {"prompt_id": last_pid, "node": None}})
            await asyncio.sleep(0.05)
            await ws.close()
            return ws

        async def _history(self, req: web.Request) -> web.Response:
            pid = req.match_info["prompt_id"]
            if pid not in self.prompts:
                return web.json_response({})
            return web.json_response(
                {pid: {"outputs": {"9": {"images": [{"filename": f"{pid}.png", "subfolder": "", "type": "output"}]}}}}
            )

        async def _view(self, req: web.Request) -> web.Response:
            fname = req.query.get("filename", "")
            pid = fname[:-4] if fname.endswith(".png") else fname
            return web.Response(body=self.prompt_outputs.get(pid, _make_png_bytes(self.bg_color)), content_type="image/png")

    monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "bgdd_daemon.json")

    async def _run() -> None:
        mock = MockBiRefNetComfyServer()
        comfy_url = await mock.start()
        projects_dir = tmp_path / "bgdd_projects"
        pid = "bgdd_demo"
        pdir = projects_dir / pid
        (pdir / "panels").mkdir(parents=True)
        (pdir / "pages").mkdir(parents=True)

        orig_bytes = _make_character_scene_png()
        orig_im = Image.open(io.BytesIO(orig_bytes)).convert("RGB")
        (pdir / "panels" / "p1_1.png").write_bytes(orig_bytes)

        manifest = {
            "project_id": pid,
            "title": "仅背景降细节测试",
            "mode": "novel2manga",
            "language": "zh",
            "style": {"preset": "full_color_anime", "page_width": 1240, "page_height": 1754},
            "characters": [],
            "locations": [],
            "pages": [
                {
                    "page": 1,
                    "template_id": "full_bleed",
                    "summary": "测试页",
                    "panels": [
                        {
                            "id": "p1_1",
                            "page": 1,
                            "index_in_page": 1,
                            "role": "medium",
                            "rect": [44, 44, 1152, 1666],
                            "polygon": [[44, 44], [1196, 44], [1196, 1710], [44, 1710]],
                            "image_path": str(pdir / "panels" / "p1_1.png"),
                            "status": "generated",
                            "gen_size": [256, 256],
                            "texts": [],
                        }
                    ],
                }
            ],
        }
        (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=projects_dir,
            mode="server",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        token = info["token"]
        headers = {"Authorization": f"Bearer {token}"}

        def _px_close(a: tuple[int, int, int], b: tuple[int, int, int], tol: int = 1) -> bool:
            return all(abs(int(x) - int(y)) <= tol for x, y in zip(a, b))

        try:
            # 0. Auth guard on new endpoint
            async with aiohttp.ClientSession() as anon:
                async with anon.post(f"{base}/api/workbench/projects/{pid}/panels/p1_1/bg-dedetail", json={}) as r401:
                    assert r401.status == 401

            async with aiohttp.ClientSession(headers=headers) as session:
                ws_url = f"{info['ws_url']}?token={token}"
                async with session.ws_connect(ws_url) as ws:
                    assert (await ws.receive_json())["type"] == "connected"

                    # 1. Single-panel REST endpoint: BiRefNet -> /free unload -> MOSS Pass 2 -> pixel-exact composite
                    mock.events.clear()
                    async with session.post(
                        f"{base}/api/workbench/projects/{pid}/panels/p1_1/bg-dedetail",
                        json={},
                    ) as r_dd:
                        assert r_dd.status == 200, await r_dd.text()
                        res_dd = await r_dd.json()
                    assert res_dd["ok"] is True
                    assert res_dd["skipped"] is False
                    assert 0.20 <= res_dd["fg_ratio"] <= 0.30
                    assert res_dd["active_version"] == 2
                    assert len(res_dd["generation_params"]["versions"]) == 2
                    assert res_dd["generation_params"]["versions"][-1]["action"] == "bg_dedetail"

                    ws_evt = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    assert ws_evt["type"] == "scene_patch"
                    assert ws_evt["data"]["reason"] == "panel_bg_dedetail"

                    # Verify exact call sequence: birefnet_mask -> free(unload_models=True) -> moss_bg_repaint
                    ev_kinds = [e[0] for e in mock.events]
                    idx_mask = ev_kinds.index("birefnet_mask")
                    idx_repaint = ev_kinds.index("moss_bg_repaint")
                    free_between = [
                        e[1]
                        for e in mock.events[idx_mask + 1 : idx_repaint]
                        if e[0] == "free" and e[1].get("unload_models") is True
                    ]
                    assert len(free_between) >= 1, f"Expected POST /free unload_models=True between BiRefNet and MOSS Pass 2, got: {mock.events}"

                    # Verify Pass 1 & Pass 2 workflow node details
                    wf1 = mock.events[idx_mask][1]
                    assert wf1["1"]["class_type"] == "LoadBackgroundRemovalModel"
                    assert wf1["1"]["inputs"]["bg_removal_name"] == "birefnet.safetensors"
                    assert wf1["3"]["class_type"] == "RemoveBackground"
                    assert wf1["4"]["class_type"] == "GrowMask"

                    wf2 = mock.events[idx_repaint][1]
                    assert wf2["moss_shift"]["inputs"]["shift"] == 4.5
                    assert "moss_slg" not in wf2, "SkipLayerGuidanceDiTSimple must be disabled on Pass 2 so Detail Tweaker works cleanly"
                    assert wf2["7"]["inputs"]["steps"] == 18
                    assert wf2["7"]["inputs"]["cfg"] == 2.4
                    assert wf2["7"]["inputs"]["denoise"] == 0.68
                    lora_nodes = [n["inputs"] for n in wf2.values() if isinstance(n, dict) and n.get("class_type") == "LoraLoaderModelOnly"]
                    assert len(lora_nodes) == 2
                    assert any("detaile_tweaker" in l["lora_name"].lower() and abs(l["strength_model"] - (-0.95)) < 1e-3 for l in lora_nodes)
                    assert any("dayama" in l["lora_name"].lower() and abs(l["strength_model"] - 0.50) < 1e-3 for l in lora_nodes)

                    # Assert center character pixels 100% preserved (error <= 1) & corners replaced by cyan (15, 225, 235)!
                    out_im = Image.open(pdir / "panels" / "p1_1.png").convert("RGB")
                    for pt in ((128, 128), (100, 100), (156, 156), (120, 120)):
                        assert _px_close(out_im.getpixel(pt), orig_im.getpixel(pt), tol=1), (
                            f"Foreground pixel drifted at {pt}: got {out_im.getpixel(pt)}, expected {orig_im.getpixel(pt)}"
                        )
                    for corner in ((8, 8), (248, 8), (8, 248), (248, 248)):
                        assert _px_close(out_im.getpixel(corner), (15, 225, 235), tol=2), (
                            f"Corner background not simplified at {corner}: got {out_im.getpixel(corner)}"
                        )

                    # 2. Rollback to v1 restores exact original artwork!
                    async with session.post(
                        f"{base}/api/workbench/projects/{pid}/panels/p1_1/rollback",
                        json={"version": 1},
                    ) as r_rb:
                        assert r_rb.status == 200, await r_rb.text()
                    _ = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    rb_im = Image.open(pdir / "panels" / "p1_1.png").convert("RGB")
                    assert _px_close(rb_im.getpixel((8, 8)), orig_im.getpixel((8, 8)), tol=0)
                    assert _px_close(rb_im.getpixel((128, 128)), orig_im.getpixel((128, 128)), tol=0)

                    # 3. Smart skip checks: empty mask (<2%) and full mask (>94%) leave panel untouched!
                    before_skip_bytes = (pdir / "panels" / "p1_1.png").read_bytes()
                    for skip_mode, expected_reason in (("empty", "foreground_too_small"), ("full", "foreground_too_large")):
                        mock.mask_mode = skip_mode
                        async with session.post(
                            f"{base}/api/workbench/projects/{pid}/panels/p1_1/bg-dedetail",
                            json={},
                        ) as r_sk:
                            assert r_sk.status == 200
                            sk_body = await r_sk.json()
                        assert sk_body["skipped"] is True
                        assert sk_body["skip_reason"] == expected_reason
                        assert (pdir / "panels" / "p1_1.png").read_bytes() == before_skip_bytes
                        _ = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    mock.mask_mode = "center"

                    # 4. Graceful degradation when bg LoRAs are missing on ComfyUI (Command Bus `panel_bg_dedetail`)
                    mock.available_loras = []
                    mock.bg_color = (20, 210, 180)
                    async with session.post(
                        f"{base}/api/workbench/tools/invoke",
                        json={
                            "name": "panel_bg_dedetail",
                            "arguments": {
                                "project_id": pid,
                                "panel_id": "p1_1",
                                "bg_dedetail_denoise": 0.55,
                                "bg_dedetail_tweaker_strength": -0.75,
                                "bg_dedetail_style_strength": 0.30,
                            },
                            "origin": "ai",
                        },
                    ) as r_cmd:
                        assert r_cmd.status == 200, await r_cmd.text()
                        cmd_body = await r_cmd.json()
                    assert cmd_body["ok"] is True
                    assert cmd_body["result"]["skipped"] is False
                    assert cmd_body["result"]["active_version"] == 3
                    ws_cmd_evt = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    assert ws_cmd_evt["type"] == "scene_patch"
                    assert ws_cmd_evt["data"]["reason"] == "panel_bg_dedetail"
                    cmd_im = Image.open(pdir / "panels" / "p1_1.png").convert("RGB")
                    assert _px_close(cmd_im.getpixel((128, 128)), orig_im.getpixel((128, 128)), tol=1)
                    assert _px_close(cmd_im.getpixel((8, 8)), (20, 210, 180), tol=2)

                    # 5. Step 6 Batch Postprocess `action="bg_dedetail"` recomposes pages + PDF & broadcasts scene_patch
                    mock.available_loras = [r"MOSS\Style\dayama_MOSS_LoKr_v2.safetensors"]
                    mock.bg_color = (10, 240, 250)
                    async with session.post(
                        f"{base}/api/workbench/projects/{pid}/pipeline/postprocess",
                        json={
                            "action": "bg_dedetail",
                            "pages": [1],
                            "bg_dedetail_denoise": 0.60,
                            "bg_dedetail_style_strength": 0.50,
                        },
                    ) as r_pp:
                        assert r_pp.status == 200, await r_pp.text()
                        pp_body = await r_pp.json()
                    assert pp_body["action"] == "bg_dedetail"
                    assert pp_body["affected_panels"] == ["p1_1"]
                    assert pp_body["affected_pages"] == [1]
                    assert pp_body["pdf_url"]
                    assert (pdir / "pages" / f"{pid}.pdf").is_file()
                    ws_pp_evt = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    assert ws_pp_evt["type"] == "scene_patch"
                    assert ws_pp_evt["data"]["reason"] == "postprocess_bg_dedetail"
                    pp_im = Image.open(pdir / "panels" / "p1_1.png").convert("RGB")
                    assert _px_close(pp_im.getpixel((128, 128)), orig_im.getpixel((128, 128)), tol=1)
                    assert _px_close(pp_im.getpixel((248, 248)), (10, 240, 250), tol=2)

                    # 6. Project config persistence + Auto-chain on MOSS-Image panel generation
                    async with session.put(
                        f"{base}/api/workbench/projects/{pid}/config",
                        json={
                            "generation_defaults": {
                                "provider": "comfyui",
                                "architecture": "moss_image",
                                "bg_dedetail_enabled": True,
                                "bg_dedetail_denoise": 0.58,
                                "bg_dedetail_tweaker_strength": -0.80,
                                "bg_dedetail_style_strength": 0.40,
                            }
                        },
                    ) as r_cfg:
                        assert r_cfg.status == 200, await r_cfg.text()
                        cfg_body = await r_cfg.json()
                    assert cfg_body["generation_defaults"]["bg_dedetail_enabled"] is True
                    assert abs(cfg_body["generation_defaults"]["bg_dedetail_denoise"] - 0.58) < 1e-3
                    assert abs(cfg_body["generation_defaults"]["bg_dedetail_tweaker_strength"] - (-0.80)) < 1e-3
                    assert abs(cfg_body["generation_defaults"]["bg_dedetail_style_strength"] - 0.40) < 1e-3
                    _ = await asyncio.wait_for(ws.receive_json(), timeout=5.0)

                    mock.events.clear()
                    mock.bg_color = (30, 200, 245)
                    async with session.post(
                        f"{base}/api/workbench/panels/generate",
                        json={
                            "project_id": pid,
                            "panel_id": "p1_1",
                            "provider": "comfyui",
                            "architecture": "moss_image",
                            "mode": "t2i",
                            "prompt_natural": "anime girl standing in alley",
                            "width": 256,
                            "height": 256,
                        },
                    ) as r_gen:
                        assert r_gen.status == 200, await r_gen.text()
                        gen_body = await r_gen.json()
                    assert gen_body["status"] == "done"
                    gen_kinds = [e[0] for e in mock.events]
                    assert "moss_t2i" in gen_kinds
                    assert "birefnet_mask" in gen_kinds
                    assert "moss_bg_repaint" in gen_kinds
                    auto_im = Image.open(pdir / "panels" / "p1_1.png").convert("RGB")
                    assert _px_close(auto_im.getpixel((128, 128)), orig_im.getpixel((128, 128)), tol=1)
                    assert _px_close(auto_im.getpixel((8, 8)), (30, 200, 245), tol=2)
        finally:
            daemon.stop()
            await mock.stop()

    asyncio.run(_run())


def test_narration_inline_quotes_and_shout_spike_panel_clamp() -> None:
    """Regression test for two real production QA fixes:
    1. Narration boxes with inline quotes (`“...”`) must NEVER be truncated by `layout_vertical_columns`
       or `layout_horizontal_lines`.
    2. Jagged `shout` bubble spikes (1.15x radius) must stay strictly inside `panel_rect` bounds.
    """
    from mangaflow_studio_core.lettering_export import (
        _draw_bubble_on_image,
        layout_horizontal_lines,
        layout_vertical_columns,
        sanitize_bubble_text,
        solve_panel_bubble_layout,
    )

    narration = "调取监控才知道，她从垃圾网站搜来“让主人爱上自己”的泡茶秘方——冰杯遇滚水炸裂。"
    cols = layout_vertical_columns(narration, max_chars_per_col=10, kind="narration")
    joined_v = "".join("".join(c) for c in cols)
    assert "泡茶秘方" in joined_v and "炸裂" in joined_v

    lines = layout_horizontal_lines(narration, max_chars_per_line=14, kind="narration")
    joined_h = "".join(lines)
    assert "泡茶秘方" in joined_h and "炸裂" in joined_h

    # Speech with legitimately paired inner quotes must stay intact, while leaked post-quote prose is still stripped
    assert "时光机" in sanitize_bubble_text("他管那东西叫“时光机”对吧？", kind="speech")
    assert sanitize_bubble_text("修不好的。” 老王叹了口气。", kind="speech") == "修不好的。"

    # Shout bubble near top panel border must clamp so ALL 1.15x spikes stay inside panel_rect!
    panel_rect = [44.0, 200.0, 1152.0, 400.0]
    solved = solve_panel_bubble_layout(
        [{"id": "s1", "kind": "shout", "text": "爱尔莎——！！", "x": 620.0, "y": 210.0, "font_size": 30, "orientation": "vertical"}],
        panel_rect,
        1240.0,
        1754.0,
    )
    assert len(solved) == 1
    sb = solved[0]
    canvas = Image.new("RGB", (1240, 1754), (200, 220, 240))
    _draw_bubble_on_image(canvas, sb, panel_rect)
    # Check pixel row right above panel top border (y=198): must remain completely untouched background color!
    top_strip = [canvas.getpixel((x, 198)) for x in range(400, 840)]
    assert all(px == (200, 220, 240) for px in top_strip), "Shout bubble spike overflowed above panel_rect top border!"


def test_novel_semantic_continuity_engine_and_auditor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end regression test for novel semantic coreference, location tracking,
    carried-character state persistence, and all 5 cross-panel continuity QA checks.
    """
    from mangaflow_studio_core.continuity_engine import audit_manifest_continuity
    from mangaflow_studio_core.offline_planner import build_offline_novel_manifest
    from mangaflow_studio_core.pipeline_steps import run_step_qa_validate

    # 1. Offline semantic planner: Chinese pronoun coreference (`他`/`她`), carried-character persistence & multi-location switching!
    story = (
        "清晨的空轨车厢里，小王独自站在窗边，看着身旁带着新款机器人的上班族。\n"
        "回到公寓客厅，爱尔莎一动不动跪倒在木地板上，短路停机毫无响应。\n"
        "小王心急如焚带着她冲到人人智能总部售后柜台，恳求道：“请帮我修好她！”\n"
        "他跑进地下黑市机修铺，独眼帕克摇头笑道：“当然能修好，只要你有一台时光机。”"
    )
    work_dir = tmp_path / "semantic_plan_proj"
    manifest = build_offline_novel_manifest(
        project_id="semantic_plan_proj",
        title="电路板之爱",
        story_text=story,
        style_preset="full_color_anime",
        pages_count=2,
        work_dir=work_dir,
    )
    # Multiple locations inferred and assigned dynamically (NOT stuck on locations[0]!)
    assert len(manifest.locations) >= 3
    assigned_locs = {pnl.location_id for pnl in manifest.all_panels() if pnl.location_id}
    assert len(assigned_locs) >= 2, f"Expected dynamic multi-location assignment, got: {assigned_locs}"

    # Find the repair panel ("修好她"): Elsa MUST stay in character_ids with shut_down_carried state & continuity hint!
    repair_panels = [pnl for pnl in manifest.all_panels() if "修好" in pnl.beat_summary or "时光机" in pnl.beat_summary]
    assert repair_panels, "Expected repair beat panels"
    elsa_char = next((c for c in manifest.characters if "爱尔莎" in c.name), None)
    assert elsa_char is not None
    assert any(
        elsa_char.id in pnl.character_ids
        and pnl.character_states.get(elsa_char.id) == "shut_down_carried"
        and "NEVER hidden inside a small briefcase" in pnl.prompt_natural
        for pnl in repair_panels
    ), f"Expected carried Elsa continuity state in repair panels: {[(p.id, p.character_ids, p.character_states) for p in repair_panels]}"

    # 2. Continuity Auditor: MUST catch the exact Page-5 discontinuity bugs BEFORE fix and return 0 issues AFTER fix!
    broken_manifest: dict[str, Any] = {
        "project_id": "cont_audit_demo",
        "title": "连贯性校验测试",
        "mode": "novel2manga",
        "language": "zh",
        "style": {"preset": "full_color_anime", "page_width": 1240, "page_height": 1754},
        "characters": [
            {"id": "elsa", "name": "爱尔莎", "gender_tag": "1girl", "role_summary": "女主角，旧型号家庭机器人", "slots": {"head": "white bob hair"}},
            {"id": "xiaowang", "name": "小王（男主·成年）", "gender_tag": "1boy", "role_summary": "男主角小王", "slots": {"head": "dark hair"}},
            {"id": "parker", "name": "独眼帕克", "gender_tag": "1boy", "role_summary": "地下黑市机修师", "slots": {"head": "grey hair, bionic eye"}},
        ],
        "locations": [
            {"id": "loc_home", "name": "公寓客厅"},
            {"id": "loc_hq", "name": "机器人售后总部"},
            {"id": "loc_shop", "name": "地下机修工作室"},
        ],
        "pages": [
            {
                "page": 4,
                "template_id": "full_bleed",
                "panels": [
                    {
                        "id": "p4_4",
                        "page": 4,
                        "index_in_page": 1,
                        "role": "impact",
                        "rect": [44, 44, 1152, 1666],
                        "character_ids": ["elsa", "xiaowang"],
                        "beat_summary": "小王推开家门，木地板上爱尔莎一动不动跪倒，身旁碎裂瓷杯与散落零件。",
                        "prompt_natural": "Xiao Wang bursts in as Elsa lies collapsed motionless on the wooden floor.",
                        "texts": [{"kind": "shout", "speaker": "小王", "text": "爱尔莎——！！"}],
                    }
                ],
            },
            {
                "page": 5,
                "template_id": "balanced_3_portrait_flow",
                "panels": [
                    {
                        "id": "p5_2",
                        "page": 5,
                        "index_in_page": 1,
                        "role": "medium",
                        "rect": [44, 44, 1152, 500],
                        "character_ids": ["xiaowang"],  # Missing elsa!
                        "beat_summary": "总部柜台前，小王紧抱维修箱焦急恳求修好她。",
                        "prompt_natural": "Xiao Wang desperately hugs a heavy protective storage case at the counter.",
                        "texts": [
                            {"kind": "speech", "speaker": "客服", "text": "该型号已停止支持，建议报废换新。"},
                            {"kind": "speech", "speaker": "小王", "text": "你们不懂，一定还有地方能修好她！"},
                        ],
                    },
                    {
                        "id": "p5_3",
                        "page": 5,
                        "index_in_page": 2,
                        "role": "medium",
                        "rect": [44, 580, 1152, 500],
                        "character_ids": ["xiaowang"],  # Missing BOTH parker (speaker!) AND elsa (subject)!
                        "beat_summary": "地下黑市机修铺，独眼帕克摇头苦笑。",
                        "prompt_natural": "Xiao Wang kneels on the floor while Parker shakes his head.",
                        "texts": [{"kind": "speech", "speaker": "独眼帕克", "text": "当然能修好——只要你有一台时光机。"}],
                    },
                    {
                        "id": "p5_4",
                        "page": 5,
                        "index_in_page": 3,
                        "role": "impact",
                        "rect": [44, 1120, 1152, 560],
                        "character_ids": ["parker", "xiaowang"],
                        "beat_summary": "独眼帕克推过绝版 PR3-7150 官方备件盒。",
                        "prompt_natural": "Parker pushes a dusty vintage cardboard box of PR3-7150 spare parts across the counter.",
                        "texts": [{"kind": "speech", "speaker": "独眼帕克", "text": "拿着吧兄弟，绝版备件套组。"}],
                    },
                ],
            },
        ],
    }

    rep_broken = audit_manifest_continuity(broken_manifest)
    codes = {i["code"] for i in rep_broken["issues"]}
    assert rep_broken["ok"] is False
    assert "CONTINUITY_CARRIED_CHAR_AS_PROP" in codes
    assert "CONTINUITY_REFERENCED_CHAR_ABSENT" in codes
    assert "CONTINUITY_PROP_CONTAINER_CONFLICT" in codes
    assert "CONTINUITY_SPEAKER_NOT_IN_CAST" in codes

    # Fix p5_2 & p5_3 (visibly show shut-down Elsa carried in arms & resting on workbench, include parker) -> 0 issues!
    p5_panels = broken_manifest["pages"][1]["panels"]
    p5_panels[0]["character_ids"] = ["xiaowang", "elsa"]
    p5_panels[0]["character_states"] = {"elsa": "shut_down_carried"}
    p5_panels[0]["beat_summary"] = "总部柜台前，小王怀抱休眠停机的爱尔莎焦急恳求修好她。"
    p5_panels[0]["prompt_natural"] = "Xiao Wang cradles motionless powered-off Elsa in his arms at the counter."

    p5_panels[1]["character_ids"] = ["parker", "xiaowang", "elsa"]
    p5_panels[1]["character_states"] = {"elsa": "shut_down_carried"}
    p5_panels[1]["beat_summary"] = "地下黑市机修铺，休眠中的爱尔莎平放在金属维修台上，独眼帕克摇头苦笑。"
    p5_panels[1]["prompt_natural"] = "Motionless powered-off Elsa lies on the metal workbench while Parker shakes his head beside kneeling Xiao Wang."

    rep_fixed = audit_manifest_continuity(broken_manifest)
    assert rep_fixed["ok"] is True, rep_fixed
    assert rep_fixed["issues_count"] == 0

    # 3. Verify live REST endpoint `/api/workbench/projects/{pid}/continuity` + Step 7 QA integration + Command Bus
    projects_dir = tmp_path / "outputs"
    pdir = projects_dir / "cont_audit_demo"
    pdir.mkdir(parents=True)
    # Write the broken manifest first so REST + QA both report the continuity warnings
    p5_panels[0]["character_ids"] = ["xiaowang"]
    p5_panels[0]["character_states"] = {}
    p5_panels[0]["prompt_natural"] = "Xiao Wang hugs a heavy protective storage case."
    (pdir / "manifest.json").write_text(json.dumps(broken_manifest, ensure_ascii=False), encoding="utf-8")

    qa_res = run_step_qa_validate(projects_dir, "cont_audit_demo")
    assert qa_res["continuity_report"]["ok"] is False
    assert any(c["category"] == "continuity" for c in qa_res["checks"])

    async def _check_http() -> None:
        daemon_file = tmp_path / "daemon_cont.json"
        monkeypatch.setattr(event_bus, "DAEMON_FILE", daemon_file)
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            projects_dir=projects_dir,
            mode="desktop",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        headers = {"Authorization": f"Bearer {info['token']}"}
        try:
            async with aiohttp.ClientSession(headers=headers) as session:
                async with session.get(f"{base}/api/workbench/projects/cont_audit_demo/continuity") as r:
                    assert r.status == 200
                    body = await r.json()
                    assert body["ok"] is False
                    assert any(i["code"] == "CONTINUITY_CARRIED_CHAR_AS_PROP" for i in body["issues"])
                async with session.post(
                    f"{base}/api/workbench/tools/invoke",
                    json={"name": "project_audit_continuity", "arguments": {"project_id": "cont_audit_demo"}, "origin": "ai"},
                ) as r2:
                    assert r2.status == 200
                    cmd_body = await r2.json()
                    assert cmd_body["ok"] is True
                    assert cmd_body["result"]["ok"] is False
        finally:
            daemon.stop()

    asyncio.run(_check_http())


def test_panel_style_lock_inheritance_and_drift_audit(tmp_path: Path) -> None:
    """Regression test proving single-panel regeneration NEVER drops locked project style LoRAs,
    sampler/CFG/steps, character references (even without explicit role), or Golden Style Anchor,
    and proving `audit_style_consistency` catches parameter & missing-CharRef drift.
    """
    from mangaflow_studio_core.continuity_engine import audit_style_consistency
    from mangaflow_studio_core.panel_ops import execute_panel_operation

    projects_dir = tmp_path / "outputs"
    pid = "style_lock_proj"
    pdir = projects_dir / pid
    (pdir / "panels").mkdir(parents=True)
    (pdir / "references").mkdir(parents=True)

    char_ref_path = pdir / "references" / "ref_xiaowang.png"
    char_ref_path.write_bytes(_make_png_bytes((200, 180, 160), (960, 640)))
    style_anchor_path = pdir / "panels" / "p1_1.png"
    style_anchor_path.write_bytes(_make_png_bytes((120, 160, 210), (512, 512)))
    p5_2_path = pdir / "panels" / "p5_2.png"
    p5_2_path.write_bytes(_make_png_bytes((90, 90, 90), (512, 512)))

    manifest = {
        "project_id": pid,
        "title": "画风锁定回归测试",
        "mode": "novel2manga",
        "language": "zh",
        "style": {
            "preset": "full_color_anime",
            "page_width": 1240,
            "page_height": 1754,
            "style_reference_paths": [str(style_anchor_path)],
        },
        "characters": [
            {
                "id": "xiaowang",
                "name": "小王",
                "gender_tag": "1boy",
                "slots": {"head": "dark hair"},
                "reference_sheet_path": str(char_ref_path),
            }
        ],
        "locations": [],
        "pages": [
            {
                "page": 1,
                "template_id": "full_bleed",
                "panels": [
                    {
                        "id": "p5_2",
                        "page": 1,
                        "index_in_page": 1,
                        "role": "medium",
                        "rect": [44, 44, 1152, 1666],
                        "character_ids": ["xiaowang"],
                        "image_path": str(p5_2_path),
                        "prompt_natural": "Xiao Wang at counter",
                        "negative_prompt": "gritty western comic, blurry",
                    }
                ],
            }
        ],
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    locked_loras = [
        {"name": r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors", "strength": 0.38, "enabled": True},
        {"name": r"MOSS\Style\Emotional_Watercolor_Moss.safetensors", "strength": 0.42, "enabled": True},
    ]
    wb_meta = {
        "defaults": {
            "provider": "comfyui",
            "architecture": "moss_image",
            "model": "moss_image_sft_int8_convrot.safetensors",
            "clip_name": "qwen3.5_9b_int8_convrot.safetensors",
            "vae_name": "flux2-vae.safetensors",
            "loras": locked_loras,
            "steps": 36,
            "cfg": 3.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "moss_charref_lora": "moss_image_charref_v2.safetensors",
            "moss_charref_strength": 0.90,
            "bg_dedetail_enabled": False,
        },
        "panels": {},
    }
    (pdir / "workbench_meta.json").write_text(json.dumps(wb_meta, ensure_ascii=False), encoding="utf-8")

    # 1. Style drift auditor MUST catch broken empty-LoRA / er_sde / cfg=4.5 / 0-ref panels!
    drifted_meta = {
        **wb_meta,
        "panels": {
            "p5_2": {
                "architecture": "moss_image",
                "loras": [],
                "sampler_name": "er_sde",
                "cfg": 4.5,
                "references": [],
            }
        },
    }
    drift_rep = audit_style_consistency(manifest, drifted_meta)
    drift_codes = {i["code"] for i in drift_rep["issues"]}
    assert drift_rep["ok"] is False
    assert "STYLE_PARAM_DRIFT" in drift_codes
    assert "STYLE_MISSING_CHARREF" in drift_codes

    # 2. Partial execute_panel_operation (only prompt_natural + seed!) MUST inherit locked LoRAs, steps=36, cfg=3.0,
    #    euler, untyped character ref AND project style anchor into ComfyUI workflow!
    captured_workflows: list[dict[str, Any]] = []

    async def _run() -> None:
        class _MossMockServer(MockComfyServer):
            async def _object_info(self, req: web.Request) -> web.Response:
                node = req.match_info["node"]
                if node == "TextEncodeMOSSImageEdit":
                    return web.json_response({"TextEncodeMOSSImageEdit": {"input": {"required": {}}}})
                if node == "FluxKontextImageScale":
                    return web.json_response({"FluxKontextImageScale": {"input": {"required": {}}}})
                if node == "LoraLoaderModelOnly":
                    return web.json_response({
                        "LoraLoaderModelOnly": {
                            "input": {
                                "required": {
                                    "lora_name": [[
                                        r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors",
                                        r"MOSS\Style\Emotional_Watercolor_Moss.safetensors",
                                        "moss_image_charref_v2.safetensors",
                                    ]]
                                }
                            }
                        }
                    })
                return await super()._object_info(req)

        mock = _MossMockServer(fill_color=(140, 175, 220))
        comfy_url = await mock.start()
        try:
            async with aiohttp.ClientSession() as session:
                res = await execute_panel_operation(
                    session=session,
                    projects_dir=projects_dir,
                    comfy_url=comfy_url,
                    payload={
                        "project_id": pid,
                        "panel_id": "p5_2",
                        "mode": "t2i",
                        "prompt_natural": "Xiao Wang pleading gently at counter",
                        "seed": 7777,
                        "moss_allow_style_picture_ref": True,
                        # Intentionally pass untyped ref (no `role` key!) to verify backward-compat character ref acceptance
                        "references": [{"name": "ref_xiaowang", "path": str(char_ref_path)}],
                    },
                )
            assert res["status"] == "done"
            captured_workflows.extend(mock.prompts.values())
        finally:
            await mock.stop()

    asyncio.run(_run())
    assert len(captured_workflows) >= 1
    wf = captured_workflows[-1]
    assert wf["7"]["inputs"]["steps"] == 36
    assert abs(float(wf["7"]["inputs"]["cfg"]) - 3.0) < 1e-3
    assert wf["7"]["inputs"]["sampler_name"] == "euler"
    lora_names = [n["inputs"]["lora_name"] for n in wf.values() if isinstance(n, dict) and n.get("class_type") == "LoraLoaderModelOnly"]
    assert any("MOSS-Image-Anime-LoRA-ComfyUI" in ln for ln in lora_names), lora_names
    assert any("Emotional_Watercolor_Moss" in ln for ln in lora_names), lora_names
    assert any("moss_image_charref_v2" in ln for ln in lora_names), lora_names
    # Both Character Ref (image_0) AND Golden Style Anchor (image_1) attached to TextEncodeMOSSImageEdit!
    assert wf["4"]["class_type"] == "TextEncodeMOSSImageEdit"
    assert "images.image_0" in wf["4"]["inputs"]
    assert "images.image_1" in wf["4"]["inputs"]
    assert "ART STYLE ANCHOR (Picture 2)" in wf["4"]["inputs"]["prompt"]
    # And post-render style consistency audit passes with 0 drift!
    post_wb = json.loads((pdir / "workbench_meta.json").read_text(encoding="utf-8"))
    assert audit_style_consistency(manifest, post_wb)["ok"] is True


def test_wide_panel_aspect_portrait_charref_and_multichar_softening(tmp_path: Path) -> None:
    """Verifies permanent fixes for wide multi-char panel proportion squish, face pixel starvation,
    duplicate turnaround ref injection, and flat-cel texture drift:
      1. `pick_moss_panel_size(1152, 564)` returns exact aspect-matched `(1472, 720)`.
      2. `_prepare_moss_charref_bytes` crops wide 3-view turnarounds to bust (54% closeup / 68% impact)
         while preserving dedicated portrait refs untouched.
      3. `get_panel_generation_params` prefers `ref_<cid>_portrait.png` on impact/medium/closeup and
         blocks stale `active_v.references` from duplicating the old full-body turnaround.
      4. `audit_style_consistency` catches `STYLE_ASPECT_SQUISH` on `1536x640` into `1152x564`.
      5. Multi-char MOSS workflow auto-softens `image_strength` (1.0 -> 0.90) & locks proportions/eye color.
    """
    import io
    from PIL import Image

    from mangaflow_studio_core.continuity_engine import audit_style_consistency
    from mangaflow_studio_core.panel_ops import (
        _prepare_moss_charref_bytes,
        execute_panel_operation,
        pick_moss_panel_size,
    )
    from mangaflow_studio_core.project_service import get_panel_generation_params

    # 1. Exact native aspect-matched wide MOSS size + canonical 1024x1024 on vertical portrait slots (avoid 896x1184 semi-realism!)
    assert pick_moss_panel_size(1152, 564) == (1472, 720)
    assert pick_moss_panel_size(421, 564) == (1024, 1024)
    assert pick_moss_panel_size(591, 563) == (1024, 1024)
    sw, sh = pick_moss_panel_size(717, 564)
    assert sw % 16 == 0 and sh % 16 == 0 and min(sw, sh) >= 704

    projects_dir = tmp_path / "outputs"
    pid = "multichar_fix_proj"
    pdir = projects_dir / pid
    (pdir / "panels").mkdir(parents=True)
    (pdir / "references").mkdir(parents=True)
    (pdir / "history" / "p4_4").mkdir(parents=True)

    # Create a synthetic 3-view turnaround (1264x848) with 3 vertical colored stripes separated by white gutters
    sheet = Image.new("RGB", (1264, 848), (255, 255, 255))
    for x0, col in ((80, (190, 120, 120)), (480, (120, 190, 120)), (900, (120, 120, 190))):
        for y in range(60, 810):
            for x in range(x0, x0 + 260):
                sheet.putpixel((x, y), col)
    elsa_sheet_path = pdir / "references" / "ref_elsa.png"
    sheet.save(elsa_sheet_path, format="PNG")

    xw_sheet_path = pdir / "references" / "ref_xiaowang.png"
    sheet.save(xw_sheet_path, format="PNG")
    xw_portrait_path = pdir / "references" / "ref_xiaowang_portrait.png"
    xw_portrait_path.write_bytes(_make_png_bytes((220, 200, 180), (768, 768)))

    # 2. Verify `_prepare_moss_charref_bytes` behavior
    imp_bytes = _prepare_moss_charref_bytes(str(elsa_sheet_path), panel_role="impact", crop_single=True)
    cls_bytes = _prepare_moss_charref_bytes(str(elsa_sheet_path), panel_role="closeup", crop_single=True)
    prt_bytes = _prepare_moss_charref_bytes(str(xw_portrait_path), panel_role="impact", crop_single=True)
    imp_im = Image.open(io.BytesIO(imp_bytes))
    cls_im = Image.open(io.BytesIO(cls_bytes))
    prt_im = Image.open(io.BytesIO(prt_bytes))
    assert cls_im.height < imp_im.height < 848
    assert prt_im.size == (768, 768)

    # 3. Verify portrait preference + zero duplicate turnaround leak from stale `versions.json`
    (pdir / "panels" / "p4_4.png").write_bytes(_make_png_bytes((50, 60, 80), (1472, 720)))
    (pdir / "history" / "p4_4" / "versions.json").write_text(
        json.dumps([{"version": 1, "references": [str(elsa_sheet_path), str(xw_sheet_path)]}]),
        encoding="utf-8",
    )
    manifest = {
        "project_id": pid,
        "title": "宽格与双人定妆回归测试",
        "mode": "novel2manga",
        "language": "zh",
        "style": {"preset": "full_color_anime", "page_width": 1240, "page_height": 1754},
        "characters": [
            {
                "id": "elsa",
                "name": "爱尔莎",
                "gender_tag": "1girl",
                "slots": {"head": "white bob"},
                "reference_sheet_path": str(elsa_sheet_path),
            },
            {
                "id": "xiaowang",
                "name": "小王",
                "gender_tag": "1boy",
                "slots": {"head": "dark hair"},
                "reference_sheet_path": str(xw_sheet_path),
                "state_reference_paths": {"portrait": str(xw_portrait_path)},
            },
        ],
        "locations": [],
        "pages": [
            {
                "page": 4,
                "template_id": "four_panel_classic",
                "panels": [
                    {
                        "id": "p4_4",
                        "page": 4,
                        "index_in_page": 4,
                        "role": "impact",
                        "rect": [44, 1146, 1152, 564],
                        "gen_size": [1536, 640],
                        "character_ids": ["elsa", "xiaowang"],
                        "image_path": str(pdir / "panels" / "p4_4.png"),
                        "prompt_natural": "Wide doorway scene",
                    }
                ],
            }
        ],
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    wb_meta = {
        "defaults": {
            "provider": "comfyui",
            "architecture": "moss_image",
            "model": "moss_image_sft_int8_convrot.safetensors",
            "clip_name": "qwen3.5_9b_int8_convrot.safetensors",
            "vae_name": "flux2-vae.safetensors",
            "loras": [{"name": r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors", "strength": 0.38, "enabled": True}],
            "steps": 36,
            "cfg": 3.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "moss_image_strength": 1.0,
            "bg_dedetail_enabled": False,
        },
        "panels": {},
    }
    (pdir / "workbench_meta.json").write_text(json.dumps(wb_meta, ensure_ascii=False), encoding="utf-8")

    # 4. `STYLE_ASPECT_SQUISH` MUST fire on cramped 1536x640 into 1152x564, and clear on 1472x720!
    squish_rep = audit_style_consistency(manifest, wb_meta)
    assert any(i["code"] == "STYLE_ASPECT_SQUISH" and i["panel_id"] == "p4_4" for i in squish_rep["issues"])

    manifest["pages"][0]["panels"][0]["gen_size"] = [1472, 720]
    (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    ok_rep = audit_style_consistency(manifest, wb_meta)
    assert not any(i["code"] == "STYLE_ASPECT_SQUISH" for i in ok_rep["issues"])

    gp = get_panel_generation_params(pdir, "p4_4")
    ref_names = [Path(r["path"]).name for r in gp["references"]]
    assert ref_names == ["ref_elsa.png", "ref_xiaowang_portrait.png"], ref_names

    # 5. Multi-char MOSS workflow MUST soften `image_strength` (1.0 -> 0.90) & inject proportion/eye-color lock!
    captured: list[dict[str, Any]] = []

    async def _run() -> None:
        class _MultiCharMock(MockComfyServer):
            async def _object_info(self, req: web.Request) -> web.Response:
                node = req.match_info["node"]
                if node in ("TextEncodeMOSSImageEdit", "FluxKontextImageScale"):
                    return web.json_response({node: {"input": {"required": {}}}})
                if node == "LoraLoaderModelOnly":
                    return web.json_response({
                        "LoraLoaderModelOnly": {
                            "input": {
                                "required": {
                                    "lora_name": [[
                                        r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors",
                                        "moss_image_charref_v2.safetensors",
                                    ]]
                                }
                            }
                        }
                    })
                return await super()._object_info(req)

        mock = _MultiCharMock(fill_color=(120, 140, 180))
        comfy_url = await mock.start()
        try:
            async with aiohttp.ClientSession() as session:
                res = await execute_panel_operation(
                    session=session,
                    projects_dir=projects_dir,
                    comfy_url=comfy_url,
                    payload={
                        "project_id": pid,
                        "panel_id": "p4_4",
                        "mode": "t2i",
                        "use_project_defaults": True,
                        "width": 1472,
                        "height": 720,
                        "seed": 8888,
                        "prompt_natural": "Elsa collapsed on wooden floor while Xiao Wang rushes through doorway",
                    },
                )
            assert res["status"] == "done"
            captured.extend(mock.prompts.values())
        finally:
            await mock.stop()

    asyncio.run(_run())
    wf = captured[-1]
    assert wf["4"]["class_type"] == "TextEncodeMOSSImageEdit"
    assert abs(float(wf["4"]["inputs"]["image_strength"]) - 0.90) < 1e-3
    assert "MULTI-CHARACTER STYLE, COSTUME & PROPORTION LOCK" in wf["4"]["inputs"]["prompt"]
    assert "images.image_0" in wf["4"]["inputs"]
    assert "images.image_1" in wf["4"]["inputs"]
    assert "images.image_2" not in wf["4"]["inputs"]

    # 6. MOSS-Image CharRef-locked masked inpaint (`mode="inpaint"` + `crop_for_masked_inpaint`) MUST activate
    #    TextEncodeMOSSImageEdit + SetLatentNoiseMask, upscale small crop >=768px, and preserve full 1472x720 metadata!
    (pdir / "panels" / "p4_4.png").write_bytes(_make_png_bytes((50, 60, 80), (1472, 720)))
    captured_inpaint: list[dict[str, Any]] = []

    async def _run_inpaint() -> None:
        class _InpaintMock(MockComfyServer):
            async def _object_info(self, req: web.Request) -> web.Response:
                node = req.match_info["node"]
                if node in ("TextEncodeMOSSImageEdit", "FluxKontextImageScale"):
                    return web.json_response({node: {"input": {"required": {}}}})
                if node == "LoraLoaderModelOnly":
                    return web.json_response({
                        "LoraLoaderModelOnly": {
                            "input": {
                                "required": {
                                    "lora_name": [[
                                        r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors",
                                        "moss_image_charref_v2.safetensors",
                                    ]]
                                }
                            }
                        }
                    })
                return await super()._object_info(req)

        mock = _InpaintMock(fill_color=(130, 150, 190))
        comfy_url = await mock.start()
        try:
            mask_img = Image.new("L", (1472, 720), 0)
            for y in range(20, 160):
                for x in range(1140, 1280):
                    mask_img.putpixel((x, y), 255)
            mbuf = io.BytesIO()
            mask_img.save(mbuf, format="PNG")
            import base64
            mask_du = "data:image/png;base64," + base64.b64encode(mbuf.getvalue()).decode("ascii")
            async with aiohttp.ClientSession() as session:
                res = await execute_panel_operation(
                    session=session,
                    projects_dir=projects_dir,
                    comfy_url=comfy_url,
                    payload={
                        "project_id": pid,
                        "panel_id": "p4_4",
                        "mode": "inpaint",
                        "use_project_defaults": True,
                        "mask_image_data_url": mask_du,
                        "inpaint_crop_only": True,
                        "crop_padding": 96,
                        "denoise": 0.70,
                        "references": [{"name": "小王", "role": "character", "path": str(xw_portrait_path)}],
                        "prompt_natural": "Refined mature 26yo face strictly matching Picture 1",
                        "seed": 9999,
                    },
                )
            assert res["status"] == "done"
            captured_inpaint.extend(mock.prompts.values())
        finally:
            await mock.stop()

    asyncio.run(_run_inpaint())
    iwf = captured_inpaint[-1]
    assert iwf["4"]["class_type"] == "TextEncodeMOSSImageEdit"
    assert "images.image_0" in iwf["4"]["inputs"]
    assert iwf["16"]["class_type"] == "SetLatentNoiseMask"
    assert max(iwf["11"]["inputs"]["width"], iwf["11"]["inputs"]["height"]) >= 768
    # Full panel dimensions (1472x720) & full cast preserved after local crop inpaint!
    out_im = Image.open(pdir / "panels" / "p4_4.png")
    assert out_im.size == (1472, 720)
    post_gp = get_panel_generation_params(pdir, "p4_4")
    assert (post_gp["width"], post_gp["height"]) == (1472, 720)
    assert [Path(r["path"]).name for r in post_gp["references"]] == ["ref_elsa.png", "ref_xiaowang_portrait.png"]


def test_cast_aware_wide_layout_and_multichar_costume_lock(tmp_path: Path) -> None:
    """Verifies cast-aware storyboard layout selection, `wide_crowd_4_asymmetric` template,
    `CROWDED_PANEL_LAYOUT` & `MULTICHAR_COSTUME_ANCHOR_MISSING` audits, and 3-char MOSS calibration (0.95).
    """
    from mangaflow.core.models import StyleSpec
    from mangaflow_studio_core.continuity_engine import audit_style_consistency
    from mangaflow_studio_core.offline_planner import (
        _build_costume_anchors_clause,
        materialize_studio_template,
        pick_cast_aware_template,
    )
    from mangaflow_studio_core.panel_ops import execute_panel_operation
    from mangaflow_studio_core.pipeline_steps import list_page_templates

    # 1. Studio wide templates registered & cast-aware picker NEVER crams 3 chars into a narrow box!
    tpl_ids = {t["id"] for t in list_page_templates()}
    assert "wide_crowd_4_asymmetric" in tpl_ids
    assert "wide_group_3_cinematic" in tpl_ids

    st = StyleSpec()
    tid, slots = pick_cast_aware_template([1, 3, 1, 2], page_num=4, is_cover=False, style=st)
    assert len(slots) == 4
    s2 = slots[1]
    usable_w = float(st.page_width - 2 * st.margin)
    assert s2.rect[2] / usable_w >= 0.60, (tid, s2.rect)
    assert s2.rect[2] / float(s2.rect[3]) >= 1.22, (tid, s2.rect)

    # Verify wide_crowd_4_asymmetric exact geometry
    wc_slots = materialize_studio_template("wide_crowd_4_asymmetric", st)
    assert len(wc_slots) == 4
    assert wc_slots[1].rect[2] >= 700 and wc_slots[2].rect[2] <= 440

    # 2. Costume anchor clause helper automatically injects short mini-skirt + knee-up framing
    clause = _build_costume_anchors_clause(
        [
            {"name": "原点v7", "slots": {"signature_anchor": "全息女仆发箍", "lower": "午夜深紫短裙与过膝科技丝袜"}},
            {"name": "老张", "slots": {"signature_anchor": "发光无框AR眼镜", "lower": "藏青西裤"}},
        ],
        role="medium",
    )
    assert "短裙" in clause and "knee-up" in clause.lower()

    # 3. Audit catches CROWDED_PANEL_LAYOUT & MULTICHAR_COSTUME_ANCHOR_MISSING on cramped p4_2, then clears on fixed p4_2!
    projects_dir = tmp_path / "outputs"
    pid = "crowd_costume_proj"
    pdir = projects_dir / pid
    (pdir / "panels").mkdir(parents=True)
    (pdir / "references").mkdir(parents=True)
    for nm in ("ref_laozhang.png", "ref_origin_v7.png", "ref_xiaowang_portrait.png"):
        (pdir / "references" / nm).write_bytes(_make_png_bytes((210, 210, 220), (768, 768)))
    (pdir / "panels" / "p4_2.png").write_bytes(_make_png_bytes((150, 160, 180), (1024, 1024)))

    manifest = {
        "project_id": pid,
        "title": "三人宽格与短裙锁定测试",
        "mode": "novel2manga",
        "language": "zh",
        "style": {"preset": "full_color_anime", "page_width": 1240, "page_height": 1754, "margin": 44},
        "characters": [
            {
                "id": "laozhang",
                "name": "老张",
                "gender_tag": "1boy",
                "slots": {"head": "无框AR眼镜", "upper": "香槟马甲", "lower": "西裤"},
                "reference_sheet_path": str(pdir / "references" / "ref_laozhang.png"),
            },
            {
                "id": "origin_v7",
                "name": "原点v7",
                "gender_tag": "1girl",
                "slots": {
                    "head": "全息女仆发箍",
                    "upper": "珠光白束胸",
                    "lower": "午夜深紫短裙配过膝丝袜",
                    "signature_anchor": "全息女仆发箍 + 午夜深紫短裙",
                },
                "reference_sheet_path": str(pdir / "references" / "ref_origin_v7.png"),
            },
            {
                "id": "xiaowang",
                "name": "小王",
                "gender_tag": "1boy",
                "slots": {"head": "深炭黑短发", "upper": "雾岩灰罩衫"},
                "reference_sheet_path": str(pdir / "references" / "ref_xiaowang_portrait.png"),
            },
        ],
        "locations": [],
        "pages": [
            {
                "page": 4,
                "template_id": "four_panel_classic",
                "panels": [
                    {
                        "id": "p4_2",
                        "page": 4,
                        "index_in_page": 2,
                        "role": "medium",
                        "rect": [605, 555, 591, 563],
                        "gen_size": [1024, 1024],
                        "character_ids": ["laozhang", "origin_v7", "xiaowang"],
                        "image_path": str(pdir / "panels" / "p4_2.png"),
                        "prompt_natural": "Three characters in office pantry; maid android in violet dress.",
                    }
                ],
            }
        ],
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    wb_meta = {
        "defaults": {
            "provider": "comfyui",
            "architecture": "moss_image",
            "model": "moss_image_sft_int8_convrot.safetensors",
            "clip_name": "qwen3.5_9b_int8_convrot.safetensors",
            "vae_name": "flux2-vae.safetensors",
            "loras": [{"name": r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors", "strength": 0.38, "enabled": True}],
            "steps": 36,
            "cfg": 3.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "moss_image_strength": 1.0,
            "bg_dedetail_enabled": False,
        },
        "panels": {},
    }
    (pdir / "workbench_meta.json").write_text(json.dumps(wb_meta, ensure_ascii=False), encoding="utf-8")

    bad_rep = audit_style_consistency(manifest, wb_meta)
    bad_codes = {i["code"] for i in bad_rep["issues"]}
    assert "CROWDED_PANEL_LAYOUT" in bad_codes
    assert "MULTICHAR_COSTUME_ANCHOR_MISSING" in bad_codes

    # Fix layout to widened 717x564 + explicit short mini-skirt & holographic headband anchors!
    manifest["pages"][0]["panels"][0]["rect"] = [479, 539, 717, 564]
    manifest["pages"][0]["panels"][0]["gen_size"] = [1168, 912]
    manifest["pages"][0]["panels"][0]["prompt_natural"] = (
        "Spacious three-quarter knee-up pantry shot: Lao Zhang with AR glasses, Origin v7 wearing holographic maid headband "
        "and short flared midnight-violet mini-skirt with thigh-high stockings, and Xiao Wang."
    )
    (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    good_rep = audit_style_consistency(manifest, wb_meta)
    assert good_rep["ok"] is True, good_rep["issues"]

    # 4. 3-character MOSS render MUST calibrate image_strength to 0.95 & inject STRICT COSTUME & SILHOUETTE FIDELITY!
    captured: list[dict[str, Any]] = []

    async def _run_3char() -> None:
        class _ThreeCharMock(MockComfyServer):
            async def _object_info(self, req: web.Request) -> web.Response:
                node = req.match_info["node"]
                if node in ("TextEncodeMOSSImageEdit", "FluxKontextImageScale"):
                    return web.json_response({node: {"input": {"required": {}}}})
                if node == "LoraLoaderModelOnly":
                    return web.json_response({
                        "LoraLoaderModelOnly": {
                            "input": {
                                "required": {
                                    "lora_name": [[
                                        r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors",
                                        "moss_image_charref_v2.safetensors",
                                    ]]
                                }
                            }
                        }
                    })
                return await super()._object_info(req)

        mock = _ThreeCharMock(fill_color=(140, 150, 175))
        comfy_url = await mock.start()
        try:
            async with aiohttp.ClientSession() as session:
                res = await execute_panel_operation(
                    session=session,
                    projects_dir=projects_dir,
                    comfy_url=comfy_url,
                    payload={
                        "project_id": pid,
                        "panel_id": "p4_2",
                        "mode": "t2i",
                        "use_project_defaults": True,
                        "width": 1168,
                        "height": 912,
                        "seed": 7777,
                    },
                )
            assert res["status"] == "done"
            captured.extend(mock.prompts.values())
        finally:
            await mock.stop()

    asyncio.run(_run_3char())
    wf = captured[-1]
    assert wf["4"]["class_type"] == "TextEncodeMOSSImageEdit"
    assert abs(float(wf["4"]["inputs"]["image_strength"]) - 0.95) < 1e-3
    assert "STRICT COSTUME & SILHOUETTE FIDELITY" in wf["4"]["inputs"]["prompt"]
    assert all(f"images.image_{k}" in wf["4"]["inputs"] for k in (0, 1, 2))


def test_dialogue_gaze_blocking_and_holographic_material_profile(tmp_path: Path) -> None:
    """Verifies permanent fixes for camera-staring multi-char dialogue panels & holographic material flattening:
      1. Multi-char MOSS workflow injects DIALOGUE EYE-LINE & INTERACTION LOCK + negative `looking at viewer`
         and HOLOGRAPHIC MATERIAL CONTRAST PRESERVATION when sci-fi holographic cues exist.
      2. `material_profile="holographic_gloss"` on masked CharRef inpaint automatically lowers watercolor LoRA
         (<= 0.10) ONLY during the local polish pass while preserving locked project LoRAs in workbench_meta.json!
      3. `audit_style_consistency` catches `DIALOGUE_GAZE_CAMERA_RISK` on dialogue panels lacking gaze blocking.
      4. Offline prompt translator emits three-quarter conversational blocking + holographic sheen preservation.
    """
    import base64
    import io
    from PIL import Image

    from mangaflow_studio_core.continuity_engine import audit_style_consistency
    from mangaflow_studio_core.offline_planner import _translate_scene_to_visual_prompt
    from mangaflow_studio_core.panel_ops import execute_panel_operation

    # 1. Offline prompt translator emits conversational blocking & holographic preservation
    nat, _dan = _translate_scene_to_visual_prompt(
        "老张炫耀着原点v7对小王说。",
        "medium",
        ["老张", "原点v7", "小王"],
        False,
        char_objs=[
            {"name": "原点v7", "slots": {"signature_anchor": "发光霓虹青全息女仆发箍", "lower": "午夜深紫短裙"}},
            {"name": "小王", "slots": {"signature_anchor": "雾岩灰罩衫"}},
        ],
    )
    assert "Three-quarter conversational blocking" in nat
    assert "translucent glowing holographic" in nat

    projects_dir = tmp_path / "outputs"
    pid = "gaze_holo_proj"
    pdir = projects_dir / pid
    (pdir / "panels").mkdir(parents=True)
    (pdir / "references").mkdir(parents=True)
    for nm in ("ref_laozhang.png", "ref_origin_v7.png"):
        (pdir / "references" / nm).write_bytes(_make_png_bytes((210, 215, 225), (768, 768)))
    (pdir / "panels" / "p4_2.png").write_bytes(_make_png_bytes((140, 155, 175), (1168, 912)))

    manifest = {
        "project_id": pid,
        "title": "视线交互与全息材质测试",
        "mode": "novel2manga",
        "language": "zh",
        "style": {"preset": "full_color_anime", "page_width": 1240, "page_height": 1754, "margin": 44},
        "characters": [
            {
                "id": "laozhang",
                "name": "老张",
                "gender_tag": "1boy",
                "slots": {"head": "AR眼镜", "upper": "马甲"},
                "reference_sheet_path": str(pdir / "references" / "ref_laozhang.png"),
            },
            {
                "id": "origin_v7",
                "name": "原点v7",
                "gender_tag": "1girl",
                "slots": {"head": "全息女仆发箍", "lower": "短裙"},
                "reference_sheet_path": str(pdir / "references" / "ref_origin_v7.png"),
            },
        ],
        "locations": [],
        "pages": [
            {
                "page": 4,
                "template_id": "wide_crowd_4_asymmetric",
                "panels": [
                    {
                        "id": "p4_2",
                        "page": 4,
                        "index_in_page": 2,
                        "role": "medium",
                        "gaze_direction": "looking at viewer",
                        "rect": [479, 539, 717, 564],
                        "gen_size": [1168, 912],
                        "character_ids": ["laozhang", "origin_v7"],
                        "image_path": str(pdir / "panels" / "p4_2.png"),
                        "prompt_natural": "Lao Zhang and Origin v7 standing in pantry wearing short mini-skirt and holographic headband.",
                        "texts": [{"kind": "speech", "speaker": "老张", "text": "快看原点v7！"}],
                    }
                ],
            }
        ],
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    locked_loras = [
        {"name": r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors", "strength": 0.38, "enabled": True},
        {"name": r"MOSS\Style\Emotional_Watercolor_Moss.safetensors", "strength": 0.42, "enabled": True},
    ]
    wb_meta = {
        "defaults": {
            "provider": "comfyui",
            "architecture": "moss_image",
            "model": "moss_image_sft_int8_convrot.safetensors",
            "clip_name": "qwen3.5_9b_int8_convrot.safetensors",
            "vae_name": "flux2-vae.safetensors",
            "loras": locked_loras,
            "steps": 36,
            "cfg": 3.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "bg_dedetail_enabled": False,
        },
        "panels": {},
    }
    (pdir / "workbench_meta.json").write_text(json.dumps(wb_meta, ensure_ascii=False), encoding="utf-8")

    # 2. Auditor MUST flag DIALOGUE_GAZE_CAMERA_RISK when staring at viewer, then clear once inter-character gaze is set!
    rep_bad = audit_style_consistency(manifest, wb_meta)
    assert any(i["code"] == "DIALOGUE_GAZE_CAMERA_RISK" for i in rep_bad["issues"])

    manifest["pages"][0]["panels"][0]["gaze_direction"] = "looking at another"
    manifest["pages"][0]["panels"][0]["prompt_natural"] = (
        "Lao Zhang turned leftward looking at Xiao Wang, Origin v7 wearing translucent glowing holographic maid headband "
        "and short mini-skirt angled leftward smiling at Xiao Wang."
    )
    (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    rep_ok = audit_style_consistency(manifest, wb_meta)
    assert rep_ok["ok"] is True, rep_ok["issues"]

    # 3. Verify Pass 1 T2I gaze lock + negative suppression AND Pass 2 `material_profile="holographic_gloss"` LoRA tuning!
    captured: list[dict[str, Any]] = []

    async def _run() -> None:
        class _GazeHoloMock(MockComfyServer):
            async def _object_info(self, req: web.Request) -> web.Response:
                node = req.match_info["node"]
                if node in ("TextEncodeMOSSImageEdit", "FluxKontextImageScale"):
                    return web.json_response({node: {"input": {"required": {}}}})
                if node == "LoraLoaderModelOnly":
                    return web.json_response({
                        "LoraLoaderModelOnly": {
                            "input": {
                                "required": {
                                    "lora_name": [[
                                        r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors",
                                        r"MOSS\Style\Emotional_Watercolor_Moss.safetensors",
                                        "moss_image_charref_v2.safetensors",
                                    ]]
                                }
                            }
                        }
                    })
                return await super()._object_info(req)

        mock = _GazeHoloMock(fill_color=(140, 165, 190))
        comfy_url = await mock.start()
        try:
            async with aiohttp.ClientSession() as session:
                r1 = await execute_panel_operation(
                    session=session,
                    projects_dir=projects_dir,
                    comfy_url=comfy_url,
                    payload={
                        "project_id": pid,
                        "panel_id": "p4_2",
                        "mode": "t2i",
                        "use_project_defaults": True,
                        "width": 1168,
                        "height": 912,
                        "seed": 4242,
                    },
                )
                assert r1["status"] == "done"
                # Restore full 1168x912 PNG before testing local holographic_gloss inpaint
                (pdir / "panels" / "p4_2.png").write_bytes(_make_png_bytes((140, 155, 175), (1168, 912)))
                mask = Image.new("L", (1168, 912), 0)
                for y in range(60, 760):
                    for x in range(360, 740):
                        mask.putpixel((x, y), 255)
                mb = io.BytesIO()
                mask.save(mb, format="PNG")
                mask_du = "data:image/png;base64," + base64.b64encode(mb.getvalue()).decode("ascii")
                r2 = await execute_panel_operation(
                    session=session,
                    projects_dir=projects_dir,
                    comfy_url=comfy_url,
                    payload={
                        "project_id": pid,
                        "panel_id": "p4_2",
                        "mode": "inpaint",
                        "use_project_defaults": True,
                        "material_profile": "holographic_gloss",
                        "mask_image_data_url": mask_du,
                        "inpaint_crop_only": True,
                        "denoise": 0.45,
                        "references": [{"name": "原点v7", "role": "character", "path": str(pdir / "references" / "ref_origin_v7.png")}],
                        "prompt_natural": "Crystal-clear translucent glowing cyan holographic lace and pearlescent gloss sheen",
                        "seed": 4243,
                    },
                )
                assert r2["status"] == "done"
            captured.extend(mock.prompts.values())
        finally:
            await mock.stop()

    asyncio.run(_run())
    assert len(captured) == 2
    wf_t2i, wf_holo = captured[0], captured[1]
    # Pass 1 T2I checks
    assert "DIALOGUE EYE-LINE & INTERACTION LOCK" in wf_t2i["4"]["inputs"]["prompt"]
    assert "HOLOGRAPHIC MATERIAL CONTRAST PRESERVATION" in wf_t2i["4"]["inputs"]["prompt"]
    assert "looking at viewer" in wf_t2i["5"]["inputs"]["prompt"].lower()
    # Pass 2 `holographic_gloss` inpaint checks: watercolor LoRA dialed down <= 0.10, anime >= 0.45!
    holo_loras = {
        n["inputs"]["lora_name"]: float(n["inputs"]["strength_model"])
        for n in wf_holo.values()
        if isinstance(n, dict) and n.get("class_type") == "LoraLoaderModelOnly"
    }
    wc_key = next(k for k in holo_loras if "Watercolor" in k)
    an_key = next(k for k in holo_loras if "Anime" in k)
    assert holo_loras[wc_key] <= 0.10 + 1e-3
    assert holo_loras[an_key] >= 0.45 - 1e-3
    # And locked project LoRAs remain untouched in workbench_meta.json (0 style drift!)
    post_wb = json.loads((pdir / "workbench_meta.json").read_text(encoding="utf-8"))
    assert audit_style_consistency(manifest, post_wb)["ok"] is True


def test_same_scene_background_and_lighting_continuity(tmp_path: Path) -> None:
    """Verifies permanent same-scene lighting/background continuity enforcement:
      1. `audit_style_consistency` catches `SCENE_LIGHTING_DRIFT` when adjacent same-location panels
         jump from dark pre-dawn / tungsten lamp (`p6_2`) to bright daylight (`p6_3`), and clears once unified.
      2. `execute_panel_operation(..., scene_environment_lock=...)` injects `CONTINUOUS SCENE & LIGHTING LOCK:`
         into MOSS-Image prompts.
      3. `_translate_scene_to_visual_prompt` carries `scene_env_lock` into continuous panels.
    """
    from mangaflow_studio_core.continuity_engine import audit_style_consistency
    from mangaflow_studio_core.offline_planner import _translate_scene_to_visual_prompt
    from mangaflow_studio_core.panel_ops import execute_panel_operation

    nat, _dan = _translate_scene_to_visual_prompt(
        "爱尔莎站起身机械微笑。",
        "medium",
        ["爱尔莎"],
        False,
        scene_env_lock="旧公寓：暗靛蓝黎明前天色与暖琥珀台灯",
    )
    assert "Continuous scene & lighting anchor: 旧公寓：暗靛蓝黎明前天色与暖琥珀台灯." in nat

    projects_dir = tmp_path / "outputs"
    pid = "scene_cont_proj"
    pdir = projects_dir / pid
    (pdir / "panels").mkdir(parents=True)
    (pdir / "references").mkdir(parents=True)
    elsa_ref = pdir / "references" / "ref_elsa.png"
    elsa_ref.write_bytes(_make_png_bytes((225, 225, 235), (768, 768)))
    for fn in ("p6_2.png", "p6_3.png"):
        (pdir / "panels" / fn).write_bytes(_make_png_bytes((70, 80, 110), (1024, 1024)))

    manifest = {
        "project_id": pid,
        "title": "同场景光影连贯测试",
        "mode": "novel2manga",
        "language": "zh",
        "style": {"preset": "full_color_anime", "page_width": 1240, "page_height": 1754, "margin": 44},
        "characters": [
            {
                "id": "elsa",
                "name": "爱尔莎",
                "gender_tag": "1girl",
                "slots": {"head": "white bob"},
                "reference_sheet_path": str(elsa_ref),
            }
        ],
        "locations": [
            {
                "id": "loc_apartment",
                "name": "旧公寓",
                "time_of_day": "night",
                "lighting": "warm tungsten desk lamp against dark pre-dawn indigo window",
                "architecture_and_props": "cluttered wooden repair workbench",
            }
        ],
        "pages": [
            {
                "page": 6,
                "template_id": "wide_crowd_4_asymmetric",
                "panels": [
                    {
                        "id": "p6_2",
                        "page": 6,
                        "index_in_page": 2,
                        "role": "medium",
                        "location_id": "loc_apartment",
                        "rect": [479, 539, 717, 564],
                        "gen_size": [1168, 912],
                        "character_ids": ["elsa"],
                        "beat_summary": "黎明前修好爱尔莎按下开机键。",
                        "prompt_natural": "Dim apartment at pre-dawn twilight with warm tungsten desk lamp glowing on workbench.",
                    },
                    {
                        "id": "p6_3",
                        "page": 6,
                        "index_in_page": 3,
                        "role": "medium",
                        "location_id": "loc_apartment",
                        "rect": [44, 539, 421, 564],
                        "gen_size": [1024, 1024],
                        "character_ids": ["elsa"],
                        "beat_summary": "爱尔莎开机报出人格芯片未检出。",
                        "prompt_natural": "Bright sunny morning sunbeams streaming through large glass doors into bright white living room.",
                    },
                ],
            }
        ],
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    wb_meta = {
        "defaults": {
            "provider": "comfyui",
            "architecture": "moss_image",
            "model": "moss_image_sft_int8_convrot.safetensors",
            "clip_name": "qwen3.5_9b_int8_convrot.safetensors",
            "vae_name": "flux2-vae.safetensors",
            "loras": [{"name": r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors", "strength": 0.38, "enabled": True}],
            "steps": 36,
            "cfg": 3.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "bg_dedetail_enabled": False,
        },
        "panels": {},
    }
    (pdir / "workbench_meta.json").write_text(json.dumps(wb_meta, ensure_ascii=False), encoding="utf-8")

    bad_rep = audit_style_consistency(manifest, wb_meta)
    assert any(i["code"] == "SCENE_LIGHTING_DRIFT" and i["panel_id"] == "p6_3" for i in bad_rep["issues"])

    # Unify p6_3 to the exact same pre-dawn tungsten lamp apartment -> 0 issues!
    manifest["pages"][0]["panels"][1]["prompt_natural"] = (
        "Same dim apartment at pre-dawn twilight with warm tungsten desk lamp glowing on cluttered repair workbench."
    )
    (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    ok_rep = audit_style_consistency(manifest, wb_meta)
    assert ok_rep["ok"] is True, ok_rep["issues"]

    # Verify `scene_environment_lock` reaches MOSS workflow prompt + solo 2D anime anti-semirealism negative guard!
    captured: list[dict[str, Any]] = []

    async def _run() -> None:
        class _SceneLockMock(MockComfyServer):
            async def _object_info(self, req: web.Request) -> web.Response:
                node = req.match_info["node"]
                if node in ("TextEncodeMOSSImageEdit", "FluxKontextImageScale"):
                    return web.json_response({node: {"input": {"required": {}}}})
                if node == "LoraLoaderModelOnly":
                    return web.json_response({
                        "LoraLoaderModelOnly": {
                            "input": {
                                "required": {
                                    "lora_name": [[
                                        r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors",
                                        "moss_image_charref_v2.safetensors",
                                    ]]
                                }
                            }
                        }
                    })
                return await super()._object_info(req)

        mock = _SceneLockMock(fill_color=(80, 95, 130))
        comfy_url = await mock.start()
        try:
            async with aiohttp.ClientSession() as session:
                res = await execute_panel_operation(
                    session=session,
                    projects_dir=projects_dir,
                    comfy_url=comfy_url,
                    payload={
                        "project_id": pid,
                        "panel_id": "p6_3",
                        "mode": "t2i",
                        "use_project_defaults": True,
                        "width": 1024,
                        "height": 1024,
                        "scene_environment_lock": "Dim apartment at indigo pre-dawn with warm amber tungsten desk lamp",
                        "prompt_natural": "2D anime manga shot of Elsa standing beside the repair workbench.",
                        "seed": 6666,
                    },
                )
            assert res["status"] == "done"
            captured.extend(mock.prompts.values())
        finally:
            await mock.stop()

    asyncio.run(_run())
    wf = captured[-1]
    assert "CONTINUOUS SCENE & LIGHTING LOCK: Dim apartment at indigo pre-dawn" in wf["4"]["inputs"]["prompt"]
    assert "semi-realistic" in wf["5"]["inputs"]["prompt"].lower()


def test_refine_panel_character_face_upscales_and_preserves_panel_meta(tmp_path: Path) -> None:
    """CharRef FaceDetailer (`refine_panel_character_face`) auto-selects portrait ref, upscales small distant
    faces (`>=768px` / `1024px`) with generous shoulder/collar context, clamps unsafe denoise <=0.75,
    wires `TextEncodeMOSSImageEdit + SetLatentNoiseMask`, and preserves full panel dimensions & cast metadata."""
    from mangaflow_studio_core.panel_ops import refine_panel_character_face
    from mangaflow_studio_core.project_service import load_workbench_meta

    projects_dir = tmp_path / "projects"
    pid = "face_detailer_test"
    pdir = projects_dir / pid
    (pdir / "panels").mkdir(parents=True)
    (pdir / "references").mkdir(parents=True)

    # Full-body wide shot (1456x736) where Xiao Wang's head is tiny (114x120) -> only ~3x4 latent tokens in Pass 1!
    panel_img = pdir / "panels" / "p6_4.png"
    Image.new("RGB", (1456, 736), (34, 40, 56)).save(panel_img, "PNG")
    sheet_xw = pdir / "references" / "ref_xiaowang.png"
    portrait_xw = pdir / "references" / "ref_xiaowang_portrait.png"
    sheet_elsa = pdir / "references" / "ref_elsa.png"
    Image.new("RGB", (1264, 848), (220, 210, 200)).save(sheet_xw, "PNG")
    Image.new("RGB", (768, 768), (235, 225, 215)).save(portrait_xw, "PNG")
    Image.new("RGB", (1264, 848), (240, 240, 245)).save(sheet_elsa, "PNG")

    manifest = {
        "project_id": pid,
        "title": "FaceDetailer Test",
        "characters": [
            {
                "id": "xiaowang",
                "name": "小王",
                "reference_sheet_path": str(sheet_xw),
                "state_reference_paths": {"portrait": str(portrait_xw)},
            },
            {
                "id": "elsa",
                "name": "爱尔莎",
                "reference_sheet_path": str(sheet_elsa),
            },
        ],
        "locations": [],
        "pages": [
            {
                "page": 6,
                "panels": [
                    {
                        "id": "p6_4",
                        "page": 6,
                        "index_in_page": 4,
                        "role": "impact",
                        "rect": [44, 1117, 1152, 564],
                        "gen_size": [1456, 736],
                        "character_ids": ["elsa", "xiaowang"],
                        "image_path": str(panel_img),
                        "prompt_natural": "Full-body wide shot of Elsa left and Xiao Wang right in dim apartment.",
                    }
                ],
            }
        ],
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    full_cast_refs = [
        {"name": "爱尔莎", "role": "character", "path": str(sheet_elsa)},
        {"name": "小王", "role": "character", "path": str(portrait_xw)},
    ]
    wb_meta = {
        "defaults": {
            "provider": "comfyui",
            "architecture": "moss_image",
            "model": "moss_image_sft_int8_convrot.safetensors",
            "clip_name": "qwen3.5_9b_int8_convrot.safetensors",
            "vae_name": "flux2-vae.safetensors",
            "loras": [{"name": r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors", "strength": 0.38, "enabled": True}],
            "steps": 36,
            "cfg": 3.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "bg_dedetail_enabled": False,
        },
        "panels": {
            "p6_4": {
                "width": 1456,
                "height": 736,
                "prompt_natural": "Full-body wide shot of Elsa left and Xiao Wang right in dim apartment.",
                "references": full_cast_refs,
            }
        },
    }
    (pdir / "workbench_meta.json").write_text(json.dumps(wb_meta, ensure_ascii=False), encoding="utf-8")

    captured: list[dict[str, Any]] = []
    res_holder: dict[str, Any] = {}

    async def _run() -> None:
        class _FaceDetailerMock(MockComfyServer):
            async def _object_info(self, req: web.Request) -> web.Response:
                node = req.match_info["node"]
                if node in ("TextEncodeMOSSImageEdit", "FluxKontextImageScale"):
                    return web.json_response({node: {"input": {"required": {}}}})
                if node == "LoraLoaderModelOnly":
                    return web.json_response({
                        "LoraLoaderModelOnly": {
                            "input": {
                                "required": {
                                    "lora_name": [[
                                        r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors",
                                        "moss_image_charref_v2.safetensors",
                                    ]]
                                }
                            }
                        }
                    })
                return await super()._object_info(req)

        mock = _FaceDetailerMock(fill_color=(180, 150, 130))
        comfy_url = await mock.start()
        try:
            async with aiohttp.ClientSession() as session:
                res = await refine_panel_character_face(
                    session=session,
                    projects_dir=projects_dir,
                    project_id=pid,
                    panel_id="p6_4",
                    char_id="xiaowang",
                    head_bbox=(970, 8, 1084, 128),
                    comfy_url=comfy_url,
                    expression_hint="clean masculine anime jawline staring leftward in quiet disbelief",
                    extra_negative="asymmetric eyes, square jaw, blocky chin",
                    denoise=0.95,  # intentionally unsafe high denoise -> must clamp to <=0.75!
                    seed=60648,
                )
            res_holder.update(res)
            captured.extend(mock.prompts.values())
        finally:
            await mock.stop()

    asyncio.run(_run())

    assert res_holder["status"] == "done"
    assert res_holder["width"] == 1456 and res_holder["height"] == 736
    fd = res_holder["face_detailer"]
    assert Path(fd["ref_path"]).name == "ref_xiaowang_portrait.png"
    assert fd["crop_padding"] == int(round(120 * 1.45))  # generous shoulder/collar context
    assert max(fd["upscaled_size"]) == 1024  # upscaled high-res patch
    assert fd["upscaled_head_px"][0] >= 220  # >2x head resolution in latent space
    assert fd["denoise"] == 0.75  # clamped for scale safety!

    # ComfyUI workflow must wire CharRef TextEncodeMOSSImageEdit + SetLatentNoiseMask at upscaled crop size
    wf = captured[-1]
    assert wf["4"]["class_type"] == "TextEncodeMOSSImageEdit"
    assert "16" in wf and wf["16"]["class_type"] == "SetLatentNoiseMask"
    assert wf["7"]["inputs"]["denoise"] == 0.75
    assert wf["11"]["inputs"]["width"] == fd["upscaled_size"][0]
    assert wf["11"]["inputs"]["height"] == fd["upscaled_size"][1]
    # Style Lock v2 Male Gender Shield preserves safe extra_negative while stripping anti-masculine `square jaw` & injecting `feminine face`!
    neg_prompt_l = wf["5"]["inputs"]["prompt"].lower()
    assert "asymmetric eyes" in neg_prompt_l
    assert "square jaw" not in neg_prompt_l
    assert "feminine face" in neg_prompt_l
    assert "face_detailer(" not in wf["4"]["inputs"]["prompt"].lower()

    # Final saved panel stays 1456x736 & workbench_meta preserves full panel cast + original prompt!
    with Image.open(panel_img) as final_im:
        assert final_im.size == (1456, 736)
    saved_meta = load_workbench_meta(pdir)["panels"]["p6_4"]
    assert saved_meta["width"] == 1456 and saved_meta["height"] == 736
    assert len(saved_meta["references"]) == 2
    assert "Full-body wide shot of Elsa left and Xiao Wang right" in saved_meta["prompt_natural"]


def test_pacing_director_templates_audits_and_mood_rendering(tmp_path: Path) -> None:
    """Verifies Step 2.5 Adaptation & Pacing Director, 4 new rhythm templates (`psych_5_montage`,
    `bridge_3_passage`, `finale_2_spread_impact`, `dialogue_6_beat`), 3 pacing/transition audits
    (`PACING_OVERCOMPRESSED`, `PSYCHOLOGICAL_BREATH_MISSING`, `ABRUPT_TIME_SKIP_NO_BRIDGE`),
    and flashback/time-bridge page mood + translucent `thought` inner monologue compositing."""
    from mangaflow_studio_core.continuity_engine import audit_style_consistency
    from mangaflow_studio_core.lettering_export import render_scene_page_image
    from mangaflow_studio_core.offline_planner import build_adaptation_outline, materialize_studio_template
    from mangaflow_studio_core.pipeline_steps import list_page_templates, run_step_adaptation_outline
    from mangaflow_studio_core.project_service import resolve_project_asset
    from mangaflow_studio_core.scene_store import load_page_scene

    # 1. Verify all 4 new rhythm templates are listed and materialize cleanly
    tpl_ids = {t["id"] for t in list_page_templates()}
    for tid in ("psych_5_montage", "bridge_3_passage", "finale_2_spread_impact", "dialogue_6_beat"):
        assert tid in tpl_ids
    style = {"page_width": 1240, "page_height": 1754, "margin": 44, "tier_gutter": 28, "col_gutter": 14, "reading_direction": "rtl", "color_mode": "full_color"}
    assert len(materialize_studio_template("psych_5_montage", style)) == 5
    assert len(materialize_studio_template("bridge_3_passage", style)) == 3
    assert len(materialize_studio_template("finale_2_spread_impact", style)) == 2
    assert len(materialize_studio_template("dialogue_6_beat", style)) == 6
    assert all(s.rect[2] >= 470 for s in materialize_studio_template("psych_5_montage", style))

    # 2. Verify Step 2.5 adaptation pacing outline computes multi-act budget & detects time bridge
    long_story = (
        ("他沉默地回忆起小时候与爱尔莎在旧宅草地上的午后，泪水在眼眶里打转。内心既懊悔又怀念那段往事。\n" * 65)
        + "五十年后，在科学最高奖的礼堂舞台上，白发苍苍的首席科学家缓缓念完这封过期的遗书，唤醒了沉睡半个世纪的爱尔莎。\n"
    )
    outline = build_adaptation_outline(long_story, title="电路板之爱")
    assert outline["total_pages"] >= 6
    assert any(a["requires_transition_bridge"] for a in outline["acts"])
    assert any("bridge_3_passage" in a["recommended_templates"] for a in outline["acts"])

    # 3. Verify all 3 pacing/transition audits catch an over-compressed jump-cut 4-page manifest
    projects_dir = tmp_path / "projects"
    pid = "pacing_audit_test"
    pdir = projects_dir / pid
    (pdir / "panels").mkdir(parents=True)
    (pdir / "references").mkdir(parents=True)
    ref_xw = pdir / "references" / "ref_xiaowang.png"
    ref_el = pdir / "references" / "ref_xiaowang_elder.png"
    Image.new("RGB", (768, 768), (220, 220, 220)).save(ref_xw, "PNG")
    Image.new("RGB", (768, 768), (200, 200, 210)).save(ref_el, "PNG")

    def _pnl(pid_s: str, pg: int, idx: int, loc: str, chars: list[str], beat: str, text: str, kind: str = "speech", role: str = "medium") -> dict[str, Any]:
        return {
            "id": pid_s,
            "page": pg,
            "index_in_page": idx,
            "role": role,
            "rect": [44, 44, 1152, 560],
            "gen_size": [1456, 736],
            "location_id": loc,
            "character_ids": chars,
            "beat_summary": beat,
            "prompt_natural": "Modern 2025 2D anime scene facing rightward talking naturally in dim apartment.",
            "texts": ([{"kind": kind, "speaker": "小王", "text": text, "pos": [0.8, 0.2]}] if text else []),
        }

    bad_manifest = {
        "project_id": pid,
        "title": "过压缩测试",
        "style": style,
        "source_story": long_story,  # >2200 chars squeezed into 4 pages -> >520 chars/page!
        "characters": [
            {"id": "xiaowang", "name": "小王", "reference_sheet_path": str(ref_xw)},
            {"id": "xiaowang_elder", "name": "暮年小王", "reference_sheet_path": str(ref_el)},
        ],
        "locations": [{"id": "loc_meadow", "name": "草地"}, {"id": "loc_stage", "name": "礼堂"}],
        "pages": [
            {"page": 1, "template_id": "wide_crowd_4_asymmetric", "panels": [_pnl("p1_1", 1, 1, "loc_meadow", ["xiaowang"], "开场对话", "对话一")]},
            {"page": 2, "template_id": "wide_crowd_4_asymmetric", "panels": [_pnl("p2_1", 2, 1, "loc_meadow", ["xiaowang"], "继续对话", "对话二")]},
            {"page": 3, "template_id": "wide_crowd_4_asymmetric", "panels": [_pnl("p3_1", 3, 1, "loc_meadow", ["xiaowang"], "再对话", "对话三")]},
            {
                "page": 4,
                "template_id": "wide_crowd_4_asymmetric",
                "panels": [
                    _pnl("p4_1", 4, 1, "loc_meadow", ["xiaowang"], "青年小王在草地听完遗书", "我会永远记住。"),
                    _pnl("p4_2", 4, 2, "loc_stage", ["xiaowang_elder"], "五十年后礼堂舞台重启爱尔莎", "五十年后，终于等到今天。"),
                ],
            },
        ],
    }
    wb_meta = {"defaults": {"architecture": "moss_image", "loras": []}, "panels": {}}
    bad_rep = audit_style_consistency(bad_manifest, wb_meta)
    bad_codes = {i["code"] for i in bad_rep["issues"]}
    assert "PACING_OVERCOMPRESSED" in bad_codes
    assert "PSYCHOLOGICAL_BREATH_MISSING" in bad_codes
    assert "ABRUPT_TIME_SKIP_NO_BRIDGE" in bad_codes

    # 4. Verify Step 2.5 persists outline & flashback/time-bridge page moods render dark gutters + soft thought pill!
    (pdir / "manifest.json").write_text(json.dumps(bad_manifest, ensure_ascii=False), encoding="utf-8")
    (pdir / "workbench_meta.json").write_text(json.dumps(wb_meta, ensure_ascii=False), encoding="utf-8")
    step_res = run_step_adaptation_outline(projects_dir, pid)
    assert step_res["recommended_pages"] >= 6
    saved_m = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
    assert "adaptation_outline" in saved_m["metadata"]

    # Render a flashback page (dark charcoal gutter) & time_bridge page (twilight slate gutter) with soft thought monologue
    p_art = pdir / "panels" / "p1_1.png"
    Image.new("RGB", (1152, 560), (90, 120, 165)).save(p_art, "PNG")
    saved_m["pages"][0]["page_mood"] = "flashback"
    saved_m["pages"][0]["panels"][0]["image_path"] = str(p_art)
    saved_m["pages"][0]["panels"][0]["texts"] = [
        {"kind": "thought", "speaker": "小王", "text": "我只是想知道，她还爱不爱我。", "pos": [0.80, 0.28], "font_size": 20}
    ]
    (pdir / "manifest.json").write_text(json.dumps(saved_m, ensure_ascii=False), encoding="utf-8")
    sc1 = load_page_scene(projects_dir, pid, 1, refresh_panels=True)
    assert sc1["page_mood"] == "flashback"
    fb_img = render_scene_page_image(pdir, saved_m["pages"][0], sc1, style, resolve_project_asset)
    # Corner gutter pixel must be dark charcoal (24, 26, 32), NOT pure white (255, 255, 255)!
    assert fb_img.getpixel((5, 5)) == (24, 26, 32)


def test_visual_qa_and_auto_repair_agent_loop(tmp_path: Path) -> None:
    """Verifies Closed-Loop Visual QA & Self-Repair Agent (`visual_qa_agent.py`):
      1. Deterministic HSV eye-color bleed detector catches cyan-blue iris pixels on a dark-eyed character;
      2. `repair_panel_defects` automatically dispatches padded CharRef masked inpaint covering BOTH eyes,
         re-verifies post-repair colorimetric improvement (cyan pixels drop to 0, score -> 100), and persists QA;
      3. Regression auto-rollback restores the baseline version when a mock repair makes cyan bleed worse!
    """
    from PIL import ImageDraw
    from mangaflow_studio_core.visual_qa_agent import inspect_panel_visual_consistency, repair_panel_defects

    projects_dir = tmp_path / "projects"
    pid = "vqa_repair_test"
    pdir = projects_dir / pid
    (pdir / "panels").mkdir(parents=True)
    (pdir / "references").mkdir(parents=True)

    # Synthetic 1248x848 panel with a dark-eyed character whose right eye has bright cyan-blue bleed!
    panel_img = pdir / "panels" / "p21_1.png"
    im = Image.new("RGB", (1248, 848), (225, 190, 160))
    draw = ImageDraw.Draw(im)
    draw.ellipse((320, 310, 370, 360), fill=(55, 45, 40))  # left eye: dark brown-grey
    draw.ellipse((460, 305, 510, 355), fill=(20, 165, 240))  # right eye: bright cyan-blue bleed!
    im.save(panel_img, "PNG")

    ref_teen = pdir / "references" / "ref_xiaowang_teen.png"
    Image.new("RGB", (768, 768), (210, 185, 165)).save(ref_teen, "PNG")

    manifest = {
        "project_id": pid,
        "title": "Visual QA Agent Test",
        "characters": [
            {
                "id": "xiaowang_teen",
                "name": "小王（少年）",
                "slots": {
                    "head": "深墨黑少年短发，清亮深灰褐瞳孔，面部洁净无泪痣",
                    "upper": "白色立领校服衬衫与燕麦灰针织开衫",
                    "lower": "深藏青校裤",
                    "signature_anchor": "燕麦灰针织开衫 + 红漆包线手绳",
                },
                "reference_sheet_path": str(ref_teen),
            }
        ],
        "locations": [],
        "pages": [
            {
                "page": 21,
                "panels": [
                    {
                        "id": "p21_1",
                        "page": 21,
                        "index_in_page": 1,
                        "role": "medium",
                        "rect": [44, 44, 660, 450],
                        "gen_size": [1248, 848],
                        "character_ids": ["xiaowang_teen"],
                        "image_path": str(panel_img),
                        "beat_summary": "十二岁初见回忆",
                        "prompt_natural": "Warm sunlit anime flashback of teen Xiao Wang.",
                    }
                ],
            }
        ],
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    wb_meta = {
        "defaults": {
            "provider": "comfyui",
            "architecture": "moss_image",
            "model": "moss_image_sft_int8_convrot.safetensors",
            "clip_name": "qwen3.5_9b_int8_convrot.safetensors",
            "vae_name": "flux2-vae.safetensors",
            "loras": [],
            "steps": 24,
            "cfg": 3.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "bg_dedetail_enabled": False,
        },
        "panels": {},
    }
    (pdir / "workbench_meta.json").write_text(json.dumps(wb_meta, ensure_ascii=False), encoding="utf-8")

    regions = {"xiaowang_teen": [0.22, 0.29, 0.44, 0.50]}
    results_box: dict[str, Any] = {}

    async def _run() -> None:
        # 1. Mock ComfyUI returns warm dark-brown-grey fill -> cleanly eliminates cyan bleed!
        class _FixMock(MockComfyServer):
            async def _object_info(self, req: web.Request) -> web.Response:
                node = req.match_info["node"]
                if node in ("TextEncodeMOSSImageEdit", "FluxKontextImageScale"):
                    return web.json_response({node: {"input": {"required": {}}}})
                return await super()._object_info(req)

        mock_good = _FixMock(fill_color=(65, 52, 46))
        comfy_url = await mock_good.start()
        try:
            async with aiohttp.ClientSession() as session:
                qa0 = await inspect_panel_visual_consistency(
                    session=session,
                    projects_dir=projects_dir,
                    project_id=pid,
                    panel_id="p21_1",
                    character_regions=regions,
                )
                results_box["qa0"] = qa0
                rep_good = await repair_panel_defects(
                    session=session,
                    projects_dir=projects_dir,
                    project_id=pid,
                    panel_id="p21_1",
                    comfy_url=comfy_url,
                    character_regions=regions,
                    max_rounds=2,
                    seed=12345,
                )
                results_box["rep_good"] = rep_good
                results_box["wf"] = list(mock_good.prompts.values())[-1]
        finally:
            await mock_good.stop()

        # 2. Test auto-rollback when a bad repair introduces MORE cyan bleed!
        im.save(panel_img, "PNG")  # restore defective cyan-eye image
        mock_bad = _FixMock(fill_color=(15, 180, 245))  # bright cyan everywhere!
        comfy_bad = await mock_bad.start()
        try:
            async with aiohttp.ClientSession() as session:
                rep_bad = await repair_panel_defects(
                    session=session,
                    projects_dir=projects_dir,
                    project_id=pid,
                    panel_id="p21_1",
                    comfy_url=comfy_bad,
                    character_regions=regions,
                    max_rounds=1,
                    auto_rollback_on_regression=True,
                    seed=54321,
                )
                results_box["rep_bad"] = rep_bad
        finally:
            await mock_bad.stop()

    asyncio.run(_run())

    qa0 = results_box["qa0"]
    assert qa0["passed"] is False
    assert any(d["defect_type"] == "eye_color_bleed" and d["char_id"] == "xiaowang_teen" for d in qa0["defects"])
    assert qa0["metrics"]["deterministic_checks"]["eye_color_xiaowang_teen"]["cyan_pixel_count"] > 500

    rep_good = results_box["rep_good"]
    assert rep_good["status"] == "repaired"
    assert rep_good["repaired"] is True
    assert rep_good["rolled_back"] is False
    assert rep_good["passed"] is True
    assert rep_good["score_after"] == 100
    assert rep_good["metrics_after"]["deterministic_checks"]["eye_color_xiaowang_teen"]["cyan_pixel_count"] == 0
    assert results_box["wf"]["4"]["class_type"] == "TextEncodeMOSSImageEdit"
    assert results_box["wf"]["16"]["class_type"] == "SetLatentNoiseMask"

    rep_bad = results_box["rep_bad"]
    assert rep_bad["status"] == "rolled_back"
    assert rep_bad["rolled_back"] is True


def test_full_scope_4domain_cybernetics_and_scene_visual_qa(tmp_path: Path) -> None:
    """Verifies Full-Scope 4-Domain Visual QA (`body_cybernetics` + `scene_environment` + `page_visual_qa`):
      1. `cybernetic_neck_drift` catches solid pitch-black mechanical neck on porcelain-seam-neck Elsa;
      2. `cybernetic_joint_drift` catches unauthorized glowing neon-cyan rings on matte antique-brass elbow joints;
      3. `scene_palette_drift` catches dramatic dark-night -> bright-daylight jump across adjacent same-location panels;
      4. `inspect_page_visual_consistency` aggregates all 4 domains cleanly across an entire page!
    """
    from PIL import ImageDraw
    from mangaflow_studio_core.visual_qa_agent import inspect_page_visual_consistency

    projects_dir = tmp_path / "projects"
    pid = "vqa_4domain_test"
    pdir = projects_dir / pid
    (pdir / "panels").mkdir(parents=True)
    (pdir / "references").mkdir(parents=True)

    ref_elsa = pdir / "references" / "ref_elsa.png"
    Image.new("RGB", (1264, 848), (248, 244, 238)).save(ref_elsa, "PNG")

    # Panel 1: Dim indigo night apartment with clean porcelain neck & matte brass elbows (baseline)
    p1 = pdir / "panels" / "p1_1.png"
    im1 = Image.new("RGB", (1024, 1024), (26, 32, 54))
    d1 = ImageDraw.Draw(im1)
    d1.rectangle((420, 420, 560, 540), fill=(246, 234, 224))  # porcelain skin neck
    d1.rectangle((486, 420, 494, 510), fill=(40, 44, 52))     # narrow thin center seam only!
    d1.ellipse((350, 620, 420, 690), fill=(155, 138, 102))    # matte antique brass elbow
    im1.save(p1, "PNG")

    # Panel 2: Same `loc_apartment`, SUDDEN bright sunny white room + SOLID PITCH-BLACK NECK + GLOWING NEON CYAN ELBOW RING!
    p2 = pdir / "panels" / "p1_2.png"
    im2 = Image.new("RGB", (1024, 1024), (245, 248, 250))  # jarring bright white room!
    d2 = ImageDraw.Draw(im2)
    d2.rectangle((420, 420, 560, 540), fill=(18, 20, 24))   # solid pitch-black mechanical neck drift!
    d2.ellipse((340, 610, 430, 700), fill=(10, 235, 240))   # glowing neon cyan elbow ring drift!
    im2.save(p2, "PNG")

    # Panel 3: Non-diegetic holographic commercial cutaway (bright neon blue!) — must NOT trigger scene drift
    # and must be skipped when Panel 4 returns to the dim indigo night apartment!
    p3 = pdir / "panels" / "p1_3.png"
    im3 = Image.new("RGB", (1024, 1024), (20, 195, 255))
    d3 = ImageDraw.Draw(im3)
    d3.ellipse((240, 160, 784, 704), fill=(95, 228, 255), outline=(12, 110, 180), width=8)
    d3.rectangle((180, 740, 844, 920), fill=(16, 150, 225), outline=(10, 90, 160), width=6)
    im3.save(p3, "PNG")
    p4 = pdir / "panels" / "p1_4.png"
    im1.save(p4, "PNG")

    manifest = {
        "project_id": pid,
        "title": "4-Domain Visual QA Test",
        "characters": [
            {
                "id": "elsa",
                "name": "爱尔莎",
                "slots": {
                    "head": "茉莉白直短发，瓷感冷白肌，浅冰蓝大眼，复古磨砂黄铜圆形机械音频接口",
                    "upper": "茉莉白复古娃娃领短袖连衣裙配淡燕麦蝴蝶结，颈窝处带细微暗灰接缝线与一枚微弱淡青色待机状态微光指示灯",
                    "lower": "及膝百褶裙，手肘与手腕处可见复古磨砂黄铜机械关节环",
                    "signature_anchor": "瓷感冷白肌 + 复古黄铜圆形耳部接口 + 颈窝细微接缝与单枚淡青微光灯 + 磨砂黄铜肘腕关节",
                },
                "reference_sheet_path": str(ref_elsa),
            }
        ],
        "locations": [{"id": "loc_apartment", "name": "小王的旧公寓", "time_of_day": "night", "lighting": "dim indigo night lamp"}],
        "pages": [
            {
                "page": 1,
                "panels": [
                    {
                        "id": "p1_1",
                        "page": 1,
                        "index_in_page": 1,
                        "role": "medium",
                        "location_id": "loc_apartment",
                        "character_ids": ["elsa"],
                        "image_path": str(p1),
                        "beat_summary": "深夜公寓中爱尔莎泡茶",
                    },
                    {
                        "id": "p1_2",
                        "page": 1,
                        "index_in_page": 2,
                        "role": "medium",
                        "location_id": "loc_apartment",
                        "character_ids": ["elsa"],
                        "image_path": str(p2),
                        "beat_summary": "同一公寓里爱尔莎递上热茶",
                    },
                    {
                        "id": "p1_3",
                        "page": 1,
                        "index_in_page": 3,
                        "role": "medium",
                        "location_id": "loc_apartment",
                        "character_ids": [],
                        "image_path": str(p3),
                        "beat_summary": "脑海浮现广告里光鲜全息的新款女仆原点v7",
                    },
                    {
                        "id": "p1_4",
                        "page": 1,
                        "index_in_page": 4,
                        "role": "medium",
                        "location_id": "loc_apartment",
                        "character_ids": ["elsa"],
                        "image_path": str(p4),
                        "beat_summary": "回到深夜公寓中爱尔莎微微一笑",
                    },
                ],
            }
        ],
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    (pdir / "workbench_meta.json").write_text(json.dumps({"defaults": {}, "panels": {}}, ensure_ascii=False), encoding="utf-8")

    body_zones_by_panel = {
        "p1_1": {"elsa": {"neck": [0.41, 0.41, 0.55, 0.53], "joints": [0.33, 0.59, 0.43, 0.69]}},
        "p1_2": {"elsa": {"neck": [0.41, 0.41, 0.55, 0.53], "joints": [0.33, 0.59, 0.43, 0.69]}},
    }
    page_rep = asyncio.run(
        inspect_page_visual_consistency(
            session=None,
            projects_dir=projects_dir,
            project_id=pid,
            page=1,
            panel_body_zones=body_zones_by_panel,
            audit_scope="full",
        )
    )
    assert page_rep["panels_audited"] == 4
    assert page_rep["passed"] is False
    p1_rep, p2_rep, p3_rep, p4_rep = page_rep["panel_reports"]
    assert p1_rep["passed"] is True
    assert p1_rep["domain_scores"]["body_cybernetics"] == 100

    p2_types = {d["defect_type"] for d in p2_rep["defects"]}
    assert "cybernetic_neck_drift" in p2_types
    assert "cybernetic_joint_drift" in p2_types
    assert "scene_palette_drift" in p2_types
    assert p2_rep["domain_scores"]["body_cybernetics"] < 60
    assert p2_rep["domain_scores"]["scene_environment"] < 80

    # Non-diegetic hologram commercial cutaway p1_3 must NOT false-alarm on scene_palette_drift,
    # and p1_4 must skip p1_3 when selecting its previous diegetic same-location panel (p1_2)!
    assert p3_rep["domain_scores"]["scene_environment"] == 100
    assert p4_rep["scene_rubric"]["prev_panel_id"] == "p1_2"


def test_anti_micro_drift_character_linter_and_clean_neck_qa(tmp_path: Path) -> None:
    """Verifies Anti-Micro-Drift Character Design Linter + `clean_porcelain_skin_neck` Visual QA mode."""
    from PIL import ImageDraw
    from mangaflow_studio_core.continuity_engine import audit_character_design_drift_risk
    from mangaflow_studio_core.visual_qa_agent import inspect_panel_visual_consistency

    # 1. Fragile micro-details (neck seam/LED, tear mole, micro-barcode) must be flagged!
    risky_char = {
        "id": "elsa_old",
        "name": "爱尔莎（旧版）",
        "slots": {
            "head": "茉莉白短发，右眼角带一颗泪痣",
            "upper": "白色连衣裙，颈窝处带细微暗灰接缝线与一枚微弱淡青色指示灯",
            "lower": "手腕刻有编号纹身，小臂带老式有机蒙皮拼缝线",
        },
    }
    risks = audit_character_design_drift_risk(risky_char)
    codes = {r["code"] for r in risks}
    assert "MICRO_DRIFT_NECK_SEAM_LED" in codes
    assert "MICRO_DRIFT_FACIAL_MOLE_MARK" in codes
    assert "MICRO_DRIFT_MICRO_TATTOO_TEXT" in codes
    assert "MICRO_DRIFT_INTRICATE_FILIGREE" in codes

    # 2. Clean macro-anchor character (with explicit negations like `无泪痣`, `无颈缝`) must score 0 warnings!
    clean_char = {
        "id": "elsa",
        "name": "爱尔莎",
        "slots": {
            "head": "茉莉白直短发，瓷感冷白肌（无泪痣），浅冰蓝大眼，复古磨砂黄铜圆形机械音频接口",
            "upper": "茉莉白复古娃娃领短袖连衣裙配淡燕麦蝴蝶结，洁净素净冷白瓷肌脖颈（无颈缝、无颈灯）",
            "lower": "及膝百褶裙，手肘与手腕处可见复古磨砂黄铜机械关节环",
        },
    }
    assert audit_character_design_drift_risk(clean_char) == []

    # 3. `clean_porcelain_skin_neck` Visual QA must catch even a tiny stray cyan throat dot or thin black seam!
    projects_dir = tmp_path / "clean_neck_projects"
    pid = "clean_neck_qa_test"
    pdir = projects_dir / pid
    (pdir / "panels").mkdir(parents=True)
    (pdir / "references").mkdir(parents=True)
    ref_elsa = pdir / "references" / "ref_elsa.png"
    Image.new("RGB", (1264, 848), (248, 244, 238)).save(ref_elsa, "PNG")

    p1 = pdir / "panels" / "p1_1.png"
    im_dot = Image.new("RGB", (512, 512), (246, 234, 224))
    ImageDraw.Draw(im_dot).ellipse((248, 248, 264, 264), fill=(60, 235, 245))  # tiny stray cyan throat LED!
    im_dot.save(p1, "PNG")

    p2 = pdir / "panels" / "p1_2.png"
    Image.new("RGB", (512, 512), (246, 234, 224)).save(p2, "PNG")  # 100% clean porcelain skin!

    manifest = {
        "project_id": pid,
        "characters": [{**clean_char, "reference_sheet_path": str(ref_elsa)}],
        "locations": [],
        "pages": [
            {
                "page": 1,
                "panels": [
                    {"id": "p1_1", "page": 1, "index_in_page": 1, "character_ids": ["elsa"], "image_path": str(p1)},
                    {"id": "p1_2", "page": 1, "index_in_page": 2, "character_ids": ["elsa"], "image_path": str(p2)},
                ],
            }
        ],
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    (pdir / "workbench_meta.json").write_text(json.dumps({"defaults": {}, "panels": {}}, ensure_ascii=False), encoding="utf-8")

    rep_dot = asyncio.run(
        inspect_panel_visual_consistency(
            session=None,
            projects_dir=projects_dir,
            project_id=pid,
            panel_id="p1_1",
            body_zones={"elsa": {"neck": [0.40, 0.40, 0.60, 0.60]}},
            audit_scope="body",
        )
    )
    assert rep_dot["passed"] is False
    assert any(d["defect_type"] == "cybernetic_neck_drift" for d in rep_dot["defects"])
    assert rep_dot["rubric"][0]["body_cybernetics_spec"]["neck_style"] == "clean_porcelain_skin_neck"

    rep_clean = asyncio.run(
        inspect_panel_visual_consistency(
            session=None,
            projects_dir=projects_dir,
            project_id=pid,
            panel_id="p1_2",
            body_zones={"elsa": {"neck": [0.40, 0.40, 0.60, 0.60]}},
            audit_scope="body",
        )
    )
    assert rep_clean["passed"] is True
    assert rep_clean["domain_scores"]["body_cybernetics"] == 100


def test_crowd_guard_and_multichar_picture_binding(tmp_path: Path) -> None:
    """Verifies two MOSS multi-ref / crowd engine fixes in `panel_ops.py`:
      1. Single-character crowd scenes (commuters/coworkers/companion androids) do NOT inject `SOLO CHARACTER ONLY`
         — they inject `ENSEMBLE / CROWD SCENE GUARD` instead!
      2. Multi-character scenes inject explicit `CHARACTER-TO-PICTURE BINDING (Picture 1 = ...; Picture 2 = ...)`!
    """
    from mangaflow_studio_core.panel_ops import execute_panel_operation

    projects_dir = tmp_path / "crowd_bind_projects"
    pid = "crowd_bind_test"
    pdir = projects_dir / pid
    (pdir / "references").mkdir(parents=True)
    (pdir / "panels").mkdir(parents=True)

    ref_xw = pdir / "references" / "ref_xw.png"
    ref_v7 = pdir / "references" / "ref_v7.png"
    ref_lz = pdir / "references" / "ref_lz.png"
    for rp in (ref_xw, ref_v7, ref_lz):
        Image.new("RGB", (256, 256), (235, 232, 226)).save(rp, "PNG")

    manifest = {
        "project_id": pid,
        "characters": [
            {"id": "xiaowang", "name": "小王", "reference_sheet_path": str(ref_xw)},
            {"id": "origin_v7", "name": "原点v7", "reference_sheet_path": str(ref_v7)},
            {"id": "laozhang", "name": "老张", "reference_sheet_path": str(ref_lz)},
        ],
        "pages": [{"page": 1, "panels": [{"id": "p1_1", "page": 1, "index_in_page": 1}]}],
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    (pdir / "workbench_meta.json").write_text(
        json.dumps({"defaults": {"provider": "comfyui", "architecture": "moss_image", "model": "moss_image_sft_int8_convrot.safetensors"}, "panels": {}}),
        encoding="utf-8",
    )

    submitted: list[dict] = []

    class NativeMossMockComfyServer(MockComfyServer):
        async def _object_info(self, req: web.Request) -> web.Response:
            node = req.match_info["node"]
            if node in ("ModelSamplingAuraFlow", "TextEncodeMOSSImageEdit", "FluxKontextImageScale"):
                return web.json_response({node: {"input": {"required": {}}}})
            return await super()._object_info(req)

    async def _run() -> None:
        mock = NativeMossMockComfyServer()
        comfy_url = await mock.start()
        try:
            async with aiohttp.ClientSession() as session:
                # 1. Single-character CROWD scene -> must NOT contain `SOLO CHARACTER ONLY`!
                await execute_panel_operation(
                    session=session,
                    projects_dir=projects_dir,
                    comfy_url=comfy_url,
                    payload={
                        "project_id": pid,
                        "panel_id": "p1_1",
                        "page": 1,
                        "mode": "t2i",
                        "architecture": "moss_image",
                        "model": "moss_image_sft_int8_convrot.safetensors",
                        "prompt_natural": "Wide monorail car packed with commuters and sleek modern companion androids while Xiao Wang stands alone.",
                        "references": [{"name": "小王", "role": "character", "path": str(ref_xw)}],
                    },
                )
                submitted.append(dict(mock.submitted_workflows[-1]))

                # 2. Multi-character 3-way scene -> must explicitly bind Picture 1/2/3!
                await execute_panel_operation(
                    session=session,
                    projects_dir=projects_dir,
                    comfy_url=comfy_url,
                    payload={
                        "project_id": pid,
                        "panel_id": "p1_1",
                        "page": 1,
                        "mode": "t2i",
                        "architecture": "moss_image",
                        "model": "moss_image_sft_int8_convrot.safetensors",
                        "prompt_natural": "Office pantry conversation among Xiao Wang, Origin v7, and Lao Zhang.",
                        "references": [
                            {"name": "小王", "role": "character", "path": str(ref_xw)},
                            {"name": "原点v7", "role": "character", "path": str(ref_v7)},
                            {"name": "老张", "role": "character", "path": str(ref_lz)},
                        ],
                    },
                )
                submitted.append(dict(mock.submitted_workflows[-1]))
        finally:
            await mock.stop()

    asyncio.run(_run())
    p_crowd = str(submitted[0]["4"]["inputs"].get("text") or submitted[0]["4"]["inputs"].get("prompt") or "")
    assert "SOLO CHARACTER ONLY" not in p_crowd
    assert "ENSEMBLE / CROWD SCENE GUARD" in p_crowd

    p_multi = str(submitted[1]["4"]["inputs"].get("text") or submitted[1]["4"]["inputs"].get("prompt") or "")
    assert "CHARACTER-TO-PICTURE BINDING (Picture 1 = 小王; Picture 2 = 原点v7; Picture 3 = 老张)" in p_multi


def test_visual_qa_rest_endpoints_repair_ws_and_drift_lint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies HTTP REST + WS + Command Bus for:
      - POST /api/workbench/visual-qa/panel & /visual-qa/page (score, domain_scores, defects, summary)
      - POST /api/workbench/visual-qa/repair (auto-rollback/repair + WS scene_patch + before/after URLs)
      - POST /api/workbench/characters/drift-lint (draft, project apply_clean + WS, monkeypatched template apply_clean)
    """
    from mangaflow_studio_core import character_templates as ct_mod

    monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "daemon_vqa.json")
    monkeypatch.setattr(ct_mod, "CHARACTER_TEMPLATES_DIR", tmp_path / "char_templates")
    projects_dir = tmp_path / "outputs"
    pid = "vqa_rest_demo"
    pdir = projects_dir / pid
    (pdir / "panels").mkdir(parents=True)
    (pdir / "references").mkdir(parents=True)

    # Panel 1 has cyan eye bleed in Xiao Wang's face zone [0.2..0.6, 0.2..0.6]
    im_bleed = Image.new("RGB", (256, 256), (230, 210, 195))
    for y in range(70, 110):
        for x in range(80, 130):
            im_bleed.putpixel((x, y), (30, 210, 250))
    im_bleed.save(pdir / "panels" / "p1_1.png", "PNG")

    # Panel 2 is clean warm neutral
    Image.new("RGB", (256, 256), (230, 210, 195)).save(pdir / "panels" / "p1_2.png", "PNG")
    Image.new("RGB", (256, 256), (235, 220, 205)).save(pdir / "references" / "ref_xw.png", "PNG")

    manifest = {
        "project_id": pid,
        "title": "四维质检与抗漂移测试",
        "mode": "novel2manga",
        "language": "zh",
        "style": {"preset": "full_color_anime", "color_mode": "full_color", "page_width": 1240, "page_height": 1754},
        "characters": [
            {
                "id": "xw",
                "name": "小王",
                "gender_tag": "1boy",
                "reference_sheet_path": str(pdir / "references" / "ref_xw.png"),
                "slots": {
                    "head": "短黑发，暖深褐眼眸，眼角有一颗小泪痣，颈窝带有细微暗灰接缝与指示灯",
                    "upper": "暖灰褐休闲西装外套",
                    "lower": "深炭灰长裤",
                    "signature_anchor": "复古黄铜手表",
                },
            }
        ],
        "locations": [{"id": "loc_room", "name": "客厅", "time_of_day": "evening", "lighting": "warm tungsten"}],
        "pages": [
            {
                "page": 1,
                "template_id": "2_horizontal",
                "summary": "测试页",
                "panels": [
                    {
                        "id": "p1_1",
                        "page": 1,
                        "index_in_page": 1,
                        "role": "closeup",
                        "character_ids": ["xw"],
                        "location_id": "loc_room",
                        "rect": [44, 44, 1152, 800],
                        "image_path": str(pdir / "panels" / "p1_1.png"),
                        "status": "generated",
                        "texts": [],
                    },
                    {
                        "id": "p1_2",
                        "page": 1,
                        "index_in_page": 2,
                        "role": "medium",
                        "character_ids": ["xw"],
                        "location_id": "loc_room",
                        "rect": [44, 880, 1152, 800],
                        "image_path": str(pdir / "panels" / "p1_2.png"),
                        "status": "generated",
                        "texts": [],
                    },
                ],
            }
        ],
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    (pdir / "workbench_meta.json").write_text(
        json.dumps({"defaults": {"provider": "comfyui", "architecture": "moss_image", "model": "moss_image_sft_int8_convrot.safetensors"}, "panels": {}}),
        encoding="utf-8",
    )

    async def _run() -> None:
        # MockComfy returns clean warm neutral RGB (225, 200, 180) so eye-color bleed is genuinely cured!
        mock = MockComfyServer(fill_color=(225, 200, 180))
        comfy_url = await mock.start()
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=projects_dir,
            mode="desktop",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        headers = {"Authorization": f"Bearer {info['token']}"}

        try:
            async with aiohttp.ClientSession() as session:
                ws = await session.ws_connect(f"{base}/api/workbench/ws", headers=headers)
                assert (await ws.receive_json())["type"] == "connected"

                # 1. POST /api/workbench/visual-qa/panel (detects cyan eye bleed on p1_1!)
                async with session.post(
                    f"{base}/api/workbench/visual-qa/panel",
                    headers=headers,
                    json={
                        "project_id": pid,
                        "panel_id": "p1_1",
                        "character_regions": {"xw": [0.20, 0.20, 0.60, 0.60]},
                    },
                ) as r:
                    assert r.status == 200
                    qa_p = await r.json()
                assert qa_p["passed"] is False
                assert qa_p["score"] < 80
                assert qa_p["health_level"] in ("amber", "red")
                assert qa_p["domain_scores"]["face_head"] < 80
                assert any(d["defect_type"] == "eye_color_bleed" for d in qa_p["defects"])
                assert qa_p["summary"]

                # Project detail now exposes persisted qa_domain_scores & qa_score!
                async with session.get(f"{base}/api/workbench/projects/{pid}") as r:
                    det = await r.json()
                p1_det = det["pages"][0]["panels"][0]
                assert p1_det["qa_score"] == qa_p["score"]
                assert p1_det["qa_domain_scores"]["face_head"] == qa_p["domain_scores"]["face_head"]

                # 2. POST /api/workbench/visual-qa/page (returns score, domain_scores, defects, summary)
                async with session.post(
                    f"{base}/api/workbench/visual-qa/page",
                    headers=headers,
                    json={
                        "project_id": pid,
                        "page": 1,
                        "panel_character_regions": {"p1_1": {"xw": [0.20, 0.20, 0.60, 0.60]}},
                    },
                ) as r:
                    assert r.status == 200
                    qa_pg = await r.json()
                assert qa_pg["panels_audited"] == 2
                assert "score" in qa_pg and qa_pg["score"] == qa_pg["average_score"]
                assert "domain_scores" in qa_pg and "face_head" in qa_pg["domain_scores"]
                assert qa_pg["total_defects"] >= 1
                assert qa_pg["summary"]

                # 3. POST /api/workbench/visual-qa/repair (repairs eye bleed + broadcasts WS scene_patch!)
                async with session.post(
                    f"{base}/api/workbench/visual-qa/repair",
                    headers=headers,
                    json={
                        "project_id": pid,
                        "panel_id": "p1_1",
                        "character_regions": {"xw": [0.20, 0.20, 0.60, 0.60]},
                        "max_rounds": 1,
                        "seed": 4242,
                    },
                ) as r:
                    assert r.status == 200, await r.text()
                    rep_res = await r.json()
                assert rep_res["repaired"] is True
                assert rep_res["score_after"] > rep_res["score_before"]
                assert rep_res["before_image_url"]
                assert rep_res["after_image_url"]
                assert rep_res["after_version"] >= 2
                assert isinstance(rep_res["versions"], list) and len(rep_res["versions"]) >= 2

                ws_evt = await ws.receive_json()
                assert ws_evt["type"] == "scene_patch"
                assert ws_evt["data"]["reason"] == "panel_auto_repair"
                assert ws_evt["data"]["panel_id"] == "p1_1"

                # 4. POST /api/workbench/characters/drift-lint on draft character slots
                async with session.post(
                    f"{base}/api/workbench/characters/drift-lint",
                    headers=headers,
                    json={
                        "character": {
                            "id": "draft_1",
                            "name": "艾拉",
                            "slots": {
                                "head": "银白短发，眼角泪痣，颈部细缝与微光指示灯",
                                "upper": "白衬衫，锁骨处有条形码纹身",
                            },
                        }
                    },
                ) as r:
                    assert r.status == 200
                    dl_draft = await r.json()
                assert dl_draft["ok"] is False
                assert dl_draft["warnings_count"] >= 3
                assert all(w.get("auto_clean_preview") for w in dl_draft["warnings"])
                assert len(dl_draft["cleaned_characters"]) == 1
                assert len(dl_draft["changes"]) >= 2

                # Re-linting cleaned_characters must produce 0 warnings!
                async with session.post(
                    f"{base}/api/workbench/characters/drift-lint",
                    headers=headers,
                    json={"characters": dl_draft["cleaned_characters"]},
                ) as r:
                    dl_after_draft = await r.json()
                assert dl_after_draft["ok"] is True
                assert dl_after_draft["warnings_count"] == 0

                # 5. POST /api/workbench/characters/drift-lint on project cast with apply_clean=True
                async with session.post(
                    f"{base}/api/workbench/characters/drift-lint",
                    headers=headers,
                    json={"project_id": pid, "apply_clean": True},
                ) as r:
                    assert r.status == 200
                    dl_proj = await r.json()
                assert dl_proj["applied"] is True
                assert dl_proj["post_clean_warnings_count"] == 0
                ws_clean = await ws.receive_json()
                assert ws_clean["type"] == "scene_patch"
                assert ws_clean["data"]["reason"] == "characters_drift_cleaned"

                # Verify persisted project cast is now 100% drift-free!
                async with session.post(
                    f"{base}/api/workbench/characters/drift-lint",
                    headers=headers,
                    json={"project_id": pid},
                ) as r:
                    dl_proj_check = await r.json()
                assert dl_proj_check["ok"] is True
                assert dl_proj_check["warnings_count"] == 0

                # 6. Drift-lint on isolated Character Template (monkeypatched dir!) + Command Bus tool
                async with session.post(
                    f"{base}/api/workbench/character-templates",
                    headers=headers,
                    json={
                        "name": "测试人设模板",
                        "slots": {"head": "长黑发，眼角泪痣，咽喉微光指示灯"},
                    },
                ) as r:
                    assert r.status == 201
                    tpl_id = (await r.json())["id"]

                async with session.post(
                    f"{base}/api/workbench/tools/invoke",
                    headers=headers,
                    json={
                        "name": "characters_drift_lint",
                        "arguments": {"template_id": tpl_id, "apply_clean": True},
                    },
                ) as r:
                    assert r.status == 200
                    cb_res = (await r.json())["result"]
                assert cb_res["applied"] is True
                assert cb_res["warnings_count"] >= 2

                async with session.post(
                    f"{base}/api/workbench/characters/drift-lint",
                    headers=headers,
                    json={"template_id": tpl_id},
                ) as r:
                    dl_tpl_after = await r.json()
                assert dl_tpl_after["ok"] is True

                await ws.close()
        finally:
            daemon.stop()
            await mock.stop()

    asyncio.run(_run())


def test_pro_presets_rest_and_command_bus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies GET /api/workbench/pro-presets, bootstrap pro_presets, POST /apply-pro-preset, and Command Bus tools."""
    monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "daemon_presets.json")
    projects_dir = tmp_path / "outputs"

    async def _run() -> None:
        mock = MockComfyServer()
        comfy_url = await mock.start()
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=projects_dir,
            mode="desktop",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        headers = {"Authorization": f"Bearer {info['token']}"}

        try:
            async with aiohttp.ClientSession() as session:
                # 1. GET /api/workbench/pro-presets & bootstrap inclusion
                async with session.get(f"{base}/api/workbench/pro-presets") as r:
                    assert r.status == 200
                    pp_data = await r.json()
                assert pp_data["count"] == 5
                assert pp_data["default_preset_id"] == "healing_watercolor_moss"
                preset_ids = [p["id"] for p in pp_data["presets"]]
                for expected_id in (
                    "healing_watercolor_moss",
                    "shonen_bw_screentone",
                    "cyber_scifi_cinematic",
                    "guofeng_ink_wash",
                    "modern_webtoon_strip",
                ):
                    assert expected_id in preset_ids

                healing = next(p for p in pp_data["presets"] if p["id"] == "healing_watercolor_moss")
                assert healing["generation_defaults"]["bg_dedetail_enabled"] is True
                assert healing["lettering_fonts"]["speech_font"] == "chill_round"
                assert healing["pacing_budget"]["chars_per_page_min"] == 300
                assert healing["pacing_budget"]["chars_per_page_max"] == 450

                async with session.get(f"{base}/api/workbench/bootstrap") as r:
                    assert r.status == 200
                    boot = await r.json()
                assert boot["pro_presets"]["count"] == 5
                assert boot["starter_stories"]["count"] == 3
                assert boot["daemon"]["tools_count"] == 110

                # 2. Create project with existing API key, then apply Pro Preset -> preserves api_key!
                async with session.post(
                    f"{base}/api/workbench/projects",
                    headers=headers,
                    json={
                        "title": "预设测试作品",
                        "project_id": "preset_demo",
                        "source_story": "微风吹过樱花街道，林晓停下脚步。",
                        "api_key": "keep-my-secret-key",
                    },
                ) as r:
                    assert r.status == 201

                ws = await session.ws_connect(f"{base}/api/workbench/ws", headers=headers)
                assert (await ws.receive_json())["type"] == "connected"

                async with session.post(
                    f"{base}/api/workbench/projects/preset_demo/apply-pro-preset",
                    headers=headers,
                    json={"preset_id": "healing_watercolor_moss"},
                ) as r:
                    assert r.status == 200, await r.text()
                    applied = await r.json()
                assert applied["ok"] is True
                assert applied["preset"]["id"] == "healing_watercolor_moss"
                assert applied["config"]["generation_defaults"]["architecture"] == "moss_image"
                assert applied["config"]["generation_defaults"]["bg_dedetail_enabled"] is True
                assert applied["config"]["generation_defaults"]["auto_visual_qa"] is True
                assert applied["config"]["generation_defaults"]["api_key"] == "keep-my-secret-key"
                assert applied["lettering_fonts"]["speech_font"] == "chill_round"
                assert applied["lettering_fonts"]["narration_font"] == "lxgw_wenkai"
                assert applied["lettering_fonts"]["sfx_font"] == "smiley_sans"

                ws_evt = await ws.receive_json()
                assert ws_evt["type"] == "scene_patch"
                assert ws_evt["data"]["reason"] == "pro_preset_applied"

                # 3. Command Bus tools: pro_preset_list & project_apply_pro_preset
                async with session.post(
                    f"{base}/api/workbench/tools/invoke",
                    headers=headers,
                    json={"name": "pro_preset_list", "arguments": {}},
                ) as r:
                    assert r.status == 200
                    assert (await r.json())["result"]["count"] == 5

                async with session.post(
                    f"{base}/api/workbench/tools/invoke",
                    headers=headers,
                    json={
                        "name": "project_apply_pro_preset",
                        "arguments": {"project_id": "preset_demo", "preset_id": "modern_webtoon_strip"},
                    },
                ) as r:
                    assert r.status == 200
                    wt_res = (await r.json())["result"]
                assert wt_res["config"]["style"]["preset"] == "webtoon_color"
                assert wt_res["config"]["style"]["reading_direction"] == "ltr"
                assert wt_res["config"]["style"]["text_orientation"] == "horizontal"

                # Unknown preset returns clean 400
                async with session.post(
                    f"{base}/api/workbench/projects/preset_demo/apply-pro-preset",
                    headers=headers,
                    json={"preset_id": "nonexistent_preset_xyz"},
                ) as r:
                    assert r.status == 400

                await ws.close()
        finally:
            daemon.stop()
            await mock.stop()

    asyncio.run(_run())


def test_pro_publishing_export_suite_and_anti_face_bubble_refinement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies:
      1. Smart Auto-Bubble Anti-Face-Overlap Refinement avoids upper-center portrait head zones automatically
         while respecting explicit `manual_position=True` and cover `title` bubbles.
      2. Vertical Webtoon Long-Strip PNG export (single strip & multi-part height chunking).
      3. Universal CBZ Comic Archive export (ZIP integrity, `ComicInfo.xml`, 001.png..00N.png) + HTTP download!
      4. Unified `POST /api/workbench/projects/{id}/export` + Command Bus `page_export_webtoon` & `page_export_cbz`.
    """
    import zipfile
    from mangaflow_studio_core.lettering_export import (
        bubble_face_zone_overlap_ratio,
        export_pages_to_cbz,
        export_pages_to_webtoon_strip,
        solve_panel_bubble_layout,
    )
    from mangaflow_studio_core.scene_store import add_bubble

    # 1. Anti-Face-Overlap Refinement unit check on a portrait panel [44, 44, 560, 820]
    portrait_rect = [44.0, 44.0, 560.0, 820.0]
    head_center_x = 44.0 + 560.0 * 0.50
    head_center_y = 44.0 + 820.0 * 0.28
    solved = solve_panel_bubble_layout(
        [
            {"id": "b_auto", "kind": "speech", "text": "你没事吧？", "x": head_center_x, "y": head_center_y, "font_size": 26},
        ],
        portrait_rect,
        1240.0,
        1754.0,
        reading_direction="rtl",
        avoid_face_zone=True,
    )
    b_moved = solved[0]
    ov_after = bubble_face_zone_overlap_ratio(
        b_moved["x"], b_moved["y"], b_moved["width"] * 0.5, b_moved["height"] * 0.5, portrait_rect
    )
    assert ov_after <= 0.12, f"Bubble still intrudes on portrait head zone: overlap={ov_after:.2f}, pos={b_moved['pos']}"

    # Explicit manual_position=True is respected!
    solved_manual = solve_panel_bubble_layout(
        [
            {
                "id": "b_pin",
                "kind": "speech",
                "text": "固定位置",
                "x": head_center_x,
                "y": head_center_y,
                "font_size": 26,
                "manual_position": True,
            },
        ],
        portrait_rect,
        1240.0,
        1754.0,
        reading_direction="rtl",
        avoid_face_zone=True,
    )
    assert abs(solved_manual[0]["x"] - head_center_x) < 1.0
    assert abs(solved_manual[0]["y"] - head_center_y) < 1.0

    # 2. Multi-part Webtoon strip chunking unit test
    p_imgs: list[Path] = []
    for idx, col in enumerate(((240, 200, 180), (180, 220, 240), (200, 240, 200)), start=1):
        fp = tmp_path / f"pg_{idx:02d}.png"
        Image.new("RGB", (1000, 1400), col).save(fp, "PNG")
        p_imgs.append(fp)

    wt_single = export_pages_to_webtoon_strip(p_imgs, tmp_path / "out_single.png", target_width=800, gutter_px=30, max_strip_height=16000)
    assert len(wt_single) == 1
    with Image.open(wt_single[0]) as wim:
        assert wim.width == 800
        # 3 scaled pages (each 1120px) + 4 gutters of 30px = 3480px
        assert wim.height == 1120 * 3 + 30 * 4

    wt_multi = export_pages_to_webtoon_strip(p_imgs, tmp_path / "out_multi.png", target_width=800, gutter_px=20, max_strip_height=2400)
    assert len(wt_multi) == 2

    cbz_p = export_pages_to_cbz(p_imgs, tmp_path / "sample.cbz", comic_info={"title": "测试漫画", "reading_direction": "rtl", "language": "zh"})
    assert cbz_p.is_file()
    with zipfile.ZipFile(cbz_p, "r") as zf:
        names = zf.namelist()
        assert "ComicInfo.xml" in names
        assert names[1:] == ["001.png", "002.png", "003.png"]
        xml_str = zf.read("ComicInfo.xml").decode("utf-8")
        assert "<Title>测试漫画</Title>" in xml_str
        assert "<PageCount>3</PageCount>" in xml_str
        assert "<Manga>YesAndRightToLeft</Manga>" in xml_str

    # 3. End-to-End HTTP Export Suite + add_bubble anti-face placement + Command Bus tools
    monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "daemon_export.json")
    projects_dir = tmp_path / "outputs"
    pid = "export_suite_demo"
    pdir = projects_dir / pid
    (pdir / "panels").mkdir(parents=True)
    (pdir / "pages").mkdir(parents=True)
    Image.new("RGB", (600, 800), (90, 120, 170)).save(pdir / "panels" / "p1_1.png", "PNG")
    Image.new("RGB", (600, 800), (170, 120, 90)).save(pdir / "panels" / "p2_1.png", "PNG")

    manifest = {
        "project_id": pid,
        "title": "条漫与CBZ导出验证",
        "mode": "novel2manga",
        "language": "zh",
        "style": {"preset": "full_color_anime", "color_mode": "full_color", "reading_direction": "rtl", "page_width": 1240, "page_height": 1754},
        "characters": [],
        "locations": [],
        "pages": [
            {
                "page": 1,
                "template_id": "full_bleed",
                "summary": "P1",
                "panels": [
                    {
                        "id": "p1_1",
                        "page": 1,
                        "index_in_page": 1,
                        "role": "medium",
                        "rect": [44, 44, 1152, 1666],
                        "polygon": [[44, 44], [1196, 44], [1196, 1710], [44, 1710]],
                        "image_path": str(pdir / "panels" / "p1_1.png"),
                        "status": "generated",
                        "texts": [{"kind": "speech", "text": "第一页对白", "pos": [0.84, 0.14], "reading_order": 1}],
                    }
                ],
            },
            {
                "page": 2,
                "template_id": "full_bleed",
                "summary": "P2",
                "panels": [
                    {
                        "id": "p2_1",
                        "page": 2,
                        "index_in_page": 1,
                        "role": "medium",
                        "rect": [44, 44, 1152, 1666],
                        "polygon": [[44, 44], [1196, 44], [1196, 1710], [44, 1710]],
                        "image_path": str(pdir / "panels" / "p2_1.png"),
                        "status": "generated",
                        "texts": [{"kind": "narration", "text": "第二页旁白", "pos": [0.16, 0.14], "reading_order": 1}],
                    }
                ],
            },
        ],
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    (pdir / "workbench_meta.json").write_text(json.dumps({"defaults": {}, "panels": {}}), encoding="utf-8")

    # Verify add_bubble without coords picks face-avoiding outer corner!
    b_new, _sc = add_bubble(projects_dir, pid, 1, text="自动避脸新气泡", kind="speech", panel_id="p1_1")
    ov_new = bubble_face_zone_overlap_ratio(
        b_new["x"], b_new["y"], b_new["width"] * 0.5, b_new["height"] * 0.5, [44.0, 44.0, 1152.0, 1666.0]
    )
    assert ov_new <= 0.05

    async def _run() -> None:
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            projects_dir=projects_dir,
            mode="desktop",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        headers = {"Authorization": f"Bearer {info['token']}"}
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/export",
                    headers=headers,
                    json={"formats": ["pdf", "webtoon", "cbz"], "webtoon_width": 720, "webtoon_gutter": 24},
                ) as r:
                    assert r.status == 200, await r.text()
                    exp = await r.json()
                assert exp["ok"] is True
                assert exp["pages"] == 2
                assert exp["pdf_url"]
                assert exp["webtoon_url"] and len(exp["webtoon_urls"]) == 1
                assert exp["cbz_url"] and exp["cbz_url"].endswith(".cbz")

                # Verify EVERY exported artifact is downloadable via HTTP with 200 OK!
                for dl_url in (exp["pdf_url"], exp["webtoon_url"], exp["cbz_url"]):
                    async with session.get(f"{base}{dl_url}") as r_dl:
                        assert r_dl.status == 200, f"Download failed for {dl_url}: {r_dl.status}"
                        assert len(await r_dl.read()) > 100

                # Verify project_detail and pipeline/status expose webtoon_url & cbz_url
                async with session.get(f"{base}/api/workbench/projects/{pid}") as r:
                    det = await r.json()
                assert det["webtoon_url"] == exp["webtoon_url"]
                assert det["cbz_url"] == exp["cbz_url"]

                async with session.get(f"{base}/api/workbench/projects/{pid}/pipeline/status") as r:
                    pst = await r.json()
                assert pst["artifacts"]["webtoon_url"] == exp["webtoon_url"]
                assert pst["artifacts"]["cbz_url"] == exp["cbz_url"]

                # Command Bus tools: page_export_webtoon & page_export_cbz
                async with session.post(
                    f"{base}/api/workbench/tools/invoke",
                    headers=headers,
                    json={"name": "page_export_webtoon", "arguments": {"project_id": pid, "webtoon_width": 640}},
                ) as r:
                    assert r.status == 200
                    assert (await r.json())["result"]["webtoon_url"]

                async with session.post(
                    f"{base}/api/workbench/tools/invoke",
                    headers=headers,
                    json={"name": "page_export_cbz", "arguments": {"project_id": pid}},
                ) as r:
                    assert r.status == 200
                    assert (await r.json())["result"]["cbz_url"].endswith(".cbz")
        finally:
            daemon.stop()

    asyncio.run(_run())


def test_batch_render_auto_visual_qa_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies optional `auto_visual_qa=True` hook during batch render records live `qa_score` + `qa_domain_scores`
    into `workbench_meta.json`, `manifest.json`, and SSE `panel_completed` / `job_completed` events!
    """
    monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "daemon_autoqa.json")
    projects_dir = tmp_path / "outputs"

    async def _run() -> None:
        mock = MockComfyServer(fill_color=(160, 170, 185), textured=True)
        comfy_url = await mock.start()
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=projects_dir,
            mode="desktop",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        headers = {"Authorization": f"Bearer {info['token']}"}

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{base}/api/workbench/jobs",
                    headers=headers,
                    json={
                        "mode": "novel2manga",
                        "title": "自动质检护航测试",
                        "project_id": "auto_qa_batch_demo",
                        "story": "林晓推开工作室的门说道：「今天终于修好了。」陈默微笑点头。",
                        "pages": 1,
                        "style": "full_color_anime",
                        "provider": "comfyui",
                        "architecture": "anima",
                        "steps": 4,
                        "planner_mode": "offline",
                        "auto_visual_qa": True,
                    },
                ) as r:
                    assert r.status == 202
                    job_id = (await r.json())["id"]

                for _ in range(80):
                    async with session.get(f"{base}/api/workbench/jobs/{job_id}") as r:
                        st = await r.json()
                    if st["status"] in ("done", "failed"):
                        break
                    await asyncio.sleep(0.1)

                assert st["status"] == "done", st
                assert st.get("qa_summary") is not None
                assert st["qa_summary"]["panels_audited"] >= 1
                assert st["qa_summary"]["average_score"] >= 80
                for pnl_snap in st["pages"][0]["panels"]:
                    assert pnl_snap.get("qa_score") is not None
                    assert isinstance(pnl_snap.get("qa_domain_scores"), dict)
                    assert "face_head" in pnl_snap["qa_domain_scores"]

                # Verify persisted in workbench_meta.json and returned by get_project_detail!
                wb_meta = json.loads((projects_dir / "auto_qa_batch_demo" / "workbench_meta.json").read_text(encoding="utf-8"))
                assert wb_meta["defaults"]["auto_visual_qa"] is True
                first_pid = st["pages"][0]["panels"][0]["id"]
                assert wb_meta["panels"][first_pid]["qa_score"] >= 80
                assert "body_cybernetics" in wb_meta["panels"][first_pid]["qa_domain_scores"]

                async with session.get(f"{base}/api/workbench/projects/auto_qa_batch_demo") as r:
                    det = await r.json()
                assert det["pages"][0]["panels"][0]["qa_score"] >= 80
                assert det["pages"][0]["panels"][0]["qa_domain_scores"]["scene_environment"] >= 0
        finally:
            daemon.stop()
            await mock.stop()

    asyncio.run(_run())


def test_round1_qa_legacy_manifest_and_step7_score_gating(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression test for Round 1 Black-Box QA backend bugs (#10):
      - P0 #1: Legacy/partial manifests missing `characters[i].slots` (or using `visual_slots` / `gender_token`)
        MUST load cleanly on `/pipeline/status`, `/config`, and `/pipeline/qa/validate` (zero Pydantic crash!).
      - P0 #2: Step 7 QA MUST NOT claim `质检通过` when `score < 80` even if `errors_count == 0`, AND must
        localize `ASPECT_RATIO_MISMATCH` / `ACTUAL_CROP_LOSS` / `EMPTY_PROMPT` in actionable Chinese!
      - P2 #12: `get_project_config` falls back to `manifest.source_text` when `source_story` is empty.
    """
    monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "daemon_r1qa.json")
    projects_dir = tmp_path / "outputs"
    pid = "legacy_partial_demo"
    pdir = projects_dir / pid
    (pdir / "panels").mkdir(parents=True)
    # Deliberately create a very wide panel image inside a tall panel rect to trigger crop/aspect warnings
    Image.new("RGB", (1536, 512), (120, 140, 170)).save(pdir / "panels" / "p1_1.png", "PNG")
    Image.new("RGB", (1536, 512), (140, 120, 170)).save(pdir / "panels" / "p1_2.png", "PNG")
    Image.new("RGB", (1536, 512), (140, 170, 120)).save(pdir / "panels" / "p1_3.png", "PNG")

    legacy_manifest = {
        "project_id": pid,
        "title": "旧版清单兼容测试",
        "mode": "novel2manga",
        "language": "zh",
        "source_text": "深夜的雨落在窗台，林晓默默修好最后的零件，窗外霓虹微亮。",
        "style": {"preset": "full_color_anime", "color_mode": "full_color", "page_width": 1240, "page_height": 1754},
        "characters": [
            {
                "id": "linxiao",
                "name": "林晓",
                "gender_token": "1boy",
                "visual_slots": {"head": "短黑发，深褐眼眸", "upper": "深灰夹克"},
            },
            {
                "id": "no_slots_char",
                "name": "路人甲",
                # Deliberately NO `slots` and NO `visual_slots`!
            },
        ],
        "locations": [{"id": "loc_1", "name": "工作室", "time_of_day": "night"}],
        "pages": [
            {
                "page": 1,
                "template_id": "3_vertical",
                "summary": "P1",
                "panels": [
                    {
                        "id": "p1_1",
                        "page": 1,
                        "index_in_page": 1,
                        "role": "medium",
                        "character_ids": ["linxiao"],
                        "location_id": "loc_1",
                        "rect": [44, 44, 360, 1666],
                        "gen_size": [1536, 512],
                        "image_path": str(pdir / "panels" / "p1_1.png"),
                        "status": "generated",
                        "prompt_natural": "",
                        "prompt_danbooru": "",
                        "texts": [{"kind": "speech", "text": "a" * 60, "pos": [0.5, 0.5], "reading_order": 1}],
                    },
                    {
                        "id": "p1_2",
                        "page": 1,
                        "index_in_page": 2,
                        "role": "medium",
                        "character_ids": ["linxiao"],
                        "location_id": "loc_1",
                        "rect": [430, 44, 360, 1666],
                        "gen_size": [1536, 512],
                        "image_path": str(pdir / "panels" / "p1_2.png"),
                        "status": "generated",
                        "prompt_natural": "",
                        "prompt_danbooru": "",
                        "texts": [{"kind": "speech", "text": "b" * 60, "pos": [0.5, 0.5], "reading_order": 1}],
                    },
                    {
                        "id": "p1_3",
                        "page": 1,
                        "index_in_page": 3,
                        "role": "medium",
                        "character_ids": ["linxiao"],
                        "location_id": "loc_1",
                        "rect": [816, 44, 380, 1666],
                        "gen_size": [1536, 512],
                        "image_path": str(pdir / "panels" / "p1_3.png"),
                        "status": "generated",
                        "prompt_natural": "",
                        "prompt_danbooru": "",
                        "texts": [{"kind": "speech", "text": "c" * 60, "pos": [0.5, 0.5], "reading_order": 1}],
                    },
                ],
            }
        ],
    }
    (pdir / "manifest.json").write_text(json.dumps(legacy_manifest, ensure_ascii=False), encoding="utf-8")
    (pdir / "workbench_meta.json").write_text(json.dumps({"defaults": {}, "panels": {}}), encoding="utf-8")

    async def _run() -> None:
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            projects_dir=projects_dir,
            mode="desktop",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        headers = {"Authorization": f"Bearer {info['token']}"}
        try:
            async with aiohttp.ClientSession() as session:
                # 1. GET /config resolves legacy source_text, visual_slots, gender_token -> gender_tag
                async with session.get(f"{base}/api/workbench/projects/{pid}/config") as r:
                    assert r.status == 200, await r.text()
                    cfg = await r.json()
                assert "林晓默默修好最后的零件" in cfg["script"]["source_story"]
                assert cfg["script"]["total_chars"] > 10
                assert cfg["characters"][0]["gender_tag"] == "1boy"
                assert cfg["characters"][0]["slots"]["head"] == "短黑发，深褐眼眸"
                assert cfg["characters"][1]["slots"]["head"] == ""

                # 2. GET /pipeline/status succeeds with HTTP 200 (zero Pydantic slots crash!)
                async with session.get(f"{base}/api/workbench/projects/{pid}/pipeline/status") as r:
                    assert r.status == 200, await r.text()
                    pst = await r.json()
                qa = pst["validation_summary"]
                assert qa["score"] < 80
                assert qa["passed"] is False, f"Low-score QA should NOT pass: {qa}"
                assert "质检通过" not in qa["summary"]
                assert "需完善优化" in qa["summary"] or "质检未通过" in qa["summary"]
                # Zero opaque generic "建议复核该项配置" fallback labels!
                for chk in qa["checks"]:
                    assert "建议复核该项配置" not in chk["detail"], f"Opaque fallback check: {chk}"

                # 3. Round 2 QA P0 #1: Direct POST /export & /compose on legacy manifest (missing slots / visual_slots)
                #    BEFORE visiting Step 2 MUST succeed with HTTP 200 (zero Pydantic slots 400 crash!)
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/export",
                    headers=headers,
                    json={"formats": ["pdf", "webtoon", "cbz"]},
                ) as r_exp:
                    assert r_exp.status == 200, await r_exp.text()
                    exp_legacy = await r_exp.json()
                assert exp_legacy["ok"] is True
                assert exp_legacy["pdf_url"]
                assert exp_legacy["webtoon_url"]
                assert exp_legacy["cbz_url"]

                # 4. Round 2 QA P1 #6: Deterministic Visual QA defects use plain Chinese (zero raw English jump jargon!)
                #    Create bright panel p1_2 next to dark panel p1_1 in same location to trigger scene_palette_drift
                Image.new("RGB", (256, 256), (18, 22, 34)).save(pdir / "panels" / "p1_1.png", "PNG")
                Image.new("RGB", (256, 256), (245, 240, 225)).save(pdir / "panels" / "p1_2.png", "PNG")
                async with session.post(
                    f"{base}/api/workbench/visual-qa/panel",
                    headers=headers,
                    json={"project_id": pid, "panel_id": "p1_2", "audit_scope": "scene"},
                ) as r_qa_sc:
                    assert r_qa_sc.status == 200
                    qa_sc = await r_qa_sc.json()
                assert qa_sc["defects"], "Expected cross-panel scene_palette_drift defect"
                desc_zh = qa_sc["defects"][0]["description"]
                assert "同场景相邻分格" in desc_zh
                assert "Cross-panel scene/lighting jump" not in desc_zh
        finally:
            daemon.stop()

    asyncio.run(_run())


def test_milestone2_starter_stories_whole_book_qa_smart_bubbles_and_page_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end test for ALL Milestone 2 backend deliverables (#27):
      1. GET /api/workbench/starter-stories & bootstrap.starter_stories (3 rich Chinese templates)
      2. POST /api/workbench/visual-qa/project & Command Bus `project_visual_qa` (whole-book audit + pending page)
      3. POST /api/workbench/projects/{id}/pages/{page}/smart-bubbles & Command Bus `page_smart_bubbles`
         (anti-face-overlap relocation, force_all, 8-way tail_dir, WS `scene_patch`, recomposed PNG)
      4. POST /api/workbench/visual-qa/page-repair & Command Bus `page_auto_repair`
         (batch sequential repair + per-panel WS `scene_patch` + post-repair QA improvement)
    """
    from mangaflow_studio_core.lettering_export import bubble_face_zone_overlap_ratio

    monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "daemon_m2.json")
    projects_dir = tmp_path / "outputs"
    pid = "milestone2_book_demo"
    pdir = projects_dir / pid
    (pdir / "panels").mkdir(parents=True)
    (pdir / "pages").mkdir(parents=True)

    from PIL import ImageDraw

    def _make_scene_panel(base_rgb: tuple[int, int, int]) -> Image.Image:
        im = Image.new("RGB", (320, 320), base_rgb)
        d = ImageDraw.Draw(im)
        r, g, b = base_rgb
        shade = (max(0, r - 20), max(0, g - 20), max(0, b - 20))
        hi = (min(255, r + 28), min(255, g + 26), min(255, b + 24))
        d.rectangle((0, 212, 319, 319), fill=shade)
        d.ellipse((98, 66, 222, 190), fill=hi, outline=(18, 20, 26), width=4)
        d.rectangle((88, 190, 232, 314), fill=shade, outline=(18, 20, 26), width=4)
        return im

    # Page 1: 2 consistent dark evening panels
    _make_scene_panel((35, 42, 58)).save(pdir / "panels" / "p1_1.png", "PNG")
    _make_scene_panel((42, 48, 65)).save(pdir / "panels" / "p1_2.png", "PNG")
    # Page 2: p2_1 dark evening -> p2_2 blinding bright white (triggers cross-panel scene_palette_drift!)
    _make_scene_panel((28, 34, 48)).save(pdir / "panels" / "p2_1.png", "PNG")
    _make_scene_panel((248, 245, 236)).save(pdir / "panels" / "p2_2.png", "PNG")
    # Page 3: intentionally unrendered pending panel

    manifest = {
        "project_id": pid,
        "title": "里程碑二全书测试",
        "mode": "novel2manga",
        "language": "zh",
        "style": {"preset": "full_color_anime", "color_mode": "full_color", "reading_direction": "rtl", "page_width": 1240, "page_height": 1754},
        "characters": [
            {
                "id": "linchuan",
                "name": "林川",
                "gender_tag": "1boy",
                "slots": {"head": "短黑发，暖深褐眼眸", "upper": "暖褐帆布夹克"},
            }
        ],
        "locations": [{"id": "loc_tram", "name": "雨夜空轨", "time_of_day": "night", "lighting": "dim indigo night with warm tungsten"}],
        "pages": [
            {
                "page": 1,
                "template_id": "2_horizontal",
                "page_mood": "present",
                "summary": "开场雨夜空轨",
                "panels": [
                    {
                        "id": "p1_1",
                        "page": 1,
                        "index_in_page": 1,
                        "role": "medium",
                        "character_ids": ["linchuan"],
                        "location_id": "loc_tram",
                        "rect": [44, 44, 1152, 800],
                        "image_path": str(pdir / "panels" / "p1_1.png"),
                        "status": "generated",
                        "texts": [{"kind": "speech", "text": "下一站是海风街吗？", "pos": [0.50, 0.28], "reading_order": 1}],
                    },
                    {
                        "id": "p1_2",
                        "page": 1,
                        "index_in_page": 2,
                        "role": "closeup",
                        "character_ids": ["linchuan"],
                        "location_id": "loc_tram",
                        "rect": [44, 880, 1152, 800],
                        "image_path": str(pdir / "panels" / "p1_2.png"),
                        "status": "generated",
                        "texts": [],
                    },
                ],
            },
            {
                "page": 2,
                "template_id": "2_horizontal",
                "page_mood": "flashback",
                "summary": "回忆光影跳变测试页",
                "panels": [
                    {
                        "id": "p2_1",
                        "page": 2,
                        "index_in_page": 1,
                        "role": "medium",
                        "character_ids": ["linchuan"],
                        "location_id": "loc_tram",
                        "rect": [44, 44, 1152, 800],
                        "image_path": str(pdir / "panels" / "p2_1.png"),
                        "status": "generated",
                        "texts": [],
                    },
                    {
                        "id": "p2_2",
                        "page": 2,
                        "index_in_page": 2,
                        "role": "medium",
                        "character_ids": ["linchuan"],
                        "location_id": "loc_tram",
                        "rect": [44, 880, 1152, 800],
                        "image_path": str(pdir / "panels" / "p2_2.png"),
                        "status": "generated",
                        "texts": [],
                    },
                ],
            },
            {
                "page": 3,
                "template_id": "full_bleed",
                "page_mood": "time_bridge",
                "summary": "待绘制页",
                "panels": [
                    {
                        "id": "p3_1",
                        "page": 3,
                        "index_in_page": 1,
                        "role": "scenery",
                        "character_ids": [],
                        "location_id": "loc_tram",
                        "rect": [44, 44, 1152, 1666],
                        "status": "pending",
                        "texts": [],
                    }
                ],
            },
        ],
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    (pdir / "workbench_meta.json").write_text(
        json.dumps({"defaults": {"provider": "comfyui", "architecture": "anima", "steps": 4}, "panels": {}}),
        encoding="utf-8",
    )

    async def _run() -> None:
        # MockComfy returns matching dark evening tone (34, 40, 56) so repairing p2_2 cures the scene lighting jump!
        mock = MockComfyServer(fill_color=(34, 40, 56), textured=True)
        comfy_url = await mock.start()
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=projects_dir,
            mode="desktop",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        headers = {"Authorization": f"Bearer {info['token']}"}

        try:
            async with aiohttp.ClientSession() as session:
                ws = await session.ws_connect(f"{base}/api/workbench/ws", headers=headers)
                assert (await ws.receive_json())["type"] == "connected"

                # 1. Starter Sample Stories API + bootstrap inclusion
                async with session.get(f"{base}/api/workbench/starter-stories") as r:
                    assert r.status == 200
                    ss = await r.json()
                assert ss["count"] == 3
                preset_ids = {p["id"] for p in (await (await session.get(f"{base}/api/workbench/pro-presets")).json())["presets"]}
                for st in ss["stories"]:
                    assert st["pro_preset_id"] in preset_ids
                    assert st["char_count"] >= 500
                    assert len(st["cover_gradient"]) == 2
                    assert st["preview_hook"]

                # Verify project_detail & scene expose character_ids + page_mood for Pinboard & Filmstrip Wall
                async with session.get(f"{base}/api/workbench/projects/{pid}") as r:
                    det = await r.json()
                assert det["pages"][0]["panels"][0]["character_ids"] == ["linchuan"]
                assert det["pages"][1]["page_mood"] == "flashback"

                # 2. Whole-Book Visual QA Overview (POST /visual-qa/project + Command Bus `project_visual_qa`)
                async with session.post(
                    f"{base}/api/workbench/visual-qa/project",
                    headers=headers,
                    json={"project_id": pid},
                ) as r:
                    assert r.status == 200, await r.text()
                    proj_qa = await r.json()
                assert proj_qa["total_pages"] == 3
                assert proj_qa["pages_audited"] == 2
                assert proj_qa["flagged_panels_count"] == 1
                assert proj_qa["pages"][0]["score"] == 100
                assert proj_qa["pages"][1]["flagged_panel_ids"] == ["p2_2"]
                assert proj_qa["pages"][1]["page_mood"] == "flashback"
                assert proj_qa["pages"][2]["health_level"] == "pending"
                assert proj_qa["pages"][2]["rendered_count"] == 0
                assert proj_qa["summary"]

                async with session.post(
                    f"{base}/api/workbench/tools/invoke",
                    headers=headers,
                    json={"name": "project_visual_qa", "arguments": {"project_id": pid}},
                ) as r:
                    assert r.status == 200
                    assert (await r.json())["result"]["flagged_panels_count"] == 1

                # 3. 1-Click Smart Bubble Auto-Layout + 8-Way Tail Compass
                # Manually place a bubble dead center inside p1_1 portrait head zone with 8-way tail_dir="t"
                async with session.get(f"{base}/api/workbench/projects/{pid}/pages/1/scene") as r:
                    sc_p1 = (await r.json())["scene"]
                assert sc_p1["panels"][0]["character_ids"] == ["linchuan"]
                b0 = dict(sc_p1["bubbles"][0])
                b0["x"] = 44.0 + 1152.0 * 0.50
                b0["y"] = 44.0 + 800.0 * 0.28
                b0["tail_dir"] = "t"
                b0["manual_position"] = True
                async with session.put(
                    f"{base}/api/workbench/projects/{pid}/pages/1/scene",
                    headers=headers,
                    json={"bubbles": [b0]},
                ) as r:
                    assert r.status == 200

                # With force_all=False, pinned manual_position stays put (relocated_count == 0)
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/pages/1/smart-bubbles",
                    headers=headers,
                    json={"force_all": False},
                ) as r:
                    assert r.status == 200
                    sb_pinned = await r.json()
                assert sb_pinned["relocated_count"] == 0
                assert (await ws.receive_json())["data"]["reason"] == "smart_bubbles"

                # With force_all=True, bubble relocates cleanly out of upper-center head zone & recomposes page!
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/pages/1/smart-bubbles",
                    headers=headers,
                    json={"force_all": True},
                ) as r:
                    assert r.status == 200, await r.text()
                    sb_res = await r.json()
                assert sb_res["ok"] is True
                assert sb_res["relocated_count"] == 1
                assert sb_res["page_image_url"]
                moved_b = sb_res["scene"]["bubbles"][0]
                ov_after = bubble_face_zone_overlap_ratio(
                    moved_b["x"], moved_b["y"], moved_b["width"] * 0.5, moved_b["height"] * 0.5, [44.0, 44.0, 1152.0, 800.0]
                )
                assert ov_after <= 0.10
                assert (await ws.receive_json())["data"]["reason"] == "smart_bubbles"

                # Command Bus `bubble_update` supports 8-way tail_dir ("r") + `page_smart_bubbles` works
                async with session.post(
                    f"{base}/api/workbench/tools/invoke",
                    headers=headers,
                    json={
                        "name": "bubble_update",
                        "arguments": {"project_id": pid, "page": 1, "bubble_id": moved_b["id"], "tail_dir": "r"},
                    },
                ) as r:
                    assert r.status == 200
                    assert (await r.json())["result"]["bubble"]["tail_dir"] == "r"
                assert (await ws.receive_json())["type"] == "bubble_updated"

                async with session.post(
                    f"{base}/api/workbench/tools/invoke",
                    headers=headers,
                    json={"name": "page_smart_bubbles", "arguments": {"project_id": pid, "page": 1, "force_all": True}},
                ) as r:
                    assert r.status == 200
                    assert (await r.json())["result"]["ok"] is True
                assert (await ws.receive_json())["data"]["reason"] == "smart_bubbles"

                # 4. Batch Page Auto-Repair (`POST /visual-qa/page-repair` + Command Bus `page_auto_repair`)
                async with session.post(
                    f"{base}/api/workbench/visual-qa/page-repair",
                    headers=headers,
                    json={"project_id": pid, "page": 2, "max_panels": 4, "seed": 5150},
                ) as r:
                    assert r.status == 200, await r.text()
                    pr_res = await r.json()
                assert pr_res["status"] == "repaired"
                assert pr_res["panels_attempted"] == 1
                assert pr_res["repaired_count"] == 1
                assert pr_res["score_after"] > pr_res["score_before"]
                assert pr_res["score_after"] == 100

                ws_p = await ws.receive_json()
                assert ws_p["type"] == "scene_patch"
                assert ws_p["data"]["reason"] == "page_auto_repair_panel"
                assert ws_p["data"]["panel_id"] == "p2_2"
                ws_done = await ws.receive_json()
                assert ws_done["type"] == "scene_patch"
                assert ws_done["data"]["reason"] == "page_auto_repair_complete"

                # Calling Command Bus `page_auto_repair` on already-repaired page 2 returns clean!
                async with session.post(
                    f"{base}/api/workbench/tools/invoke",
                    headers=headers,
                    json={"name": "page_auto_repair", "arguments": {"project_id": pid, "page": 2}},
                ) as r:
                    assert r.status == 200
                    pr_clean = (await r.json())["result"]
                assert pr_clean["status"] == "clean"
                assert pr_clean["panels_attempted"] == 0

                # 5. Round 4 QA P0 #1: Copied/renamed project folder WITH existing `scene/page_01.json` carrying stale
                #    original `project_id` MUST canonicalize `scene["project_id"]` to the renamed folder ID so
                #    PUT /scene and POST /smart-bubbles return HTTP 200 (never 404)!
                renamed_pid = "milestone2_book_renamed_copy"
                shutil.copytree(pdir, projects_dir / renamed_pid)
                stale_scene_path = projects_dir / renamed_pid / "scene" / "page_01.json"
                stale_scene = json.loads(stale_scene_path.read_text(encoding="utf-8"))
                assert stale_scene["project_id"] == pid  # Confirm stale ID on disk!

                async with session.get(f"{base}/api/workbench/projects/{renamed_pid}/pages/1/scene") as r:
                    assert r.status == 200
                    loaded_renamed = await r.json()
                assert loaded_renamed["project_id"] == renamed_pid
                assert loaded_renamed["scene"]["project_id"] == renamed_pid

                # Using scene["project_id"] directly for PUT /scene & smart-bubbles MUST succeed with HTTP 200!
                live_pid_from_scene = loaded_renamed["scene"]["project_id"]
                async with session.put(
                    f"{base}/api/workbench/projects/{live_pid_from_scene}/pages/1/scene",
                    headers=headers,
                    json={"bubbles": loaded_renamed["scene"]["bubbles"]},
                ) as r:
                    assert r.status == 200, await r.text()

                async with session.post(
                    f"{base}/api/workbench/projects/{live_pid_from_scene}/pages/1/smart-bubbles",
                    headers=headers,
                    json={"force_all": True},
                ) as r:
                    assert r.status == 200, await r.text()
                    assert (await r.json())["scene"]["project_id"] == renamed_pid

                await ws.close()
        finally:
            daemon.stop()
            await mock.stop()

    asyncio.run(_run())


def test_milestone3_studio_doctor_and_launcher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies Milestone 3 Studio Doctor (`GET /api/workbench/doctor`, Command Bus `studio_doctor`,
    zero Civitai API Key exposure, graceful offline fallback) AND `launch_studio.bat` integrity.
    """
    from mangaflow_studio_core import character_templates as ct_mod
    from mangaflow_studio_core import doctor as doc_mod
    from mangaflow_studio_core import lora_hub as lh_mod
    from PIL import ImageDraw

    from mangaflow_studio_core import vram_manager as vm_mod

    monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "daemon_m3.json")
    monkeypatch.setattr(ct_mod, "CHARACTER_TEMPLATES_DIR", tmp_path / "m3_char_templates")
    monkeypatch.setattr(vm_mod, "STUDIO_SETTINGS_FILE", tmp_path / "m3_studio_settings.json")
    monkeypatch.setattr(
        vm_mod,
        "query_nvidia_smi",
        lambda: {"gpu_available": True, "gpu_name": "Mock RTX 3090", "used_mib": 1200, "total_mib": 24576, "free_mib": 23376, "utilization_pct": 5},
    )
    monkeypatch.setattr(
        doc_mod,
        "get_gflow_status",
        lambda: {
            "ok": True,
            "installed": True,
            "authenticated": True,
            "credits": 5000,
            "active_video_models": [{"name": "veo_3_1_lite", "alias": "veo-lite"}],
            "ffmpeg_available": True,
            "zero_vram": True,
        },
    )
    monkeypatch.setattr(doc_mod, "find_ffmpeg_exe", lambda: "ffmpeg.exe")
    prefs_file = tmp_path / "m3_studio_prefs.json"
    secret_civitai_key = "mock_civitai_token_99887766554433221100aabbcc"
    prefs_file.write_text(json.dumps({"civitai_api_key": secret_civitai_key}), encoding="utf-8")
    monkeypatch.setattr(lh_mod, "STUDIO_PREFS_FILE", prefs_file)
    monkeypatch.delenv("CIVITAI_API_KEY", raising=False)

    # 1. Verify Windows launcher exists & has zero hardcoded secrets
    launcher = STUDIO_ROOT / "launch_studio.bat"
    assert launcher.is_file()
    launcher_txt = launcher.read_text(encoding="utf-8")
    assert ".venv\\Scripts\\python.exe" in launcher_txt
    assert "desktop_app.py" in launcher_txt
    assert "8765" in launcher_txt
    assert "civitai_api_key" not in launcher_txt.lower()

    class _FullReadyMockComfy(MockComfyServer):
        async def _object_info(self, req: web.Request) -> web.Response:
            node = req.match_info["node"]
            if node == "BiRefNetUltra":
                return web.json_response({"BiRefNetUltra": {"input": {"required": {}}}})
            if node == "LoraLoaderModelOnly":
                return web.json_response({
                    "LoraLoaderModelOnly": {
                        "input": {
                            "required": {
                                "lora_name": [[
                                    "moss_image_charref_v2.safetensors",
                                    r"MOSS\Style\MOSS-Image-Anime-LoRA.safetensors",
                                    r"MOSS\Style\Emotional_Watercolor_Moss.safetensors",
                                ]]
                            }
                        }
                    }
                })
            return await super()._object_info(req)

    async def _run() -> None:
        mock = _FullReadyMockComfy()
        comfy_url = await mock.start()
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=tmp_path / "outputs",
            mode="desktop",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        headers = {"Authorization": f"Bearer {info['token']}"}

        try:
            async with aiohttp.ClientSession() as session:
                # 2. Full green health check with online mock ComfyUI + configured Civitai key (ZERO key leak!)
                async with session.get(f"{base}/api/workbench/doctor") as r:
                    assert r.status == 200
                    raw_text = await r.text()
                    doc = json.loads(raw_text)

                assert doc["ok"] is True
                assert doc["health_level"] == "green"
                assert doc["comfyui_online"] is True
                assert doc["civitai_configured"] is True
                assert doc["counts"]["total"] == 9
                assert doc["counts"]["ok"] == 9
                assert doc["counts"]["error"] == 0
                assert doc["summary"]

                # Strict security check: NEVER expose raw Civitai API key or prefix anywhere in /doctor!
                assert secret_civitai_key not in raw_text
                assert secret_civitai_key[:8] not in raw_text
                assert secret_civitai_key[-6:] not in raw_text

                by_id = {c["id"]: c for c in doc["checks"]}
                assert set(by_id.keys()) == {
                    "comfyui_connection",
                    "moss_models_and_loras",
                    "manga_fonts",
                    "character_templates",
                    "civitai_api_key",
                    "desktop_shell",
                    "gpu_vram_guard",
                    "gflow_cloud_studio",
                    "ffmpeg_cpu_encoder",
                }
                assert by_id["civitai_api_key"]["meta"] == {"configured": True}
                assert by_id["manga_fonts"]["status"] == "ok"
                assert by_id["character_templates"]["meta"]["count"] == 0

                # 3. Command Bus tool `studio_doctor` with offline ComfyUI URL -> graceful amber, zero crash!
                async with session.post(
                    f"{base}/api/workbench/tools/invoke",
                    headers=headers,
                    json={"name": "studio_doctor", "arguments": {"comfy_url": "http://127.0.0.1:1"}},
                ) as r:
                    assert r.status == 200
                    cb_doc = (await r.json())["result"]
                assert cb_doc["ok"] is True
                assert cb_doc["comfyui_online"] is False
                assert cb_doc["health_level"] == "amber"
                assert cb_doc["counts"]["warn"] >= 2
        finally:
            daemon.stop()
            await mock.stop()

    asyncio.run(_run())


def test_milestone4_wave_a_visual_fx_layout_director_and_chips_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Comprehensive Milestone 4 Wave A E2E + Pixel-Diff verification:
    - Rank #1: SFX Art Typography (`impact_red` etc.), Procedural Panel FX (`focus_lines` strictly clipped inside panel),
      Vector Emotion Stickers (`sweat_drop` add/render/delete + `PUT /scene` persistence).
    - Rank #2: Live Canvas Panel Layout Director (`GET /page-templates` normalized slots, non-destructive template switch
      4->3->5 preserving art & bubbles, atomic panel swap `p1_1 <-> p1_2` swapping pixels/history/prompts/bubbles,
      page style `page_mood='flashback'` dark gutter pixel verification + lossless `gutter_scale` round-trip).
    - Rank #5: Visual Director Chips (4 axes x 5 = 20 chips, idempotent bilingual compilation, `role` sync, 0 drift warnings)
      and Any-Two-Version A/B Compare (`POST` & `GET /compare-versions` with structured `diffs` & image URLs).
    - All 10 new Command Bus tools invoked cleanly via `/api/workbench/tools/invoke`.
    """
    monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "daemon_wave_a.json")
    projects_dir = tmp_path / "outputs"

    def _pixel_diff_count(im_a: Image.Image, im_b: Image.Image, box: tuple[int, int, int, int]) -> int:
        ba = im_a.crop(box).convert("RGB").tobytes()
        bb = im_b.crop(box).convert("RGB").tobytes()
        return sum(
            1
            for i in range(0, min(len(ba), len(bb)), 3)
            if abs(ba[i] - bb[i]) + abs(ba[i + 1] - bb[i + 1]) + abs(ba[i + 2] - bb[i + 2]) > 18
        )

    async def _run() -> None:
        mock = MockComfyServer()
        comfy_url = await mock.start()
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=projects_dir,
            mode="desktop",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        headers = {"Authorization": f"Bearer {info['token']}"}

        try:
            async with aiohttp.ClientSession() as session:
                # 0. Verify bootstrap & standalone catalogs for Wave A
                async with session.get(f"{base}/api/workbench/bootstrap") as r:
                    assert r.status == 200
                    boot = await r.json()
                assert boot["daemon"]["tools_count"] == 110
                assert len(boot["sfx_presets"]["sfx_styles"]) == 6
                assert len(boot["sfx_presets"]["sfx_quick_bank"]) == 8
                assert len(boot["sfx_presets"]["panel_fx_presets"]) == 4
                assert len(boot["sfx_presets"]["sticker_presets"]) == 6
                assert boot["director_chips"]["chips_count"] == 20
                assert len(boot["director_chips"]["axes"]) == 4
                assert len(boot["page_templates"]) >= 6
                for tpl in boot["page_templates"]:
                    assert len(tpl["slots"]) == tpl["panel_count"]
                    for sl in tpl["slots"]:
                        assert 0.0 <= sl["x"] <= 1.0 and 0.0 <= sl["y"] <= 1.0
                        assert 0.02 <= sl["w"] <= 1.0 and 0.02 <= sl["h"] <= 1.0

                async with session.get(f"{base}/api/workbench/sfx-presets") as r:
                    assert r.status == 200
                    assert len((await r.json())["sfx_styles"]) == 6
                async with session.get(f"{base}/api/workbench/page-templates") as r:
                    assert r.status == 200
                    assert (await r.json())["count"] >= 6
                async with session.get(f"{base}/api/workbench/director-chips") as r:
                    assert r.status == 200
                    assert (await r.json())["chips_count"] == 20

                # 1. Create a 1-page project with 4 panels + distinct artwork + v1/v2 history on p1_1
                async with session.post(
                    f"{base}/api/workbench/projects",
                    headers=headers,
                    json={
                        "title": "WaveA商业工作室验证",
                        "project_id": "wave_a_demo",
                        "source_story": "林川在雨夜街头停住脚步，抬头看向高架列车。他轻声说道：「终于到了。」爱尔莎微笑点头：「别怕，我在。」",
                    },
                ) as r:
                    assert r.status == 201
                async with session.post(
                    f"{base}/api/workbench/projects/wave_a_demo/pipeline/storyboard/plan",
                    headers=headers,
                    json={"pages": 1, "planner_mode": "offline"},
                ) as r:
                    assert r.status == 200

                pdir = projects_dir / "wave_a_demo"
                # Force standard 4-panel template first
                async with session.post(
                    f"{base}/api/workbench/projects/wave_a_demo/pages/1/layout-template",
                    headers=headers,
                    json={"template_id": "wide_crowd_4_asymmetric", "recompose": False},
                ) as r:
                    assert r.status == 200, await r.text()
                    tpl4 = await r.json()
                assert tpl4["panels_count"] == 4

                # Paint distinct solid RGB colors onto p1_1 (red) and p1_2 (blue) + seed distinct prompts & v1/v2 history
                (pdir / "panels").mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (640, 480), (220, 48, 48)).save(pdir / "panels" / "p1_1.png", "PNG")
                Image.new("RGB", (640, 480), (42, 86, 224)).save(pdir / "panels" / "p1_2.png", "PNG")
                Image.new("RGB", (640, 480), (48, 180, 92)).save(pdir / "panels" / "p1_3.png", "PNG")
                Image.new("RGB", (640, 480), (230, 210, 140)).save(pdir / "panels" / "p1_4.png", "PNG")

                h1 = pdir / "history" / "p1_1"
                h1.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (320, 240), (200, 60, 60)).save(h1 / "v001.png", "PNG")
                Image.new("RGB", (320, 240), (220, 48, 48)).save(h1 / "v002.png", "PNG")
                (h1 / "versions.json").write_text(
                    json.dumps(
                        [
                            {
                                "version": 1,
                                "archived_path": str(h1 / "v001.png"),
                                "seed": 1001,
                                "model": "moss_image_sft_int8_convrot.safetensors",
                                "action": "t2i",
                                "timestamp": "2026-12-25T10:00:00",
                                "prompt": "Lin Chuan in brown canvas jacket under night sky",
                                "generation_params": {
                                    "architecture": "moss_image",
                                    "steps": 28,
                                    "cfg": 3.0,
                                    "sampler_name": "euler",
                                    "scheduler": "simple",
                                    "prompt_natural": "Lin Chuan in brown canvas jacket under night sky",
                                },
                            },
                            {
                                "version": 2,
                                "archived_path": str(h1 / "v002.png"),
                                "seed": 2002,
                                "model": "moss_image_sft_int8_convrot.safetensors",
                                "action": "i2i",
                                "timestamp": "2026-12-25T10:05:00",
                                "prompt": "Lin Chuan in brown canvas jacket under dramatic rim light",
                                "generation_params": {
                                    "architecture": "moss_image",
                                    "steps": 36,
                                    "cfg": 3.5,
                                    "sampler_name": "euler",
                                    "scheduler": "simple",
                                    "prompt_natural": "Lin Chuan in brown canvas jacket under dramatic rim light",
                                },
                            },
                        ],
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )

                # Set distinct prompts on p1_1 & p1_2
                async with session.post(
                    f"{base}/api/workbench/projects/wave_a_demo/panels/p1_1/params",
                    headers=headers,
                    json={"prompt_natural": "ALPHA_HERO_ANCHOR brown canvas jacket", "prompt_danbooru": "1boy, brown_jacket"},
                ) as r:
                    assert r.status == 200
                async with session.post(
                    f"{base}/api/workbench/projects/wave_a_demo/panels/p1_2/params",
                    headers=headers,
                    json={"prompt_natural": "BETA_HEROINE_ANCHOR cream pleated dress", "prompt_danbooru": "1girl, white_dress"},
                ) as r:
                    assert r.status == 200

                # Compose clean baseline page PNG
                async with session.post(f"{base}/api/workbench/projects/wave_a_demo/compose", headers=headers) as r:
                    assert r.status == 200
                base_png_path = pdir / "pages" / "page_01.png"
                with Image.open(base_png_path) as im:
                    baseline_img = im.convert("RGB").copy()

                ws = await session.ws_connect(f"{base}/api/workbench/ws", headers=headers)
                assert (await ws.receive_json())["type"] == "connected"

                # ============================================================
                # 2. Rank #1 — Panel FX, Styled SFX Art Typography & Emotion Stickers (Real Pixel Diff!)
                # ============================================================
                async with session.get(f"{base}/api/workbench/projects/wave_a_demo/pages/1/scene") as r:
                    scene0 = (await r.json())["scene"]
                p1_rect = scene0["panels"][0]["rect"]
                p1_box = (p1_rect[0] + 6, p1_rect[1] + 6, p1_rect[0] + p1_rect[2] - 6, p1_rect[1] + p1_rect[3] - 6)

                # 2A. Apply radial focus_lines + screentone_vignette on p1_1 -> pixel diff inside p1_1, 0 spill on gutter!
                async with session.post(
                    f"{base}/api/workbench/projects/wave_a_demo/panels/p1_1/fx",
                    headers=headers,
                    json={
                        "fx_layers": [
                            {"type": "focus_lines", "intensity": 0.85, "density": 0.8, "color": "#111111"},
                            {"type": "screentone_vignette", "intensity": 0.7, "density": 0.7, "color": "#111111"},
                        ],
                        "recompose": True,
                    },
                ) as r:
                    assert r.status == 200, await r.text()
                    fx_res = await r.json()
                assert fx_res["ok"] is True
                assert len(fx_res["fx_layers"]) == 2
                evt_fx = await ws.receive_json()
                assert evt_fx["type"] == "scene_patch" and evt_fx["data"]["reason"] == "panel_fx_updated"

                with Image.open(base_png_path) as im:
                    after_fx_img = im.convert("RGB").copy()
                fx_diff = _pixel_diff_count(baseline_img, after_fx_img, p1_box)
                assert fx_diff > 5000, f"Expected substantial procedural FX pixels inside p1_1, got {fx_diff}"
                # Top-left outer gutter (2..22, 2..22) must stay untouched white (strictly clipped inside panel mask!)
                assert _pixel_diff_count(baseline_img, after_fx_img, (2, 2, 22, 22)) == 0

                # 2B. Add styled SFX bubble (`impact_red`) via Command Bus `bubble_add` + recompose
                async with session.post(
                    f"{base}/api/workbench/tools/invoke",
                    headers=headers,
                    json={
                        "name": "bubble_add",
                        "arguments": {
                            "project_id": "wave_a_demo",
                            "page": 1,
                            "panel_id": "p1_2",
                            "text": "轰隆!!",
                            "kind": "sfx",
                            "pos_x": 0.5,
                            "pos_y": 0.5,
                            "font_size": 68,
                            "sfx_style": "impact_red",
                            "sfx_shadow": True,
                            "sfx_scale_y": 1.2,
                        },
                    },
                ) as r:
                    assert r.status == 200, await r.text()
                    sfx_bub = (await r.json())["result"]["bubble"]
                assert sfx_bub["sfx_style"] == "impact_red"
                evt_bub = await ws.receive_json()
                assert evt_bub["type"] == "bubble_added"

                # 2C. Add vector emotion sticker (`sweat_drop`) via REST -> verify pixel diff, then DELETE -> verify restored!
                p3_rect = scene0["panels"][2]["rect"]
                st_x = p3_rect[0] + p3_rect[2] * 0.5
                st_y = p3_rect[1] + p3_rect[3] * 0.5
                st_box = (int(st_x - 50), int(st_y - 50), int(st_x + 50), int(st_y + 50))
                async with session.post(
                    f"{base}/api/workbench/projects/wave_a_demo/pages/1/stickers",
                    headers=headers,
                    json={"kind": "sweat_drop", "panel_id": "p1_3", "x": st_x, "y": st_y, "size": 76, "recompose": True},
                ) as r:
                    assert r.status == 200, await r.text()
                    st_res = await r.json()
                sticker_id = st_res["sticker"]["id"]
                assert st_res["total_stickers"] == 1
                evt_st = await ws.receive_json()
                assert evt_st["type"] == "scene_patch" and evt_st["data"]["reason"] == "sticker_added"

                with Image.open(base_png_path) as im:
                    after_st_img = im.convert("RGB").copy()
                assert _pixel_diff_count(after_fx_img, after_st_img, st_box) > 300
                # Also verify styled SFX actually rendered vivid pixels in p1_2!
                p2_rect = scene0["panels"][1]["rect"]
                p2_box = (p2_rect[0] + 6, p2_rect[1] + 6, p2_rect[0] + p2_rect[2] - 6, p2_rect[1] + p2_rect[3] - 6)
                assert _pixel_diff_count(after_fx_img, after_st_img, p2_box) > 400

                # Test PUT /scene persistence for stickers
                async with session.put(
                    f"{base}/api/workbench/projects/wave_a_demo/pages/1/scene",
                    headers=headers,
                    json={
                        "stickers": [
                            {**st_res["sticker"], "size": 90, "rotation": 15.0},
                        ]
                    },
                ) as r:
                    assert r.status == 200
                    assert (await r.json())["stickers_count"] == 1

                # Delete sticker -> verify removed & WS broadcast
                async with session.delete(
                    f"{base}/api/workbench/projects/wave_a_demo/pages/1/stickers/{sticker_id}",
                    headers=headers,
                ) as r:
                    assert r.status == 200
                    del_res = await r.json()
                assert del_res["remaining_stickers"] == 0
                evt_del = await ws.receive_json()
                assert evt_del["type"] == "scene_patch" and evt_del["data"]["reason"] == "sticker_deleted"

                # ============================================================
                # 3. Rank #2 — Live Panel Swap, Template Switch & Page Style / Lossless Gutter Scale
                # ============================================================
                # 3A. Atomic Panel Swap (p1_1 red + ALPHA + v1/v2 history <-> p1_2 blue + BETA)
                async with session.post(
                    f"{base}/api/workbench/projects/wave_a_demo/pages/1/swap-panels",
                    headers=headers,
                    json={"panel_a_id": "p1_1", "panel_b_id": "p1_2", "recompose": True},
                ) as r:
                    assert r.status == 200, await r.text()
                    swap_res = await r.json()
                assert swap_res["ok"] is True
                evt_sw = await ws.receive_json()
                assert evt_sw["type"] == "scene_patch" and evt_sw["data"]["reason"] == "panels_swapped"

                # Verify pixel artwork actually swapped on disk!
                with Image.open(pdir / "panels" / "p1_1.png") as im1:
                    c1 = im1.convert("RGB").getpixel((50, 50))
                with Image.open(pdir / "panels" / "p1_2.png") as im2:
                    c2 = im2.convert("RGB").getpixel((50, 50))
                assert c1[2] > 180 and c1[0] < 80, f"Expected p1_1 to now hold BLUE artwork, got {c1}"
                assert c2[0] > 180 and c2[2] < 80, f"Expected p1_2 to now hold RED artwork, got {c2}"

                # Verify prompts & version history moved cleanly to p1_2!
                sp1 = next(p for p in swap_res["scene"]["panels"] if p["id"] == "p1_1")
                sp2 = next(p for p in swap_res["scene"]["panels"] if p["id"] == "p1_2")
                assert "BETA_HEROINE_ANCHOR" in sp1["generation_params"]["prompt_natural"]
                assert "ALPHA_HERO_ANCHOR" in sp2["generation_params"]["prompt_natural"]
                assert len(sp2["generation_params"]["versions"]) == 2
                # Verify SFX bubble that was in p1_2 followed its panel to p1_1!
                moved_sfx = next(b for b in swap_res["scene"]["bubbles"] if b["id"] == sfx_bub["id"])
                assert moved_sfx["panel_id"] == "p1_1"

                # 3B. Non-destructive Layout Template Switch (4 -> 3 -> 5 panels, zero lost bubbles!)
                bubbles_before_switch = len(swap_res["scene"]["bubbles"])
                async with session.post(
                    f"{base}/api/workbench/projects/wave_a_demo/pages/1/layout-template",
                    headers=headers,
                    json={"template_id": "wide_group_3_cinematic", "recompose": True},
                ) as r:
                    assert r.status == 200, await r.text()
                    sw3 = await r.json()
                assert sw3["panels_count"] == 3
                assert len(sw3["scene"]["bubbles"]) == bubbles_before_switch
                assert sw3["scene"]["panels"][0]["image_path"]
                evt_tpl = await ws.receive_json()
                assert evt_tpl["type"] == "scene_patch" and evt_tpl["data"]["reason"] == "layout_template_applied"

                async with session.post(
                    f"{base}/api/workbench/projects/wave_a_demo/pages/1/layout-template",
                    headers=headers,
                    json={"template_id": "psych_5_montage", "recompose": True},
                ) as r:
                    assert r.status == 200
                    sw5 = await r.json()
                assert sw5["panels_count"] == 5
                assert len(sw5["scene"]["bubbles"]) == bubbles_before_switch
                _ = await ws.receive_json()

                # 3C. Page Style Director: page_mood='flashback' (dark gutter RGB), border_width, lossless gutter_scale, bleed!
                orig_rect_p1 = list(sw5["scene"]["panels"][0]["rect"])
                async with session.post(
                    f"{base}/api/workbench/projects/wave_a_demo/pages/1/style",
                    headers=headers,
                    json={
                        "page_mood": "flashback",
                        "border_width": 8,
                        "gutter_scale": 1.5,
                        "panel_bleed_map": {"p1_1": True},
                        "recompose": True,
                    },
                ) as r:
                    assert r.status == 200, await r.text()
                    sty_res = await r.json()
                assert sty_res["page_mood"] == "flashback"
                assert sty_res["border_width"] == 8
                assert sty_res["gutter_scale"] == 1.5
                assert sty_res["panel_bleed_map"]["p1_1"] is True
                shrunk_rect_p1 = sty_res["scene"]["panels"][0]["rect"]
                assert shrunk_rect_p1[2] < orig_rect_p1[2] and shrunk_rect_p1[3] < orig_rect_p1[3]
                evt_sty = await ws.receive_json()
                assert evt_sty["type"] == "scene_patch" and evt_sty["data"]["reason"] == "page_style_updated"

                # Pixel-verify dark flashback gutter (24, 26, 32) on composed PNG!
                with Image.open(base_png_path) as fb_im:
                    gutter_px = fb_im.convert("RGB").getpixel((8, 8))
                assert gutter_px == (24, 26, 32), f"Expected flashback dark gutter (24,26,32), got {gutter_px}"

                # Lossless round-trip: reset gutter_scale back to 1.0 -> exact original rect restored!
                async with session.post(
                    f"{base}/api/workbench/projects/wave_a_demo/pages/1/style",
                    headers=headers,
                    json={"gutter_scale": 1.0, "recompose": False},
                ) as r:
                    assert r.status == 200
                    sty_reset = await r.json()
                assert sty_reset["scene"]["panels"][0]["rect"] == orig_rect_p1
                _ = await ws.receive_json()

                # ============================================================
                # 4. Rank #5 — Visual Director Chips & Any-Two-Version A/B Compare
                # ============================================================
                async with session.post(
                    f"{base}/api/workbench/projects/wave_a_demo/panels/p1_1/director-chips",
                    headers=headers,
                    json={"chips": ["extreme_closeup", "dutch_tilt", "rim_light", "tense_suspense"]},
                ) as r:
                    assert r.status == 200, await r.text()
                    dc1 = await r.json()
                assert dc1["ok"] is True
                assert dc1["role"] == "closeup"
                assert "BETA_HEROINE_ANCHOR" in dc1["prompt_natural"]
                assert "[Director:" in dc1["prompt_natural"]
                assert "dutch angle" in dc1["prompt_danbooru"]
                assert dc1["generation_params"]["director_chips"] == [
                    "extreme_closeup",
                    "dutch_tilt",
                    "rim_light",
                    "tense_suspense",
                ]
                evt_dc = await ws.receive_json()
                assert evt_dc["type"] == "panel_params_updated"

                # Idempotent re-application: switching chips cleanly replaces prior [Director: ...] without duplication!
                async with session.post(
                    f"{base}/api/workbench/projects/wave_a_demo/panels/p1_1/director-chips",
                    headers=headers,
                    json={"chips": ["wide_establishing", "soft_daylight"]},
                ) as r:
                    assert r.status == 200
                    dc2 = await r.json()
                assert dc2["role"] == "establishing"
                assert dc2["prompt_natural"].count("[Director:") == 1
                assert "BETA_HEROINE_ANCHOR" in dc2["prompt_natural"]
                assert "dutch angle" not in dc2["prompt_danbooru"]
                assert "establishing shot" in dc2["prompt_danbooru"]
                _ = await ws.receive_json()

                # Zero micro-drift triggers in any compiled Director Chip prompt!
                async with session.post(
                    f"{base}/api/workbench/characters/drift-lint",
                    headers=headers,
                    json={
                        "characters": [
                            {
                                "id": "dc_check",
                                "name": "芯片验证",
                                "slots": {"head": dc1["prompt_natural"], "upper": dc2["prompt_natural"]},
                            }
                        ]
                    },
                ) as r:
                    assert r.status == 200
                    assert (await r.json())["warnings_count"] == 0

                # Any-Two-Version A/B Compare (POST & GET on p1_2 which now holds v1 & v2 after swap!)
                async with session.post(
                    f"{base}/api/workbench/projects/wave_a_demo/panels/p1_2/compare-versions",
                    headers=headers,
                    json={"version_a": 1, "version_b": 2},
                ) as r:
                    assert r.status == 200, await r.text()
                    cmp_post = await r.json()
                assert cmp_post["ok"] is True
                assert cmp_post["version_a"]["version"] == 1 and cmp_post["version_a"]["seed"] == 1001
                assert cmp_post["version_b"]["version"] == 2 and cmp_post["version_b"]["seed"] == 2002
                diff_fields = {d["field"]: d for d in cmp_post["diffs"]}
                assert "seed" in diff_fields and diff_fields["seed"]["label_zh"] == "随机种子"
                assert "steps" in diff_fields and diff_fields["steps"]["before"] == 28 and diff_fields["steps"]["after"] == 36
                assert "prompt_natural" in diff_fields

                # Verify both archived version image URLs actually serve HTTP 200 PNGs!
                for ver_key in ("version_a", "version_b"):
                    async with session.get(f"{base}{cmp_post[ver_key]['image_url']}") as r_img:
                        assert r_img.status == 200
                        assert r_img.content_type == "image/png"

                async with session.get(
                    f"{base}/api/workbench/projects/wave_a_demo/panels/p1_2/compare-versions?version_a=1&version_b=2"
                ) as r:
                    assert r.status == 200
                    cmp_get = await r.json()
                assert cmp_get["diffs"] == cmp_post["diffs"]

                # ============================================================
                # 5. Invoke all 10 new Command Bus tools via `/api/workbench/tools/invoke`
                # ============================================================
                cb_calls = [
                    ("sfx_preset_list", {}),
                    ("director_chips_catalog", {}),
                    ("panel_set_fx", {"project_id": "wave_a_demo", "panel_id": "p1_1", "fx_layers": [{"type": "flash_burst", "intensity": 0.7}], "recompose": False}),
                    ("page_add_sticker", {"project_id": "wave_a_demo", "page": 1, "kind": "sparkle", "panel_id": "p1_1", "recompose": False}),
                    ("page_update_style", {"project_id": "wave_a_demo", "page": 1, "page_mood": "time_bridge", "border_width": 4, "recompose": False}),
                    ("page_swap_panels", {"project_id": "wave_a_demo", "page": 1, "panel_a_id": "p1_1", "panel_b_id": "p1_2", "recompose": False}),
                    ("page_apply_layout_template", {"project_id": "wave_a_demo", "page": 1, "template_id": "wide_crowd_4_asymmetric", "recompose": False}),
                    ("panel_apply_director_chips", {"project_id": "wave_a_demo", "panel_id": "p1_1", "chips": ["closeup", "healing_warm"]}),
                    ("panel_compare_versions", {"project_id": "wave_a_demo", "panel_id": "p1_1", "version_a": 1, "version_b": 2}),
                ]
                created_cb_sticker_id = ""
                for tname, targs in cb_calls:
                    async with session.post(
                        f"{base}/api/workbench/tools/invoke",
                        headers=headers,
                        json={"name": tname, "arguments": targs},
                    ) as r:
                        assert r.status == 200, f"Tool {tname} failed: {await r.text()}"
                        tbody = await r.json()
                        assert tbody["ok"] is True
                        if tname == "page_add_sticker":
                            created_cb_sticker_id = tbody["result"]["sticker"]["id"]

                assert created_cb_sticker_id
                async with session.post(
                    f"{base}/api/workbench/tools/invoke",
                    headers=headers,
                    json={
                        "name": "page_delete_sticker",
                        "arguments": {
                            "project_id": "wave_a_demo",
                            "page": 1,
                            "sticker_id": created_cb_sticker_id,
                            "recompose": False,
                        },
                    },
                ) as r:
                    assert r.status == 200, await r.text()
                    assert (await r.json())["result"]["deleted_sticker_id"] == created_cb_sticker_id

                await ws.close()
        finally:
            daemon.stop()
            await mock.stop()

    asyncio.run(_run())


def test_milestone4_wave_b_animatic_and_localization_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Comprehensive Milestone 4 Wave B E2E verification:
    - Rank #3 (Living Motion Manga / Animatic): `GET /animatic-timeline` reading-order beats & camera keyframes,
      `POST /export` with `animatic_html` producing a 100% self-contained single-file offline `.html` player
      (inlined JPEG frames, embedded timeline JSON, ZERO external CDN URLs, served cleanly via `/files/`).
    - Rank #4 (1-Click Multi-Language Localization `zh | en | ja | ko`):
      non-destructive `translations`, automatic `horizontal` orientation for `en`/`ko` + word-aware English wrapping,
      inline edit (`PUT /translations/{bubble_id}`), lossless `zh -> en -> zh` round-trip, and non-destructive
      localized export (`EN` CBZ with `<LanguageISO>en</LanguageISO>`, `EN` PDF, `EN` Webtoon, `EN` Animatic HTML)
      WITHOUT overwriting the live Chinese workspace!
    - All 6 new Command Bus tools (`72/72` total) invoked via `/api/workbench/tools/invoke`.
    """
    import re as _re
    import zipfile

    monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "daemon_wave_b.json")
    projects_dir = tmp_path / "outputs"

    async def _run() -> None:
        mock = MockComfyServer()
        comfy_url = await mock.start()
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=projects_dir,
            mode="desktop",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        headers = {"Authorization": f"Bearer {info['token']}"}

        try:
            async with aiohttp.ClientSession() as session:
                # 1. Create a 2-page project with rendered panels & authentic Chinese manga dialogue/SFX
                async with session.post(
                    f"{base}/api/workbench/projects",
                    headers=headers,
                    json={
                        "title": "电路的爱出海版",
                        "project_id": "wave_b_demo",
                        "source_story": (
                            "深秋细雨敲打高架车窗，林川轻声说道：「终于到了。」\n"
                            "爱尔莎微微前倾，温柔回答：「别怕，我在。」\n"
                            "第二页工作台灯光亮起，小王握紧工具说道：「修不好的。」\n"
                            "老张微笑摇头：「没关系。」"
                        ),
                    },
                ) as r:
                    assert r.status == 201
                async with session.post(
                    f"{base}/api/workbench/projects/wave_b_demo/pipeline/storyboard/plan",
                    headers=headers,
                    json={"pages": 2, "planner_mode": "offline"},
                ) as r:
                    assert r.status == 200

                pdir = projects_dir / "wave_b_demo"
                (pdir / "panels").mkdir(parents=True, exist_ok=True)
                manifest = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
                colors = [(210, 170, 130), (140, 175, 210), (165, 195, 160), (200, 160, 185)]
                c_idx = 0
                for pg in manifest["pages"]:
                    for pnl in pg["panels"]:
                        img_p = pdir / "panels" / f"{pnl['id']}.png"
                        Image.new("RGB", (640, 480), colors[c_idx % len(colors)]).save(img_p, "PNG")
                        pnl["image_path"] = str(img_p)
                        pnl["status"] = "generated"
                        c_idx += 1
                (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

                # Add an expressive SFX bubble on page 1 so Animatic & Localization both cover SFX!
                async with session.post(
                    f"{base}/api/workbench/tools/invoke",
                    headers=headers,
                    json={
                        "name": "bubble_add",
                        "arguments": {
                            "project_id": "wave_b_demo",
                            "page": 1,
                            "panel_id": "p1_1",
                            "text": "轰隆!!",
                            "kind": "sfx",
                            "sfx_style": "impact_red",
                        },
                    },
                ) as r:
                    assert r.status == 200

                async with session.post(f"{base}/api/workbench/projects/wave_b_demo/compose", headers=headers) as r:
                    assert r.status == 200
                zh_page1_bytes = (pdir / "pages" / "page_01.png").read_bytes()

                ws = await session.ws_connect(f"{base}/api/workbench/ws", headers=headers)
                assert (await ws.receive_json())["type"] == "connected"

                # ============================================================
                # 2. Rank #3 — Living Motion Manga Animatic Timeline & Standalone Offline HTML5 Export
                # ============================================================
                async with session.get(f"{base}/api/workbench/projects/wave_b_demo/animatic-timeline") as r:
                    assert r.status == 200, await r.text()
                    tl = await r.json()
                assert tl["ok"] is True
                assert tl["total_pages"] == 2
                assert tl["total_beats"] >= 2
                assert tl["total_duration_ms"] > 0
                assert tl["language"] == "zh"
                for beat in tl["beats"]:
                    assert beat["pan_preset"] in ("zoom_in", "pan_lr", "impact_shake", "slow_drift")
                    nr = beat["norm_rect"]
                    assert 0.0 <= nr["x"] <= 1.0 and 0.0 <= nr["y"] <= 1.0
                    assert 0.05 <= nr["w"] <= 1.0 and 0.05 <= nr["h"] <= 1.0
                # Confirm SFX on p1_1 triggered impact_shake & sfx_text (full-width or half-width !)
                p1_beats = [b for b in tl["beats"] if b["panel_id"] == "p1_1"]
                assert any(b["sfx_text"] in ("轰隆!!", "轰隆！！") and b["pan_preset"] == "impact_shake" for b in p1_beats), p1_beats

                # Export standalone offline HTML5 motion-comic player (9:16 vertical mode)
                async with session.post(
                    f"{base}/api/workbench/projects/wave_b_demo/export",
                    headers=headers,
                    json={"formats": ["animatic_html"], "aspect": "9:16", "recompose": False},
                ) as r:
                    assert r.status == 200, await r.text()
                    exp_anim = await r.json()
                assert exp_anim["animatic_html_url"]
                assert exp_anim["animatic_beats"] == tl["total_beats"]
                evt_exp = await ws.receive_json()
                assert evt_exp["type"] == "scene_patch" and evt_exp["data"]["animatic_html_url"]

                # Fetch exported .html via studio file server and audit 100% offline integrity!
                async with session.get(f"{base}{exp_anim['animatic_html_url']}") as r_html:
                    assert r_html.status == 200
                    assert "text/html" in r_html.content_type
                    html_text = await r_html.text()
                assert "<!doctype html>" in html_text.lower()
                assert "data:image/jpeg;base64," in html_text
                assert 'id="animatic-data"' in html_text
                assert 'data-testid="animatic-stage"' in html_text
                assert 'data-testid="animatic-play-btn"' in html_text
                assert 'data-testid="animatic-aspect-toggle"' in html_text
                assert "aspect-9-16" in html_text
                # STRICT OFFLINE RULE: ZERO external http:// or https:// CDN/font/script URLs!
                assert "http://" not in html_text and "https://" not in html_text

                # Verify get_project_detail exposes animatic_html_url & language metadata
                async with session.get(f"{base}/api/workbench/projects/wave_b_demo") as r:
                    assert r.status == 200
                    detail = await r.json()
                assert detail["animatic_html_url"] == exp_anim["animatic_html_url"]
                assert detail["active_language"] == "zh"
                assert "zh" in detail["available_languages"]

                # ============================================================
                # 3. Rank #4 — 1-Click Multi-Language Localization (`zh -> en -> edit -> zh`) + Localized Export
                # ============================================================
                async with session.get(f"{base}/api/workbench/projects/wave_b_demo/localization") as r:
                    assert r.status == 200
                    loc0 = await r.json()
                assert loc0["active_language"] == "zh"
                assert loc0["available_languages"] == ["zh"]
                assert len(loc0["supported_languages"]) == 4
                assert loc0["total_bubbles"] >= 2

                # Snapshot exact original Chinese bubble texts & orientations for lossless round-trip assertion
                orig_zh_by_page: dict[int, dict[str, tuple[str, str]]] = {}
                for pg_row in loc0["pages"]:
                    orig_zh_by_page[pg_row["page"]] = {
                        b["id"]: (b["text"], b["orientation"]) for b in pg_row["bubbles"]
                    }
                first_page_bubbles = loc0["pages"][0]["bubbles"]
                target_edit_bubble = next((b for b in first_page_bubbles if b["kind"] != "sfx"), first_page_bubbles[0])

                # 3A. Auto-translate entire project to English (`en`) offline
                async with session.post(
                    f"{base}/api/workbench/projects/wave_b_demo/localize",
                    headers=headers,
                    json={"target_lang": "en", "use_llm": False, "activate": True, "recompose": True},
                ) as r:
                    assert r.status == 200, await r.text()
                    loc_en = await r.json()
                assert loc_en["ok"] is True
                assert loc_en["active_language"] == "en"
                assert "en" in loc_en["available_languages"] and "zh" in loc_en["available_languages"]
                assert loc_en["translator_mode"] == "offline_manga_dict"
                assert loc_en["translated_count"] == loc0["total_bubbles"]
                evt_loc = await ws.receive_json()
                assert evt_loc["type"] == "scene_patch" and evt_loc["data"]["reason"] == "project_localized"

                # Inspect scene page 1: English bubbles must be horizontal, zero Hanzi, original `zh` preserved!
                async with session.get(f"{base}/api/workbench/projects/wave_b_demo/pages/1/scene") as r:
                    sc_en = (await r.json())["scene"]
                assert sc_en["active_language"] == "en"
                for b in sc_en["bubbles"]:
                    if b["kind"] not in ("sfx", "title"):
                        assert b["orientation"] == "horizontal", f"Expected horizontal orientation for EN bubble: {b}"
                    assert not _re.search(r"[\u3400-\u9fff]", b["text"]), f"Leftover Hanzi in EN bubble: {b['text']}"
                    assert b["translations"]["zh"] == orig_zh_by_page[1][b["id"]][0]
                # Composed page 1 PNG visibly changed for English horizontal lettering!
                en_page1_bytes = (pdir / "pages" / "page_01.png").read_bytes()
                assert en_page1_bytes != zh_page1_bytes

                # 3B. Inline edit one English bubble via PUT /translations/{bubble_id}
                custom_en = "We finally arrived at the station!"
                async with session.put(
                    f"{base}/api/workbench/projects/wave_b_demo/pages/1/translations/{target_edit_bubble['id']}",
                    headers=headers,
                    json={"language": "en", "text": custom_en, "recompose": True},
                ) as r:
                    assert r.status == 200, await r.text()
                    upd_tr = await r.json()
                assert upd_tr["text"] == custom_en
                assert upd_tr["bubble"]["text"] == custom_en
                assert upd_tr["bubble"]["translations"]["zh"] == orig_zh_by_page[1][target_edit_bubble["id"]][0]
                evt_tr = await ws.receive_json()
                assert evt_tr["type"] == "scene_patch" and evt_tr["data"]["reason"] == "translation_updated"

                # 3C. Also localize Japanese (`ja`) in background (`activate=False`) without changing active EN canvas
                async with session.post(
                    f"{base}/api/workbench/projects/wave_b_demo/localize",
                    headers=headers,
                    json={"target_lang": "ja", "use_llm": False, "activate": False, "recompose": False},
                ) as r:
                    assert r.status == 200
                    loc_ja = await r.json()
                assert loc_ja["active_language"] == "en"
                assert set(loc_ja["available_languages"]) >= {"zh", "en", "ja"}
                _ = await ws.receive_json()

                # 3D. Switch active language back to `zh` -> assert 100% LOSSLESS restoration!
                async with session.post(
                    f"{base}/api/workbench/projects/wave_b_demo/language",
                    headers=headers,
                    json={"language": "zh", "recompose": True},
                ) as r:
                    assert r.status == 200, await r.text()
                    sw_zh = await r.json()
                assert sw_zh["active_language"] == "zh"
                evt_sw = await ws.receive_json()
                assert evt_sw["type"] == "scene_patch" and evt_sw["data"]["reason"] == "language_switched"

                for pg_num in (1, 2):
                    async with session.get(f"{base}/api/workbench/projects/wave_b_demo/pages/{pg_num}/scene") as r:
                        sc_zh = (await r.json())["scene"]
                    assert sc_zh["active_language"] == "zh"
                    for b in sc_zh["bubbles"]:
                        orig_text, orig_orient = orig_zh_by_page[pg_num][b["id"]]
                        assert b["text"] == orig_text, f"Lossless zh mismatch: {b['text']} != {orig_text}"
                        assert b["orientation"] == orig_orient
                        if pg_num == 1 and b["id"] == target_edit_bubble["id"]:
                            assert b["translations"]["en"] == custom_en

                # 3E. Export localized EN publishing suite (PDF + Webtoon + CBZ + Animatic HTML) while active stays ZH!
                async with session.post(
                    f"{base}/api/workbench/projects/wave_b_demo/export",
                    headers=headers,
                    json={"formats": ["pdf", "webtoon", "cbz", "animatic_html"], "language": "en", "recompose": True},
                ) as r:
                    assert r.status == 200, await r.text()
                    exp_en = await r.json()
                assert exp_en["language"] == "en"
                assert exp_en["pdf_path"] and Path(exp_en["pdf_path"]).read_bytes().startswith(b"%PDF-")
                assert exp_en["webtoon_paths"] and Path(exp_en["webtoon_paths"][0]).is_file()
                assert exp_en["cbz_path"] and Path(exp_en["cbz_path"]).is_file()
                assert exp_en["animatic_html_path"] and Path(exp_en["animatic_html_path"]).is_file()
                _ = await ws.receive_json()

                # Verify ComicInfo.xml inside EN CBZ explicitly declares <LanguageISO>en</LanguageISO>!
                with zipfile.ZipFile(exp_en["cbz_path"], "r") as zf:
                    cinfo = zf.read("ComicInfo.xml").decode("utf-8")
                assert "<LanguageISO>en</LanguageISO>" in cinfo
                assert "<Manga>No</Manga>" in cinfo

                # Verify EN Animatic HTML contains our inline-edited English line & zero external URLs!
                en_html = Path(exp_en["animatic_html_path"]).read_text(encoding="utf-8")
                assert custom_en in en_html
                assert "http://" not in en_html and "https://" not in en_html

                # Verify live workspace stayed untouched in Chinese (`zh`)!
                async with session.get(f"{base}/api/workbench/projects/wave_b_demo/pages/1/scene") as r:
                    assert (await r.json())["scene"]["active_language"] == "zh"

                # ============================================================
                # 4. Invoke all 6 new Wave B Command Bus tools via `/api/workbench/tools/invoke`
                # ============================================================
                cb_wave_b = [
                    ("project_animatic_timeline", {"project_id": "wave_b_demo", "language": "en"}),
                    ("page_export_animatic_html", {"project_id": "wave_b_demo", "language": "en", "aspect": "16:9", "recompose": False}),
                    ("project_localization_status", {"project_id": "wave_b_demo"}),
                    ("project_localize_pages", {"project_id": "wave_b_demo", "target_lang": "ko", "use_llm": False, "activate": True, "recompose": False}),
                    (
                        "project_update_translation",
                        {
                            "project_id": "wave_b_demo",
                            "page": 1,
                            "bubble_id": target_edit_bubble["id"],
                            "language": "ko",
                            "text": "드디어 도착했어!",
                            "recompose": False,
                        },
                    ),
                    ("project_set_language", {"project_id": "wave_b_demo", "language": "zh", "recompose": False}),
                ]
                for tname, targs in cb_wave_b:
                    async with session.post(
                        f"{base}/api/workbench/tools/invoke",
                        headers=headers,
                        json={"name": tname, "arguments": targs},
                    ) as r:
                        assert r.status == 200, f"Wave B tool {tname} failed: {await r.text()}"
                        assert (await r.json())["ok"] is True

                await ws.close()
        finally:
            daemon.stop()
            await mock.stop()

    asyncio.run(_run())


def test_milestone5_real_zero_vram_living_manga_mp4_and_edge_tts_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REAL 0-credit, 0-VRAM End-to-End Living Motion Manga MP4 + Edge TTS + HTTP Range Seek Test!
    Uses bundled static CPU `ffmpeg` (`imageio-ffmpeg`) and real 0-credit `gflow voice tts --provider edge`
    (if `gflow` is installed on this host, else clean silent track), verifying real H.264 video + AAC audio + `.srt`!
    """
    from mangaflow_studio_core import animatic_video as av_mod
    from PIL import ImageDraw

    from mangaflow_studio_core import vram_manager as vm_mod

    ffmpeg_exe = av_mod.find_ffmpeg_exe()
    assert ffmpeg_exe, "imageio-ffmpeg static CPU ffmpeg must be installed in .venv!"

    monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "daemon_m5_mp4.json")
    monkeypatch.setattr(vm_mod, "STUDIO_SETTINGS_FILE", tmp_path / "m5_mp4_settings.json")
    projects_dir = tmp_path / "outputs"

    async def _run() -> None:
        mock = MockComfyServer()
        comfy_url = await mock.start()
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=projects_dir,
            mode="desktop",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        headers = {"Authorization": f"Bearer {info['token']}"}

        try:
            async with aiohttp.ClientSession() as session:
                # 1. Create a crisp 1-page, 2-panel project with distinct dialogue & artwork
                async with session.post(
                    f"{base}/api/workbench/projects",
                    headers=headers,
                    json={
                        "title": "暮光动态漫画",
                        "project_id": "real_mp4_demo",
                        "source_story": "爱尔莎轻声说道：「终于到了。」林川微笑回应：「别怕，我在。」",
                    },
                ) as r:
                    assert r.status == 201
                async with session.post(
                    f"{base}/api/workbench/projects/real_mp4_demo/pipeline/storyboard/plan",
                    headers=headers,
                    json={"pages": 1, "planner_mode": "offline"},
                ) as r:
                    assert r.status == 200
                # Switch to compact 2-panel layout so real MP4 encode stays ultra-fast (<15s)
                async with session.post(
                    f"{base}/api/workbench/projects/real_mp4_demo/pages/1/layout-template",
                    headers=headers,
                    json={"template_id": "finale_2_spread_impact", "recompose": False},
                ) as r:
                    assert r.status == 200

                pdir = projects_dir / "real_mp4_demo"
                (pdir / "panels").mkdir(parents=True, exist_ok=True)
                manifest = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
                Image.new("RGB", (640, 400), (225, 175, 120)).save(pdir / "panels" / "p1_1.png", "PNG")
                Image.new("RGB", (640, 480), (95, 145, 205)).save(pdir / "panels" / "p1_2.png", "PNG")
                for pnl in manifest["pages"][0]["panels"]:
                    pnl["image_path"] = str(pdir / "panels" / f"{pnl['id']}.png")
                    pnl["status"] = "generated"
                (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
                async with session.post(f"{base}/api/workbench/projects/real_mp4_demo/compose", headers=headers) as r:
                    assert r.status == 200

                # Mark p1_1 as Living Panel (`sunset_shimmer`)
                async with session.put(
                    f"{base}/api/workbench/projects/real_mp4_demo/animatic/living-panel",
                    headers=headers,
                    json={"page": 1, "panel_id": "p1_1", "mode": "living_fx", "preset": "sunset_shimmer", "intensity": 0.7},
                ) as r:
                    assert r.status == 200

                # 2. Trigger REAL 0-credit, 0-VRAM MP4 export in DEFAULT `living_manga` mode!
                async with session.post(
                    f"{base}/api/workbench/projects/real_mp4_demo/export/animatic-mp4",
                    headers=headers,
                    json={
                        "aspect": "9:16",
                        "resolution": "720p",
                        "fps": 15,
                        "lang": "zh",
                        "page_start": 1,
                        "page_end": 1,
                        "enable_tts": True,
                        "tts_provider": "edge",
                        "burn_subtitles": True,
                        "render_mode": "living_manga",
                    },
                ) as r:
                    assert r.status == 202, await r.text()
                    started = await r.json()
                job_id = started["job_id"]

                # Poll tracked job until done
                final_job: dict[str, Any] = started
                for _ in range(180):
                    await asyncio.sleep(0.5)
                    async with session.get(f"{base}/api/workbench/jobs/{job_id}") as r:
                        assert r.status == 200
                        final_job = await r.json()
                    if final_job["status"] in ("done", "failed", "cancelled"):
                        break
                assert final_job["status"] == "done", f"MP4 job failed: {final_job.get('error')}"
                assert final_job["render_mode"] == "living_manga"
                assert "p1_1" in final_job["living_panels_animated"]

                mp4_path = Path(final_job["mp4_path"])
                srt_path = Path(final_job["srt_path"])
                assert mp4_path.is_file() and mp4_path.stat().st_size > 10_000, f"MP4 too small: {mp4_path.stat().st_size}"
                assert srt_path.is_file()

                # Verify real H.264 video stream AND real AAC audio stream via static CPU ffmpeg!
                probe = subprocess.run(
                    [ffmpeg_exe, "-hide_banner", "-i", str(mp4_path)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=15.0,
                )
                assert "Video: h264" in probe.stderr, f"Missing H.264 video stream:\n{probe.stderr}"
                assert "Audio: aac" in probe.stderr, f"Missing AAC audio stream:\n{probe.stderr}"

                # Verify real Edge TTS audio was synthesized & cached (0 credits, 0 VRAM via gflow or built-in edge-tts)!
                assert final_job["tts_beats_synthesized"] >= 1
                assert list((pdir / "animatic_cache" / "tts").glob("*.mp3"))

                # Verify HTTP 206 Range seeking on `/export/file?name=...`!
                async with session.get(
                    f"{base}/api/workbench/projects/real_mp4_demo/export/file?name={final_job['mp4_filename']}",
                    headers={"Range": "bytes=0-1023"},
                ) as r_rng:
                    assert r_rng.status == 206
                    chunk = await r_rng.read()
                    assert len(chunk) == 1024

                # 2B. Also verify secondary `panel_cinematic` mode (`zoompan` Ken Burns) encodes cleanly!
                async with session.post(
                    f"{base}/api/workbench/projects/real_mp4_demo/export/animatic-mp4",
                    headers=headers,
                    json={
                        "aspect": "16:9",
                        "resolution": "720p",
                        "fps": 12,
                        "lang": "zh",
                        "page_start": 1,
                        "page_end": 1,
                        "enable_tts": False,
                        "burn_subtitles": True,
                        "render_mode": "panel_cinematic",
                    },
                ) as r:
                    assert r.status == 202, await r.text()
                    j_cin = await r.json()
                for _ in range(180):
                    await asyncio.sleep(0.4)
                    async with session.get(f"{base}/api/workbench/jobs/{j_cin['job_id']}") as r:
                        j_cin = await r.json()
                    if j_cin["status"] in ("done", "failed", "cancelled"):
                        break
                assert j_cin["status"] == "done", f"panel_cinematic failed: {j_cin.get('error')}"
                assert j_cin["render_mode"] == "panel_cinematic"
                assert Path(j_cin["mp4_path"]).stat().st_size > 10_000

                # 3. Also verify upgraded Living Manga standalone offline HTML5 export!
                async with session.post(
                    f"{base}/api/workbench/projects/real_mp4_demo/export",
                    headers=headers,
                    json={"formats": ["animatic_html"], "recompose": False},
                ) as r:
                    assert r.status == 200
                    html_exp = await r.json()
                html_txt = Path(html_exp["animatic_html_path"]).read_text(encoding="utf-8")
                assert 'data-testid="animatic-view-mode-toggle"' in html_txt
                assert "living-page-box" in html_txt
                assert "http://" not in html_txt and "https://" not in html_txt
        finally:
            await asyncio.to_thread(daemon.stop)
            await mock.stop()

    asyncio.run(_run())

def test_milestone5_vram_guard_gflow_safety_and_living_panels_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Milestone 5 E2E verification (100% mocked ComfyUI & gflow credit-spending calls — ZERO credits spent!):
    1. Tauri 2 sidecar hooks: unauthenticated `GET /api/workbench/health` + `--stdout-ready-json` CLI handshake.
    2. GPU VRAM Guard: `GET /vram/status`, `PUT /vram/policy` persistence, `POST /vram/release` (`POST /free`),
       automatic post-job idle release (`idle_timeout_sec=0`), and daemon shutdown cleanup (`daemon.stop()` -> `/free`).
    3. Voice Casting (`GET/PUT /animatic/voices`) with smart Chinese character neural voice defaults.
    4. Living Panels (`GET /animatic/living-panels`, `PUT /animatic/living-panel`, WS `living_panel_updated`).
    5. Single-shot `gflow video i2v` safety guardrails:
       - `confirm_spend=False` -> 0-credit dry-run quote (`requires_confirmation: true`, `count: 1`, `single_task_guard: true`)
       - retired model `veo-fast` -> HTTP 400
       - global concurrency=1 lock -> HTTP 409 `GFLOW_BUSY`
       - RFC 9457 error `charged="maybe"` -> ZERO auto-retry (`call_count == 1`, `reconcile_required: true`, `operation_id`)
       - mocked success -> saves `animatic_clips/p1_1.mp4`, auto-marks `mode: "gflow_video"`, listed in `GET /animatic/clips`!
    6. All 11 new Milestone 5 Command Bus tools invoked cleanly via `/api/workbench/tools/invoke` (83/83 total).
    """
    from mangaflow_studio_core import animatic_video as av_mod
    from PIL import ImageDraw

    from mangaflow_studio_core import vram_manager as vm_mod

    monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "daemon_m5.json")
    settings_file = tmp_path / "m5_studio_settings.json"
    monkeypatch.setattr(vm_mod, "STUDIO_SETTINGS_FILE", settings_file)

    smi_state = {"used_mib": 14200}

    def _fake_smi() -> dict[str, Any]:
        used = smi_state["used_mib"]
        return {
            "gpu_available": True,
            "gpu_name": "Mock RTX 3090 24GB",
            "used_mib": used,
            "total_mib": 24576,
            "free_mib": 24576 - used,
            "utilization_pct": int(round(100.0 * used / 24576)),
        }

    monkeypatch.setattr(vm_mod, "query_nvidia_smi", _fake_smi)
    projects_dir = tmp_path / "outputs"

    class _VramMockComfy(MockComfyServer):
        async def _free(self, req: web.Request) -> web.Response:
            resp = await super()._free(req)
            smi_state["used_mib"] = 1200
            return resp

    # 0. Verify `--stdout-ready-json` CLI handshake for Tauri 2 sidecar
    proc_cli = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "mangaflow_studio_core.daemon",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--mode",
            "desktop",
            "--no-discovery",
            "--projects-dir",
            str(projects_dir),
            "--stdout-ready-json",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    try:
        assert proc_cli.stdout is not None
        ready_line = ""
        deadline = time.time() + 15.0
        while time.time() < deadline:
            ln = proc_cli.stdout.readline()
            if ln.startswith("MANGAFLOW_DAEMON_READY:"):
                ready_line = ln.strip()
                break
        assert ready_line.startswith("MANGAFLOW_DAEMON_READY:"), "Missing MANGAFLOW_DAEMON_READY stdout handshake"
        ready_obj = json.loads(ready_line.split("MANGAFLOW_DAEMON_READY:", 1)[1])
        assert ready_obj["port"] > 0 and ready_obj["url"].startswith("http://127.0.0.1:")
    finally:
        proc_cli.terminate()
        try:
            proc_cli.wait(timeout=5)
        except Exception:
            proc_cli.kill()

    async def _run() -> None:
        mock = _VramMockComfy()
        comfy_url = await mock.start()
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=projects_dir,
            mode="desktop",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        headers = {"Authorization": f"Bearer {info['token']}"}

        try:
            async with aiohttp.ClientSession() as session:
                # 1. Unauthenticated /api/workbench/health
                async with session.get(f"{base}/api/workbench/health") as r:
                    assert r.status == 200
                    assert (await r.json())["status"] == "ok"

                # 2. VRAM status, policy update & explicit release
                async with session.get(f"{base}/api/workbench/vram/status") as r:
                    assert r.status == 200
                    vs0 = await r.json()
                assert vs0["gpu_available"] is True
                assert vs0["used_mib"] == 14200
                assert vs0["comfyui_reachable"] is True
                assert vs0["auto_release_enabled"] is True
                assert vs0["idle_timeout_sec"] == 120

                async with session.put(
                    f"{base}/api/workbench/vram/policy",
                    headers=headers,
                    json={"auto_release_enabled": True, "idle_timeout_sec": 0},
                ) as r:
                    assert r.status == 200
                    pol = await r.json()
                assert pol["idle_timeout_sec"] == 0
                assert settings_file.is_file()

                async with session.post(f"{base}/api/workbench/vram/release", headers=headers) as r:
                    assert r.status == 200
                    rel = await r.json()
                assert rel["ok"] is True
                assert rel["comfyui_unloaded"] is True
                assert rel["before_mib"] == 14200 and rel["after_mib"] == 1200 and rel["freed_mib"] == 13000
                assert any(c.get("unload_models") is True and c.get("free_memory") is True for c in mock.free_calls)

                # 2B. Verify automatic post-job VRAM idle auto-release (`idle_timeout_sec=0`) after ComfyUI job!
                # First create a quick 1-panel page generate job against MockComfyServer and watch free_calls bump automatically
                async with session.post(
                    f"{base}/api/workbench/projects",
                    headers=headers,
                    json={
                        "title": "动态漫画测试",
                        "project_id": "m5_living_demo",
                        "source_story": "爱尔莎轻声说道：「别怕，我在。」成年小王低头说道：「终于到了。」老张笑道：「没关系。」",
                    },
                ) as r:
                    assert r.status == 201
                async with session.post(
                    f"{base}/api/workbench/projects/m5_living_demo/pipeline/storyboard/plan",
                    headers=headers,
                    json={"pages": 1, "planner_mode": "offline"},
                ) as r:
                    assert r.status == 200

                before_job_frees = len(mock.free_calls)
                async with session.post(
                    f"{base}/api/workbench/projects/m5_living_demo/pages/generate",
                    headers=headers,
                    json={"pages": [1], "auto_compose": False},
                ) as r:
                    assert r.status == 202, await r.text()
                    gen_job = await r.json()
                gen_job_id = str(gen_job.get("job_id") or gen_job.get("id") or "")
                assert gen_job_id
                for _ in range(120):
                    await asyncio.sleep(0.15)
                    async with session.get(f"{base}/api/workbench/jobs/{gen_job_id}") as r:
                        gen_job = await r.json()
                    if gen_job["status"] in ("done", "failed", "cancelled"):
                        break
                assert gen_job["status"] == "done", f"Mock ComfyUI generate failed: {gen_job.get('error')}"
                # Wait briefly for VramIdleScheduler (idle_timeout_sec=0) to auto-unload ComfyUI!
                for _ in range(40):
                    if len(mock.free_calls) > before_job_frees:
                        break
                    await asyncio.sleep(0.1)
                assert len(mock.free_calls) > before_job_frees, "Post-job VramIdleScheduler did not auto-release VRAM!"

                # 3. Ensure rendered panel PNGs exist cleanly for Living Panels & Voice Casting tests
                pdir = projects_dir / "m5_living_demo"
                (pdir / "panels").mkdir(parents=True, exist_ok=True)
                manifest = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
                for pnl in manifest["pages"][0]["panels"]:
                    ip = pdir / "panels" / f"{pnl['id']}.png"
                    Image.new("RGB", (640, 480), (195, 160, 125)).save(ip, "PNG")
                    pnl["image_path"] = str(ip)
                    pnl["status"] = "generated"
                (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

                ws = await session.ws_connect(f"{base}/api/workbench/ws", headers=headers)
                assert (await ws.receive_json())["type"] == "connected"

                # 4. Voice Casting CRUD (smart character defaults + persistence)
                async with session.get(f"{base}/api/workbench/projects/m5_living_demo/animatic/voices?lang=zh") as r:
                    assert r.status == 200
                    vc = await r.json()
                assert vc["ok"] is True and vc["language"] == "zh"
                sp_map = {s["speaker"]: s["voice"] for s in vc["speakers"]}
                assert sp_map["旁白"] == "zh-CN-YunjianNeural"
                if "爱尔莎" in sp_map:
                    assert sp_map["爱尔莎"] == "zh-CN-XiaoxiaoNeural"

                async with session.put(
                    f"{base}/api/workbench/projects/m5_living_demo/animatic/voices",
                    headers=headers,
                    json={"lang": "zh", "voices": {"旁白": {"voice": "zh-CN-YunyangNeural", "rate": "+5%"}}},
                ) as r:
                    assert r.status == 200
                    vc2 = await r.json()
                narr = next(s for s in vc2["speakers"] if s["speaker"] == "旁白")
                assert narr["voice"] == "zh-CN-YunyangNeural" and narr["rate"] == "+5%"

                # 5. Living Panels GET + PUT + WS broadcast
                async with session.get(f"{base}/api/workbench/projects/m5_living_demo/animatic/living-panels") as r:
                    assert r.status == 200
                    lp0 = await r.json()
                assert lp0["ok"] is True
                assert len(lp0["presets"]) == 5
                assert len(lp0["archetypes"]) == 6
                assert len(lp0["auto_hero_panels"]) >= 1
                assert "p1_1" in lp0["panels"]
                assert len(lp0["panels"]["p1_1"]["bbox_norm"]) == 4

                async with session.put(
                    f"{base}/api/workbench/projects/m5_living_demo/animatic/living-panel",
                    headers=headers,
                    json={"page": 1, "panel_id": "p1_1", "mode": "living_fx", "preset": "rain_drift", "intensity": 0.8},
                ) as r:
                    assert r.status == 200
                    lp_upd = await r.json()
                assert lp_upd["panel"]["mode"] == "living_fx" and lp_upd["panel"]["preset"] == "rain_drift"
                evt_lp = await ws.receive_json()
                assert evt_lp["type"] == "scene_patch" and evt_lp["data"]["reason"] == "living_panel_updated"

                # 6. Single-Shot Cloud gflow Video Guardrails (100% MOCKED — ZERO REAL CREDITS SPENT!)
                # First verify 30s TTL cache + `force_refresh=True` on real `get_gflow_status()`!
                av_mod.invalidate_gflow_status_cache()
                gflow_probe_calls = 0

                def _mock_probe_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
                    nonlocal gflow_probe_calls
                    gflow_probe_calls += 1
                    if "credits" in cmd:
                        return subprocess.CompletedProcess(
                            cmd, 0, stdout=json.dumps({"authenticated": True, "profile": "cache_user", "credits": 999}), stderr=""
                        )
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        stdout=json.dumps({"video": {"models": [{"name": "veo_3_1_lite", "aliases": ["veo-lite"], "durations": [4, 6, 8]}]}}),
                        stderr="",
                    )

                with monkeypatch.context() as mp_cache:
                    mp_cache.setattr(av_mod, "find_gflow_exe", lambda: "mock_gflow_cache.exe")
                    mp_cache.setattr(av_mod.subprocess, "run", _mock_probe_run)
                    st1 = av_mod.get_gflow_status()
                    st2 = av_mod.get_gflow_status()
                    assert st1["credits"] == 999 and st2["credits"] == 999
                    assert gflow_probe_calls == 2, "Second call within 30s TTL must hit cache!"
                    _ = av_mod.get_gflow_status(force_refresh=True)
                    assert gflow_probe_calls == 4, "force_refresh=True must bypass 30s cache!"
                av_mod.invalidate_gflow_status_cache()

                monkeypatch.setattr(av_mod, "find_gflow_exe", lambda: "mock_gflow.exe")
                monkeypatch.setattr(
                    av_mod,
                    "get_gflow_status",
                    lambda **_kw: {
                        "ok": True,
                        "installed": True,
                        "gflow_path": "mock_gflow.exe",
                        "authenticated": True,
                        "profile": "test_user",
                        "email": "test@example.com",
                        "credits": 1200,
                        "active_video_models": [{"name": "veo_3_1_lite", "alias": "veo-lite", "durations": [4, 6, 8]}],
                        "tts_providers": ["edge", "gemini"],
                        "ffmpeg_available": True,
                        "zero_vram": True,
                    },
                )

                # 6A. Dry-run when confirm_spend is omitted / False -> 0 credits!
                async with session.post(
                    f"{base}/api/workbench/projects/m5_living_demo/animatic/beat-gflow-video",
                    headers=headers,
                    json={"panel_id": "p1_1", "model": "veo-lite", "duration": 4, "max_credits": 25},
                ) as r:
                    assert r.status == 200
                    dry = await r.json()
                assert dry["requires_confirmation"] is True
                assert dry["count"] == 1 and dry["single_task_guard"] is True and dry["zero_vram"] is True
                assert dry["credits_balance"] == 1200

                # 6B. Retired model rejected pre-submit with HTTP 400
                async with session.post(
                    f"{base}/api/workbench/projects/m5_living_demo/animatic/beat-gflow-video",
                    headers=headers,
                    json={"panel_id": "p1_1", "model": "veo-fast", "confirm_spend": True},
                ) as r:
                    assert r.status == 400

                # 6C. Strict global concurrency=1 lock -> HTTP 409 GFLOW_BUSY
                assert av_mod._GFLOW_VIDEO_LOCK.acquire(blocking=False)
                try:
                    async with session.post(
                        f"{base}/api/workbench/projects/m5_living_demo/animatic/beat-gflow-video",
                        headers=headers,
                        json={"panel_id": "p1_1", "model": "veo-lite", "duration": 4, "confirm_spend": True},
                    ) as r:
                        assert r.status == 409
                        assert (await r.json())["code"] == "GFLOW_BUSY"
                finally:
                    av_mod._GFLOW_VIDEO_LOCK.release()

                # 6D. RFC 9457 error with charged="maybe" -> ZERO auto-retry, returns reconcile_required + operation_id!
                run_calls: list[list[str]] = []

                def _mock_gflow_rfc9457(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
                    run_calls.append(list(cmd))
                    err_json = json.dumps(
                        {
                            "title": "Operation timed out",
                            "detail": "Upstream polling timed out after submit.",
                            "charged": "maybe",
                            "next_action": "Run gflow ops show op_9988 to reconcile.",
                            "operation_id": "op_9988",
                        }
                    )
                    return subprocess.CompletedProcess(cmd, 1, stdout=err_json, stderr="")

                monkeypatch.setattr(av_mod.subprocess, "run", _mock_gflow_rfc9457)
                async with session.post(
                    f"{base}/api/workbench/projects/m5_living_demo/animatic/beat-gflow-video",
                    headers=headers,
                    json={"panel_id": "p1_1", "model": "veo-lite", "duration": 4, "max_credits": 20, "confirm_spend": True},
                ) as r:
                    assert r.status == 400
                    err_res = await r.json()
                assert len(run_calls) == 1, "MUST NEVER auto-retry a credit-spending gflow call!"
                assert "--count" in run_calls[0] and run_calls[0][run_calls[0].index("--count") + 1] == "1"
                assert "--max-credits" in run_calls[0] and run_calls[0][run_calls[0].index("--max-credits") + 1] == "20"
                assert err_res["reconcile_required"] is True
                assert err_res["charged"] == "maybe"
                assert err_res["operation_id"] == "op_9988"
                assert err_res["retried"] is False

                # 6E. Mocked success -> saves clip, auto-marks mode="gflow_video", shows up in /animatic/clips!
                def _mock_gflow_success(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
                    out_idx = cmd.index("--out-file") + 1
                    Path(cmd[out_idx]).write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 2048)
                    return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"status": "ok", "credits_spent": 10}), stderr="")

                monkeypatch.setattr(av_mod.subprocess, "run", _mock_gflow_success)
                async with session.post(
                    f"{base}/api/workbench/projects/m5_living_demo/animatic/beat-gflow-video",
                    headers=headers,
                    json={"panel_id": "p1_1", "model": "veo-lite", "duration": 4, "max_credits": 20, "confirm_spend": True},
                ) as r:
                    assert r.status == 200, await r.text()
                    ok_clip = await r.json()
                assert ok_clip["ok"] is True and ok_clip["clip_url"]
                _ = await ws.receive_json()

                async with session.get(f"{base}/api/workbench/projects/m5_living_demo/animatic/clips") as r:
                    assert r.status == 200
                    clips_res = await r.json()
                assert "p1_1" in clips_res["by_panel"]

                async with session.get(f"{base}/api/workbench/projects/m5_living_demo/animatic/living-panels") as r:
                    assert (await r.json())["panels"]["p1_1"]["mode"] == "gflow_video"

                # 7. Invoke all Milestone 5 Command Bus tools cleanly
                for tname, targs in (
                    ("vram_status", {}),
                    ("vram_set_policy", {"auto_release_enabled": True, "idle_timeout_sec": 0}),
                    ("vram_release", {}),
                    ("gflow_status", {}),
                    ("animatic_voice_cast", {"project_id": "m5_living_demo", "lang": "zh"}),
                    ("animatic_set_voice_cast", {"project_id": "m5_living_demo", "lang": "zh", "voices": {"旁白": "zh-CN-YunjianNeural"}}),
                    ("animatic_list_clips", {"project_id": "m5_living_demo"}),
                    ("animatic_list_living_panels", {"project_id": "m5_living_demo"}),
                    ("animatic_set_living_panel", {"project_id": "m5_living_demo", "panel_id": "p1_1", "mode": "living_fx", "preset": "sunset_shimmer"}),
                    ("animatic_beat_gflow_video", {"project_id": "m5_living_demo", "panel_id": "p1_1", "confirm_spend": False}),
                ):
                    async with session.post(
                        f"{base}/api/workbench/tools/invoke",
                        headers=headers,
                        json={"name": tname, "arguments": targs},
                    ) as r:
                        assert r.status == 200, f"Tool {tname} failed: {await r.text()}"
                        assert (await r.json())["ok"] is True

                await ws.close()
        finally:
            before_stop_frees = len(mock.free_calls)
            await asyncio.to_thread(daemon.stop)
            # Daemon shutdown MUST trigger best-effort ComfyUI VRAM release!
            assert len(mock.free_calls) > before_stop_frees
            await mock.stop()

    asyncio.run(_run())


def test_same_scene_wardrobe_sleeve_lock_and_continuity_audit() -> None:
    """Permanent Page-1 Sleeve-Drift Guard:
    1. `extract_character_sleeve_lock` extracts `short_sleeved` / `long_sleeved` / `sleeveless` respecting negations.
    2. `build_wardrobe_sleeve_lock_clause` & `offline_planner._build_costume_anchors_clause` inject sleeve + arm-separation locks.
    3. `audit_style_consistency` flags `SAME_SCENE_WARDROBE_SLEEVE_DRIFT` on both template-vs-panel drift and
       adjacent same-scene sleeve jumps, while allowing explicit next-day / wardrobe-change transitions cleanly.
    """
    from mangaflow_studio_core.continuity_engine import (
        audit_style_consistency,
        build_wardrobe_sleeve_lock_clause,
        extract_character_sleeve_lock,
    )
    from mangaflow_studio_core.offline_planner import _build_costume_anchors_clause

    elsa_short = {
        "id": "elsa",
        "name": "爱尔莎",
        "gender_tag": "1girl",
        "slots": {
            "head": "柔顺暖棕短发，冰蓝眼眸",
            "upper": "白色彼得潘圆领短袖女仆连衣裙（严禁长袖），磨砂复古黄铜肘关节清晰可见",
            "lower": "浅燕麦色及膝蓬松裙摆",
            "signature_anchor": "复古黄铜圆形耳部接口与球形机械肘关节",
        },
    }
    wang_long = {
        "id": "xiaowang",
        "name": "小王",
        "gender_tag": "1boy",
        "slots": {
            "upper": "浅灰蓝色长袖通勤衬衫，自然挽起袖口（not short-sleeved）",
            "signature_anchor": "黑框眼镜与复古黄铜手表",
        },
    }
    heroine_sleeveless = {
        "id": "suli",
        "name": "苏璃",
        "gender_tag": "1girl",
        "slots": {
            "upper": "素白露肩无袖真丝礼服裙（NO short sleeves, NO long sleeves）",
        },
    }

    lk_elsa = extract_character_sleeve_lock(elsa_short)
    lk_wang = extract_character_sleeve_lock(wang_long)
    lk_suli = extract_character_sleeve_lock(heroine_sleeveless)

    assert lk_elsa["sleeve_length"] == "short_sleeved" and lk_elsa["has_exposed_joints"] is True
    assert lk_wang["sleeve_length"] == "long_sleeved"
    assert lk_suli["sleeve_length"] == "sleeveless"

    clause = build_wardrobe_sleeve_lock_clause([elsa_short, wang_long])
    assert "short-sleeved" in clause and "long-sleeved" in clause
    assert "zero tangled or fused limbs" in clause

    planner_clause = _build_costume_anchors_clause([elsa_short], "medium")
    assert "Same-scene wardrobe sleeve lock:" in planner_clause and "short-sleeved" in planner_clause

    # A. Drifted same-scene manifest: p1_1 is short-sleeved, p1_2 drifts to long-sleeved (template + scene conflict!),
    #    p1_3 drifts to sleeveless in same location `home`, while p2_1 is next morning (`次日`) with wardrobe change (allowed!).
    manifest_drifted = {
        "characters": [elsa_short, wang_long],
        "locations": [{"id": "loc_home", "name": "公寓客厅"}],
        "pages": [
            {
                "page": 1,
                "panels": [
                    {
                        "id": "p1_1",
                        "page": 1,
                        "index_in_page": 1,
                        "role": "medium",
                        "location_id": "loc_home",
                        "character_ids": ["elsa"],
                        "beat_summary": "爱尔莎在玄关迎接小王回家。",
                        "prompt_natural": "Elsa standing warmly in the doorway wearing a short-sleeved maid dress.",
                    },
                    {
                        "id": "p1_2",
                        "page": 1,
                        "index_in_page": 2,
                        "role": "medium",
                        "location_id": "loc_home",
                        "character_ids": ["elsa"],
                        "beat_summary": "爱尔莎递上一杯温水。",
                        "prompt_natural": "Elsa pouring tea wearing a long-sleeved white dress covering her wrists.",
                    },
                    {
                        "id": "p1_3",
                        "page": 1,
                        "index_in_page": 3,
                        "role": "medium",
                        "location_id": "loc_home",
                        "character_ids": ["elsa"],
                        "beat_summary": "爱尔莎轻声安慰。",
                        "prompt_natural": "Elsa smiling softly in a sleeveless summer dress with bare shoulders.",
                    },
                ],
            },
            {
                "page": 2,
                "panels": [
                    {
                        "id": "p2_1",
                        "page": 2,
                        "index_in_page": 1,
                        "role": "medium",
                        "location_id": "loc_home",
                        "character_ids": ["elsa"],
                        "beat_summary": "次日清晨，爱尔莎换上了保暖外套出门。",
                        "prompt_natural": "Next morning, Elsa wearing a long-sleeved autumn coat.",
                    },
                ],
            },
        ],
    }

    rep_bad = audit_style_consistency(manifest_drifted, {})
    sleeve_issues = [i for i in rep_bad["issues"] if i["code"] == "SAME_SCENE_WARDROBE_SLEEVE_DRIFT"]
    flagged_pids = {i["panel_id"] for i in sleeve_issues}
    assert "p1_2" in flagged_pids and "p1_3" in flagged_pids
    assert "p2_1" not in flagged_pids, "Next-morning wardrobe change must NOT trigger false-positive sleeve drift!"

    # B. Clean same-scene consistent manifest -> 0 sleeve drift issues!
    manifest_clean = {
        "characters": [elsa_short],
        "locations": [{"id": "loc_home", "name": "公寓客厅"}],
        "pages": [
            {
                "page": 1,
                "panels": [
                    {
                        "id": "p1_1",
                        "page": 1,
                        "index_in_page": 1,
                        "role": "medium",
                        "location_id": "loc_home",
                        "character_ids": ["elsa"],
                        "beat_summary": "爱尔莎微笑。",
                        "prompt_natural": "Elsa in her canonical short-sleeved dress (NO long sleeves).",
                    },
                    {
                        "id": "p1_2",
                        "page": 1,
                        "index_in_page": 2,
                        "role": "medium",
                        "location_id": "loc_home",
                        "character_ids": ["elsa"],
                        "beat_summary": "爱尔莎递上茶杯。",
                        "prompt_natural": "Elsa serving tea in the same short-sleeved dress, clean forearms visible.",
                    },
                ],
            }
        ],
    }
    rep_ok = audit_style_consistency(manifest_clean, {})
    assert not [i for i in rep_ok["issues"] if i["code"] == "SAME_SCENE_WARDROBE_SLEEVE_DRIFT"]


def test_visual_qa_sleeve_drift_and_tangled_arm_anatomy_audit_and_repair(tmp_path: Path) -> None:
    """Visual QA Sleeve/Outfit Drift + Tangled-Joint/Arm Anatomy Audit & Closed-Loop Self-Repair Test:
    1. `build_character_visual_rubric` includes `wardrobe_sleeve_lock` and arm anatomy invariants.
    2. `measure_sleeve_length_consistency` catches covered long-sleeve forearm on a `short_sleeved` character
       AND catches cross-panel same-scene skin-vs-fabric jump (`delta_skin_ratio >= 0.38`).
    3. `measure_arm_tangle_anatomy_anomaly` passes a clean single anime forearm and flags a tangled multi-line limb knot.
    4. `inspect_panel_visual_consistency` emits `sleeve_outfit_drift` + `arm_anatomy_error`, and
       `repair_panel_defects` cleanly restores score/pass against `MockComfyServer`!
    """
    from PIL import ImageDraw

    from mangaflow_studio_core.visual_qa_agent import (
        build_character_visual_rubric,
        inspect_panel_visual_consistency,
        measure_arm_tangle_anatomy_anomaly,
        measure_sleeve_length_consistency,
        repair_panel_defects,
    )

    projects_dir = tmp_path / "outputs"
    pdir = projects_dir / "sleeve_arm_qa_demo"
    (pdir / "panels").mkdir(parents=True, exist_ok=True)
    (pdir / "refs").mkdir(parents=True, exist_ok=True)

    # Canonical reference sheet PNG (warm bare porcelain forearms)
    ref_img = Image.new("RGB", (512, 512), (244, 224, 208))
    ref_path = pdir / "refs" / "ref_elsa.png"
    ref_img.save(ref_path, "PNG")

    # Helper to draw a clean bare anime forearm vs drifted navy sleeve + tangled ink limb knot
    def _make_clean_panel() -> Image.Image:
        im = Image.new("RGB", (512, 512), (235, 228, 220))
        dr = ImageDraw.Draw(im)
        # Clean porcelain forearm inside [0.20, 0.45, 0.50, 0.75] with crisp 2-line anime outline
        dr.rectangle([115, 235, 245, 380], fill=(248, 226, 210), outline=(45, 36, 32), width=2)
        return im

    def _make_drifted_sleeve_and_tangled_arm_panel() -> Image.Image:
        im = Image.new("RGB", (512, 512), (235, 228, 220))
        dr = ImageDraw.Draw(im)
        # Zone 1 (`sleeves` = [0.15, 0.40, 0.45, 0.75]): covered completely in dark navy long-sleeve cloth!
        dr.rectangle([75, 205, 232, 386], fill=(38, 48, 86), outline=(22, 26, 40), width=2)
        # Zone 2 (`arm_anatomy` = [0.55, 0.40, 0.90, 0.80]): tangled criss-crossed multi-arm spaghetti lines!
        dr.rectangle([280, 204, 462, 410], fill=(248, 226, 210))
        for offset in range(0, 175, 16):
            dr.line([282 + offset, 206, 282 + offset, 408], fill=(20, 18, 22), width=3)
            dr.line([282, 206 + offset, 460, 226 + offset], fill=(22, 20, 24), width=3)
            dr.line([282 + offset, 206, 460, 408 - offset], fill=(18, 18, 20), width=3)
        return im

    p1_path = pdir / "panels" / "p1_1.png"
    p2_path = pdir / "panels" / "p1_2.png"
    clean_im = _make_clean_panel()
    bad_im = _make_drifted_sleeve_and_tangled_arm_panel()
    clean_im.save(p1_path, "PNG")
    bad_im.save(p2_path, "PNG")

    # 1. Direct deterministic pixel analyzer unit assertions
    sl_ok = measure_sleeve_length_consistency(clean_im, [0.22, 0.46, 0.48, 0.74], "short_sleeved")
    assert sl_ok["has_sleeve_drift"] is False and sl_ok["skin_ratio"] >= 0.75

    sl_bad = measure_sleeve_length_consistency(
        bad_im,
        [0.15, 0.40, 0.45, 0.75],
        "short_sleeved",
        prev_img=clean_im,
        prev_sleeve_bbox_norm=[0.22, 0.46, 0.48, 0.74],
    )
    assert sl_bad["has_sleeve_drift"] is True
    assert sl_bad["delta_skin_ratio"] is not None and sl_bad["delta_skin_ratio"] >= 0.38

    arm_ok = measure_arm_tangle_anatomy_anomaly(clean_im, [0.20, 0.45, 0.50, 0.75])
    assert arm_ok["has_arm_anatomy_anomaly"] is False

    arm_bad = measure_arm_tangle_anatomy_anomaly(bad_im, [0.55, 0.40, 0.90, 0.80])
    assert arm_bad["has_arm_anatomy_anomaly"] is True

    manifest = {
        "project_id": "sleeve_arm_qa_demo",
        "title": "袖长与手臂解剖质检测试",
        "characters": [
            {
                "id": "elsa",
                "name": "爱尔莎",
                "gender_tag": "1girl",
                "reference_sheet_path": str(ref_path),
                "slots": {
                    "head": "暖棕短发，冰蓝眼眸",
                    "upper": "白色彼得潘领短袖连衣裙（short-sleeved），素净瓷白前臂",
                    "lower": "浅燕麦色裙摆",
                    "signature_anchor": "磨砂复古黄铜球形机械肘关节",
                },
            }
        ],
        "locations": [{"id": "loc_home", "name": "公寓客厅", "time_of_day": "黄昏", "lighting": "暖夕阳光"}],
        "pages": [
            {
                "page": 1,
                "panels": [
                    {
                        "id": "p1_1",
                        "page": 1,
                        "index_in_page": 1,
                        "role": "medium",
                        "location_id": "loc_home",
                        "character_ids": ["elsa"],
                        "beat_summary": "爱尔莎在客厅微笑。",
                        "prompt_natural": "Elsa in short-sleeved dress.",
                        "image_path": str(p1_path),
                    },
                    {
                        "id": "p1_2",
                        "page": 1,
                        "index_in_page": 2,
                        "role": "medium",
                        "location_id": "loc_home",
                        "character_ids": ["elsa"],
                        "beat_summary": "爱尔莎伸手递茶。",
                        "prompt_natural": "Elsa wearing a long-sleeved dark coat holding tea.",
                        "image_path": str(p2_path),
                    },
                ],
            }
        ],
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    rubric = build_character_visual_rubric(manifest, manifest["pages"][0]["panels"][1], pdir)
    assert rubric[0]["wardrobe_sleeve_lock"]["sleeve_length"] == "short_sleeved"
    assert any("tangled" in f.lower() for f in rubric[0]["forbidden_drifts"])

    # 2. Full-scope `inspect_panel_visual_consistency` + closed-loop `repair_panel_defects` via MockComfyServer!
    async def _run() -> None:
        mock = MockComfyServer(fill_color=(248, 226, 210))
        comfy_url = await mock.start()
        try:
            async with aiohttp.ClientSession() as session:
                qa_before = await inspect_panel_visual_consistency(
                    session=session,
                    projects_dir=projects_dir,
                    project_id="sleeve_arm_qa_demo",
                    panel_id="p1_2",
                    body_zones={
                        "elsa": {
                            "sleeves": [0.15, 0.40, 0.45, 0.75],
                            "prev_sleeves": [0.22, 0.46, 0.48, 0.74],
                            "arm_anatomy": [0.55, 0.40, 0.90, 0.80],
                        }
                    },
                    audit_scope="full",
                    persist_qa=True,
                )
                dtypes = {d["defect_type"] for d in qa_before["defects"]}
                assert "sleeve_outfit_drift" in dtypes
                assert "arm_anatomy_error" in dtypes
                assert qa_before["domain_scores"]["costume_props"] < 100
                assert qa_before["domain_scores"]["body_cybernetics"] < 100
                assert qa_before["passed"] is False

                # Fix the prompt contradiction first, then verify localized self-repair resolves pixel sleeve + arm defects!
                m_fix = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
                m_fix["pages"][0]["panels"][1]["prompt_natural"] = "Elsa wearing a short-sleeved maid dress holding tea."
                (pdir / "manifest.json").write_text(json.dumps(m_fix, ensure_ascii=False, indent=2), encoding="utf-8")

                rep = await repair_panel_defects(
                    session=session,
                    projects_dir=projects_dir,
                    project_id="sleeve_arm_qa_demo",
                    panel_id="p1_2",
                    comfy_url=comfy_url,
                    body_zones={
                        "elsa": {
                            "sleeves": [0.15, 0.40, 0.45, 0.75],
                            "prev_sleeves": [0.22, 0.46, 0.48, 0.74],
                            "arm_anatomy": [0.55, 0.40, 0.90, 0.80],
                        }
                    },
                    max_rounds=1,
                    seed=42,
                )
                assert rep["repaired"] is True
                assert rep["rolled_back"] is False
                assert rep["score_after"] > rep["score_before"]
                assert rep["passed"] is True
        finally:
            await mock.stop()

    asyncio.run(_run())


def test_milestone6_comic_redraw_slicing_thumbnails_modes_and_source_compare_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Milestone 6 Comic-to-Manga Redraw Pipeline E2E:
    1. 4 curated Commercial Comic-Redraw modes exposed via `/api/workbench/redraw-modes` & `/bootstrap`.
    2. Multi-page comic PDF inspection (`POST /inspect-source`) with `page_start`/`page_end` returns compact metadata
       + cached JPEG thumbnail preview URLs (`GET /api/workbench/comic-source/preview`).
    3. `build_offline_comic_manifest` slices exact page range (`page_start=2, page_end=4`) using `webcomic_to_anime_color`
       (MOSS 16px panel sizing + fidelity denoise + anti-watermark negative terms + normalized `source_page_XX.png`).
    4. `GET /projects/{id}/pages/1/scene`, `GET /projects/{id}`, and `GET /projects/{id}/source-page/1` expose
       `has_source_page=True` & original source PNG/resized JPEG for Canvas Side-by-Side Source Compare.
    5. All 4 new Milestone 6 Command Bus tools (`87/87` total) execute cleanly via `/api/workbench/tools/invoke`.
    """
    from PIL import ImageDraw

    from mangaflow_studio_core import vram_manager as vm_mod
    from mangaflow_studio_core.offline_planner import build_offline_comic_manifest

    monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "daemon_m6_comic.json")
    monkeypatch.setattr(vm_mod, "STUDIO_SETTINGS_FILE", tmp_path / "m6_comic_settings.json")
    projects_dir = tmp_path / "outputs"
    uploads_dir = projects_dir / "_studio_uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    # Create a clean 6-page synthetic comic PDF with distinct colored pages
    pdf_path = uploads_dir / "demo_6p_webcomic.pdf"
    page_colors = [
        (230, 80, 80),
        (80, 190, 90),
        (70, 130, 230),
        (220, 180, 60),
        (170, 90, 210),
        (60, 190, 190),
    ]
    pdf_imgs = [Image.new("RGB", (600, 840), col) for col in page_colors]
    pdf_imgs[0].save(pdf_path, format="PDF", save_all=True, append_images=pdf_imgs[1:])

    async def _run() -> None:
        mock = MockComfyServer()
        comfy_url = await mock.start()
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=projects_dir,
            mode="desktop",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        headers = {"Authorization": f"Bearer {info['token']}"}

        try:
            async with aiohttp.ClientSession() as session:
                # 1. Verify 4 Commercial Comic-Redraw Modes in both `/redraw-modes` and `/bootstrap`
                async with session.get(f"{base}/api/workbench/redraw-modes") as r:
                    assert r.status == 200
                    rm_res = await r.json()
                mode_ids = [m["id"] for m in rm_res["modes"]]
                assert mode_ids == ["webcomic_to_anime_color", "bw_to_full_color", "bw_remaster_hd", "style_transfer_2d"]

                async with session.get(f"{base}/api/workbench/bootstrap") as r:
                    assert r.status == 200
                    boot = await r.json()
                assert boot["daemon"]["tools_count"] == 110
                assert len(boot["redraw_modes"]) == 4

                # 2. Inspect 6-page PDF with slice `page_start=2, page_end=4` + fetch cached JPEG thumbnail
                async with session.post(
                    f"{base}/api/workbench/inspect-source",
                    headers=headers,
                    json={"path": str(pdf_path), "kind": "comic", "page_start": 2, "page_end": 4},
                ) as r:
                    assert r.status == 200, await r.text()
                    insp = await r.json()
                assert insp["total_pages"] == 6 and insp["page_count"] == 6
                assert insp["selected_range"] == {"page_start": 2, "page_end": 4}
                assert len(insp["preview_urls"]) == 3
                assert "pages" not in (insp.get("details") or {}), "Raw details.pages bloat must be trimmed!"

                thumb_url = insp["preview_urls"][1]["url"]  # page 3
                async with session.get(f"{base}{thumb_url}") as r:
                    assert r.status == 200
                    assert r.headers.get("Content-Type", "").startswith("image/jpeg")
                    tb_bytes = await r.read()
                with Image.open(io.BytesIO(tb_bytes)) as tim:
                    assert tim.width <= 320 and tim.height > 100

                # 3. Slice pages 2..4 into a `webcomic_to_anime_color` project via `build_offline_comic_manifest`
                work_dir = projects_dir / "m6_opm_slice_demo"
                manifest = build_offline_comic_manifest(
                    project_id="m6_opm_slice_demo",
                    title="草稿漫精绘测试",
                    source_inputs=[pdf_path],
                    style_preset="watercolor_shojo",
                    redraw_mode="webcomic_to_anime_color",
                    redraw_layout_mode="preserve",
                    page_start=2,
                    page_end=4,
                    fidelity=0.35,
                    work_dir=work_dir,
                )
                assert len(manifest.pages) == 3
                assert (work_dir / "source_pages" / "source_page_01.png").is_file()
                assert (work_dir / "source_pages" / "source_page_03.png").is_file()
                p1_panel = manifest.pages[0].panels[0]
                assert p1_panel.gen_size[0] % 16 == 0 and p1_panel.gen_size[1] % 16 == 0
                assert "scanlation watermark" in (p1_panel.negative_prompt or "")
                assert abs(float(p1_panel.redraw_denoise) - 0.68) <= 0.05

                # 4. Verify Source-Page Compare flags & `/source-page/{page}` endpoint
                async with session.get(f"{base}/api/workbench/projects/m6_opm_slice_demo") as r:
                    assert r.status == 200
                    proj = await r.json()
                assert proj["has_source_pages"] is True and proj["source_pages_count"] == 3
                assert proj["pages"][0]["has_source_page"] is True
                assert "/source-page/1" in proj["pages"][0]["source_page_url"]

                async with session.get(f"{base}/api/workbench/projects/m6_opm_slice_demo/pages/1/scene") as r:
                    assert r.status == 200
                    sc1 = await r.json()
                assert sc1["has_source_page"] is True and "/source-page/1" in sc1["source_page_url"]

                async with session.get(f"{base}/api/workbench/projects/m6_opm_slice_demo/source-page/1?w=240") as r:
                    assert r.status == 200
                    sp_bytes = await r.read()
                with Image.open(io.BytesIO(sp_bytes)) as sp_im:
                    assert sp_im.width == 240

                # 5. Invoke all 4 new Milestone 6 Command Bus tools cleanly via `/api/workbench/tools/invoke`
                for tname, targs in (
                    ("list_redraw_modes", {}),
                    ("comic_source_inspect", {"path": str(pdf_path), "page_start": 1, "page_end": 2}),
                    ("project_source_page_info", {"project_id": "m6_opm_slice_demo"}),
                    ("animatic_auto_populate_living_panels", {"project_id": "m6_opm_slice_demo", "overwrite": True}),
                ):
                    async with session.post(
                        f"{base}/api/workbench/tools/invoke",
                        headers=headers,
                        json={"name": tname, "arguments": targs},
                    ) as r:
                        assert r.status == 200, f"Tool {tname} failed: {await r.text()}"
                        assert (await r.json())["ok"] is True
        finally:
            await asyncio.to_thread(daemon.stop)
            await mock.stop()

    asyncio.run(_run())


def test_milestone6_living_manga_fixes_scatter_voices_subtitles_autopopulate_and_parallel_mp4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Milestone 6 Living Motion Manga Battle-Test Regression Suite (`#122` root-cause fixes + parallel MP4):
    1. `_render_living_fx_strip_png` scatters particles naturally across 2D space (NEVER a straight diagonal line!).
    2. Retired `zh-CN-YunzeNeural` removed from catalog & auto-remapped to live `zh-CN-YunjianNeural`;
       multi-genre & age-modifier voice auto-casting (`父亲`, `暮年小王`, `小王（少年回忆态）`, `老店主`, `埼玉`, `疫苗人`, `小女孩`).
    3. 16:9 subtitle bar has ZERO overlap with manga page bottom AND 55-char monologues render cleanly without silent clipping.
    4. 1-click `POST /animatic/living-panels/auto-populate` assigns mood-matched presets across pages while preserving `gflow_video`.
    5. Multi-page (3-page) bounded parallel CPU MP4 render succeeds with valid H.264+AAC & live `eta_sec` progress.
    """
    from mangaflow_studio_core import animatic_video as av_mod
    from PIL import ImageDraw

    from mangaflow_studio_core import vram_manager as vm_mod

    monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "daemon_m6_lm.json")
    monkeypatch.setattr(vm_mod, "STUDIO_SETTINGS_FILE", tmp_path / "m6_lm_settings.json")

    # 1. Verify 2D particle scatter (NOT collapsed onto `y - x = const` diagonal!)
    fx_png = tmp_path / "sunset_scatter.png"
    av_mod._render_living_fx_strip_png(320, 240, "sunset_shimmer", 0.85, fx_png)
    with Image.open(fx_png) as fx_im:
        rgba = fx_im.convert("RGBA")
        # Check top half (320x240): compute variance of (y/240 - x/320) across lit pixels
        diffs: list[float] = []
        px = rgba.load()
        for yy in range(0, 240, 2):
            for xx in range(0, 320, 2):
                if px[xx, yy][3] > 30:
                    diffs.append(((yy / 240.0) - (xx / 320.0)) % 1.0)
        assert len(diffs) >= 80
        mean_d = sum(diffs) / len(diffs)
        var_d = sum((d - mean_d) ** 2 for d in diffs) / len(diffs)
        assert var_d > 0.03, f"Particles collapsed onto diagonal line! var={var_d:.5f}"

    # 2. Verify retired voice removal + legacy remap + age/role-first Chinese voice auto-casting
    zh_ids = [v["id"] for v in av_mod.VOICE_CATALOG_BY_LANG["zh"]]
    assert "zh-CN-YunzeNeural" not in zh_ids
    assert av_mod._normalize_live_voice_id("zh-CN-YunzeNeural") == "zh-CN-YunjianNeural"
    assert av_mod._default_voice_for_speaker("父亲", "zh", {}, 0) == "zh-CN-YunjianNeural"
    assert av_mod._default_voice_for_speaker("暮年小王", "zh", {}, 1) == "zh-CN-YunjianNeural"
    assert av_mod._default_voice_for_speaker("老店主", "zh", {}, 2) == "zh-CN-YunjianNeural"
    assert av_mod._default_voice_for_speaker("小王（少年回忆态）", "zh", {}, 3) == "zh-CN-YunxiaNeural"
    assert av_mod._default_voice_for_speaker("埼玉", "zh", {}, 4) == "zh-CN-YunxiNeural"
    assert av_mod._default_voice_for_speaker("疫苗人", "zh", {}, 5) == "zh-CN-YunjianNeural"
    assert av_mod._default_voice_for_speaker("小女孩", "zh", {}, 6) == "zh-CN-XiaoyiNeural"

    # 3. Verify 16:9 bottom page clearance >= subtitle bar height & long 55-char monologue renders cleanly in 16:9 & 9:16
    _px, py, _pw, ph, _sc = av_mod._compute_living_page_placement(1240, 1754, 1280, 720, {"x": 0, "y": 0, "w": 1, "h": 1})
    bottom_clearance_16x9 = 720 - (py + ph)
    assert bottom_clearance_16x9 >= 132, f"Insufficient 16:9 bottom clearance for subtitles: {bottom_clearance_16x9}px"

    long_mono = "那一刻我才真正明白，五十年的时光里真正被烧录进电路板深处的，从来都不只是冰冷的维护指令，而是她始终未曾遗忘的温柔约定。"
    sub_16x9 = tmp_path / "sub_16x9.png"
    sub_9x16 = tmp_path / "sub_9x16.png"
    av_mod._render_subtitle_overlay_png(1280, 720, speaker="暮年小王", caption_text=long_mono, sfx_text="", kind="thought", lang="zh", burn_subtitles=True, out_png=sub_16x9)
    av_mod._render_subtitle_overlay_png(720, 1280, speaker="暮年小王", caption_text=long_mono, sfx_text="", kind="thought", lang="zh", burn_subtitles=True, out_png=sub_9x16)
    with Image.open(sub_16x9) as s_im:
        # Top of subtitle bar must sit strictly below the manga page bottom `py + ph`!
        bbox_16 = s_im.getbbox()
        assert bbox_16 is not None and bbox_16[1] >= (py + ph - 6), f"Subtitle overlapped manga page bottom: sub_top={bbox_16[1]} vs page_bot={py + ph}"
    assert sub_9x16.stat().st_size > 2000

    # 4 & 5. Full HTTP E2E: legacy Yunze remap + 1-click auto-populate (preserving gflow_video) + 3-page parallel MP4 render
    projects_dir = tmp_path / "outputs"

    async def _run() -> None:
        mock = MockComfyServer()
        comfy_url = await mock.start()
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=projects_dir,
            mode="desktop",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        headers = {"Authorization": f"Bearer {info['token']}"}

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{base}/api/workbench/projects",
                    headers=headers,
                    json={
                        "title": "全本动态漫压测",
                        "project_id": "m6_parallel_mp4",
                        "source_story": "雨夜街头，爱尔莎低声说道：「别怕。」第二页实验室全息屏幕闪烁，小王惊呼：「成功了！」第三页夕阳草地上，暮年小王笑道：「终于见到你了。」",
                    },
                ) as r:
                    assert r.status == 201
                async with session.post(
                    f"{base}/api/workbench/projects/m6_parallel_mp4/pipeline/storyboard/plan",
                    headers=headers,
                    json={"pages": 3, "planner_mode": "offline"},
                ) as r:
                    assert r.status == 200

                # Compact 2-panel template on all 3 pages (6 panels total) for fast real parallel CPU MP4 encode!
                for pg_n in (1, 2, 3):
                    async with session.post(
                        f"{base}/api/workbench/projects/m6_parallel_mp4/pages/{pg_n}/layout-template",
                        headers=headers,
                        json={"template_id": "finale_2_spread_impact", "recompose": False},
                    ) as r:
                        assert r.status == 200

                pdir = projects_dir / "m6_parallel_mp4"
                (pdir / "panels").mkdir(parents=True, exist_ok=True)
                manifest = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
                for pg_i, pg in enumerate(manifest["pages"], start=1):
                    for p_i, pnl in enumerate(pg["panels"], start=1):
                        ip = pdir / "panels" / f"{pnl['id']}.png"
                        Image.new("RGB", (480, 320), (80 + pg_i * 40, 120 + p_i * 30, 180)).save(ip, "PNG")
                        pnl["image_path"] = str(ip)
                        pnl["status"] = "generated"
                (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
                async with session.post(f"{base}/api/workbench/projects/m6_parallel_mp4/compose", headers=headers) as r:
                    assert r.status == 200

                # Legacy `zh-CN-YunzeNeural` submitted via PUT /voices must auto-remap to `zh-CN-YunjianNeural`!
                async with session.put(
                    f"{base}/api/workbench/projects/m6_parallel_mp4/animatic/voices",
                    headers=headers,
                    json={"lang": "zh", "voices": {"旁白": {"voice": "zh-CN-YunzeNeural"}}},
                ) as r:
                    assert r.status == 200
                    vc_remapped = await r.json()
                assert next(s for s in vc_remapped["speakers"] if s["speaker"] == "旁白")["voice"] == "zh-CN-YunjianNeural"

                # Mark p1_1 as cloud `gflow_video` (without real clip file) to prove auto-populate NEVER overwrites it!
                async with session.put(
                    f"{base}/api/workbench/projects/m6_parallel_mp4/animatic/living-panel",
                    headers=headers,
                    json={"page": 1, "panel_id": "p1_1", "mode": "gflow_video"},
                ) as r:
                    assert r.status == 200

                # Trigger 1-click whole-book auto-populate!
                async with session.post(
                    f"{base}/api/workbench/projects/m6_parallel_mp4/animatic/living-panels/auto-populate",
                    headers=headers,
                    json={"overwrite": True, "max_per_page": 1},
                ) as r:
                    assert r.status == 200, await r.text()
                    ap = await r.json()
                assert ap["total_pages"] == 3
                assert ap["configured_living_count"] >= 3
                assert ap["estimated_render_sec"] >= 6
                assert ap["panels"]["p1_1"]["mode"] == "gflow_video", "auto-populate must NEVER overwrite cloud gflow_video!"

                # Reset p1_1 to living_fx so real MP4 render animates all 3 pages cleanly in parallel CPU pool!
                async with session.put(
                    f"{base}/api/workbench/projects/m6_parallel_mp4/animatic/living-panel",
                    headers=headers,
                    json={"page": 1, "panel_id": "p1_1", "mode": "living_fx", "preset": "rain_drift"},
                ) as r:
                    assert r.status == 200

                async with session.post(
                    f"{base}/api/workbench/projects/m6_parallel_mp4/export/animatic-mp4",
                    headers=headers,
                    json={
                        "aspect": "16:9",
                        "resolution": "720p",
                        "fps": 12,
                        "lang": "zh",
                        "page_start": 1,
                        "page_end": 3,
                        "enable_tts": False,
                        "burn_subtitles": True,
                        "render_mode": "living_manga",
                    },
                ) as r:
                    assert r.status == 202, await r.text()
                    j_par = await r.json()
                jid = j_par["job_id"]
                for _ in range(180):
                    await asyncio.sleep(0.35)
                    async with session.get(f"{base}/api/workbench/jobs/{jid}") as r:
                        j_par = await r.json()
                    if j_par["status"] in ("done", "failed", "cancelled"):
                        break
                assert j_par["status"] == "done", f"Parallel 3-page MP4 failed: {j_par.get('error')}"
                assert len(j_par["pages_included"]) == 3
                assert len(j_par["living_panels_animated"]) >= 3
                mp4_p = Path(j_par["mp4_path"])
                assert mp4_p.is_file() and mp4_p.stat().st_size > 15_000
        finally:
            await asyncio.to_thread(daemon.stop)
            await mock.stop()

    asyncio.run(_run())


def test_milestone7_bgm_studio_telemetry_palette_and_offline_bgm_export_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Milestone 7 Full-Throttle Backend E2E:
    1. Built-in 6-preset Commercial Procedural Manga BGM Studio (`GET /api/workbench/bgm/catalog` + `/bootstrap`).
    2. HTTP 206 Partial Content Range streaming on `GET /api/workbench/bgm/preview/{preset_id}` (+ 404 on unknown).
    3. `GET /api/workbench/projects/{id}/telemetry` & `GET /api/workbench/projects/{id}/pages/1/palette`.
    4. `bgm_preset` wired cleanly into BOTH Zero-VRAM MP4 export (with ducking) AND 100% offline HTML5 Living Manga Book!
    5. All 3 new Milestone 7 Command Bus tools (`90/90` total) execute cleanly via `/api/workbench/tools/invoke`.
    """
    from PIL import ImageDraw

    from mangaflow_studio_core import vram_manager as vm_mod

    monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "daemon_m7.json")
    monkeypatch.setattr(vm_mod, "STUDIO_SETTINGS_FILE", tmp_path / "m7_settings.json")
    projects_dir = tmp_path / "outputs"

    async def _run() -> None:
        mock = MockComfyServer()
        comfy_url = await mock.start()
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=projects_dir,
            mode="desktop",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        headers = {"Authorization": f"Bearer {info['token']}"}

        try:
            async with aiohttp.ClientSession() as session:
                # 1. BGM catalog + bootstrap (90 tools + 6 BGM presets)
                async with session.get(f"{base}/api/workbench/bgm/catalog") as r:
                    assert r.status == 200
                    cat = await r.json()
                ids = [p["id"] for p in cat["presets"]]
                assert ids == [
                    "sunset_melancholy",
                    "rain_noir",
                    "cyber_holo",
                    "shonen_impact",
                    "comedy_deadpan",
                    "nostalgia_box",
                ]
                assert all(p["preview_url"].startswith("/api/workbench/bgm/preview/") for p in cat["presets"])

                async with session.get(f"{base}/api/workbench/bootstrap") as r:
                    assert r.status == 200
                    boot = await r.json()
                assert boot["daemon"]["tools_count"] == 110
                assert len(boot["bgm_presets"]) == 6

                # 2. HTTP 206 Range streaming on BGM preview + 404 on invalid preset
                async with session.get(
                    f"{base}/api/workbench/bgm/preview/sunset_melancholy",
                    headers={"Range": "bytes=0-1023"},
                ) as r_rng:
                    assert r_rng.status == 206
                    assert r_rng.headers.get("Content-Type", "").startswith("audio/mpeg")
                    chunk = await r_rng.read()
                    assert len(chunk) == 1024

                async with session.get(f"{base}/api/workbench/bgm/preview/nonexistent_bgm") as r_404:
                    assert r_404.status == 404

                # 3. Create 1-page warm sunset project, render panels & compose
                async with session.post(
                    f"{base}/api/workbench/projects",
                    headers=headers,
                    json={
                        "title": "暮光约定",
                        "project_id": "m7_bgm_demo",
                        "source_story": "夕阳余晖下，爱尔莎微笑说道：「以后也会一直在你身边。」",
                    },
                ) as r:
                    assert r.status == 201
                async with session.post(
                    f"{base}/api/workbench/projects/m7_bgm_demo/pipeline/storyboard/plan",
                    headers=headers,
                    json={"pages": 1, "planner_mode": "offline"},
                ) as r:
                    assert r.status == 200
                async with session.post(
                    f"{base}/api/workbench/projects/m7_bgm_demo/pages/1/layout-template",
                    headers=headers,
                    json={"template_id": "finale_2_spread_impact", "recompose": False},
                ) as r:
                    assert r.status == 200

                pdir = projects_dir / "m7_bgm_demo"
                (pdir / "panels").mkdir(parents=True, exist_ok=True)
                manifest = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
                Image.new("RGB", (640, 420), (235, 148, 82)).save(pdir / "panels" / "p1_1.png", "PNG")
                Image.new("RGB", (640, 420), (218, 118, 95)).save(pdir / "panels" / "p1_2.png", "PNG")
                for pnl in manifest["pages"][0]["panels"]:
                    pnl["image_path"] = str(pdir / "panels" / f"{pnl['id']}.png")
                    pnl["status"] = "generated"
                (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
                async with session.post(f"{base}/api/workbench/projects/m7_bgm_demo/compose", headers=headers) as r:
                    assert r.status == 200

                # 4. Page Ambient Palette (3-stop warm RGB + suggested living_fx & bgm)
                async with session.get(f"{base}/api/workbench/projects/m7_bgm_demo/pages/1/palette") as r:
                    assert r.status == 200
                    pal = await r.json()
                assert pal["ok"] is True
                assert len(pal["stops_rgb"]) == 3 and len(pal["hex_stops"]) == 3
                assert "--ambient-c1" in pal["css_vars"]
                assert pal["warmth"] == "warm"
                assert pal["suggested_living_fx"] in ("sunset_shimmer", "breathe", "sakura_snow", "neon_flicker", "rain_drift", "speed_pulse")
                assert pal["suggested_bgm_preset"] in ids

                # 5. Export offline HTML5 Living Manga Book WITH inline `bgm_preset="nostalgia_box"` (0 external URLs!)
                async with session.post(
                    f"{base}/api/workbench/projects/m7_bgm_demo/export",
                    headers=headers,
                    json={"formats": ["animatic_html"], "bgm_preset": "nostalgia_box", "recompose": False},
                ) as r:
                    assert r.status == 200, await r.text()
                    exp_html = await r.json()
                html_txt = Path(exp_html["animatic_html_path"]).read_text(encoding="utf-8")
                assert 'data-testid="animatic-bgm-btn"' in html_txt
                assert "data:audio/mpeg;base64," in html_txt
                assert "http://" not in html_txt and "https://" not in html_txt

                # 6. Export Zero-VRAM MP4 WITH built-in `bgm_preset="sunset_melancholy"` & voice ducking!
                async with session.post(
                    f"{base}/api/workbench/projects/m7_bgm_demo/export/animatic-mp4",
                    headers=headers,
                    json={
                        "aspect": "16:9",
                        "resolution": "720p",
                        "fps": 12,
                        "lang": "zh",
                        "page_start": 1,
                        "page_end": 1,
                        "enable_tts": False,
                        "bgm_preset": "sunset_melancholy",
                        "bgm_volume": 0.30,
                        "duck_music": True,
                        "render_mode": "living_manga",
                    },
                ) as r:
                    assert r.status == 202, await r.text()
                    j_bgm = await r.json()
                for _ in range(180):
                    await asyncio.sleep(0.35)
                    async with session.get(f"{base}/api/workbench/jobs/{j_bgm['job_id']}") as r:
                        j_bgm = await r.json()
                    if j_bgm["status"] in ("done", "failed", "cancelled"):
                        break
                assert j_bgm["status"] == "done", f"MP4 with bgm_preset failed: {j_bgm.get('error')}"
                assert j_bgm["bgm_preset"] == "sunset_melancholy"
                assert Path(j_bgm["mp4_path"]).stat().st_size > 15_000

                # 7. Project 2100 Studio Telemetry (must reflect exports + recommended BGM!)
                async with session.get(f"{base}/api/workbench/projects/m7_bgm_demo/telemetry") as r:
                    assert r.status == 200
                    tel = await r.json()
                assert tel["ok"] is True
                assert tel["total_pages"] == 1 and tel["total_panels"] == 2
                assert tel["recommended_bgm_preset"] in ids
                assert any(e["kind"] == "mp4" for e in tel["recent_exports"])
                assert any(e["kind"] == "animatic_html" for e in tel["recent_exports"])

                # 8. Invoke all 3 new Milestone 7 Command Bus tools cleanly
                for tname, targs in (
                    ("bgm_list_presets", {}),
                    ("project_studio_telemetry", {"project_id": "m7_bgm_demo"}),
                    ("page_ambient_palette", {"project_id": "m7_bgm_demo", "page": 1}),
                ):
                    async with session.post(
                        f"{base}/api/workbench/tools/invoke",
                        headers=headers,
                        json={"name": tname, "arguments": targs},
                    ) as r:
                        assert r.status == 200, f"Tool {tname} failed: {await r.text()}"
                        assert (await r.json())["ok"] is True
        finally:
            await asyncio.to_thread(daemon.stop)
            await mock.stop()

    asyncio.run(_run())


def test_milestone7_wysiwyg_bubble_coordinate_preservation_regression(tmp_path: Path) -> None:
    """Permanent Regression Fix for `#144` Bubble Coordinate Mystery:
    1. `render_scene_page_image` MUST respect explicit `(x, y)` coordinates in `scene/page_XX.json`
       even when placed near the center of a panel without `manual_position=True` (never teleporting
       to `(0.86, 0.14)` top-right during WYSIWYG recomposition!).
    2. `save_page_scene` MUST automatically stamp `manual_position=True` whenever a bubble's `(x, y)`
       moves by >= 2px so subsequent `apply_smart_bubbles_to_page(force_all=False)` also honors the drag!
    """
    from mangaflow_studio_core.lettering_export import render_scene_page_image
    from mangaflow_studio_core.project_service import resolve_project_asset
    from mangaflow_studio_core.scene_store import apply_smart_bubbles_to_page, load_page_scene, save_page_scene

    projects_dir = tmp_path / "outputs"
    pdir = projects_dir / "wysiwyg_bubble_demo"
    (pdir / "panels").mkdir(parents=True, exist_ok=True)

    # Dark navy panel artwork so white speech bubble pixels stand out unmistakably!
    pnl_png = pdir / "panels" / "p3_3.png"
    Image.new("RGB", (600, 500), (24, 34, 58)).save(pnl_png, "PNG")

    manifest = {
        "project_id": "wysiwyg_bubble_demo",
        "title": "坐标精准回归测试",
        "style": {"page_width": 1240, "page_height": 1754, "reading_direction": "rtl", "color_mode": "full_color"},
        "pages": [
            {
                "page": 3,
                "panels": [
                    {
                        "id": "p3_3",
                        "page": 3,
                        "index_in_page": 1,
                        "role": "medium",
                        "rect": [632, 1080, 564, 580],
                        "polygon": [[632, 1080], [1196, 1080], [1196, 1660], [632, 1660]],
                        "image_path": str(pnl_png),
                        "texts": [{"kind": "speech", "speaker": "埼玉", "text": "……", "pos": [0.86, 0.16]}],
                    }
                ],
            }
        ],
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # Hydrate initial scene (starts top-right)
    sc = load_page_scene(projects_dir, "wysiwyg_bubble_demo", 3)
    b0 = sc["bubbles"][0]
    assert b0["x"] > 1000.0

    # 1. Directly write custom center-left `(x=866.5, y=1225.5)` WITHOUT `manual_position` (reproducing `#144`!)
    b0["x"] = 866.5
    b0["y"] = 1225.5
    b0.pop("manual_position", None)
    rendered = render_scene_page_image(pdir, manifest["pages"][0], sc, manifest["style"], resolve_project_asset)

    # White bubble interior MUST be rendered around (866, 1225) — NOT teleported to top-right (1130, 1140)!
    r_c, g_c, b_c = rendered.getpixel((866, 1225))
    r_tr, g_tr, b_tr = rendered.getpixel((1130, 1140))
    assert (r_c + g_c + b_c) / 3.0 > 200.0, f"Bubble missing at custom center (866,1225): rgb={(r_c, g_c, b_c)}"
    assert (r_tr + g_tr + b_tr) / 3.0 < 90.0, f"Bubble wrongly teleported to top-right (1130,1140): rgb={(r_tr, g_tr, b_tr)}"

    # 2. Saving the moved bubble via `save_page_scene` MUST auto-stamp `manual_position=True`!
    saved = save_page_scene(projects_dir, "wysiwyg_bubble_demo", 3, sc)
    assert saved["bubbles"][0].get("manual_position") is True

    # Subsequent `apply_smart_bubbles_to_page(force_all=False)` must respect the user's manual drag!
    sb_res = apply_smart_bubbles_to_page(projects_dir, "wysiwyg_bubble_demo", 3, force_all=False, recompose=False)
    assert abs(float(sb_res["scene"]["bubbles"][0]["x"]) - 866.5) < 3.0


def test_milestone7_wave2_rich_project_list_waveform_and_collector_bundle_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Milestone 7 Wave 2 Backend E2E (`#167`):
    1. Rich `GET /api/workbench/projects` metadata (`cover_url`, `living_panels_count`, `has_source_pages`, `bgm_preset`)
       with ZERO N+1 fetches!
    2. Real Audio Waveform Envelope API (`GET /api/workbench/projects/{id}/pages/{page}/waveform` + Command `page_audio_waveform`)
       verifying BOTH fast deterministic `text_rhythm` fallback AND real CPU-ffmpeg decoded `tts_mp3` peaks from cached `.mp3`!
    3. 1-Click Collector's Edition Master Bundle (`POST /api/workbench/projects/{id}/export/collector-bundle` + Command
       `project_export_collector_bundle`) packaging PDF + CBZ + Webtoon + Living HTML5 + MP4/SRT + Cover + README.txt
       into `{project_id}_collector_bundle.zip` with instant download URL and telemetry registration!
    """
    import hashlib
    import shutil
    import zipfile

    from PIL import ImageDraw

    from mangaflow_studio_core import vram_manager as vm_mod
    from mangaflow_studio_core.animatic_video import get_animatic_voice_cast
    from mangaflow_studio_core.bgm_studio import ensure_bgm_preset_mp3

    monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "daemon_m7w2.json")
    monkeypatch.setattr(vm_mod, "STUDIO_SETTINGS_FILE", tmp_path / "m7w2_settings.json")
    projects_dir = tmp_path / "outputs"

    async def _run() -> None:
        mock = MockComfyServer()
        comfy_url = await mock.start()
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=projects_dir,
            mode="desktop",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        headers = {"Authorization": f"Bearer {info['token']}"}

        try:
            async with aiohttp.ClientSession() as session:
                pid = "m7w2_collector_demo"
                # 1. Create project, plan 1 page with 2 panels, render & compose
                async with session.post(
                    f"{base}/api/workbench/projects",
                    headers=headers,
                    json={
                        "title": "燃魂决战·典藏版",
                        "project_id": pid,
                        "source_story": "埼玉一拳挥出：「出发吧！又是一击就解决了！！」",
                    },
                ) as r:
                    assert r.status == 201
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/pipeline/storyboard/plan",
                    headers=headers,
                    json={"pages": 1, "planner_mode": "offline"},
                ) as r:
                    assert r.status == 200
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/pages/1/layout-template",
                    headers=headers,
                    json={"template_id": "finale_2_spread_impact", "recompose": False},
                ) as r:
                    assert r.status == 200

                pdir = projects_dir / pid
                (pdir / "panels").mkdir(parents=True, exist_ok=True)
                manifest = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
                Image.new("RGB", (640, 420), (225, 110, 60)).save(pdir / "panels" / "p1_1.png", "PNG")
                Image.new("RGB", (640, 420), (45, 70, 120)).save(pdir / "panels" / "p1_2.png", "PNG")
                # Ensure p1_1 has dialogue and p1_2 is silent so we test BOTH spoken + silent waveforms!
                manifest["pages"][0]["panels"][0]["texts"] = [
                    {"kind": "speech", "speaker": "埼玉", "text": "出发吧！又是一击就解决了！！", "pos": [0.8, 0.2]}
                ]
                manifest["pages"][0]["panels"][1]["texts"] = []
                for pnl in manifest["pages"][0]["panels"]:
                    pnl["image_path"] = str(pdir / "panels" / f"{pnl['id']}.png")
                    pnl["status"] = "generated"
                (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
                # Clear stale scene/page_01.json created before direct manifest text edit so compose hydrates updated bubbles
                stale_scene = pdir / "scene" / "page_01.json"
                if stale_scene.is_file():
                    stale_scene.unlink()

                # Rebuild scene from updated manifest & compose page_01.png + PDF
                async with session.post(f"{base}/api/workbench/projects/{pid}/compose", headers=headers) as r:
                    assert r.status == 200

                # Mark 1 panel as Living Panel (`living_fx`)
                async with session.put(
                    f"{base}/api/workbench/projects/{pid}/animatic/living-panel",
                    headers=headers,
                    json={"panel_id": "p1_1", "page": 1, "mode": "living_fx", "preset": "speed_pulse", "intensity": 0.85},
                ) as r:
                    assert r.status == 200

                # 2. Verify Rich Project-List Metadata (`GET /api/workbench/projects`)
                async with session.get(f"{base}/api/workbench/projects") as r:
                    assert r.status == 200
                    plist = (await r.json())["projects"]
                item = next(p for p in plist if p["id"] == pid)
                assert item["cover_url"].startswith(f"/api/workbench/projects/{pid}/files/pages/page_01.png")
                assert item["living_panels_count"] == 1
                assert item["has_source_pages"] is False
                assert item["bgm_preset"] in (
                    "sunset_melancholy", "rain_noir", "cyber_holo", "shonen_impact", "comedy_deadpan", "nostalgia_box"
                )
                # Confirm cover_url serves actual HTTP 200 PNG bytes!
                async with session.get(f"{base}{item['cover_url']}") as r_cov:
                    assert r_cov.status == 200
                    assert len(await r_cov.read()) > 500

                # Add a source_page and verify `has_source_pages` flips True instantaneously
                (pdir / "source_pages").mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (320, 450), (200, 200, 200)).save(pdir / "source_pages" / "source_page_01.png", "PNG")
                async with session.get(f"{base}/api/workbench/projects") as r:
                    item2 = next(p for p in (await r.json())["projects"] if p["id"] == pid)
                assert item2["has_source_pages"] is True

                # 3A. Waveform API BEFORE TTS cache -> deterministic `text_rhythm` on p1_1 & `silent` on p1_2!
                async with session.get(f"{base}/api/workbench/projects/{pid}/pages/1/waveform?bins=20") as r:
                    assert r.status == 200, await r.text()
                    wf_fallback = await r.json()
                assert wf_fallback["ok"] is True
                assert wf_fallback["bins"] == 20
                assert wf_fallback["cached_audio_panels"] == 0
                assert wf_fallback["total_panels"] == 2
                p1_fb = wf_fallback["by_panel"]["p1_1"]
                p2_fb = wf_fallback["by_panel"]["p1_2"]
                assert p1_fb["source"] == "text_rhythm" and p1_fb["has_cached_audio"] is False
                assert len(p1_fb["peaks"]) == 20 and all(0.0 <= v <= 1.0 for v in p1_fb["peaks"])
                assert max(p1_fb["peaks"]) >= 0.75
                assert p2_fb["source"] == "silent" and len(p2_fb["peaks"]) == 20

                # 3B. Seed a REAL MP3 at the exact SHA-256 TTS cache path for p1_1 -> real CPU-ffmpeg `tts_mp3` waveform!
                vc = get_animatic_voice_cast(projects_dir, pid, lang="zh")
                v_saitama = next(s for s in vc["speakers"] if s["speaker"] == "埼玉")
                cap_txt = "出发吧！又是一击就解决了！！"
                tts_key = hashlib.sha256(
                    f"edge|{v_saitama['voice']}|{v_saitama['rate']}|{v_saitama['pitch']}|{cap_txt}".encode("utf-8")
                ).hexdigest()[:24]
                tts_dir = pdir / "animatic_cache" / "tts"
                tts_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ensure_bgm_preset_mp3("shonen_impact"), tts_dir / f"{tts_key}.mp3")

                async with session.get(f"{base}/api/workbench/projects/{pid}/pages/1/waveform?bins=24") as r:
                    assert r.status == 200
                    wf_real = await r.json()
                assert wf_real["cached_audio_panels"] == 1
                p1_real = wf_real["by_panel"]["p1_1"]
                assert p1_real["source"] == "tts_mp3" and p1_real["has_cached_audio"] is True
                assert len(p1_real["peaks"]) == 24
                assert all(0.0 <= v <= 1.0 for v in p1_real["peaks"])
                assert p1_real["duration_sec"] > 5.0
                assert max(p1_real["peaks"]) >= 0.95

                # 4. Export PDF + CBZ + Webtoon + Living HTML5 (with `shonen_impact` BGM) + dummy MP4/SRT
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/export",
                    headers=headers,
                    json={"formats": ["all_with_animatic"], "bgm_preset": "shonen_impact", "recompose": False},
                ) as r:
                    assert r.status == 200, await r.text()
                (pdir / "pages" / f"{pid}_animatic_16x9.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 2048)
                (pdir / "pages" / f"{pid}_animatic_16x9.srt").write_text(
                    "1\n00:00:00,000 --> 00:00:02,000\n埼玉：出发吧！\n", encoding="utf-8"
                )

                # Confirm persisted `bgm_preset` now shows in `GET /api/workbench/projects`!
                async with session.get(f"{base}/api/workbench/projects") as r:
                    item3 = next(p for p in (await r.json())["projects"] if p["id"] == pid)
                assert item3["bgm_preset"] == "shonen_impact"

                # 5. 1-Click Collector's Edition Master Bundle (`POST /export/collector-bundle`)
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/export/collector-bundle",
                    headers=headers,
                    json={},
                ) as r:
                    assert r.status == 200, await r.text()
                    cb = await r.json()
                assert cb["ok"] is True
                assert cb["filename"] == f"{pid}_collector_bundle.zip"
                assert cb["download_url"].startswith(f"/api/workbench/projects/{pid}/export/file?name={pid}_collector_bundle.zip")
                assert set(cb["included_formats"]) == {"pdf", "cbz", "webtoon_png", "animatic_html", "mp4", "srt"}
                assert cb["missing_formats"] == []
                assert cb["size_bytes"] > 2000

                # Download the zip via the returned `download_url` and inspect its contents!
                async with session.get(f"{base}{cb['download_url']}") as r_dl:
                    assert r_dl.status == 200
                    zip_bytes = await r_dl.read()
                with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
                    names = set(zf.namelist())
                    assert "README.txt" in names
                    assert "cover_page_01.png" in names
                    assert any(n.startswith("print_pdf/") and n.endswith(".pdf") for n in names)
                    assert any(n.startswith("comic_cbz/") and n.endswith(".cbz") for n in names)
                    assert any(n.startswith("webtoon_png/") and n.endswith(".png") for n in names)
                    assert any(n.startswith("living_html5/") and n.endswith(".html") for n in names)
                    assert any(n.startswith("motion_video/") and n.endswith(".mp4") for n in names)
                    assert any(n.startswith("motion_video/") and n.endswith(".srt") for n in names)
                    readme_body = zf.read("README.txt").decode("utf-8")
                    assert "Collector's Edition Master Bundle" in readme_body
                    assert pid in readme_body

                # Verify Telemetry registers `collector_bundle` in `recent_exports`
                async with session.get(f"{base}/api/workbench/projects/{pid}/telemetry") as r:
                    tel = await r.json()
                assert any(e["kind"] == "collector_bundle" for e in tel["recent_exports"])

                # 6. Verify BOTH new Command Bus tools (`92/92`) work cleanly via `/api/workbench/tools/invoke`!
                for tname, targs in (
                    ("page_audio_waveform", {"project_id": pid, "page": 1, "bins": 16}),
                    ("project_export_collector_bundle", {"project_id": pid}),
                ):
                    async with session.post(
                        f"{base}/api/workbench/tools/invoke",
                        headers=headers,
                        json={"name": tname, "arguments": targs},
                    ) as r:
                        assert r.status == 200, f"Tool {tname} failed: {await r.text()}"
                        body = await r.json()
                        assert body["ok"] is True
                        if tname == "page_audio_waveform":
                            assert body["result"]["bins"] == 16
                            assert body["result"]["cached_audio_panels"] == 1
                        else:
                            # Re-bundling MUST NOT self-nest the prior collector zip!
                            arc_paths = [f["archive_path"] for f in body["result"]["files_included"]]
                            assert not any(p.endswith("_collector_bundle.zip") for p in arc_paths)
        finally:
            await asyncio.to_thread(daemon.stop)
            await mock.stop()

    asyncio.run(_run())


def test_milestone7_i18n_speaker_pills_srt_and_non_zh_voice_casting(tmp_path: Path) -> None:
    """Permanent regression for `#175` Global i18n Living Motion Manga fixes:
    1. `_localize_speaker_label` translates Chinese speakers, parentheticals & role badges cleanly for en/ja/ko.
    2. `_default_voice_for_speaker` accurately matches male/female voices on non-zh tracks (e.g. `父亲` -> male `en-US-GuyNeural`).
    3. English MP4 export generates clean English `.srt` (`Elsa: ...` / `Father: ...`, zero `：` or raw Chinese speaker tags!).
    """
    from mangaflow_studio_core.animatic_video import (
        VOICE_CATALOG_BY_LANG,
        _default_voice_for_speaker,
        _localize_speaker_label,
        render_project_animatic_mp4_sync,
    )

    assert _localize_speaker_label("爱尔莎", "speech", "en") == "Elsa"
    assert _localize_speaker_label("父亲（工程师）", "speech", "en") == "Father"
    assert _localize_speaker_label("小王（少年回忆态）", "speech", "en") == "Young Xiao Wang"
    assert _localize_speaker_label("暮年小王", "speech", "en") == "Elder Xiao Wang"
    assert _localize_speaker_label("独眼帕克", "speech", "en") == "One-Eyed Parker"
    assert _localize_speaker_label("客服", "speech", "en") == "Support AI"
    assert _localize_speaker_label("接待员", "speech", "en") == "Clerk"
    assert _localize_speaker_label("主持人", "speech", "en") == "Host"
    assert _localize_speaker_label("", "narration", "en") == "Narrator"
    assert _localize_speaker_label("", "thought", "en") == "Inner Voice"
    assert _localize_speaker_label("", "speech", "en") == "Dialogue"
    assert _localize_speaker_label("老张", "speech", "ja") == "チャンさん"
    assert _localize_speaker_label("旁白", "narration", "ko") == "내레이션"

    en_male_ids = {v["id"] for v in VOICE_CATALOG_BY_LANG["en"] if v["gender"] == "male"}
    en_female_ids = {v["id"] for v in VOICE_CATALOG_BY_LANG["en"] if v["gender"] == "female"}
    assert _default_voice_for_speaker("父亲", "en", {"父亲（工程师）": "male"}, 1) in en_male_ids
    assert _default_voice_for_speaker("父亲", "en", {}, 1) in en_male_ids
    assert _default_voice_for_speaker("少年小王", "en", {}, 1) in en_male_ids
    assert _default_voice_for_speaker("爱尔莎", "en", {}, 0) in en_female_ids
    assert _default_voice_for_speaker("小女孩", "en", {}, 0) in en_female_ids
    assert _default_voice_for_speaker("父亲", "ja", {}, 1) == "ja-JP-KeitaNeural"
    assert _default_voice_for_speaker("父亲", "ko", {}, 1) == "ko-KR-InJoonNeural"

    # End-to-end 1-page English MP4 + SRT verification (0 VRAM, 0 TTS network!)
    projects_dir = tmp_path / "outputs"
    pid = "i18n_en_srt_demo"
    pdir = projects_dir / pid
    (pdir / "panels").mkdir(parents=True, exist_ok=True)
    (pdir / "pages").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (600, 420), (40, 55, 85)).save(pdir / "panels" / "p1_1.png", "PNG")
    Image.new("RGB", (600, 420), (85, 55, 40)).save(pdir / "panels" / "p1_2.png", "PNG")
    manifest = {
        "project_id": pid,
        "title": "Circuit Love",
        "language": "zh",
        "style": {"page_width": 1240, "page_height": 1754, "reading_direction": "rtl", "color_mode": "full_color"},
        "pages": [
            {
                "page": 1,
                "panels": [
                    {
                        "id": "p1_1",
                        "page": 1,
                        "index_in_page": 1,
                        "role": "medium",
                        "rect": [44, 44, 1152, 800],
                        "image_path": str(pdir / "panels" / "p1_1.png"),
                        "texts": [{"kind": "speech", "speaker": "爱尔莎", "text": "我一直在等你。", "pos": [0.8, 0.2]}],
                    },
                    {
                        "id": "p1_2",
                        "page": 1,
                        "index_in_page": 2,
                        "role": "medium",
                        "rect": [44, 880, 1152, 800],
                        "image_path": str(pdir / "panels" / "p1_2.png"),
                        "texts": [{"kind": "speech", "speaker": "父亲", "text": "记住你的承诺。", "pos": [0.8, 0.2]}],
                    },
                ],
            }
        ],
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # Add English bubble translations cleanly in scene/page_01.json
    from mangaflow_studio_core.scene_store import load_page_scene, save_page_scene

    sc = load_page_scene(projects_dir, pid, 1)
    sc["bubbles"][0]["translations"] = {"zh": "我一直在等你。", "en": "I have been waiting for you."}
    sc["bubbles"][1]["translations"] = {"zh": "记住你的承诺。", "en": "Remember your promise."}
    save_page_scene(projects_dir, pid, 1, sc)

    res = render_project_animatic_mp4_sync(
        projects_dir,
        pid,
        aspect="16:9",
        resolution="720p",
        fps=12,
        lang="en",
        page_start=1,
        page_end=1,
        enable_tts=False,
        burn_subtitles=True,
        render_mode="living_manga",
    )
    srt_text = Path(res["srt_path"]).read_text(encoding="utf-8")
    assert "Elsa: I have been waiting for you." in srt_text
    assert "Father: Remember your promise." in srt_text
    assert "：" not in srt_text
    assert "爱尔莎" not in srt_text
    assert "父亲" not in srt_text


def test_strict_93_tool_multi_protocol_conformance_audit() -> None:
    """Strict 93-Tool Multi-Protocol Schema Conformance Audit (`#181`):
    Verifies EVERY SINGLE ONE of the 93 unified commands exports 100% cleanly across:
      (a) WorkbenchCommandBus handler parity (`async def _cmd_<name>`),
      (b) MCP `tools/list` stdio JSON-RPC (`mangaflow_studio_core.mcp_server`),
      (c) OpenAI Function Calling `tools` (valid names, object schemas, zero broken `$ref`),
      (d) Gemini `function_declarations` (strict key allow-list, valid types, typed array `items`, zero `$ref`/`anyOf`/`oneOf`/`allOf`/`title`/`$defs`),
      (e) `mangaflow-studio-ctl` CLI `list-tools` across all 4 formats (`openai`, `gemini`, `mcp`, `table`).
    """
    import inspect
    import re
    import subprocess
    import sys

    from mangaflow_studio_core.commands import (
        COMMAND_SPECS,
        WorkbenchCommandBus,
        export_gemini_tools,
        export_mcp_tools,
        export_openai_tools,
    )
    from mangaflow_studio_core.mcp_server import MangaFlowMCPServer

    assert len(COMMAND_SPECS) == 110
    spec_names = [s.name for s in COMMAND_SPECS]
    assert len(set(spec_names)) == 110, "Duplicate tool names in COMMAND_SPECS!"

    # (a) Handler parity & identifier validity
    for s in COMMAND_SPECS:
        assert re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", s.name), f"Invalid tool identifier: {s.name}"
        assert s.description and len(s.description.strip()) >= 8, f"Empty/short description on {s.name}"
        handler = getattr(WorkbenchCommandBus, f"_cmd_{s.name}", None)
        assert handler is not None and inspect.iscoroutinefunction(handler), f"Missing async handler _cmd_{s.name}"

    oa = export_openai_tools()
    gm = export_gemini_tools()[0]["function_declarations"]
    mc = export_mcp_tools()
    assert [t["function"]["name"] for t in oa] == spec_names
    assert [d["name"] for d in gm] == spec_names
    assert [t["name"] for t in mc] == spec_names

    # (b) MCP JSON-RPC `tools/list` handler check
    async def _check_mcp() -> list[dict[str, Any]]:
        srv = MangaFlowMCPServer(client=None)  # type: ignore[arg-type]
        resp = await srv.handle_message({"jsonrpc": "2.0", "id": 101, "method": "tools/list"})
        assert resp is not None and "result" in resp
        return resp["result"]["tools"]

    mcp_listed = asyncio.run(_check_mcp())
    assert [t["name"] for t in mcp_listed] == spec_names
    for mt in mcp_listed:
        schema = mt["inputSchema"]
        assert schema.get("type") == "object"
        assert isinstance(schema.get("properties"), dict)
        for req_k in schema.get("required") or []:
            assert req_k in schema["properties"], f"MCP required '{req_k}' missing from properties on {mt['name']}"

    # (c) OpenAI Function Calling validation (zero broken $ref)
    def _walk_openai(node: Any, root_defs: dict[str, Any], tname: str, path: str) -> None:
        if isinstance(node, list):
            for idx, item in enumerate(node):
                _walk_openai(item, root_defs, tname, f"{path}[{idx}]")
            return
        if not isinstance(node, dict):
            return
        if "$ref" in node:
            rk = str(node["$ref"]).split("/")[-1]
            assert rk in root_defs, f"Broken OpenAI $ref '{rk}' in {tname}.{path}"
        for k, v in node.items():
            if k in ("properties", "$defs") and isinstance(v, dict):
                for pk, pv in v.items():
                    _walk_openai(pv, root_defs, tname, f"{path}.{k}.{pk}")
            elif k in ("items", "additionalProperties") and isinstance(v, dict):
                _walk_openai(v, root_defs, tname, f"{path}.{k}")
            elif k in ("anyOf", "oneOf", "allOf") and isinstance(v, list):
                _walk_openai(v, root_defs, tname, f"{path}.{k}")

    for ot in oa:
        assert ot["type"] == "function"
        fn = ot["function"]
        params = fn["parameters"]
        assert params.get("type") == "object" and isinstance(params.get("properties"), dict)
        _walk_openai(params, params.get("$defs") or {}, fn["name"], "parameters")

    # (d) Strict Gemini OpenAPI Schema allow-list validation across ALL 93 tools
    allowed_gemini_keys = {"type", "description", "properties", "required", "items", "enum", "nullable", "minimum", "maximum"}
    allowed_gemini_types = {"object", "string", "integer", "number", "boolean", "array"}

    def _walk_gemini(node: Any, tname: str, path: str) -> None:
        assert isinstance(node, dict), f"Expected dict at {tname}.{path}"
        for k, v in node.items():
            assert k in allowed_gemini_keys, f"Unsupported Gemini key '{k}' at {tname}.{path}"
        t_val = node.get("type")
        assert t_val in allowed_gemini_types, f"Invalid Gemini type '{t_val}' at {tname}.{path}"
        if t_val == "array":
            assert isinstance(node.get("items"), dict) and node["items"].get("type") in allowed_gemini_types, (
                f"Gemini array missing typed items at {tname}.{path}: {node.get('items')}"
            )
            _walk_gemini(node["items"], tname, f"{path}.items")
        if t_val == "object":
            props = node.get("properties")
            assert isinstance(props, dict), f"Gemini object missing properties dict at {tname}.{path}"
            for rk in node.get("required") or []:
                assert rk in props, f"Gemini required '{rk}' missing from properties at {tname}.{path}"
            for pk, pv in props.items():
                _walk_gemini(pv, tname, f"{path}.properties.{pk}")
        if "enum" in node:
            assert isinstance(node["enum"], list) and len(node["enum"]) > 0, f"Empty Gemini enum at {tname}.{path}"

    for decl in gm:
        assert decl["name"] and decl["description"]
        _walk_gemini(decl["parameters"], decl["name"], "parameters")

    # (e) CLI `mangaflow-studio-ctl list-tools` conformance across all 4 formats
    env = {**os.environ, "PYTHONUTF8": "1"}
    for fmt in ("openai", "gemini", "mcp", "table"):
        proc = subprocess.run(
            [sys.executable, "-m", "mangaflow_studio_core.ctl", "list-tools", "--format", fmt],
            cwd=str(STUDIO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=25,
        )
        assert proc.returncode == 0, f"ctl list-tools --format {fmt} failed: {proc.stderr}"
        if fmt == "openai":
            assert [x["function"]["name"] for x in json.loads(proc.stdout)] == spec_names
        elif fmt == "gemini":
            assert [x["name"] for x in json.loads(proc.stdout)[0]["function_declarations"]] == spec_names
        elif fmt == "mcp":
            assert [x["name"] for x in json.loads(proc.stdout)] == spec_names
        else:
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
            assert len(lines) == 110


def test_milestone7_share_poster_exporter_and_collector_bundle_integration_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2100 Commercial Share Poster Exporter (`#181`, 93rd Command Bus tool):
    1. `POST /api/workbench/projects/{id}/export/share-poster` renders crisp `1200x1600` PNG (0 GPU VRAM)
       in both `obsidian` and `porcelain` themes with instant `download_url` & `/telemetry` registration.
    2. Command Bus tool `project_export_share_poster` executes cleanly via `/api/workbench/tools/invoke`.
    3. `POST /api/workbench/projects/{id}/export/collector-bundle` automatically packages `share_poster/*.png`
       inside `{project_id}_collector_bundle.zip`!
    """
    import zipfile

    from PIL import ImageDraw

    from mangaflow_studio_core import vram_manager as vm_mod

    monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "daemon_poster.json")
    monkeypatch.setattr(vm_mod, "STUDIO_SETTINGS_FILE", tmp_path / "poster_settings.json")
    projects_dir = tmp_path / "outputs"

    async def _run() -> None:
        mock = MockComfyServer()
        comfy_url = await mock.start()
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=projects_dir,
            mode="desktop",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        headers = {"Authorization": f"Bearer {info['token']}"}

        try:
            async with aiohttp.ClientSession() as session:
                pid = "share_poster_2100_demo"
                async with session.post(
                    f"{base}/api/workbench/projects",
                    headers=headers,
                    json={
                        "title": "她的爱已经烧录进了电路板",
                        "project_id": pid,
                        "source_story": "夕阳余晖下，机械少女爱尔莎微笑着望向远方。",
                    },
                ) as r:
                    assert r.status == 201
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/pipeline/storyboard/plan",
                    headers=headers,
                    json={"pages": 1, "planner_mode": "offline"},
                ) as r:
                    assert r.status == 200

                pdir = projects_dir / pid
                (pdir / "panels").mkdir(parents=True, exist_ok=True)
                manifest = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
                for idx, pnl in enumerate(manifest["pages"][0]["panels"]):
                    c = (232, 138, 74) if idx % 2 == 0 else (68, 128, 212)
                    Image.new("RGB", (600, 800), c).save(pdir / "panels" / f"{pnl['id']}.png", "PNG")
                    pnl["image_path"] = str(pdir / "panels" / f"{pnl['id']}.png")
                    pnl["status"] = "generated"
                (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
                async with session.post(f"{base}/api/workbench/projects/{pid}/compose", headers=headers) as r:
                    assert r.status == 200
                async with session.put(
                    f"{base}/api/workbench/projects/{pid}/animatic/living-panel",
                    headers=headers,
                    json={"panel_id": manifest["pages"][0]["panels"][0]["id"], "page": 1, "mode": "living_fx", "preset": "sunset_shimmer"},
                ) as r:
                    assert r.status == 200

                # 1. Obsidian Dark 1200x1600 Share Poster via REST
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/export/share-poster",
                    headers=headers,
                    json={"page": 1, "theme": "obsidian"},
                ) as r:
                    assert r.status == 200, await r.text()
                    sp_dark = await r.json()
                assert sp_dark["ok"] is True
                assert sp_dark["width"] == 1200 and sp_dark["height"] == 1600
                assert sp_dark["theme"] == "obsidian"
                assert sp_dark["zero_vram"] is True
                async with session.get(f"{base}{sp_dark['download_url']}") as r_dl:
                    assert r_dl.status == 200
                    dark_img = Image.open(io.BytesIO(await r_dl.read()))
                    assert dark_img.size == (1200, 1600)
                    # Dark obsidian border pixel should be dark
                    dr, dg, db = dark_img.getpixel((20, 1580))
                    assert (dr + dg + db) / 3.0 < 95.0

                # 2. Porcelain Light 1200x1600 Share Poster via Command Bus (`project_export_share_poster`)
                async with session.post(
                    f"{base}/api/workbench/tools/invoke",
                    headers=headers,
                    json={
                        "name": "project_export_share_poster",
                        "arguments": {"project_id": pid, "page": 1, "theme": "porcelain", "tagline": "2100 商业动态漫画典藏首发"},
                    },
                ) as r:
                    assert r.status == 200, await r.text()
                    sp_cmd = (await r.json())["result"]
                assert sp_cmd["theme"] == "porcelain" and sp_cmd["width"] == 1200 and sp_cmd["height"] == 1600
                light_img = Image.open(sp_cmd["poster_path"])
                lr, lg, lb = light_img.getpixel((20, 1580))
                assert (lr + lg + lb) / 3.0 > 180.0

                # 3. Verify Obsidian & Porcelain posters coexist cleanly on disk (`_obsidian.png` vs `_porcelain.png`, `#196`)!
                assert sp_dark["filename"] == f"{pid}_share_poster_obsidian.png"
                assert sp_cmd["filename"] == f"{pid}_share_poster_porcelain.png"
                assert Path(sp_dark["poster_path"]).is_file() and Path(sp_cmd["poster_path"]).is_file()
                # Re-verify Obsidian file was NOT overwritten by Porcelain!
                dr2, dg2, db2 = Image.open(sp_dark["poster_path"]).getpixel((20, 1580))
                assert (dr2 + dg2 + db2) / 3.0 < 95.0

                # 4. Telemetry registers `share_poster` AND Collector Bundle includes BOTH themed posters!
                async with session.get(f"{base}/api/workbench/projects/{pid}/telemetry") as r:
                    tel = await r.json()
                assert any(e["kind"] == "share_poster" for e in tel["recent_exports"])

                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/export/collector-bundle",
                    headers=headers,
                    json={},
                ) as r:
                    assert r.status == 200
                    cb = await r.json()
                assert "share_poster" in cb["included_formats"]
                with zipfile.ZipFile(cb["bundle_path"], "r") as zf:
                    znames = set(zf.namelist())
                    assert f"share_poster/{pid}_share_poster_obsidian.png" in znames
                    assert f"share_poster/{pid}_share_poster_porcelain.png" in znames

                # 5. Verify `manga2manga` redraw mode uses accurate redraw badge & tagline (not "治愈漫画"!)
                manifest["mode"] = "manga2manga"
                (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/export/share-poster",
                    headers=headers,
                    json={"page": 1, "theme": "obsidian"},
                ) as r:
                    assert r.status == 200
                    sp_redraw = await r.json()
                assert sp_redraw["edition_badge"] == "商业重绘 · 全彩精制"
                assert sp_redraw["tagline"] == "原作全彩精绘重制 · 商业漫画"
        finally:
            await asyncio.to_thread(daemon.stop)
            await mock.stop()

    asyncio.run(_run())


def test_manga_first_product_positioning_zero_banned_copy_regression(tmp_path: Path) -> None:
    """Permanent Product Positioning Regression (`#222`):
    MangaFlowStudio is a commercial MANGA workstation (漫画 / 动态漫画), NOT a generic video/drama generator.
    Enforces ZERO occurrences of `一键出大片`, `出大片`, `大片`, `漫剧`, `影院成片`, `影院级`, `母带`, or `电影镜头` across:
      1. Every `.py` file inside `mangaflow_studio_core/`,
      2. All 93 Command Bus tool descriptions & OpenAI/Gemini/MCP schemas,
      3. All Pro Presets, Redraw Modes, BGM Presets, and Starter Stories catalogs,
      4. Rendered Offline HTML5 Living Manga Book, Share Posters (`novel2manga` & `manga2manga`), and Collector Bundle README.txt!
    """
    from mangaflow_studio_core.animatic import export_project_animatic_html
    from mangaflow_studio_core.bgm_studio import export_project_share_poster, list_bgm_presets
    from mangaflow_studio_core.commands import COMMAND_SPECS, export_mcp_tools
    from mangaflow_studio_core.pro_presets import (
        list_comic_redraw_modes,
        list_pro_presets,
        list_starter_stories,
    )
    from mangaflow_studio_core.project_service import export_project_collector_bundle

    banned_tokens = ("一键出大片", "出大片", "大片", "漫剧", "影院成片", "影院级", "母带", "电影镜头")

    # 1. Exhaustive scan of every `.py` file in `mangaflow_studio_core/`
    core_dir = STUDIO_ROOT / "mangaflow_studio_core"
    for py_file in sorted(core_dir.rglob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        for tok in banned_tokens:
            assert tok not in src, f"Banned copy '{tok}' found in {py_file.name}!"

    # 2. All 110 Command Bus tool specs & exported MCP schemas
    assert len(COMMAND_SPECS) == 110
    for spec in COMMAND_SPECS:
        for tok in banned_tokens:
            assert tok not in spec.description, f"Banned copy '{tok}' in tool {spec.name}!"
    mcp_blob = json.dumps(export_mcp_tools(), ensure_ascii=False)
    for tok in banned_tokens:
        assert tok not in mcp_blob, f"Banned copy '{tok}' in exported MCP schemas!"

    # 3. All user-facing backend catalogs
    catalog_blob = json.dumps(
        {
            "pro_presets": list_pro_presets(),
            "redraw_modes": list_comic_redraw_modes(),
            "bgm_presets": list_bgm_presets(),
            "starter_stories": list_starter_stories(),
        },
        ensure_ascii=False,
    )
    for tok in banned_tokens:
        assert tok not in catalog_blob, f"Banned copy '{tok}' in backend catalogs!"

    # 4. Rendered Offline HTML5 + Share Posters (both novel2manga & manga2manga) + Collector Bundle README
    projects_dir = tmp_path / "outputs"
    pid = "manga_copy_guard_demo"
    pdir = projects_dir / pid
    (pdir / "panels").mkdir(parents=True, exist_ok=True)
    (pdir / "pages").mkdir(parents=True, exist_ok=True)
    (pdir / "export").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (600, 800), (220, 145, 90)).save(pdir / "panels" / "p1_1.png", "PNG")
    Image.new("RGB", (1240, 1754), (220, 145, 90)).save(pdir / "pages" / "page_01.png", "PNG")
    manifest = {
        "project_id": pid,
        "title": "漫画创作验证",
        "mode": "novel2manga",
        "language": "zh",
        "style": {"preset": "full_color_anime", "page_width": 1240, "page_height": 1754},
        "pages": [
            {
                "page": 1,
                "composed_image_path": str(pdir / "pages" / "page_01.png"),
                "panels": [
                    {
                        "id": "p1_1",
                        "page": 1,
                        "index_in_page": 1,
                        "role": "cover",
                        "rect": [44, 44, 1152, 1666],
                        "image_path": str(pdir / "panels" / "p1_1.png"),
                        "texts": [{"kind": "speech", "speaker": "爱尔莎", "text": "欢迎开始创作漫画。", "pos": [0.8, 0.2]}],
                    }
                ],
            }
        ],
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    out_html = pdir / "export" / f"{pid}_animatic.html"
    export_project_animatic_html(projects_dir, pid, out_html, bgm_preset="sunset_melancholy")
    html_txt = out_html.read_text(encoding="utf-8")
    for tok in banned_tokens:
        assert tok not in html_txt, f"Banned copy '{tok}' leaked into Offline HTML5 player!"

    for mode_val in ("novel2manga", "manga2manga"):
        manifest["mode"] = mode_val
        (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        sp = export_project_share_poster(projects_dir, pid, theme="obsidian")
        for tok in banned_tokens:
            assert tok not in sp["tagline"], f"Banned copy '{tok}' in Share Poster tagline ({mode_val}): {sp['tagline']}"
            assert tok not in sp["edition_badge"], f"Banned copy '{tok}' in Share Poster badge ({mode_val}): {sp['edition_badge']}"

    cb = export_project_collector_bundle(projects_dir, pid)
    for tok in banned_tokens:
        assert tok not in cb["readme_preview"], f"Banned copy '{tok}' in Collector Bundle README!"


def test_milestone8_true_25d_layers_comic_sfx_anti_jitter_mp4_and_html5_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Milestone 8 Phase 2 True 2.5D Dynamic Manga Engine E2E (`#232` / `#246`):
    1. `GET /api/workbench/sfx/catalog` (8 procedural comic SFX cues) + HTTP 206 Range streaming + 404 on invalid.
    2. `GET /api/workbench/projects/{id}/animatic/panel-layers/{panel_id}` produces shared `#246` cached
       `{pid}_{bg,fg,glow}.png` + `{pid}_meta.json` (`0` local GPU VRAM) with true RGBA transparency on `fg_url`
       and instant `<2ms` cache hit on repeat call!
    3. Golden Sparsity `auto_populate_living_panels` (`max_per_page=1`, `target_ratio=0.20`) + all 5 true 2.5D
       spatial archetypes (`parallax_dolly`, `frame_break_pop`, `energy_pulse_mask`, `atmosphere_depth`, `kinetic_impact`).
    4. Real 0-VRAM Sub-Pixel 2.5D MP4 export (`enable_sfx=True`) exercising `frame_break_pop`, `energy_pulse_mask`,
       `atmosphere_depth`, and `kinetic_impact` + beat-locked comic SFX mixing!
    5. Upgraded Offline HTML5 Living Manga Book embeds inline 2.5D `bg`/`fg`/`glow` data-URIs with ZERO `lpBreathe`
       or `margin-left` layout-jitter CSS and ZERO external URLs!
    6. Both new Command Bus tools (`sfx_list_presets`, `animatic_panel_layers`, `95/95` total) pass via `/tools/invoke`!
    """
    from PIL import ImageDraw

    from mangaflow_studio_core import vram_manager as vm_mod

    monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "daemon_m8.json")
    monkeypatch.setattr(vm_mod, "STUDIO_SETTINGS_FILE", tmp_path / "m8_settings.json")
    monkeypatch.setenv("MANGAFLOW_LIVING_LAYERS_FAST_FALLBACK", "1")
    projects_dir = tmp_path / "outputs"

    async def _run() -> None:
        mock = MockComfyServer()
        comfy_url = await mock.start()
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=projects_dir,
            mode="desktop",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        headers = {"Authorization": f"Bearer {info['token']}"}

        try:
            async with aiohttp.ClientSession() as session:
                # 1. Comic SFX Catalog (8 cues) + HTTP 206 Range preview + 404 invalid + Bootstrap (95 tools)
                async with session.get(f"{base}/api/workbench/sfx/catalog") as r:
                    assert r.status == 200
                    sfx_cat = await r.json()
                sfx_ids = [c["id"] for c in sfx_cat["cues"]]
                assert sfx_ids == [
                    "explosion_boom",
                    "punch_impact",
                    "electric_crackle",
                    "whoosh_speed",
                    "mech_click",
                    "rain_patter",
                    "wind_cliff",
                    "dramatic_hit",
                ]
                async with session.get(
                    f"{base}/api/workbench/sfx/preview/explosion_boom",
                    headers={"Range": "bytes=0-511"},
                ) as r_rng:
                    assert r_rng.status == 206
                    assert r_rng.headers.get("Content-Type", "").startswith("audio/mpeg")
                    assert len(await r_rng.read()) == 512
                async with session.get(f"{base}/api/workbench/sfx/preview/unknown_sfx") as r_404:
                    assert r_404.status == 404

                async with session.get(f"{base}/api/workbench/bootstrap") as r:
                    boot = await r.json()
                assert boot["daemon"]["tools_count"] == 110
                assert len(boot["comic_sfx_presets"]) == 8

                # 2. Seed a 2-page project with distinct artwork (warm bright energy + center subject) & SFX bubbles
                pid = "m8_true_25d_demo"
                pdir = projects_dir / pid
                (pdir / "panels").mkdir(parents=True, exist_ok=True)
                (pdir / "pages").mkdir(parents=True, exist_ok=True)

                def _make_hero_panel(path: Path, bg_col: tuple[int, int, int], fg_col: tuple[int, int, int]) -> None:
                    im = Image.new("RGB", (480, 640), bg_col)
                    dr = ImageDraw.Draw(im)
                    # Emissive bright orange-gold energy arc near top-left
                    dr.ellipse([20, 20, 180, 180], fill=(255, 165, 20))
                    # Center character silhouette
                    dr.ellipse([160, 180, 320, 560], fill=fg_col)
                    im.save(path, "PNG")

                _make_hero_panel(pdir / "panels" / "p1_1.png", (36, 46, 82), (220, 195, 175))
                _make_hero_panel(pdir / "panels" / "p1_2.png", (28, 52, 74), (200, 180, 165))
                _make_hero_panel(pdir / "panels" / "p2_1.png", (42, 32, 68), (230, 200, 170))
                _make_hero_panel(pdir / "panels" / "p2_2.png", (24, 38, 62), (210, 188, 172))

                manifest = {
                    "project_id": pid,
                    "title": "真·2.5D 动态漫画验证",
                    "mode": "novel2manga",
                    "language": "zh",
                    "style": {"preset": "full_color_anime", "page_width": 1240, "page_height": 1754, "reading_direction": "rtl"},
                    "pages": [
                        {
                            "page": 1,
                            "panels": [
                                {
                                    "id": "p1_1", "page": 1, "index_in_page": 1, "role": "cover",
                                    "rect": [44, 44, 1152, 800], "image_path": str(pdir / "panels" / "p1_1.png"),
                                    "texts": [
                                        {"kind": "speech", "speaker": "埼玉", "text": "正义执行。", "pos": [0.82, 0.18]},
                                        {"kind": "sfx", "speaker": "", "text": "轰——！！", "pos": [0.22, 0.20]},
                                    ],
                                },
                                {
                                    "id": "p1_2", "page": 1, "index_in_page": 2, "role": "medium",
                                    "rect": [44, 880, 1152, 820], "image_path": str(pdir / "panels" / "p1_2.png"),
                                    "texts": [{"kind": "speech", "speaker": "疫苗人", "text": "雷电降临！", "pos": [0.80, 0.22]}],
                                },
                            ],
                        },
                        {
                            "page": 2,
                            "panels": [
                                {
                                    "id": "p2_1", "page": 2, "index_in_page": 1, "role": "establishing",
                                    "rect": [44, 44, 1152, 800], "image_path": str(pdir / "panels" / "p2_1.png"),
                                    "texts": [{"kind": "narration", "speaker": "旁白", "text": "细雨洒落街头。", "pos": [0.80, 0.20]}],
                                },
                                {
                                    "id": "p2_2", "page": 2, "index_in_page": 2, "role": "impact",
                                    "rect": [44, 880, 1152, 820], "image_path": str(pdir / "panels" / "p2_2.png"),
                                    "texts": [
                                        {"kind": "shout", "speaker": "埼玉", "text": "一击解决！", "pos": [0.78, 0.20]},
                                        {"kind": "sfx", "speaker": "", "text": "咔哒", "pos": [0.22, 0.24]},
                                    ],
                                },
                            ],
                        },
                    ],
                }
                (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
                async with session.post(f"{base}/api/workbench/projects/{pid}/compose", headers=headers) as r:
                    assert r.status == 200

                # 3. 2.5D Panel Layers API (`GET .../panel-layers/p1_1`) + shared `#246` cache hit verification
                async with session.get(f"{base}/api/workbench/projects/{pid}/animatic/panel-layers/p1_1") as r:
                    assert r.status == 200, await r.text()
                    l1 = await r.json()
                assert l1["ok"] is True and l1["zero_vram"] is True and l1["cached"] is False
                assert (pdir / "animatic_cache" / "layers" / "p1_1_bg.png").is_file()
                assert (pdir / "animatic_cache" / "layers" / "p1_1_fg.png").is_file()
                assert (pdir / "animatic_cache" / "layers" / "p1_1_glow.png").is_file()
                assert (pdir / "animatic_cache" / "layers" / "p1_1_meta.json").is_file()

                # Verify `fg_url` serves real RGBA PNG with genuine transparency!
                async with session.get(f"{base}{l1['fg_url']}") as r_fg:
                    assert r_fg.status == 200
                    fg_im = Image.open(io.BytesIO(await r_fg.read()))
                    assert fg_im.mode == "RGBA"
                    amin, amax = fg_im.getchannel("A").getextrema()
                    assert amin < 40 and amax > 200, f"FG alpha not genuinely transparent: {(amin, amax)}"

                # Repeat call MUST be an instant cache hit (`cached: True`)!
                async with session.get(f"{base}/api/workbench/projects/{pid}/animatic/panel-layers/p1_1") as r:
                    l1_hit = await r.json()
                assert l1_hit["cached"] is True

                # 4. Configure distinct 2.5D archetypes on all 4 panels (exercising every single archetype!)
                for panel_id, pg_n, arch, atm in (
                    ("p1_1", 1, "frame_break_pop", "sunset"),
                    ("p1_2", 1, "energy_pulse_mask", "embers"),
                    ("p2_1", 2, "atmosphere_depth", "rain"),
                    ("p2_2", 2, "kinetic_impact", "embers"),
                ):
                    async with session.put(
                        f"{base}/api/workbench/projects/{pid}/animatic/living-panel",
                        headers=headers,
                        json={"panel_id": panel_id, "page": pg_n, "mode": "living_fx", "preset": arch, "atmosphere": atm, "intensity": 0.75},
                    ) as r:
                        assert r.status == 200, await r.text()
                        upd = await r.json()
                    assert upd["panel"]["archetype"] == arch

                # 5. Export real 0-VRAM Sub-Pixel 2.5D MP4 with `enable_sfx=True`!
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/export/animatic-mp4",
                    headers=headers,
                    json={
                        "aspect": "16:9",
                        "resolution": "720p",
                        "fps": 12,
                        "lang": "zh",
                        "page_start": 1,
                        "page_end": 2,
                        "enable_tts": False,
                        "enable_sfx": True,
                        "bgm_preset": "shonen_impact",
                        "render_mode": "living_manga",
                    },
                ) as r:
                    assert r.status == 202, await r.text()
                    j_m8 = await r.json()
                for _ in range(180):
                    await asyncio.sleep(0.35)
                    async with session.get(f"{base}/api/workbench/jobs/{j_m8['job_id']}") as r:
                        j_m8 = await r.json()
                    if j_m8["status"] in ("done", "failed", "cancelled"):
                        break
                assert j_m8["status"] == "done", f"M8 2.5D MP4 failed: {j_m8.get('error')}"
                assert Path(j_m8["mp4_path"]).stat().st_size > 20_000
                assert j_m8["sfx_cues_used"] >= 2
                assert set(j_m8["archetypes_used"].keys()) >= {"frame_break_pop", "energy_pulse_mask", "atmosphere_depth", "kinetic_impact"}

                # 6. Export upgraded Offline HTML5 Living Manga Book -> inline 2.5D layers, ZERO jitter CSS, ZERO external URLs!
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/export",
                    headers=headers,
                    json={"formats": ["animatic_html"], "bgm_preset": "shonen_impact", "recompose": False},
                ) as r:
                    assert r.status == 200, await r.text()
                    exp_h = await r.json()
                html_txt = Path(exp_h["animatic_html_path"]).read_text(encoding="utf-8")
                assert "panel_25d_layers" in html_txt
                assert "frame-break" in html_txt
                assert "lpBreathe" not in html_txt
                assert "margin-left" not in html_txt
                assert "http://" not in html_txt and "https://" not in html_txt

                # 7. Invoke BOTH new Milestone 8 Command Bus tools (`95/95`) via `/api/workbench/tools/invoke`
                for tname, targs in (
                    ("sfx_list_presets", {}),
                    ("animatic_panel_layers", {"project_id": pid, "panel_id": "p1_1"}),
                ):
                    async with session.post(
                        f"{base}/api/workbench/tools/invoke",
                        headers=headers,
                        json={"name": tname, "arguments": targs},
                    ) as r:
                        assert r.status == 200, f"Tool {tname} failed: {await r.text()}"
                        assert (await r.json())["ok"] is True
        finally:
            await asyncio.to_thread(daemon.stop)
            await mock.stop()

    asyncio.run(_run())


def test_milestone9_polygon_koma_lyrical_pacing_anti_guillotine_and_2d_style_lock_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Comprehensive Milestone 9 verification:
    1. True Polygon Diagonal / Irregular Panel Engine (`trapezoid_shock_5p`, `diagonal_action_4p`,
       `wedge_reveal_4p`, `diagonal_slash_3p`, `lyrical_wide_opener_4p`, `full_page_finale_splash_1p`),
       2x anti-aliased polygon clip & white diagonal gutters, polygon-clamped bubbles, custom `polygon_norm`
       editing via PUT /scene, and polygon-clipped 2.5D HTML5/MP4 layers.
    2. Lyrical Pacing & Ma (留白) Director (`pacing_mode='lyrical'`): wordless wide opener P1, silent Ma
       breathers (<=75% texted panels), Rule of Contrast (no 2 consecutive diagonal pages), and dedicated
       full-page emotional finale splash.
    3. 2.5D Layer Orphan Connected-Component Pruning (`p5_5` floating scalp drop + `parallax_safe=False`),
       stronger `dilate_px=14` BG hole-fill, and Anti-Guillotine Frame-Break Guard (`p23_4` `top_edge_crop_ratio > 0.08`
       -> `frame_break_safe=False`, `frame_break_blocked_reason='subject_cropped_at_top_edge'`).
    4. Hard 2D Anime Style-Lock & Skin-Tone Consistency Analyzer (`measure_style_and_skin_consistency` catching
       `skin_tone_drift` & `style_realism_drift` + MOSS Anti-Realism Negative Shield).
    """
    import numpy as np
    from PIL import ImageDraw

    from mangaflow_studio_core.lettering_export import (
        is_non_rectangular_polygon,
        point_in_polygon,
    )
    from mangaflow_studio_core.living_layers import (
        analyze_fg_layer_safety,
        prune_orphan_fg_islands,
    )
    from mangaflow_studio_core.offline_planner import DIAGONAL_TEMPLATE_IDS
    from mangaflow_studio_core.visual_qa_agent import measure_style_and_skin_consistency

    monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "daemon_m9.json")
    monkeypatch.setenv("MANGAFLOW_LIVING_LAYERS_FAST_FALLBACK", "1")
    projects_dir = tmp_path / "outputs"

    # === Part A: Unit-verify 2.5D Orphan-Island Pruning & Anti-Guillotine / Partial-Split Guards ===
    # A1. `p5_5` smoking gun: 12% main subject on left + tiny floating 3.2% wig-cap island in upper-right
    alpha_p5 = np.zeros((200, 200), dtype=np.uint8)
    alpha_p5[70:190, 20:60] = 255   # 12% main subject anchored near bottom
    alpha_p5[20:52, 130:170] = 255  # 3.2% detached floating scalp island (bottom_y = 52/200 = 0.26 < 0.85)
    pruned_p5, dropped_cnt = prune_orphan_fg_islands(alpha_p5)
    assert dropped_cnt == 1, f"Expected orphan scalp island dropped, got {dropped_cnt}"
    assert int(pruned_p5[25:48, 135:165].max()) < 20, "Floating orphan scalp pixels were not removed!"
    assert int(pruned_p5[90:170, 25:55].mean()) > 230, "Main foreground subject was unexpectedly erased!"
    safety_p5 = analyze_fg_layer_safety(pruned_p5)
    assert safety_p5["parallax_safe"] is False
    assert safety_p5["parallax_blocked_reason"] == "partial_subject_split"

    # A2. `p23_4` top-edge guillotine-cut head -> MUST block upward frame_break_pop!
    alpha_cropped = np.zeros((200, 200), dtype=np.uint8)
    alpha_cropped[0:195, 55:145] = 255  # touches y=0 across 45% width -> top_edge_crop_ratio = 0.45 >> 0.08
    safety_crop = analyze_fg_layer_safety(alpha_cropped)
    assert safety_crop["top_edge_crop_ratio"] >= 0.40
    assert safety_crop["frame_break_safe"] is False
    assert safety_crop["frame_break_blocked_reason"] == "subject_cropped_at_top_edge"

    # A3. Clean uncropped Origin v7 portrait (15% clean top headroom, grounded bottom, ~35% coverage) -> SAFE!
    alpha_clean = np.zeros((200, 200), dtype=np.uint8)
    alpha_clean[32:200, 58:142] = 255
    safety_clean = analyze_fg_layer_safety(alpha_clean)
    assert safety_clean["top_edge_crop_ratio"] == 0.0
    assert safety_clean["frame_break_safe"] is True
    assert safety_clean["frame_break_blocked_reason"] == ""
    assert safety_clean["recommended_pop_dir"] == "top"
    assert safety_clean["parallax_safe"] is True

    # === Part B: Unit-verify Hard 2D Anime Style-Lock & Skin-Tone Consistency Analyzer ===
    ref_fair = Image.new("RGB", (240, 240), (248, 224, 206))      # Fair-light warm 2D cel anime skin
    pnl_good = Image.new("RGB", (240, 240), (246, 222, 204))      # Matching fair flat 2D cel skin
    pnl_dark = Image.new("RGB", (240, 240), (156, 114, 86))       # Severe darkened bronze-tan skin drift (like p13_1)
    # Semi-realistic high micro-gradient noisy skin shading (like p13_4 Western cross-hatching / pores)
    rng = np.random.default_rng(42)
    yy_s, xx_s = np.mgrid[0:240, 0:240]
    hatch = ((np.sin(xx_s * 1.1 + yy_s * 0.7) * 14.0) + rng.normal(0, 6.0, size=(240, 240))).astype(np.float32)
    semi_arr = np.clip(
        np.stack([242.0 + hatch, 216.0 + hatch * 0.9, 198.0 + hatch * 0.8], axis=-1),
        0,
        255,
    ).astype(np.uint8)
    pnl_semi = Image.fromarray(semi_arr, mode="RGB")

    met_good = measure_style_and_skin_consistency(pnl_good, ref_fair)
    assert met_good["valid"] is True
    assert met_good["has_skin_tone_drift"] is False
    assert met_good["has_style_realism_drift"] is False
    assert met_good["cel_flatness_score"] >= 90.0

    met_dark = measure_style_and_skin_consistency(pnl_dark, ref_fair)
    assert met_dark["has_skin_tone_drift"] is True, met_dark
    assert met_dark["skin_delta_e"] >= 15.0

    met_semi = measure_style_and_skin_consistency(pnl_semi, ref_fair)
    assert met_semi["has_style_realism_drift"] is True, met_semi
    assert met_semi["cel_flatness_score"] < 70.0

    async def _run() -> None:
        mock = MockComfyServer()
        comfy_url = await mock.start()
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=projects_dir,
            mode="desktop",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        headers = {"Authorization": f"Bearer {info['token']}"}
        try:
            async with aiohttp.ClientSession() as session:
                # 1. Verify /bootstrap exposes all 6 new Pro Koma-wari / Lyrical templates with `polygon_norm`!
                async with session.get(f"{base}/api/workbench/bootstrap") as r:
                    assert r.status == 200
                    boot = await r.json()
                assert boot["daemon"]["tools_count"] == 110
                tpl_by_id = {t["id"]: t for t in boot["page_templates"]}
                for req_tid in (
                    "trapezoid_shock_5p",
                    "diagonal_action_4p",
                    "wedge_reveal_4p",
                    "diagonal_slash_3p",
                    "lyrical_wide_opener_4p",
                    "full_page_finale_splash_1p",
                ):
                    assert req_tid in tpl_by_id, f"Missing Milestone 9 template {req_tid}"
                    assert tpl_by_id[req_tid]["slots"], f"Empty slots on {req_tid}"
                    assert "polygon_norm" in tpl_by_id[req_tid]["slots"][0]
                assert tpl_by_id["trapezoid_shock_5p"]["has_diagonal"] is True
                assert tpl_by_id["trapezoid_shock_5p"]["slots"][4]["is_polygon"] is True

                # 2. Create project & plan 6 pages in `pacing_mode="lyrical"` with a shock turn!
                pid = "m9_koma_lyrical_demo"
                story_lyrical = (
                    "黄昏的废墟高崖上，海风吹过金色云海，小王与爱尔莎静静站在崖边远望城市天际线。\n"
                    "爱尔莎轻声说道：「求求你不要扔掉我……让我做什么都行。」小王低头沉默不语。\n"
                    "第二幕清晨空轨列车穿过薄雾，车厢玻璃映出两人并肩的微弱倒影，一切平静而温暖。\n"
                    "突然！水杯猛然打翻，两百毫升开水泼在旧主板上，电火花轰然短路炸裂，爱尔莎惊呼倒地！\n"
                    "雨夜的地下机修铺灯光昏黄，帕克摇着头沉默看着烧毁的芯片，小王紧握着爱尔莎微凉的手。\n"
                    "五十年后的夕阳海崖婚礼上，白纱随风轻扬，她的爱，已经烧录进了电路板。"
                )
                async with session.post(
                    f"{base}/api/workbench/projects",
                    headers=headers,
                    json={"project_id": pid, "title": "电路的爱 M9 测试", "source_story": story_lyrical},
                ) as r:
                    assert r.status == 201

                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/pipeline/storyboard/plan",
                    headers=headers,
                    json={"pages": 6, "planner_mode": "offline", "pacing_mode": "lyrical"},
                ) as r:
                    assert r.status == 200, await r.text()

                pdir = projects_dir / pid
                manifest = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
                assert manifest["metadata"].get("pacing_mode") == "lyrical"
                pages_m = manifest["pages"]
                assert len(pages_m) == 6
                # Lyrical Rule 1: Page 1 uses lyrical_wide_opener_4p and P1 is strictly wordless (`texts == []`)!
                assert pages_m[0]["template_id"] == "lyrical_wide_opener_4p"
                assert pages_m[0]["panels"][0]["texts"] == [], f"Expected wordless opener P1: {pages_m[0]['panels'][0]}"
                assert "WORDLESS DISTANT ESTABLISHING OPENER" in pages_m[0]["panels"][0]["prompt_natural"]
                # Lyrical Rule 4: Final page uses full_page_finale_splash_1p with 1 panel & 0 speech bubbles!
                assert pages_m[-1]["template_id"] == "full_page_finale_splash_1p"
                assert len(pages_m[-1]["panels"]) == 1
                finale_texts = pages_m[-1]["panels"][0]["texts"]
                assert all(t["kind"] != "speech" for t in finale_texts)
                if finale_texts:
                    assert finale_texts[0]["pos"][1] >= 0.80
                # Rule of Contrast: NEVER repeat diagonal templates on 2 consecutive pages!
                for idx_p in range(1, len(pages_m)):
                    assert not (
                        pages_m[idx_p - 1]["template_id"] in DIAGONAL_TEMPLATE_IDS
                        and pages_m[idx_p]["template_id"] in DIAGONAL_TEMPLATE_IDS
                    ), f"Two consecutive diagonal pages detected: {pages_m[idx_p-1]['template_id']} -> {pages_m[idx_p]['template_id']}"
                # Silent Ma breathers keep texted panel ratio <= 75%!
                all_pnls = [p for pg in pages_m for p in pg["panels"]]
                texted_ratio = sum(1 for p in all_pnls if p.get("texts")) / float(len(all_pnls))
                assert texted_ratio <= 0.78, f"Expected lyrical Ma breathing room, got texted_ratio={texted_ratio:.2f}"

                # 3. Apply `trapezoid_shock_5p` onto Page 2, paint bright saturated panels, compose & verify white diagonal gutter!
                (pdir / "panels").mkdir(parents=True, exist_ok=True)
                for pg in manifest["pages"]:
                    for pnl in pg["panels"]:
                        img_p = pdir / "panels" / f"{pnl['id']}.png"
                        im_art = Image.new("RGB", (600, 480), (24, 48, 120))
                        dr = ImageDraw.Draw(im_art)
                        dr.ellipse([180, 90, 420, 470], fill=(240, 210, 190))
                        im_art.save(img_p, "PNG")
                        pnl["image_path"] = str(img_p)
                        pnl["status"] = "generated"
                # Also pre-paint p2_4 & p2_5 so all 5 slots of trapezoid_shock_5p render saturated art flanking the diagonal gutter!
                for extra_pid in ("p2_4", "p2_5"):
                    ep = pdir / "panels" / f"{extra_pid}.png"
                    if not ep.is_file():
                        im_art = Image.new("RGB", (600, 480), (24, 48, 120))
                        dr = ImageDraw.Draw(im_art)
                        dr.ellipse([180, 90, 420, 470], fill=(240, 210, 190))
                        im_art.save(ep, "PNG")
                (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/pages/2/layout-template",
                    headers=headers,
                    json={"template_id": "trapezoid_shock_5p", "recompose": True},
                ) as r:
                    assert r.status == 200, await r.text()
                    lay_res = await r.json()
                assert lay_res["template_id"] == "trapezoid_shock_5p"
                p2_panels = lay_res["scene"]["panels"]
                assert len(p2_panels) == 5
                # P5 is the sharp shock trapezoid wedge (`[0.035, 0.620], [0.258, 0.620], [0.678, 0.975], [0.035, 0.975]`)!
                p2_5 = p2_panels[4]
                assert is_non_rectangular_polygon(p2_5["polygon"], p2_5["rect"]) is True
                assert len(p2_5["polygon_norm"]) == 4

                # Verify diagonal gutter on composed `page_02.png` stays crisp white right between P4 & P5!
                # Midpoint of the diagonal gutter separating P4 (top-left x=0.284, bot-left x=0.704) & P5 (top-right x=0.258, bot-right x=0.678):
                # At y_norm=0.7975 -> x_gutter_mid = 0.481 (strictly white gutter (255,255,255), NOT blue panel art!)
                with Image.open(pdir / "pages" / "page_02.png") as pg2_im:
                    gx = int(round(0.481 * pg2_im.width))
                    gy = int(round(0.7975 * pg2_im.height))
                    gutter_px = pg2_im.convert("RGB").getpixel((gx, gy))
                assert min(gutter_px) >= 245, f"Expected crisp white diagonal gutter at ({gx},{gy}), got {gutter_px}"

                # Add a bubble pinned into the pinched upper-right exterior corner of P5's bounding box -> must clamp INSIDE P5 polygon!
                async with session.post(
                    f"{base}/api/workbench/tools/invoke",
                    headers=headers,
                    json={
                        "name": "bubble_add",
                        "arguments": {
                            "project_id": pid,
                            "page": 2,
                            "panel_id": "p2_5",
                            "text": "糟了！短路了！",
                            "kind": "shout",
                            "pos_x": 0.92,
                            "pos_y": 0.08,
                        },
                    },
                ) as r:
                    assert r.status == 200, await r.text()
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/pages/2/smart-bubbles",
                    headers=headers,
                    json={"recompose": True},
                ) as r:
                    assert r.status == 200, await r.text()
                    sb_res = await r.json()
                p2_5_poly = [(float(pt[0]), float(pt[1])) for pt in p2_5["polygon"]]
                p2_5_bubs = [b for b in sb_res["scene"]["bubbles"] if b["panel_id"] == "p2_5"]
                assert p2_5_bubs
                for b_chk in p2_5_bubs:
                    assert point_in_polygon(float(b_chk["x"]), float(b_chk["y"]), p2_5_poly), (
                        f"Bubble center ({b_chk['x']}, {b_chk['y']}) escaped diagonal polygon {p2_5_poly}!"
                    )

                # 4. Verify custom `polygon_norm` edit via PUT /pages/2/scene persists cleanly to scene & manifest!
                custom_poly_norm = [[0.04, 0.63], [0.28, 0.63], [0.66, 0.97], [0.04, 0.97]]
                async with session.put(
                    f"{base}/api/workbench/projects/{pid}/pages/2/scene",
                    headers=headers,
                    json={"panels": [{"id": "p2_5", "polygon_norm": custom_poly_norm}]},
                ) as r:
                    assert r.status == 200, await r.text()
                m_after = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
                assert m_after["pages"][1]["panels"][4]["polygon_norm"] == custom_poly_norm

                # 5. Verify GET /animatic/panel-layers/{panel_id} returns all Milestone 9 safety guard fields!
                async with session.get(f"{base}/api/workbench/projects/{pid}/animatic/panel-layers/p2_5") as r:
                    assert r.status == 200, await r.text()
                    l_m9 = await r.json()
                for k_req in (
                    "top_edge_crop_ratio",
                    "side_edge_crop_ratio",
                    "frame_break_safe",
                    "frame_break_blocked_reason",
                    "recommended_pop_dir",
                    "parallax_safe",
                    "parallax_blocked_reason",
                ):
                    assert k_req in l_m9, f"Missing safety field {k_req} in panel-layers response: {l_m9}"

                # 6. Verify /animatic/living-panels returns `polygon_norm` and HTML5 export embeds `clipPath` support!
                async with session.get(f"{base}/api/workbench/projects/{pid}/animatic/living-panels") as r:
                    assert r.status == 200
                    lp_m9 = await r.json()
                assert lp_m9["panels"]["p2_5"]["polygon_norm"] == custom_poly_norm

                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/export",
                    headers=headers,
                    json={"formats": ["animatic_html"], "recompose": False},
                ) as r:
                    assert r.status == 200, await r.text()
                    exp_h9 = await r.json()
                h9_txt = Path(exp_h9["animatic_html_path"]).read_text(encoding="utf-8")
                assert "polygon_norm" in h9_txt and "clipPath" in h9_txt
                assert "http://" not in h9_txt and "https://" not in h9_txt
        finally:
            await asyncio.to_thread(daemon.stop)
            await mock.stop()

    asyncio.run(_run())


def test_milestone10_style_lock_v2_4ref_moss_birefnet_guard_qa_and_harmonizer_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Comprehensive Milestone 10 (`Style Lock v2`) end-to-end verification (`#305`):
    1. 4-ref resolution-weighted MOSS workflow JSON (`FluxKontextImageScale` ~1MP for CharRefs,
       `ImageScale` 512px for Master Style Anchor, `ImageScale` 384px for Scene Chain),
       identical `images.image_0..3` on BOTH Positive (`wf["4"]`) AND Negative (`wf["5"]`),
       and Master Style Anchor stays ACTIVE even when character refs are present.
    2. UNION negative-prompt preservation + Male Anti-Feminization Shield + Solid Anti-Ghosting Shield
       across `inpaint` & `t2i`, `>=960px` MOSS crop-only inpaint floor, & `versions.json` MOSS metadata.
    3. BiRefNet Opaque-Core Hardening (`harden_birefnet_fg_alpha`: interior white-dress holes locked to 255,
       outer feather <= 3px) + backlit `mid_alpha_ratio > 0.28` auto-skip (`birefnet_low_confidence_backlit_subject`).
    4. Multi-character Visual QA (`break` bug fixed -> 2nd character skin-tone drift caught!) +
       `gender_presentation_drift` + `foreground_translucency_bleed` + repair UNION negative preservation.
    5. REST + Command Bus (`99` tools) E2E for `GET/POST /style-lock` (incl. `auto_pick_anchor`),
       `POST /style-coherence-audit` (detecting airbrushed outlier, translucent bleed, stripped neg, ref mismatch),
       and `POST /harmonize-scene-tone` (dark ink `L*<28` pixels strictly 0.00 RGB delta, midtones shift cleanly,
       and `revert: true` restores byte-identical original pixels!).
    """
    import numpy as np
    from PIL import ImageDraw

    from mangaflow_studio_core.panel_ops import (
        _build_comfyui_workflow,
        execute_panel_operation,
        run_comfyui_bg_dedetail,
    )
    from mangaflow_studio_core.style_lock import (
        apply_unified_consistency_guards,
        compute_coherence_score,
        harden_birefnet_fg_alpha,
        is_anchor_cast_compatible,
        is_portrait_ref_style_compatible,
        measure_foreground_translucency_bleed,
        rgb_u8_to_lab,
        select_cast_compatible_style_anchor,
    )

    # Verify Cast-Subset Anchor Safety Gate (`#324` — prevents CharRef v2 leaking extra characters!)
    assert is_anchor_cast_compatible([], ["xiaowang"]) is True
    assert is_anchor_cast_compatible([], ["parker"]) is True
    assert is_anchor_cast_compatible(["elsa", "xiaowang"], ["elsa", "xiaowang"]) is True
    assert is_anchor_cast_compatible(["xiaowang"], ["elsa", "xiaowang"]) is True
    assert is_anchor_cast_compatible(["elsa", "xiaowang"], ["xiaowang"]) is False
    assert is_anchor_cast_compatible(["elsa", "xiaowang"], ["parker"]) is False

    # Verify scale-invariant coherence_score on a 102-panel volume (QA Round 17 P1 regression guard!)
    sc_102_before = compute_coherence_score(
        mean_drift_sigma=0.96, p0_count=12, p1_count=69, panel_count=102, max_intra_page_jump=2.6
    )
    sc_102_after = compute_coherence_score(
        mean_drift_sigma=0.55, p0_count=0, p1_count=15, panel_count=102, max_intra_page_jump=1.6
    )
    assert 48.0 <= sc_102_before <= 68.0, f"102-panel pre-repair book must not floor at 15.0! got {sc_102_before}"
    assert sc_102_after >= 85.0 and sc_102_after > sc_102_before + 25.0, (sc_102_before, sc_102_after)
    from mangaflow_studio_core.visual_qa_agent import inspect_panel_visual_consistency

    monkeypatch.setattr(event_bus, "DAEMON_FILE", tmp_path / "daemon_m10.json")
    projects_dir = tmp_path / "outputs"

    # === Part A: Unit-verify 4-ref resolution-weighted MOSS workflow JSON (Positive + Negative identical refs) ===
    wf4 = _build_comfyui_workflow(
        prompt="Modern 2D cel anime manga scene.",
        negative="realistic, photo, 3d render",
        width=1152,
        height=896,
        seed=10101,
        steps=28,
        cfg=3.0,
        sampler_name="euler",
        scheduler="simple",
        model_name="moss_image_sft_int8_convrot.safetensors",
        architecture="moss_image",
        clip_name="qwen3.5_9b_int8_convrot.safetensors",
        vae_name="flux2-vae.safetensors",
        moss_edit_backend="native",
        moss_image_strength=0.95,
        uploaded_moss_refs=[
            ("ref_elsa.png", "爱尔莎", "character", 0),
            ("ref_xiaowang.png", "小王", "character", 0),
            ("p1_1_anchor.png", "MasterStyleAnchor", "style", 512),
            ("p2_1_chain.png", "PreviousScenePanel", "scene_chain", 384),
        ],
        available_nodes={"TextEncodeMOSSImageEdit", "FluxKontextImageScale"},
    )
    assert wf4["4"]["class_type"] == "TextEncodeMOSSImageEdit"
    assert wf4["5"]["class_type"] == "TextEncodeMOSSImageEdit"
    for idx_r in range(4):
        k_img = f"images.image_{idx_r}"
        assert k_img in wf4["4"]["inputs"], f"Missing {k_img} in Positive MOSS encoder"
        assert k_img in wf4["5"]["inputs"], f"Missing {k_img} in Negative MOSS encoder"
        assert wf4["4"]["inputs"][k_img] == wf4["5"]["inputs"][k_img], (
            f"Positive & Negative MOSS ref mismatch on {k_img}!"
        )
    # CharRefs 0 & 1 use FluxKontextImageScale (~1MP); Style Anchor 2 uses ImageScale 512px; Scene Chain 3 uses ImageScale 384px!
    assert wf4[wf4["4"]["inputs"]["images.image_0"][0]]["class_type"] == "FluxKontextImageScale"
    assert wf4[wf4["4"]["inputs"]["images.image_1"][0]]["class_type"] == "FluxKontextImageScale"
    style_scale_node = wf4[wf4["4"]["inputs"]["images.image_2"][0]]
    chain_scale_node = wf4[wf4["4"]["inputs"]["images.image_3"][0]]
    assert style_scale_node["class_type"] == "ImageScale"
    assert style_scale_node["inputs"]["width"] == 512 and style_scale_node["inputs"]["height"] == 512
    assert chain_scale_node["class_type"] == "ImageScale"
    assert chain_scale_node["inputs"]["width"] == 384 and chain_scale_node["inputs"]["height"] == 384

    # === Part B: Unit-verify Unified Consistency Guards (Male Gender Shield + Solid Anti-Ghosting + UNION Neg) ===
    pos_out, neg_out, g_meta = apply_unified_consistency_guards(
        "Close-up of Xiao Wang with delicate pointed chin and soft pale glowing translucent body",
        "square jaw, blocky chin, bad hands",
        characters=[{"id": "xiaowang", "name": "小王", "gender_tag": "1boy", "role_summary": "成年男性男主"}],
        mode="inpaint",
    )
    assert "delicate pointed chin" not in pos_out.lower()
    assert "translucent" not in pos_out.lower()
    assert "crisp masculine japanese anime facial structure" in pos_out.lower()
    assert "square jaw" not in neg_out.lower() and "blocky chin" not in neg_out.lower()
    assert "bad hands" in neg_out.lower()
    assert "feminine face" in neg_out.lower()
    assert "semi-transparent" in neg_out.lower()
    assert "otome airbrush" in neg_out.lower()
    assert set(g_meta["guards_applied"]) == {
        "immutable_2d_style_shield",
        "male_gender_shield",
        "solid_anti_ghosting_shield",
    }

    # === Part C: Unit-verify BiRefNet Opaque-Core Hardening & Backlit Low-Confidence Auto-Skip ===
    # C1. White dress silhouette with an interior backlit alpha hole (alpha=40 inside torso) -> MUST lock to 255!
    raw_alpha_hole = np.zeros((200, 200), dtype=np.uint8)
    raw_alpha_hole[30:180, 50:150] = 240
    raw_alpha_hole[80:120, 80:120] = 40  # interior white-dress hole!
    fg_hard, bg_hard, diag_hole = harden_birefnet_fg_alpha(Image.fromarray(raw_alpha_hole, mode="L"), feather_px=3.0)
    fg_h_arr = np.asarray(fg_hard, dtype=np.uint8)
    assert diag_hole["confidence_collapsed"] is False
    assert int(fg_h_arr[90:110, 90:110].min()) == 255, "Interior white-dress alpha hole was NOT locked to 255!"
    assert int(fg_h_arr[10, 10]) == 0

    # C2. Backlit spotlight collapse (>35% pixels in uncertain 20..220 mid-alpha band) -> confidence_collapsed=True!
    raw_alpha_collapsed = np.full((200, 200), 120, dtype=np.uint8)
    raw_alpha_collapsed[0:40, :] = 0
    _fg_c, _bg_c, diag_col = harden_birefnet_fg_alpha(Image.fromarray(raw_alpha_collapsed, mode="L"))
    assert diag_col["mid_alpha_ratio"] > 0.28
    assert diag_col["confidence_collapsed"] is True

    # === Part D: Unit-verify Multi-Character Visual QA (`break` bug fixed!) + New Defect Detectors ===
    qa_dir = projects_dir / "m10_multichar_qa"
    (qa_dir / "panels").mkdir(parents=True)
    (qa_dir / "references").mkdir(parents=True)

    # Char 1 (Elsa): clean fair skin match; Char 2 (Xiao Wang): severely darkened bronze-tan skin drift!
    ref_fair = Image.new("RGB", (240, 240), (246, 224, 206))
    ref_fair.save(qa_dir / "references" / "ref_elsa.png", "PNG")
    ref_fair.save(qa_dir / "references" / "ref_xiaowang.png", "PNG")

    # Left half = Elsa clean fair skin; Right half = Xiao Wang severely darkened skin (delta_e >> 15)
    im_multi = Image.new("RGB", (480, 320), (246, 224, 206))
    ImageDraw.Draw(im_multi).rectangle((240, 0, 480, 320), fill=(154, 110, 82))
    im_multi.save(qa_dir / "panels" / "p1_1.png", "PNG")

    # Panel 2: Backlit ghosted translucent white silhouette (L* > 86, warm golden haze, zero dark ink)
    im_ghost = Image.new("RGB", (480, 320), (248, 242, 212))
    im_ghost.save(qa_dir / "panels" / "p1_2.png", "PNG")
    trans_ghost = measure_foreground_translucency_bleed(im_ghost)
    assert trans_ghost["has_translucency_bleed"] is True, trans_ghost

    (qa_dir / "manifest.json").write_text(
        json.dumps(
            {
                "project_id": "m10_multichar_qa",
                "title": "M10 QA Multi-Char",
                "characters": [
                    {"id": "elsa", "name": "爱尔莎", "gender_tag": "1girl", "reference_sheet_path": str(qa_dir / "references" / "ref_elsa.png")},
                    {"id": "xiaowang", "name": "小王", "gender_tag": "1boy", "reference_sheet_path": str(qa_dir / "references" / "ref_xiaowang.png")},
                ],
                "locations": [],
                "pages": [
                    {
                        "page": 1,
                        "panels": [
                            {
                                "id": "p1_1",
                                "page": 1,
                                "index_in_page": 1,
                                "role": "medium",
                                "rect": [44, 44, 560, 400],
                                "gen_size": [480, 320],
                                "character_ids": ["elsa", "xiaowang"],
                                "image_path": str(qa_dir / "panels" / "p1_1.png"),
                                "prompt_natural": "Two characters side by side.",
                            },
                            {
                                "id": "p1_2",
                                "page": 1,
                                "index_in_page": 2,
                                "role": "medium",
                                "rect": [620, 44, 560, 400],
                                "gen_size": [480, 320],
                                "character_ids": ["elsa"],
                                "image_path": str(qa_dir / "panels" / "p1_2.png"),
                                "prompt_natural": "Elsa standing backlit on stage.",
                            },
                        ],
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (qa_dir / "workbench_meta.json").write_text(json.dumps({"defaults": {}, "panels": {}}), encoding="utf-8")

    # === Part E: Full Live HTTP + Command Bus (`99` tools) + Backlit BiRefNet Auto-Skip + CIELAB Ink-Protected Harmonizer ===
    def _make_cel_panel(base_rgb: tuple[int, int, int], w: int = 320, h: int = 240) -> Image.Image:
        """Create a crisp 2D flat-cel panel with pure-black G-pen ink lines (L*<15) & pure-white highlights (L*>98)."""
        im = Image.new("RGB", (w, h), base_rgb)
        dr = ImageDraw.Draw(im)
        # Clean flat color zones
        dr.rectangle((30, 30, 150, 210), fill=(min(255, base_rgb[0] + 22), min(255, base_rgb[1] + 15), base_rgb[2]))
        dr.ellipse((170, 50, 280, 190), fill=(242, 220, 202))
        # Pure black G-pen ink borders (L* = 0 < 28)
        dr.rectangle((30, 30, 150, 210), outline=(8, 8, 10), width=4)
        dr.ellipse((170, 50, 280, 190), outline=(10, 10, 12), width=4)
        # Pure white specular highlight (L* = 100 > 95)
        dr.rectangle((195, 75, 225, 105), fill=(254, 254, 255))
        return im

    def _make_airbrush_panel(w: int = 320, h: int = 240) -> Image.Image:
        """Create a smooth semi-realistic airbrushed gradient image (`airbrush` high ~3 Lab/px, `flat_cel` low)."""
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.clip(135 + 65 * np.sin(xx * 0.14) + 50 * np.cos(yy * 0.12), 0, 255)
        g = np.clip(125 + 60 * np.sin(xx * 0.14 + 0.3) + 45 * np.cos(yy * 0.12), 0, 255)
        b = np.clip(150 + 55 * np.sin(xx * 0.14 + 0.6) + 40 * np.cos(yy * 0.12), 0, 255)
        return Image.fromarray(np.stack([r, g, b], axis=-1).astype(np.uint8), mode="RGB")

    # Verify portrait style-compatibility detector rejects airbrushed otome portrait vs crisp cel turnaround!
    cel_ref_p = qa_dir / "references" / "ref_turnaround_cel.png"
    air_ref_p = qa_dir / "references" / "ref_portrait_airbrush.png"
    _make_cel_panel((150, 165, 195), 256, 256).save(cel_ref_p, "PNG")
    _make_airbrush_panel(256, 256).save(air_ref_p, "PNG")
    assert is_portrait_ref_style_compatible(air_ref_p, cel_ref_p) is False
    assert is_portrait_ref_style_compatible(cel_ref_p, cel_ref_p) is True

    async def _run() -> None:
        class _M10MockComfy(MockComfyServer):
            async def _object_info(self, req: web.Request) -> web.Response:
                node = req.match_info["node"]
                if node in ("TextEncodeMOSSImageEdit", "FluxKontextImageScale", "BiRefNetUltraV2"):
                    return web.json_response({node: {"input": {"required": {}}}})
                return await super()._object_info(req)

            async def _view(self, req: web.Request) -> web.Response:
                # For BiRefNet mask extraction prompts, return a backlit subject mask (small bright core + huge uncertain alpha=120 halo)!
                latest_wf = list(self.prompts.values())[-1] if self.prompts else {}
                is_birefnet_wf = any(
                    any(k in str((n or {}).get("class_type") or "").lower() for k in ("birefnet", "rmbg", "masktoimage"))
                    for n in latest_wf.values()
                )
                if is_birefnet_wf:
                    m_img = Image.new("RGB", (256, 256), (0, 0, 0))
                    mdr = ImageDraw.Draw(m_img)
                    mdr.rectangle((20, 20, 236, 236), fill=(120, 120, 120))  # 71% uncertain mid-alpha halo!
                    mdr.rectangle((100, 100, 156, 156), fill=(250, 250, 250))  # ~5% bright core so fg_ratio > 0.004
                    buf = io.BytesIO()
                    m_img.save(buf, format="PNG")
                    return web.Response(body=buf.getvalue(), content_type="image/png")
                return await super()._view(req)

        mock = _M10MockComfy(fill_color=(120, 120, 120))
        comfy_url = await mock.start()
        daemon = EmbeddedDaemonServer(
            host="127.0.0.1",
            port=0,
            comfy_url=comfy_url,
            projects_dir=projects_dir,
            mode="desktop",
            register_discovery=False,
        )
        info = daemon.start()
        base = info["url"]
        headers = {"Authorization": f"Bearer {info['token']}"}
        try:
            async with aiohttp.ClientSession() as session:
                # D1. Multi-character Visual QA catches 2nd character `xiaowang` skin-tone drift (was hidden by `break` bug!)
                qa_m = await inspect_panel_visual_consistency(
                    session=session,
                    projects_dir=projects_dir,
                    project_id="m10_multichar_qa",
                    panel_id="p1_1",
                    character_regions={"elsa": [0.02, 0.05, 0.48, 0.95], "xiaowang": [0.52, 0.05, 0.98, 0.95]},
                )
                assert any(
                    d["defect_type"] == "skin_tone_drift" and d["char_id"] == "xiaowang"
                    for d in qa_m["defects"]
                ), f"Expected 2nd character xiaowang skin_tone_drift, got: {qa_m['defects']}"

                # D2. Translucency bleed Visual QA flags ghosted backlit white panel p1_2!
                qa_g = await inspect_panel_visual_consistency(
                    session=session,
                    projects_dir=projects_dir,
                    project_id="m10_multichar_qa",
                    panel_id="p1_2",
                )
                assert any(d["defect_type"] == "foreground_translucency_bleed" for d in qa_g["defects"]), qa_g["defects"]

                # C3. Live `run_comfyui_bg_dedetail` auto-skips on backlit collapsed BiRefNet mask!
                src_bytes_buf = io.BytesIO()
                _make_cel_panel((120, 140, 175)).save(src_bytes_buf, format="PNG")
                orig_src_bytes = src_bytes_buf.getvalue()
                out_bd_bytes, bd_meta = await run_comfyui_bg_dedetail(
                    session,
                    comfy_url,
                    orig_src_bytes,
                    {"architecture": "moss_image", "bg_dedetail_enabled": True},
                )
                assert bd_meta["skipped"] is True
                assert bd_meta["skip_reason"] == "birefnet_low_confidence_backlit_subject"
                assert out_bd_bytes == orig_src_bytes

                # E1. Create Style Lock v2 demo project with mixed panels (cool cel, warm cel, airbrushed outlier, ghosted bleed)
                pid = "m10_style_lock_demo"
                pdir = projects_dir / pid
                (pdir / "panels").mkdir(parents=True)
                (pdir / "references").mkdir(parents=True)
                _make_cel_panel((140, 155, 185), 256, 256).save(pdir / "references" / "ref_xiaowang.png", "PNG")
                _make_airbrush_panel(256, 256).save(pdir / "references" / "ref_xiaowang_portrait.png", "PNG")
                _make_cel_panel((125, 145, 185)).save(pdir / "panels" / "p1_1.png", "PNG")  # crisp cel cool
                _make_cel_panel((195, 150, 118)).save(pdir / "panels" / "p1_2.png", "PNG")  # crisp cel warm (harmonizer target!)
                _make_airbrush_panel().save(pdir / "panels" / "p1_3.png", "PNG")            # airbrush outlier!
                Image.new("RGB", (320, 240), (248, 242, 212)).save(pdir / "panels" / "p1_4.png", "PNG")  # backlit bleed!

                m10_manifest = {
                    "project_id": pid,
                    "title": "Style Lock v2 Demo",
                    "style": {"page_width": 1240, "page_height": 1754, "margin": 44, "tier_gutter": 24, "col_gutter": 16, "reading_direction": "rtl", "color_mode": "full_color"},
                    "characters": [
                        {
                            "id": "xiaowang",
                            "name": "小王",
                            "gender_tag": "1boy",
                            "reference_sheet_path": str(pdir / "references" / "ref_xiaowang.png"),
                            "state_reference_paths": {"portrait": str(pdir / "references" / "ref_xiaowang_portrait.png")},
                        }
                    ],
                    "locations": [{"id": "loc_apt", "name": "公寓"}],
                    "pages": [
                        {
                            "page": 1,
                            "panels": [
                                {"id": "p1_1", "page": 1, "index_in_page": 1, "role": "medium", "location_id": "loc_apt", "character_ids": ["xiaowang"], "rect": [44, 44, 560, 420], "gen_size": [320, 240], "image_path": str(pdir / "panels" / "p1_1.png"), "prompt_natural": "Crisp 2D cel anime Xiao Wang.", "negative_prompt": "realistic, photo, 3d render, oil painting, western comic, semi-realistic, blurred, bad hands, extra fingers, text, watermark, speech bubble, airbrushed, otome male, feminine face, girlish face, bishoujo, lipstick, glossy lips, translucent, ghost"},
                                {"id": "p1_2", "page": 1, "index_in_page": 2, "role": "medium", "location_id": "loc_apt", "character_ids": ["xiaowang"], "rect": [620, 44, 560, 420], "gen_size": [320, 240], "image_path": str(pdir / "panels" / "p1_2.png"), "prompt_natural": "Warm 2D cel anime Xiao Wang.", "negative_prompt": "realistic, photo, 3d render, oil painting, western comic, semi-realistic, blurred, bad hands, extra fingers, text, watermark, speech bubble, airbrushed, otome male, feminine face, girlish face, bishoujo, lipstick, glossy lips, translucent, ghost"},
                                {"id": "p1_3", "page": 1, "index_in_page": 3, "role": "closeup", "location_id": "loc_apt", "character_ids": ["xiaowang"], "rect": [44, 500, 560, 420], "gen_size": [320, 240], "image_path": str(pdir / "panels" / "p1_3.png"), "prompt_natural": "Close-up of Xiao Wang.", "negative_prompt": "blurry"},
                                {"id": "p1_4", "page": 1, "index_in_page": 4, "role": "medium", "location_id": "loc_apt", "character_ids": ["xiaowang"], "rect": [620, 500, 560, 420], "gen_size": [320, 240], "image_path": str(pdir / "panels" / "p1_4.png"), "prompt_natural": "Backlit Xiao Wang.", "negative_prompt": "blurry"},
                            ],
                        }
                    ],
                }
                (pdir / "manifest.json").write_text(json.dumps(m10_manifest, ensure_ascii=False), encoding="utf-8")
                (pdir / "workbench_meta.json").write_text(
                    json.dumps(
                        {
                            "defaults": {
                                "provider": "comfyui",
                                "architecture": "moss_image",
                                "model": "moss_image_sft_int8_convrot.safetensors",
                                "clip_name": "qwen3.5_9b_int8_convrot.safetensors",
                                "vae_name": "flux2-vae.safetensors",
                                "steps": 24,
                                "cfg": 3.0,
                                "bg_dedetail_enabled": False,
                            },
                            "panels": {
                                "p1_3": {"negative_prompt": "blurry"},
                            },
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )

                # E2. GET /style-lock & POST /style-lock (`auto_pick_anchor: true`)
                async with session.get(f"{base}/api/workbench/projects/{pid}/style-lock") as r:
                    assert r.status == 200, await r.text()
                    sl0 = await r.json()
                assert sl0["ok"] is True
                assert sl0["style_bible"]["enable_style_anchor_ref"] is True
                assert len(sl0["candidate_anchors"]) == 4

                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/style-lock",
                    headers=headers,
                    json={"auto_pick_anchor": True, "style_anchor_size": 512, "harmonize_scene_tone_strength": 0.30},
                ) as r:
                    assert r.status == 200, await r.text()
                    sl1 = await r.json()
                assert sl1["style_bible"]["master_style_anchor_path"].startswith("panels/")
                assert sl1["style_bible"]["harmonize_scene_tone_strength"] == 0.3

                # Pin p1_1 explicitly as Master Style Anchor via shorthand panel_id
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/style-lock",
                    headers=headers,
                    json={"master_style_anchor_path": "p1_1"},
                ) as r:
                    assert r.status == 200, await r.text()
                    sl2 = await r.json()
                assert sl2["style_bible"]["master_style_anchor_path"] == "panels/p1_1.png"

                # E3. POST /style-coherence-audit catches airbrush outlier (p1_3), translucency bleed (p1_4), stripped neg & ref mismatch!
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/style-coherence-audit",
                    headers=headers,
                    json={},
                ) as r:
                    assert r.status == 200, await r.text()
                    aud = await r.json()
                assert aud["ok"] is True
                assert aud["panel_count"] == 4
                assert aud["anchor_path"] == "panels/p1_1.png"
                assert aud["summary"]["stripped_neg_count"] >= 1
                assert any(rs["name"] == "ref_xiaowang_portrait.png" and rs["style_warning"] == "airbrush_otome_outlier" for rs in aud["ref_sheets"])
                out_by_id = {o["panel_id"]: o for o in aud["outliers"]}
                assert "p1_3" in out_by_id and "airbrush_otome_drift" in out_by_id["p1_3"]["flags"]
                assert "stripped_negative_prompt" in out_by_id["p1_3"]["flags"]
                assert "p1_4" in out_by_id and "translucency_bleed_risk" in out_by_id["p1_4"]["flags"]

                # E4. POST /harmonize-scene-tone shifts midtones gently while keeping dark ink (L*<28) & highlights (L*>95) 0.00 delta, AND revert=True restores byte-identical pixels!
                p1_2_path = pdir / "panels" / "p1_2.png"
                orig_p1_2_bytes = p1_2_path.read_bytes()
                orig_p1_2_arr = np.asarray(Image.open(p1_2_path).convert("RGB"), dtype=np.uint8)
                orig_lab = rgb_u8_to_lab(orig_p1_2_arr)
                ink_mask = orig_lab[..., 0] < 28.0
                hi_mask = orig_lab[..., 0] > 95.0
                mid_mask = (orig_lab[..., 0] >= 45.0) & (orig_lab[..., 0] <= 80.0)
                assert bool(ink_mask.any()) and bool(hi_mask.any()) and bool(mid_mask.any())

                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/harmonize-scene-tone",
                    headers=headers,
                    json={"pages": [1], "strength": 0.35, "backup": True, "revert": False, "recompose": True},
                ) as r:
                    assert r.status == 200, await r.text()
                    h_res = await r.json()
                assert h_res["ok"] is True and h_res["reverted"] is False
                assert h_res["panels_processed"] == 4
                assert h_res["has_backup"] is True
                harm_arr = np.asarray(Image.open(p1_2_path).convert("RGB"), dtype=np.uint8)
                # Strict dark ink (L*<28) & pure highlights (L*>95) MUST have 0.00 RGB delta!
                assert int(np.abs(harm_arr[ink_mask].astype(np.int16) - orig_p1_2_arr[ink_mask].astype(np.int16)).max()) == 0
                assert int(np.abs(harm_arr[hi_mask].astype(np.int16) - orig_p1_2_arr[hi_mask].astype(np.int16)).max()) == 0
                # Midtones of warm p1_2 MUST shift gently toward cooler scene/anchor median!
                mid_diff = float(np.abs(harm_arr[mid_mask].astype(np.float32) - orig_p1_2_arr[mid_mask].astype(np.float32)).mean())
                assert mid_diff >= 1.5, f"Expected visible midtone harmonization shift, got mean diff={mid_diff:.2f}"

                # Revert MUST restore byte-identical original panel PNG!
                async with session.post(
                    f"{base}/api/workbench/projects/{pid}/harmonize-scene-tone",
                    headers=headers,
                    json={"pages": [1], "revert": True, "recompose": True},
                ) as r:
                    assert r.status == 200, await r.text()
                    rev_res = await r.json()
                assert rev_res["ok"] is True and rev_res["reverted"] is True
                assert p1_2_path.read_bytes() == orig_p1_2_bytes

                # E5. Live MOSS crop-only inpaint via execute_panel_operation:
                #     - enforces >=960px crop floor,
                #     - UNION-preserves base negative + Male Gender Shield,
                #     - records MOSS metadata (`flow_shift`, `moss_image_strength`, `style_anchor_used`) in versions.json!
                mask_im = Image.new("L", (320, 240), 0)
                ImageDraw.Draw(mask_im).rectangle((100, 60, 180, 140), fill=255)
                mbuf = io.BytesIO()
                mask_im.save(mbuf, format="PNG")
                mask_du = "data:image/png;base64," + base64.b64encode(mbuf.getvalue()).decode("ascii")
                inp_res = await execute_panel_operation(
                    session=session,
                    projects_dir=projects_dir,
                    comfy_url=comfy_url,
                    payload={
                        "project_id": pid,
                        "panel_id": "p1_1",
                        "mode": "inpaint",
                        "prompt_natural": "Fix Xiao Wang expression.",
                        "negative_prompt": "extra nose",
                        "mask_image_data_url": mask_du,
                        "inpaint_crop_only": True,
                        "seed": 4242,
                    },
                )
                assert inp_res["status"] == "done"
                wf_inp = list(mock.prompts.values())[-1]
                # Crop-only MOSS inpaint must upscale small crop up to >= 960px long side!
                assert max(int(wf_inp["11"]["inputs"]["width"]), int(wf_inp["11"]["inputs"]["height"])) >= 960
                # Negative prompt must UNION both caller's `extra nose`, panel base neg, and Male Gender Shield!
                inp_neg_l = wf_inp["5"]["inputs"]["prompt"].lower()
                assert "extra nose" in inp_neg_l
                assert "feminine face" in inp_neg_l
                assert "semi-transparent" in inp_neg_l
                # Versions metadata records exact MOSS diagnostics inside generation_params!
                ver_gp = inp_res["version_entry"]["generation_params"]
                assert "flow_shift" in ver_gp
                assert "moss_image_strength" in ver_gp
                assert ver_gp["style_anchor_used"] == "panels/p1_1.png"

                # E6. Invoke ALL 4 new Milestone 10 Command Bus tools (`99/99`) via `/api/workbench/tools/invoke`!
                for tname, targs in (
                    ("style_lock_get", {"project_id": pid}),
                    ("style_lock_update", {"project_id": pid, "enable_scene_chain_ref": True}),
                    ("style_coherence_audit", {"project_id": pid}),
                    ("style_harmonize_pages", {"project_id": pid, "pages": [1], "strength": 0.20}),
                ):
                    async with session.post(
                        f"{base}/api/workbench/tools/invoke",
                        headers=headers,
                        json={"name": tname, "arguments": targs},
                    ) as r:
                        assert r.status == 200, f"Tool {tname} failed: {await r.text()}"
                        assert (await r.json())["ok"] is True

                # E7. Live Cast-Subset Anchor Safety Gate (`#324` — prevents CharRef v2 extra-character leakage!):
                #     Pinned `[elsa, xiaowang]` anchor `p2_1.png`:
                #       - ALLOWED on `[elsa, xiaowang]` panel `p2_2` (512px ImageScale wired, `style_anchor_skipped_reason == ""`)
                #       - BLOCKED on solo `[xiaowang]` (`p2_3`) & `[parker]` (`p2_4`) when no scenery/subset fallback exists
                #         (both style & scene_chain blocked, `style_anchor_skipped_reason == "cast_subset_guard"`, `style_anchor_used == ""`)
                #       - AUTOMATICALLY FALLS BACK to pure-scenery `[]` panel when one exists!
                pid_cg = "m10_cast_gate_demo"
                cg_dir = projects_dir / pid_cg
                (cg_dir / "panels").mkdir(parents=True)
                (cg_dir / "references").mkdir(parents=True)
                for fn in ("ref_elsa.png", "ref_xiaowang.png", "ref_parker.png"):
                    _make_cel_panel((150, 165, 190), 256, 256).save(cg_dir / "references" / fn, "PNG")
                for pn in ("p2_1.png", "p2_2.png", "p2_3.png", "p2_4.png"):
                    _make_cel_panel((140, 155, 185)).save(cg_dir / "panels" / pn, "PNG")

                cg_manifest = {
                    "project_id": pid_cg,
                    "title": "Cast Gate Demo",
                    "style": {"page_width": 1240, "page_height": 1754, "color_mode": "full_color"},
                    "characters": [
                        {"id": "elsa", "name": "爱尔莎", "gender_tag": "1girl", "reference_sheet_path": str(cg_dir / "references" / "ref_elsa.png")},
                        {"id": "xiaowang", "name": "小王", "gender_tag": "1boy", "reference_sheet_path": str(cg_dir / "references" / "ref_xiaowang.png")},
                        {"id": "parker", "name": "帕克", "gender_tag": "1boy", "reference_sheet_path": str(cg_dir / "references" / "ref_parker.png")},
                    ],
                    "locations": [{"id": "loc_apt", "name": "公寓"}],
                    "pages": [
                        {
                            "page": 2,
                            "panels": [
                                {"id": "p2_1", "page": 2, "index_in_page": 1, "role": "medium", "location_id": "loc_apt", "character_ids": ["elsa", "xiaowang"], "rect": [44, 44, 560, 420], "gen_size": [640, 480], "image_path": str(cg_dir / "panels" / "p2_1.png"), "prompt_natural": "Elsa and Xiao Wang talking."},
                                {"id": "p2_2", "page": 2, "index_in_page": 2, "role": "medium", "location_id": "loc_apt", "character_ids": ["elsa", "xiaowang"], "rect": [620, 44, 560, 420], "gen_size": [640, 480], "image_path": str(cg_dir / "panels" / "p2_2.png"), "prompt_natural": "Elsa and Xiao Wang looking across table."},
                                {"id": "p2_3", "page": 2, "index_in_page": 3, "role": "closeup", "location_id": "loc_apt", "character_ids": ["xiaowang"], "rect": [44, 500, 560, 420], "gen_size": [640, 480], "image_path": str(cg_dir / "panels" / "p2_3.png"), "prompt_natural": "Solo close-up of Xiao Wang."},
                                {"id": "p2_4", "page": 2, "index_in_page": 4, "role": "closeup", "location_id": "loc_apt", "character_ids": ["parker"], "rect": [620, 500, 560, 420], "gen_size": [640, 480], "image_path": str(cg_dir / "panels" / "p2_4.png"), "prompt_natural": "Solo close-up of Parker."},
                            ],
                        }
                    ],
                }
                (cg_dir / "manifest.json").write_text(json.dumps(cg_manifest, ensure_ascii=False), encoding="utf-8")
                (cg_dir / "workbench_meta.json").write_text(
                    json.dumps(
                        {
                            "defaults": {
                                "provider": "comfyui",
                                "architecture": "moss_image",
                                "model": "moss_image_sft_int8_convrot.safetensors",
                                "clip_name": "qwen3.5_9b_int8_convrot.safetensors",
                                "vae_name": "flux2-vae.safetensors",
                                "steps": 24,
                                "cfg": 3.0,
                                "bg_dedetail_enabled": False,
                            },
                            "style_bible": {
                                "master_style_anchor_path": "panels/p2_1.png",
                                "enable_style_anchor_ref": True,
                                "enable_scene_chain_ref": True,
                                "style_anchor_size": 512,
                                "scene_chain_size": 384,
                            },
                            "panels": {},
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )

                # E7a: `[elsa, xiaowang]` panel `p2_2` MUST receive `p2_1.png` Master Style Anchor (512px ImageScale)!
                res_duo = await execute_panel_operation(
                    session=session,
                    projects_dir=projects_dir,
                    comfy_url=comfy_url,
                    payload={"project_id": pid_cg, "panel_id": "p2_2", "mode": "t2i", "seed": 7001},
                )
                assert res_duo["status"] == "done"
                wf_duo = list(mock.prompts.values())[-1]
                assert any(
                    n.get("class_type") == "ImageScale" and n.get("inputs", {}).get("width") == 512
                    for n in wf_duo.values()
                ), "Expected 512px Master Style Anchor on cast-compatible [elsa, xiaowang] panel p2_2!"
                gp_duo = res_duo["version_entry"]["generation_params"]
                assert gp_duo["style_anchor_used"] == "panels/p2_1.png"
                assert gp_duo["style_anchor_skipped_reason"] == ""

                # E7b: Solo `[xiaowang]` panel `p2_3` MUST BLOCK `[elsa, xiaowang]` anchor (both style & scene_chain)!
                res_solo = await execute_panel_operation(
                    session=session,
                    projects_dir=projects_dir,
                    comfy_url=comfy_url,
                    payload={"project_id": pid_cg, "panel_id": "p2_3", "mode": "t2i", "seed": 7002},
                )
                assert res_solo["status"] == "done"
                wf_solo = list(mock.prompts.values())[-1]
                assert not any(
                    n.get("class_type") == "ImageScale"
                    for n in wf_solo.values()
                ), "Multi-char anchor [elsa, xiaowang] leaked into solo [xiaowang] panel p2_3!"
                assert "images.image_0" in wf_solo["4"]["inputs"]
                assert "images.image_1" not in wf_solo["4"]["inputs"], "Expected ONLY Xiao Wang CharRef on solo p2_3!"
                gp_solo = res_solo["version_entry"]["generation_params"]
                assert gp_solo["style_anchor_skipped_reason"] == "cast_subset_guard"
                assert gp_solo["style_anchor_used"] == ""

                # E7c: Distinct solo `[parker]` panel `p2_4` ALSO blocks `[elsa, xiaowang]` anchor (`cast_subset_guard`)!
                res_parker = await execute_panel_operation(
                    session=session,
                    projects_dir=projects_dir,
                    comfy_url=comfy_url,
                    payload={"project_id": pid_cg, "panel_id": "p2_4", "mode": "t2i", "seed": 7003},
                )
                assert res_parker["status"] == "done"
                gp_parker = res_parker["version_entry"]["generation_params"]
                assert gp_parker["style_anchor_skipped_reason"] == "cast_subset_guard"
                assert gp_parker["style_anchor_used"] == ""

                # E7d: When a pure-scenery `[]` panel exists in the book, solo `[parker]` auto-selects it as safe fallback!
                _make_cel_panel((130, 150, 180)).save(cg_dir / "panels" / "p1_1.png", "PNG")
                cg_manifest["pages"].insert(
                    0,
                    {
                        "page": 1,
                        "panels": [
                            {"id": "p1_1", "page": 1, "index_in_page": 1, "role": "establishing", "location_id": "loc_apt", "character_ids": [], "rect": [44, 44, 1152, 500], "gen_size": [640, 480], "image_path": str(cg_dir / "panels" / "p1_1.png"), "prompt_natural": "Empty twilight apartment skyline."}
                        ],
                    },
                )
                (cg_dir / "manifest.json").write_text(json.dumps(cg_manifest, ensure_ascii=False), encoding="utf-8")
                fb_pick = select_cast_compatible_style_anchor(
                    cg_dir,
                    cg_manifest,
                    {"master_style_anchor_path": "panels/p2_1.png"},
                    ["parker"],
                    exclude_panel_id="p2_4",
                )
                assert fb_pick["rel_path"] == "panels/p1_1.png"
                assert fb_pick["fallback_used"] is True
                assert fb_pick["skipped_reason"] == ""
        finally:
            await asyncio.to_thread(daemon.stop)
            await mock.stop()

    asyncio.run(_run())









