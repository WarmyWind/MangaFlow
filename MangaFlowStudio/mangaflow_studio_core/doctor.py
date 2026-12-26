"""1-Click Studio Doctor (工作台环境体检) for MangaFlowStudio.

Provides a fast, read-only, beginner-friendly diagnostic covering:
  1. ComfyUI online status + VRAM summary
  2. MOSS-Image / CharRef v2 / Style LoRAs / BiRefNet node availability
  3. Bundled commercial CJK manga fonts (`MF_ChillRound`, `MF_LXGWWenKai`, `MF_SmileySans`)
  4. Character Templates library status (strictly read-only count)
  5. Civitai API Key configuration status (strictly boolean — NEVER exposes raw key or prefix!)
  6. Desktop shell (`pywebview`) & built `frontend/dist` readiness
"""

from __future__ import annotations

import asyncio
import importlib.util
import time
from pathlib import Path
from typing import Any

import aiohttp

from . import FRONTEND_DIST, __version__
from .animatic_video import find_ffmpeg_exe, get_gflow_status
from .character_templates import list_character_templates
from .font_registry import get_public_fonts_catalog
from .lora_hub import get_lora_hub_config
from .models_catalog import fetch_comfyui_catalog
from .vram_manager import get_vram_status

_REQUIRED_BUNDLED_FAMILIES: tuple[tuple[str, str], ...] = (
    ("MF_ChillRound", "寒蝉半圆体"),
    ("MF_LXGWWenKai", "霞鹜文楷"),
    ("MF_SmileySans", "得意黑"),
)

_BIREFNET_NODE_CANDIDATES: tuple[str, ...] = (
    "BiRefNet",
    "BiRefNetUltra",
    "BiRefNetRMBG",
    "RMBG",
    "LayerMask: BiRefNetUltra",
)


async def _probe_birefnet_available(session: aiohttp.ClientSession, comfy_url: str) -> bool:
    base = comfy_url.rstrip("/")
    timeout = aiohttp.ClientTimeout(total=2.5)
    for node_name in _BIREFNET_NODE_CANDIDATES:
        try:
            async with session.get(f"{base}/object_info/{node_name}", timeout=timeout) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    if isinstance(data, dict) and node_name in data and data[node_name]:
                        return True
        except Exception:
            continue
    return False


async def run_studio_doctor(
    *,
    session: aiohttp.ClientSession,
    comfy_url: str,
    frontend_dist: Path | None = None,
    projects_dir: Path | None = None,
) -> dict[str, Any]:
    """Run read-only environment & asset diagnostics for MangaFlowStudio."""
    eff_dist = Path(frontend_dist).resolve() if frontend_dist else FRONTEND_DIST.resolve()
    checks: list[dict[str, Any]] = []

    # 1. ComfyUI online check + catalog discovery
    comfy_cat = await fetch_comfyui_catalog(session, comfy_url)
    comfy_online = bool(comfy_cat.get("online"))
    unets = list(comfy_cat.get("unets") or [])
    ckpts = list(comfy_cat.get("checkpoints") or [])
    loras = list(comfy_cat.get("loras") or [])
    vram = comfy_cat.get("vram") if isinstance(comfy_cat.get("vram"), dict) else None

    if comfy_online:
        vram_note = (
            f"，显存 {vram.get('free_gb', '?')}/{vram.get('total_gb', '?')} GB ({vram.get('device', 'GPU')})"
            if vram
            else ""
        )
        checks.append(
            {
                "id": "comfyui_connection",
                "title": "本地生图引擎 (ComfyUI)",
                "status": "ok",
                "detail": f"已连接 {comfy_url}（已发现 {len(unets) + len(ckpts)} 个主模型、{len(loras)} 个 LoRA{vram_note}）。",
                "fix_hint": "",
                "meta": {
                    "online": True,
                    "models_count": len(unets) + len(ckpts),
                    "loras_count": len(loras),
                    "vram": vram,
                },
            }
        )
    else:
        checks.append(
            {
                "id": "comfyui_connection",
                "title": "本地生图引擎 (ComfyUI)",
                "status": "warn",
                "detail": f"暂未检测到运行中的 ComfyUI 服务（{comfy_url}）。仍可离线规划分镜、编辑气泡或切换外部 API 生图。",
                "fix_hint": "请启动本地 ComfyUI 服务后点击「重新体检」，或在生成向导中切换为外部生图 API。",
                "meta": {"online": False, "models_count": 0, "loras_count": 0},
            }
        )

    # 2. MOSS-Image / CharRef v2 / Style LoRA / BiRefNet availability
    if not comfy_online:
        checks.append(
            {
                "id": "moss_models_and_loras",
                "title": "商业漫改模型包 (MOSS / CharRef / BiRefNet)",
                "status": "warn",
                "detail": "ComfyUI 尚未连接，暂无法检测 MOSS-Image 主模型、CharRef 角色一致性与 BiRefNet 背景降细节节点。",
                "fix_hint": "启动本地 ComfyUI 后点击「重新体检」即可自动核验模型与节点完整度。",
                "meta": {
                    "moss_model": False,
                    "charref_lora": False,
                    "style_lora": False,
                    "birefnet": False,
                },
            }
        )
    else:
        unets_low = [u.lower() for u in unets + ckpts]
        loras_low = [l.lower() for l in loras]
        has_moss = any("moss" in u for u in unets_low)
        has_charref = any("charref" in l for l in loras_low)
        has_style_lora = any(
            k in l for l in loras_low for k in ("anime", "watercolor", "moss", "seinen", "ghibli", "dayama")
        )
        has_birefnet = await _probe_birefnet_available(session, comfy_url)

        missing_parts: list[str] = []
        if not has_moss:
            missing_parts.append("MOSS-Image 主模型")
        if not has_charref:
            missing_parts.append("CharRef v2 角色一致性 LoRA")
        if not has_style_lora:
            missing_parts.append("商业画风 LoRA")
        if not has_birefnet:
            missing_parts.append("BiRefNet 背景降细节节点")

        if not missing_parts:
            checks.append(
                {
                    "id": "moss_models_and_loras",
                    "title": "商业漫改模型包 (MOSS / CharRef / BiRefNet)",
                    "status": "ok",
                    "detail": "MOSS-Image 主模型、CharRef 角色一致性、商业画风 LoRA 与 BiRefNet 前景保护节点全部就绪。",
                    "fix_hint": "",
                    "meta": {
                        "moss_model": True,
                        "charref_lora": True,
                        "style_lora": True,
                        "birefnet": True,
                    },
                }
            )
        else:
            checks.append(
                {
                    "id": "moss_models_and_loras",
                    "title": "商业漫改模型包 (MOSS / CharRef / BiRefNet)",
                    "status": "warn",
                    "detail": f"检测到可选组件尚未就绪：{'、'.join(missing_parts)}（基础生图仍可正常运行）。",
                    "fix_hint": "点击顶部「LoRA 商店」可一键下载缺失的商业画风或 CharRef LoRA；如需仅背景降细节请安装 ComfyUI BiRefNet 节点。",
                    "meta": {
                        "moss_model": has_moss,
                        "charref_lora": has_charref,
                        "style_lora": has_style_lora,
                        "birefnet": has_birefnet,
                        "missing": missing_parts,
                    },
                }
            )

    # 3. Bundled Commercial Chinese Manga Typography Fonts
    fonts = await asyncio.to_thread(get_public_fonts_catalog)
    css_families = {str(f.get("css_family") or "") for f in fonts}
    missing_fonts = [
        f"{zh_name} ({css_fam})"
        for css_fam, zh_name in _REQUIRED_BUNDLED_FAMILIES
        if css_fam not in css_families
    ]
    if not missing_fonts:
        checks.append(
            {
                "id": "manga_fonts",
                "title": "商用中文字体库",
                "status": "ok",
                "detail": f"3 款内置免版权商用漫画字体（寒蝉半圆体、霞鹜文楷、得意黑）已全部就绪，共发现 {len(fonts)} 款可用字体。",
                "fix_hint": "",
                "meta": {
                    "total_fonts": len(fonts),
                    "bundled_ready": True,
                    "required_families": [fam for fam, _ in _REQUIRED_BUNDLED_FAMILIES],
                },
            }
        )
    else:
        checks.append(
            {
                "id": "manga_fonts",
                "title": "商用中文字体库",
                "status": "warn",
                "detail": f"部分内置商用漫画字体缺失：{'、'.join(missing_fonts)}（当前可用 {len(fonts)} 款系统/用户字体）。",
                "fix_hint": "请检查 MangaFlowStudio/assets/fonts/ 目录是否完整，或将自定义 .ttf/.otf 放入 ~/.mangaflow/fonts/。",
                "meta": {
                    "total_fonts": len(fonts),
                    "bundled_ready": False,
                    "missing": missing_fonts,
                },
            }
        )

    # 4. Character Templates Library (strictly read-only count!)
    try:
        tpls = await asyncio.to_thread(list_character_templates)
        tpl_count = len(tpls) if isinstance(tpls, list) else 0
        checks.append(
            {
                "id": "character_templates",
                "title": "人设模板库",
                "status": "ok",
                "detail": (
                    f"人设模板库工作正常，当前已保存 {tpl_count} 套跨作品可复用角色设定。"
                    if tpl_count > 0
                    else "人设模板库已就绪（当前 0 套模板），可在角色设定集中一键保存以便跨作品复用。"
                ),
                "fix_hint": "",
                "meta": {"count": tpl_count},
            }
        )
    except Exception as exc:
        checks.append(
            {
                "id": "character_templates",
                "title": "人设模板库",
                "status": "warn",
                "detail": f"读取人设模板库时遇到异常：{exc}",
                "fix_hint": "请检查 ~/.mangaflow/character_templates/ 目录的读写权限。",
                "meta": {"count": 0},
            }
        )

    # 5. Civitai API Key Status (strictly boolean — NEVER expose raw key or prefix!)
    lora_cfg = await asyncio.to_thread(get_lora_hub_config)
    civitai_configured = bool(lora_cfg.get("civitai_api_key_set"))
    if civitai_configured:
        checks.append(
            {
                "id": "civitai_api_key",
                "title": "Civitai 模型商店授权",
                "status": "ok",
                "detail": "已配置 Civitai API Key（密钥仅保存在本机，永不对外泄露），支持一站式检索与下载商业 LoRA。",
                "fix_hint": "",
                "meta": {"configured": True},
            }
        )
    else:
        checks.append(
            {
                "id": "civitai_api_key",
                "title": "Civitai 模型商店授权",
                "status": "warn",
                "detail": "尚未配置 Civitai API Key（不影响本地出图与 HuggingFace 免费模型下载）。",
                "fix_hint": "如需在「LoRA 商店」直连下载 Civitai 独家画风，可在商店右上角「平台设置」中填入个人 Key。",
                "meta": {"configured": False},
            }
        )

    # 6. Desktop Shell (pywebview) & Built Frontend Dist
    has_pywebview = importlib.util.find_spec("webview") is not None
    has_frontend_dist = (eff_dist / "index.html").is_file()
    if has_frontend_dist and has_pywebview:
        checks.append(
            {
                "id": "desktop_shell",
                "title": "桌面外壳与前端资源",
                "status": "ok",
                "detail": "原生桌面外壳 (pywebview) 与前端构建产物均已就绪，可双击 launch_studio.bat 一键启动。",
                "fix_hint": "",
                "meta": {"pywebview": True, "frontend_dist_ready": True},
            }
        )
    elif has_frontend_dist:
        checks.append(
            {
                "id": "desktop_shell",
                "title": "桌面外壳与前端资源",
                "status": "ok",
                "detail": "前端构建产物已就绪（浏览器工作台模式可用；安装 pywebview 后可启用原生桌面窗口）。",
                "fix_hint": "",
                "meta": {"pywebview": False, "frontend_dist_ready": True},
            }
        )
    else:
        checks.append(
            {
                "id": "desktop_shell",
                "title": "桌面外壳与前端资源",
                "status": "error",
                "detail": "未找到已编译的前端界面文件（frontend/dist/index.html）。",
                "fix_hint": "请在 MangaFlowStudio/frontend/ 目录执行 npm install && npm run build。",
                "meta": {"pywebview": has_pywebview, "frontend_dist_ready": False},
            }
        )

    # 7. GPU VRAM Guard & Idle Auto-Release
    vram_st = await get_vram_status(comfy_url, session=session)
    if vram_st.get("gpu_available"):
        used_gb = round(vram_st["used_mib"] / 1024.0, 2)
        total_gb = round(vram_st["total_mib"] / 1024.0, 1)
        policy_txt = (
            f"空闲 {vram_st['idle_timeout_sec']}s 自动释放"
            if vram_st.get("auto_release_enabled")
            else "自动释放已关闭"
        )
        high_vram = vram_st["total_mib"] > 0 and (vram_st["used_mib"] / max(1, vram_st["total_mib"])) > 0.85
        checks.append(
            {
                "id": "gpu_vram_guard",
                "title": "显存健康与空闲自动释放 (VRAM Guard)",
                "status": "warn" if high_vram else "ok",
                "detail": f"{vram_st['gpu_name']} 当前显存占用 {used_gb}/{total_gb} GB（{policy_txt}）。",
                "fix_hint": "当前显存占用偏高，可点击顶部显存药丸或下方按钮「一键释放显存」。" if high_vram else "",
                "meta": {
                    "gpu_available": True,
                    "gpu_name": vram_st["gpu_name"],
                    "used_mib": vram_st["used_mib"],
                    "total_mib": vram_st["total_mib"],
                    "free_mib": vram_st["free_mib"],
                    "auto_release_enabled": vram_st["auto_release_enabled"],
                    "idle_timeout_sec": vram_st["idle_timeout_sec"],
                },
            }
        )
    else:
        checks.append(
            {
                "id": "gpu_vram_guard",
                "title": "显存健康与空闲自动释放 (VRAM Guard)",
                "status": "ok",
                "detail": "未检测到本地 NVIDIA GPU（纯 CPU 动态漫画导出与云端外部 API 模式正常运行，0 显存占用）。",
                "fix_hint": "",
                "meta": {
                    "gpu_available": False,
                    "used_mib": 0,
                    "total_mib": 0,
                    "auto_release_enabled": vram_st["auto_release_enabled"],
                    "idle_timeout_sec": vram_st["idle_timeout_sec"],
                },
            }
        )

    # 8. gflow Cloud AI Audio/Video Studio (strictly read-only, 0 credits)
    gflow_st = await asyncio.to_thread(get_gflow_status)
    if gflow_st.get("installed") and gflow_st.get("authenticated"):
        cred_txt = f"剩余 {gflow_st['credits']} Credits" if gflow_st.get("credits") is not None else "已登录"
        checks.append(
            {
                "id": "gflow_cloud_studio",
                "title": "云端 AI 配音与动态镜头 (gflow)",
                "status": "ok",
                "detail": f"gflow 已就绪（{cred_txt} · 支持 0 点数 Edge 神经网络配音与 {len(gflow_st.get('active_video_models') or [])} 款云端视频模型）。",
                "fix_hint": "",
                "meta": {
                    "installed": True,
                    "authenticated": True,
                    "credits": gflow_st.get("credits"),
                    "active_video_models_count": len(gflow_st.get("active_video_models") or []),
                },
            }
        )
    elif gflow_st.get("installed"):
        checks.append(
            {
                "id": "gflow_cloud_studio",
                "title": "云端 AI 配音与动态镜头 (gflow)",
                "status": "warn",
                "detail": "已检测到 gflow CLI（0 点数 Edge AI 配音可直接运行，云端动态视频需先登录账号）。",
                "fix_hint": "如需体验云端 AI 动态镜头升级，请在终端运行 gflow auth login。",
                "meta": {
                    "installed": True,
                    "authenticated": False,
                    "credits": None,
                    "active_video_models_count": len(gflow_st.get("active_video_models") or []),
                },
            }
        )
    else:
        checks.append(
            {
                "id": "gflow_cloud_studio",
                "title": "云端 AI 配音与动态镜头 (gflow)",
                "status": "warn",
                "detail": "未检测到本地 gflow CLI（静音/配乐 MP4 导出仍可离线运行，安装 gflow 后解锁 AI 角色配音与云端视频）。",
                "fix_hint": "安装 gflow CLI 并放入 PATH 或 ~/.local/bin/ 即可解锁免费 Edge 神经网络配音。",
                "meta": {"installed": False, "authenticated": False, "credits": None, "active_video_models_count": 0},
            }
        )

    # 9. Standalone CPU ffmpeg Encoder (Zero GPU VRAM)
    ffmpeg_exe = await asyncio.to_thread(find_ffmpeg_exe)
    if ffmpeg_exe:
        checks.append(
            {
                "id": "ffmpeg_cpu_encoder",
                "title": "零显存 MP4 编码器 (CPU ffmpeg)",
                "status": "ok",
                "detail": "内置静态 CPU ffmpeg 已就绪，支持零本地显存导出 720p/1080p MP4 动态漫画与音频混流。",
                "fix_hint": "",
                "meta": {"ffmpeg_available": True, "zero_vram": True},
            }
        )
    else:
        checks.append(
            {
                "id": "ffmpeg_cpu_encoder",
                "title": "零显存 MP4 编码器 (CPU ffmpeg)",
                "status": "warn",
                "detail": "未检测到 ffmpeg 编码器（不影响静态漫画/PDF/CBZ/HTML5 导出，MP4 真视频导出需安装 imageio-ffmpeg）。",
                "fix_hint": "在虚拟环境中运行 uv pip install imageio-ffmpeg 即可内置静态 CPU ffmpeg。",
                "meta": {"ffmpeg_available": False, "zero_vram": True},
            }
        )

    ok_count = sum(1 for c in checks if c["status"] == "ok")
    warn_count = sum(1 for c in checks if c["status"] == "warn")
    err_count = sum(1 for c in checks if c["status"] == "error")

    if err_count > 0:
        health_level = "red"
        overall_ok = False
        summary = f"工作台环境体检发现 {err_count} 项关键异常、{warn_count} 项可选优化，请按提示修复后再开始创作。"
    elif warn_count > 0:
        health_level = "amber"
        overall_ok = True
        summary = f"工作台核心功能就绪（{ok_count} 项正常 · {warn_count} 项可选优化提示），可直接开始创作。"
    else:
        health_level = "green"
        overall_ok = True
        summary = f"工作台环境体检满分通过（全部 {ok_count}/{len(checks)} 项组件绿灯就绪）！"

    return {
        "ok": overall_ok,
        "health_level": health_level,
        "studio": "MangaFlowStudio",
        "version": __version__,
        "comfyui_online": comfy_online,
        "civitai_configured": civitai_configured,
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "counts": {
            "ok": ok_count,
            "warn": warn_count,
            "error": err_count,
            "total": len(checks),
        },
        "checks": checks,
        "summary": summary,
    }
