"""Live model, LoRA, architecture, style preset, template, and backend capability catalog."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import aiohttp

from . import WORKSPACE_ROOT

COMFYUI_ARCHITECTURES: list[dict[str, str]] = [
    {"id": "anima", "label": "Anima DiT (主力日漫默认)"},
    {"id": "moss_image", "label": "MOSS-Image (长文本/多主体/整页)"},
    {"id": "sdxl", "label": "SDXL / Illustrious / Pony"},
    {"id": "flux", "label": "Flux.1 / Flux.2"},
    {"id": "custom", "label": "自定义工作流 (Custom)"},
]

# Built-in curated Anima & MOSS presets matching local ComfyUI deployment
ANIMA_MODEL_PRESETS: list[dict[str, Any]] = [
    {
        "id": "mature_anima_v1",
        "label": "OneObsession Mature Anima V1 (商业首选)",
        "architecture": "anima",
        "unet_name": "oneObsessionBranch_matureAnimaV1.safetensors",
        "clip_name": "qwen_3_06b_base.safetensors",
        "clip_type": "qwen_image",
        "vae_name": "qwen_image_vae.safetensors",
        "steps": 28,
        "cfg": 4.5,
        "sampler_name": "er_sde",
        "scheduler": "simple",
    },
    {
        "id": "anima_turbo_v11",
        "label": "Anima Turbo v1.1 (极速预览 2.2x)",
        "architecture": "anima",
        "unet_name": "anima_turboV11.safetensors",
        "clip_name": "qwen_3_06b_base.safetensors",
        "clip_type": "qwen_image",
        "vae_name": "qwen_image_vae.safetensors",
        "steps": 10,
        "cfg": 1.5,
        "sampler_name": "euler",
        "scheduler": "simple",
    },
    {
        "id": "anima_aesthetic_v11",
        "label": "Anima Aesthetic v1.1 (强排线风格化)",
        "architecture": "anima",
        "unet_name": "anima_aesthetic_v11.safetensors",
        "clip_name": "qwen_3_06b_base.safetensors",
        "clip_type": "qwen_image",
        "vae_name": "qwen_image_vae.safetensors",
        "steps": 28,
        "cfg": 4.5,
        "sampler_name": "euler_ancestral",
        "scheduler": "sgm_uniform",
    },
    {
        "id": "moss_image_sft_int8",
        "label": "MOSS-Image SFT INT8 (多主体/整页自然语言)",
        "architecture": "moss_image",
        "unet_name": "moss_image_sft_int8_convrot.safetensors",
        "clip_name": "qwen3.5_9b_int8_convrot.safetensors",
        "clip_type": "moss_image",
        "vae_name": "flux2-vae.safetensors",
        "steps": 36,
        "cfg": 3.0,
        "sampler_name": "euler",
        "scheduler": "simple",
        "flow_shift": 5.0,
    },
]

EXTERNAL_API_MODELS: dict[str, list[dict[str, str]]] = {
    "nano_banana": [
        {"id": "gemini-3.1-flash-image", "label": "Nano Banana 2 (gemini-3.1-flash-image)"},
        {"id": "gemini-3-pro-image", "label": "Nano Banana Pro (gemini-3-pro-image)"},
        {"id": "gemini-3.1-flash-lite-image", "label": "Nano Banana 2 Lite (gemini-3.1-flash-lite-image)"},
        {"id": "gemini-2.5-flash-image", "label": "Nano Banana Classic (gemini-2.5-flash-image)"},
    ],
    "openai_compat": [
        {"id": "gpt-image-1", "label": "OpenAI GPT-Image-1"},
        {"id": "dall-e-3", "label": "DALL-E 3"},
        {"id": "flux-pro-1.1", "label": "Flux Pro 1.1 (Proxy/Gateway)"},
    ],
}

SDXL_BUCKETS: list[dict[str, Any]] = [
    {"label": "1:1 方格 (1024×1024)", "width": 1024, "height": 1024, "aspect": "1:1"},
    {"label": "3:4 竖构图 (896×1152)", "width": 896, "height": 1152, "aspect": "3:4"},
    {"label": "2:3 漫画竖格 (832×1216)", "width": 832, "height": 1216, "aspect": "2:3"},
    {"label": "9:16 细长竖格 (768×1344)", "width": 768, "height": 1344, "aspect": "9:16"},
    {"label": "4:3 横构图 (1152×896)", "width": 1152, "height": 896, "aspect": "4:3"},
    {"label": "3:2 宽幅横格 (1216×832)", "width": 1216, "height": 832, "aspect": "3:2"},
    {"label": "16:9 电影宽银幕 (1344×768)", "width": 1344, "height": 768, "aspect": "16:9"},
    {"label": "2:1 电影宽横格 (1472×720 · 推荐)", "width": 1472, "height": 720, "aspect": "2:1"},
    {"label": "21:9 超宽横格 (1536×640)", "width": 1536, "height": 640, "aspect": "21:9"},
]

REDRAW_MODES: list[dict[str, str]] = [
    {"id": "auto", "label": "智能自适应 (Auto)"},
    {"id": "colorize", "label": "黑白漫上色 (Colorize)"},
    {"id": "remaster", "label": "原作精修重构 (Remaster)"},
    {"id": "monochrome_ink", "label": "彩漫转黑白网点 (Monochrome Ink)"},
    {"id": "3d_to_2d", "label": "3D / CG 转 2D 漫画 (3D → 2D)"},
    {"id": "2d_to_3d", "label": "2D 漫画转 3D 渲染 (2D → 3D)"},
    {"id": "artist_style", "label": "画风迁移 (Artist Style)"},
    {"id": "genre_shift", "label": "题材画风改造 (Genre Shift)"},
]

REDRAW_LAYOUT_MODES: list[dict[str, str]] = [
    {"id": "preserve", "label": "保持原分格结构 (Preserve)"},
    {"id": "repanel", "label": "专业日漫分格重排 (Repanel)"},
    {"id": "recompose", "label": "导演级分镜重拍 (Recompose)"},
]


def _extract_combo(input_def: Any) -> list[str]:
    if isinstance(input_def, list) and input_def:
        if isinstance(input_def[0], list):
            return [str(x) for x in input_def[0]]
        if input_def[0] == "COMBO" and len(input_def) > 1 and isinstance(input_def[1], dict):
            opts = input_def[1].get("options")
            if isinstance(opts, list):
                return [str(x) for x in opts]
    return []


def normalize_lora_item(raw_name: str) -> dict[str, Any]:
    """Normalize both Windows `\\` and POSIX `/` LoRA paths into structured catalog metadata."""
    norm = raw_name.replace("\\", "/")
    parts = [p for p in norm.split("/") if p]
    family = parts[0] if len(parts) > 1 else "General"
    category = parts[1] if len(parts) > 2 else ""
    stem = Path(parts[-1]).stem if parts else raw_name
    return {
        "name": raw_name,  # Exact identifier required by ComfyUI on current OS
        "normalized_path": norm,
        "display_name": stem.replace("_", " "),
        "family": family,
        "category": category,
        "is_anima": norm.lower().startswith("anima/") or "anima" in norm.lower(),
        "is_moss": "moss" in norm.lower(),
    }


def _recommended_default(catalog: dict[str, Any]) -> dict[str, Any]:
    """Recommend a runnable preset without changing any saved user selection."""
    online = bool(catalog.get("online"))

    def match(field: str, pattern: str) -> str:
        return next((name for name in catalog.get(field) or []
                     if re.search(pattern, re.split(r"[/\\]", name)[-1], re.I)), "")

    model = match("unets", r"^moss[-_ ]?image(?:[-_. ]|$)")
    clip = match("clips", r"qwen[-_ ]?3[._-]?5[-_ ]?9b")
    vae = match("vaes", r"flux[-_ ]?2[-_ ]?vae")
    if online and model and clip and vae:
        return {
            "architecture": "moss_image", "model": model, "clip_name": clip, "vae_name": vae,
            "reason": "本机 ComfyUI 已识别 MOSS-Image、Qwen3.5 9B 和 Flux2 VAE，适合长文本与多角色构图。",
        }
    return {
        "architecture": "anima",
        "reason": ("未检测到完整的 MOSS-Image 模型、文本编码器和 VAE，保留原默认引擎。"
                   if online else "ComfyUI 未连接，暂时保留原默认引擎。"),
    }


async def fetch_comfyui_catalog(
    session: aiohttp.ClientSession,
    comfy_url: str,
) -> dict[str, Any]:
    """Read-only GET `/system_stats` and `/object_info/{Node}` query against ComfyUI."""
    base = comfy_url.rstrip("/")
    result: dict[str, Any] = {
        "online": False,
        "base_url": base,
        "architectures": COMFYUI_ARCHITECTURES,
        "unets": [],
        "checkpoints": [],
        "loras": [],
        "lora_items": [],
        "samplers": ["er_sde", "euler", "euler_ancestral", "dpmpp_2m", "dpmpp_sde"],
        "schedulers": ["simple", "normal", "sgm_uniform", "karras", "beta"],
        "vaes": [],
        "clips": [],
        "upscalers": [],
        "vram": None,
        "presets": ANIMA_MODEL_PRESETS,
    }
    timeout = aiohttp.ClientTimeout(total=6)
    try:
        async with session.get(f"{base}/system_stats", timeout=timeout) as resp:
            if resp.status == 200:
                stats = await resp.json()
                result["online"] = True
                devs = stats.get("devices") or []
                if devs:
                    d0 = devs[0]
                    result["vram"] = {
                        "device": d0.get("name", ""),
                        "total_gb": round(float(d0.get("vram_total", 0)) / (1024**3), 2),
                        "free_gb": round(float(d0.get("vram_free", 0)) / (1024**3), 2),
                    }
    except Exception:
        result["recommended_default"] = _recommended_default(result)
        return result

    node_queries = {
        "UNETLoader": ("unet_name", "unets"),
        "CheckpointLoaderSimple": ("ckpt_name", "checkpoints"),
        "LoraLoaderModelOnly": ("lora_name", "loras"),
        "KSampler": None,
        "VAELoader": ("vae_name", "vaes"),
        "CLIPLoader": ("clip_name", "clips"),
        "UpscaleModelLoader": ("model_name", "upscalers"),
    }

    for node_name, mapping in node_queries.items():
        try:
            async with session.get(f"{base}/object_info/{node_name}", timeout=timeout) as resp:
                if resp.status != 200:
                    continue
                data = await resp.json()
            req = (data.get(node_name) or {}).get("input", {}).get("required", {})
            if node_name == "KSampler":
                samplers = _extract_combo(req.get("sampler_name"))
                schedulers = _extract_combo(req.get("scheduler"))
                if samplers:
                    result["samplers"] = samplers
                if schedulers:
                    result["schedulers"] = schedulers
            elif mapping:
                field_key, out_key = mapping
                opts = _extract_combo(req.get(field_key))
                result[out_key] = opts
        except Exception:
            continue

    # Fallback to LoraLoader if LoraLoaderModelOnly returned nothing
    if not result["loras"]:
        try:
            async with session.get(f"{base}/object_info/LoraLoader", timeout=timeout) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    req = (data.get("LoraLoader") or {}).get("input", {}).get("required", {})
                    result["loras"] = _extract_combo(req.get("lora_name"))
        except Exception:
            pass

    result["lora_items"] = [normalize_lora_item(raw_name) for raw_name in result["loras"]]
    result["recommended_default"] = _recommended_default(result)
    return result


def get_style_presets_catalog() -> list[dict[str, Any]]:
    """Read all 14 MangaFlow built-in style presets (read-only import)."""
    try:
        from mangaflow.core.styles import list_style_presets

        return list_style_presets()
    except Exception:
        return [
            {
                "id": "monochrome_seinen",
                "name": "青年黑白网点日漫 (Seinen B&W Screentone)",
                "color_mode": "monochrome",
                "reading_direction": "rtl",
                "text_orientation": "vertical",
            },
            {
                "id": "full_color_anime",
                "name": "日系电影感全彩漫画 (Full-Color Cinematic Anime Manga)",
                "color_mode": "full_color",
                "reading_direction": "rtl",
                "text_orientation": "vertical",
            },
        ]


def get_templates_catalog() -> list[dict[str, Any]]:
    try:
        from mangaflow.director.templates import list_templates_summary

        return list_templates_summary()
    except Exception:
        return []


_WORKSPACE_DOCUMENT = re.compile(
    r"^(?:readme|handoff|licen[cs]e|copying|changelog|trial[_ -]?report|"
    r"(?:agents?|claude|gemini|contributing|code_of_conduct|security|notice|authors|"
    r"requirements|constraints|install|release[_ -]?notes|roadmap|todo|debug|"
    r"pull_request_template|issue_template|test[_ -]?report|implementation[_ -]?plan)(?:$|[. _-]))",
    re.IGNORECASE,
)


def discover_workspace_sources() -> dict[str, list[dict[str, Any]]]:
    """Discover sample novels (.txt/.md) and reference comics (.pdf/.mobi/.cbz/.epub/dirs) in workspace root."""
    novels: list[dict[str, Any]] = []
    comics: list[dict[str, Any]] = []
    if not WORKSPACE_ROOT.is_dir():
        return {"novels": novels, "comics": comics}

    novel_exts = {".txt", ".md"}
    comic_exts = {".pdf", ".mobi", ".cbz", ".epub", ".zip"}
    img_exts = {".png", ".jpg", ".jpeg", ".webp"}
    ignored_dirs = {
        "mangaflow",
        "mangaflow_outputs",
        "manga-editor-desu",
        "mangaflowstudio",
        "mangaflow-review",
        "docs",
        "node_modules",
        "build",
        "dist",
        "tmp",
        "temp",
        "outputs",
        "__pycache__",
        "hermes_workspace",
        "nonexistent_dir_xyz",
    }

    for item in sorted(WORKSPACE_ROOT.iterdir(), key=lambda p: p.name.lower()):
        if item.name.startswith("."):
            continue
        if item.is_file():
            ext = item.suffix.lower()
            if ext in novel_exts and not _WORKSPACE_DOCUMENT.match(item.stem):
                novels.append(
                    {
                        "name": item.name,
                        "path": str(item),
                        "size_bytes": item.stat().st_size,
                        "kind": "novel",
                    }
                )
            elif ext in comic_exts:
                comics.append(
                    {
                        "name": item.name,
                        "path": str(item),
                        "size_bytes": item.stat().st_size,
                        "kind": ext.lstrip("."),
                    }
                )
        elif (item.is_dir() and item.name.casefold() not in ignored_dirs
              and not item.name.casefold().startswith(("_codex_", "mangaflow-review-", "_pytest", "_tmp_"))):
            imgs = [p for p in item.iterdir() if p.is_file() and p.suffix.lower() in img_exts]
            if imgs:
                comics.append(
                    {
                        "name": f"{item.name}/ ({len(imgs)} images)",
                        "path": str(item),
                        "size_bytes": sum(p.stat().st_size for p in imgs),
                        "kind": "image_dir",
                        "page_count": len(imgs),
                    }
                )
    return {"novels": novels, "comics": comics}


def get_backend_capabilities(comfy_catalog: dict[str, Any]) -> dict[str, Any]:
    """Summarize the 2 supported image generation backends (ComfyUI & External API) + architectures + buckets."""
    has_google_env = bool(
        os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or os.environ.get("GOOGLE_OAUTH_ACCESS_TOKEN")
        or os.environ.get("CLOUDSDK_AUTH_ACCESS_TOKEN")
    )
    has_openai_env = bool(os.environ.get("OPENAI_API_KEY"))

    return {
        "comfyui": {
            "id": "comfyui",
            "name": "本地 / RunPod ComfyUI",
            "online": bool(comfy_catalog.get("online")),
            "recommended_default": _recommended_default(comfy_catalog),
            "base_url": comfy_catalog.get("base_url", "http://127.0.0.1:8088"),
            "architectures": COMFYUI_ARCHITECTURES,
            "models": comfy_catalog.get("unets", []) + comfy_catalog.get("checkpoints", []),
            "unets": comfy_catalog.get("unets", []),
            "checkpoints": comfy_catalog.get("checkpoints", []),
            "loras": comfy_catalog.get("lora_items", []),
            "samplers": comfy_catalog.get("samplers", []),
            "schedulers": comfy_catalog.get("schedulers", []),
            "vaes": comfy_catalog.get("vaes", []),
            "clips": comfy_catalog.get("clips", []),
            "upscalers": comfy_catalog.get("upscalers", []),
            "presets": ANIMA_MODEL_PRESETS,
            "vram": comfy_catalog.get("vram"),
        },
        "external_api": {
            "id": "external_api",
            "name": "外部生图 API (Gemini / Nano Banana / OpenAI 兼容)",
            "online": True,
            "google_env_ready": has_google_env,
            "openai_env_ready": has_openai_env,
            "nano_banana_models": EXTERNAL_API_MODELS["nano_banana"],
            "openai_models": EXTERNAL_API_MODELS["openai_compat"],
        },
        "buckets": SDXL_BUCKETS,
        "redraw_modes": REDRAW_MODES,
        "redraw_layout_modes": REDRAW_LAYOUT_MODES,
    }
