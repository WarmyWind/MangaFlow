"""Portable Commercial Manga & Comic Style Template Library (画风模板库 · R9).

Provides 12 empirically researched mainstream comic & manga built-in Style Templates
(covering Japanese Shonen/Seinen B&W, Theatrical Watercolor, Modern Webtoon/Manhwa,
Guofeng Ink-Wash, Retro 90s Cel, American Superhero, Franco-Belgian Ligne Claire,
Dark Cyberpunk, Painterly Fantasy Impasto, Shojo Pastel, and Chibi 4-Koma) PLUS
portable user-created/cloned custom Style Templates stored atomically under
`STYLE_TEMPLATES_DIR` (`~/.mangaflow/style_templates/` by default).

Each template carries:
- Local Ready-Now Stack (`architecture`, `model`, verbatim Windows `loras`, sampling params)
- 3-Track Prompt Recipe (`style_prompt_natural`, `style_tags_danbooru`, `style_negative_prompt`)
- Non-anime medium lock (`is_anime_like`) for Western/European/Painterly styles
- Live local disk readiness annotations (`installed`, `resolved_name`, `model_installed`, `readiness`)
- Curated downloadable ecosystem upgrades (`recommended_downloads` cross-checked against local disk & `lora_hub.py`)
- Optional external/cloud provider uplift guidance (`cloud_uplift`)
"""

from __future__ import annotations

import copy
import io
import json
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from PIL import Image

from .font_registry import canonical_font_id
from .lettering_export import atomic_save_image, atomic_write_bytes
from .project_service import (
    DEFAULT_ANIMA_MODEL,
    DEFAULT_BG_DEDETAIL_SETTINGS,
    DEFAULT_MOSS_MODEL,
    DEFAULT_MOSS_SETTINGS,
    _default_comfy_baseline,
    _infer_architecture,
    _read_json,
    _resolve_project_dir,
    _write_json,
    coerce_provider_id,
    get_project_config,
    load_workbench_meta,
    resolve_project_asset,
    update_project_config,
)
from .scene_store import apply_project_lettering_font

# Module-level root directory (intentionally monkeypatchable in pytest!)
STYLE_TEMPLATES_DIR: Path = Path.home() / ".mangaflow" / "style_templates"

_SAFE_ID_RE = re.compile(r"^[0-9A-Za-z][0-9A-Za-z_-]{0,95}$")

STYLE_TEMPLATE_CATEGORIES: list[dict[str, str]] = [
    {"id": "jp_bw", "label": "日漫黑白"},
    {"id": "full_color_webtoon", "label": "全彩条漫"},
    {"id": "guofeng_watercolor", "label": "国风/水彩"},
    {"id": "western_euro", "label": "欧美/欧漫"},
    {"id": "scifi_dark", "label": "科幻/暗黑"},
    {"id": "fantasy_cute", "label": "奇幻/萌系"},
]

_CATEGORY_LABEL_MAP: dict[str, str] = {c["id"]: c["label"] for c in STYLE_TEMPLATE_CATEGORIES}

_MOSS_CLIP = "qwen3.5_9b_int8_convrot.safetensors"
_MOSS_VAE = "flux2-vae.safetensors"
_ANIMA_CLIP = "qwen_3_06b_base.safetensors"
_ANIMA_VAE = "qwen_image_vae.safetensors"
_SAFE_ANIMA_MODEL = "anima_aesthetic_v11.safetensors"

# ============================================================================
# 1. Twelve Built-In Mainstream Comic & Manga Style Templates (Locked R9 Matrix)
# ============================================================================

BUILTIN_STYLE_TEMPLATES: list[dict[str, Any]] = [
    {
        "id": "shonen_bw_screentone",
        "name": "日漫黑白少年网点漫",
        "subtitle": "Jump 连载质感 · 强对比 G 笔墨线 + 65LPI 网点",
        "tagline": "纯正黑白 G 笔与毛笔墨线，实黑体块与 65LPI 商业灰阶网点，热血动作与速度线张力拉满。",
        "description": "面向少年热血、冒险战斗与王道竞技的经典日漫黑白连载画风。使用 Anima 原生零 LoRA 方案保障纯黑白零串色与高速推理。",
        "category": "jp_bw",
        "category_label": "日漫黑白",
        "is_builtin": True,
        "readonly": True,
        "badge": "Jump 经典",
        "palette": ["#0F172A", "#334155", "#94A3B8", "#F8FAFC"],
        "accent_gradient": ["#475569", "#0f172a"],
        "preview_url": "/art/preset_shonen_bw_ink.webp",
        "tags": ["黑白", "少年漫", "网点", "热血", "Anima", "零串色"],
        "best_for": ["热血战斗", "少年冒险", "运动竞技", "王道玄幻"],
        "caveats": [
            "切勿叠加彩色训练 LoRA（如 ClearAnime、Emotional_Watercolor），以免引入灰阶彩偏。",
            "已在黑盒实测中达成 VQA 100 / Style Lock 91.8，出图后可配合 65LPI 商业网点与纯黑白归一化。",
        ],
        "base_style_preset": "shonen_action_ink",
        "color_mode": "monochrome",
        "reading_direction": "rtl",
        "text_orientation": "vertical",
        "enable_pop_out": True,
        "bg_focus_strength": 0.25,
        "bg_dedetail_enabled": False,
        "is_anime_like": True,
        "provider": "comfyui",
        "architecture": "anima",
        "model": _SAFE_ANIMA_MODEL,
        "clip_name": _ANIMA_CLIP,
        "clip_device": "default",
        "vae_name": _ANIMA_VAE,
        "vae_tiled": False,
        "steps": 28,
        "cfg": 4.5,
        "sampler_name": "er_sde",
        "scheduler": "simple",
        "flow_shift": None,
        "denoise": 0.65,
        "loras": [],
        "style_prompt_natural": (
            "Authentic Japanese Weekly Shonen Jump black-and-white manga illustration drawn with energetic G-pen and brush ink outlines, "
            "bold solid black beta ink fills, crisp 65LPI halftone dot screentones, kinetic speedlines, stark high-contrast pure black ink "
            "on clean white manga paper, dynamic expressive character acting"
        ),
        "style_tags_danbooru": (
            "masterpiece, best quality, score_7, monochrome, greyscale, manga, shonen, bold ink lineart, g-pen, "
            "solid black fills, halftone screentone, high contrast, dramatic lighting, clean ink lines, dynamic angle"
        ),
        "style_negative_prompt": (
            "color, full color, chromatic tint, sepia, blue tint, red tint, spot color, watercolor wash, "
            "soft airbrush gradient, photographic bokeh, lens blur, 3d render, plastic sheen, western comic"
        ),
        "lettering_fonts": {
            "speech_font": "chill_round",
            "narration_font": "noto_serif_sc",
            "sfx_font": "smiley_sans",
        },
        "pacing_budget": {
            "chars_per_page_min": 300,
            "chars_per_page_max": 420,
            "target_chars_per_page": 350,
            "recommended_panels_per_page": "4-6 格",
        },
        "cloud_uplift": {
            "recommended": False,
            "tier": "C",
            "providers": ["comfyui"],
            "note": "本地 ComfyUI Anima + 纯黑白墨线归一化可严格锁死零色偏纯黑白，优于云端容易泛黄/偏蓝的输出。",
        },
        "recommended_downloads": [
            {
                "name": "anima-highres-aesthetic-boost.safetensors",
                "kind": "lora",
                "architecture": "anima",
                "target_dir": "ComfyUI/models/loras/Anima/画风",
                "source_url": "https://huggingface.co/circlestone-labs/Anima-Official-LoRAs/resolve/main/anima-highres-aesthetic-boost.safetensors",
                "mirror_url": "https://hf-mirror.com/circlestone-labs/Anima-Official-LoRAs/resolve/main/anima-highres-aesthetic-boost.safetensors",
                "trigger": "",
                "strength": 0.50,
                "lora_hub_id": "anima_highres_aesthetic",
                "note": "CircleStone 官方高精美学强化 LoRA：锐化 G 笔主轮廓与高分辨率细节（黑白漫建议权重 <= 0.50）。",
            },
            {
                "name": "Manga Mode [Illustrious]",
                "kind": "lora",
                "architecture": "sdxl",
                "target_dir": "ComfyUI/models/loras/SDXL/Style",
                "source_url": "https://civitai.com/models/1126750/manga-mode-illustrious",
                "trigger": "m4ng4, monochrome greyscale screentones crosshatching",
                "strength": 0.70,
                "note": "直配本机 Illustrious SDXL 底模：强化 Jump 式 65LPI 点阵网点、集中速度线与实体黑块印刷质感。",
            },
            {
                "name": "strkyyy/manga-ink-screentone",
                "kind": "lora",
                "architecture": "sdxl",
                "target_dir": "ComfyUI/models/loras/SDXL/Style",
                "source_url": "https://huggingface.co/strkyyy/manga-ink-screentone",
                "mirror_url": "https://hf-mirror.com/strkyyy/manga-ink-screentone",
                "trigger": "m4ng41nk",
                "strength": 0.75,
                "note": "HuggingFace 开源 SDXL 黑白日漫墨线+网点 LoRA，国内可通过 hf-mirror 免账号获取。",
            },
        ],
    },
    {
        "id": "seinen_detailed_monochrome",
        "name": "日漫青年写实黑白",
        "subtitle": "密集沾水笔排线 · 7.5 头身写实青年漫",
        "tagline": "硬派成熟的青年向黑白墨线，高密度钢笔交叉排线、深沉明暗与精密建筑质感。",
        "description": "适合悬疑推理、历史战争、暗黑奇幻与写实罪案题材。不挂二次元萌系 Anime LoRA，保持成熟写实的骨骼结构与深邃影调。",
        "category": "jp_bw",
        "category_label": "日漫黑白",
        "is_builtin": True,
        "readonly": True,
        "badge": "硬派青年",
        "palette": ["#111827", "#374151", "#6B7280", "#E5E7EB"],
        "accent_gradient": ["#1f2937", "#030712"],
        "preview_url": "",
        "tags": ["黑白", "青年漫", "写实", "密集排线", "悬疑", "MOSS"],
        "best_for": ["硬派悬疑", "历史战争", "暗黑奇幻", "写实职场/罪案"],
        "caveats": [
            "刻意省略 MOSS-Image-Anime-LoRA-ComfyUI，防止人物变大眼萌化，锁定成熟 7.5 头身写实比例。",
            "细节滑块设正值 (+0.35) 以强化织物纹理、石墙风化与沾水笔密集排线。",
        ],
        "base_style_preset": "seinen_gritty_realistic",
        "color_mode": "monochrome",
        "reading_direction": "rtl",
        "text_orientation": "vertical",
        "enable_pop_out": True,
        "bg_focus_strength": 0.20,
        "bg_dedetail_enabled": False,
        "is_anime_like": True,
        "provider": "comfyui",
        "architecture": "moss_image",
        "model": DEFAULT_MOSS_MODEL,
        "clip_name": _MOSS_CLIP,
        "clip_device": "default",
        "vae_name": _MOSS_VAE,
        "vae_tiled": False,
        "steps": 36,
        "cfg": 3.2,
        "sampler_name": "euler",
        "scheduler": "simple",
        "flow_shift": 5.0,
        "denoise": 0.65,
        "loras": [
            {
                "name": r"MOSS\Style\moss_context_detaile_tweaker_20261018_rank2.safetensors",
                "strength": 0.35,
                "enabled": True,
                "role": "detail_boost",
            }
        ],
        "style_prompt_natural": (
            "Prestige Japanese seinen black-and-white manga illustration in mature realistic editorial ink tradition, "
            "grounded 7.5-head anatomical proportions with sharp realistic bone structure and restrained eyes, dense intricate "
            "dip-pen cross-hatching, weathered cloth and architectural stone textures, deep chiaroscuro ink shadows, "
            "crisp white paper rim highlights, subtle fine-grain grayscale screentone"
        ),
        "style_tags_danbooru": (
            "masterpiece, best quality, monochrome, greyscale, seinen, manga, realistic proportions, intricate crosshatching, "
            "dense ink hatching, dip pen, heavy shadows, chiaroscuro, detailed background, gritty texture, high contrast"
        ),
        "style_negative_prompt": (
            "color, full color, colored, sepia, chromatic tint, chibi, oversized moe eyes, glossy anime highlights, "
            "soft airbrush, pastel, 3d render, plastic skin, blurred background, flat cartoon"
        ),
        "lettering_fonts": {
            "speech_font": "noto_sans_sc",
            "narration_font": "noto_serif_sc",
            "sfx_font": "smiley_sans",
        },
        "pacing_budget": {
            "chars_per_page_min": 280,
            "chars_per_page_max": 420,
            "target_chars_per_page": 350,
            "recommended_panels_per_page": "3-5 格",
        },
        "cloud_uplift": {
            "recommended": False,
            "tier": "C",
            "providers": ["comfyui"],
            "note": "本地 MOSS-Image + 正权重细节滑块配合墨线归一化，排线细密且严格零色偏。",
        },
        "recommended_downloads": [
            {
                "name": "OmarDogan_MOSS_byKonan.safetensors",
                "kind": "lora",
                "architecture": "moss_image",
                "target_dir": "ComfyUI/models/loras/MOSS/Style",
                "source_url": "https://civitai.com/api/download/models/3466600",
                "trigger": "Traditional Copic marker style, inking, bold shading.",
                "strength": 0.45,
                "lora_hub_id": "civitai_moss_copic_inking",
                "note": "强化 MOSS 传统钢笔墨线张力与硬派体块阴影，搭配黑白词可显著提升青年写实漫的笔锋力度。",
            },
            {
                "name": "strkyyy/manga-ink-screentone",
                "kind": "lora",
                "architecture": "sdxl",
                "target_dir": "ComfyUI/models/loras/SDXL/Style",
                "source_url": "https://huggingface.co/strkyyy/manga-ink-screentone",
                "mirror_url": "https://hf-mirror.com/strkyyy/manga-ink-screentone",
                "trigger": "m4ng41nk",
                "strength": 0.65,
                "note": "搭配 Illustrious SDXL 使用，赋予沾水笔密集排线与高反差明暗压迫感。",
            },
            {
                "name": "Laxhar/noobai-XL-1.0",
                "kind": "checkpoint",
                "architecture": "sdxl",
                "target_dir": "ComfyUI/models/checkpoints",
                "source_url": "https://huggingface.co/Laxhar/noobai-XL-1.0",
                "mirror_url": "https://hf-mirror.com/Laxhar/noobai-XL-1.0",
                "trigger": "",
                "strength": None,
                "note": "社区口碑极高的 SDXL/Illustrious 升级底模，对复杂青年漫建筑透视与硬派写实人物骨骼控制出色。",
            },
        ],
    },
    {
        "id": "healing_watercolor_moss",
        "name": "剧场版治愈手绘水彩全彩",
        "subtitle": "MOSS 双 LoRA + BiRefNet 护人背景留白",
        "tagline": "像剧场版动画绘本一样的温润手绘水彩，人物精致清透、背景克制虚化留白，零塑料感。",
        "description": "商业实测 VQA 100 / Style Lock 96.8 的新手首选画风。以轻权重 Anime LoRA 稳固五官线稿，叠配情感水彩 LoRA 注入纸纹光晕。",
        "category": "guofeng_watercolor",
        "category_label": "国风/水彩",
        "is_builtin": True,
        "readonly": True,
        "badge": "新手首选 · 商业验证",
        "palette": ["#F59E0B", "#FDE68A", "#93C5FD", "#FCE7F3"],
        "accent_gradient": ["#f59e0b", "#ec4899"],
        "preview_url": "/art/preset_anime_watercolor.webp",
        "tags": ["全彩", "水彩", "治愈", "绘本", "MOSS", "新手推荐"],
        "best_for": ["温情科幻", "治愈日常", "青春恋爱", "剧场版绘本全彩"],
        "caveats": [
            "建议保持 Emotional_Watercolor_Moss 权重 <= 0.48，避免高亮场景泛白触发高光洗白预警。",
            "已默认开启 BiRefNet 前景像素无损保护的背景减细节，突出人物五官与眼神戏。",
        ],
        "base_style_preset": "watercolor_shojo",
        "color_mode": "watercolor",
        "reading_direction": "rtl",
        "text_orientation": "vertical",
        "enable_pop_out": True,
        "bg_focus_strength": 0.45,
        "bg_dedetail_enabled": True,
        "is_anime_like": True,
        "provider": "comfyui",
        "architecture": "moss_image",
        "model": DEFAULT_MOSS_MODEL,
        "clip_name": _MOSS_CLIP,
        "clip_device": "default",
        "vae_name": _MOSS_VAE,
        "vae_tiled": False,
        "steps": 36,
        "cfg": 3.0,
        "sampler_name": "euler",
        "scheduler": "simple",
        "flow_shift": 5.0,
        "denoise": 0.65,
        "loras": [
            {
                "name": r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors",
                "strength": 0.38,
                "enabled": True,
                "role": "style",
            },
            {
                "name": r"MOSS\Style\Emotional_Watercolor_Moss.safetensors",
                "strength": 0.42,
                "enabled": True,
                "role": "medium",
            },
        ],
        "style_prompt_natural": (
            "Refined theatrical hand-drawn full-color Japanese anime picture-book illustration, delicate thin dark-sepia "
            "G-pen ink outlines, luminous transparent watercolor and gouache washes with subtle cold-press paper grain, "
            "warm sunlit rim lighting and gentle atmospheric perspective, softly simplified serene backgrounds framing crisp expressive characters"
        ),
        "style_tags_danbooru": (
            "masterpiece, best quality, watercolor (medium), traditional media, hand-drawn anime, delicate ink lineart, "
            "soft natural lighting, warm sunlight, gouache background, subtle paper texture, atmospheric depth, cel-watercolor shading"
        ),
        "style_negative_prompt": (
            "monochrome, greyscale, harsh neon glow, plastic 3d render, cgi, photorealistic pores, oily digital airbrush, "
            "heavy black shadow blocks, overly cluttered noisy background, flat cheap vector"
        ),
        "lettering_fonts": {
            "speech_font": "chill_round",
            "narration_font": "lxgw_wenkai",
            "sfx_font": "smiley_sans",
        },
        "pacing_budget": {
            "chars_per_page_min": 300,
            "chars_per_page_max": 450,
            "target_chars_per_page": 380,
            "recommended_panels_per_page": "3-5 格",
        },
        "cloud_uplift": {
            "recommended": False,
            "tier": "B",
            "providers": ["gemini", "openai"],
            "note": "本地 MOSS 双 LoRA 已实测达标且支持 CharRef 跨话锁脸；无本地 GPU 时也可用云端 API 直接驱动 Track A 水彩提示词。",
        },
        "recommended_downloads": [
            {
                "name": "ghibli_style_moss.safetensors",
                "kind": "lora",
                "architecture": "moss_image",
                "target_dir": "ComfyUI/models/loras/MOSS/Style",
                "source_url": "https://civitai.com/api/download/models/3459466",
                "trigger": "ghibli style",
                "strength": 0.48,
                "lora_hub_id": "civitai_moss_ghibli",
                "note": "经典吉卜力手绘水彩赛璐璐画风：与 Emotional_Watercolor (0.30) 轻叠即可解锁浓郁生活气息与手绘云天。",
            },
            {
                "name": "MOSS-Image-Base_NausicaaGhibli_v3.safetensors",
                "kind": "lora",
                "architecture": "moss_image",
                "target_dir": "ComfyUI/models/loras/MOSS/Style",
                "source_url": "https://huggingface.co/ai-characters/Nausicaa-Ghibli_for_MOSS-Image-Base/resolve/main/MOSS-Image-Base_LoRa_by-AI_Characters_STYLE_NausicaaGhibli_v3_TRIGGER%24anime%24.safetensors",
                "mirror_url": "https://hf-mirror.com/ai-characters/Nausicaa-Ghibli_for_MOSS-Image-Base/resolve/main/MOSS-Image-Base_LoRa_by-AI_Characters_STYLE_NausicaaGhibli_v3_TRIGGER%24anime%24.safetensors",
                "trigger": "anime",
                "strength": 0.45,
                "lora_hub_id": "moss_nausicaa_ghibli",
                "note": "HuggingFace 开源 80–90 年代手绘水彩赛璐璐 LoRA，轻权重 0.45 显著增强纸面颗粒与怀旧剧场氛围。",
            },
        ],
    },
    {
        "id": "modern_webtoon_strip",
        "name": "现代商业全彩条漫 / 韩漫",
        "subtitle": "清爽赛璐珞平涂 · 横排手机长条漫爆款",
        "tagline": "高饱和清透商业赛璐珞画风，利落数字笔线与通透明亮肤色，无缝衔接手机竖屏连载。",
        "description": "面向都市甜宠、校园青春、重生逆袭与手机滑屏连载的全彩条漫主力模板（实测 VQA 100 / Style Lock 96.3）。",
        "category": "full_color_webtoon",
        "category_label": "全彩条漫",
        "is_builtin": True,
        "readonly": True,
        "badge": "条漫爆款",
        "palette": ["#8B5CF6", "#EC4899", "#38BDF8", "#F8FAFC"],
        "accent_gradient": ["#8b5cf6", "#ec4899"],
        "preview_url": "/art/preset_webtoon_color.webp",
        "tags": ["全彩", "条漫", "韩漫", "都市", "甜宠", "MOSS"],
        "best_for": ["现代都市", "甜宠恋爱", "校园青春", "重生逆袭", "手机竖屏条漫"],
        "caveats": [
            "MOSS-Image-Anime-LoRA-ComfyUI 建议控制在 0.38–0.45，既保持清爽商业赛璐珞，又保留男性角色利落下颌线。",
            "自动配置左到右横排气泡，成稿后可直接一键导出 800px 手机条漫长图 PNG。",
        ],
        "base_style_preset": "webtoon_color",
        "color_mode": "full_color",
        "reading_direction": "ltr",
        "text_orientation": "horizontal",
        "enable_pop_out": True,
        "bg_focus_strength": 0.50,
        "bg_dedetail_enabled": False,
        "is_anime_like": True,
        "provider": "comfyui",
        "architecture": "moss_image",
        "model": DEFAULT_MOSS_MODEL,
        "clip_name": _MOSS_CLIP,
        "clip_device": "default",
        "vae_name": _MOSS_VAE,
        "vae_tiled": False,
        "steps": 32,
        "cfg": 3.0,
        "sampler_name": "euler",
        "scheduler": "simple",
        "flow_shift": 5.0,
        "denoise": 0.65,
        "loras": [
            {
                "name": r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors",
                "strength": 0.42,
                "enabled": True,
                "role": "style",
            }
        ],
        "style_prompt_natural": (
            "High-end modern commercial Korean webtoon and Chinese full-color digital manhua artwork, sleek color-modulated "
            "digital pen lineart with crisp variable line weight, polished hybrid cel shading with hard primary shadows and "
            "subtle soft cheek and fabric gradients, bright luminous editorial color palette, clear foreground-vs-background "
            "value separation, refined stylish contemporary character beauty"
        ),
        "style_tags_danbooru": (
            "masterpiece, best quality, webtoon, manhwa, full color, clean sharp digital lineart, hybrid cel shading, "
            "vibrant editorial colors, luminous rim lighting, glossy anime eyes, polished commercial art, stylish contemporary fashion"
        ),
        "style_negative_prompt": (
            "monochrome, greyscale, rough sketch, muddy brown shadows, flat dull colors, messy crosshatching, "
            "vintage 1980s grain, 3d cgi render, western superhero proportions, distorted anatomy"
        ),
        "lettering_fonts": {
            "speech_font": "chill_round",
            "narration_font": "lxgw_wenkai",
            "sfx_font": "smiley_sans",
        },
        "pacing_budget": {
            "chars_per_page_min": 300,
            "chars_per_page_max": 450,
            "target_chars_per_page": 360,
            "recommended_panels_per_page": "3-5 格",
        },
        "cloud_uplift": {
            "recommended": False,
            "tier": "B",
            "providers": ["gemini", "openai"],
            "note": "本地 MOSS-Image 表现极稳且成本为零；若需轻度柔光韩漫质感，可选装下方 Softglow 或 Manhwa LoRA。",
        },
        "recommended_downloads": [
            {
                "name": "Moss_style_softglow_V2.safetensors",
                "kind": "lora",
                "architecture": "moss_image",
                "target_dir": "ComfyUI/models/loras/MOSS/Style",
                "source_url": "https://civitai.com/api/download/models/3509469",
                "trigger": "@softglow_anime",
                "strength": 0.35,
                "lora_hub_id": "civitai_moss_softglow",
                "note": "与 MOSS-Image-Anime-LoRA (0.35) 叠用，注入商业条漫特有的清透柔光肤质与发丝空气感边缘光。",
            },
            {
                "name": "Manhwa/Webtoon Style - Illustrious XL / Anima",
                "kind": "lora",
                "architecture": "anima",
                "target_dir": "ComfyUI/models/loras/Anima/画风",
                "source_url": "https://civitai.com/models/888517/manhwawebtoon-style-illustrious-xl-anima",
                "trigger": "manhwa, webtoon",
                "strength": 0.65,
                "note": "提供 Anima 与 Illustrious XL 双版本：专攻现代韩漫俊美头身比、精致渐变赛璐璐与高亮度条漫配色。",
            },
            {
                "name": "Korean Manhwa / Webtoon Style LoRA",
                "kind": "lora",
                "architecture": "sdxl",
                "target_dir": "ComfyUI/models/loras/SDXL/Style",
                "source_url": "https://civitai.com/models/972102/korean-manhwa-webtoon-style-lora-2025",
                "trigger": "manhwa style",
                "strength": 0.65,
                "note": "搭配 Illustrious SDXL 强化现代都市/大女主韩漫的锐利冷白光影与时尚服装质感。",
            },
        ],
    },
    {
        "id": "guofeng_ink_wash",
        "name": "国风古风武侠 / 仙侠水墨厚彩",
        "subtitle": "彩墨勾线 + 宣纸水墨晕染 · 东方意境",
        "tagline": "飘逸彩线与宣纸墨韵相融，朱砂青绿岩彩点缀留白山雾，搭配霞鹜文楷尽显古风武侠韵味。",
        "description": "面向古风武侠、东方仙侠、志怪传奇与江湖权谋。使用 Colorful_Line_Art + Emotional_Watercolor 组合避开日系校园赛璐璐刻板感。",
        "category": "guofeng_watercolor",
        "category_label": "国风/水彩",
        "is_builtin": True,
        "readonly": True,
        "badge": "东方美学",
        "palette": ["#0F766E", "#DC2626", "#D97706", "#F5F5F4"],
        "accent_gradient": ["#10b981", "#0f766e"],
        "preview_url": "/art/preset_guofeng_ink.webp",
        "tags": ["国风", "古风", "武侠", "仙侠", "水墨", "MOSS"],
        "best_for": ["古风武侠", "东方仙侠", "历史传奇", "国风志怪", "江湖权谋"],
        "caveats": [
            "优先使用 Colorful_Line_Art_MOSS + Emotional_Watercolor_Moss，避免重权重 Anime LoRA 把汉服袍袖与山水意境拉回普通日系校园风。",
            "对白与旁白自动匹配免费商用「霞鹜文楷」书卷楷体。",
        ],
        "base_style_preset": "guofeng_ink_wash",
        "color_mode": "ink_wash",
        "reading_direction": "ltr",
        "text_orientation": "vertical",
        "enable_pop_out": True,
        "bg_focus_strength": 0.40,
        "bg_dedetail_enabled": True,
        "is_anime_like": True,
        "provider": "comfyui",
        "architecture": "moss_image",
        "model": DEFAULT_MOSS_MODEL,
        "clip_name": _MOSS_CLIP,
        "clip_device": "default",
        "vae_name": _MOSS_VAE,
        "vae_tiled": False,
        "steps": 34,
        "cfg": 3.0,
        "sampler_name": "euler",
        "scheduler": "simple",
        "flow_shift": 5.0,
        "denoise": 0.65,
        "loras": [
            {
                "name": r"MOSS\Style\Colorful_Line_Art_MOSS.safetensors",
                "strength": 0.42,
                "enabled": True,
                "role": "lineart",
                "trigger": "Colorful Line Art",
            },
            {
                "name": r"MOSS\Style\Emotional_Watercolor_Moss.safetensors",
                "strength": 0.38,
                "enabled": True,
                "role": "medium",
            },
        ],
        "style_prompt_natural": (
            "Colorful Line Art. Masterwork Chinese Guofeng wuxia and xianxia comic illustration, expressive calligraphic "
            "ink-brush outlines with variable dry-brush stroke weight, flowing xuan-paper ink wash gradients layered with "
            "restrained mineral cinnabar red, celadon jade, indigo, and antique gold pigments, ethereal misty mountain "
            "negative space, billowing silk hanfu robes and poetic Eastern atmospheric lighting"
        ),
        "style_tags_danbooru": (
            "masterpiece, best quality, guofeng, chinese ink painting, sumi-e, watercolor (medium), ink (medium), "
            "calligraphic lineart, traditional media, hanfu, xianxia, wuxia, mineral pigments, cinnabar and jade palette, "
            "misty landscape, flowing silk"
        ),
        "style_negative_prompt": (
            "neon cyberpunk, plastic 3d render, glossy mobile game 3d, western cartoon, modern streetwear, "
            "school uniform, harsh flat vector, messy digital noise"
        ),
        "lettering_fonts": {
            "speech_font": "lxgw_wenkai",
            "narration_font": "lxgw_wenkai",
            "sfx_font": "smiley_sans",
        },
        "pacing_budget": {
            "chars_per_page_min": 300,
            "chars_per_page_max": 440,
            "target_chars_per_page": 370,
            "recommended_panels_per_page": "3-5 格",
        },
        "cloud_uplift": {
            "recommended": True,
            "tier": "A",
            "providers": ["gemini", "openai"],
            "note": "追求极致传统宣纸写意水墨与枯笔飞白时，可下载下方 Mo-hua LoRA，或直接切换云端 Nano Banana / GPT Image 驱动 Track A 提示词零下载直出。",
        },
        "recommended_downloads": [
            {
                "name": "Mo-hua | Chinese Ink Wash Style (Illustrious)",
                "kind": "lora",
                "architecture": "sdxl",
                "target_dir": "ComfyUI/models/loras/SDXL/Style",
                "source_url": "https://civitai.com/models/772412",
                "trigger": "chinese ink wash, traditional media, sumi-e",
                "strength": 0.70,
                "note": "国风写意质变升级：直连 Illustrious SDXL 底模，强力呈现真实的宣纸洇墨、浓淡飞白与写意山水气韵。",
            },
            {
                "name": "MOSS-Image-Gouache-LoRA-ComfyUI.safetensors",
                "kind": "lora",
                "architecture": "moss_image",
                "target_dir": "ComfyUI/models/loras/MOSS/Style",
                "source_url": "https://huggingface.co/axiomofmind/Moss-image-gouache-lora/resolve/main/MOSS-Image-Gouache-LoRA-ComfyUI.safetensors",
                "mirror_url": "https://hf-mirror.com/axiomofmind/Moss-image-gouache-lora/resolve/main/MOSS-Image-Gouache-LoRA-ComfyUI.safetensors",
                "trigger": "moss_vgouache_style",
                "strength": 0.35,
                "lora_hub_id": "moss_gouache_handdrawn",
                "note": "在 MOSS 上轻叠 0.30–0.38 可把透明水彩转为青绿岩彩/敦煌矿物质厚彩肌理，适合重彩仙侠志怪。",
            },
        ],
    },
    {
        "id": "retro_90s_cel_anime",
        "name": "复古 90 年代赛璐珞动画漫",
        "subtitle": "干笔手绘墨线 + 35mm 怀旧赛璐璐色温",
        "tagline": "干爽平涂二阶赛璐璐与复古水粉黄昏天空，去除现代油腻数字高光，重现 90 年代经典 OVA 质感。",
        "description": "利用本机 dayama_MOSS_LoKr_v2 干笔平涂 + 细节精简滑块 (-0.45) 削弱当代油腻高光；可选下载 90s-anime-aesthetic 专版进一步拉满胶片微晕。",
        "category": "full_color_webtoon",
        "category_label": "全彩条漫",
        "is_builtin": True,
        "readonly": True,
        "badge": "怀旧胶片",
        "palette": ["#EA580C", "#0284C7", "#FCD34D", "#1E293B"],
        "accent_gradient": ["#ea580c", "#2563eb"],
        "preview_url": "",
        "tags": ["90年代", "复古", "赛璐璐", "怀旧", "OVA", "MOSS"],
        "best_for": ["复古都市", "怀旧校园", "经典 OVA 冒险", "热血青春回忆"],
        "caveats": [
            "dayama_MOSS_LoKr_v2 属于 LoKr 结构，权重务必控制在 0.40–0.52 以内，避免超过 0.60 覆盖 CharRef 角色脸型。",
            "细节滑块设 -0.45 用于抑制现代过曝发丝杂光，回归干爽两阶手绘赛璐璐。",
        ],
        "base_style_preset": "retro_90s_anime",
        "color_mode": "full_color",
        "reading_direction": "rtl",
        "text_orientation": "vertical",
        "enable_pop_out": True,
        "bg_focus_strength": 0.45,
        "bg_dedetail_enabled": True,
        "is_anime_like": True,
        "provider": "comfyui",
        "architecture": "moss_image",
        "model": DEFAULT_MOSS_MODEL,
        "clip_name": _MOSS_CLIP,
        "clip_device": "default",
        "vae_name": _MOSS_VAE,
        "vae_tiled": False,
        "steps": 34,
        "cfg": 3.0,
        "sampler_name": "euler",
        "scheduler": "simple",
        "flow_shift": 5.0,
        "denoise": 0.65,
        "loras": [
            {
                "name": r"MOSS\Style\dayama_MOSS_LoKr_v2.safetensors",
                "strength": 0.46,
                "enabled": True,
                "role": "style",
                "trigger": "@dayama",
            },
            {
                "name": r"MOSS\Style\moss_context_detaile_tweaker_20261018_rank2.safetensors",
                "strength": -0.45,
                "enabled": True,
                "role": "simplify_cel",
            },
        ],
        "style_prompt_natural": (
            "@dayama. Authentic 1990s hand-painted Japanese cel anime theatrical film still style, crisp hand-inked dark "
            "outlines with subtle organic pen taper, clean flat two-tone cel shading with sharp angular hair highlights, "
            "richly painted vintage gouache skies and urban twilight backgrounds, subtle 35mm film grain and gentle nostalgic "
            "halation glow, classic sleek 90s anime proportions"
        ),
        "style_tags_danbooru": (
            "masterpiece, best quality, 1990s (style), retro artstyle, vintage anime, cel shading, hand-inked lineart, "
            "painted gouache background, subtle film grain, warm nostalgic twilight, sharp angular hair shadows, classic anime aesthetic"
        ),
        "style_negative_prompt": (
            "modern glossy webtoon, 3d cgi render, unreal engine, overly airbrushed skin, heavy specular plastic sheen, "
            "lens flare spam, monochrome, chibi, messy digital painting"
        ),
        "lettering_fonts": {
            "speech_font": "chill_round",
            "narration_font": "noto_serif_sc",
            "sfx_font": "smiley_sans",
        },
        "pacing_budget": {
            "chars_per_page_min": 300,
            "chars_per_page_max": 440,
            "target_chars_per_page": 370,
            "recommended_panels_per_page": "3-5 格",
        },
        "cloud_uplift": {
            "recommended": False,
            "tier": "B",
            "providers": ["gemini", "openai"],
            "note": "本机 dayama LoKr + 细节滑块已具备鲜明复古手绘感；下载下方 90s-anime-aesthetic 专版可进一步拉满 35mm 赛璐璐质感。",
        },
        "recommended_downloads": [
            {
                "name": "90s-anime-aesthetic-moss-image-sft-epoch-06.safetensors",
                "kind": "lora",
                "architecture": "moss_image",
                "target_dir": "ComfyUI/models/loras/MOSS/Style",
                "source_url": "https://civitai.com/api/download/models/3473903",
                "trigger": "90s_anime_aesthetic",
                "strength": 0.58,
                "lora_hub_id": "civitai_moss_90s_aesthetic",
                "note": "90 年代赛璐璐质变升级：1.5 万+下载的 MOSS-SFT 专版，精准还原 90s OVA 尖角发丝高光、手绘水粉黄昏与微晕颗粒。",
            },
            {
                "name": "90s-anime-melancholy-moss-image-sft-epoch-01.safetensors",
                "kind": "lora",
                "architecture": "moss_image",
                "target_dir": "ComfyUI/models/loras/MOSS/Style",
                "source_url": "https://civitai.com/api/download/models/3473876",
                "trigger": "90s_melancholy",
                "strength": 0.60,
                "lora_hub_id": "civitai_moss_90s_melancholy",
                "note": "偏忧郁文艺与怀旧胶片调性的 MOSS-SFT 专版，适合校园回忆与物哀科幻剧情。",
            },
        ],
    },
    {
        "id": "american_superhero_comic",
        "name": "欧美漫威/DC 超级英雄美漫",
        "subtitle": "重墨体块阴影 + 硬派解剖排线 · 美漫全彩",
        "tagline": "粗犷有力的美式毛笔重墨阴影（Ink Spotting）、英雄级肌肉解剖排线与高饱和漫画分色。",
        "description": "专为超级英雄、美式动作特工与硬派都市异能打造。主动关闭日漫 Anime LoRA 与日漫负向防线（is_anime_like=False），避免画面滑回日系二次元。",
        "category": "western_euro",
        "category_label": "欧美/欧漫",
        "is_builtin": True,
        "readonly": True,
        "badge": "美漫硬派",
        "palette": ["#DC2626", "#1D4ED8", "#FACC15", "#09090B"],
        "accent_gradient": ["#dc2626", "#1d4ed8"],
        "preview_url": "",
        "tags": ["美漫", "超级英雄", "漫威", "DC", "重墨", "横排"],
        "best_for": ["超级英雄", "美式硬派动作", "科幻特工", "美漫风都市异能"],
        "caveats": [
            "严禁叠加 MOSS-Image-Anime-LoRA-ComfyUI，否则会把美式硬朗五官和重墨阴影拉回日系大眼画风。",
            "已自动标记 is_anime_like=False，防止 Style Lock 负向词误伤美漫重排线与体块阴影。",
        ],
        "base_style_preset": "american_superhero_comic",
        "color_mode": "full_color",
        "reading_direction": "ltr",
        "text_orientation": "horizontal",
        "enable_pop_out": True,
        "bg_focus_strength": 0.35,
        "bg_dedetail_enabled": False,
        "is_anime_like": False,
        "provider": "comfyui",
        "architecture": "moss_image",
        "model": DEFAULT_MOSS_MODEL,
        "clip_name": _MOSS_CLIP,
        "clip_device": "default",
        "vae_name": _MOSS_VAE,
        "vae_tiled": False,
        "steps": 34,
        "cfg": 3.4,
        "sampler_name": "euler",
        "scheduler": "simple",
        "flow_shift": 5.0,
        "denoise": 0.65,
        "loras": [
            {
                "name": r"MOSS\Style\moss_context_detaile_tweaker_20261018_rank2.safetensors",
                "strength": 0.35,
                "enabled": True,
                "role": "detail_boost",
            }
        ],
        "style_prompt_natural": (
            "Modern prestige American superhero single full-bleed panel graphic novel artwork in the visual tradition of Marvel and DC flagship issues, "
            "bold dynamic brush-and-quill black ink spotting with heavy dramatic chiaroscuro shadow blocks, crisp anatomical ink "
            "cross-hatching across heroic muscular and athletic proportions, dramatic low-angle kinetic foreshortening, punchy "
            "saturated editorial color grading with rim-lit highlights and subtle halftone print texture"
        ),
        "style_tags_danbooru": (
            "masterpiece, best quality, western comic (style), american comic (style), comic book, bold ink outlines, "
            "heavy black shadows, ink spotting, crosshatching, heroic muscular anatomy, dramatic foreshortening, "
            "vibrant comic coloring, chiaroscuro lighting"
        ),
        "style_negative_prompt": (
            "japanese anime, moe, kawaii, chibi, oversized anime eyes, pastel shojo, soft watercolor wash, "
            "flat lifeless vector, 3d cgi toy render, blurry soft focus"
        ),
        "lettering_fonts": {
            "speech_font": "smiley_sans",
            "narration_font": "noto_sans_sc",
            "sfx_font": "smiley_sans",
        },
        "pacing_budget": {
            "chars_per_page_min": 260,
            "chars_per_page_max": 380,
            "target_chars_per_page": 320,
            "recommended_panels_per_page": "4-5 格",
        },
        "cloud_uplift": {
            "recommended": True,
            "tier": "A",
            "providers": ["gemini", "openai"],
            "note": "美漫强推升级路径：可下载 OmarDogan / Western Comic LoRA，或直接切换云端 Nano Banana / GPT Image 零下载获得纯正漫威/DC 重墨画风。",
        },
        "recommended_downloads": [
            {
                "name": "OmarDogan_MOSS_byKonan.safetensors",
                "kind": "lora",
                "architecture": "moss_image",
                "target_dir": "ComfyUI/models/loras/MOSS/Style",
                "source_url": "https://civitai.com/api/download/models/3466600",
                "trigger": "Traditional Copic marker style, inking, bold shading.",
                "strength": 0.55,
                "lora_hub_id": "civitai_moss_copic_inking",
                "note": "MOSS 美漫质变升级：北美知名漫画墨线与马克笔硬派体块上色，显著强化美式重墨阴影与动态张力。",
            },
            {
                "name": "Western Comic Style (Zessica — Illustrious)",
                "kind": "lora",
                "architecture": "sdxl",
                "target_dir": "ComfyUI/models/loras/SDXL/Style",
                "source_url": "https://civitai.com/models/1271181",
                "trigger": "western comic",
                "strength": 0.75,
                "note": "直连 Illustrious SDXL 底模，彻底扭转二次元面部先验，输出纯正漫威/DC 硬派美漫线稿与印刷质感。",
            },
            {
                "name": "mossloras/moss-image-lora-archive",
                "kind": "lora",
                "architecture": "moss_image",
                "target_dir": "ComfyUI/models/loras/MOSS/Style",
                "source_url": "https://huggingface.co/mossloras/moss-image-lora-archive",
                "mirror_url": "https://hf-mirror.com/mossloras/moss-image-lora-archive",
                "trigger": "",
                "strength": 0.55,
                "note": "HuggingFace 社区维护的 MOSS-Image 风格 LoRA 归档库（含 Western Comic 权重索引），支持国内镜像浏览下载。",
            },
        ],
    },
    {
        "id": "franco_belgian_ligne_claire",
        "name": "欧漫/法漫清线风",
        "subtitle": "等粗流畅黑线 + 哑光平面色块 · 法比清线",
        "tagline": "埃尔热/莫比乌斯传统法比清线（Ligne Claire）：等宽连贯轮廓线、精密建筑透视与干爽哑光平涂。",
        "description": "适合环球冒险、古典侦探、复古公路旅行与建筑图文小说。通过 -0.65 细节精简滑块彻底剥离喷枪渐变与杂乱排线。",
        "category": "western_euro",
        "category_label": "欧美/欧漫",
        "is_builtin": True,
        "readonly": True,
        "badge": "清线欧漫",
        "palette": ["#2563EB", "#EAB308", "#D97706", "#FEF3C7"],
        "accent_gradient": ["#0ea5e9", "#eab308"],
        "preview_url": "",
        "tags": ["欧漫", "法漫", "清线", "Ligne Claire", "平涂", "冒险"],
        "best_for": ["环球冒险", "侦探推理", "复古公路旅行", "建筑/历史图文小说"],
        "caveats": [
            "严禁叠加 Anime LoRA，已自动标记 is_anime_like=False；细节滑块设 -0.65 用于消除喷枪渐变和密集排线，突出干爽等粗黑线。",
        ],
        "base_style_preset": "franco_belgian_ligne_claire",
        "color_mode": "full_color",
        "reading_direction": "ltr",
        "text_orientation": "horizontal",
        "enable_pop_out": False,
        "bg_focus_strength": 0.15,
        "bg_dedetail_enabled": False,
        "is_anime_like": False,
        "provider": "comfyui",
        "architecture": "moss_image",
        "model": DEFAULT_MOSS_MODEL,
        "clip_name": _MOSS_CLIP,
        "clip_device": "default",
        "vae_name": _MOSS_VAE,
        "vae_tiled": False,
        "steps": 32,
        "cfg": 3.2,
        "sampler_name": "euler",
        "scheduler": "simple",
        "flow_shift": 5.0,
        "denoise": 0.65,
        "loras": [
            {
                "name": r"MOSS\Style\moss_context_detaile_tweaker_20261018_rank2.safetensors",
                "strength": -0.65,
                "enabled": True,
                "role": "simplify_clean_line",
            }
        ],
        "style_prompt_natural": (
            "Classic Franco-Belgian Bande Dessinee Ligne Claire graphic novel artwork, crisp continuous uniform-weight black "
            "ink contour lines of equal thickness throughout characters and architecture, meticulously drafted European urban "
            "and landscape perspective, harmonious flat matte editorial color blocks with clean sunlit daylight planes, "
            "minimal simple flat shadows and crisp matte paper finish"
        ),
        "style_tags_danbooru": (
            "masterpiece, best quality, ligne claire, franco-belgian comic, bande dessinee, uniform bold black outline, "
            "clean lineart, flat color, matte editorial palette, architectural precision, clear daylight, graphic novel illustration"
        ),
        "style_negative_prompt": (
            "heavy crosshatching, airbrush gradient, glossy anime highlights, photorealistic, 3d cgi render, neon bloom, "
            "dramatic noir black blobs, sketchy rough lines, painterly brushstrokes, moe anime eyes"
        ),
        "lettering_fonts": {
            "speech_font": "noto_sans_sc",
            "narration_font": "lxgw_wenkai",
            "sfx_font": "smiley_sans",
        },
        "pacing_budget": {
            "chars_per_page_min": 280,
            "chars_per_page_max": 400,
            "target_chars_per_page": 340,
            "recommended_panels_per_page": "4-6 格",
        },
        "cloud_uplift": {
            "recommended": True,
            "tier": "A",
            "providers": ["gemini", "openai"],
            "note": "欧漫清线强推升级路径：下载 MOSS Gouache 或 Rogue Ligne Claire LoRA，或用云端 API 驱动 Track A 提示词零下载产出埃尔热级法比清线。",
        },
        "recommended_downloads": [
            {
                "name": "MOSS-Image-Gouache-LoRA-ComfyUI.safetensors",
                "kind": "lora",
                "architecture": "moss_image",
                "target_dir": "ComfyUI/models/loras/MOSS/Style",
                "source_url": "https://huggingface.co/axiomofmind/Moss-image-gouache-lora/resolve/main/MOSS-Image-Gouache-LoRA-ComfyUI.safetensors",
                "mirror_url": "https://hf-mirror.com/axiomofmind/Moss-image-gouache-lora/resolve/main/MOSS-Image-Gouache-LoRA-ComfyUI.safetensors",
                "trigger": "moss_vgouache_style",
                "strength": 0.50,
                "lora_hub_id": "moss_gouache_handdrawn",
                "note": "MOSS 欧漫质变升级：欧风哑光扁平水粉色块，叠配本机细节精简滑块 -0.55 实现法比清线干爽平面印刷感。",
            },
            {
                "name": "Rogue Ligne Claire Comic Book Illustrator",
                "kind": "lora",
                "architecture": "sdxl",
                "target_dir": "ComfyUI/models/loras/SDXL/Style",
                "source_url": "https://civitai.com/models/894986",
                "trigger": "ligne claire, comic book illustration",
                "strength": 0.75,
                "note": "清线欧漫标杆 LoRA（直连 Illustrious/SDXL），强制等粗黑线、零喷枪渐变与精密欧式建筑透视。",
            },
            {
                "name": "alvdansen/archfey_anime",
                "kind": "lora",
                "architecture": "sdxl",
                "target_dir": "ComfyUI/models/loras/SDXL/Style",
                "source_url": "https://huggingface.co/alvdansen/archfey_anime",
                "mirror_url": "https://hf-mirror.com/alvdansen/archfey_anime",
                "trigger": "",
                "strength": 0.65,
                "note": "HuggingFace 开源比利时清线与现代漫画融合 LoRA，适合奇幻冒险与欧风精绘图文小说。",
            },
        ],
    },
    {
        "id": "dark_cyberpunk_neon",
        "name": "暗黑赛博朋克 / 霓虹科幻漫",
        "subtitle": "冷暖霓虹边缘光 · 精密机械暗夜质感",
        "tagline": "深邃暗夜压黑与青品霓虹轮廓光碰撞，雨夜湿滑倒影与精密赛博义体机械线稿极具张力。",
        "description": "面向赛博朋克、近未来机甲、暗黑科幻悬疑与都市异能夜战。以低权重 Anime LoRA 叠配正值细节滑块 (+0.40) 增强机械结构。",
        "category": "scifi_dark",
        "category_label": "科幻/暗黑",
        "is_builtin": True,
        "readonly": True,
        "badge": "霓虹光影",
        "palette": ["#06B6D4", "#A855F7", "#F43F5E", "#090D16"],
        "accent_gradient": ["#06b6d4", "#6366f1"],
        "preview_url": "/art/preset_cyber_cinema.webp",
        "tags": ["赛博朋克", "科幻", "暗黑", "霓虹", "机甲", "MOSS"],
        "best_for": ["赛博朋克", "近未来机甲", "暗黑悬疑科幻", "都市异能夜战"],
        "caveats": [
            "已内置可读霓虹看板字负向屏蔽，防止赛博街道招牌烤出乱码文字触发质检拦截。",
            "可选下载 retro-scifi-90s-anime-style LoRA 解锁《攻壳机动队 / 阿基拉》级精密机械线条。",
        ],
        "base_style_preset": "full_color_anime",
        "color_mode": "full_color",
        "reading_direction": "rtl",
        "text_orientation": "vertical",
        "enable_pop_out": True,
        "bg_focus_strength": 0.50,
        "bg_dedetail_enabled": False,
        "is_anime_like": True,
        "provider": "comfyui",
        "architecture": "moss_image",
        "model": DEFAULT_MOSS_MODEL,
        "clip_name": _MOSS_CLIP,
        "clip_device": "default",
        "vae_name": _MOSS_VAE,
        "vae_tiled": False,
        "steps": 36,
        "cfg": 3.2,
        "sampler_name": "euler",
        "scheduler": "simple",
        "flow_shift": 5.0,
        "denoise": 0.65,
        "loras": [
            {
                "name": r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors",
                "strength": 0.35,
                "enabled": True,
                "role": "style",
            },
            {
                "name": r"MOSS\Style\moss_context_detaile_tweaker_20261018_rank2.safetensors",
                "strength": 0.40,
                "enabled": True,
                "role": "detail_boost",
            },
        ],
        "style_prompt_natural": (
            "Cinematic dark cyberpunk sci-fi anime graphic novel artwork, razor-sharp dark ink technical linework, "
            "deep neo-noir indigo and charcoal shadows cut by electric cyan and magenta-amber neon rim lighting, "
            "rain-slicked wet asphalt reflections, intricate industrial cybernetic hardware and dense atmospheric "
            "megacity depth, moody theatrical teal-and-orange filmic color grading"
        ),
        "style_tags_danbooru": (
            "masterpiece, best quality, cyberpunk, sci-fi, dark atmosphere, neon lights, cyan and magenta rim lighting, "
            "wet street reflections, detailed mechanical armor, deep shadows, cinematic anime lighting, sharp technical lineart, "
            "filmic color grading"
        ),
        "style_negative_prompt": (
            "bright pastel daylight, flat dull lighting, cute chibi, watercolor wash, medieval fantasy, readable neon text, "
            "glowing sign letters, holographic UI text, 3d plastic render, overexposed whiteout"
        ),
        "lettering_fonts": {
            "speech_font": "noto_sans_sc",
            "narration_font": "lxgw_wenkai",
            "sfx_font": "smiley_sans",
        },
        "pacing_budget": {
            "chars_per_page_min": 300,
            "chars_per_page_max": 430,
            "target_chars_per_page": 360,
            "recommended_panels_per_page": "3-4 宽格",
        },
        "cloud_uplift": {
            "recommended": False,
            "tier": "B",
            "providers": ["gemini", "openai"],
            "note": "本地 MOSS 搭配正值细节滑块即可获得锐利机械与冷暖霓虹；下载 retro-scifi-90s LoRA 可进一步拉高赛博压迫感。",
        },
        "recommended_downloads": [
            {
                "name": "retro-scifi-90s-anime-style-moss-image-sft-epoch-09.safetensors",
                "kind": "lora",
                "architecture": "moss_image",
                "target_dir": "ComfyUI/models/loras/MOSS/Style",
                "source_url": "https://civitai.com/api/download/models/3420861",
                "trigger": "retro_scifi_90s_anime_style",
                "strength": 0.58,
                "lora_hub_id": "civitai_moss_retro_scifi",
                "note": "MOSS 科幻赛博质变升级：3 万+下载的复古赛博手绘精密机械线稿与暗夜光效专版。",
            },
            {
                "name": "Cyberpunk style Anima / Illustrious XL",
                "kind": "lora",
                "architecture": "anima",
                "target_dir": "ComfyUI/models/loras/Anima/画风",
                "source_url": "https://civitai.com/models/888518/cyberpunk-style-animai-illustriousxl",
                "trigger": "cyberpunk",
                "strength": 0.75,
                "note": "面向 Anima / Illustrious XL 的专用高饱和霓虹暗夜赛博 LoRA，强化雨夜倒影与青品边缘光。",
            },
        ],
    },
    {
        "id": "painterly_fantasy_impasto",
        "name": "厚涂奇幻史诗 / 轻小说插画漫",
        "subtitle": "半厚涂油画笔触 · 史诗体积光与华丽铠甲",
        "tagline": "轻小说封面级半厚涂笔触与丁达尔圣光，铠甲纹饰、古堡云海与恢弘奇幻氛围兼具。",
        "description": "面向西幻史诗、剑与魔法及轻小说精绘插画漫改。关闭日漫纯平涂限制（is_anime_like=False），释放厚涂笔触与体积光表现力。",
        "category": "fantasy_cute",
        "category_label": "奇幻/萌系",
        "is_builtin": True,
        "readonly": True,
        "badge": "史诗厚涂",
        "palette": ["#B45309", "#1E3A8A", "#F59E0B", "#E2E8F0"],
        "accent_gradient": ["#b45309", "#1e3a8a"],
        "preview_url": "",
        "tags": ["厚涂", "西幻", "史诗", "轻小说", "奇幻", "MOSS"],
        "best_for": ["西幻史诗", "轻小说插画级漫改", "剑与魔法", "宏大世界观奇幻"],
        "caveats": [
            "已标记 is_anime_like=False，允许 Style Lock 保留油画/水粉厚涂笔触而不被误判拦截。",
            "保持面容轮廓清秀克制，让角色在多格排版缩小时依然五官清晰可辨。",
        ],
        "base_style_preset": "painterly_fantasy_impasto",
        "color_mode": "full_color",
        "reading_direction": "rtl",
        "text_orientation": "vertical",
        "enable_pop_out": True,
        "bg_focus_strength": 0.40,
        "bg_dedetail_enabled": False,
        "is_anime_like": False,
        "provider": "comfyui",
        "architecture": "moss_image",
        "model": DEFAULT_MOSS_MODEL,
        "clip_name": _MOSS_CLIP,
        "clip_device": "default",
        "vae_name": _MOSS_VAE,
        "vae_tiled": False,
        "steps": 38,
        "cfg": 3.2,
        "sampler_name": "euler",
        "scheduler": "simple",
        "flow_shift": 5.0,
        "denoise": 0.65,
        "loras": [
            {
                "name": r"MOSS\Style\Emotional_Watercolor_Moss.safetensors",
                "strength": 0.35,
                "enabled": True,
                "role": "medium",
            },
            {
                "name": r"MOSS\Style\moss_context_detaile_tweaker_20261018_rank2.safetensors",
                "strength": 0.45,
                "enabled": True,
                "role": "detail_boost",
            },
        ],
        "style_prompt_natural": (
            "Prestige epic fantasy light-novel cover and graphic novel illustration rendered in rich digital semi-impasto "
            "painterly brushwork, luminous volumetric god-rays and dramatic golden-hour rim lighting, richly textured ornate "
            "armor, embroidered cloaks, and weathered medieval stone architecture, visible confident brushstroke energy "
            "balanced with refined crisp facial draftsmanship and epic atmospheric scale"
        ),
        "style_tags_danbooru": (
            "masterpiece, best quality, painterly, impasto brushwork, epic fantasy illustration, light novel cover art, "
            "volumetric lighting, ornate armor, dramatic clouds, rich oil-and-gouache texture, cinematic atmosphere, "
            "detailed fantasy architecture"
        ),
        "style_negative_prompt": (
            "flat cartoon, cheap vector, monochrome, simple empty background, chibi, modern office, "
            "plastic 3d render, muddy blurry face, harsh flat cel outlines"
        ),
        "lettering_fonts": {
            "speech_font": "lxgw_wenkai",
            "narration_font": "lxgw_wenkai",
            "sfx_font": "smiley_sans",
        },
        "pacing_budget": {
            "chars_per_page_min": 280,
            "chars_per_page_max": 420,
            "target_chars_per_page": 350,
            "recommended_panels_per_page": "3-4 格",
        },
        "cloud_uplift": {
            "recommended": True,
            "tier": "A",
            "providers": ["gemini", "openai"],
            "note": "厚涂奇幻强推升级路径：可下载 Anima Greg Rutkowski / MOSS Gouache LoRA，或切换云端 API 零下载输出画册级油画厚涂。",
        },
        "recommended_downloads": [
            {
                "name": "anima-greg-rutkowski-style.safetensors",
                "kind": "lora",
                "architecture": "anima",
                "target_dir": "ComfyUI/models/loras/Anima/画风",
                "source_url": "https://huggingface.co/circlestone-labs/Anima-Official-LoRAs/resolve/main/anima-greg-rutkowski-style.safetensors",
                "mirror_url": "https://hf-mirror.com/circlestone-labs/Anima-Official-LoRAs/resolve/main/anima-greg-rutkowski-style.safetensors",
                "trigger": "",
                "strength": 0.55,
                "lora_hub_id": "anima_painterly_rutkowski",
                "note": "Anima 官方厚涂神器：油画级厚涂笔触与史诗铠甲体积光，显著提升西幻场景的画册质感。",
            },
            {
                "name": "MOSS-Image-Gouache-LoRA-ComfyUI.safetensors",
                "kind": "lora",
                "architecture": "moss_image",
                "target_dir": "ComfyUI/models/loras/MOSS/Style",
                "source_url": "https://huggingface.co/axiomofmind/Moss-image-gouache-lora/resolve/main/MOSS-Image-Gouache-LoRA-ComfyUI.safetensors",
                "mirror_url": "https://hf-mirror.com/axiomofmind/Moss-image-gouache-lora/resolve/main/MOSS-Image-Gouache-LoRA-ComfyUI.safetensors",
                "trigger": "moss_vgouache_style",
                "strength": 0.45,
                "lora_hub_id": "moss_gouache_handdrawn",
                "note": "为 MOSS 厚涂史诗注入不透明水粉/丙烯笔刷肌理，叠加正值细节滑块进一步消除光滑 CG 感。",
            },
        ],
    },
    {
        "id": "shojo_sparkle_romance",
        "name": "少女浪漫粉彩花绘",
        "subtitle": "清透星芒眼眸 · 粉紫水彩花瓣氛围",
        "tagline": "纤细丸笔彩线、晶莹星芒瞳孔与柔美粉紫花瓣光斑，专为少女纯爱与校园心动特写打造。",
        "description": "开箱即用本机已装清透动漫 Anima LoRA（ClearAnime_softdetails_Anima），出图轻快柔美、细节通透。",
        "category": "fantasy_cute",
        "category_label": "奇幻/萌系",
        "is_builtin": True,
        "readonly": True,
        "badge": "唯美少女",
        "palette": ["#F472B6", "#FBCFE8", "#C4B5FD", "#FFFBEB"],
        "accent_gradient": ["#f472b6", "#a78bfa"],
        "preview_url": "",
        "tags": ["少女漫", "粉彩", "纯爱", "唯美", "花瓣", "Anima"],
        "best_for": ["少女纯爱", "校园心动", "宫廷浪漫", "梦幻奇缘"],
        "caveats": [
            "采用本机已验安全的 ClearAnime_softdetails_Anima（含 @soft details 触发词），保持通透光影同时避免全画过曝纯白。",
        ],
        "base_style_preset": "shojo_sparkle_romance",
        "color_mode": "watercolor",
        "reading_direction": "rtl",
        "text_orientation": "vertical",
        "enable_pop_out": True,
        "bg_focus_strength": 0.55,
        "bg_dedetail_enabled": False,
        "is_anime_like": True,
        "provider": "comfyui",
        "architecture": "anima",
        "model": _SAFE_ANIMA_MODEL,
        "clip_name": _ANIMA_CLIP,
        "clip_device": "default",
        "vae_name": _ANIMA_VAE,
        "vae_tiled": False,
        "steps": 30,
        "cfg": 4.5,
        "sampler_name": "er_sde",
        "scheduler": "simple",
        "flow_shift": None,
        "denoise": 0.65,
        "loras": [
            {
                "name": r"Anima\画风\ClearAnime_softdetails_Anima.safetensors",
                "strength": 0.55,
                "enabled": True,
                "role": "style",
                "trigger": "@soft details",
            }
        ],
        "style_prompt_natural": (
            "Delicate romantic Japanese shojo manga full-color illustration, ultra-fine feathery maru-pen tinted ink outlines, "
            "luminous sparkling jewel-like expressive eyes and flowing silky hair strands, dreamy pastel rose, lavender, and "
            "warm peach watercolor atmosphere, softly drifting flower petals and dappled bokeh light motes framing emotional character close-ups"
        ),
        "style_tags_danbooru": (
            "masterpiece, best quality, score_7, @soft details, commercial anime art, clean sharp character line art, "
            "shoujo (style), sparkling eyes, iris highlight, delicate eyelashes, transparent soft lighting, pastel colors, "
            "flower petals, dreamy romantic atmosphere, delicate skin texture"
        ),
        "style_negative_prompt": (
            "gritty dark noir, heavy black shadow blocks, thick rugged brush ink, muscular western superhero, "
            "harsh neon, horror, 3d cgi render, monochrome, dull muddy colors, overexposed pure whiteout"
        ),
        "lettering_fonts": {
            "speech_font": "chill_round",
            "narration_font": "lxgw_wenkai",
            "sfx_font": "chill_round",
        },
        "pacing_budget": {
            "chars_per_page_min": 280,
            "chars_per_page_max": 420,
            "target_chars_per_page": 340,
            "recommended_panels_per_page": "3-5 格",
        },
        "cloud_uplift": {
            "recommended": False,
            "tier": "C",
            "providers": ["comfyui"],
            "note": "本地 Anima + ClearAnime_softdetails 即可稳定产出日系少女漫通透星芒眼与柔美粉彩，零云端费用。",
        },
        "recommended_downloads": [
            {
                "name": "Moss_style_softglow_V2.safetensors",
                "kind": "lora",
                "architecture": "moss_image",
                "target_dir": "ComfyUI/models/loras/MOSS/Style",
                "source_url": "https://civitai.com/api/download/models/3509469",
                "trigger": "@softglow_anime",
                "strength": 0.48,
                "lora_hub_id": "civitai_moss_softglow",
                "note": "若需在 MOSS 上使用 CharRef 多人物锁脸同时保留少女漫粉彩柔光，与 Emotional_Watercolor (0.35) 叠用极佳。",
            },
            {
                "name": "anima-highres-aesthetic-boost.safetensors",
                "kind": "lora",
                "architecture": "anima",
                "target_dir": "ComfyUI/models/loras/Anima/画风",
                "source_url": "https://huggingface.co/circlestone-labs/Anima-Official-LoRAs/resolve/main/anima-highres-aesthetic-boost.safetensors",
                "mirror_url": "https://hf-mirror.com/circlestone-labs/Anima-Official-LoRAs/resolve/main/anima-highres-aesthetic-boost.safetensors",
                "trigger": "",
                "strength": 0.45,
                "lora_hub_id": "anima_highres_aesthetic",
                "note": "轻叠在 ClearAnime_softdetails_Anima (0.50) 上，进一步提升瞳孔星芒、睫毛精绘与薄纱花瓣透明度。",
            },
        ],
    },
    {
        "id": "chibi_4koma_cozy",
        "name": "Q版萌系四格 / 治愈日常绘本",
        "subtitle": "2.5 头身圆润萌系 · 暖棕线稿温馨小品",
        "tagline": "Q 弹可爱的 2.5–3 头身萌系比例、暖棕圆润手绘线与明快治愈绘本配色，轻松搞笑四格首选。",
        "description": "采用本机已装 Nika_AnimeKawaii_Anima LoRA 与 (chibi:1.3) 权重锁定可爱比例，并内置防格内再分四格负向屏蔽。",
        "category": "fantasy_cute",
        "category_label": "奇幻/萌系",
        "is_builtin": True,
        "readonly": True,
        "badge": "萌系四格",
        "palette": ["#FB923C", "#FDE047", "#86EFAC", "#FFF7ED"],
        "accent_gradient": ["#fb923c", "#facc15"],
        "preview_url": "",
        "tags": ["Q版", "萌系", "四格", "日常", "绘本", "Anima"],
        "best_for": ["Q版日常四格", "轻松搞笑吐槽", "萌宠治愈", "温馨绘本小品"],
        "caveats": [
            "已内置 4koma / comic strip / multi-panel grid 负向词，防止单格内自动画成迷你四联格。",
            "配合 (chibi:1.3) 保持双人同框时依然稳定在 2.5–3 头身 Q 版比例。",
        ],
        "base_style_preset": "chibi_4koma_cozy",
        "color_mode": "full_color",
        "reading_direction": "rtl",
        "text_orientation": "vertical",
        "enable_pop_out": False,
        "bg_focus_strength": 0.35,
        "bg_dedetail_enabled": False,
        "is_anime_like": True,
        "provider": "comfyui",
        "architecture": "anima",
        "model": _SAFE_ANIMA_MODEL,
        "clip_name": _ANIMA_CLIP,
        "clip_device": "default",
        "vae_name": _ANIMA_VAE,
        "vae_tiled": False,
        "steps": 28,
        "cfg": 4.5,
        "sampler_name": "er_sde",
        "scheduler": "simple",
        "flow_shift": None,
        "denoise": 0.65,
        "loras": [
            {
                "name": r"Anima\画风\Nika_AnimeKawaii_Anima.safetensors",
                "strength": 0.55,
                "enabled": True,
                "role": "style",
            }
        ],
        "style_prompt_natural": (
            "Adorable cozy Japanese chibi slice-of-life picture-book illustration, charming 2.5-to-3-head super-deformed "
            "proportions with rounded expressive faces and bouncy comedic acting, clean warm brown hand-inked rounded outlines, "
            "cheerful pastel gouache and colored-pencil flat washes, inviting uncluttered cozy everyday props and sunny storybook warmth"
        ),
        "style_tags_danbooru": (
            "masterpiece, best quality, score_7, (chibi:1.3), super deformed, kawaii, cute slice of life, storybook illustration, "
            "warm rounded lineart, cheerful pastel colors, expressive comedic face, cozy clean background, soft cel coloring"
        ),
        "style_negative_prompt": (
            "realistic tall proportions, gritty seinen, dark horror, heavy noir shadows, 3d cgi render, photorealistic, "
            "hyper-detailed clutter, 4koma, comic strip, multi-panel grid, split screen, harsh neon"
        ),
        "lettering_fonts": {
            "speech_font": "chill_round",
            "narration_font": "chill_round",
            "sfx_font": "smiley_sans",
        },
        "pacing_budget": {
            "chars_per_page_min": 180,
            "chars_per_page_max": 300,
            "target_chars_per_page": 240,
            "recommended_panels_per_page": "4 格",
        },
        "cloud_uplift": {
            "recommended": False,
            "tier": "B",
            "providers": ["gemini", "openai"],
            "note": "本地 Anima + Nika_AnimeKawaii 渲染轻快可爱；如需四格批量 8 步提速，可下载下方 Anima Turbo LoRA 或切换 anima_turboV11。",
        },
        "recommended_downloads": [
            {
                "name": "ghibli_style_moss.safetensors",
                "kind": "lora",
                "architecture": "moss_image",
                "target_dir": "ComfyUI/models/loras/MOSS/Style",
                "source_url": "https://civitai.com/api/download/models/3459466",
                "trigger": "ghibli style",
                "strength": 0.48,
                "lora_hub_id": "civitai_moss_ghibli",
                "note": "切换到 MOSS 架构创作童话治愈绘本 Q 版时，提供温暖居家道具与柔光彩绘氛围。",
            },
            {
                "name": "anima-turbo-lora-v0.2.safetensors",
                "kind": "lora",
                "architecture": "anima",
                "target_dir": "ComfyUI/models/loras/Anima/加速",
                "source_url": "https://huggingface.co/circlestone-labs/Anima-Official-LoRAs/resolve/main/anima-turbo-lora-v0.2.safetensors",
                "mirror_url": "https://hf-mirror.com/circlestone-labs/Anima-Official-LoRAs/resolve/main/anima-turbo-lora-v0.2.safetensors",
                "trigger": "",
                "strength": 0.80,
                "lora_hub_id": "anima_turbo_v02",
                "note": "四格/日常漫单页分镜密度高，配合官方 Turbo LoRA 可 8 步极速出图。",
            },
            {
                "name": "John6666/zuki-cute-ill-v60-sdxl",
                "kind": "checkpoint",
                "architecture": "sdxl",
                "target_dir": "ComfyUI/models/checkpoints",
                "source_url": "https://huggingface.co/John6666/zuki-cute-ill-v60-sdxl",
                "mirror_url": "https://hf-mirror.com/John6666/zuki-cute-ill-v60-sdxl",
                "trigger": "chibi, kawaii",
                "strength": None,
                "note": "基于 Illustrious-XL 精调的萌系/Q版清透画风 checkpoint，适合偏好 SDXL 萌系生态的日常四格创作者。",
            },
        ],
    },
]

_BUILTIN_STYLE_TEMPLATE_MAP: dict[str, dict[str, Any]] = {t["id"]: t for t in BUILTIN_STYLE_TEMPLATES}


# ============================================================================
# 2. Local Disk Readiness Scanning (Fast, Non-Blocking, Safe Fallback)
# ============================================================================

def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _get_templates_root(*, create: bool = False) -> Path:
    root = Path(STYLE_TEMPLATES_DIR).expanduser().resolve()
    if create:
        root.mkdir(parents=True, exist_ok=True)
    return root


def _validate_template_id(template_id: str) -> str:
    tid = str(template_id or "").strip()
    if not tid or ".." in tid or "/" in tid or "\\" in tid or "\x00" in tid:
        raise ValueError(f"Invalid style template_id: '{template_id}'")
    if not _SAFE_ID_RE.match(tid):
        raise ValueError(f"Invalid style template_id format: '{template_id}'")
    return tid


def _make_custom_template_id(name: str, fallback_slug: str = "") -> str:
    seed_str = fallback_slug or name or "style"
    slug = re.sub(r"[^0-9A-Za-z_-]+", "_", seed_str).strip("_-").lower()[:28]
    if not slug or not slug[0].isalnum():
        slug = "style"
    candidate = f"custom_{slug}_{uuid.uuid4().hex[:6]}"
    if candidate in _BUILTIN_STYLE_TEMPLATE_MAP:
        candidate = f"custom_{uuid.uuid4().hex[:8]}"
    return candidate


def _scan_local_loras() -> list[str]:
    try:
        from .lora_hub import scan_installed_loras

        installed = scan_installed_loras()
        return list(installed.values())
    except Exception:
        return []


def _scan_local_models() -> list[str]:
    """Scan local ComfyUI diffusion_models / unet / checkpoints directories if available."""
    try:
        from .lora_hub import resolve_comfy_loras_dir

        loras_dir = resolve_comfy_loras_dir()
        if loras_dir is None:
            return []
        models_root = loras_dir.parent
        out: list[str] = []
        for sub in ("diffusion_models", "unet", "checkpoints"):
            d = models_root / sub
            if not d.is_dir():
                continue
            for p in d.rglob("*"):
                if p.is_file() and p.suffix.lower() in {".safetensors", ".ckpt", ".gguf", ".pt"}:
                    try:
                        out.append(str(p.relative_to(d)))
                    except Exception:
                        out.append(p.name)
        return out
    except Exception:
        return []


def _match_asset_name(requested: str, available: list[str]) -> str | None:
    if not requested or not available:
        return None
    try:
        from mangaflow.providers.comfyui import resolve_comfyui_lora_name

        matched = resolve_comfyui_lora_name(requested, available)
        if matched:
            return matched
    except Exception:
        pass
    req_norm = requested.replace("\\", "/").strip().lower()
    req_base = req_norm.rsplit("/", 1)[-1]
    req_stem = req_base.rsplit(".", 1)[0]
    for item in available:
        it_norm = str(item).replace("\\", "/").strip().lower()
        it_base = it_norm.rsplit("/", 1)[-1]
        if it_norm == req_norm or it_base == req_base:
            return str(item)
        if req_stem and len(req_stem) >= 6 and it_base.rsplit(".", 1)[0] == req_stem:
            return str(item)
    return None


def _normalize_tags(raw: Any) -> list[str]:
    if isinstance(raw, str):
        items = re.split(r"[,，;；\n]+", raw)
    elif isinstance(raw, (list, tuple, set)):
        items = [str(x) for x in raw]
    else:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for it in items:
        clean = it.strip()
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            out.append(clean)
    return out


def _normalize_str_list(raw: Any) -> list[str]:
    if isinstance(raw, str):
        items = [s.strip() for s in re.split(r"[\n;；]+", raw) if s.strip()]
    elif isinstance(raw, (list, tuple)):
        items = [str(x).strip() for x in raw if str(x).strip()]
    else:
        return []
    return items


def _normalize_loras(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        try:
            strength = float(item.get("strength", item.get("weight", 0.5)))
        except Exception:
            strength = 0.5
        entry: dict[str, Any] = {
            "name": name,
            "strength": round(max(-2.0, min(2.0, strength)), 3),
            "enabled": bool(item.get("enabled", True)),
            "role": str(item.get("role") or "style").strip(),
        }
        if item.get("trigger"):
            entry["trigger"] = str(item["trigger"]).strip()
        out.append(entry)
    return out


def _normalize_recommended_downloads(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        kind = str(item.get("kind") or "lora").strip().lower()
        if kind not in ("lora", "checkpoint", "unet"):
            kind = "lora"
        entry: dict[str, Any] = {
            "name": name,
            "kind": kind,
            "architecture": str(item.get("architecture") or "moss_image").strip().lower(),
            "target_dir": str(item.get("target_dir") or "ComfyUI/models/loras").strip(),
            "source_url": str(item.get("source_url") or "").strip(),
            "trigger": str(item.get("trigger") or "").strip(),
            "strength": float(item["strength"]) if item.get("strength") is not None else None,
            "note": str(item.get("note") or "").strip(),
        }
        if item.get("mirror_url"):
            entry["mirror_url"] = str(item["mirror_url"]).strip()
        if item.get("lora_hub_id"):
            entry["lora_hub_id"] = str(item["lora_hub_id"]).strip()
        out.append(entry)
    return out


def _normalize_lettering_fonts(raw: Any) -> dict[str, str]:
    src = raw if isinstance(raw, dict) else {}
    return {
        "speech_font": canonical_font_id(str(src.get("speech_font") or "chill_round")),
        "narration_font": canonical_font_id(str(src.get("narration_font") or "lxgw_wenkai")),
        "sfx_font": canonical_font_id(str(src.get("sfx_font") or "smiley_sans")),
    }


def _normalize_pacing_budget(raw: Any) -> dict[str, Any]:
    src = raw if isinstance(raw, dict) else {}
    p_min = max(120, min(800, int(src.get("chars_per_page_min") or 300)))
    p_max = max(p_min, min(900, int(src.get("chars_per_page_max") or 440)))
    p_tgt = max(p_min, min(p_max, int(src.get("target_chars_per_page") or 360)))
    return {
        "chars_per_page_min": p_min,
        "chars_per_page_max": p_max,
        "target_chars_per_page": p_tgt,
        "recommended_panels_per_page": str(src.get("recommended_panels_per_page") or "3-5 格"),
    }


def _normalize_template_record(
    raw: dict[str, Any],
    *,
    is_builtin: bool = False,
    template_id: str | None = None,
) -> dict[str, Any]:
    from mangaflow.core.styles import STYLE_PRESETS

    tid = template_id or str(raw.get("id") or "").strip()
    if not tid:
        tid = _make_custom_template_id(str(raw.get("name") or "custom_style"))

    cat = str(raw.get("category") or "full_color_webtoon").strip().lower()
    if cat not in _CATEGORY_LABEL_MAP:
        cat = "full_color_webtoon"

    base_preset = str(raw.get("base_style_preset") or raw.get("style_preset") or "full_color_anime").strip()
    if base_preset not in STYLE_PRESETS:
        base_preset = "full_color_anime"

    color_mode = str(raw.get("color_mode") or STYLE_PRESETS[base_preset]["color_mode"].value).strip().lower()
    if color_mode not in ("monochrome", "color_to_screentone", "full_color", "watercolor", "duotone", "ink_wash"):
        color_mode = "full_color"

    reading_dir = str(raw.get("reading_direction") or STYLE_PRESETS[base_preset]["reading_direction"].value).strip().lower()
    if reading_dir not in ("rtl", "ltr"):
        reading_dir = "rtl"

    text_orient = str(raw.get("text_orientation") or STYLE_PRESETS[base_preset]["text_orientation"].value).strip().lower()
    if text_orient not in ("vertical", "horizontal"):
        text_orient = "vertical"

    raw_model = str(raw.get("model") or "").strip()
    provider = coerce_provider_id(raw.get("provider") or "comfyui", {"model": raw_model})
    architecture = _infer_architecture(provider, raw_model, str(raw.get("architecture") or ("moss_image" if provider == "comfyui" else "")))
    baseline = _default_comfy_baseline(architecture, raw_model)
    default_model = (
        DEFAULT_MOSS_MODEL
        if (provider == "comfyui" and architecture == "moss_image")
        else (_SAFE_ANIMA_MODEL if provider == "comfyui" else "gemini-3.1-flash-image")
    )
    model = raw_model or default_model

    try:
        steps = max(1, min(100, int(raw.get("steps") or baseline["steps"])))
    except Exception:
        steps = int(baseline["steps"])
    try:
        cfg = max(0.5, min(30.0, float(raw.get("cfg") or baseline["cfg"])))
    except Exception:
        cfg = float(baseline["cfg"])
    try:
        denoise = max(0.05, min(1.0, float(raw.get("denoise") if raw.get("denoise") is not None else 0.65)))
    except Exception:
        denoise = 0.65

    fs_raw = raw.get("flow_shift")
    if fs_raw is not None and str(fs_raw).strip() != "":
        try:
            flow_shift: float | None = float(fs_raw)
        except Exception:
            flow_shift = DEFAULT_MOSS_SETTINGS["flow_shift"] if architecture == "moss_image" else None
    else:
        flow_shift = DEFAULT_MOSS_SETTINGS["flow_shift"] if architecture == "moss_image" else None

    palette_raw = raw.get("palette")
    palette = (
        [str(c).strip() for c in palette_raw if str(c).strip()][:6]
        if isinstance(palette_raw, list) and palette_raw
        else ["#6366F1", "#EC4899", "#F59E0B", "#0F172A"]
    )
    grad_raw = raw.get("accent_gradient")
    accent_gradient = (
        [str(grad_raw[0]), str(grad_raw[1])]
        if isinstance(grad_raw, list) and len(grad_raw) >= 2
        else [palette[0], palette[1] if len(palette) > 1 else "#1e293b"]
    )

    default_is_anime = bool(STYLE_PRESETS[base_preset].get("is_anime_like", True))
    is_anime_like = bool(raw["is_anime_like"]) if raw.get("is_anime_like") is not None else default_is_anime

    cloud_raw = raw.get("cloud_uplift") if isinstance(raw.get("cloud_uplift"), dict) else None
    cloud_uplift = (
        {
            "recommended": bool(cloud_raw.get("recommended", False)),
            "tier": str(cloud_raw.get("tier") or ("A" if cloud_raw.get("recommended") else "B")),
            "providers": [str(p) for p in (cloud_raw.get("providers") or ["gemini", "openai"]) if str(p).strip()],
            "note": str(cloud_raw.get("note") or "").strip(),
        }
        if cloud_raw
        else None
    )

    name = str(raw.get("name") or tid).strip()
    now_str = _now_iso()
    return {
        "id": tid,
        "name": name,
        "subtitle": str(raw.get("subtitle") or f"{architecture} · {color_mode}").strip(),
        "tagline": str(raw.get("tagline") or raw.get("description") or "").strip(),
        "description": str(raw.get("description") or raw.get("tagline") or "").strip(),
        "category": cat,
        "category_label": _CATEGORY_LABEL_MAP.get(cat, cat),
        "is_builtin": bool(is_builtin),
        "readonly": bool(is_builtin),
        "badge": str(raw.get("badge") or ("内置画风" if is_builtin else "自定义画风")).strip(),
        "palette": palette,
        "accent_gradient": accent_gradient,
        "preview_url": str(raw.get("preview_url") or "").strip(),
        "tags": _normalize_tags(raw.get("tags")),
        "best_for": _normalize_str_list(raw.get("best_for")),
        "caveats": _normalize_str_list(raw.get("caveats")),
        "base_style_preset": base_preset,
        "color_mode": color_mode,
        "reading_direction": reading_dir,
        "text_orientation": text_orient,
        "enable_pop_out": bool(raw.get("enable_pop_out", True)),
        "bg_focus_strength": round(max(0.0, min(1.0, float(raw.get("bg_focus_strength", 0.45)))), 2),
        "bg_dedetail_enabled": bool(raw.get("bg_dedetail_enabled", False)),
        "is_anime_like": is_anime_like,
        "provider": provider,
        "architecture": architecture,
        "model": model,
        "clip_name": str(raw.get("clip_name") or baseline["clip_name"]),
        "clip_device": str(raw.get("clip_device") or baseline["clip_device"]),
        "vae_name": str(raw.get("vae_name") or baseline["vae_name"]),
        "vae_tiled": bool(raw.get("vae_tiled", baseline["vae_tiled"])),
        "steps": steps,
        "cfg": round(cfg, 2),
        "sampler_name": str(raw.get("sampler_name") or baseline["sampler_name"]),
        "scheduler": str(raw.get("scheduler") or baseline["scheduler"]),
        "flow_shift": flow_shift,
        "denoise": round(denoise, 2),
        "loras": _normalize_loras(raw.get("loras")),
        "style_prompt_natural": str(raw.get("style_prompt_natural") or "").strip(),
        "style_tags_danbooru": str(raw.get("style_tags_danbooru") or "").strip(),
        "style_negative_prompt": str(raw.get("style_negative_prompt") or "").strip(),
        "lettering_fonts": _normalize_lettering_fonts(raw.get("lettering_fonts")),
        "pacing_budget": _normalize_pacing_budget(raw.get("pacing_budget")),
        "cloud_uplift": cloud_uplift,
        "recommended_downloads": _normalize_recommended_downloads(raw.get("recommended_downloads")),
        "source_project_id": str(raw.get("source_project_id") or "").strip() or None,
        "created_at": str(raw.get("created_at") or now_str),
        "updated_at": str(raw.get("updated_at") or now_str),
    }


def _enrich_template_readiness(
    tpl: dict[str, Any],
    *,
    installed_loras: list[str],
    installed_models: list[str],
    tpl_dir: Path | None = None,
) -> dict[str, Any]:
    out = copy.deepcopy(tpl)
    has_lora_scan = len(installed_loras) > 0
    has_model_scan = len(installed_models) > 0

    if tpl_dir is not None:
        preview_file = tpl_dir / "preview.png"
        if preview_file.is_file():
            mtime_ms = int(preview_file.stat().st_mtime * 1000)
            out["preview_url"] = f"/api/workbench/style-templates/{out['id']}/preview?t={mtime_ms}"

    missing_required_loras = 0
    enriched_loras: list[dict[str, Any]] = []
    for lora in out.get("loras") or []:
        lc = dict(lora)
        if has_lora_scan:
            matched = _match_asset_name(str(lc.get("name") or ""), installed_loras)
            lc["installed"] = matched is not None
            if matched is not None:
                lc["resolved_name"] = matched
            elif lc.get("enabled", True):
                missing_required_loras += 1
        else:
            lc["installed"] = None
        enriched_loras.append(lc)
    out["loras"] = enriched_loras

    enriched_downloads: list[dict[str, Any]] = []
    for dl in out.get("recommended_downloads") or []:
        dc = dict(dl)
        kind = str(dc.get("kind") or "lora")
        if kind == "lora" and has_lora_scan:
            matched = _match_asset_name(str(dc.get("name") or ""), installed_loras)
            dc["installed"] = matched is not None
            if matched is not None:
                dc["resolved_name"] = matched
        elif kind in ("checkpoint", "unet") and has_model_scan:
            matched = _match_asset_name(str(dc.get("name") or ""), installed_models)
            dc["installed"] = matched is not None
            if matched is not None:
                dc["resolved_name"] = matched
        else:
            dc["installed"] = False
        enriched_downloads.append(dc)
    out["recommended_downloads"] = enriched_downloads

    if out.get("provider") == "comfyui" and has_model_scan:
        m_match = _match_asset_name(str(out.get("model") or ""), installed_models)
        out["model_installed"] = m_match is not None
    elif out.get("provider") == "external_api":
        out["model_installed"] = True
    else:
        out["model_installed"] = None

    if out["model_installed"] is False:
        out["readiness"] = "needs_model"
    elif missing_required_loras > 0:
        out["readiness"] = "partial_loras"
    elif out["model_installed"] is True or (has_lora_scan and missing_required_loras == 0):
        out["readiness"] = "ready"
    else:
        out["readiness"] = "unknown"

    return out


def _load_custom_templates_raw() -> list[tuple[dict[str, Any], Path]]:
    root = _get_templates_root(create=False)
    if not root.is_dir():
        return []
    out: list[tuple[dict[str, Any], Path]] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        tjson = child / "template.json"
        if not tjson.is_file():
            continue
        data = _read_json(tjson)
        if not isinstance(data, dict):
            continue
        try:
            norm = _normalize_template_record(data, is_builtin=False, template_id=child.name)
            out.append((norm, child))
        except Exception:
            continue
    out.sort(key=lambda pair: str(pair[0].get("updated_at") or ""), reverse=True)
    return out


def _save_custom_template_json(tpl_dir: Path, data: dict[str, Any]) -> None:
    clean = {
        k: v
        for k, v in data.items()
        if k not in ("model_installed", "readiness")
    }
    clean_loras: list[dict[str, Any]] = []
    for l in clean.get("loras") or []:
        if isinstance(l, dict):
            clean_loras.append({k: v for k, v in l.items() if k not in ("installed", "resolved_name")})
    clean["loras"] = clean_loras
    clean_dls: list[dict[str, Any]] = []
    for d in clean.get("recommended_downloads") or []:
        if isinstance(d, dict):
            clean_dls.append({k: v for k, v in d.items() if k not in ("installed", "resolved_name")})
    clean["recommended_downloads"] = clean_dls
    clean["is_builtin"] = False
    clean["readonly"] = False
    atomic_write_bytes(
        tpl_dir / "template.json",
        json.dumps(clean, ensure_ascii=False, indent=2).encode("utf-8"),
    )


# ============================================================================
# 3. Public CRUD, Clone, Save-From-Project, Preview & Apply APIs
# ============================================================================

def list_style_templates(
    *,
    category: str | None = None,
    architecture: str | None = None,
    color_mode: str | None = None,
    search: str | None = None,
    include_builtin: bool = True,
    include_custom: bool = True,
    installed_loras: list[str] | None = None,
    installed_models: list[str] | None = None,
) -> dict[str, Any]:
    """List built-in + custom Style Templates enriched with live local ComfyUI readiness."""
    avail_loras = list(installed_loras) if installed_loras is not None else _scan_local_loras()
    avail_models = list(installed_models) if installed_models is not None else _scan_local_models()

    items: list[dict[str, Any]] = []
    if include_builtin:
        for raw_b in BUILTIN_STYLE_TEMPLATES:
            norm = _normalize_template_record(raw_b, is_builtin=True, template_id=raw_b["id"])
            items.append(
                _enrich_template_readiness(norm, installed_loras=avail_loras, installed_models=avail_models)
            )
    if include_custom:
        for norm_c, c_dir in _load_custom_templates_raw():
            items.append(
                _enrich_template_readiness(
                    norm_c, installed_loras=avail_loras, installed_models=avail_models, tpl_dir=c_dir
                )
            )

    cat_q = str(category or "").strip().lower()
    arch_q = str(architecture or "").strip().lower()
    cm_q = str(color_mode or "").strip().lower()
    search_q = str(search or "").strip().lower()

    filtered: list[dict[str, Any]] = []
    for tpl in items:
        if cat_q and cat_q not in ("all", "*"):
            if cat_q == "custom":
                if tpl["is_builtin"]:
                    continue
            elif tpl["category"] != cat_q:
                continue
        if arch_q and arch_q != "all" and tpl["architecture"].lower() != arch_q:
            continue
        if cm_q and cm_q != "all" and tpl["color_mode"].lower() != cm_q:
            continue
        if search_q:
            hay = " ".join(
                [
                    tpl["id"],
                    tpl["name"],
                    tpl["subtitle"],
                    tpl["tagline"],
                    tpl["description"],
                    tpl["category_label"],
                    " ".join(tpl.get("tags") or []),
                    " ".join(tpl.get("best_for") or []),
                ]
            ).lower()
            if search_q not in hay:
                continue
        filtered.append(tpl)

    builtin_cnt = sum(1 for t in filtered if t["is_builtin"])
    custom_cnt = sum(1 for t in filtered if not t["is_builtin"])
    return {
        "ok": True,
        "templates": filtered,
        "categories": copy.deepcopy(STYLE_TEMPLATE_CATEGORIES),
        "builtin_count": builtin_cnt,
        "custom_count": custom_cnt,
        "count": len(filtered),
    }


def get_style_template(
    template_id: str,
    *,
    installed_loras: list[str] | None = None,
    installed_models: list[str] | None = None,
) -> dict[str, Any]:
    """Fetch a single built-in or custom Style Template by ID."""
    tid = _validate_template_id(template_id)
    avail_loras = list(installed_loras) if installed_loras is not None else _scan_local_loras()
    avail_models = list(installed_models) if installed_models is not None else _scan_local_models()

    if tid in _BUILTIN_STYLE_TEMPLATE_MAP:
        norm = _normalize_template_record(_BUILTIN_STYLE_TEMPLATE_MAP[tid], is_builtin=True, template_id=tid)
        return _enrich_template_readiness(norm, installed_loras=avail_loras, installed_models=avail_models)

    root = _get_templates_root(create=False)
    cand = (root / tid).resolve()
    if cand.parent != root or not (cand / "template.json").is_file():
        raise FileNotFoundError(f"Style template not found: '{tid}'")
    raw = _read_json(cand / "template.json")
    if not isinstance(raw, dict):
        raise FileNotFoundError(f"Corrupt style template: '{tid}'")
    norm = _normalize_template_record(raw, is_builtin=False, template_id=tid)
    return _enrich_template_readiness(norm, installed_loras=avail_loras, installed_models=avail_models, tpl_dir=cand)


def create_style_template(payload: dict[str, Any]) -> dict[str, Any]:
    """Create a new custom portable Style Template on disk."""
    name = str(payload.get("name") or "").strip()
    if not name:
        raise ValueError("画风模板名称 (name) 不能为空")
    raw_id = str(payload.get("id") or "").strip()
    if raw_id:
        tid = _validate_template_id(raw_id)
        if tid in _BUILTIN_STYLE_TEMPLATE_MAP:
            raise ValueError(f"不能覆盖内置画风模板 ID '{tid}'，请改用其他名称或克隆微调。")
    else:
        tid = _make_custom_template_id(name)

    root = _get_templates_root(create=True)
    tpl_dir = (root / tid).resolve()
    if tpl_dir.parent != root:
        raise ValueError("Invalid style template path")
    if (tpl_dir / "template.json").is_file():
        tid = _make_custom_template_id(name)
        tpl_dir = (root / tid).resolve()

    tpl_dir.mkdir(parents=True, exist_ok=True)
    now_str = _now_iso()
    norm = _normalize_template_record({**payload, "created_at": now_str, "updated_at": now_str}, is_builtin=False, template_id=tid)
    _save_custom_template_json(tpl_dir, norm)
    return get_style_template(tid)


def update_style_template(template_id: str, patch: dict[str, Any]) -> dict[str, Any]:
    """Update an existing custom Style Template (raises ValueError on read-only built-ins)."""
    tid = _validate_template_id(template_id)
    if tid in _BUILTIN_STYLE_TEMPLATE_MAP:
        raise ValueError(f"内置画风模板 '{tid}' 为只读，无法直接修改；请先点击「复制并微调」创建自定义副本。")
    root = _get_templates_root(create=False)
    tpl_dir = (root / tid).resolve()
    if tpl_dir.parent != root or not (tpl_dir / "template.json").is_file():
        raise FileNotFoundError(f"Style template not found: '{tid}'")
    existing = _read_json(tpl_dir / "template.json")
    if not isinstance(existing, dict):
        raise FileNotFoundError(f"Style template not found: '{tid}'")

    merged = {**existing}
    for k, v in patch.items():
        if k in ("id", "is_builtin", "readonly", "created_at"):
            continue
        if v is not None:
            merged[k] = v
    merged["updated_at"] = _now_iso()
    norm = _normalize_template_record(merged, is_builtin=False, template_id=tid)
    _save_custom_template_json(tpl_dir, norm)
    return get_style_template(tid)


def delete_style_template(template_id: str) -> dict[str, Any]:
    """Delete a custom Style Template (raises ValueError on read-only built-ins)."""
    tid = _validate_template_id(template_id)
    if tid in _BUILTIN_STYLE_TEMPLATE_MAP:
        raise ValueError(f"内置画风模板 '{tid}' 为只读，不可删除。")
    root = _get_templates_root(create=False)
    tpl_dir = (root / tid).resolve()
    if tpl_dir.parent != root or not (tpl_dir / "template.json").is_file():
        raise FileNotFoundError(f"Style template not found: '{tid}'")
    shutil.rmtree(tpl_dir)
    return {"ok": True, "deleted": True, "template_id": tid}


def clone_style_template(
    template_id: str,
    *,
    new_name: str = "",
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Clone any built-in or custom Style Template into a new editable custom copy."""
    src = get_style_template(template_id)
    cloned_name = str(new_name or "").strip() or f"{src['name']}（自定义副本）"
    payload = copy.deepcopy(src)
    payload.pop("id", None)
    payload["name"] = cloned_name
    payload["badge"] = "自定义画风"
    if isinstance(overrides, dict):
        for k, v in overrides.items():
            if k not in ("id", "is_builtin", "readonly") and v is not None:
                payload[k] = v
    created = create_style_template(payload)

    # Copy custom preview.png if source was a custom template with one
    if not src["is_builtin"]:
        src_preview = _get_templates_root(create=False) / src["id"] / "preview.png"
        dst_preview = _get_templates_root(create=True) / created["id"] / "preview.png"
        if src_preview.is_file():
            shutil.copy2(src_preview, dst_preview)
            created = get_style_template(created["id"])
    return created


def save_style_template_preview(template_id: str, image_bytes: bytes) -> dict[str, Any]:
    """Save/replace a custom Style Template's preview thumbnail (`preview.png`)."""
    tid = _validate_template_id(template_id)
    if tid in _BUILTIN_STYLE_TEMPLATE_MAP:
        raise ValueError(f"内置画风模板 '{tid}' 为只读，不能上传自定义封面。")
    root = _get_templates_root(create=False)
    tpl_dir = (root / tid).resolve()
    if tpl_dir.parent != root or not (tpl_dir / "template.json").is_file():
        raise FileNotFoundError(f"Style template not found: '{tid}'")
    im = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    im.thumbnail((640, 480), Image.Resampling.LANCZOS)
    atomic_save_image(im, tpl_dir / "preview.png", fmt="PNG")
    return get_style_template(tid)


def get_style_template_preview_path(template_id: str) -> Path:
    tid = _validate_template_id(template_id)
    root = _get_templates_root(create=False)
    cand = (root / tid / "preview.png").resolve()
    if cand.parent.parent != root or not cand.is_file():
        raise FileNotFoundError(f"Preview image not found for style template '{tid}'")
    return cand


def save_style_template_from_project(
    projects_dir: Path,
    project_id: str,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Snapshot an existing project's active style, model/LoRAs, prompts, and fonts into a portable custom Style Template.

    Strictly strips sensitive API credentials (`api_key`, `base_url`) before persisting!
    """
    opts = payload if isinstance(payload, dict) else {}
    pdir = _resolve_project_dir(projects_dir, project_id)
    cfg = get_project_config(projects_dir, project_id)
    wb_meta = load_workbench_meta(pdir)
    manifest = _read_json(pdir / "manifest.json") or {}

    style = cfg.get("style") if isinstance(cfg.get("style"), dict) else {}
    gen = cfg.get("generation_defaults") if isinstance(cfg.get("generation_defaults"), dict) else {}
    sb = wb_meta.get("style_bible") if isinstance(wb_meta.get("style_bible"), dict) else {}
    fonts = wb_meta.get("lettering_fonts") if isinstance(wb_meta.get("lettering_fonts"), dict) else {}

    # Prefer locked_loras from style_bible if present, else generation_defaults.loras
    loras_src = sb.get("locked_loras") if isinstance(sb.get("locked_loras"), list) and sb.get("locked_loras") else gen.get("loras")
    color_mode = str(style.get("color_mode") or "full_color").lower()
    inferred_cat = (
        "jp_bw"
        if color_mode == "monochrome"
        else ("guofeng_watercolor" if color_mode in ("watercolor", "ink_wash") else "full_color_webtoon")
    )

    name = str(opts.get("name") or f"{cfg.get('title') or project_id} 画风模板").strip()
    tpl_payload: dict[str, Any] = {
        "name": name,
        "subtitle": str(opts.get("subtitle") or f"源自项目《{cfg.get('title') or project_id}》").strip(),
        "tagline": str(opts.get("tagline") or opts.get("description") or f"从项目 {project_id} 提炼保存的复用画风配置。").strip(),
        "description": str(opts.get("description") or opts.get("tagline") or f"从项目 {project_id} 保存的完整模型/LoRA/提示词/字体画风配方。").strip(),
        "category": str(opts.get("category") or inferred_cat),
        "badge": "项目提炼",
        "tags": opts.get("tags") if opts.get("tags") is not None else ["自定义", color_mode, str(gen.get("architecture") or "moss_image")],
        "best_for": opts.get("best_for") if opts.get("best_for") is not None else [f"复刻《{cfg.get('title') or project_id}》同类题材"],
        "base_style_preset": str(style.get("preset") or "full_color_anime"),
        "color_mode": color_mode,
        "reading_direction": str(style.get("reading_direction") or "rtl"),
        "text_orientation": str(style.get("text_orientation") or "vertical"),
        "enable_pop_out": bool(style.get("enable_pop_out", True)),
        "bg_focus_strength": float(style.get("bg_focus_strength") if style.get("bg_focus_strength") is not None else 0.45),
        "bg_dedetail_enabled": bool(gen.get("bg_dedetail_enabled", False)),
        "is_anime_like": bool(style.get("is_anime_like", sb.get("is_anime_like", True))),
        # Explicitly omit api_key / base_url / credentials!
        "provider": str(gen.get("provider") or "comfyui"),
        "architecture": str(gen.get("architecture") or "moss_image"),
        "model": str(gen.get("model") or DEFAULT_MOSS_MODEL),
        "clip_name": str(gen.get("clip_name") or _MOSS_CLIP),
        "clip_device": str(gen.get("clip_device") or "default"),
        "vae_name": str(gen.get("vae_name") or _MOSS_VAE),
        "vae_tiled": bool(gen.get("vae_tiled", False)),
        "steps": int(gen.get("steps") or 34),
        "cfg": float(gen.get("cfg") or 3.0),
        "sampler_name": str(gen.get("sampler_name") or "euler"),
        "scheduler": str(gen.get("scheduler") or "simple"),
        "flow_shift": gen.get("flow_shift"),
        "denoise": float(gen.get("denoise") if gen.get("denoise") is not None else 0.65),
        "loras": _normalize_loras(loras_src),
        "style_prompt_natural": str(style.get("style_prompt_natural") or style.get("extra_positive") or style.get("art_style") or "").strip(),
        "style_tags_danbooru": str(style.get("style_tags_danbooru") or "").strip(),
        "style_negative_prompt": str(style.get("style_negative_prompt") or style.get("extra_negative") or "").strip(),
        "lettering_fonts": {
            "speech_font": fonts.get("speech_font") or style.get("font_dialogue") or "chill_round",
            "narration_font": fonts.get("narration_font") or style.get("font_narration") or "lxgw_wenkai",
            "sfx_font": fonts.get("sfx_font") or style.get("font_sfx") or "smiley_sans",
        },
        "source_project_id": project_id,
    }
    created = create_style_template(tpl_payload)

    # Optionally snapshot Master Style Anchor or Page 1 artwork as preview.png
    if bool(opts.get("include_preview", True)):
        cand_paths: list[Path] = []
        anchor_rel = str(sb.get("master_style_anchor_path") or "").strip()
        if anchor_rel:
            resolved_anchor = resolve_project_asset(pdir, anchor_rel, [pdir / anchor_rel])
            if resolved_anchor is not None:
                cand_paths.append(resolved_anchor)
        for pg in manifest.get("pages") or []:
            for pnl in pg.get("panels") or []:
                rp = resolve_project_asset(pdir, pnl.get("image_path"), [pdir / "panels" / f"{pnl.get('id')}.png"])
                if rp is not None:
                    cand_paths.append(rp)
                    break
            if cand_paths:
                break
        if cand_paths:
            try:
                created = save_style_template_preview(created["id"], cand_paths[0].read_bytes())
            except Exception:
                pass
    return created


def _reconcile_template_loras_for_local_disk(raw_loras: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    available = _scan_local_loras()
    if not available:
        return copy.deepcopy(raw_loras), []
    resolved: list[dict[str, Any]] = []
    skipped: list[str] = []
    for entry in raw_loras:
        if not isinstance(entry, dict):
            continue
        req = str(entry.get("name") or "").strip()
        if not req:
            continue
        matched = _match_asset_name(req, available)
        if matched is None:
            skipped.append(req)
            continue
        resolved.append({**entry, "name": matched})
    return resolved, skipped


def apply_style_template_to_project(
    projects_dir: Path,
    project_id: str,
    template_id: str,
    *,
    apply_fonts: bool = True,
    recompile_prompts: bool = True,
    recompose: bool = False,
    sync_generation_defaults: bool = True,
    sync_style_lock: bool = True,
) -> dict[str, Any]:
    """Apply a built-in or custom Style Template to an existing project (style + prompts + engine + LoRAs + fonts)."""
    tpl = get_style_template(template_id)
    pdir = _resolve_project_dir(projects_dir, project_id)
    cur_cfg = get_project_config(projects_dir, project_id)
    cur_gen = cur_cfg.get("generation_defaults") or {}

    style_patch: dict[str, Any] = {
        "preset": tpl["base_style_preset"],
        "color_mode": tpl["color_mode"],
        "reading_direction": tpl["reading_direction"],
        "text_orientation": tpl["text_orientation"],
        "enable_pop_out": bool(tpl.get("enable_pop_out", True)),
        "bg_focus_strength": float(tpl.get("bg_focus_strength", 0.45)),
        "style_template_id": tpl["id"],
        "style_prompt_natural": tpl["style_prompt_natural"],
        "style_tags_danbooru": tpl["style_tags_danbooru"],
        "style_negative_prompt": tpl["style_negative_prompt"],
        "is_anime_like": bool(tpl.get("is_anime_like", True)),
    }

    reconciled_loras, skipped_loras = _reconcile_template_loras_for_local_disk(list(tpl.get("loras") or []))
    patch_body: dict[str, Any] = {
        "style": style_patch,
        "recompile_prompts": bool(recompile_prompts),
    }

    if sync_generation_defaults:
        is_moss = tpl["architecture"] == "moss_image"
        gen_patch: dict[str, Any] = {
            "provider": tpl["provider"],
            "architecture": tpl["architecture"],
            "model": tpl["model"],
            "clip_name": tpl["clip_name"],
            "clip_device": tpl["clip_device"],
            "vae_name": tpl["vae_name"],
            "vae_tiled": bool(tpl["vae_tiled"]),
            "steps": int(tpl["steps"]),
            "cfg": float(tpl["cfg"]),
            "sampler_name": tpl["sampler_name"],
            "scheduler": tpl["scheduler"],
            "flow_shift": tpl["flow_shift"],
            "denoise": float(tpl["denoise"]),
            "loras": reconciled_loras,
            "bg_dedetail_enabled": bool(tpl.get("bg_dedetail_enabled", False)),
            "auto_visual_qa": True,
            "auto_quality_gate": True,
            "max_repair_retries": 2,
        }
        if is_moss:
            gen_patch.setdefault("moss_use_json_layout", True)
            gen_patch.setdefault("moss_skip_neg_layer", DEFAULT_MOSS_SETTINGS["moss_skip_neg_layer"])
            gen_patch.setdefault("moss_kv_cache", True)
            gen_patch.setdefault("moss_charref_lora", DEFAULT_MOSS_SETTINGS["moss_charref_lora"])
            gen_patch.setdefault("moss_charref_strength", 0.90)
            gen_patch.setdefault("moss_image_strength", 1.0)
            gen_patch.setdefault("moss_charref_crop_single_view", True)
        if gen_patch["bg_dedetail_enabled"]:
            for k, v in DEFAULT_BG_DEDETAIL_SETTINGS.items():
                gen_patch.setdefault(k, v)
        # Preserve existing user cloud API credentials!
        for secret_key in ("api_key", "base_url", "api_type", "protocol"):
            if cur_gen.get(secret_key):
                gen_patch[secret_key] = cur_gen[secret_key]
        patch_body["generation_defaults"] = gen_patch

    update_project_config(projects_dir, project_id, patch_body)

    # Persist active style template metadata & sync Style Lock v2
    wb_meta = load_workbench_meta(pdir)
    wb_meta["active_style_template_id"] = tpl["id"]
    wb_meta["style_template_name"] = tpl["name"]
    wb_meta["style_template_meta"] = {
        "id": tpl["id"],
        "name": tpl["name"],
        "category": tpl["category"],
        "category_label": tpl["category_label"],
        "is_builtin": bool(tpl["is_builtin"]),
        "is_anime_like": bool(tpl.get("is_anime_like", True)),
        "applied_at": _now_iso(),
        "skipped_uninstalled_loras": skipped_loras,
    }
    if sync_style_lock:
        sb = wb_meta.setdefault("style_bible", {})
        sb["locked_loras"] = copy.deepcopy(reconciled_loras)
        sb["is_anime_like"] = bool(tpl.get("is_anime_like", True))
        sb["active_style_template_id"] = tpl["id"]
        sb["style_template_name"] = tpl["name"]
    _write_json(pdir / "workbench_meta.json", wb_meta)

    mpath = pdir / "manifest.json"
    manifest = _read_json(mpath)
    if isinstance(manifest, dict):
        m_meta = manifest.setdefault("metadata", {})
        m_meta["active_style_template_id"] = tpl["id"]
        m_meta["style_template_name"] = tpl["name"]
        m_meta["target_chars_per_page"] = int((tpl.get("pacing_budget") or {}).get("target_chars_per_page") or 360)
        _write_json(mpath, manifest)

    lf_spec = tpl.get("lettering_fonts") or {}
    lettering_fonts_res = _normalize_lettering_fonts(lf_spec)
    if apply_fonts and lf_spec:
        has_pages = bool(isinstance(manifest, dict) and (manifest.get("pages") or []))
        if has_pages:
            font_res = apply_project_lettering_font(
                projects_dir,
                project_id,
                speech_font=lettering_fonts_res["speech_font"],
                narration_font=lettering_fonts_res["narration_font"],
                sfx_font=lettering_fonts_res["sfx_font"],
                scope="project",
                recompose=bool(recompose),
            )
            lettering_fonts_res = font_res.get("lettering_fonts") or lettering_fonts_res
        else:
            wb_meta = load_workbench_meta(pdir)
            wb_meta["lettering_fonts"] = {**lettering_fonts_res, "updated_at": _now_iso()}
            _write_json(pdir / "workbench_meta.json", wb_meta)

    final_cfg = get_project_config(projects_dir, project_id)
    summary = (
        f"已套用画风模板「{tpl['name']}」（{tpl['architecture']} / {tpl['color_mode']}，"
        f"已挂载 {len(reconciled_loras)} 个本机可用 LoRA，已同步 3 轨风格提示词与商用字体）。"
    )
    return {
        "ok": True,
        "project_id": project_id,
        "template_id": tpl["id"],
        "template": tpl,
        "config": final_cfg,
        "lettering_fonts": lettering_fonts_res,
        "skipped_uninstalled_loras": skipped_loras,
        "summary": summary,
    }


def hydrate_payload_with_style_template(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Enrich a `project_create` or `start_job` payload when `style_template_id` is specified.

    Explicit user overrides in `payload` ALWAYS take precedence over template defaults.
    Returns `(hydrated_payload, resolved_template_or_none)`.
    """
    tid = str(payload.get("style_template_id") or "").strip()
    if not tid:
        return dict(payload), None
    tpl = get_style_template(tid)
    out = copy.deepcopy(payload)

    if not str(out.get("style") or "").strip():
        out["style"] = tpl["base_style_preset"]
    if not str(out.get("style_preset") or "").strip():
        out["style_preset"] = tpl["base_style_preset"]

    base_ov: dict[str, Any] = {
        "color_mode": tpl["color_mode"],
        "reading_direction": tpl["reading_direction"],
        "text_orientation": tpl["text_orientation"],
        "enable_pop_out": bool(tpl.get("enable_pop_out", True)),
        "bg_focus_strength": float(tpl.get("bg_focus_strength", 0.45)),
        "style_template_id": tpl["id"],
        "style_prompt_natural": tpl["style_prompt_natural"],
        "style_tags_danbooru": tpl["style_tags_danbooru"],
        "style_negative_prompt": tpl["style_negative_prompt"],
        "is_anime_like": bool(tpl.get("is_anime_like", True)),
    }
    user_ov = out.get("style_overrides") if isinstance(out.get("style_overrides"), dict) else {}
    out["style_overrides"] = {**base_ov, **{k: v for k, v in user_ov.items() if v is not None}}

    # Fill engine defaults only where caller did not supply explicit values
    reconciled_loras, _skipped = _reconcile_template_loras_for_local_disk(list(tpl.get("loras") or []))
    engine_defaults = {
        "provider": tpl["provider"],
        "architecture": tpl["architecture"],
        "model": tpl["model"],
        "clip_name": tpl["clip_name"],
        "clip_device": tpl["clip_device"],
        "vae_name": tpl["vae_name"],
        "vae_tiled": bool(tpl["vae_tiled"]),
        "steps": int(tpl["steps"]),
        "cfg": float(tpl["cfg"]),
        "sampler_name": tpl["sampler_name"],
        "scheduler": tpl["scheduler"],
        "flow_shift": tpl["flow_shift"],
        "denoise": float(tpl["denoise"]),
        "bg_dedetail_enabled": bool(tpl.get("bg_dedetail_enabled", False)),
    }
    for k, v in engine_defaults.items():
        if out.get(k) is None or (isinstance(out.get(k), str) and not str(out.get(k)).strip()):
            out[k] = v
    if not out.get("loras"):
        out["loras"] = reconciled_loras
    out.setdefault("lettering_fonts", copy.deepcopy(tpl.get("lettering_fonts") or {}))
    return out, tpl
