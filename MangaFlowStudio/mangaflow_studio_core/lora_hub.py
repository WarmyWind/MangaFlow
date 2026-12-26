"""LoRA Smart Recommendation, Live Search (Civitai & HuggingFace), and Atomic Streaming Downloader.

Manages:
- User-local studio preferences (`~/.mangaflow/studio_prefs.json`): ComfyUI `models/loras` directory,
  masked Civitai API Key & HuggingFace Token (never persisted in repo or project manifests), and
  optional relaxed SSL toggle.
- Curated catalog of verified MOSS-Image & Anima LoRAs with architecture/style compatibility scoring.
- Live online search against Civitai API v1 and HuggingFace Hub API.
- Background atomic streaming downloader with `.safetensors` magic-header validation, strict path
  traversal protection, secret redaction, and WebSocket event broadcasts.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import ssl
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any

import aiohttp

from .event_bus import DAEMON_DIR, WorkbenchEventHub

LOGGER = logging.getLogger("mangaflow_studio.lora_hub")

# Module-level paths so tests can monkeypatch cleanly without touching real user preferences/cache.
STUDIO_PREFS_FILE: Path = DAEMON_DIR / "studio_prefs.json"
PREVIEW_CACHE_DIR: Path = DAEMON_DIR / "lora_preview_cache"

ALLOWED_PREVIEW_HOSTS: frozenset[str] = frozenset(
    {
        "image.civitai.com",
        "huggingface.co",
        "cdn-lfs.hf.co",
        "cdn-lfs-us-1.hf.co",
        "cdn-lfs-eu-1.hf.co",
    }
)
MAX_PREVIEW_BYTES = 8 * 1024 * 1024  # 8 MB cap per cached preview image
_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")

AUTO_DETECT_COMFY_LORA_DIRS: tuple[Path, ...] = (
    Path(r"X:\ComfyUI\models\loras"),
    Path(r"D:\ComfyUI\models\loras"),
    Path(r"C:\ComfyUI\models\loras"),
    Path(r"E:\ComfyUI\models\loras"),
)

MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024  # 100 MB sanity ceiling for JSON metadata header
MAX_SEARCH_LORA_BYTES = int(1.5 * 1024 * 1024 * 1024)  # 1.5 GB ceiling for real LoRAs
DOWNLOAD_CHUNK_BYTES = 256 * 1024  # 256 KB streaming chunks

_CIVITAI_MODEL_PAGE_RE = re.compile(
    r"^https?://(?:www\.)?civitai\.com/models/(\d+)(?:/[^?]*)?(?:\?(.*))?$",
    re.IGNORECASE,
)
_CIVITAI_DOWNLOAD_API_RE = re.compile(
    r"^https?://(?:www\.)?civitai\.com/api/download/models/(\d+)(?:\?(.*))?$",
    re.IGNORECASE,
)


# ============================================================================
# 1. Curated Verified LoRA Catalog (19 Real Verified HuggingFace & Civitai LoRAs)
# ============================================================================

CURATED_LORA_CATALOG: list[dict[str, Any]] = [
    {
        "id": "civitai_moss_90s_aesthetic",
        "source": "civitai",
        "name": "90s Anime Aesthetic (MOSS-SFT)",
        "title_zh": "90年代纯正手绘赛璐璐动画风 (MOSS-SFT)",
        "architecture": "moss_image",
        "base_model": "OpenMOSS-Team/MOSS-Image-SFT",
        "category": "style",
        "style_tags": ["retro_90s_anime", "full_color_anime", "hand_drawn"],
        "recommended_weight": 0.60,
        "trigger_words": ["90s_anime_aesthetic", "retro"],
        "size_mb": 138.4,
        "filename": "90s-anime-aesthetic-moss-image-sft-epoch-06.safetensors",
        "subdir": "MOSS/Style",
        "download_url": "https://civitai.com/api/download/models/3473903",
        "repo_url": "https://civitai.com/models/1357076",
        "preview_url": "https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/40b1a00c-8263-4983-afdc-4cfe85a4bcdd/width=640/149142198.jpeg",
        "reason_zh": "1.5万+下载的 90 年代手绘赛璐璐动画风，人物清秀、都市背景线条克制耐看，非常适配本作日常与空轨场景。",
    },
    {
        "id": "civitai_moss_90s_melancholy",
        "source": "civitai",
        "name": "90's Anime Melancholy (MOSS-SFT)",
        "title_zh": "90年代忧郁手绘动画风 (MOSS-SFT)",
        "architecture": "moss_image",
        "base_model": "OpenMOSS-Team/MOSS-Image-SFT",
        "category": "style",
        "style_tags": ["retro_90s_anime", "full_color_anime", "hand_drawn", "watercolor_shojo"],
        "recommended_weight": 0.65,
        "trigger_words": ["90s_melancholy", "retro"],
        "size_mb": 138.4,
        "filename": "90s-anime-melancholy-moss-image-sft-epoch-01.safetensors",
        "subdir": "MOSS/Style",
        "download_url": "https://civitai.com/api/download/models/3473876",
        "repo_url": "https://civitai.com/models/1738546",
        "preview_url": "https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/3ef478ee-2454-465d-85af-79feb725a372/width=640/149140622.jpeg",
        "reason_zh": "专为 MOSS-Image-SFT 训练的90年代忧郁手绘赛璐璐动画风，极其契合温情科幻悲喜交织的漫画氛围。",
    },
    {
        "id": "civitai_moss_retro_scifi",
        "source": "civitai",
        "name": "Retro Sci-Fi 90's Anime Style (MOSS-SFT)",
        "title_zh": "90年代复古科幻手绘日漫风 (MOSS-SFT)",
        "architecture": "moss_image",
        "base_model": "OpenMOSS-Team/MOSS-Image-SFT",
        "category": "style",
        "style_tags": ["full_color_anime", "retro_90s_anime", "hand_drawn", "cyberpunk_scifi"],
        "recommended_weight": 0.65,
        "trigger_words": ["retro_scifi_90s_anime_style", "retro_artstyle", "retro"],
        "size_mb": 123.0,
        "filename": "retro-scifi-90s-anime-style-moss-image-sft-epoch-09.safetensors",
        "subdir": "MOSS/Style",
        "download_url": "https://civitai.com/api/download/models/3420861",
        "repo_url": "https://civitai.com/models/912942",
        "preview_url": "https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/991b57f2-887a-4954-b1de-ba634d8ea589/width=640/146391019.jpeg",
        "reason_zh": "3万+下载的热门 MOSS-SFT 复古科幻手绘日漫风，机械细节与胶片手绘线条并存，天生适配科幻爱情漫。",
    },
    {
        "id": "civitai_moss_emotional_watercolor",
        "source": "civitai",
        "name": "Emotional Watercolor (MOSS)",
        "title_zh": "情感水彩手绘风 (MOSS)",
        "architecture": "moss_image",
        "base_model": "MOSS Image",
        "category": "style",
        "style_tags": ["watercolor_shojo", "full_color_anime", "hand_drawn"],
        "recommended_weight": 0.55,
        "trigger_words": [],
        "size_mb": 138.4,
        "filename": "Emotional_Watercolor_Moss.safetensors",
        "subdir": "MOSS/Style",
        "download_url": "https://civitai.com/api/download/models/3492421",
        "repo_url": "https://civitai.com/models/2289270",
        "preview_url": "https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/9379ad4a-9cc5-4f21-b9c8-d8f0697b63eb/width=640/150431572.jpeg",
        "reason_zh": "免触发词的情感水彩手绘 LoRA，色彩通透柔和、笔触感强烈，适合全彩手绘治愈系/虐恋漫。",
    },
    {
        "id": "civitai_moss_detail_tweaker",
        "source": "civitai",
        "name": "MOSS Detail Tweaker (去AI精简细节滑块)",
        "title_zh": "MOSS 去AI感·细节精简滑块 LoRA（推荐负权重 -0.5 ~ -0.8）",
        "architecture": "moss_image",
        "base_model": "MOSS Image",
        "category": "style",
        "style_tags": ["hand_drawn", "full_color_anime", "watercolor_shojo", "monochrome_seinen", "anti_ai"],
        "recommended_weight": -0.65,
        "trigger_words": [],
        "size_mb": 8.9,
        "filename": "moss_context_detaile_tweaker_20261018_rank2.safetensors",
        "subdir": "MOSS/Style",
        "download_url": "https://civitai.com/api/download/models/3412961",
        "repo_url": "https://civitai.com/models/3007815",
        "preview_url": "https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/87811d92-e1c7-4739-a331-cd2f5e287543/width=640/146035771.jpeg",
        "reason_zh": "【去AI感核心神器 · 仅 8.9MB】设负权重（-0.5 到 -0.8）可大幅削弱 AI 过度渲染的发丝杂光、油腻渐变与背景堆砌细节，瞬间回归干爽克制的人工手绘赛璐璐质感，且不破坏人物与构图。",
    },
    {
        "id": "civitai_moss_colorful_lineart",
        "source": "civitai",
        "name": "【flyx3】Colorful Line Art / 彩色线稿 (MOSS)",
        "title_zh": "日漫原画集·手绘铅笔彩稿线画风 (MOSS)",
        "architecture": "moss_image",
        "base_model": "MOSS Image",
        "category": "style",
        "style_tags": ["hand_drawn", "watercolor_shojo", "full_color_anime", "anti_ai"],
        "recommended_weight": 0.45,
        "trigger_words": ["Colorful Line Art"],
        "size_mb": 15.4,
        "filename": "Colorful_Line_Art_MOSS.safetensors",
        "subdir": "MOSS/Style",
        "download_url": "https://civitai.com/api/download/models/3434815",
        "repo_url": "https://civitai.com/models/1704915",
        "preview_url": "https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/a117cc94-f128-46e1-9f40-6e34bc16488c/width=640/147091846.jpeg",
        "reason_zh": "【极强手绘原画质感 · 仅 15.4MB】类似《EVA原画集》的真实纸面铅笔排线与轻彩铅/水彩上色，彻底告别数字厚涂塑料感，低权重（0.35–0.50）叠用即可显著提升“像人画的”笔触温度。",
    },
    {
        "id": "civitai_moss_dayama_lineart",
        "source": "civitai",
        "name": "dayama (@asahibetsu) Dry-Ink Lineart Style (MOSS-SFT)",
        "title_zh": "干笔墨线+清爽平涂手绘日漫风 (MOSS-SFT 专版)",
        "architecture": "moss_image",
        "base_model": "OpenMOSS-Team/MOSS-Image-SFT",
        "category": "style",
        "style_tags": ["hand_drawn", "full_color_anime", "anti_ai"],
        "recommended_weight": 0.50,
        "trigger_words": ["@dayama"],
        "size_mb": 141.9,
        "filename": "dayama_MOSS_LoKr_v2.safetensors",
        "subdir": "MOSS/Style",
        "download_url": "https://civitai.com/api/download/models/3526402",
        "repo_url": "https://civitai.com/models/3089718",
        "preview_url": "https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/70f79538-a370-42c3-a3a4-01e858a7b2cd/width=640/152873302.jpeg",
        "reason_zh": "直接基于 MOSS-Image-SFT 训练的干笔墨线平涂画风，去除复杂油腻渐变，线条自带微妙的手抖笔锋，极适合自然清爽的现代日常日漫。",
    },
    {
        "id": "civitai_moss_ghibli",
        "source": "civitai",
        "name": "Ghibli Style — Kiki's Delivery Service (MOSS)",
        "title_zh": "吉卜力手绘水彩赛璐璐风 (MOSS)",
        "architecture": "moss_image",
        "base_model": "MOSS Image",
        "category": "style",
        "style_tags": ["watercolor_shojo", "retro_90s_anime", "hand_drawn", "full_color_anime"],
        "recommended_weight": 0.55,
        "trigger_words": ["ghibli style"],
        "size_mb": 69.2,
        "filename": "ghibli_style_moss.safetensors",
        "subdir": "MOSS/Style",
        "download_url": "https://civitai.com/api/download/models/3459466",
        "repo_url": "https://civitai.com/models/523485",
        "preview_url": "https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/9ffada7a-0ee7-4ac4-a0be-46d522968e54/width=640/148417621.jpeg",
        "reason_zh": "经典吉卜力手绘水彩赛璐璐画风，温暖生活感极强，特别适合居家与回忆片段。",
    },
    {
        "id": "civitai_moss_copic_inking",
        "source": "civitai",
        "name": "Omar Dogan — Traditional Copic Marker & Inking (MOSS)",
        "title_zh": "传统马克笔+钢笔墨线手绘风 (MOSS)",
        "architecture": "moss_image",
        "base_model": "MOSS Image",
        "category": "style",
        "style_tags": ["hand_drawn", "full_color_anime", "monochrome_seinen"],
        "recommended_weight": 0.60,
        "trigger_words": ["Traditional Copic marker style, inking, bold shading."],
        "size_mb": 79.8,
        "filename": "OmarDogan_MOSS_byKonan.safetensors",
        "subdir": "MOSS/Style",
        "download_url": "https://civitai.com/api/download/models/3466600",
        "repo_url": "https://civitai.com/models/16137",
        "preview_url": "https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/4b01900f-2a8f-4dbb-b76e-9bdf861ff6ed/width=640/148777924.jpeg",
        "reason_zh": "鲜明的传统钢笔墨线与 Copic 马克笔手绘上色质感，人物线条表现力极强。",
    },
    {
        "id": "civitai_moss_softglow",
        "source": "civitai",
        "name": "梦幻柔光 Anime Softglow (MOSS)",
        "title_zh": "日系梦幻柔光全彩风 (MOSS)",
        "architecture": "moss_image",
        "base_model": "MOSS Image",
        "category": "style",
        "style_tags": ["full_color_anime", "watercolor_shojo", "webtoon_color"],
        "recommended_weight": 0.55,
        "trigger_words": ["@softglow_anime"],
        "size_mb": 138.4,
        "filename": "Moss_style_softglow_V2.safetensors",
        "subdir": "MOSS/Style",
        "download_url": "https://civitai.com/api/download/models/3509469",
        "repo_url": "https://civitai.com/models/3006622",
        "preview_url": "https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/95788940-bd6b-417f-a56c-2528239c5dc7/width=640/151659621.jpeg",
        "reason_zh": "柔和细腻的日系电影柔光全彩风格，人物通透唯美，可与手绘线条 LoRA 轻度叠用。",
    },
    {
        "id": "moss_seinen_anime",
        "source": "huggingface",
        "name": "MOSS-Image Seinen Anime LoRA",
        "title_zh": "MOSS-Image 青年电影感日漫风 (SFT 专版)",
        "architecture": "moss_image",
        "base_model": "OpenMOSS-Team/MOSS-Image-SFT",
        "category": "style",
        "style_tags": ["full_color_anime", "watercolor_shojo", "hand_drawn", "seinen", "monochrome_seinen"],
        "recommended_weight": 0.70,
        "trigger_words": ["moss_seinen_style"],
        "size_mb": 70.9,
        "filename": "MOSS-Image-Anime-LoRA-ComfyUI.safetensors",
        "subdir": "MOSS/Style",
        "download_url": "https://huggingface.co/axiomofmind/Moss-image-anime-lora/resolve/main/MOSS-Image-Anime-LoRA-ComfyUI.safetensors",
        "repo_url": "https://huggingface.co/axiomofmind/Moss-image-anime-lora",
        "preview_url": "https://huggingface.co/axiomofmind/Moss-image-anime-lora/resolve/main/images/p1_step1500_no-trigger_s0p7.png",
        "reason_zh": "专为 MOSS-Image-SFT 训练的日系青年漫/剧场版动画画风，线稿利落、光影细腻，极适合全彩日漫与强剧情张力场景。",
    },
    {
        "id": "moss_gouache_handdrawn",
        "source": "huggingface",
        "name": "MOSS-Image Gouache Editorial Illustration LoRA",
        "title_zh": "MOSS-Image 欧风扁平水粉插画 (SFT)",
        "architecture": "moss_image",
        "base_model": "OpenMOSS-Team/MOSS-Image-SFT",
        "category": "style",
        "style_tags": ["editorial_gouache", "franco_belgian_ligne_claire"],
        "recommended_weight": 0.55,
        "trigger_words": ["moss_vgouache_style"],
        "size_mb": 70.9,
        "filename": "MOSS-Image-Gouache-LoRA-ComfyUI.safetensors",
        "subdir": "MOSS/Style",
        "download_url": "https://huggingface.co/axiomofmind/Moss-image-gouache-lora/resolve/main/MOSS-Image-Gouache-LoRA-ComfyUI.safetensors",
        "repo_url": "https://huggingface.co/axiomofmind/Moss-image-gouache-lora",
        "preview_url": "https://huggingface.co/axiomofmind/Moss-image-gouache-lora/resolve/main/images/base_lora_sample_0.png",
        "reason_zh": "欧风扁平水粉杂志插画质感，色块明快柔和，适合欧美绘本、清线漫画或杂志风插画（非日系赛璐璐动漫风）。",
    },
    {
        "id": "moss_nausicaa_ghibli",
        "source": "huggingface",
        "name": "Nausicaa Ghibli Hand-Drawn Style (MOSS)",
        "title_zh": "吉卜力/风之谷复古手绘水彩风 (MOSS)",
        "architecture": "moss_image",
        "base_model": "OpenMOSS-Team/MOSS-Image-Base",
        "category": "style",
        "style_tags": ["retro_90s_anime", "watercolor_shojo", "hand_drawn", "full_color_anime"],
        "recommended_weight": 0.50,
        "trigger_words": ["anime"],
        "size_mb": 151.5,
        "filename": "MOSS-Image-Base_NausicaaGhibli_v3.safetensors",
        "alt_filenames": ["MOSS-Image-Base_LoRa_by-AI_Characters_STYLE_NausicaaGhibli_v3_TRIGGER$anime$.safetensors"],
        "subdir": "MOSS/Style",
        "download_url": "https://huggingface.co/ai-characters/Nausicaa-Ghibli_for_MOSS-Image-Base/resolve/main/MOSS-Image-Base_LoRa_by-AI_Characters_STYLE_NausicaaGhibli_v3_TRIGGER%24anime%24.safetensors",
        "repo_url": "https://huggingface.co/ai-characters/Nausicaa-Ghibli_for_MOSS-Image-Base",
        "preview_url": "https://huggingface.co/ai-characters/Nausicaa-Ghibli_for_MOSS-Image-Base/resolve/main/images/image_flux3_klein_t2i_00386_.png",
        "reason_zh": "经典 80–90 年代手绘水彩赛璐璐氛围，适合回忆片段与温情怀旧场景（SFT 上建议轻权重 0.45–0.55）。",
    },
    {
        "id": "moss_edit_charref_v2_sft",
        "source": "huggingface",
        "name": "MOSS-Image SFT CharRef v2 (人物一致性)",
        "title_zh": "MOSS-Image SFT 专版人物参考一致性 LoRA",
        "architecture": "moss_image",
        "base_model": "OpenMOSS-Team/MOSS-Image-SFT",
        "category": "character_ref",
        "style_tags": ["all", "full_color_anime", "monochrome_seinen", "hand_drawn"],
        "recommended_weight": 0.90,
        "trigger_words": [],
        "size_mb": 283.6,
        "filename": "moss_image_edit_charref_v2.safetensors",
        "subdir": "MOSS/CharRef",
        "download_url": "https://huggingface.co/pleiades7/moss-image-edit-charref-v2/resolve/main/moss_image_edit_charref_v2.safetensors",
        "repo_url": "https://huggingface.co/pleiades7/moss-image-edit-charref-v2",
        "preview_url": "https://huggingface.co/pleiades7/moss-image-edit-charref-v2/resolve/main/assets/elf_beach_guided_s1.jpg",
        "reason_zh": "专为 MOSS-Image-SFT 训练的人物参考 LoRA（注意：需在 ComfyUI/custom_nodes 额外安装配套 moss_image_charref 节点；若希望开箱即用请优先选用下方 7err4 原生版 CharRef v2）。",
    },
    {
        "id": "moss_charref_v2",
        "source": "huggingface",
        "name": "MOSS-Image CharRef v2 (7err4)",
        "title_zh": "MOSS-Image 通用人物一致性参考 LoRA v2",
        "architecture": "moss_image",
        "base_model": "OpenMOSS-Team/MOSS-Image-Base",
        "category": "character_ref",
        "style_tags": ["all", "full_color_anime", "monochrome_seinen"],
        "recommended_weight": 0.90,
        "trigger_words": [],
        "size_mb": 141.8,
        "filename": "moss_image_charref_v2.safetensors",
        "subdir": "",
        "download_url": "https://huggingface.co/7err4/MOSS-Image-CharRef/resolve/main/moss_image_charref_v2.safetensors",
        "repo_url": "https://huggingface.co/7err4/MOSS-Image-CharRef",
        "preview_url": "https://huggingface.co/7err4/MOSS-Image-CharRef/resolve/main/fumika_0.jpg",
        "reason_zh": "【ComfyUI v0.49 原生开箱即用 · 首选】高口碑多人物一致性参考 LoRA，直接兼容内置 TextEncodeMOSSImageEdit (ai-toolkit)，支持同时注入 1–3 张角色三视图锁死脸型与服装。",
    },
    {
        "id": "moss_edit_hq_sft",
        "source": "huggingface",
        "name": "MOSS-Image Edit HQ (SFT 局部精修)",
        "title_zh": "MOSS-Image 高清局部精修编辑 LoRA",
        "architecture": "moss_image",
        "base_model": "OpenMOSS-Team/MOSS-Image-SFT",
        "category": "edit",
        "style_tags": ["all"],
        "recommended_weight": 0.85,
        "trigger_words": [],
        "size_mb": 472.6,
        "filename": "armV7s1-moss-edit-lora.safetensors",
        "subdir": "MOSS/Edit",
        "download_url": "https://huggingface.co/akhaliq/MOSS-Image-Edit-HQ/resolve/main/armV7s1-moss-edit-lora.safetensors",
        "repo_url": "https://huggingface.co/akhaliq/MOSS-Image-Edit-HQ",
        "preview_url": "",
        "reason_zh": "面向 MOSS-Image-SFT 的高清图生图/局部重绘强化适配器，提升人物表情、手部与服装细节精修还原度。",
    },
    {
        "id": "moss_pose_control_sft",
        "source": "huggingface",
        "name": "MOSS-Image Pose Control LoRA (SFT)",
        "title_zh": "MOSS-Image 姿态控图 LoRA",
        "architecture": "moss_image",
        "base_model": "OpenMOSS-Team/MOSS-Image-SFT",
        "category": "control",
        "style_tags": ["all"],
        "recommended_weight": 0.80,
        "trigger_words": [],
        "size_mb": 276.8,
        "filename": "moss_image_sft_pose_control_lora.safetensors",
        "subdir": "MOSS/Control",
        "download_url": "https://huggingface.co/thedeoxen/MOSS-Image-pose-control-lora/resolve/main/moss_image_sft_pose_control_lora.safetensors",
        "repo_url": "https://huggingface.co/thedeoxen/MOSS-Image-pose-control-lora",
        "preview_url": "https://huggingface.co/thedeoxen/MOSS-Image-pose-control-lora/resolve/main/images/boot.jpg",
        "reason_zh": "控制漫画人物复杂动作、双人拥抱与透视站姿的官方兼容 SFT 控图 LoRA。",
    },
    {
        "id": "moss_scribble_control_sft",
        "source": "huggingface",
        "name": "MOSS-Image Scribble Control LoRA (SFT)",
        "title_zh": "MOSS-Image 草图线稿控图 LoRA",
        "architecture": "moss_image",
        "base_model": "OpenMOSS-Team/MOSS-Image-SFT",
        "category": "control",
        "style_tags": ["all", "hand_drawn"],
        "recommended_weight": 0.75,
        "trigger_words": [],
        "size_mb": 276.8,
        "filename": "moss_image_sft_scribble_control_lora.safetensors",
        "subdir": "MOSS/Control",
        "download_url": "https://huggingface.co/thedeoxen/MOSS-Image-scribble-control-lora/resolve/main/moss_image_sft_scribble_control_lora.safetensors",
        "repo_url": "https://huggingface.co/thedeoxen/MOSS-Image-scribble-control-lora",
        "preview_url": "https://huggingface.co/thedeoxen/MOSS-Image-scribble-control-lora/resolve/main/images/espresso.jpg",
        "reason_zh": "将手绘分镜草图或简笔线稿精准转化为成品全彩漫格，适合人机共创精修构图。",
    },
    {
        "id": "moss_manga_colorize",
        "source": "huggingface",
        "name": "MOSS-Image Manga Colorize v2",
        "title_zh": "MOSS-Image 漫画自动上色参考 LoRA",
        "architecture": "moss_image",
        "base_model": "OpenMOSS-Team/MOSS-Image-Base",
        "category": "edit",
        "style_tags": ["full_color_anime", "hand_drawn", "manga2manga"],
        "recommended_weight": 0.80,
        "trigger_words": [],
        "size_mb": 141.8,
        "filename": "moss_colorize_ref_v2.safetensors",
        "subdir": "MOSS/Edit",
        "download_url": "https://huggingface.co/sorryhyun/moss-image-colorize/resolve/main/moss_colorize_ref_v2.safetensors",
        "repo_url": "https://huggingface.co/sorryhyun/moss-image-colorize",
        "preview_url": "https://huggingface.co/sorryhyun/moss-image-colorize/resolve/main/examples/eight_tohyama__11115380.png",
        "reason_zh": "面向黑白漫稿转全彩与参考图上色的专用 LoRA，适合漫画重绘彩化模式。",
    },
    {
        "id": "anima_highres_aesthetic",
        "source": "huggingface",
        "name": "Anima Official High-Res Aesthetic Boost",
        "title_zh": "Anima 官方高分辨率美学强化 LoRA",
        "architecture": "anima",
        "base_model": "CircleStone Anima",
        "category": "style",
        "style_tags": ["full_color_anime", "watercolor_shojo", "hand_drawn", "monochrome_seinen"],
        "recommended_weight": 0.65,
        "trigger_words": [],
        "size_mb": 132.2,
        "filename": "anima-highres-aesthetic-boost.safetensors",
        "subdir": "Anima/画风",
        "download_url": "https://huggingface.co/circlestone-labs/Anima-Official-LoRAs/resolve/main/anima-highres-aesthetic-boost.safetensors",
        "repo_url": "https://huggingface.co/circlestone-labs/Anima-Official-LoRAs",
        "reason_zh": "CircleStone 官方发布的高精细节与动漫美学增强 LoRA，显著提升线条锐度与光影层次。",
    },
    {
        "id": "anima_turbo_v02",
        "source": "huggingface",
        "name": "Anima Official Turbo LoRA v0.2",
        "title_zh": "Anima 官方高速采样加速 LoRA",
        "architecture": "anima",
        "base_model": "CircleStone Anima",
        "category": "speed",
        "style_tags": ["all"],
        "recommended_weight": 0.85,
        "trigger_words": [],
        "size_mb": 142.0,
        "filename": "anima-turbo-lora-v0.2.safetensors",
        "subdir": "Anima/加速",
        "download_url": "https://huggingface.co/circlestone-labs/Anima-Official-LoRAs/resolve/main/anima-turbo-lora-v0.2.safetensors",
        "repo_url": "https://huggingface.co/circlestone-labs/Anima-Official-LoRAs",
        "reason_zh": "Anima 官方蒸馏加速 LoRA，可大幅缩短单页多格分镜的迭代出图时间。",
    },
    {
        "id": "anima_painterly_rutkowski",
        "source": "huggingface",
        "name": "Anima Official Painterly Brushwork Style",
        "title_zh": "Anima 官方厚涂手绘质感画风 LoRA",
        "architecture": "anima",
        "base_model": "CircleStone Anima",
        "category": "style",
        "style_tags": ["full_color_anime", "hand_drawn", "watercolor_shojo"],
        "recommended_weight": 0.55,
        "trigger_words": [],
        "size_mb": 132.2,
        "filename": "anima-greg-rutkowski-style.safetensors",
        "subdir": "Anima/画风",
        "download_url": "https://huggingface.co/circlestone-labs/Anima-Official-LoRAs/resolve/main/anima-greg-rutkowski-style.safetensors",
        "repo_url": "https://huggingface.co/circlestone-labs/Anima-Official-LoRAs",
        "reason_zh": "Anima 官方厚涂手绘笔触风格 LoRA，为全彩画面注入丰富的手绘明暗与肌理。",
    },
]

CURATED_LORA_MAP: dict[str, dict[str, Any]] = {item["id"]: item for item in CURATED_LORA_CATALOG}


# ============================================================================
# 2. User-Local Preferences (`~/.mangaflow/studio_prefs.json`) & Directory Resolution
# ============================================================================

def _read_studio_prefs() -> dict[str, Any]:
    if not STUDIO_PREFS_FILE.is_file():
        return {}
    try:
        parsed = json.loads(STUDIO_PREFS_FILE.read_text(encoding="utf-8-sig"))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def make_ssl_context() -> ssl.SSLContext:
    """Build strict verified TLS context preferring `certifi` CA bundle when installed."""
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _write_studio_prefs(prefs: dict[str, Any]) -> None:
    STUDIO_PREFS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = STUDIO_PREFS_FILE.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(prefs, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, STUDIO_PREFS_FILE)


def _mask_secret(raw: str) -> str:
    s = str(raw or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "***"
    return f"{s[:4]}...{s[-5:]}"


def _get_effective_civitai_key(override: str | None = None) -> str:
    if override and str(override).strip():
        return str(override).strip()
    prefs = _read_studio_prefs()
    saved = str(prefs.get("civitai_api_key") or "").strip()
    if saved:
        return saved
    return str(os.environ.get("CIVITAI_API_KEY") or "").strip()


def _get_effective_hf_token(override: str | None = None) -> str:
    if override and str(override).strip():
        return str(override).strip()
    prefs = _read_studio_prefs()
    saved = str(prefs.get("hf_token") or "").strip()
    if saved:
        return saved
    return str(os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or "").strip()


def _get_allow_relaxed_ssl() -> bool:
    prefs = _read_studio_prefs()
    return bool(prefs.get("allow_relaxed_ssl", False))


def _ssl_arg_for_url(url: str) -> Any:
    """Return aiohttp `ssl` argument for `url`: strict `certifi` TLS for HTTPS, `False` only if opted in."""
    if not str(url or "").lower().startswith("https://"):
        return None
    if _get_allow_relaxed_ssl():
        return False
    return make_ssl_context()


def resolve_comfy_loras_dir() -> Path:
    """Resolve ComfyUI LoRAs directory: prefs -> COMFYUI_LORAS_DIR -> auto-detect -> ~/.mangaflow/loras."""
    prefs = _read_studio_prefs()
    pref_dir = str(prefs.get("comfyui_loras_dir") or "").strip()
    if pref_dir:
        return Path(pref_dir).expanduser().resolve()

    env_dir = str(os.environ.get("COMFYUI_LORAS_DIR") or "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    for candidate in AUTO_DETECT_COMFY_LORA_DIRS:
        try:
            if candidate.is_dir():
                return candidate.resolve()
        except OSError:
            continue

    return (STUDIO_PREFS_FILE.parent / "loras").resolve()


def set_comfy_loras_dir(path_str: str) -> Path:
    """Validate/create ComfyUI LoRAs directory and persist to `~/.mangaflow/studio_prefs.json`."""
    raw = str(path_str or "").strip()
    if not raw:
        raise ValueError("loras_dir cannot be empty.")
    target = Path(raw).expanduser().resolve()
    if target.exists() and not target.is_dir():
        raise ValueError(f"Path exists and is not a directory: {target}")
    target.mkdir(parents=True, exist_ok=True)
    prefs = _read_studio_prefs()
    prefs["comfyui_loras_dir"] = str(target)
    _write_studio_prefs(prefs)
    return target


def scan_installed_loras(loras_dir: Path | str | None = None) -> dict[str, str]:
    """Recursively scan `.safetensors` under `loras_dir`.

    Returns `{ lowercase_basename: os_normalized_rel_path }`, e.g.:
    `{"moss-image-anime-lora-comfyui.safetensors": "MOSS\\Style\\MOSS-Image-Anime-LoRA-ComfyUI.safetensors"}`
    so ComfyUI `LoraLoaderModelOnly` can load it immediately.
    """
    root = Path(loras_dir).expanduser().resolve() if loras_dir is not None else resolve_comfy_loras_dir()
    installed: dict[str, str] = {}
    if not root.is_dir():
        return installed
    try:
        for dirpath, _dirnames, filenames in os.walk(root):
            for fname in sorted(filenames):
                low = fname.lower()
                if not low.endswith(".safetensors"):
                    continue
                full = Path(dirpath) / fname
                try:
                    rel = full.relative_to(root)
                except ValueError:
                    continue
                rel_str = os.path.normpath(str(rel))
                # Keep first deterministic match if duplicate filenames exist across subdirs
                installed.setdefault(low, rel_str)
    except OSError as exc:
        LOGGER.warning("Failed scanning LoRA directory %s: %s", root, exc)
    return installed


def get_lora_hub_config() -> dict[str, Any]:
    """Return safe, masked LoRA Hub settings (NEVER exposes raw API keys/tokens)."""
    loras_dir = resolve_comfy_loras_dir()
    civitai_key = _get_effective_civitai_key()
    hf_token = _get_effective_hf_token()
    allow_relaxed = _get_allow_relaxed_ssl()
    installed = scan_installed_loras(loras_dir)
    return {
        "loras_dir": str(loras_dir),
        "comfyui_loras_dir": str(loras_dir),
        "civitai_api_key_set": bool(civitai_key),
        "civitai_api_key_masked": _mask_secret(civitai_key),
        "hf_token_set": bool(hf_token),
        "hf_token_masked": _mask_secret(hf_token),
        "allow_relaxed_ssl": allow_relaxed,
        "default_search_source": "civitai" if civitai_key else "huggingface",
        "installed_count": len(installed),
    }


def update_lora_hub_config(payload: dict[str, Any]) -> dict[str, Any]:
    """Update and persist user-local LoRA Hub preferences cleanly."""
    prefs = _read_studio_prefs()

    raw_dir = payload.get("loras_dir")
    if raw_dir is None:
        raw_dir = payload.get("comfyui_loras_dir")
    if raw_dir is not None and str(raw_dir).strip():
        target = Path(str(raw_dir).strip()).expanduser().resolve()
        if target.exists() and not target.is_dir():
            raise ValueError(f"Path exists and is not a directory: {target}")
        target.mkdir(parents=True, exist_ok=True)
        prefs["comfyui_loras_dir"] = str(target)

    if payload.get("clear_civitai_api_key"):
        prefs.pop("civitai_api_key", None)
    elif payload.get("civitai_api_key") is not None:
        key_val = str(payload.get("civitai_api_key") or "").strip()
        if key_val:
            prefs["civitai_api_key"] = key_val

    if payload.get("clear_hf_token"):
        prefs.pop("hf_token", None)
    elif payload.get("hf_token") is not None:
        tok_val = str(payload.get("hf_token") or "").strip()
        if tok_val:
            prefs["hf_token"] = tok_val

    if "allow_relaxed_ssl" in payload and payload["allow_relaxed_ssl"] is not None:
        prefs["allow_relaxed_ssl"] = bool(payload["allow_relaxed_ssl"])

    _write_studio_prefs(prefs)
    return get_lora_hub_config()


# ============================================================================
# 3. Path Safety, Secret Redaction & `.safetensors` Magic Header Verification
# ============================================================================

def _strip_url_secrets(url: str) -> str:
    """Remove sensitive query parameters (`token`, `api_key`, `apikey`, `key`) before logging/returning."""
    try:
        parsed = urllib.parse.urlsplit(url)
        q = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
        filtered = [
            (k, v)
            for k, v in q
            if k.lower() not in {"token", "api_key", "apikey", "access_token", "authorization"}
        ]
        new_query = urllib.parse.urlencode(filtered)
        return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, new_query, ""))
    except Exception:
        return url


def _redact_secrets_from_text(text: str, secrets_to_hide: list[str]) -> str:
    out = str(text or "")
    for sec in secrets_to_hide:
        if sec and len(sec) >= 4:
            out = out.replace(sec, "***")
    out = re.sub(r"([?&](?:token|api_key|apikey|access_token)=)[^&\s]+", r"\1***", out, flags=re.IGNORECASE)
    return out


def _sanitize_subdir(subdir: str) -> Path:
    raw = str(subdir or "").strip()
    if not raw:
        return Path()
    norm = raw.replace("\\", "/")
    if norm.startswith("/") or ":" in norm or "\x00" in norm:
        raise ValueError("Invalid subdir: absolute paths and drive letters are not allowed.")
    parts: list[str] = []
    for seg in norm.split("/"):
        if not seg:
            continue
        if seg in (".", "..") or ".." in seg:
            raise ValueError(f"Invalid subdir segment '{seg}': path traversal is forbidden.")
        if any(ch in seg for ch in ('<', '>', '"', '|', '?', '*')):
            raise ValueError(f"Invalid character in subdir segment '{seg}'.")
        parts.append(seg)
    return Path(*parts) if parts else Path()


def _sanitize_filename(filename: str) -> str:
    raw = str(filename or "").strip()
    if not raw:
        raise ValueError("Filename is required.")
    if "\x00" in raw or "/" in raw or "\\" in raw or ":" in raw or ".." in raw:
        raise ValueError("Invalid filename: path separators and traversal sequences are not allowed.")
    if any(ch in raw for ch in ('<', '>', '"', '|', '?', '*')):
        raise ValueError("Invalid character in filename.")
    if "." not in raw:
        raw = f"{raw}.safetensors"
    elif not raw.lower().endswith(".safetensors"):
        raise ValueError("Filename must end with '.safetensors'.")
    if raw.lower() == ".safetensors":
        raise ValueError("Filename stem cannot be empty.")
    return raw


def resolve_safe_lora_dest(loras_dir: Path, filename: str, subdir: str = "") -> tuple[Path, str]:
    """Resolve and strictly confine target LoRA file inside `loras_dir`."""
    root = loras_dir.resolve()
    safe_sub = _sanitize_subdir(subdir)
    safe_file = _sanitize_filename(filename)
    dest = (root / safe_sub / safe_file).resolve()
    if not dest.is_relative_to(root):
        raise ValueError("Target LoRA path escapes ComfyUI loras directory.")
    rel_path = os.path.normpath(str(dest.relative_to(root)))
    return dest, rel_path


def validate_safetensors_header(prefix_bytes: bytes) -> int:
    """Validate `.safetensors` magic header: uint64 LE length in [2, 100 MB) followed by `{`.

    Rejects HTML error pages, redirects, JSON API error blobs, and corrupted files cleanly.
    Returns parsed header length in bytes.
    """
    if len(prefix_bytes) < 9:
        raise ValueError("Downloaded payload is too small to be a valid .safetensors file.")
    header_len = int.from_bytes(prefix_bytes[:8], "little", signed=False)
    if header_len < 2 or header_len >= MAX_SAFETENSORS_HEADER_BYTES:
        snippet = prefix_bytes[:48].decode("utf-8", errors="replace").strip().replace("\n", " ")
        raise ValueError(
            f"Invalid .safetensors header length ({header_len}); server may have returned an HTML or error page ({snippet!r})."
        )
    if prefix_bytes[8:9] != b"{":
        raise ValueError("Invalid .safetensors format: metadata header does not start with '{'.")
    return header_len


def _format_expected_rel_path(filename: str, subdir: str) -> str:
    if subdir:
        return os.path.normpath(os.path.join(subdir.replace("/", os.sep), filename))
    return filename


def _default_subdir_for_arch(architecture: str, category: str = "style") -> str:
    arch = str(architecture or "").strip().lower()
    if arch == "moss_image":
        if category == "character_ref":
            return "MOSS/CharRef"
        if category == "edit":
            return "MOSS/Edit"
        if category == "control":
            return "MOSS/Control"
        return "MOSS/Style"
    if arch == "anima":
        return "Anima/加速" if category == "speed" else "Anima/画风"
    if arch == "sdxl":
        return "SDXL"
    if arch == "flux":
        return "Flux"
    return "Downloaded"


# ============================================================================
# 4. Smart Curated Recommendations & Scoring
# ============================================================================

_STYLE_GROUPS: dict[str, set[str]] = {
    "color_handdrawn": {"full_color_anime", "watercolor_shojo", "hand_drawn", "retro_90s_anime", "webtoon_color"},
    "monochrome": {"monochrome_seinen", "monochrome_shonen", "seinen", "ink_wash"},
}


def _find_installed_match(item: dict[str, Any], installed_map: dict[str, str]) -> str:
    candidates = [str(item.get("filename") or "")] + [str(x) for x in (item.get("alt_filenames") or [])]
    for cand in candidates:
        low = cand.lower()
        if low and low in installed_map:
            return installed_map[low]
    return ""


def _score_curated_item(
    item: dict[str, Any],
    architecture: str,
    style_preset: str,
) -> tuple[int, str]:
    score = 20
    reasons: list[str] = []

    req_arch = str(architecture or "").strip().lower()
    item_arch = str(item.get("architecture") or "").strip().lower()
    if not req_arch or req_arch == "all":
        score += 30
    elif req_arch == item_arch:
        score += 45
        reasons.append(f"匹配 {item_arch.upper()} 架构")
    else:
        score += 5

    req_style = str(style_preset or "").strip().lower()
    tags = [str(t).lower() for t in (item.get("style_tags") or [])]
    if req_style:
        if req_style in tags:
            bonus = 38 if tags and tags[0] == req_style else 34
            score += bonus
            reasons.append("高度契合当前画风")
        elif "all" in tags:
            score += 24
            reasons.append("全画风通用增强")
        else:
            shared = False
            for grp in _STYLE_GROUPS.values():
                if req_style in grp and any(t in grp for t in tags):
                    shared = True
                    break
            if shared:
                score += 20
                reasons.append("相近手绘/色彩体系")
            else:
                score += 6
    else:
        score += 24 if item.get("category") in ("style", "character_ref") else 18

    if item.get("category") == "character_ref":
        score += 5
    elif item.get("category") == "style":
        score += 4

    if "sft" in str(item.get("base_model") or "").lower() and req_arch in ("", "all", "moss_image"):
        score += 3

    final_score = max(1, min(100, score))
    match_reason = " · ".join(reasons) if reasons else "精选验证推荐"
    return final_score, match_reason


def recommend_loras(
    *,
    architecture: str = "",
    style_preset: str = "",
    category: str = "",
    query: str = "",
    download_manager: LoraDownloadManager | None = None,
) -> dict[str, Any]:
    """Return curated LoRAs scored for `architecture` + `style_preset` with local install state."""
    loras_dir = resolve_comfy_loras_dir()
    installed_map = scan_installed_loras(loras_dir)

    arch_filter = str(architecture or "").strip().lower()
    cat_filter = str(category or "").strip().lower()
    q_filter = str(query or "").strip().lower()

    cat_order = {"style": 0, "character_ref": 1, "edit": 2, "control": 3, "speed": 4}
    scored_items: list[dict[str, Any]] = []

    for raw in CURATED_LORA_CATALOG:
        if arch_filter and arch_filter != "all" and raw["architecture"].lower() != arch_filter:
            continue
        if cat_filter and cat_filter != "all":
            if cat_filter == "edit_control":
                if raw["category"] not in ("edit", "control"):
                    continue
            elif raw["category"].lower() != cat_filter:
                continue
        if q_filter:
            haystack = " ".join(
                [
                    raw["id"],
                    raw["name"],
                    raw["title_zh"],
                    raw["base_model"],
                    raw["filename"],
                    raw["reason_zh"],
                    " ".join(raw.get("style_tags") or []),
                    " ".join(raw.get("trigger_words") or []),
                ]
            ).lower()
            if q_filter not in haystack:
                continue

        rel_installed = _find_installed_match(raw, installed_map)
        score, match_reason = _score_curated_item(raw, arch_filter or raw["architecture"], style_preset)
        raw_preview = str(raw.get("preview_url") or "").strip()
        entry = {
            **{k: v for k, v in raw.items() if k != "alt_filenames"},
            "preview_url": raw_preview,
            "preview_proxy_url": build_preview_proxy_url(raw_preview),
            "expected_rel_path": _format_expected_rel_path(raw["filename"], raw.get("subdir", "")),
            "installed": bool(rel_installed),
            "installed_rel_path": rel_installed,
            "match_score": score,
            "match_reason": match_reason,
            "is_top_match": bool(score >= 82 and raw["category"] in ("style", "character_ref")),
        }
        scored_items.append(entry)

    scored_items.sort(
        key=lambda x: (-int(x["match_score"]), cat_order.get(str(x["category"]), 9), str(x["name"]).lower())
    )

    return {
        "loras_dir": str(loras_dir),
        "config": get_lora_hub_config(),
        "installed_count": len(installed_map),
        "items": scored_items,
        "downloads": download_manager.list_tasks() if download_manager is not None else [],
    }


# ============================================================================
# 4B. Allowlisted Local Cached Preview Image Proxy (SSRF-Safe + certifi TLS)
# ============================================================================

def validate_preview_url(raw_url: str, *, is_redirect_hop: bool = False) -> str:
    """Strictly allowlist trusted LoRA preview hosts over HTTPS (zero SSRF)."""
    clean = str(raw_url or "").strip()
    if not clean:
        raise ValueError("Preview URL is required.")
    parsed = urllib.parse.urlsplit(clean)
    if parsed.scheme.lower() != "https":
        raise ValueError("Only https:// preview URLs are allowed.")
    if parsed.username or parsed.password:
        raise ValueError("Credentials in preview URL are forbidden.")
    if parsed.port not in (None, 443):
        raise ValueError("Non-standard port in preview URL is forbidden.")
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        raise ValueError("Missing hostname in preview URL.")
    if host in ALLOWED_PREVIEW_HOSTS:
        return clean
    if is_redirect_hop and (host.endswith(".hf.co") or host.endswith(".huggingface.co")):
        return clean
    raise ValueError(f"Preview host '{host}' is not in the trusted LoRA preview allowlist.")


def build_preview_proxy_url(preview_url: str) -> str:
    """Return local cached proxy URL for allowlisted previews, else empty string."""
    clean = str(preview_url or "").strip()
    if not clean:
        return ""
    try:
        validated = validate_preview_url(clean)
    except ValueError:
        return ""
    return f"/api/workbench/loras/preview?url={urllib.parse.quote(validated, safe='')}"


def _sniff_image_content_type(raw_bytes: bytes, declared_ct: str) -> str:
    ct = (declared_ct or "").split(";", 1)[0].strip().lower()
    if ct.startswith("image/") and ct != "image/svg+xml":
        return ct
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    if raw_bytes.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    raise ValueError(f"Upstream preview is not a supported raster image (Content-Type: {ct or 'unknown'}).")


async def fetch_cached_preview(
    session: aiohttp.ClientSession,
    raw_url: str,
) -> tuple[bytes, str]:
    """Fetch and disk-cache an allowlisted LoRA preview image cleanly via strict certifi TLS."""
    url = validate_preview_url(raw_url)
    cache_key = hashlib.sha256(url.encode("utf-8")).hexdigest()
    bin_path = PREVIEW_CACHE_DIR / f"{cache_key}.bin"
    meta_path = PREVIEW_CACHE_DIR / f"{cache_key}.meta.json"

    if bin_path.is_file() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            ct = str(meta.get("content_type") or "image/jpeg")
            if ct.startswith("image/") and ct != "image/svg+xml":
                data = bin_path.read_bytes()
                if data:
                    return data, ct
        except Exception:
            pass

    eff_hf = _get_effective_hf_token()
    current_url = url
    timeout = aiohttp.ClientTimeout(total=18, sock_connect=10, sock_read=15)

    for _hop in range(6):
        req_headers = {"User-Agent": "MangaFlowStudio/1.0", "Accept": "image/avif,image/webp,image/png,image/jpeg,*/*;q=0.8"}
        if _is_hf_host(current_url) and eff_hf:
            req_headers["Authorization"] = f"Bearer {eff_hf}"
        ssl_opt = _ssl_arg_for_url(current_url)
        async with session.get(
            current_url,
            headers=req_headers,
            allow_redirects=False,
            ssl=ssl_opt,
            timeout=timeout,
        ) as resp:
            if resp.status in (301, 302, 303, 307, 308):
                loc = resp.headers.get("Location")
                if not loc:
                    raise RuntimeError(f"Redirect missing Location header (HTTP {resp.status}).")
                next_url = urllib.parse.urljoin(current_url, loc)
                current_url = validate_preview_url(next_url, is_redirect_hop=True)
                continue

            if resp.status >= 400:
                raise RuntimeError(f"Upstream preview returned HTTP {resp.status}.")

            declared_len = int(resp.headers.get("Content-Length") or 0)
            if declared_len > MAX_PREVIEW_BYTES:
                raise ValueError(f"Preview image exceeds {MAX_PREVIEW_BYTES // (1024 * 1024)} MB limit.")

            buf = bytearray()
            async for chunk in resp.content.iter_chunked(65536):
                if not chunk:
                    continue
                buf.extend(chunk)
                if len(buf) > MAX_PREVIEW_BYTES:
                    raise ValueError(f"Preview image exceeds {MAX_PREVIEW_BYTES // (1024 * 1024)} MB limit.")

            img_bytes = bytes(buf)
            content_type = _sniff_image_content_type(img_bytes, resp.headers.get("Content-Type", ""))
            try:
                PREVIEW_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                tmp_bin = PREVIEW_CACHE_DIR / f"{cache_key}.{uuid.uuid4().hex[:6]}.tmp"
                tmp_bin.write_bytes(img_bytes)
                os.replace(tmp_bin, bin_path)
                tmp_meta = PREVIEW_CACHE_DIR / f"{cache_key}.{uuid.uuid4().hex[:6]}.meta.tmp"
                tmp_meta.write_text(
                    json.dumps({"content_type": content_type, "size": len(img_bytes)}, ensure_ascii=False),
                    encoding="utf-8",
                )
                os.replace(tmp_meta, meta_path)
            except OSError as exc:
                LOGGER.debug("Failed writing preview cache %s: %s", bin_path, exc)
            return img_bytes, content_type

    raise RuntimeError("Too many redirects while fetching LoRA preview image.")


# ============================================================================
# 5. Live Online Search: HuggingFace Hub & Civitai API v1
# ============================================================================

def _infer_arch_from_text(text: str, fallback: str = "") -> str:
    low = str(text or "").lower()
    if "moss" in low:
        return "moss_image"
    if "anima" in low:
        return "anima"
    if any(k in low for k in ("flux", "flux.1", "flux.2")):
        return "flux"
    if any(k in low for k in ("sdxl", "illustrious", "pony", "noobai")):
        return "sdxl"
    return fallback or "custom"


def _format_ssl_friendly_error(exc: Exception) -> str:
    msg = str(exc)
    if isinstance(exc, (aiohttp.ClientSSLError, ssl.SSLError)) or "CERTIFICATE_VERIFY_FAILED" in msg or "certificate" in msg.lower():
        return (
            f"TLS/SSL 证书校验失败（{msg}）。请检查系统时间是否准确，或在上方「平台 API Key 与下载设置」中按需开启宽松 TLS 校验。"
        )
    return msg


async def search_huggingface_loras(
    session: aiohttp.ClientSession,
    query: str,
    *,
    architecture: str = "",
    limit: int = 12,
    hf_token: str | None = None,
) -> dict[str, Any]:
    """Search HuggingFace Hub live for real `.safetensors` LoRA files (<= 1.5 GB)."""
    q = str(query or "").strip()
    arch = str(architecture or "").strip().lower()
    if not q:
        if arch == "moss_image":
            q = "moss-image lora"
        elif arch == "anima":
            q = "anima lora"
        elif arch == "flux":
            q = "flux anime lora"
        else:
            q = "anime manga lora"

    eff_token = _get_effective_hf_token(hf_token)
    headers = {"User-Agent": "MangaFlowStudio/1.0"}
    if eff_token:
        headers["Authorization"] = f"Bearer {eff_token}"

    ssl_opt = _ssl_arg_for_url("https://huggingface.co/api/models")
    timeout = aiohttp.ClientTimeout(total=15)
    capped_limit = max(1, min(int(limit or 12), 24))
    params = {
        "search": q,
        "limit": str(min(capped_limit * 2, 32)),
        "sort": "downloads",
        "direction": "-1",
    }

    try:
        async with session.get(
            "https://huggingface.co/api/models",
            params=params,
            headers=headers,
            ssl=ssl_opt,
            timeout=timeout,
        ) as resp:
            if resp.status >= 400:
                body = await resp.text()
                raise RuntimeError(f"HuggingFace 搜索返回 HTTP {resp.status}: {body[:200]}")
            repos = await resp.json()
    except Exception as exc:
        raise RuntimeError(_redact_secrets_from_text(_format_ssl_friendly_error(exc), [eff_token])) from exc

    if not isinstance(repos, list):
        repos = []

    installed_map = scan_installed_loras()
    sem = asyncio.Semaphore(4)

    async def _inspect_repo(repo: dict[str, Any]) -> list[dict[str, Any]]:
        repo_id = str(repo.get("id") or repo.get("modelId") or "").strip()
        if not repo_id:
            return []
        tags = repo.get("tags") if isinstance(repo.get("tags"), list) else []
        async with sem:
            try:
                async with session.get(
                    f"https://huggingface.co/api/models/{repo_id}/tree/main",
                    headers=headers,
                    ssl=ssl_opt,
                    timeout=aiohttp.ClientTimeout(total=8),
                ) as tr:
                    if tr.status != 200:
                        return []
                    files = await tr.json()
            except Exception:
                return []

        if not isinstance(files, list):
            return []

        # Detect sample preview image from root or standard preview directories (`images/`, `assets/`, `examples/`, `samples/`)
        preview_rel_path = ""
        for entry in files:
            if not isinstance(entry, dict) or entry.get("type") != "file":
                continue
            ep = str(entry.get("path") or "")
            if ep.lower().endswith(_IMAGE_EXTS):
                preview_rel_path = ep
                break
        if not preview_rel_path:
            preview_dirs = [
                str(entry.get("path") or "")
                for entry in files
                if isinstance(entry, dict)
                and entry.get("type") == "directory"
                and str(entry.get("path") or "").lower() in ("images", "assets", "examples", "samples", "previews")
            ]
            for pdir_name in preview_dirs[:1]:
                async with sem:
                    try:
                        async with session.get(
                            f"https://huggingface.co/api/models/{repo_id}/tree/main/{urllib.parse.quote(pdir_name, safe='/')}",
                            headers=headers,
                            ssl=ssl_opt,
                            timeout=aiohttp.ClientTimeout(total=6),
                        ) as sub_r:
                            if sub_r.status == 200:
                                sub_files = await sub_r.json()
                                if isinstance(sub_files, list):
                                    for sf in sub_files:
                                        if isinstance(sf, dict) and sf.get("type") == "file":
                                            sp = str(sf.get("path") or "")
                                            if sp.lower().endswith(_IMAGE_EXTS):
                                                preview_rel_path = sp
                                                break
                    except Exception:
                        pass
        repo_preview_url = (
            f"https://huggingface.co/{repo_id}/resolve/main/{urllib.parse.quote(preview_rel_path, safe='/')}"
            if preview_rel_path
            else ""
        )
        repo_preview_proxy_url = build_preview_proxy_url(repo_preview_url)

        found: list[dict[str, Any]] = []
        for f in files:
            if not isinstance(f, dict) or f.get("type") != "file":
                continue
            fpath = str(f.get("path") or "")
            if not fpath.lower().endswith(".safetensors"):
                continue
            lfs = f.get("lfs") if isinstance(f.get("lfs"), dict) else {}
            size_bytes = int(lfs.get("size") or f.get("size") or 0)
            if size_bytes <= 0 or size_bytes > MAX_SEARCH_LORA_BYTES:
                continue
            fname = Path(fpath).name
            inferred_arch = _infer_arch_from_text(f"{repo_id} {fname} {' '.join(str(t) for t in tags)}", arch)
            subdir = _default_subdir_for_arch(inferred_arch)
            encoded_path = urllib.parse.quote(fpath, safe="/")
            dl_url = f"https://huggingface.co/{repo_id}/resolve/main/{encoded_path}"
            rel_installed = installed_map.get(fname.lower(), "")
            found.append(
                {
                    "id": f"hf:{repo_id}:{fname}",
                    "source": "huggingface",
                    "name": f"{repo_id.split('/')[-1]} — {Path(fname).stem}",
                    "title_zh": repo_id,
                    "architecture": inferred_arch,
                    "base_model": next(
                        (str(t).split(":", 1)[1] for t in tags if str(t).startswith("base_model:")),
                        inferred_arch.upper(),
                    ),
                    "category": "style",
                    "style_tags": [],
                    "recommended_weight": 0.70,
                    "trigger_words": [],
                    "size_mb": round(size_bytes / (1024 * 1024), 1),
                    "filename": fname,
                    "subdir": subdir,
                    "expected_rel_path": _format_expected_rel_path(fname, subdir),
                    "download_url": dl_url,
                    "repo_url": f"https://huggingface.co/{repo_id}",
                    "preview_url": repo_preview_url,
                    "preview_proxy_url": repo_preview_proxy_url,
                    "reason_zh": f"HuggingFace 仓库 {repo_id}（下载量 {int(repo.get('downloads') or 0):,}）",
                    "downloads": int(repo.get("downloads") or 0),
                    "likes": int(repo.get("likes") or 0),
                    "installed": bool(rel_installed),
                    "installed_rel_path": rel_installed,
                }
            )
            if len(found) >= 2:
                break
        return found

    nested = await asyncio.gather(*(_inspect_repo(r) for r in repos[: min(len(repos), 16)]))
    items: list[dict[str, Any]] = [item for group in nested for item in group]

    if arch and arch != "all":
        items.sort(key=lambda x: (0 if x["architecture"] == arch else 1, -int(x.get("downloads") or 0)))
    else:
        items.sort(key=lambda x: -int(x.get("downloads") or 0))

    return {
        "source": "huggingface",
        "query": q,
        "architecture": arch,
        "loras_dir": str(resolve_comfy_loras_dir()),
        "items": items[:capped_limit],
    }


_CIVITAI_ARCH_BASE_MODELS: dict[str, list[str]] = {
    "moss_image": ["MOSS Image"],
    "anima": ["Anima"],
    "sdxl": ["SDXL 1.0", "Illustrious", "Pony"],
    "flux": ["Flux.1 D", "Flux.1 S"],
}


def _civitai_version_matches_arch(base_model: str, requested_arch: str) -> bool:
    arch = str(requested_arch or "").strip().lower()
    if not arch or arch == "all":
        return True
    bm = str(base_model or "").strip().lower()
    if arch == "moss_image":
        return "moss" in bm
    if arch == "anima":
        return "anima" in bm
    if arch == "sdxl":
        return any(k in bm for k in ("sdxl", "illustrious", "pony", "noobai"))
    if arch == "flux":
        return "flux" in bm
    return True


def _civitai_arch_boost(base_model: str, model_name: str, requested_arch: str) -> int:
    arch = str(requested_arch or "").strip().lower()
    if not arch or arch == "all":
        return 0
    bm = f"{base_model} {model_name}".lower()
    if arch == "moss_image":
        if "moss" in bm:
            return 3
        if "other" in bm:
            return 1
    elif arch == "anima":
        if "anima" in bm:
            return 3
        if "qwen" in bm:
            return 2
    elif arch == "sdxl":
        if any(k in bm for k in ("sdxl", "illustrious", "pony", "noobai")):
            return 3
    elif arch == "flux":
        if "flux" in bm:
            return 3
    return 0


def _normalize_civitai_thumb_url(url: str) -> str:
    clean = str(url or "").strip()
    if not clean:
        return ""
    return re.sub(r"/original=true(?=/|$)", "/width=640", clean)


def _pick_safe_civitai_preview(version: dict[str, Any]) -> str:
    """Prefer strictly SFW (`nsfwLevel <= 1`, non-video) images and optimize `original=true` -> `width=640`."""
    soft_fallback = ""
    for img in version.get("images") or []:
        if not isinstance(img, dict):
            continue
        url = str(img.get("url") or "").strip()
        if not url:
            continue
        media_type = str(img.get("type") or "image").lower()
        if media_type == "video" or url.lower().endswith((".mp4", ".webm")):
            continue
        nsfw_level = img.get("nsfwLevel")
        nsfw_flag = img.get("nsfw")
        if isinstance(nsfw_level, (int, float)):
            if nsfw_level <= 1:
                return _normalize_civitai_thumb_url(url)
            if nsfw_level <= 2 and not soft_fallback:
                soft_fallback = _normalize_civitai_thumb_url(url)
            continue
        if nsfw_flag in (None, False, "None"):
            return _normalize_civitai_thumb_url(url)
        if nsfw_flag == "Soft" and not soft_fallback:
            soft_fallback = _normalize_civitai_thumb_url(url)
    return soft_fallback


def _pick_civitai_safetensors_file(version: dict[str, Any]) -> dict[str, Any] | None:
    files = version.get("files") if isinstance(version.get("files"), list) else []
    candidates: list[dict[str, Any]] = []
    for f in files:
        if not isinstance(f, dict):
            continue
        name = str(f.get("name") or "")
        if not name.lower().endswith(".safetensors"):
            continue
        size_kb = float(f.get("sizeKB") or 0.0)
        if size_kb > (MAX_SEARCH_LORA_BYTES / 1024):
            continue
        candidates.append(f)
    if not candidates:
        return None
    candidates.sort(key=lambda x: (0 if x.get("primary") else 1, float(x.get("sizeKB") or 0)))
    return candidates[0]


def _pick_civitai_version_and_file(
    versions: list[Any],
    requested_arch: str = "",
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Scan ALL `modelVersions` to select the version matching `requested_arch` with a `.safetensors` file."""
    valid_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for v in versions:
        if not isinstance(v, dict):
            continue
        sf = _pick_civitai_safetensors_file(v)
        if sf is not None:
            valid_pairs.append((v, sf))
    if not valid_pairs:
        return None, None
    arch = str(requested_arch or "").strip().lower()
    if arch and arch != "all":
        for v, sf in valid_pairs:
            if _civitai_version_matches_arch(str(v.get("baseModel") or ""), arch):
                return v, sf
    return valid_pairs[0]


async def search_civitai_loras(
    session: aiohttp.ClientSession,
    query: str,
    *,
    architecture: str = "",
    limit: int = 12,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Search Civitai API v1 live for LORA models using exact `baseModels` + multi-version scanning."""
    q = str(query or "").strip()
    arch = str(architecture or "").strip().lower()

    eff_key = _get_effective_civitai_key(api_key)
    headers = {"User-Agent": "MangaFlowStudio/1.0"}
    if eff_key:
        headers["Authorization"] = f"Bearer {eff_key}"

    capped_limit = max(1, min(int(limit or 12), 24))
    params: list[tuple[str, str]] = [
        ("types", "LORA"),
        ("sort", "Most Downloaded"),
        ("limit", str(min(capped_limit + 8, 30))),
    ]
    if q:
        params.append(("query", q))
    for bm in _CIVITAI_ARCH_BASE_MODELS.get(arch, []):
        params.append(("baseModels", bm))

    ssl_opt = _ssl_arg_for_url("https://civitai.com/api/v1/models")
    timeout = aiohttp.ClientTimeout(total=18)

    try:
        async with session.get(
            "https://civitai.com/api/v1/models",
            params=params,
            headers=headers,
            ssl=ssl_opt,
            timeout=timeout,
        ) as resp:
            if resp.status >= 400:
                body = await resp.text()
                raise RuntimeError(f"Civitai 搜索返回 HTTP {resp.status}: {body[:200]}")
            payload = await resp.json()
    except Exception as exc:
        raise RuntimeError(_redact_secrets_from_text(_format_ssl_friendly_error(exc), [eff_key])) from exc

    models = payload.get("items") if isinstance(payload, dict) and isinstance(payload.get("items"), list) else []
    installed_map = scan_installed_loras()
    results: list[tuple[int, int, dict[str, Any]]] = []

    for m in models:
        if not isinstance(m, dict):
            continue
        model_id = m.get("id")
        model_name = str(m.get("name") or f"Civitai #{model_id}").strip()
        versions = m.get("modelVersions") if isinstance(m.get("modelVersions"), list) else []
        chosen_ver, chosen_file = _pick_civitai_version_and_file(versions, arch)
        if chosen_ver is None or chosen_file is None:
            continue

        fname = Path(str(chosen_file.get("name") or "")).name
        if not fname.lower().endswith(".safetensors"):
            continue
        base_model = str(chosen_ver.get("baseModel") or "Other")
        inferred_arch = _infer_arch_from_text(f"{base_model} {model_name} {fname}", arch)
        subdir = _default_subdir_for_arch(inferred_arch)
        size_mb = round(float(chosen_file.get("sizeKB") or 0.0) / 1024.0, 1)
        dl_url = _strip_url_secrets(
            str(chosen_file.get("downloadUrl") or chosen_ver.get("downloadUrl") or f"https://civitai.com/api/download/models/{chosen_ver.get('id')}")
        )
        trained_words = [str(w).strip() for w in (chosen_ver.get("trainedWords") or []) if str(w).strip()][:8]
        stats = m.get("stats") if isinstance(m.get("stats"), dict) else {}
        dl_count = int(stats.get("downloadCount") or 0)
        rel_installed = installed_map.get(fname.lower(), "")
        boost = _civitai_arch_boost(base_model, model_name, arch)

        preview_url = _pick_safe_civitai_preview(chosen_ver)
        item = {
            "id": f"civitai:{model_id}:{chosen_ver.get('id')}",
            "source": "civitai",
            "modelId": model_id,
            "modelVersionId": chosen_ver.get("id"),
            "name": model_name,
            "title_zh": f"{model_name} ({chosen_ver.get('name') or 'latest'})",
            "architecture": inferred_arch,
            "base_model": base_model,
            "category": "style",
            "style_tags": [],
            "recommended_weight": 0.70,
            "trigger_words": trained_words,
            "size_mb": size_mb,
            "filename": fname,
            "subdir": subdir,
            "expected_rel_path": _format_expected_rel_path(fname, subdir),
            "download_url": dl_url,
            "repo_url": f"https://civitai.com/models/{model_id}",
            "preview_url": preview_url,
            "preview_proxy_url": build_preview_proxy_url(preview_url),
            "downloads": dl_count,
            "likes": int(stats.get("thumbsUpCount") or stats.get("favoriteCount") or 0),
            "reason_zh": f"Civitai {base_model} · {dl_count:,} 次下载"
            + (f" · 触发词: {', '.join(trained_words[:3])}" if trained_words else ""),
            "installed": bool(rel_installed),
            "installed_rel_path": rel_installed,
        }
        results.append((boost, dl_count, item))

    results.sort(key=lambda tup: (-tup[0], -tup[1]))
    return {
        "source": "civitai",
        "query": q,
        "architecture": arch,
        "civitai_api_key_set": bool(eff_key),
        "loras_dir": str(resolve_comfy_loras_dir()),
        "items": [tup[2] for tup in results[:capped_limit]],
    }


async def resolve_civitai_download_target(
    session: aiohttp.ClientSession,
    raw_url: str,
    *,
    api_key: str | None = None,
    preferred_architecture: str = "",
) -> dict[str, Any] | None:
    """Resolve a Civitai `/models/<id>` page URL or `/api/download/models/<ver_id>` URL to exact file metadata."""
    clean_url = str(raw_url or "").strip()
    m_page = _CIVITAI_MODEL_PAGE_RE.match(clean_url)
    m_dl = _CIVITAI_DOWNLOAD_API_RE.match(clean_url)
    if not m_page and not m_dl:
        return None

    eff_key = _get_effective_civitai_key(api_key)
    headers = {"User-Agent": "MangaFlowStudio/1.0"}
    if eff_key:
        headers["Authorization"] = f"Bearer {eff_key}"
    ssl_opt = _ssl_arg_for_url("https://civitai.com/api/v1/models")
    timeout = aiohttp.ClientTimeout(total=15)

    try:
        if m_page:
            model_id = m_page.group(1)
            query_str = m_page.group(2) or ""
            qmap = urllib.parse.parse_qs(query_str)
            wanted_ver = (qmap.get("modelVersionId") or [""])[0]
            async with session.get(
                f"https://civitai.com/api/v1/models/{model_id}",
                headers=headers,
                ssl=ssl_opt,
                timeout=timeout,
            ) as resp:
                if resp.status >= 400:
                    raise RuntimeError(f"无法解析 Civitai 模型 #{model_id}（HTTP {resp.status}）")
                data = await resp.json()
            versions = data.get("modelVersions") if isinstance(data.get("modelVersions"), list) else []
            chosen_ver: dict[str, Any] | None = None
            sf: dict[str, Any] | None = None
            if wanted_ver:
                chosen_ver = next((v for v in versions if str(v.get("id")) == str(wanted_ver)), None)
                if isinstance(chosen_ver, dict):
                    sf = _pick_civitai_safetensors_file(chosen_ver)
            if chosen_ver is None or sf is None:
                chosen_ver, sf = _pick_civitai_version_and_file(versions, preferred_architecture)
            if not isinstance(chosen_ver, dict) or sf is None:
                raise RuntimeError(f"Civitai 模型 #{model_id} 未找到可用的 .safetensors 版本。")
            fname = Path(str(sf.get("name") or "")).name
            dl_url = _strip_url_secrets(
                str(sf.get("downloadUrl") or chosen_ver.get("downloadUrl") or f"https://civitai.com/api/download/models/{chosen_ver.get('id')}")
            )
            base_model = str(chosen_ver.get("baseModel") or "Other")
            return {
                "download_url": dl_url,
                "filename": fname,
                "name": str(data.get("name") or Path(fname).stem),
                "architecture": _infer_arch_from_text(f"{base_model} {data.get('name', '')} {fname}"),
                "base_model": base_model,
            }

        # Direct `/api/download/models/<ver_id>` URL -> optionally fetch metadata to get clean filename
        ver_id = m_dl.group(1)  # type: ignore[union-attr]
        async with session.get(
            f"https://civitai.com/api/v1/model-versions/{ver_id}",
            headers=headers,
            ssl=ssl_opt,
            timeout=timeout,
        ) as resp:
            if resp.status != 200:
                return None
            ver = await resp.json()
        sf = _pick_civitai_safetensors_file(ver) if isinstance(ver, dict) else None
        if sf is None:
            return None
        fname = Path(str(sf.get("name") or "")).name
        base_model = str(ver.get("baseModel") or "Other")
        model_info = ver.get("model") if isinstance(ver.get("model"), dict) else {}
        return {
            "download_url": _strip_url_secrets(clean_url),
            "filename": fname,
            "name": str(model_info.get("name") or ver.get("name") or Path(fname).stem),
            "architecture": _infer_arch_from_text(f"{base_model} {fname}"),
            "base_model": base_model,
        }
    except Exception as exc:
        raise RuntimeError(_redact_secrets_from_text(_format_ssl_friendly_error(exc), [eff_key])) from exc


# ============================================================================
# 6. Background Atomic Streaming Downloader (`LoraDownloadManager`)
# ============================================================================

def _infer_filename_from_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    candidate = urllib.parse.unquote(Path(parsed.path).name)
    if candidate and candidate.lower().endswith(".safetensors"):
        return candidate
    if candidate and "." not in candidate and len(candidate) >= 3:
        return f"{candidate}.safetensors"
    return f"lora_{int(time.time())}.safetensors"


def _is_civitai_host(url: str) -> bool:
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    return host == "civitai.com" or host.endswith(".civitai.com")


def _is_hf_host(url: str) -> bool:
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    return host in ("huggingface.co", "hf.co", "hf-mirror.com") or host.endswith(".huggingface.co")


def _append_query_param(url: str, key: str, value: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    q = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    if not any(k.lower() == key.lower() for k, _ in q):
        q.append((key, value))
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, urllib.parse.urlencode(q), parsed.fragment))


class LoraDownloadManager:
    """Manages background streaming LoRA downloads with atomic writes and WebSocket progress events."""

    def __init__(self, event_hub: WorkbenchEventHub | None = None) -> None:
        self._event_hub = event_hub
        self._tasks: dict[str, dict[str, Any]] = {}
        self._bg_tasks: dict[str, asyncio.Task[Any]] = {}

    def list_tasks(self) -> list[dict[str, Any]]:
        return sorted(self._tasks.values(), key=lambda t: t.get("created_at", ""), reverse=True)[:40]

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        item = self._tasks.get(task_id)
        return dict(item) if item is not None else None

    async def shutdown(self) -> None:
        tasks = list(self._bg_tasks.values())
        for t in tasks:
            if not t.done():
                t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._bg_tasks.clear()

    async def _broadcast(self, event_type: str, task_snapshot: dict[str, Any]) -> None:
        if self._event_hub is None:
            return
        try:
            await self._event_hub.broadcast(event_type, {"task": dict(task_snapshot)}, origin="daemon")
        except Exception:
            pass

    async def start_download(
        self,
        session: aiohttp.ClientSession,
        *,
        lora_id: str = "",
        download_url: str = "",
        filename: str = "",
        subdir: str = "",
        name: str = "",
        architecture: str = "",
        hf_token: str | None = None,
        civitai_api_key: str | None = None,
    ) -> dict[str, Any]:
        """Validate target path & launch an atomic background download task."""
        resolved_lora_id = str(lora_id or "").strip()
        resolved_url = str(download_url or "").strip()
        resolved_filename = str(filename or "").strip()
        resolved_subdir = str(subdir or "").strip()
        resolved_name = str(name or "").strip()

        if resolved_lora_id and resolved_lora_id in CURATED_LORA_MAP:
            cat = CURATED_LORA_MAP[resolved_lora_id]
            resolved_url = resolved_url or str(cat["download_url"])
            resolved_filename = resolved_filename or str(cat["filename"])
            if not subdir:
                resolved_subdir = str(cat.get("subdir") or "")
            resolved_name = resolved_name or str(cat.get("title_zh") or cat.get("name") or resolved_filename)
        elif resolved_lora_id and not resolved_url:
            raise ValueError(f"Unknown curated lora_id '{resolved_lora_id}' and no download_url provided.")

        if not resolved_url:
            raise ValueError("Either a valid curated 'lora_id' or 'download_url' is required.")

        parsed_u = urllib.parse.urlsplit(resolved_url)
        if parsed_u.scheme.lower() not in ("http", "https") or not parsed_u.netloc:
            raise ValueError("download_url must be a valid http(s) URL.")

        # Validate caller-supplied subdir & filename BEFORE any network calls (fast 400 on path traversal!)
        if resolved_subdir:
            _sanitize_subdir(resolved_subdir)
        if resolved_filename:
            _sanitize_filename(resolved_filename)

        # Auto-resolve Civitai model page URLs (`/models/<id>`) or download URLs missing filename
        if _CIVITAI_MODEL_PAGE_RE.match(resolved_url) or (
            _CIVITAI_DOWNLOAD_API_RE.match(resolved_url) and not resolved_filename
        ):
            meta = await resolve_civitai_download_target(
                session,
                resolved_url,
                api_key=civitai_api_key,
                preferred_architecture=architecture,
            )
            if meta is not None:
                resolved_url = meta["download_url"]
                if not resolved_filename:
                    resolved_filename = meta["filename"]
                if not resolved_name:
                    resolved_name = meta["name"]
                if not resolved_subdir:
                    resolved_subdir = _default_subdir_for_arch(meta.get("architecture", ""))

        if not resolved_filename:
            resolved_filename = _infer_filename_from_url(resolved_url)
        if not resolved_name:
            resolved_name = Path(resolved_filename).stem

        loras_dir = resolve_comfy_loras_dir()
        dest_path, comfy_rel_path = resolve_safe_lora_dest(loras_dir, resolved_filename, resolved_subdir)
        sanitized_url = _strip_url_secrets(resolved_url)

        # Deduplicate concurrent download to the exact same destination
        for existing in self._tasks.values():
            if existing["dest_path"] == str(dest_path) and existing["status"] in ("queued", "downloading"):
                return dict(existing)

        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        task_id = f"dl_{uuid.uuid4().hex[:10]}"
        task_state: dict[str, Any] = {
            "id": task_id,
            "lora_id": resolved_lora_id,
            "name": resolved_name,
            "filename": dest_path.name,
            "subdir": resolved_subdir,
            "dest_path": str(dest_path),
            "comfy_rel_path": comfy_rel_path,
            "url": sanitized_url,
            "status": "queued",
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "progress_pct": 0.0,
            "speed_mbps": 0.0,
            "error": None,
            "created_at": now,
            "updated_at": now,
        }
        self._tasks[task_id] = task_state

        bg = asyncio.create_task(
            self._run_download(
                session=session,
                task_id=task_id,
                raw_url=resolved_url,
                dest_path=dest_path,
                hf_token_override=hf_token,
                civitai_key_override=civitai_api_key,
            ),
            name=f"lora-download-{task_id}",
        )
        self._bg_tasks[task_id] = bg
        bg.add_done_callback(lambda _t, tid=task_id: self._bg_tasks.pop(tid, None))
        return dict(task_state)

    async def wait_for_task(self, task_id: str, timeout: float = 300.0) -> dict[str, Any]:
        bg = self._bg_tasks.get(task_id)
        if bg is not None:
            await asyncio.wait_for(asyncio.shield(bg), timeout=timeout)
        state = self.get_task(task_id)
        if state is None:
            raise FileNotFoundError(f"Download task '{task_id}' not found.")
        return state

    async def _run_download(
        self,
        *,
        session: aiohttp.ClientSession,
        task_id: str,
        raw_url: str,
        dest_path: Path,
        hf_token_override: str | None,
        civitai_key_override: str | None,
    ) -> None:
        task = self._tasks[task_id]
        part_path = dest_path.with_name(f"{dest_path.name}.{task_id}.part")
        eff_hf = _get_effective_hf_token(hf_token_override)
        eff_civitai = _get_effective_civitai_key(civitai_key_override)
        secrets_to_hide = [s for s in (eff_hf, eff_civitai) if s]

        try:
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            req_url = raw_url
            req_headers = {"User-Agent": "MangaFlowStudio/1.0"}

            # Inject platform credentials safely (never stored in task["url"]!)
            if _is_civitai_host(req_url) and eff_civitai:
                req_headers["Authorization"] = f"Bearer {eff_civitai}"
                req_url = _append_query_param(req_url, "token", eff_civitai)
            elif _is_hf_host(req_url) and eff_hf:
                req_headers["Authorization"] = f"Bearer {eff_hf}"
            elif eff_civitai and "civitai" in req_url.lower() and not _is_hf_host(req_url):
                req_headers["Authorization"] = f"Bearer {eff_civitai}"
                req_url = _append_query_param(req_url, "token", eff_civitai)

            task["status"] = "downloading"
            task["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            await self._broadcast("lora_download_progress", task)

            # Resilient streaming download with HTTP Range resume + stall watchdog (fixes HF CDN mid-stream stalls!)
            max_attempts = 5
            started_at = time.monotonic()
            last_emit = started_at
            downloaded = 0
            total_bytes = 0
            prefix_buf = bytearray()
            header_validated = False
            expected_header_len = 0

            # Clean stale .part before fresh start
            part_path.unlink(missing_ok=True)
            candidate_urls = [req_url]
            if _is_hf_host(req_url) and "huggingface.co/" in req_url:
                # Secondary fallback URL on retry if primary HF CDN stalls
                candidate_urls.append(req_url.replace("https://huggingface.co/", "https://hf-mirror.com/", 1))

            for attempt in range(max_attempts):
                cur_url = candidate_urls[min(attempt // 2, len(candidate_urls) - 1)]
                ssl_opt = _ssl_arg_for_url(cur_url)
                dl_timeout = aiohttp.ClientTimeout(total=None, sock_connect=25, sock_read=25)
                attempt_headers = dict(req_headers)
                if downloaded > 0:
                    attempt_headers["Range"] = f"bytes={downloaded}-"

                try:
                    async with session.get(
                        cur_url,
                        headers=attempt_headers,
                        allow_redirects=True,
                        ssl=ssl_opt,
                        timeout=dl_timeout,
                    ) as resp:
                        if resp.status == 416 and total_bytes > 0 and downloaded >= total_bytes:
                            break
                        if resp.status >= 400:
                            err_snippet = (await resp.text(errors="replace"))[:240]
                            hint = ""
                            if resp.status in (401, 403):
                                if _is_civitai_host(raw_url):
                                    hint = "（该 Civitai 模型可能需要登录鉴权，请在设置栏填写 Civitai API Key）"
                                elif _is_hf_host(raw_url):
                                    hint = "（该 HuggingFace 模型可能需要访问令牌，请在设置栏填写 HF Token）"
                            raise RuntimeError(f"远端服务器返回 HTTP {resp.status}{hint}: {err_snippet}")

                        if resp.status == 206:
                            # Server honored Range resume!
                            cr = str(resp.headers.get("Content-Range") or "")
                            if "/" in cr:
                                tot_s = cr.rsplit("/", 1)[-1].strip()
                                if tot_s.isdigit():
                                    total_bytes = int(tot_s)
                            open_mode = "ab"
                        else:
                            # Server ignored Range or fresh attempt -> restart file from byte 0
                            downloaded = 0
                            prefix_buf.clear()
                            header_validated = False
                            expected_header_len = 0
                            cl = int(resp.headers.get("Content-Length") or 0)
                            if cl > 0:
                                total_bytes = cl
                            open_mode = "wb"

                        if total_bytes > 0:
                            task["total_bytes"] = total_bytes

                        stall_win_start = time.monotonic()
                        stall_win_bytes = 0
                        with open(part_path, open_mode) as fp:
                            async for chunk in resp.content.iter_chunked(DOWNLOAD_CHUNK_BYTES):
                                if not chunk:
                                    continue
                                if not header_validated:
                                    prefix_buf.extend(chunk[: max(0, 64 - len(prefix_buf))])
                                    if len(prefix_buf) >= 9:
                                        expected_header_len = validate_safetensors_header(bytes(prefix_buf))
                                        header_validated = True

                                fp.write(chunk)
                                clen = len(chunk)
                                downloaded += clen
                                stall_win_bytes += clen
                                now_mono = time.monotonic()
                                elapsed = max(0.05, now_mono - started_at)
                                task["downloaded_bytes"] = downloaded
                                if total_bytes > 0:
                                    task["progress_pct"] = round(min(99.9, (downloaded / total_bytes) * 100.0), 1)
                                task["speed_mbps"] = round((downloaded / (1024 * 1024)) / elapsed, 2)
                                task["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")

                                if now_mono - last_emit >= 0.4:
                                    last_emit = now_mono
                                    await self._broadcast("lora_download_progress", task)

                                # Stall watchdog: if < 32 KB received across 15s, trigger Range resume!
                                if now_mono - stall_win_start >= 15.0:
                                    if stall_win_bytes < 32 * 1024:
                                        raise TimeoutError("Download stalled (<32 KB in 15s); resuming via Range")
                                    stall_win_start = now_mono
                                    stall_win_bytes = 0

                    # Completed stream cleanly! Check if full Content-Length reached
                    if total_bytes > 0 and downloaded < total_bytes:
                        raise TimeoutError(f"Short read ({downloaded}/{total_bytes} bytes); resuming via Range")
                    break
                except (TimeoutError, asyncio.TimeoutError, aiohttp.ClientError, OSError) as retry_exc:
                    if attempt + 1 >= max_attempts:
                        raise retry_exc
                    LOGGER.info(
                        "LoRA download retry %d/%d at %d bytes (%s): %s",
                        attempt + 1,
                        max_attempts,
                        downloaded,
                        task_id,
                        retry_exc,
                    )
                    await asyncio.sleep(1.0)

            if not header_validated:
                expected_header_len = validate_safetensors_header(bytes(prefix_buf))
            if downloaded < 8 + expected_header_len:
                raise ValueError(
                    f"Downloaded .safetensors file is truncated ({downloaded} bytes < header {8 + expected_header_len} bytes)."
                )

            os.replace(part_path, dest_path)
            elapsed_total = max(0.05, time.monotonic() - started_at)
            task["downloaded_bytes"] = downloaded
            task["total_bytes"] = downloaded
            task["progress_pct"] = 100.0
            task["speed_mbps"] = round((downloaded / (1024 * 1024)) / elapsed_total, 2)
            task["status"] = "done"
            task["error"] = None
            task["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            await self._broadcast("lora_download_done", task)
        except asyncio.CancelledError:
            try:
                part_path.unlink(missing_ok=True)
            except OSError:
                pass
            task["status"] = "error"
            task["error"] = "下载任务已取消。"
            task["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            raise
        except Exception as exc:
            try:
                part_path.unlink(missing_ok=True)
            except OSError:
                pass
            safe_err = _redact_secrets_from_text(_format_ssl_friendly_error(exc), secrets_to_hide)
            task["status"] = "error"
            task["error"] = safe_err
            task["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            LOGGER.warning("LoRA download failed (%s): %s", task_id, safe_err)
            await self._broadcast("lora_download_done", task)
