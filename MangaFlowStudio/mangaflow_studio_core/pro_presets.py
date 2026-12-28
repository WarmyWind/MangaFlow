"""Curated Beginner-to-Pro Commercial Manga Presets (一键商业预设引擎).

Packages style presets, MOSS/Anima model & LoRA stacks, BiRefNet foreground-protected
background de-detailing, matched commercial CJK lettering fonts, optimal panel resolutions,
and commercial pacing budgets (300-450 chars/page) so a novice never needs to touch
diffusion steps/CFG/flow_shift/LoRA weights while pros retain full surgical override control.
"""

from __future__ import annotations

import copy
import re
import time
from pathlib import Path
from typing import Any

from .font_registry import canonical_font_id
from .project_service import (
    DEFAULT_ANIMA_MODEL,
    DEFAULT_BG_DEDETAIL_SETTINGS,
    DEFAULT_MOSS_MODEL,
    DEFAULT_MOSS_SETTINGS,
    _read_json,
    _resolve_project_dir,
    _write_json,
    get_project_config,
    load_workbench_meta,
    update_project_config,
)
from .scene_store import apply_project_lettering_font


def _resolve_preset_loras_against_local_comfyui(generation_defaults: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Resolve preset LoRAs using the local cached ComfyUI directory when it is available.

    An empty scan means the directory is not configured yet, so the curated names are retained
    for the later live `/object_info` resolver in the rendering backend.
    """
    raw_loras = generation_defaults.get("loras")
    if not isinstance(raw_loras, list):
        return generation_defaults, []
    try:
        from .lora_hub import scan_installed_loras
        from mangaflow.providers.comfyui import resolve_comfyui_lora_name

        installed = scan_installed_loras()
        available = list(installed.values())
    except Exception:
        available = []
    if not available:
        return generation_defaults, []

    resolved: list[dict[str, Any]] = []
    skipped: list[str] = []
    for entry in raw_loras:
        if not isinstance(entry, dict):
            continue
        requested = str(entry.get("name") or "").strip()
        actual = resolve_comfyui_lora_name(requested, available) if requested else None
        if actual is None:
            skipped.append(requested)
            continue
        resolved.append({**entry, "name": actual})
    generation_defaults["loras"] = resolved
    return generation_defaults, skipped

DEFAULT_PRO_PRESET_ID = "healing_watercolor_moss"

PRO_STYLE_PRESETS: list[dict[str, Any]] = [
    {
        "id": "healing_watercolor_moss",
        "name": "日漫治愈全彩手绘水彩",
        "subtitle": "MOSS Scheme A + BiRefNet 背景降细节",
        "tagline": "像剧场版动画绘本一样的温润手绘水彩，人物精致、背景克制留白，零 AI 塑料感。",
        "badge": "新手首选 · 商业验证",
        "recommended_for": ["温情科幻", "治愈日常", "情感恋爱", "剧场版全彩"],
        "accent_gradient": ["#f59e0b", "#ec4899"],
        "style_preset": "watercolor_shojo",
        "color_mode": "full_color",
        "pacing_mode": "lyrical",
        "reading_direction": "rtl",
        "text_orientation": "vertical",
        "style_overrides": {
            "color_mode": "full_color",
            "reading_direction": "rtl",
            "text_orientation": "vertical",
            "enable_pop_out": True,
            "bg_focus_strength": 0.45,
        },
        "generation_defaults": {
            "provider": "comfyui",
            "architecture": "moss_image",
            "model": DEFAULT_MOSS_MODEL,
            "clip_name": "qwen3.5_9b_int8_convrot.safetensors",
            "clip_device": "default",
            "vae_name": "flux2-vae.safetensors",
            "vae_tiled": False,
            "steps": 36,
            "cfg": 3.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "flow_shift": 5.0,
            "denoise": 0.65,
            "loras": [
                {"name": r"MOSS\Style\MOSS-Image-Anime-LoRA.safetensors", "strength": 0.38, "enabled": True},
                {"name": r"MOSS\Style\Emotional_Watercolor_Moss.safetensors", "strength": 0.42, "enabled": True},
            ],
            "moss_use_json_layout": True,
            "moss_skip_neg_layer": DEFAULT_MOSS_SETTINGS["moss_skip_neg_layer"],
            "moss_kv_cache": True,
            "moss_charref_lora": DEFAULT_MOSS_SETTINGS["moss_charref_lora"],
            "moss_charref_strength": 0.90,
            "moss_image_strength": 1.0,
            "moss_charref_crop_single_view": True,
            "bg_dedetail_enabled": True,
            "bg_dedetail_denoise": 0.68,
            "bg_dedetail_tweaker_lora": DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_tweaker_lora"],
            "bg_dedetail_tweaker_strength": -0.95,
            "bg_dedetail_style_lora": DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_style_lora"],
            "bg_dedetail_style_strength": 0.50,
            "bg_dedetail_fg_expand": 8,
            "bg_dedetail_feather": 6.0,
            "bg_dedetail_steps": 18,
            "bg_dedetail_cfg": 2.4,
            "auto_visual_qa": True,
            "auto_quality_gate": True,
            "max_repair_retries": 2,
        },
        "lettering_fonts": {
            "speech_font": "chill_round",
            "narration_font": "lxgw_wenkai",
            "sfx_font": "smiley_sans",
        },
        "panel_resolution_profile": {
            "aspect_2_1": [1472, 720],
            "aspect_16_9": [1344, 768],
            "aspect_4_3": [1152, 896],
            "aspect_1_1": [1024, 1024],
            "aspect_3_4": [896, 1152],
        },
        "pacing_budget": {
            "chars_per_page_min": 300,
            "chars_per_page_max": 450,
            "target_chars_per_page": 380,
            "recommended_panels_per_page": "3-5 格",
            "breathing_panel_ratio": "每 2 页至少预留 1 格静默空镜/心理呼吸格",
        },
        "export_recommendation": "pdf",
        "beginner_tips": [
            "已自动开启 BiRefNet 仅背景降细节，人物五官 100% 像素级保留，背景自动柔和虚化留白。",
            "已自动搭配「寒蝉半圆体 + 霞鹜文楷 + 得意黑」三合一商用免版权字体方案。",
            "已锁定 MOSS CharRef v2 角色一致性与每页 300-450 字商业叙事节奏。",
        ],
    },
    {
        "id": "shonen_bw_screentone",
        "name": "热血少年黑白网点漫",
        "subtitle": "Jump 连载质感 · 强墨线 + 65LPI 商业网点",
        "tagline": "纯正黑白 G 笔墨线与 65LPI 商业灰阶网点，高反差速度线与张力分镜拉满。",
        "badge": "经典日漫",
        "recommended_for": ["热血战斗", "少年冒险", "悬疑推理", "硬派青年"],
        "accent_gradient": ["#475569", "#0f172a"],
        "style_preset": "shonen_action_ink",
        "color_mode": "monochrome",
        "pacing_mode": "action",
        "reading_direction": "rtl",
        "text_orientation": "vertical",
        "style_overrides": {
            "color_mode": "monochrome",
            "reading_direction": "rtl",
            "text_orientation": "vertical",
            "enable_pop_out": True,
            "bg_focus_strength": 0.25,
        },
        "generation_defaults": {
            "provider": "comfyui",
            "architecture": "anima",
            "model": DEFAULT_ANIMA_MODEL,
            "clip_name": "qwen_3_06b_base.safetensors",
            "clip_device": "default",
            "vae_name": "qwen_image_vae.safetensors",
            "vae_tiled": False,
            "steps": 28,
            "cfg": 4.5,
            "sampler_name": "er_sde",
            "scheduler": "simple",
            "denoise": 0.65,
            "loras": [],
            "bg_dedetail_enabled": False,
            "auto_visual_qa": True,
            "auto_quality_gate": True,
            "max_repair_retries": 2,
        },
        "lettering_fonts": {
            "speech_font": "chill_round",
            "narration_font": "noto_serif_sc",
            "sfx_font": "smiley_sans",
        },
        "panel_resolution_profile": {
            "aspect_2_1": [1472, 720],
            "aspect_16_9": [1344, 768],
            "aspect_4_3": [1152, 896],
            "aspect_1_1": [1024, 1024],
            "aspect_3_4": [896, 1152],
        },
        "pacing_budget": {
            "chars_per_page_min": 300,
            "chars_per_page_max": 420,
            "target_chars_per_page": 350,
            "recommended_panels_per_page": "4-6 格",
            "breathing_panel_ratio": "关键招式与情绪爆发前预留大跨格冲击",
        },
        "export_recommendation": "pdf",
        "beginner_tips": [
            "已切换高反差黑白墨线模式并默认启用 Anima DiT 快速引擎，出图速度更快。",
            "导出后可在「后处理」一键叠加 65LPI 商业网点与纯黑白墨线校准。",
            "自动采用右翻竖排日漫阅读流，呐喊台词自动匹配得意黑粗体。",
        ],
    },
    {
        "id": "cyber_scifi_cinematic",
        "name": "赛博科幻电影感",
        "subtitle": "宽银幕冷暖霓虹 · 90s 复古科幻动画风",
        "tagline": "冷暖霓虹电影光影与精密机械质感并存，宽画幅分镜自带剧场版沉浸感。",
        "badge": "电影宽银幕",
        "recommended_for": ["赛博朋克", "科幻机甲", "都市奇幻", "悬疑动作"],
        "accent_gradient": ["#06b6d4", "#6366f1"],
        "style_preset": "full_color_anime",
        "color_mode": "full_color",
        "pacing_mode": "lyrical",
        "reading_direction": "rtl",
        "text_orientation": "vertical",
        "style_overrides": {
            "color_mode": "full_color",
            "reading_direction": "rtl",
            "text_orientation": "vertical",
            "enable_pop_out": True,
            "bg_focus_strength": 0.55,
        },
        "generation_defaults": {
            "provider": "comfyui",
            "architecture": "moss_image",
            "model": DEFAULT_MOSS_MODEL,
            "clip_name": "qwen3.5_9b_int8_convrot.safetensors",
            "clip_device": "default",
            "vae_name": "flux2-vae.safetensors",
            "vae_tiled": False,
            "steps": 36,
            "cfg": 3.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "flow_shift": 5.0,
            "denoise": 0.65,
            "loras": [
                {
                    "name": r"MOSS\Style\retro-scifi-90s-anime-style-moss-image-sft-epoch-09.safetensors",
                    "strength": 0.60,
                    "enabled": True,
                }
            ],
            "moss_use_json_layout": True,
            "moss_skip_neg_layer": DEFAULT_MOSS_SETTINGS["moss_skip_neg_layer"],
            "moss_kv_cache": True,
            "moss_charref_lora": DEFAULT_MOSS_SETTINGS["moss_charref_lora"],
            "moss_charref_strength": 0.90,
            "moss_image_strength": 1.0,
            "moss_charref_crop_single_view": True,
            "bg_dedetail_enabled": True,
            "bg_dedetail_denoise": 0.58,
            "bg_dedetail_tweaker_lora": DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_tweaker_lora"],
            "bg_dedetail_tweaker_strength": -0.75,
            "bg_dedetail_style_lora": DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_style_lora"],
            "bg_dedetail_style_strength": 0.42,
            "bg_dedetail_fg_expand": 8,
            "bg_dedetail_feather": 6.0,
            "bg_dedetail_steps": 18,
            "bg_dedetail_cfg": 2.4,
            "auto_visual_qa": True,
            "auto_quality_gate": True,
            "max_repair_retries": 2,
        },
        "lettering_fonts": {
            "speech_font": "noto_sans_sc",
            "narration_font": "lxgw_wenkai",
            "sfx_font": "smiley_sans",
        },
        "panel_resolution_profile": {
            "aspect_2_1": [1472, 720],
            "aspect_16_9": [1344, 768],
            "aspect_4_3": [1152, 896],
            "aspect_1_1": [1024, 1024],
            "aspect_3_4": [896, 1152],
        },
        "pacing_budget": {
            "chars_per_page_min": 320,
            "chars_per_page_max": 450,
            "target_chars_per_page": 390,
            "recommended_panels_per_page": "3-4 宽格",
            "breathing_panel_ratio": "每 2 页安排 1 格电影级环境空镜建立世界观",
        },
        "export_recommendation": "pdf",
        "beginner_tips": [
            "针对暗夜霓虹与机械材质优化了背景降噪强度（0.58），保留科幻光晕层次而不凌乱。",
            "自动启用跨格光影连贯性检测，避免同一场景上一格黑夜、下一格白天。",
            "搭配现代无衬线对白体（思源黑体）+ 文艺旁白体（霞鹜文楷），科技感与情绪兼顾。",
        ],
    },
    {
        "id": "guofeng_ink_wash",
        "name": "国风清透水墨",
        "subtitle": "写意丹青墨韵 · 古风武侠与东方仙侠",
        "tagline": "清透宣纸水墨晕染与灵动毛笔线条，古风衣袂飘逸、留白意境悠远。",
        "badge": "东方美学",
        "recommended_for": ["古风武侠", "东方仙侠", "历史传奇", "国风志怪"],
        "accent_gradient": ["#10b981", "#0f766e"],
        "style_preset": "guofeng_ink_wash",
        "color_mode": "ink_wash",
        "pacing_mode": "lyrical",
        "reading_direction": "ltr",
        "text_orientation": "vertical",
        "style_overrides": {
            "color_mode": "ink_wash",
            "reading_direction": "ltr",
            "text_orientation": "vertical",
            "enable_pop_out": True,
            "bg_focus_strength": 0.40,
        },
        "generation_defaults": {
            "provider": "comfyui",
            "architecture": "moss_image",
            "model": DEFAULT_MOSS_MODEL,
            "clip_name": "qwen3.5_9b_int8_convrot.safetensors",
            "clip_device": "default",
            "vae_name": "flux2-vae.safetensors",
            "vae_tiled": False,
            "steps": 34,
            "cfg": 3.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "flow_shift": 5.0,
            "denoise": 0.65,
            "loras": [
                {"name": r"MOSS\Style\Emotional_Watercolor_Moss.safetensors", "strength": 0.45, "enabled": True}
            ],
            "moss_use_json_layout": True,
            "moss_skip_neg_layer": DEFAULT_MOSS_SETTINGS["moss_skip_neg_layer"],
            "moss_kv_cache": True,
            "moss_charref_lora": DEFAULT_MOSS_SETTINGS["moss_charref_lora"],
            "moss_charref_strength": 0.88,
            "moss_image_strength": 1.0,
            "moss_charref_crop_single_view": True,
            "bg_dedetail_enabled": True,
            "bg_dedetail_denoise": 0.62,
            "bg_dedetail_tweaker_lora": DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_tweaker_lora"],
            "bg_dedetail_tweaker_strength": -0.85,
            "bg_dedetail_style_lora": DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_style_lora"],
            "bg_dedetail_style_strength": 0.48,
            "bg_dedetail_fg_expand": 8,
            "bg_dedetail_feather": 6.0,
            "bg_dedetail_steps": 18,
            "bg_dedetail_cfg": 2.4,
            "auto_visual_qa": True,
            "auto_quality_gate": True,
            "max_repair_retries": 2,
        },
        "lettering_fonts": {
            "speech_font": "lxgw_wenkai",
            "narration_font": "lxgw_wenkai",
            "sfx_font": "smiley_sans",
        },
        "panel_resolution_profile": {
            "aspect_2_1": [1472, 720],
            "aspect_16_9": [1344, 768],
            "aspect_4_3": [1152, 896],
            "aspect_1_1": [1024, 1024],
            "aspect_3_4": [896, 1152],
        },
        "pacing_budget": {
            "chars_per_page_min": 300,
            "chars_per_page_max": 440,
            "target_chars_per_page": 370,
            "recommended_panels_per_page": "3-5 格",
            "breathing_panel_ratio": "山水云雾留白空镜提升意境",
        },
        "export_recommendation": "pdf",
        "beginner_tips": [
            "对白与旁白默认使用「霞鹜文楷」书卷楷体，古风韵味拉满且完全免费可商用。",
            "背景降细节自动将杂乱建筑虚化为宣纸水墨留白，突出人物古装剪裁。",
            "采用国漫左起翻页 + 竖排古韵文字排版，阅读自然流畅。",
        ],
    },
    {
        "id": "modern_webtoon_strip",
        "name": "国漫全彩条漫（手机竖屏）",
        "subtitle": "左到右横排气泡 · 手机长图一键直出",
        "tagline": "专为手机竖屏连载打造的高饱和清透彩漫，横排大字号气泡与条漫长图导出无缝衔接。",
        "badge": "条漫爆款",
        "recommended_for": ["都市甜宠", "重生逆袭", "校园日常", "手机条漫连载"],
        "accent_gradient": ["#8b5cf6", "#ec4899"],
        "style_preset": "webtoon_color",
        "color_mode": "full_color",
        "pacing_mode": "balanced",
        "reading_direction": "ltr",
        "text_orientation": "horizontal",
        "style_overrides": {
            "color_mode": "full_color",
            "reading_direction": "ltr",
            "text_orientation": "horizontal",
            "enable_pop_out": True,
            "bg_focus_strength": 0.50,
        },
        "generation_defaults": {
            "provider": "comfyui",
            "architecture": "moss_image",
            "model": DEFAULT_MOSS_MODEL,
            "clip_name": "qwen3.5_9b_int8_convrot.safetensors",
            "clip_device": "default",
            "vae_name": "flux2-vae.safetensors",
            "vae_tiled": False,
            "steps": 32,
            "cfg": 3.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "flow_shift": 5.0,
            "denoise": 0.65,
            "loras": [
                {"name": r"MOSS\Style\MOSS-Image-Anime-LoRA.safetensors", "strength": 0.42, "enabled": True}
            ],
            "moss_use_json_layout": True,
            "moss_skip_neg_layer": DEFAULT_MOSS_SETTINGS["moss_skip_neg_layer"],
            "moss_kv_cache": True,
            "moss_charref_lora": DEFAULT_MOSS_SETTINGS["moss_charref_lora"],
            "moss_charref_strength": 0.90,
            "moss_image_strength": 1.0,
            "moss_charref_crop_single_view": True,
            "bg_dedetail_enabled": False,
            "auto_visual_qa": True,
            "auto_quality_gate": True,
            "max_repair_retries": 2,
        },
        "lettering_fonts": {
            "speech_font": "chill_round",
            "narration_font": "lxgw_wenkai",
            "sfx_font": "smiley_sans",
        },
        "panel_resolution_profile": {
            "aspect_2_1": [1472, 720],
            "aspect_16_9": [1344, 768],
            "aspect_4_3": [1152, 896],
            "aspect_1_1": [1024, 1024],
            "aspect_3_4": [896, 1152],
        },
        "pacing_budget": {
            "chars_per_page_min": 300,
            "chars_per_page_max": 450,
            "target_chars_per_page": 360,
            "recommended_panels_per_page": "3-5 格",
            "breathing_panel_ratio": "手机竖屏滑动留白节奏",
        },
        "export_recommendation": "webtoon",
        "beginner_tips": [
            "自动采用左起阅读 + 横排大字号对白，完美贴合手机条漫平台阅读习惯。",
            "成稿后可直接一键导出「手机条漫长图 PNG（800px 宽平滑分条）」发布连载。",
            "自动开启智能避脸气泡算法，防止对话气泡挡住主角头面部。",
        ],
    },
]

_PRO_PRESET_MAP: dict[str, dict[str, Any]] = {p["id"]: p for p in PRO_STYLE_PRESETS}


STARTER_SAMPLE_STORIES: list[dict[str, Any]] = [
    {
        "id": "starter_healing_scifi",
        "title": "雨夜电车的旧发条",
        "genre": "治愈科幻",
        "badge": "新手推荐 · 温情催泪",
        "pro_preset_id": "healing_watercolor_moss",
        "recommended_pages": 3,
        "cover_gradient": ["#f59e0b", "#ec4899"],
        "preview_hook": "末班高架空轨上，修表少年拾起一位电量将尽却仍紧紧攥着车票的旧型号少女。",
        "story": (
            "深秋十一点四十分，细雨敲打着城际高架空轨的车窗，霓虹在水雾里晕成暖橘与靛蓝的光带。\n"
            "二十二岁的修表学徒林川抱着一只装满黄铜齿轮的工具箱，靠在空荡车厢的角落打盹。他身穿微旧的暖褐帆布夹克，胸前口袋别着一枚祖父留下的老式发条钥匙。\n"
            "列车驶过跨江大桥时，斜对面座位传来轻微的金属轻响。林川抬头，看见一位穿着米白百褶连衣裙的旧型号家务机器人少女正微微前倾，耳侧圆形复古黄铜接口闪烁着最后一点将熄的淡蓝光。\n"
            "「下一站……是海风钟表街吗？」少女的声音像老式留声机般轻柔却断续，她纤细的手指仍死死捏着一张已经被雨水打湿折角的纸质车票，「主人说，修好发条之前，不可以下车……」\n"
            "话音未落，车厢灯光随轨道切换晃了一下，少女眼里的微光彻底熄灭，整个人无力地向前倒去。林川立刻丢下背包跨步接住她，触手却只觉轻盈微凉。\n"
            "他展开少女掌心里那张泛黄的旧车票，背面用钢笔工整写着一行早已褪色的字：『海风街十七号，林氏钟表铺——若她停下，请替我再上一次发条。』\n"
            "林川愣在原地，认出了那是十年前失联的祖父的笔迹。雨滴顺着车窗滑落，广播响起海风街到站的温柔提示。\n"
            "他深吸一口气，小心翼翼将休眠的少女背起，大步迈出车门走进漫天细雨中：「别怕，这一站到了。今晚我就把你的发条修好。」\n"
            "暖黄色的钟表铺台灯重新亮起在雨夜街角，工作台上铺开精致的黄铜游丝与微小焊锡，一场跨越十年的温柔修复刚刚开始。"
        ),
    },
    {
        "id": "starter_campus_youth",
        "title": "夏末天台的第七张谱",
        "genre": "青春校园",
        "badge": "热血清新 · 少年漫感",
        "pro_preset_id": "shonen_bw_screentone",
        "recommended_pages": 3,
        "cover_gradient": ["#38bdf8", "#6366f1"],
        "preview_hook": "社团招新截止前两小时，总躲在天台画分镜的男生，被吉他少女堵在楼梯口递来半张曲谱。",
        "story": (
            "八月末的午后，教学楼天台的铁丝网在蝉鸣与积雨云下泛着刺眼白光，操场上传来管乐社反复走音的练习号声。\n"
            "高二男生周屿盘腿坐在水塔阴影里，校服衬衫袖口卷到手肘，手里那支沾满墨迹的 G 笔正在速写本上飞快划出最后一道速度线。他一直不敢把自己的漫画原稿投进校园祭征稿箱。\n"
            "「抓到你了！整栋楼就只有这里风最大！」铁门被猛地推开，背着磨白琴盒的少女夏晴喘着气冲上天台，高马尾在热风里扬起一道利落弧线，手里举着半张被风吹得哗哗作响的手写吉他谱。\n"
            "「你上星期掉在音乐教室窗台的分镜稿，我捡到了！」夏晴眼睛亮得惊人，直接蹲到周屿面前把曲谱拍在速写本旁，「你画的那个雨中奔跑的鼓手，刚好就是我写了三个月都接不上副歌的旋律！」\n"
            "周屿手一抖，墨水在纸角洇开一个小黑点，耳根瞬间泛红：「那只是随手涂的废稿，校园祭还有两小时就截稿了，根本来不及重画……」\n"
            "「谁说要一个人画完？」夏晴利落地拉开琴盒背带，抽出那把贴满摇滚贴纸的电吉他，迎着天台呼啸的夏风拔出第一声清脆和弦，「我给你配第七首主题曲，你负责把我们此刻的天空画进最后两页！」\n"
            "一阵突如其来的阵风卷起满天草稿纸，两人手忙脚乱扑向铁丝网边缘，却在漫天飞舞的黑白线稿间同时笑出了声。\n"
            "周屿握紧重新蘸满墨水的笔尖，眼神第一次变得无比笃定：「好，那就用这最后两小时，画一话让全校都记住的开篇！」"
        ),
    },
    {
        "id": "starter_mystery_fantasy",
        "title": "雾港钟楼的倒转指针",
        "genre": "悬疑奇幻",
        "badge": "电影光影 · 高能反转",
        "pro_preset_id": "cyber_scifi_cinematic",
        "recommended_pages": 3,
        "cover_gradient": ["#06b6d4", "#7c3aed"],
        "preview_hook": "午夜钟楼敲响第十三声时，侦探掌心的银怀表突然倒转三分钟，窗外站着本该失踪的委托人。",
        "story": (
            "浓雾笼罩着霓虹与蒸汽交错的雾港旧城区，青蓝色探照灯在潮湿石板路上切开一道道冷冽光柱。\n"
            "深夜十一点五十九分，私家侦探沈砚站在钟楼七层的齿轮观测室里，长风衣下摆还沾着码头咸湿的雾气。他举起一枚布满细密符文的银质怀表，借着彩绘玻璃透进的冷月光核对案件档案。\n"
            "三天前，匿名委托人留下这枚停摆的怀表和一句警告：『当雾港大钟敲响第十三声，不要相信任何站在灯影里的人。』随后便从所有监控画面中凭空蒸发。\n"
            "铛——铛——厚重的青铜钟声震得整座塔楼微微颤抖。第十二声余韵尚未消散，头顶巨大的主齿轮忽然发出刺耳逆转摩擦声，第十三声低沉钟鸣穿透浓雾！\n"
            "沈砚掌心的银怀表瞬间泛起冰蓝辉光，秒针以肉眼可见的速度逆时针疾转三圈。窗外原本飘落的雨滴悬停半空，随即化作无数晶莹水珠倒流向夜空。\n"
            "「你终于准时赶到了，沈侦探。」清冷的脚步声从玻璃廊道尽头传来。身披深紫斗篷、佩戴单边全息目镜的失踪委托人苏璃逆光现身，手中提着一盏燃烧着苍白火焰的玻璃提灯。\n"
            "沈砚迅速按住腰间手电，冷静迎上她的目光：「三分钟的时间回溯……你把整座钟楼改造成了时间锚点，到底想藏住什么？」\n"
            "苏璃抬手指向窗外云层骤然撕裂的港湾，那里正缓缓浮现出一艘半透明的幽灵飞艇轮廓：「不是藏住秘密——三分钟后这座港口会被抹去，而你是唯一还记得昨天的人。」"
        ),
    },
]


def list_starter_stories() -> dict[str, Any]:
    """Return curated beginner-friendly Chinese starter sample stories paired with Pro Style Presets."""
    out: list[dict[str, Any]] = []
    for item in STARTER_SAMPLE_STORIES:
        cp = copy.deepcopy(item)
        cp["char_count"] = len(str(cp.get("story") or "").replace("\n", "").strip())
        out.append(cp)
    return {
        "stories": out,
        "count": len(out),
    }


def list_pro_presets() -> dict[str, Any]:
    """Return all curated commercial Manga Pro Presets."""
    return {
        "presets": [copy.deepcopy(p) for p in PRO_STYLE_PRESETS],
        "count": len(PRO_STYLE_PRESETS),
        "default_preset_id": DEFAULT_PRO_PRESET_ID,
    }


def get_pro_preset(preset_id: str) -> dict[str, Any]:
    """Look up a curated Pro Preset by ID."""
    pid = str(preset_id or "").strip()
    preset = _PRO_PRESET_MAP.get(pid)
    if preset is None:
        valid = ", ".join(_PRO_PRESET_MAP.keys())
        raise ValueError(f"Unknown pro preset '{pid}'. Valid presets: {valid}")
    return copy.deepcopy(preset)


def apply_pro_preset_to_project(
    projects_dir: Path,
    project_id: str,
    preset_id: str,
    *,
    apply_fonts: bool = True,
    recompile_prompts: bool = False,
    recompose: bool = False,
) -> dict[str, Any]:
    """One-click apply a curated commercial Pro Preset to a project.

    Updates style preset + overrides, generation defaults (preserving user API credentials),
    BiRefNet BG de-detail settings, active pro preset metadata, and matched commercial lettering fonts.
    """
    preset = get_pro_preset(preset_id)
    pdir = _resolve_project_dir(projects_dir, project_id)
    cur_cfg = get_project_config(projects_dir, project_id)
    cur_gen = cur_cfg.get("generation_defaults") or {}

    gen_patch = copy.deepcopy(preset["generation_defaults"])
    gen_patch, skipped_preset_loras = _resolve_preset_loras_against_local_comfyui(gen_patch)
    # Preserve user external API credentials / custom base_url if already configured
    for secret_key in ("api_key", "base_url", "api_type"):
        if cur_gen.get(secret_key):
            gen_patch[secret_key] = cur_gen[secret_key]

    style_patch = {
        "preset": preset["style_preset"],
        **copy.deepcopy(preset.get("style_overrides") or {}),
    }

    updated_cfg = update_project_config(
        projects_dir,
        project_id,
        {
            "style": style_patch,
            "generation_defaults": gen_patch,
            "recompile_prompts": bool(recompile_prompts),
        },
    )

    # Record active_pro_preset & pacing_budget in workbench_meta.json and manifest.json
    wb_meta = load_workbench_meta(pdir)
    wb_meta["active_pro_preset"] = preset["id"]
    wb_meta["pro_preset_meta"] = {
        "id": preset["id"],
        "name": preset["name"],
        "subtitle": preset["subtitle"],
        "pacing_mode": str(preset.get("pacing_mode") or "balanced"),
        "pacing_budget": preset["pacing_budget"],
        "panel_resolution_profile": preset["panel_resolution_profile"],
        "export_recommendation": preset["export_recommendation"],
        "applied_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "skipped_uninstalled_loras": skipped_preset_loras,
    }
    defaults = wb_meta.setdefault("defaults", {})
    defaults["auto_visual_qa"] = bool(gen_patch.get("auto_visual_qa", True))
    defaults["auto_quality_gate"] = bool(gen_patch.get("auto_quality_gate", True))
    defaults["max_repair_retries"] = int(gen_patch.get("max_repair_retries", 2))
    _write_json(pdir / "workbench_meta.json", wb_meta)

    mpath = pdir / "manifest.json"
    manifest = _read_json(mpath)
    if isinstance(manifest, dict):
        m_meta = manifest.setdefault("metadata", {})
        m_meta["active_pro_preset"] = preset["id"]
        m_meta["pacing_mode"] = str(preset.get("pacing_mode") or "balanced")
        m_meta["target_chars_per_page"] = int(preset["pacing_budget"]["target_chars_per_page"])
        _write_json(mpath, manifest)

    # Apply matched commercial lettering fonts
    lf_spec = preset.get("lettering_fonts") or {}
    lettering_fonts_res: dict[str, Any] = {
        "speech_font": canonical_font_id(str(lf_spec.get("speech_font") or "chill_round")),
        "narration_font": canonical_font_id(str(lf_spec.get("narration_font") or "lxgw_wenkai")),
        "sfx_font": canonical_font_id(str(lf_spec.get("sfx_font") or "smiley_sans")),
    }
    if apply_fonts and lf_spec:
        has_pages = bool(isinstance(manifest, dict) and (manifest.get("pages") or []))
        if has_pages:
            font_res = apply_project_lettering_font(
                projects_dir,
                project_id,
                speech_font=str(lf_spec.get("speech_font") or ""),
                narration_font=str(lf_spec.get("narration_font") or ""),
                sfx_font=str(lf_spec.get("sfx_font") or ""),
                scope="project",
                recompose=bool(recompose),
            )
            lettering_fonts_res = font_res.get("lettering_fonts") or lettering_fonts_res
        else:
            wb_meta = load_workbench_meta(pdir)
            wb_meta["lettering_fonts"] = {
                **lettering_fonts_res,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            _write_json(pdir / "workbench_meta.json", wb_meta)

    final_cfg = get_project_config(projects_dir, project_id)
    pacing = preset["pacing_budget"]
    summary = (
        f"已一键应用「{preset['name']}」商业预设（已自动匹配字体、"
        f"{preset['subtitle']} 及 {pacing['chars_per_page_min']}-{pacing['chars_per_page_max']} 字/页节奏预算）。"
    )
    return {
        "ok": True,
        "project_id": project_id,
        "preset": preset,
        "config": final_cfg,
        "lettering_fonts": lettering_fonts_res,
        "summary": summary,
    }


# ============================================================================
# Visual Director Chips Catalog (镜头语言可视化标签 — 4 Axes x 5 Chips = 20)
# ============================================================================

DIRECTOR_CHIPS_AXES: list[dict[str, Any]] = [
    {
        "id": "framing",
        "label": "景别",
        "chips": [
            {
                "id": "extreme_closeup",
                "label": "眼神特写",
                "axis": "framing",
                "role_hint": "closeup",
                "natural": "extreme close-up portrait framing focusing tightly on expressive eyes and facial emotion",
                "danbooru": "extreme close-up, portrait, face focus",
            },
            {
                "id": "closeup",
                "label": "半身特写",
                "axis": "framing",
                "role_hint": "closeup",
                "natural": "intimate head-and-shoulders close-up framing with crisp facial expression",
                "danbooru": "close-up, upper body, portrait",
            },
            {
                "id": "medium",
                "label": "中景互动",
                "axis": "framing",
                "role_hint": "medium",
                "natural": "balanced medium waist-up framing capturing posture and character interaction",
                "danbooru": "medium shot, cowboy shot",
            },
            {
                "id": "full_body",
                "label": "全身动态",
                "axis": "framing",
                "role_hint": "full",
                "natural": "full-body dynamic framing showing complete outfit silhouette and natural stance",
                "danbooru": "full body, dynamic pose",
            },
            {
                "id": "wide_establishing",
                "label": "大远景空镜",
                "axis": "framing",
                "role_hint": "establishing",
                "natural": "expansive wide establishing shot showcasing architectural depth and atmospheric environment",
                "danbooru": "wide shot, scenery, establishing shot, depth of field",
            },
        ],
    },
    {
        "id": "angle",
        "label": "机位",
        "chips": [
            {
                "id": "eye_level",
                "label": "平视自然",
                "axis": "angle",
                "natural": "natural eye-level camera angle for grounded authentic storytelling",
                "danbooru": "eye-level, straight-on",
            },
            {
                "id": "low_angle",
                "label": "仰视压迫",
                "axis": "angle",
                "natural": "dramatic low-angle upward perspective emphasizing monumental presence and tension",
                "danbooru": "from below, low angle, dramatic angle",
            },
            {
                "id": "high_angle",
                "label": "俯视孤独",
                "axis": "angle",
                "natural": "cinematic high-angle downward perspective conveying vulnerability and spatial isolation",
                "danbooru": "from above, high angle",
            },
            {
                "id": "dutch_tilt",
                "label": "斜角张力",
                "axis": "angle",
                "natural": "dynamic tilted Dutch-angle camera horizon heightening psychological suspense and kinetic impact",
                "danbooru": "dutch angle, tilted frame, dynamic composition",
            },
            {
                "id": "over_shoulder",
                "label": "过肩镜头",
                "axis": "angle",
                "natural": "cinematic over-the-shoulder perspective framing conversation depth between characters",
                "danbooru": "over-the-shoulder, foreground framing",
            },
        ],
    },
    {
        "id": "lighting",
        "label": "光影",
        "chips": [
            {
                "id": "rim_light",
                "label": "逆光剪影",
                "axis": "lighting",
                "natural": "luminous golden-white rim backlighting outlining hair and shoulders with soft bloom",
                "danbooru": "backlighting, rim light, lens flare",
            },
            {
                "id": "sunset_warm",
                "label": "黄昏暖阳",
                "axis": "lighting",
                "natural": "warm golden-hour sunset sunlight casting long nostalgic amber shadows",
                "danbooru": "sunset, golden hour, warm lighting, sunbeams",
            },
            {
                "id": "neon_rain",
                "label": "霓虹雨夜",
                "axis": "lighting",
                "natural": "atmospheric neon-lit rainy night reflections with cool cyan and magenta highlights",
                "danbooru": "night, rain, neon lights, wet reflections",
            },
            {
                "id": "soft_daylight",
                "label": "柔光日常",
                "axis": "lighting",
                "natural": "soft diffused natural window daylight with gentle translucent watercolor shadows",
                "danbooru": "soft lighting, natural daylight, airy atmosphere",
            },
            {
                "id": "high_contrast_noir",
                "label": "黑白强明暗",
                "axis": "lighting",
                "natural": "dramatic high-contrast chiaroscuro lighting with deep sculptural shadows",
                "danbooru": "chiaroscuro, dramatic shadow, high contrast",
            },
        ],
    },
    {
        "id": "emotion",
        "label": "情绪氛围",
        "chips": [
            {
                "id": "healing_warm",
                "label": "治愈温暖",
                "axis": "emotion",
                "natural": "gentle heartwarming serene atmosphere with soft pastel airiness",
                "danbooru": "serene, warm atmosphere, gentle expression",
            },
            {
                "id": "tense_suspense",
                "label": "紧张悬疑",
                "axis": "emotion",
                "natural": "charged suspenseful stillness with sharp focus and uneasy anticipation",
                "danbooru": "tense atmosphere, dramatic shadows, serious expression",
            },
            {
                "id": "climax_burst",
                "label": "热血爆发",
                "axis": "emotion",
                "natural": "explosive high-energy climax momentum with dramatic wind and intense determination",
                "danbooru": "intense, action, dynamic motion, determined expression",
            },
            {
                "id": "melancholy_nostalgia",
                "label": "寂寞回忆",
                "axis": "emotion",
                "natural": "bittersweet nostalgic melancholy mood with quiet breathing space and wistful gaze",
                "danbooru": "melancholy, nostalgic, quiet atmosphere",
            },
            {
                "id": "romantic_sparkle",
                "label": "浪漫心动",
                "axis": "emotion",
                "natural": "tender romantic emotional glow with drifting light particles and soft bokeh",
                "danbooru": "romantic atmosphere, glowing particles, soft bokeh",
            },
        ],
    },
]

_DIRECTOR_CHIP_MAP: dict[str, dict[str, Any]] = {
    chip["id"]: chip
    for axis in DIRECTOR_CHIPS_AXES
    for chip in axis["chips"]
}
_ALL_DIRECTOR_DANBOORU_TOKENS: set[str] = {
    tok.strip().lower()
    for chip in _DIRECTOR_CHIP_MAP.values()
    for tok in str(chip.get("danbooru") or "").split(",")
    if tok.strip()
}
_DIRECTOR_NATURAL_BLOCK_RE = re.compile(r"\s*\[Director:[^\]]*\]", re.IGNORECASE)


def list_director_chips() -> dict[str, Any]:
    """Return the 4-axis Visual Director Chips catalog (framing, angle, lighting, emotion)."""
    return {
        "axes": copy.deepcopy(DIRECTOR_CHIPS_AXES),
        "chips_count": len(_DIRECTOR_CHIP_MAP),
    }


def compile_director_chips_into_prompts(
    base_natural: str,
    base_danbooru: str,
    chip_ids: list[str],
) -> dict[str, Any]:
    """Idempotently compile Visual Director Chips into Natural & Danbooru prompts while preserving character anchors."""
    seen: set[str] = set()
    chosen: list[dict[str, Any]] = []
    for raw_cid in chip_ids or []:
        cid = str(raw_cid or "").strip()
        if not cid or cid in seen:
            continue
        spec = _DIRECTOR_CHIP_MAP.get(cid)
        if spec is None:
            valid = ", ".join(_DIRECTOR_CHIP_MAP.keys())
            raise ValueError(f"Unknown director chip '{cid}'. Valid chips: {valid}")
        seen.add(cid)
        chosen.append(spec)

    # 1. Clean previous [Director: ...] segment from natural prompt so re-application is 100% idempotent
    clean_nat = _DIRECTOR_NATURAL_BLOCK_RE.sub("", str(base_natural or "")).strip()
    if chosen:
        nat_phrase = "; ".join(str(c["natural"]) for c in chosen)
        director_seg = f"[Director: {nat_phrase}]"
        new_natural = f"{clean_nat} {director_seg}".strip() if clean_nat else director_seg
    else:
        new_natural = clean_nat

    # 2. Strip any previously injected director chip tags from danbooru prompt, keeping cast/costume anchors intact
    existing_tags = [t.strip() for t in str(base_danbooru or "").split(",") if t.strip()]
    preserved_tags = [t for t in existing_tags if t.lower() not in _ALL_DIRECTOR_DANBOORU_TOKENS]
    preserved_low = {t.lower() for t in preserved_tags}
    added_tags: list[str] = []
    for c in chosen:
        for tok in str(c.get("danbooru") or "").split(","):
            t = tok.strip()
            if t and t.lower() not in preserved_low:
                preserved_low.add(t.lower())
                added_tags.append(t)
    new_danbooru = ", ".join(preserved_tags + added_tags)

    role_hint: str | None = None
    for c in chosen:
        if c.get("axis") == "framing" and c.get("role_hint"):
            role_hint = str(c["role_hint"])

    return {
        "chips": [c["id"] for c in chosen],
        "role_hint": role_hint,
        "prompt_natural": new_natural,
        "prompt_danbooru": new_danbooru,
    }


# ============================================================================
# Commercial Comic-to-Manga Redraw Modes (4 Curated Redraw Presets — Milestone 6)
# ============================================================================

COMIC_REDRAW_MODES: list[dict[str, Any]] = [
    {
        "id": "webcomic_to_anime_color",
        "name": "原作草稿 → 全彩精绘日漫",
        "subtitle": "村田级商业全彩重构 · 适合 ONE 原作等草稿漫重绘",
        "description": "保留原作经典分镜与剧情张力，全面升维为剧场版全彩手绘日漫，重构人物解剖、衣褶光影与动态特效，彻底告别简笔草稿感。",
        "badge": "村田级精绘 · 强烈推荐",
        "accent_gradient": ["#f59e0b", "#ef4444"],
        "legacy_redraw_mode": "artist_style",
        "recommended_style": "full_color_anime",
        "color_mode": "full_color",
        "recommended_denoise": 0.72,
        "fidelity_default": 0.35,
        "default_layout_mode": "recompose",
        "auto_visual_qa": True,
        "auto_quality_gate": True,
        "recommended_loras": [
            {"name": r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors", "strength": 0.18, "enabled": True},
        ],
        "prompt_directive": (
            "Commercial theatrical full-color Japanese anime manga masterwork redraw elevating rough webcomic linework "
            "into Murata-grade heroic anatomy, crisp thin G-pen ink outlines, grounded deep ink shadows, balanced midtone "
            "exposure without highlight washout, rich cinematic cel-and-painterly lighting, atmospheric smoke and debris, "
            "dynamic kinetic motion, clean borderless full-bleed illustration"
        ),
    },
    {
        "id": "bw_to_full_color",
        "name": "黑白漫画 → 全彩上色重绘",
        "subtitle": "忠实保留原画线稿与构图 · 商业全彩氛围上色",
        "description": "精准锁住黑白原漫的人物表情、构图与动作轮廓，为全页注入高通透日漫彩稿上色、环境光影与层次色温。",
        "badge": "保留原线稿",
        "accent_gradient": ["#6366f1", "#06b6d4"],
        "legacy_redraw_mode": "colorize",
        "recommended_style": "full_color_anime",
        "color_mode": "full_color",
        "recommended_denoise": 0.58,
        "fidelity_default": 0.75,
        "default_layout_mode": "preserve",
        "auto_visual_qa": True,
        "auto_quality_gate": True,
        "recommended_loras": [
            {"name": r"MOSS\Style\MOSS-Image-Anime-LoRA.safetensors", "strength": 0.36, "enabled": True},
        ],
        "prompt_directive": (
            "Vibrant commercial Japanese full-color anime manga colorization faithfully preserving original panel composition, "
            "character poses and crisp ink linework with luminous cel shading, grounded dark shadows, balanced midtones "
            "and clean atmospheric color palette"
        ),
    },
    {
        "id": "bw_remaster_hd",
        "name": "经典黑白 → 高清精修重绘",
        "subtitle": "65LPI 商业网点 · 极致清晰 G 笔墨线",
        "description": "针对低清扫描漫或老连载页面进行无损高清墨线重绘与 65LPI 商业灰阶网点重制，线条锐利干净无摩尔纹。",
        "badge": "纯正黑白网点",
        "accent_gradient": ["#475569", "#0f172a"],
        "legacy_redraw_mode": "remaster",
        "recommended_style": "shonen_action_ink",
        "color_mode": "monochrome",
        "recommended_denoise": 0.55,
        "fidelity_default": 0.80,
        "default_layout_mode": "preserve",
        "auto_visual_qa": True,
        "auto_quality_gate": True,
        "recommended_loras": [],
        "prompt_directive": (
            "High-resolution commercial Japanese monochrome black-and-white manga remaster with razor-sharp G-pen ink lineart, "
            "clean 65LPI screentone shading, dramatic ink contrast and refined anatomy"
        ),
    },
    {
        "id": "style_transfer_2d",
        "name": "风格重构 / 3D转2D日漫",
        "subtitle": "跨次元二维手绘转化 · 统一纯正日漫质感",
        "description": "将 3D 截图、美漫厚涂或混合素材统一重绘为纯正二维手绘日漫分镜，去除塑料 3D 质感并保留清晰镜头调度。",
        "badge": "跨次元重绘",
        "accent_gradient": ["#ec4899", "#8b5cf6"],
        "legacy_redraw_mode": "3d_to_2d",
        "recommended_style": "full_color_anime",
        "color_mode": "full_color",
        "recommended_denoise": 0.66,
        "fidelity_default": 0.55,
        "default_layout_mode": "repanel",
        "auto_visual_qa": True,
        "auto_quality_gate": True,
        "recommended_loras": [
            {"name": r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors", "strength": 0.48, "enabled": True},
        ],
        "prompt_directive": (
            "Authentic hand-drawn 2D Japanese anime manga style transfer converting source panels into refined thin-ink 2D cel "
            "and watercolor illustration with cohesive character design and grounded shadow depth"
        ),
    },
]

_COMIC_REDRAW_MODE_MAP: dict[str, dict[str, Any]] = {m["id"]: m for m in COMIC_REDRAW_MODES}


def list_comic_redraw_modes() -> list[dict[str, Any]]:
    """Return the 4 curated Commercial Comic-to-Manga Redraw modes."""
    return copy.deepcopy(COMIC_REDRAW_MODES)


def get_comic_redraw_mode(mode_id: str | None) -> dict[str, Any] | None:
    """Lookup one curated Commercial Comic-Redraw mode by ID (returns None for legacy RedrawMode names)."""
    if not mode_id:
        return None
    spec = _COMIC_REDRAW_MODE_MAP.get(str(mode_id).strip().lower())
    return copy.deepcopy(spec) if spec else None


def resolve_comic_redraw_loras(mode_id: str | None, *, architecture: str = "moss_image") -> list[dict[str, Any]]:
    """Return ComfyUI-resolved curated style LoRAs for a comic redraw mode (MOSS-Image only)."""
    if str(architecture or "").lower() != "moss_image":
        return []
    spec = get_comic_redraw_mode(mode_id)
    if not spec:
        return []
    raw_loras = spec.get("recommended_loras") or []
    if not raw_loras:
        return []
    resolved_pack, _skipped = _resolve_preset_loras_against_local_comfyui({"loras": copy.deepcopy(raw_loras)})
    return list(resolved_pack.get("loras") or [])

