"""Zero-VRAM Real MP4 Dynamic Animatic Exporter, AI Voiceover (`gflow voice tts --provider edge`),
and Single-Shot Cloud AI Video Upgrade (`gflow video i2v` with strict anti-accidental-spend guardrails).

STRICT SAFETY & ZERO-VRAM GUARANTEES:
- Video encoding uses static CPU `ffmpeg` (`imageio-ffmpeg`, `libx264 -preset veryfast`) — 0 MiB local GPU VRAM!
- Voice synthesis uses `gflow voice tts --provider edge` (0 Flow credits, 0 GPU VRAM), serialized (concurrency=1)
  and SHA-256 cached under `<project>/animatic_cache/tts/`.
- Cloud AI video upgrade (`upgrade_beat_gflow_video`):
  * Dry-run preview (0 credits) unless `confirm_spend is True`.
  * Global concurrency=1 lock (`GflowBusyError` -> HTTP 409 if busy).
  * Always forces `--count 1` and `--max-credits <N>`; NEVER batch-loops, NEVER calls `gflow movie run`.
  * Parses RFC 9457 error JSON (`charged`, `next_action`, `operation_id`); NEVER auto-retries!
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import hashlib
import json
import logging
import math
import os
import random
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import aiohttp
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .animatic import build_animatic_timeline
from .lettering_export import (
    _pick_cjk_font,
    _windows_safe_replace,
    atomic_write_bytes,
    layout_horizontal_lines,
    render_scene_bubbles_overlay_rgba,
    render_scene_page_image,
)
from .localization import build_localized_scene_view, normalize_lang_code
from .project_service import (
    _file_url_for,
    _read_json,
    _resolve_project_dir,
    _write_json,
    load_workbench_meta,
    resolve_project_asset,
)
from .scene_store import load_page_scene

LOGGER = logging.getLogger("mangaflow_studio.animatic_video")

# Global single-task lock for cloud credit-spending gflow video generation (strict concurrency = 1)
_GFLOW_VIDEO_LOCK = threading.Lock()


class GflowBusyError(RuntimeError):
    """Raised when a single-shot cloud gflow video job is already in progress (maps to HTTP 409)."""


def _creation_flags() -> int:
    return int(getattr(subprocess, "CREATE_NO_WINDOW", 0)) if os.name == "nt" else 0


def _gflow_env() -> dict[str, str]:
    env = dict(os.environ)
    env["GFLOW_CLI_UPDATE_CHECK"] = "0"
    env.setdefault("PYTHONUTF8", "1")
    return env


def find_ffmpeg_exe() -> str | None:
    """Locate standalone static CPU `ffmpeg` binary (preferring bundled `imageio-ffmpeg`)."""
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return str(exe)
    except Exception:
        pass
    which = shutil.which("ffmpeg")
    return str(which) if which else None


def find_gflow_exe() -> str | None:
    """Locate local `gflow` CLI binary (`PATH` or `~/.local/bin/gflow.exe`)."""
    which = shutil.which("gflow")
    if which:
        return str(which)
    candidates = [
        Path.home() / ".local" / "bin" / ("gflow.exe" if os.name == "nt" else "gflow"),
        Path.home() / ".local" / "bin" / "gflow",
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def _extract_json_from_cli(raw: str) -> Any:
    """Extract JSON payload cleanly from CLI stdout even if banner text precedes it."""
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        pass
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        s = text.find(open_ch)
        e = text.rfind(close_ch)
        if s != -1 and e > s:
            try:
                return json.loads(text[s : e + 1])
            except Exception:
                continue
    return None


# ============================================================================
# 1. Read-Only `gflow` Preflight (Strictly 0 Credits!)
# ============================================================================

_VIDEO_MODEL_LABELS: dict[str, str] = {
    "veo_3_1_lite": "Veo 3.1 Lite (经济高速 · 推荐)",
    "omni_1_2_flash": "Omni 1.2 Flash (电影质感 · 支持 3-15s)",
    "veo_3_1_lite_lower_priority": "Veo 3.1 Lite LP (低优省点)",
}

_CANONICAL_CLI_MODEL_ALIASES: dict[str, str] = {
    "veo_3_1_lite": "veo-lite",
    "veo-lite": "veo-lite",
    "omni_1_2_flash": "omni-1.2-flash",
    "omni-1.2-flash": "omni-1.2-flash",
    "omni-1.2": "omni-1.2-flash",
    "veo_3_1_lite_lower_priority": "veo-lite-lp",
    "veo-lite-lp": "veo-lite-lp",
}

_RETIRED_VIDEO_MODELS = frozenset(
    {"veo_3_1_fast", "veo-fast", "veo_3_1_quality", "veo-quality", "omni_flash", "omni-flash"}
)


_GFLOW_STATUS_CACHE_LOCK = threading.Lock()
_GFLOW_STATUS_CACHE: dict[str, Any] | None = None
_GFLOW_STATUS_CACHE_TS: float = 0.0
_GFLOW_STATUS_CACHE_TTL_SEC = 30.0


def invalidate_gflow_status_cache() -> None:
    """Clear the 30s `get_gflow_status()` TTL cache (e.g. after a live cloud spend)."""
    global _GFLOW_STATUS_CACHE, _GFLOW_STATUS_CACHE_TS
    with _GFLOW_STATUS_CACHE_LOCK:
        _GFLOW_STATUS_CACHE = None
        _GFLOW_STATUS_CACHE_TS = 0.0


def get_gflow_status(*, force_refresh: bool = False) -> dict[str, Any]:
    """Run strictly read-only, 0-credit `gflow` auth/credits/models preflight + CPU ffmpeg check.

    Caches results for 30s (bypassable via `force_refresh=True` or `?refresh=1`) and runs the two
    read-only CLI probes in parallel on cache miss so Studio Doctor & dry-run quotes feel instant.
    """
    global _GFLOW_STATUS_CACHE, _GFLOW_STATUS_CACHE_TS
    gflow_path = find_gflow_exe()
    ffmpeg_path = find_ffmpeg_exe()

    if not force_refresh:
        with _GFLOW_STATUS_CACHE_LOCK:
            if (
                _GFLOW_STATUS_CACHE is not None
                and (time.monotonic() - _GFLOW_STATUS_CACHE_TS) < _GFLOW_STATUS_CACHE_TTL_SEC
                and _GFLOW_STATUS_CACHE.get("gflow_path") == (gflow_path or "")
                and _GFLOW_STATUS_CACHE.get("ffmpeg_path") == (ffmpeg_path or "")
            ):
                return copy.deepcopy(_GFLOW_STATUS_CACHE)

    base_res: dict[str, Any] = {
        "ok": True,
        "installed": bool(gflow_path),
        "gflow_path": gflow_path or "",
        "authenticated": False,
        "profile": "",
        "email": "",
        "credits": None,
        "active_video_models": [],
        "tts_providers": ["edge", "gemini"],
        "ffmpeg_available": bool(ffmpeg_path),
        "ffmpeg_path": ffmpeg_path or "",
        "zero_vram": True,
    }
    if not gflow_path:
        with _GFLOW_STATUS_CACHE_LOCK:
            _GFLOW_STATUS_CACHE = copy.deepcopy(base_res)
            _GFLOW_STATUS_CACHE_TS = time.monotonic()
        return base_res

    env = _gflow_env()

    def _probe_credits() -> Any:
        try:
            proc = subprocess.run(
                [gflow_path, "credits", "user", "--json"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=12.0,
                env=env,
                creationflags=_creation_flags(),
            )
            return _extract_json_from_cli(proc.stdout)
        except Exception as exc:
            LOGGER.debug("gflow credits user probe skipped: %s", exc)
            return None

    def _probe_models() -> Any:
        try:
            proc_m = subprocess.run(
                [gflow_path, "models", "list", "--json"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10.0,
                env=env,
                creationflags=_creation_flags(),
            )
            return _extract_json_from_cli(proc_m.stdout)
        except Exception as exc:
            LOGGER.debug("gflow models list probe skipped: %s", exc)
            return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fut_credits = pool.submit(_probe_credits)
        fut_models = pool.submit(_probe_models)
        parsed = fut_credits.result()
        m_data = fut_models.result()

    if isinstance(parsed, dict):
        base_res["authenticated"] = bool(parsed.get("authenticated", parsed.get("status") == "ok"))
        base_res["profile"] = str(parsed.get("profile") or "")
        base_res["email"] = str(parsed.get("email") or "")
        if parsed.get("credits") is not None:
            try:
                base_res["credits"] = int(parsed["credits"])
            except (TypeError, ValueError):
                base_res["credits"] = parsed["credits"]

    raw_vmodels = (((m_data or {}).get("video") or {}).get("models") or []) if isinstance(m_data, dict) else []
    active_models: list[dict[str, Any]] = []
    for vm in raw_vmodels:
        if not isinstance(vm, dict):
            continue
        if vm.get("retires_on") is not None:
            continue
        name = str(vm.get("name") or "")
        aliases = [str(a) for a in (vm.get("aliases") or []) if str(a).strip()]
        cli_alias = _CANONICAL_CLI_MODEL_ALIASES.get(name, aliases[0] if aliases else name)
        active_models.append(
            {
                "name": name,
                "alias": cli_alias,
                "aliases": aliases,
                "durations": list(vm.get("durations") or [4, 6, 8]),
                "max_duration": int(vm.get("max_duration") or 8),
                "ref_cap": int(vm.get("ref_cap") or 3),
                "label": _VIDEO_MODEL_LABELS.get(name, cli_alias),
            }
        )
    # Put cheapest recommended `veo-lite` first!
    active_models.sort(key=lambda x: (0 if x["alias"] == "veo-lite" else (1 if x["alias"] == "omni-1.2-flash" else 2)))
    base_res["active_video_models"] = active_models

    with _GFLOW_STATUS_CACHE_LOCK:
        _GFLOW_STATUS_CACHE = copy.deepcopy(base_res)
        _GFLOW_STATUS_CACHE_TS = time.monotonic()

    return base_res


# ============================================================================
# 2. Per-Character AI Voice Casting (`animatic_config.json`)
# ============================================================================

VOICE_CATALOG_BY_LANG: dict[str, list[dict[str, str]]] = {
    "zh": [
        {"id": "zh-CN-YunjianNeural", "label": "云健 · 沉稳磁性男声 (旁白 / 长辈推荐)", "gender": "male", "style": "narration", "lang": "zh"},
        {"id": "zh-CN-YunxiNeural", "label": "云希 · 阳光青年男主", "gender": "male", "style": "hero", "lang": "zh"},
        {"id": "zh-CN-YunxiaNeural", "label": "云夏 · 清澈少年", "gender": "male", "style": "boy", "lang": "zh"},
        {"id": "zh-CN-XiaoxiaoNeural", "label": "晓晓 · 温柔灵动女主", "gender": "female", "style": "heroine", "lang": "zh"},
        {"id": "zh-CN-XiaoyiNeural", "label": "晓伊 · 清脆甜美少女", "gender": "female", "style": "lively", "lang": "zh"},
        {"id": "zh-CN-YunyangNeural", "label": "云扬 · 硬朗干练男声", "gender": "male", "style": "mature", "lang": "zh"},
    ],
    "en": [
        {"id": "en-US-AndrewNeural", "label": "Andrew · Warm Narrator / Hero", "gender": "male", "style": "narration", "lang": "en"},
        {"id": "en-US-AvaNeural", "label": "Ava · Expressive Heroine", "gender": "female", "style": "heroine", "lang": "en"},
        {"id": "en-US-BrianNeural", "label": "Brian · Young Protagonist", "gender": "male", "style": "hero", "lang": "en"},
        {"id": "en-US-EmmaNeural", "label": "Emma · Bright Companion", "gender": "female", "style": "lively", "lang": "en"},
        {"id": "en-US-GuyNeural", "label": "Guy · Seasoned Mentor", "gender": "male", "style": "mature", "lang": "en"},
        {"id": "en-US-JennyNeural", "label": "Jenny · Gentle Clear", "gender": "female", "style": "soft", "lang": "en"},
    ],
    "ja": [
        {"id": "ja-JP-KeitaNeural", "label": "Keita · 男性ナレーション / 主人公", "gender": "male", "style": "hero", "lang": "ja"},
        {"id": "ja-JP-NanamiNeural", "label": "Nanami · 女性ヒロイン", "gender": "female", "style": "heroine", "lang": "ja"},
    ],
    "ko": [
        {"id": "ko-KR-InJoonNeural", "label": "InJoon · 남성 내레이션 / 주인공", "gender": "male", "style": "hero", "lang": "ko"},
        {"id": "ko-KR-SunHiNeural", "label": "SunHi · 여성 히로인", "gender": "female", "style": "heroine", "lang": "ko"},
    ],
}

# Retired Microsoft Edge TTS voices automatically remapped so legacy configs NEVER render silent audio!
_RETIRED_TTS_VOICE_REMAP: dict[str, str] = {
    "zh-CN-YunzeNeural": "zh-CN-YunjianNeural",
}


def _normalize_live_voice_id(voice_id: str) -> str:
    vid = str(voice_id or "").strip()
    return _RETIRED_TTS_VOICE_REMAP.get(vid, vid)


_ZH_SMART_SPEAKER_DEFAULTS: dict[str, str] = {
    "旁白": "zh-CN-YunjianNeural",
    "内心独白": "zh-CN-YunxiNeural",
    "成年小王": "zh-CN-YunxiNeural",
    "小王": "zh-CN-YunxiNeural",
    "少年小王": "zh-CN-YunxiaNeural",
    "老年小王": "zh-CN-YunjianNeural",
    "暮年小王": "zh-CN-YunjianNeural",
    "爱尔莎": "zh-CN-XiaoxiaoNeural",
    "elsa": "zh-CN-XiaoxiaoNeural",
    "原点v7": "zh-CN-XiaoyiNeural",
    "原点": "zh-CN-XiaoyiNeural",
    "独眼帕克": "zh-CN-YunyangNeural",
    "帕克": "zh-CN-YunyangNeural",
    "老张": "zh-CN-YunjianNeural",
    "老店主": "zh-CN-YunjianNeural",
    "父亲": "zh-CN-YunjianNeural",
    "爸爸": "zh-CN-YunjianNeural",
    "爷爷": "zh-CN-YunjianNeural",
    "埼玉": "zh-CN-YunxiNeural",
    "saitama": "zh-CN-YunxiNeural",
    "疫苗人": "zh-CN-YunjianNeural",
    "怪人": "zh-CN-YunjianNeural",
    "小女孩": "zh-CN-XiaoyiNeural",
    "女孩": "zh-CN-XiaoyiNeural",
    "微笑超人": "zh-CN-YunyangNeural",
    "闪电麦克斯": "zh-CN-YunxiNeural",
    "林川": "zh-CN-YunxiNeural",
    "夏晴": "zh-CN-XiaoxiaoNeural",
    "周屿": "zh-CN-YunxiNeural",
    "沈砚": "zh-CN-YunjianNeural",
    "苏璃": "zh-CN-XiaoyiNeural",
}


def _default_voice_for_speaker(speaker: str, lang: str, char_gender_map: dict[str, str], slot_idx: int) -> str:
    sp = str(speaker or "").strip()
    sp_low = sp.lower()
    catalog = VOICE_CATALOG_BY_LANG.get(lang, VOICE_CATALOG_BY_LANG["zh"])

    if lang == "zh":
        if not sp or sp in ("旁白", "narration"):
            return "zh-CN-YunjianNeural"
        if sp in ("系统", "播报", "广播", "AI"):
            return "zh-CN-XiaoyiNeural"
        # 1. Exact full-name match first
        if sp in _ZH_SMART_SPEAKER_DEFAULTS:
            return _ZH_SMART_SPEAKER_DEFAULTS[sp]
        if sp_low in _ZH_SMART_SPEAKER_DEFAULTS:
            return _ZH_SMART_SPEAKER_DEFAULTS[sp_low]
        # 2. Age & role modifiers MUST run BEFORE generic character name substrings (e.g. `小王（少年回忆态）`, `暮年小王`, `老店主`, `父亲`)!
        if any(k in sp for k in ("暮年", "老年", "爷爷", "老伯", "老者", "长老", "老店主", "父亲", "爸爸", "父", "爸", "博士", "老师", "师傅", "大叔", "店长", "院长")):
            return "zh-CN-YunjianNeural"
        if any(k in sp for k in ("少年", "小男孩", "男孩", "弟弟", "儿童", "小孩", "童年")):
            return "zh-CN-YunxiaNeural"
        if any(k in sp for k in ("小女孩", "女孩", "少女", "妹妹", "幼女", "萝莉", "客服", "接待员", "前台", "播音", "广播", "AI", "语音")):
            return "zh-CN-XiaoyiNeural"
        if any(k in sp for k in ("主持人", "怪人", "魔王", "反派", "首领", "队长", "指挥官", "警官", "将军", "老板", "主管", "医生", "保安", "帕克")):
            return "zh-CN-YunyangNeural"
        # 3. Longer character-name substring match
        for key in sorted(_ZH_SMART_SPEAKER_DEFAULTS.keys(), key=len, reverse=True):
            if key and (key in sp or key in sp_low):
                return _ZH_SMART_SPEAKER_DEFAULTS[key]
        if any(k in sp for k in ("妈妈", "母亲", "阿姨", "姐姐", "女", "护士", "秘书", "莎", "晴", "璃", "晓", "娜", "琳")):
            return "zh-CN-XiaoxiaoNeural"
        if any(k in sp for k in ("英雄", "超人", "男主", "青年", "哥哥", "侠")):
            return "zh-CN-YunxiNeural"

    if not sp or sp in ("旁白", "Narrator", "ナレーション", "내레이션"):
        return catalog[0]["id"]

    # Match gender from project manifest characters (exact, normalized base without parenthetical, or substring!)
    sp_base = re.sub(r"[（(][^）)]*[）)]", "", sp).strip()
    sp_base_low = sp_base.lower()
    gender_hint = (
        char_gender_map.get(sp)
        or char_gender_map.get(sp_low)
        or char_gender_map.get(sp_base)
        or char_gender_map.get(sp_base_low)
        or ""
    )
    if not gender_hint and sp_base:
        for cname, cg in char_gender_map.items():
            c_base = re.sub(r"[（(][^）)]*[）)]", "", cname).strip()
            if c_base and (c_base == sp_base or c_base.lower() == sp_base_low or c_base in sp or sp_base in c_base):
                gender_hint = cg
                break
    if not gender_hint:
        if any(
            k in sp or k in sp_low
            for k in (
                "莎", "姐", "妹", "女", "妈", "母", "晴", "璃", "晓", "爱", "娜", "露", "琳",
                "客服", "接待", "girl", "woman", "female", "elsa", "mother", "mom", "sister",
            )
        ):
            gender_hint = "female"
        elif any(
            k in sp or k in sp_low
            for k in (
                "父", "爸", "爷", "男", "弟", "少", "老", "哥", "叔", "帕克", "王", "张",
                "川", "屿", "砚", "埼玉", "疫苗", "怪人", "主持", "主播", "大叔", "店主",
                "boy", "man", "male", "father", "dad", "brother", "elder", "saitama", "parker",
            )
        ):
            gender_hint = "male"

    # Smart role/character nuance for English dubs (`en`)
    if lang == "en":
        if any(k in sp or k in sp_low for k in ("父", "爸", "爷", "老店主", "老张", "暮年", "老年", "帕克", "疫苗", "father", "dad", "elder", "parker")):
            return "en-US-GuyNeural"
        if any(k in sp or k in sp_low for k in ("爱尔莎", "elsa")):
            return "en-US-AvaNeural"
        if any(k in sp or k in sp_low for k in ("小女孩", "原点", "客服", "接待", "girl", "support", "origin")):
            return "en-US-EmmaNeural"
        if any(k in sp or k in sp_low for k in ("小王", "少年", "埼玉", "xiao wang", "saitama")):
            return "en-US-BrianNeural"

    if gender_hint == "female":
        f_pool = [v["id"] for v in catalog if v["gender"] == "female"]
        if f_pool:
            return f_pool[slot_idx % len(f_pool)]
    elif gender_hint == "male":
        m_pool = [v["id"] for v in catalog if v["gender"] == "male"]
        if m_pool:
            return m_pool[slot_idx % len(m_pool)]
    return catalog[slot_idx % len(catalog)]["id"]


_SPEAKER_LABEL_LOCALIZATION: dict[str, dict[str, str]] = {
    "旁白": {"en": "Narrator", "ja": "ナレーション", "ko": "내레이션"},
    "内心独白": {"en": "Inner Voice", "ja": "心の声", "ko": "속마음"},
    "对白": {"en": "Dialogue", "ja": "セリフ", "ko": "대사"},
    "系统": {"en": "System", "ja": "システム", "ko": "시스템"},
    "广播": {"en": "Broadcast", "ja": "放送", "ko": "방송"},
    "播报": {"en": "Broadcast", "ja": "アナウンス", "ko": "안내 방송"},
    "成年小王": {"en": "Xiao Wang", "ja": "シャオワン", "ko": "샤오왕"},
    "少年小王": {"en": "Young Xiao Wang", "ja": "少年シャオワン", "ko": "어린 샤오왕"},
    "暮年小王": {"en": "Elder Xiao Wang", "ja": "老シャオワン", "ko": "노년 샤오왕"},
    "老年小王": {"en": "Elder Xiao Wang", "ja": "老シャオワン", "ko": "노년 샤오왕"},
    "独眼帕克": {"en": "One-Eyed Parker", "ja": "隻眼のパーカー", "ko": "외눈 파커"},
    "原点v7": {"en": "Origin V7", "ja": "オリジンV7", "ko": "오리진 V7"},
    "原点": {"en": "Origin", "ja": "オリジン", "ko": "오리진"},
    "老店主": {"en": "Old Shopkeeper", "ja": "老店主", "ko": "노점주"},
    "父亲": {"en": "Father", "ja": "父", "ko": "아버지"},
    "爸爸": {"en": "Dad", "ja": "父さん", "ko": "아빠"},
    "母亲": {"en": "Mother", "ja": "母", "ko": "어머니"},
    "妈妈": {"en": "Mom", "ja": "母さん", "ko": "엄마"},
    "爷爷": {"en": "Grandpa", "ja": "祖父", "ko": "할아버지"},
    "客服": {"en": "Support AI", "ja": "サポートAI", "ko": "고객 지원 AI"},
    "接待员": {"en": "Clerk", "ja": "受付", "ko": "접수원"},
    "主持人": {"en": "Host", "ja": "司会", "ko": "진행자"},
    "新闻主播": {"en": "News Anchor", "ja": "ニュースキャスター", "ko": "뉴스 앵커"},
    "埼玉": {"en": "Saitama", "ja": "サイタマ", "ko": "사이타마"},
    "疫苗人": {"en": "Vaccine Man", "ja": "ワクチンマン", "ko": "백신맨"},
    "小女孩": {"en": "Little Girl", "ja": "少女", "ko": "어린 소녀"},
    "女孩": {"en": "Girl", "ja": "少女", "ko": "소녀"},
    "微笑超人": {"en": "Smile Man", "ja": "スマイルマン", "ko": "스마일맨"},
    "闪电麦克斯": {"en": "Lightning Max", "ja": "イナズマックス", "ko": "번개 맥스"},
}

_DEFAULT_ROLE_LABELS_BY_LANG: dict[str, dict[str, str]] = {
    "zh": {"narration": "旁白", "thought": "内心独白", "default": "对白"},
    "en": {"narration": "Narrator", "thought": "Inner Voice", "default": "Dialogue"},
    "ja": {"narration": "ナレーション", "thought": "心の声", "default": "セリフ"},
    "ko": {"narration": "내레이션", "thought": "속마음", "default": "대사"},
}


def _localize_speaker_label(speaker: str, kind: str, lang: str) -> str:
    """Translate raw speaker names & fallback role badges cleanly for `en`/`ja`/`ko` subtitles & SRT tracks."""
    eff_lang = str(lang or "zh").strip().lower()
    if eff_lang not in ("zh", "en", "ja", "ko"):
        eff_lang = "zh"
    sp = str(speaker or "").strip()
    defaults = _DEFAULT_ROLE_LABELS_BY_LANG[eff_lang]
    fallback_role = defaults["narration"] if kind == "narration" else (defaults["thought"] if kind == "thought" else defaults["default"])

    if eff_lang == "zh":
        return sp or fallback_role
    if not sp:
        return fallback_role

    # Already non-CJK (e.g. English speaker name in an English track) -> preserve cleanly!
    if eff_lang == "en" and not re.search(r"[\u3400-\u9fff]", sp):
        return sp

    from .localization import _KNOWN_CHAR_NAMES

    merged_map: dict[str, dict[str, str]] = {**_KNOWN_CHAR_NAMES, **_SPEAKER_LABEL_LOCALIZATION}
    sp_low = sp.lower()
    if sp in merged_map and eff_lang in merged_map[sp]:
        return merged_map[sp][eff_lang]
    if sp_low in merged_map and eff_lang in merged_map[sp_low]:
        return merged_map[sp_low][eff_lang]

    # Handle age/state parenthetical modifiers like `小王（少年回忆态）` or `父亲（工程师）`
    sp_base = re.sub(r"[（(][^）)]*[）)]", "", sp).strip()
    if eff_lang == "en":
        if "少年" in sp and ("小王" in sp or "xiaowang" in sp_low):
            return "Young Xiao Wang"
        if ("暮年" in sp or "老年" in sp) and ("小王" in sp or "xiaowang" in sp_low):
            return "Elder Xiao Wang"
    elif eff_lang == "ja":
        if "少年" in sp and "小王" in sp:
            return "少年シャオワン"
        if ("暮年" in sp or "老年" in sp) and "小王" in sp:
            return "老シャオワン"
    elif eff_lang == "ko":
        if "少年" in sp and "小王" in sp:
            return "어린 샤오왕"
        if ("暮年" in sp or "老年" in sp) and "小王" in sp:
            return "노년 샤오왕"

    if sp_base and sp_base in merged_map and eff_lang in merged_map[sp_base]:
        return merged_map[sp_base][eff_lang]

    for key in sorted(merged_map.keys(), key=len, reverse=True):
        if key and (key in sp or key in sp_low) and eff_lang in merged_map[key]:
            return merged_map[key][eff_lang]

    # If still raw Chinese on an English track, never leak garbled Chinese badge onto English cinema subtitles!
    if eff_lang == "en" and re.search(r"[\u3400-\u9fff]", sp):
        return fallback_role
    return sp_base or sp or fallback_role


def _animatic_config_path(pdir: Path) -> Path:
    return pdir / "animatic_config.json"


def _load_animatic_config(pdir: Path) -> dict[str, Any]:
    raw = _read_json(_animatic_config_path(pdir))
    return raw if isinstance(raw, dict) else {"voices_by_lang": {}}


def get_animatic_voice_cast(
    projects_dir: Path,
    project_id: str,
    *,
    lang: str | None = None,
) -> dict[str, Any]:
    """Auto-detect project speakers and merge saved per-character neural voice overrides."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest = _read_json(pdir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    wb_meta = load_workbench_meta(pdir)
    active_lang = str(wb_meta.get("active_language") or manifest.get("language") or "zh")
    eff_lang = normalize_lang_code(lang) if lang else (active_lang if active_lang in VOICE_CATALOG_BY_LANG else "zh")

    char_gender_map: dict[str, str] = {}
    for ch in manifest.get("characters") or []:
        if not isinstance(ch, dict):
            continue
        nm = str(ch.get("name") or "").strip()
        gt = str(ch.get("gender_tag") or "").lower()
        if nm:
            g = "female" if "girl" in gt or "female" in gt else ("male" if "boy" in gt or "male" in gt else "")
            if g:
                char_gender_map[nm] = g
                char_gender_map[nm.lower()] = g

    tl = build_animatic_timeline(projects_dir, project_id, language=eff_lang)
    speaker_stats: dict[str, dict[str, Any]] = {}
    for beat in tl.get("beats") or []:
        cap = str(beat.get("caption_text") or "").strip()
        if not cap:
            continue
        sp = str(beat.get("speaker") or "").strip() or "旁白"
        st = speaker_stats.setdefault(sp, {"beat_count": 0, "sample_line": cap[:60]})
        st["beat_count"] += 1

    if "旁白" not in speaker_stats:
        speaker_stats["旁白"] = {"beat_count": 0, "sample_line": ""}

    # Also include named project characters so users can pre-cast before dialogue appears
    for ch in manifest.get("characters") or []:
        if isinstance(ch, dict):
            nm = str(ch.get("name") or "").strip()
            if nm and nm not in speaker_stats:
                speaker_stats[nm] = {"beat_count": 0, "sample_line": ""}

    cfg = _load_animatic_config(pdir)
    saved_lang = ((cfg.get("voices_by_lang") or {}).get(eff_lang) or {}) if isinstance(cfg.get("voices_by_lang"), dict) else {}

    ordered_names = ["旁白"] + [k for k in speaker_stats.keys() if k != "旁白"]
    speakers_out: list[dict[str, Any]] = []
    for idx, sp_name in enumerate(ordered_names):
        ov = saved_lang.get(sp_name) if isinstance(saved_lang.get(sp_name), dict) else {}
        raw_voice_id = str(ov.get("voice") or "").strip() or _default_voice_for_speaker(sp_name, eff_lang, char_gender_map, idx)
        voice_id = _normalize_live_voice_id(raw_voice_id)
        rate = str(ov.get("rate") or "+0%").strip() or "+0%"
        pitch = str(ov.get("pitch") or "+0Hz").strip() or "+0Hz"
        speakers_out.append(
            {
                "speaker": sp_name,
                "voice": voice_id,
                "rate": rate,
                "pitch": pitch,
                "beat_count": int(speaker_stats[sp_name]["beat_count"]),
                "sample_line": str(speaker_stats[sp_name]["sample_line"]),
            }
        )

    return {
        "ok": True,
        "project_id": project_id,
        "language": eff_lang,
        "speakers": speakers_out,
        "voice_catalog": copy.deepcopy(VOICE_CATALOG_BY_LANG.get(eff_lang, VOICE_CATALOG_BY_LANG["zh"])),
        "all_voice_catalogs": copy.deepcopy(VOICE_CATALOG_BY_LANG),
    }


def set_animatic_voice_cast(
    projects_dir: Path,
    project_id: str,
    voices: dict[str, Any] | list[dict[str, Any]],
    *,
    lang: str | None = None,
) -> dict[str, Any]:
    """Persist per-character voice casting overrides into `<project>/animatic_config.json`."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    wb_meta = load_workbench_meta(pdir)
    active_lang = str(wb_meta.get("active_language") or "zh")
    eff_lang = normalize_lang_code(lang) if lang else (active_lang if active_lang in VOICE_CATALOG_BY_LANG else "zh")

    cfg = _load_animatic_config(pdir)
    by_lang = cfg.setdefault("voices_by_lang", {})
    lang_map = dict(by_lang.get(eff_lang) or {})

    entries: list[tuple[str, dict[str, Any]]] = []
    if isinstance(voices, dict):
        for sp, spec in voices.items():
            if isinstance(spec, dict):
                entries.append((str(sp).strip(), spec))
            elif isinstance(spec, str) and spec.strip():
                entries.append((str(sp).strip(), {"voice": spec.strip()}))
    elif isinstance(voices, list):
        for item in voices:
            if isinstance(item, dict) and str(item.get("speaker") or "").strip():
                entries.append((str(item["speaker"]).strip(), item))
    else:
        raise ValueError("voices must be a dict or list of speaker voice configs.")

    for sp_name, spec in entries:
        if not sp_name:
            continue
        prev = lang_map.get(sp_name) if isinstance(lang_map.get(sp_name), dict) else {}
        voice_id = _normalize_live_voice_id(str(spec.get("voice") or prev.get("voice") or "").strip())
        rate = str(spec.get("rate") if spec.get("rate") is not None else (prev.get("rate") or "+0%")).strip() or "+0%"
        pitch = str(spec.get("pitch") if spec.get("pitch") is not None else (prev.get("pitch") or "+0Hz")).strip() or "+0Hz"
        if not re.fullmatch(r"[+-]?\d{1,3}%", rate):
            rate = "+0%"
        if not rate.startswith(("+", "-")):
            rate = f"+{rate}"
        if not re.fullmatch(r"[+-]?\d{1,3}Hz", pitch):
            pitch = "+0Hz"
        if not pitch.startswith(("+", "-")):
            pitch = f"+{pitch}"
        lang_map[sp_name] = {"voice": voice_id, "rate": rate, "pitch": pitch}

    by_lang[eff_lang] = lang_map
    cfg["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(_animatic_config_path(pdir), cfg)
    return get_animatic_voice_cast(projects_dir, project_id, lang=eff_lang)


# ============================================================================
# 2B. True 2.5D Living Motion Manga (真·动态漫画 — 5 Spatial Archetypes + Sparse Hero Picker)
# ============================================================================

LIVING_FX_PRESETS: list[dict[str, str]] = [
    {
        "id": "parallax_dolly",
        "label": "2.5D 景深推镜",
        "description": "前景人物与补全背景分层反方向视差平滑推进，彻底告别平格抖动",
    },
    {
        "id": "frame_break_pop",
        "label": "破格而出",
        "description": "高光主角或招式突破漫画黑框跃然纸上，在白边投射真实立体投影",
    },
    {
        "id": "energy_pulse_mask",
        "label": "局部能量流光",
        "description": "仅火焰、闪电、全息与夕阳亮部柔和呼吸发光，人脸与墨线纹丝不动",
    },
    {
        "id": "atmosphere_depth",
        "label": "景深氛围穿插",
        "description": "细雨、火星、落樱与暮光严格穿行于前景角色背后，绝不糊脸",
    },
    {
        "id": "kinetic_impact",
        "label": "一击震撼演出",
        "description": "140ms 单次受击阻尼回弹 + 拟声词炸裂 + 音效卡点，随后定格余韵不乱晃",
    },
]

LIVING_ARCHETYPE_CATALOG: list[dict[str, str]] = [
    *LIVING_FX_PRESETS,
    {
        "id": "gflow_ai_living",
        "label": "云端 AI 活画格",
        "description": "零本地显存云端 Veo/Omni 局部发丝/披风/火焰动画（锁定机位不乱晃）",
    },
]

_LEGACY_LIVING_PRESET_TO_ARCHETYPE: dict[str, str] = {
    "breathe": "parallax_dolly",
    "sunset_shimmer": "atmosphere_depth",
    "rain_drift": "atmosphere_depth",
    "sakura_snow": "atmosphere_depth",
    "neon_flicker": "energy_pulse_mask",
    "speed_pulse": "kinetic_impact",
    "gflow_video": "gflow_ai_living",
}

_LEGACY_PRESET_TO_ATMOSPHERE: dict[str, str] = {
    "sunset_shimmer": "sunset",
    "rain_drift": "rain",
    "sakura_snow": "sakura",
    "speed_pulse": "embers",
    "neon_flicker": "embers",
}

VALID_LIVING_MODES = frozenset({"static", "living_fx", "gflow_video", "gflow_ai_living"})
VALID_LIVING_ARCHETYPES = frozenset({p["id"] for p in LIVING_FX_PRESETS})
VALID_LIVING_FX_PRESETS = VALID_LIVING_ARCHETYPES | frozenset(_LEGACY_LIVING_PRESET_TO_ARCHETYPE.keys())
VALID_ATMOSPHERE_KINDS = frozenset({"sunset", "rain", "embers", "sakura", "ash"})


def normalize_living_archetype(preset: str | None) -> str:
    raw = str(preset or "").strip().lower()
    if raw in VALID_LIVING_ARCHETYPES:
        return raw
    if raw in _LEGACY_LIVING_PRESET_TO_ARCHETYPE:
        mapped = _LEGACY_LIVING_PRESET_TO_ARCHETYPE[raw]
        return "parallax_dolly" if mapped == "gflow_ai_living" else mapped
    return "parallax_dolly"


def infer_atmosphere_kind(preset: str | None, atmosphere: str | None = None, context_text: str = "") -> str:
    atm = str(atmosphere or "").strip().lower()
    if atm in VALID_ATMOSPHERE_KINDS:
        return atm
    raw = str(preset or "").strip().lower()
    if raw in _LEGACY_PRESET_TO_ATMOSPHERE:
        return _LEGACY_PRESET_TO_ATMOSPHERE[raw]
    ctx = str(context_text or "").lower()
    if re.search(r"雨|暴雨|细雨|雨夜|rain|storm", ctx, re.I):
        return "rain"
    if re.search(r"灰|烟尘|余烬|灰烬|ash", ctx, re.I):
        return "ash"
    if re.search(r"火|爆|燃|烈焰|火星|fire|ember|blast", ctx, re.I):
        return "embers"
    if re.search(r"樱|雪|回忆|童年|sakura|snow|flashback", ctx, re.I):
        return "sakura"
    return "sunset"


def _smart_default_living_preset(role: str, page_mood: str, panel_idx: int) -> str:
    r = str(role or "medium").lower().strip()
    m = str(page_mood or "present").lower().strip()
    if m == "flashback":
        return "atmosphere_depth"
    if r == "cover":
        return "frame_break_pop"
    if r == "impact":
        return "kinetic_impact"
    if r == "establishing":
        return "atmosphere_depth"
    if r == "closeup":
        return "parallax_dolly"
    cycle = ["parallax_dolly", "atmosphere_depth", "energy_pulse_mask", "frame_break_pop"]
    return cycle[panel_idx % len(cycle)]


def get_animatic_living_panels(projects_dir: Path, project_id: str) -> dict[str, Any]:
    """Inspect all panels across a project with exact `bbox_norm`, 2.5D spatial archetype, living state,
    and Jump+/Kuaikan Golden Sparsity `auto_hero_panels` (~15-22% iconic showstoppers, max 1/page).
    """
    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest = _read_json(pdir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    cfg = _load_animatic_config(pdir)
    saved_living = cfg.get("living_panels") if isinstance(cfg.get("living_panels"), dict) else {}
    clips_info = list_animatic_clips(projects_dir, project_id)
    clips_by_panel = clips_info.get("by_panel") or {}
    style = manifest.get("style") or {}

    panels_map: dict[str, dict[str, Any]] = {}
    all_page_candidates: list[tuple[float, int, str]] = []
    total_panels_count = 0

    pages_meta = sorted(manifest.get("pages") or [], key=lambda x: int(x.get("page") or 0))
    for pg in pages_meta:
        pg_num = int(pg.get("page") or 1)
        scene = load_page_scene(projects_dir, project_id, pg_num, refresh_panels=False)
        cw = float(max(1, int(scene.get("canvas_width") or style.get("page_width") or 1240)))
        ch = float(max(1, int(scene.get("canvas_height") or style.get("page_height") or 1754)))
        page_mood = str(scene.get("page_mood") or pg.get("page_mood") or "present")
        sc_panels = sorted(scene.get("panels") or [], key=lambda p: int(p.get("index_in_page") or 0))
        total_panels_count += len(sc_panels)

        # Rank best 1 iconic hero candidate per page (favor cover / impact / large establishing / SFX splash)
        best_for_page: tuple[float, str] | None = None
        for idx, sp in enumerate(sc_panels):
            pid = str(sp.get("id") or f"p{pg_num}_{idx + 1}")
            rect = [float(v) for v in (sp.get("rect") or [0, 0, cw, ch])]
            rx, ry, rw, rh = rect
            area_frac = (rw * rh) / max(1.0, cw * ch)
            role = str(sp.get("role") or "medium").lower()
            role_bonus = (
                0.38 if role == "cover"
                else (0.34 if role == "impact" else (0.20 if role == "establishing" else (0.10 if role == "closeup" else 0.0)))
            )
            sc_val = area_frac + role_bonus
            if best_for_page is None or sc_val > best_for_page[0]:
                best_for_page = (sc_val, pid)
        if best_for_page is not None:
            all_page_candidates.append((best_for_page[0], pg_num, best_for_page[1]))

        for idx, sp in enumerate(sc_panels):
            pid = str(sp.get("id") or f"p{pg_num}_{idx + 1}")
            rect = [float(v) for v in (sp.get("rect") or [0, 0, cw, ch])]
            rx, ry, rw, rh = rect
            bbox_norm = [
                round(max(0.0, min(1.0, rx / cw)), 4),
                round(max(0.0, min(1.0, ry / ch)), 4),
                round(max(0.02, min(1.0, rw / cw)), 4),
                round(max(0.02, min(1.0, rh / ch)), 4),
            ]
            poly_norm_raw = sp.get("polygon_norm")
            if isinstance(poly_norm_raw, list) and len(poly_norm_raw) >= 3:
                poly_norm = [[round(float(pt[0]), 4), round(float(pt[1]), 4)] for pt in poly_norm_raw]
            elif isinstance(sp.get("polygon"), list) and len(sp["polygon"]) >= 3:
                poly_norm = [
                    [round(max(0.0, min(1.0, float(pt[0]) / cw)), 4), round(max(0.0, min(1.0, float(pt[1]) / ch)), 4)]
                    for pt in sp["polygon"]
                ]
            else:
                poly_norm = [
                    [bbox_norm[0], bbox_norm[1]],
                    [round(min(1.0, bbox_norm[0] + bbox_norm[2]), 4), bbox_norm[1]],
                    [round(min(1.0, bbox_norm[0] + bbox_norm[2]), 4), round(min(1.0, bbox_norm[1] + bbox_norm[3]), 4)],
                    [bbox_norm[0], round(min(1.0, bbox_norm[1] + bbox_norm[3]), 4)],
                ]
            clip = clips_by_panel.get(pid)
            saved = saved_living.get(pid) if isinstance(saved_living.get(pid), dict) else {}
            default_preset = _smart_default_living_preset(str(sp.get("role") or "medium"), page_mood, idx)

            raw_mode = str(saved.get("mode") or "").strip().lower()
            if raw_mode == "gflow_ai_living":
                raw_mode = "gflow_video"
            if raw_mode in ("static", "living_fx", "gflow_video"):
                mode = raw_mode
            elif clip is not None:
                mode = "gflow_video"
            else:
                mode = "static"

            preset = str(saved.get("preset") or default_preset).strip().lower()
            if preset not in VALID_LIVING_FX_PRESETS:
                preset = default_preset
            archetype = "gflow_ai_living" if mode == "gflow_video" else normalize_living_archetype(preset)
            atmosphere = infer_atmosphere_kind(preset, saved.get("atmosphere"), f"{page_mood} {sp.get('role') or ''}")
            try:
                intensity = round(max(0.1, min(1.0, float(saved.get("intensity", 0.65)))), 2)
            except (TypeError, ValueError):
                intensity = 0.65

            entry: dict[str, Any] = {
                "page": pg_num,
                "panel_id": pid,
                "mode": mode,
                "preset": preset,
                "archetype": archetype,
                "atmosphere": atmosphere,
                "intensity": intensity,
                "loop": bool(saved.get("loop", True)),
                "bbox_norm": bbox_norm,
                "polygon_norm": poly_norm,
                "is_auto_hero": False,
            }
            if clip is not None:
                entry["clip_url"] = clip["clip_url"]
                entry["clip_path"] = clip["clip_path"]
            panels_map[pid] = entry

    # Golden Sparsity Rule: pick ~18-22% hero panels across the book (max 1 per page, min 1 if book has panels)
    target_hero_count = max(1, min(len(all_page_candidates), int(round(total_panels_count * 0.20)))) if total_panels_count > 0 else 0
    all_page_candidates.sort(key=lambda x: (-x[0], x[1]))
    auto_hero_set = {pid for _sc, _pg, pid in all_page_candidates[:target_hero_count]}
    auto_hero_panels = [pid for _sc, _pg, pid in sorted(all_page_candidates[:target_hero_count], key=lambda x: x[1])]
    for pid in auto_hero_set:
        if pid in panels_map:
            panels_map[pid]["is_auto_hero"] = True

    configured_living_count = sum(1 for p in panels_map.values() if p.get("mode") in ("living_fx", "gflow_video"))
    total_pages_count = len(pages_meta)
    sparsity_pct = round((configured_living_count / float(max(1, total_panels_count))) * 100.0, 1)
    est_workers = max(1, min(4, (os.cpu_count() or 4) // 2))
    est_render_sec = max(6, int(round((total_pages_count * 3.5 + max(configured_living_count, len(auto_hero_panels)) * 1.4) / max(1, est_workers * 0.8))))
    return {
        "ok": True,
        "project_id": project_id,
        "panels": panels_map,
        "presets": copy.deepcopy(LIVING_FX_PRESETS),
        "archetypes": copy.deepcopy(LIVING_ARCHETYPE_CATALOG),
        "auto_hero_panels": auto_hero_panels,
        "configured_living_count": configured_living_count,
        "total_panels": total_panels_count,
        "sparsity_pct": sparsity_pct,
        "recommended_sparsity_range": [15, 22],
        "total_pages": total_pages_count,
        "estimated_render_sec": est_render_sec,
    }


def _pick_mood_matched_living_preset(
    *,
    role: str,
    page_mood: str,
    beat_text: str,
    location_text: str,
    panel_idx: int,
    area_frac: float = 0.25,
    bubbles_count: int = 0,
    allow_frame_break: bool = True,
) -> tuple[str, str]:
    """Choose a story-accurate 2.5D Spatial Archetype + atmosphere sub-mood (0 GPU VRAM, ZERO jitter).

    Enforces `#275` Narrative + Geometric Art-Direction Law for `frame_break_pop`:
    - ONLY assigns `frame_break_pop` on sudden awe/allure/heroic-showcase/impact beats (`allow_frame_break=True`,
      NEVER routine multi-bubble dialogue or quiet talking heads!).
    """
    ctx = f"{beat_text} {location_text}".lower()
    r = str(role or "medium").lower().strip()
    m = str(page_mood or "present").lower().strip()

    is_awe_or_showcase = bool(
        re.search(
            r"全息|原点|新款|登场|觉醒|震撼|正义|执行|一拳|爆裂|降临|女神|耀眼|亮相|showcase|hologram|debut|reveal|heroic|one\s+punch|justice",
            ctx,
            re.I,
        )
    )
    if allow_frame_break and bubbles_count <= 2 and (r == "cover" or (r == "impact" and area_frac >= 0.48) or (is_awe_or_showcase and area_frac >= 0.30)):
        return "frame_break_pop", infer_atmosphere_kind("", None, ctx)
    if re.search(r"一拳|重拳|轰隆|爆发|冲击|击碎|爆炸|激战|重击|punch|impact|blast|smash|explode", ctx, re.I) or r == "impact":
        return "kinetic_impact", "embers"
    if re.search(r"全息|霓虹|实验室|主板|电路|原点|芯片|闪电|能量|光束|滋啦|hologram|neon|cyber|circuit|laser|energy|lightning", ctx, re.I):
        return "energy_pulse_mask", "embers"
    if re.search(r"雨|暴雨|细雨|雨夜|淋湿|暗巷|rain|storm|downpour", ctx, re.I):
        return "atmosphere_depth", "rain"
    if re.search(r"回忆|往事|童年|五十年|岁月|樱|雪|花瓣|flashback|memory|sakura|snow", ctx, re.I) or m in ("flashback", "time_bridge"):
        return "atmosphere_depth", "sakura"
    if re.search(r"夕阳|黄昏|余晖|暮光|天台|高崖|日落|灰烬|余烬|sunset|dusk|golden|cliff|ash|ember", ctx, re.I):
        return "atmosphere_depth", ("ash" if "灰" in ctx else "sunset")
    if r == "establishing" and area_frac >= 0.40:
        return "atmosphere_depth", "sunset"
    return "parallax_dolly", infer_atmosphere_kind("", None, ctx)


def auto_populate_living_panels(
    projects_dir: Path,
    project_id: str,
    *,
    overwrite: bool = False,
    max_per_page: int = 1,
    target_ratio: float = 0.20,
) -> dict[str, Any]:
    """1-Click Whole-Book Golden Sparsity Hero Curation (~15-22% panels, max 1 hero per page by default!).

    Follows Shonen Jump+ / Kuaikan editorial pacing: keeps ~80% of panels crisp, noble still manga and picks
    ONLY iconic hero panels (`frame_break_pop`, `parallax_dolly`, `energy_pulse_mask`, `atmosphere_depth`, `kinetic_impact`).
    Never overwrites existing `"gflow_video"` cloud clips!
    """
    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest = _read_json(pdir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    cur = get_animatic_living_panels(projects_dir, project_id)
    cfg = _load_animatic_config(pdir)
    living = cfg.setdefault("living_panels", {})
    loc_map = {str(l.get("id") or ""): f"{l.get('name') or ''} {l.get('time_of_day') or ''} {l.get('lighting') or ''}" for l in (manifest.get("locations") or []) if isinstance(l, dict)}

    cap_per_page = max(1, min(2, int(max_per_page or 1)))
    eff_ratio = max(0.10, min(0.45, float(target_ratio if target_ratio is not None else 0.20)))
    style = manifest.get("style") or {}
    cw = float(max(1, int(style.get("page_width") or 1240)))
    ch = float(max(1, int(style.get("page_height") or 1754)))

    # Score every eligible panel across the book so we respect Golden Sparsity (~15-22%) across multi-page chapters!
    pages_sorted = sorted(manifest.get("pages") or [], key=lambda x: int(x.get("page") or 0))
    total_panels = sum(len(pg.get("panels") or []) for pg in pages_sorted)
    global_budget = max(1, int(round(total_panels * eff_ratio))) if total_panels > 0 else 0
    if len(pages_sorted) <= 3:
        # Short 1-3 page books / demos: guarantee at least 1 hero per page
        global_budget = max(global_budget, len(pages_sorted))

    candidates: list[tuple[float, int, int, dict[str, Any], str, str, float]] = []
    skip_pages: set[int] = set()
    for pg in pages_sorted:
        pg_num = int(pg.get("page") or 1)
        pg_mood = str(pg.get("page_mood") or "present")
        pg_panels = sorted(pg.get("panels") or [], key=lambda p: int(p.get("index_in_page") or 0))
        if not pg_panels:
            continue
        existing_active = [
            str(p.get("id") or "")
            for p in pg_panels
            if (cur["panels"].get(str(p.get("id") or "")) or {}).get("mode") in ("living_fx", "gflow_video")
        ]
        if existing_active and not overwrite:
            skip_pages.add(pg_num)
            continue
        for p_idx, pnl in enumerate(pg_panels):
            pid = str(pnl.get("id") or f"p{pg_num}_{p_idx + 1}")
            if str((cur["panels"].get(pid) or {}).get("mode") or "static") == "gflow_video":
                continue
            rect = pnl.get("rect") or [0, 0, cw, ch]
            area_frac = (float(rect[2]) * float(rect[3])) / max(1.0, cw * ch) if len(rect) == 4 else 0.25
            role = str(pnl.get("role") or "medium").lower()
            sfx_hits = sum(1 for t in (pnl.get("texts") or []) if isinstance(t, dict) and str(t.get("kind") or "") == "sfx")
            role_w = 0.42 if role == "cover" else (0.38 if role == "impact" else (0.22 if role == "establishing" else (0.10 if role == "closeup" else 0.0)))
            score = area_frac + role_w + (0.14 if sfx_hits > 0 else 0.0)
            candidates.append((score, pg_num, p_idx, pnl, pg_mood, str(pg.get("summary") or ""), area_frac))

    candidates.sort(key=lambda x: (-x[0], x[1], x[2]))
    chosen_ids: set[str] = set()
    per_page_count: dict[int, int] = {}
    for _sc, pg_num, p_idx, pnl, _pm, _psum, _af in candidates:
        if len(chosen_ids) >= global_budget:
            break
        if per_page_count.get(pg_num, 0) >= cap_per_page:
            continue
        pid = str(pnl.get("id") or f"p{pg_num}_{p_idx + 1}")
        chosen_ids.add(pid)
        per_page_count[pg_num] = per_page_count.get(pg_num, 0) + 1

    assigned_panels: list[str] = []
    frame_break_used = 0
    for pg in pages_sorted:
        pg_num = int(pg.get("page") or 1)
        if pg_num in skip_pages:
            continue
        pg_mood = str(pg.get("page_mood") or "present")
        pg_panels = sorted(pg.get("panels") or [], key=lambda p: int(p.get("index_in_page") or 0))
        for p_idx, pnl in enumerate(pg_panels):
            pid = str(pnl.get("id") or f"p{pg_num}_{p_idx + 1}")
            prev_mode = str((cur["panels"].get(pid) or {}).get("mode") or "static")
            if prev_mode == "gflow_video":
                continue
            if pid in chosen_ids:
                loc_txt = loc_map.get(str(pnl.get("location_id") or ""), "")
                beat_txt = f"{pnl.get('beat_summary') or ''} {pnl.get('action_and_expression') or ''} {pg.get('summary') or ''}"
                rect = pnl.get("rect") or [0, 0, cw, ch]
                area_frac = (float(rect[2]) * float(rect[3])) / max(1.0, cw * ch) if len(rect) == 4 else 0.25
                bubbles_cnt = sum(1 for t in (pnl.get("texts") or []) if isinstance(t, dict) and str(t.get("kind") or "") != "sfx")
                # Check cached 2.5D FG safety if already generated (blocks guillotine-cut heads from frame_break_pop!)
                fb_allowed = frame_break_used < 2
                par_allowed = True
                fg_cached_p = pdir / "animatic_cache" / "layers" / f"{pid}_fg.png"
                if fg_cached_p.is_file():
                    try:
                        from .living_layers import analyze_fg_layer_safety

                        with Image.open(fg_cached_p) as fim_chk:
                            s_chk = analyze_fg_layer_safety(np.asarray(fim_chk.convert("RGBA"), dtype=np.uint8)[..., 3])
                        if not s_chk.get("frame_break_safe", True):
                            fb_allowed = False
                        if not s_chk.get("parallax_safe", True):
                            par_allowed = False
                    except Exception:
                        pass
                archetype, atm = _pick_mood_matched_living_preset(
                    role=str(pnl.get("role") or "medium"),
                    page_mood=pg_mood,
                    beat_text=beat_txt,
                    location_text=loc_txt,
                    panel_idx=p_idx,
                    area_frac=area_frac,
                    bubbles_count=bubbles_cnt,
                    allow_frame_break=fb_allowed,
                )
                if archetype == "frame_break_pop":
                    frame_break_used += 1
                elif archetype == "parallax_dolly" and not par_allowed:
                    archetype = "atmosphere_depth"
                living[pid] = {
                    "page": pg_num,
                    "panel_id": pid,
                    "mode": "living_fx",
                    "preset": archetype,
                    "archetype": archetype,
                    "atmosphere": atm,
                    "intensity": 0.72 if archetype in ("frame_break_pop", "kinetic_impact") else 0.65,
                    "loop": archetype != "kinetic_impact",
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
                assigned_panels.append(pid)
            elif overwrite:
                living[pid] = {
                    "page": pg_num,
                    "panel_id": pid,
                    "mode": "static",
                    "preset": "parallax_dolly",
                    "archetype": "parallax_dolly",
                    "atmosphere": "sunset",
                    "intensity": 0.6,
                    "loop": True,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }

    cfg["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(_animatic_config_path(pdir), cfg)
    refreshed = get_animatic_living_panels(projects_dir, project_id)
    return {
        **refreshed,
        "assigned_count": len(assigned_panels),
        "assigned_panels": assigned_panels,
    }


def set_animatic_living_panel(
    projects_dir: Path,
    project_id: str,
    *,
    panel_id: str,
    page: int | None = None,
    mode: str = "living_fx",
    preset: str | None = None,
    atmosphere: str | None = None,
    intensity: float | None = None,
    loop: bool | None = None,
) -> dict[str, Any]:
    """Update one panel's Living Motion Manga state (`static | living_fx | gflow_video`) & 2.5D archetype."""
    pid = str(panel_id or "").strip()
    if not pid:
        raise ValueError("panel_id is required.")
    norm_mode = str(mode or "living_fx").strip().lower()
    if norm_mode == "gflow_ai_living":
        norm_mode = "gflow_video"
    if norm_mode not in ("static", "living_fx", "gflow_video"):
        raise ValueError(f"Unsupported living panel mode '{mode}'. Use 'static', 'living_fx', or 'gflow_video'.")

    pdir = _resolve_project_dir(projects_dir, project_id)
    current_all = get_animatic_living_panels(projects_dir, project_id)
    existing = current_all["panels"].get(pid)
    if existing is None:
        raise FileNotFoundError(f"Panel '{pid}' not found in project '{project_id}'")

    eff_preset = str(preset or existing.get("preset") or "parallax_dolly").strip().lower()
    if eff_preset not in VALID_LIVING_FX_PRESETS:
        raise ValueError(
            f"Unsupported living_fx preset '{preset}'. Valid presets: {', '.join(sorted(VALID_LIVING_ARCHETYPES))}"
        )
    eff_archetype = "gflow_ai_living" if norm_mode == "gflow_video" else normalize_living_archetype(eff_preset)
    eff_atm = infer_atmosphere_kind(eff_preset, atmosphere or existing.get("atmosphere"))
    eff_intensity = (
        round(max(0.1, min(1.0, float(intensity))), 2)
        if intensity is not None
        else float(existing.get("intensity", 0.65))
    )
    eff_loop = bool(loop) if loop is not None else bool(existing.get("loop", eff_archetype != "kinetic_impact"))
    eff_page = int(page) if page is not None else int(existing["page"])

    cfg = _load_animatic_config(pdir)
    living = cfg.setdefault("living_panels", {})
    living[pid] = {
        "page": eff_page,
        "panel_id": pid,
        "mode": norm_mode,
        "preset": eff_preset,
        "archetype": eff_archetype,
        "atmosphere": eff_atm,
        "intensity": eff_intensity,
        "loop": eff_loop,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    cfg["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(_animatic_config_path(pdir), cfg)

    refreshed = get_animatic_living_panels(projects_dir, project_id)
    return {
        "ok": True,
        "project_id": project_id,
        "page": eff_page,
        "panel_id": pid,
        "panel": refreshed["panels"][pid],
        "panels": refreshed["panels"],
    }


def _render_living_fx_strip_png(
    w: int,
    h: int,
    preset: str,
    intensity: float,
    out_png: Path,
) -> Path:
    """Create a seamless vertically-tileable transparent RGBA atmospheric FX strip (`w x h*2`) for zero-VRAM 24fps CPU scrolling."""
    strip_w = max(32, int(w))
    strip_h = max(32, int(h)) * 2
    img = Image.new("RGBA", (strip_w, strip_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    inten = max(0.15, min(1.0, float(intensity)))
    # Use a proper hash-seeded PRNG (never a linear LCG formula!) so particles scatter naturally across full 2D space!
    seed_int = int(hashlib.sha256(f"living_fx|{preset}|{strip_w}|{strip_h}".encode("utf-8")).hexdigest()[:12], 16)
    rng = random.Random(seed_int)

    def _draw_wrapped_dot(cx: float, cy: float, r: float, rgba: tuple[int, int, int, int]) -> None:
        half_h = strip_h / 2.0
        y_base = cy % half_h
        for y_off in (0.0, half_h):
            yy = y_base + y_off
            draw.ellipse([cx - r, yy - r, cx + r, yy + r], fill=rgba)

    if preset == "rain_drift":
        n_drops = max(24, int(55 * inten))
        alpha = int(round(115 + 90 * inten))
        half_h = strip_h / 2.0
        for _i in range(n_drops):
            x0 = rng.random() * strip_w
            y0 = rng.random() * half_h
            length = max(14.0, (strip_h * 0.045) * (0.6 + 0.8 * rng.random()))
            dx = -length * 0.22
            for y_off in (0.0, half_h):
                draw.line([(x0, y0 + y_off), (x0 + dx, y0 + y_off + length)], fill=(210, 235, 255, alpha), width=max(1, int(strip_w / 320)))
    elif preset == "sunset_shimmer":
        n_motes = max(18, int(42 * inten))
        half_h = strip_h / 2.0
        for _i in range(n_motes):
            cx = rng.random() * strip_w
            cy = rng.random() * half_h
            r = max(2.0, min(11.0, (strip_w * 0.011) * (0.5 + 1.0 * rng.random())))
            a = int(round((70 + 110 * rng.random()) * inten))
            _draw_wrapped_dot(cx, cy, r * 1.7, (251, 191, 36, max(18, a // 3)))
            _draw_wrapped_dot(cx, cy, r, (254, 243, 199, a))
    elif preset == "sakura_snow":
        n_petals = max(18, int(38 * inten))
        half_h = strip_h / 2.0
        for i in range(n_petals):
            cx = rng.random() * strip_w
            cy = rng.random() * half_h
            rx = max(3.0, min(10.0, strip_w * 0.010 * (0.6 + 0.8 * rng.random())))
            ry = rx * 0.62
            a = int(round((105 + 95 * rng.random()) * inten))
            col = (255, 204, 224, a) if i % 3 != 0 else (255, 255, 255, a)
            for y_off in (0.0, half_h):
                draw.ellipse([cx - rx, cy + y_off - ry, cx + rx, cy + y_off + ry], fill=col)
    elif preset == "speed_pulse":
        n_lines = max(16, int(34 * inten))
        a = int(round(90 + 95 * inten))
        half_h = strip_h / 2.0
        for i in range(n_lines):
            side_x = (rng.random() * 0.16) if i % 2 == 0 else (1.0 - rng.random() * 0.16)
            x0 = side_x * strip_w
            y0 = rng.random() * half_h
            length = max(22.0, half_h * (0.12 + 0.18 * rng.random()))
            for y_off in (0.0, half_h):
                draw.line([(x0, y0 + y_off), (x0, y0 + y_off + length)], fill=(255, 248, 210, a), width=max(1, int(strip_w / 240)))
    elif preset == "neon_flicker":
        # Subtle cyan-amber horizontal holographic scan shimmer lines
        step = max(10, int(round(26 - 10 * inten)))
        a = int(round(45 + 65 * inten))
        for yy in range(0, strip_h, step):
            col = (34, 211, 238, a) if (yy // step) % 2 == 0 else (251, 191, 36, max(20, a // 2))
            draw.line([(0, yy), (strip_w, yy)], fill=col, width=max(1, int(strip_w / 480)))

    img.save(out_png, format="PNG")
    return out_png


def _compute_living_page_placement(
    cw: int,
    ch: int,
    stage_w: int,
    stage_h: int,
    active_norm_rect: dict[str, float],
) -> tuple[int, int, int, int, float]:
    """Place the REAL FULL MANGA PAGE onto the video stage cleanly (preserving multi-panel layout & borders!).

    Reserves generous bottom clearance (`19.5%` in 16:9, `15.5%` in 9:16) so 2-line cinema subtitle bars NEVER overlap
    the bottom border or lower panels of the manga page!
    Returns `(page_x, page_y, page_w, page_h, scale)`.
    """
    is_landscape = stage_w >= stage_h
    pad_top = int(round(stage_h * 0.02))
    pad_bot = int(round(stage_h * (0.195 if is_landscape else 0.155)))
    pad_x = int(round(stage_w * 0.025))
    avail_w = max(120, stage_w - pad_x * 2)
    avail_h = max(120, stage_h - pad_top - pad_bot)
    scale = min(avail_w / float(max(1, cw)), avail_h / float(max(1, ch)))
    pw = max(64, int(round(cw * scale)) // 2 * 2)
    ph = max(64, int(round(ch * scale)) // 2 * 2)
    px = (stage_w - pw) // 2
    py = pad_top + (avail_h - ph) // 2
    return px, py, pw, ph, scale


# ============================================================================
# 3. Zero-VRAM Real MP4 Exporter (gflow Edge TTS + Static CPU ffmpeg)
# ============================================================================

_FFMPEG_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")


def probe_media_duration_sec(ffmpeg_exe: str, media_path: Path) -> float:
    """Measure exact audio/video duration in seconds using static CPU `ffmpeg -i` stderr (0 extra deps)."""
    try:
        proc = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-i", str(media_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10.0,
            creationflags=_creation_flags(),
        )
        m = _FFMPEG_DURATION_RE.search(proc.stderr or "")
        if m:
            hrs, mins, secs = int(m.group(1)), int(m.group(2)), float(m.group(3))
            return max(0.1, hrs * 3600.0 + mins * 60.0 + secs)
    except Exception:
        pass
    return 0.0


_GFLOW_EDGE_TTS_MISSING_EXTRA = False


def _synthesize_beat_tts_audio(
    *,
    gflow_exe: str | None,
    cache_dir: Path,
    text: str,
    provider: str,
    voice: str,
    rate: str,
    pitch: str,
) -> Path | None:
    """Synthesize one dialogue beat serially via `gflow voice tts` or built-in `edge-tts` fallback
    (0 Flow credits, 0 GPU VRAM) with SHA-256 caching."""
    global _GFLOW_EDGE_TTS_MISSING_EXTRA
    clean = str(text or "").strip()
    if not clean:
        return None
    voice = _normalize_live_voice_id(voice)
    eff_provider = "gemini" if provider == "gemini" else "edge"
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(f"{eff_provider}|{voice}|{rate}|{pitch}|{clean}".encode("utf-8")).hexdigest()[:24]
    cached_mp3 = cache_dir / f"{key}.mp3"
    if cached_mp3.is_file() and cached_mp3.stat().st_size > 256:
        return cached_mp3

    tmp_txt = cache_dir / f".tts_{key}_{uuid.uuid4().hex[:6]}.txt"
    tmp_mp3 = cache_dir / f".tts_{key}_{uuid.uuid4().hex[:6]}.mp3"
    try:
        # 1. Try `gflow voice tts` first when available (and not already missing optional tts extra for edge)
        if gflow_exe and not (eff_provider == "edge" and _GFLOW_EDGE_TTS_MISSING_EXTRA):
            tmp_txt.write_text(clean, encoding="utf-8")
            cmd = [
                gflow_exe,
                "voice",
                "tts",
                "--text-file",
                str(tmp_txt),
                "--provider",
                eff_provider,
                "--voice",
                voice,
                "--out-file",
                str(tmp_mp3),
                "--json",
            ]
            if eff_provider != "gemini":
                cmd.extend(["--rate", rate, "--pitch", pitch])
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=45.0,
                env=_gflow_env(),
                creationflags=_creation_flags(),
            )
            if proc.returncode == 0 and tmp_mp3.is_file() and tmp_mp3.stat().st_size > 256:
                _windows_safe_replace(tmp_mp3, cached_mp3)
                return cached_mp3
            err_msg = (proc.stderr or proc.stdout or "")[:240]
            if eff_provider == "edge" and "optional tts extra" in err_msg.lower():
                _GFLOW_EDGE_TTS_MISSING_EXTRA = True
                LOGGER.info("gflow CLI missing optional tts extra; switching cleanly to built-in edge-tts (0 credits, 0 VRAM).")
            else:
                LOGGER.warning("gflow voice tts failed (rc=%s): %s", proc.returncode, err_msg)

        # 2. Automatic zero-credit, zero-VRAM pure-Python `edge-tts` fallback with IPv4-only connector + 4-attempt retry!
        if eff_provider == "edge":
            try:
                import edge_tts  # type: ignore[import-not-found]

                async def _edge_synth_ipv4() -> None:
                    # Force IPv4 (`socket.AF_INET`) to avoid Windows TUN-proxy unroutable IPv6 connection drops!
                    conn = aiohttp.TCPConnector(family=socket.AF_INET, force_close=True)
                    try:
                        comm = edge_tts.Communicate(clean, voice=voice, rate=rate, pitch=pitch, connector=conn)
                        await comm.save(str(tmp_mp3))
                    finally:
                        await conn.close()

                last_exc: Exception | None = None
                for attempt in range(1, 5):
                    try:
                        if tmp_mp3.exists():
                            tmp_mp3.unlink(missing_ok=True)
                        asyncio.run(_edge_synth_ipv4())
                        if tmp_mp3.is_file() and tmp_mp3.stat().st_size > 256:
                            _windows_safe_replace(tmp_mp3, cached_mp3)
                            return cached_mp3
                    except Exception as attempt_exc:
                        last_exc = attempt_exc
                        if attempt < 4:
                            time.sleep(0.4 * attempt)
                if last_exc is not None:
                    LOGGER.warning("built-in edge-tts failed after 4 attempts (%s): %s", voice, last_exc)
            except Exception as edge_exc:
                LOGGER.warning("built-in edge-tts fallback failed: %s", edge_exc)
        return None
    except Exception as exc:
        LOGGER.warning("voice tts exception: %s", exc)
        return None
    finally:
        tmp_txt.unlink(missing_ok=True)
        if tmp_mp3.exists():
            tmp_mp3.unlink(missing_ok=True)


def _format_srt_timestamp(sec: float) -> str:
    ms_total = max(0, int(round(sec * 1000.0)))
    hrs, rem = divmod(ms_total, 3600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _render_beat_stage_source_png(
    page_img: Image.Image,
    norm_rect: dict[str, float],
    stage_w: int,
    stage_h: int,
    out_png: Path,
    *,
    overscan: float = 1.14,
) -> Path:
    """Crop the beat's exact panel region and frame it cleanly on a cinema dark stage with Ken Burns overscan."""
    pw_img, ph_img = page_img.size
    x0 = max(0, int(round(norm_rect["x"] * pw_img)))
    y0 = max(0, int(round(norm_rect["y"] * ph_img)))
    x1 = min(pw_img, max(x0 + 32, int(round((norm_rect["x"] + norm_rect["w"]) * pw_img))))
    y1 = min(ph_img, max(y0 + 32, int(round((norm_rect["y"] + norm_rect["h"]) * ph_img))))
    panel_crop = page_img.crop((x0, y0, x1, y1)).convert("RGB")

    ow = max(stage_w + 16, int(round(stage_w * overscan)) // 2 * 2)
    oh = max(stage_h + 16, int(round(stage_h * overscan)) // 2 * 2)

    # Soft blurred dark backdrop from the panel itself so non-matching aspect ratios look cinematic (zero harsh bars!)
    bg = panel_crop.resize((max(32, ow // 10), max(32, oh // 10)), Image.Resampling.BILINEAR)
    bg = bg.resize((ow, oh), Image.Resampling.BICUBIC)
    dark_tint = Image.new("RGB", (ow, oh), (8, 10, 16))
    canvas = Image.blend(bg, dark_tint, 0.78)

    # Fit crisp panel artwork cleanly inside safe upper-center viewport leaving room for cinema subtitle bar
    pad_x = int(ow * 0.04)
    pad_top = int(oh * 0.04)
    pad_bot = int(oh * 0.14)
    avail_w = max(64, ow - pad_x * 2)
    avail_h = max(64, oh - pad_top - pad_bot)
    sc = min(avail_w / max(1, panel_crop.width), avail_h / max(1, panel_crop.height))
    tw = max(32, int(round(panel_crop.width * sc)))
    th = max(32, int(round(panel_crop.height * sc)))
    fitted = panel_crop.resize((tw, th), Image.Resampling.LANCZOS)

    px = (ow - tw) // 2
    py = pad_top + (avail_h - th) // 2
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([px - 3, py - 3, px + tw + 3, py + th + 3], outline=(245, 247, 252), width=3)
    canvas.paste(fitted, (px, py))
    canvas.save(out_png, format="PNG")
    return out_png


def _render_subtitle_overlay_png(
    stage_w: int,
    stage_h: int,
    *,
    speaker: str,
    caption_text: str,
    sfx_text: str,
    kind: str,
    lang: str,
    burn_subtitles: bool,
    out_png: Path,
) -> Path:
    """Render crisp RGBA cinema subtitle bar + speaker pill + SFX burst using Studio's bundled CJK fonts."""
    overlay = Image.new("RGBA", (stage_w, stage_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    scale = min(stage_w, stage_h) / 720.0

    # Floating tilted-style SFX burst badge in upper-right when SFX is present
    if sfx_text:
        sfx_fs = max(24, int(round(34 * scale)))
        sfx_font = _pick_cjk_font(sfx_fs, bold=True, serif=False, font_family="smiley_sans", kind="sfx")
        bb = draw.textbbox((0, 0), sfx_text, font=sfx_font)
        sw = (bb[2] - bb[0]) + int(28 * scale)
        sh = (bb[3] - bb[1]) + int(16 * scale)
        bx1 = stage_w - int(22 * scale)
        bx0 = max(16, bx1 - sw)
        by0 = int(20 * scale)
        by1 = by0 + sh
        draw.rounded_rectangle([bx0, by0, bx1, by1], radius=int(12 * scale), fill=(185, 28, 28, 232), outline=(255, 255, 255, 240), width=max(2, int(2 * scale)))
        tx = bx0 + (sw - (bb[2] - bb[0])) / 2.0 - bb[0]
        ty = by0 + (sh - (bb[3] - bb[1])) / 2.0 - bb[1]
        draw.text((tx, ty), sfx_text, font=sfx_font, fill=(254, 240, 138, 255))

    if burn_subtitles and caption_text:
        is_landscape = stage_w >= stage_h
        pad_x = int(round(18 * scale))
        pad_y = int(round(9 * scale))
        pill_fs = max(13, int(round(15 * scale)))
        pill_h = int(round(22 * scale))
        margin_x = int(round(stage_w * (0.03 if is_landscape else 0.035)))
        margin_bot = int(round(12 * scale))
        x0 = margin_x
        x1 = stage_w - margin_x
        avail_text_w = max(120, (x1 - x0) - pad_x * 2)
        max_sub_lines = 2 if is_landscape else 4

        def _wrap_by_pixel_width(txt: str, font_obj: Any, max_w: int) -> list[str]:
            clean_t = re.sub(r"\s+", " ", str(txt or "").strip())
            if not clean_t:
                return []
            tokens = re.findall(r"[A-Za-z0-9_'\-]+(?:\s+)?|\S\s*", clean_t)
            out_lines: list[str] = []
            cur_ln = ""
            for tok in tokens:
                cand = (cur_ln + tok).rstrip()
                bb = draw.textbbox((0, 0), cand, font=font_obj)
                if cur_ln and (bb[2] - bb[0]) > max_w:
                    out_lines.append(cur_ln.rstrip())
                    cur_ln = tok.lstrip()
                else:
                    cur_ln += tok
            if cur_ln.strip():
                out_lines.append(cur_ln.strip())
            if len(out_lines) == 2 and len(out_lines[1]) <= 2 and len(out_lines[0]) >= 8:
                split_at = max(4, (len(out_lines[0]) + len(out_lines[1])) // 2)
                joined = out_lines[0] + out_lines[1]
                cand_a, cand_b = joined[:split_at].rstrip(), joined[split_at:].lstrip()
                if (
                    (draw.textbbox((0, 0), cand_a, font=font_obj)[2] <= max_w)
                    and (draw.textbbox((0, 0), cand_b, font=font_obj)[2] <= max_w)
                ):
                    out_lines = [cand_a, cand_b]
            return out_lines

        font_fam = "chill_round" if lang in ("zh", "ja") else "noto_sans_sc"
        base_fs = max(18, int(round((24 if is_landscape else 25) * scale)))
        min_fs = max(14, int(round(15 * scale)))
        # Auto-step font size gently so even 55+ char monologues fit cleanly with ZERO silent truncation!
        chosen_fs = base_fs
        body_font = _pick_cjk_font(chosen_fs, bold=False, serif=False, font_family=font_fam, kind="speech")
        lines = _wrap_by_pixel_width(caption_text, body_font, avail_text_w)
        if len(lines) > max_sub_lines:
            for factor in (0.90, 0.82, 0.74, 0.66):
                cand_fs = max(min_fs, int(round(base_fs * factor)))
                cand_font = _pick_cjk_font(cand_fs, bold=False, serif=False, font_family=font_fam, kind="speech")
                cand_lines = _wrap_by_pixel_width(caption_text, cand_font, avail_text_w)
                chosen_fs, body_font, lines = cand_fs, cand_font, cand_lines
                if len(cand_lines) <= max_sub_lines:
                    break
        # Allow up to 3 lines in landscape only if very long monologue still needed a 3rd line at min font
        hard_cap = 3 if is_landscape else 4
        if len(lines) > hard_cap:
            lines = lines[:hard_cap]
            last = lines[-1].rstrip("，。、；：,.;: ")
            while last and draw.textbbox((0, 0), last + "…", font=body_font)[2] > avail_text_w:
                last = last[:-1]
            lines[-1] = (last + "…") if last else "…"

        text_fs = chosen_fs
        pill_font = _pick_cjk_font(pill_fs, bold=True, serif=False, font_family="noto_sans_sc", kind="speech")
        line_h = int(round(text_fs * 1.26))
        bar_h = pad_y * 2 + pill_h + int(6 * scale) + len(lines) * line_h
        y1 = stage_h - margin_bot
        y0 = max(16, y1 - bar_h)

        draw.rounded_rectangle(
            [x0, y0, x1, y1],
            radius=int(12 * scale),
            fill=(10, 13, 22, 226),
            outline=(148, 163, 184, 96),
            width=max(1, int(scale)),
        )

        # Speaker badge pill (localized cleanly for zh/en/ja/ko — zero raw Chinese pills on English exports!)
        pill_label = _localize_speaker_label(speaker, kind, lang)
        pbb = draw.textbbox((0, 0), pill_label, font=pill_font)
        pw_pill = (pbb[2] - pbb[0]) + int(18 * scale)
        pill_bg = (71, 85, 105, 245) if kind in ("narration", "thought") else (99, 102, 241, 245)
        px0 = x0 + pad_x
        py0 = y0 + pad_y
        draw.rounded_rectangle([px0, py0, px0 + pw_pill, py0 + pill_h], radius=pill_h // 2, fill=pill_bg)
        draw.text(
            (px0 + (pw_pill - (pbb[2] - pbb[0])) / 2.0 - pbb[0], py0 + (pill_h - (pbb[3] - pbb[1])) / 2.0 - pbb[1]),
            pill_label,
            font=pill_font,
            fill=(255, 255, 255, 255),
        )

        # Crisp subtitle lines (guaranteed pixel-fit within `avail_text_w`, zero page overlap in 16:9!)
        text_y = py0 + pill_h + int(6 * scale)
        for l_idx, ln in enumerate(lines):
            lbb = draw.textbbox((0, 0), ln, font=body_font)
            ly = text_y + l_idx * line_h - lbb[1]
            draw.text((px0, ly), ln, font=body_font, fill=(248, 250, 252, 255))

    overlay.save(out_png, format="PNG")
    return out_png


def _ken_burns_zoompan_filter(pan_preset: str, stage_w: int, stage_h: int, dur_sec: float, fps: int) -> str:
    """Build smooth CPU ffmpeg `zoompan` Ken Burns filter (0 GPU VRAM, evaluates per-frame `on`)."""
    nf = max(2, int(math.ceil(max(0.5, float(dur_sec)) * max(12, int(fps)))) + 2)
    shake_f = max(2, int(round(0.38 * max(12, int(fps)))))
    preset = str(pan_preset or "slow_drift")
    if preset == "zoom_in":
        z_expr = f"1+0.09*min(on/{nf},1)"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
    elif preset == "pan_lr":
        z_expr = "1.08"
        x_expr = f"(iw-iw/zoom)*min(on/{nf},1)"
        y_expr = "ih/2-(ih/zoom/2)"
    elif preset == "impact_shake":
        z_expr = f"1.04+0.03*min(on/{nf},1)"
        x_expr = f"iw/2-(iw/zoom/2)+if(lt(on,{min(4, shake_f)}),exp(-on*0.65)*sin(on*2.0)*5,0)"
        y_expr = f"ih/2-(ih/zoom/2)+if(lt(on,{min(4, shake_f)}),exp(-on*0.65)*cos(on*1.8)*4,0)"
    else:  # slow_drift
        z_expr = f"1.02+0.05*min(on/{nf},1)"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = f"(ih-ih/zoom)*(0.35+0.30*min(on/{nf},1))"
    return f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d={nf}:s={stage_w}x{stage_h}:fps={fps},setsar=1"


def _affine_subpixel_pil(
    img: Image.Image,
    out_w: int,
    out_h: int,
    *,
    scale: float = 1.0,
    tx: float = 0.0,
    ty: float = 0.0,
    fill_transparent: bool = False,
) -> Image.Image:
    """Floating-point sub-pixel affine transform (ZERO 1px zoompan integer quantization jitter!)."""
    src_w, src_h = img.size
    inv_s = 1.0 / max(0.25, float(scale))
    sx = (src_w / float(max(1, out_w))) * inv_s
    sy = (src_h / float(max(1, out_h))) * inv_s
    cx = src_w * 0.5 - (out_w * 0.5 + float(tx)) * sx
    cy = src_h * 0.5 - (out_h * 0.5 + float(ty)) * sy
    if fill_transparent and img.mode != "RGBA":
        img = img.convert("RGBA")
    return img.transform(
        (out_w, out_h),
        Image.Transform.AFFINE,
        (sx, 0.0, cx, 0.0, sy, cy),
        resample=Image.Resampling.BILINEAR,
    )


def _render_behind_fg_vfx_frame(
    w: int,
    h: int,
    atmosphere: str,
    t: float,
    intensity: float,
    particles: list[tuple[float, float, float, float, float]],
) -> Image.Image:
    """Render smooth sub-pixel atmospheric VFX strictly for Plane 1 (BEHIND foreground character cutout!)."""
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    inten = max(0.2, min(1.0, float(intensity)))
    atm = str(atmosphere or "sunset").lower()

    if atm == "rain":
        alpha_base = int(round(115 + 95 * inten))
        line_w = max(1, int(round(w / 320.0)))
        for x0, y0, spd, sz, ph in particles:
            yy = (y0 + spd * 240.0 * t) % (h + 60.0) - 30.0
            xx = (x0 - spd * 52.0 * t) % (w + 40.0) - 20.0
            length = max(16.0, h * 0.09 * sz)
            dx = -length * 0.22
            a = int(round(alpha_base * (0.65 + 0.35 * ph)))
            draw.line([(xx, yy), (xx + dx, yy + length)], fill=(205, 232, 255, a), width=line_w)
    elif atm in ("embers", "sunset"):
        # Soft warm drifting embers / golden bokeh rising smoothly behind character
        for x0, y0, spd, sz, ph in particles:
            yy = (y0 - spd * 42.0 * t) % (h + 24.0) - 12.0
            xx = (x0 + math.sin(t * 1.1 + ph * 6.28) * 14.0) % w
            r = max(2.2, min(10.0, w * 0.011 * sz))
            a_core = int(round((95 + 115 * ph) * inten))
            a_halo = max(20, a_core // 3)
            col_halo = (251, 146, 60, a_halo) if atm == "embers" else (251, 191, 36, a_halo)
            col_core = (254, 215, 170, a_core) if atm == "embers" else (254, 243, 199, a_core)
            draw.ellipse([xx - r * 1.9, yy - r * 1.9, xx + r * 1.9, yy + r * 1.9], fill=col_halo)
            draw.ellipse([xx - r, yy - r, xx + r, yy + r], fill=col_core)
    else:  # sakura / ash
        is_ash = atm == "ash"
        for x0, y0, spd, sz, ph in particles:
            yy = (y0 + spd * 34.0 * t) % (h + 24.0) - 12.0
            xx = (x0 + spd * 18.0 * t + math.sin(t * 1.3 + ph * 6.28) * 16.0) % w
            rx = max(2.5, min(9.5, w * 0.010 * sz))
            ry = rx * 0.62
            a = int(round((105 + 100 * ph) * inten))
            col = (203, 213, 225, a) if is_ash else ((255, 204, 224, a) if ph > 0.33 else (255, 255, 255, a))
            draw.ellipse([xx - rx, yy - ry, xx + rx, yy + ry], fill=col)

    return im


def _seed_vfx_particles(w: int, h: int, seed_key: str, count: int) -> list[tuple[float, float, float, float, float]]:
    seed_int = int(hashlib.sha256(f"vfx25d|{seed_key}|{w}|{h}".encode("utf-8")).hexdigest()[:12], 16)
    rng = random.Random(seed_int)
    return [
        (
            rng.random() * w,
            rng.random() * h,
            0.55 + 0.90 * rng.random(),
            0.55 + 0.90 * rng.random(),
            rng.random(),
        )
        for _ in range(max(12, count))
    ]


def _alpha_paste_np(dst_rgb: np.ndarray, src_rgba: np.ndarray, x0: int, y0: int) -> None:
    """In-place fast float alpha composite of `src_rgba` onto `dst_rgb` at `(x0, y0)` with bounds clipping."""
    H, W = dst_rgb.shape[:2]
    sh, sw = src_rgba.shape[:2]
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(W, x0 + sw), min(H, y0 + sh)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    sx0, sy0 = dx0 - x0, dy0 - y0
    sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)
    patch = src_rgba[sy0:sy1, sx0:sx1]
    a = patch[..., 3:4].astype(np.float32) * (1.0 / 255.0)
    dst_slice = dst_rgb[dy0:dy1, dx0:dx1].astype(np.float32)
    blended = patch[..., :3].astype(np.float32) * a + dst_slice * (1.0 - a)
    dst_rgb[dy0:dy1, dx0:dx1] = np.clip(blended, 0.0, 255.0).astype(np.uint8)


def _load_emissive_glow_rgb(glow_path: Path, panel_rgb: Image.Image, target_size: tuple[int, int]) -> np.ndarray:
    """Load cached `glow.png` (supports BOTH L grayscale mask and RGB colored emissive layer cleanly!)."""
    tw, th = target_size
    with Image.open(glow_path) as gim:
        if gim.mode in ("L", "1"):
            m = np.asarray(gim.convert("L").resize((tw, th), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            base_f = np.asarray(panel_rgb.convert("RGB").resize((tw, th), Image.Resampling.BILINEAR), dtype=np.float32)
            # Boost vivid emissive hues cleanly where mask > 0, exact 0 where mask == 0
            return np.clip((base_f * 1.18 + 14.0) * m[..., None], 0.0, 255.0).astype(np.float32)
        g_rgb = gim.convert("RGB").resize((tw, th), Image.Resampling.BILINEAR)
        return np.asarray(g_rgb, dtype=np.float32)


def _render_25d_living_beat_to_mp4(
    *,
    ffmpeg_exe: str,
    stage_w: int,
    stage_h: int,
    fps: int,
    dur_sec: float,
    base_stage_rgb: np.ndarray,
    top_overlay_rgba: np.ndarray,
    panel_rect: tuple[int, int, int, int],
    panel_polygon_local: list[tuple[float, float]] | None = None,
    archetype: str,
    atmosphere: str,
    intensity: float,
    panel_id: str,
    bg_path: Path,
    fg_path: Path,
    glow_path: Path,
    panel_art_path: Path | None,
    sfx_text: str,
    audio_path: Path | None,
    sfx_mp3_path: Path | None,
    out_mp4: Path,
    is_cancelled: Callable[[], bool] | None = None,
) -> None:
    """Stream butter-smooth sub-pixel 4-Plane 2.5D frames directly into CPU ffmpeg (0 GPU VRAM, ZERO zoompan jitter!)."""
    from .lettering_export import is_non_rectangular_polygon
    from .living_layers import analyze_fg_layer_safety

    lx, ly, lw, lh = panel_rect
    n_frames = max(2, int(round(dur_sec * fps)))
    inten = max(0.15, min(1.0, float(intensity)))
    arch = normalize_living_archetype(archetype)

    with Image.open(bg_path) as b_im:
        bg_src = b_im.convert("RGB").resize((lw, lh), Image.Resampling.LANCZOS)
    with Image.open(fg_path) as f_im:
        fg_src = f_im.convert("RGBA").resize((lw, lh), Image.Resampling.LANCZOS)
    fg_alpha_arr = np.asarray(fg_src, dtype=np.uint8)[..., 3]
    fg_has_pixels = float(fg_alpha_arr.max()) > 16.0
    layer_safety = analyze_fg_layer_safety(fg_alpha_arr) if fg_has_pixels else {"frame_break_safe": False, "parallax_safe": False}

    # Anti-Guillotine Guard (#272/#275/#276): NEVER pop a top-edge flat-cropped subject upward past the panel border!
    if arch == "frame_break_pop" and not bool(layer_safety.get("frame_break_safe", True)):
        LOGGER.info(
            "Downgrading frame_break_pop -> parallax_dolly on panel %s (%s, top_crop=%.2f)",
            panel_id,
            layer_safety.get("frame_break_blocked_reason"),
            float(layer_safety.get("top_edge_crop_ratio") or 0.0),
        )
        arch = "parallax_dolly"
    # Partial-Subject-Split Guard (#276 p5_5): prevent detached floating hair/partial scalp sliding off BG face!
    parallax_fg_locked = (arch == "parallax_dolly" and not bool(layer_safety.get("parallax_safe", True)))

    panel_src_for_glow = bg_src
    if panel_art_path is not None and panel_art_path.is_file():
        with Image.open(panel_art_path) as p_im:
            panel_src_for_glow = p_im.convert("RGB").resize((lw, lh), Image.Resampling.LANCZOS)
    glow_f = _load_emissive_glow_rgb(glow_path, panel_src_for_glow, (lw, lh))

    # Build 2x anti-aliased polygon clip mask when panel has diagonal/trapezoid/irregular polygon_norm!
    poly_clip_f: np.ndarray | None = None
    if panel_polygon_local and is_non_rectangular_polygon(panel_polygon_local, (0, 0, lw, lh)):
        ss = 2
        pm_hi = Image.new("L", (lw * ss, lh * ss), 0)
        ImageDraw.Draw(pm_hi).polygon([(px * ss, py * ss) for px, py in panel_polygon_local], fill=255)
        poly_clip_f = (np.asarray(pm_hi.resize((lw, lh), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0)[..., None]

    def _write_panel_clipped(dst_frame: np.ndarray, patch_rgb: np.ndarray) -> None:
        if poly_clip_f is None:
            dst_frame[ly : ly + lh, lx : lx + lw] = patch_rgb
        else:
            bg_under = dst_frame[ly : ly + lh, lx : lx + lw].astype(np.float32)
            blended = patch_rgb.astype(np.float32) * poly_clip_f + bg_under * (1.0 - poly_clip_f)
            dst_frame[ly : ly + lh, lx : lx + lw] = np.clip(blended, 0.0, 255.0).astype(np.uint8)

    # For `frame_break_pop`, expand FG canvas past the black manga border so character breaks out onto white gutter!
    fb_pad = max(26, int(round(min(lw, lh) * 0.14))) if arch == "frame_break_pop" else 0
    if fb_pad > 0:
        fg_padded = Image.new("RGBA", (lw + fb_pad * 2, lh + fb_pad * 2), (0, 0, 0, 0))
        fg_padded.paste(fg_src, (fb_pad, fb_pad))
    else:
        fg_padded = fg_src

    particles = _seed_vfx_particles(lw, lh, f"{panel_id}_{atmosphere}", 36 if atmosphere == "rain" else 28) if arch == "atmosphere_depth" else []

    # Build ffmpeg rawvideo + audio mix command (TTS + optional beat-locked Comic SFX + alimiter!)
    cmd: list[str] = [
        ffmpeg_exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{stage_w}x{stage_h}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
    ]
    a_idx = 1
    fc_audio: list[str] = []
    has_tts = bool(audio_path is not None and audio_path.is_file())
    has_sfx = bool(sfx_mp3_path is not None and sfx_mp3_path.is_file())

    if has_tts and has_sfx:
        cmd.extend(["-i", str(audio_path), "-i", str(sfx_mp3_path)])
        fc_audio.append(
            f"[1:a]apad=whole_dur={dur_sec:.3f},aresample=44100,aformat=channel_layouts=stereo[vo];"
            f"[2:a]aresample=44100,aformat=channel_layouts=stereo,adelay=50|50,apad=whole_dur={dur_sec:.3f}[sfx];"
            f"[vo][sfx]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.89:attack=5:release=50[aout]"
        )
        a_map = "[aout]"
    elif has_tts:
        cmd.extend(["-i", str(audio_path)])
        fc_audio.append(
            f"[1:a]apad=whole_dur={dur_sec:.3f},aresample=44100,aformat=channel_layouts=stereo,alimiter=limit=0.89:attack=5:release=50[aout]"
        )
        a_map = "[aout]"
    elif has_sfx:
        cmd.extend(["-i", str(sfx_mp3_path)])
        fc_audio.append(
            f"[1:a]aresample=44100,aformat=channel_layouts=stereo,adelay=50|50,apad=whole_dur={dur_sec:.3f},alimiter=limit=0.89:attack=5:release=50[aout]"
        )
        a_map = "[aout]"
    else:
        cmd.extend(["-f", "lavfi", "-t", f"{dur_sec:.3f}", "-i", "anullsrc=r=44100:cl=stereo"])
        a_map = f"{a_idx}:a"

    if fc_audio:
        cmd.extend(["-filter_complex", ";".join(fc_audio)])
    cmd.extend(
        [
            "-map",
            "0:v",
            "-map",
            a_map,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(fps),
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-t",
            f"{dur_sec:.3f}",
            str(out_mp4),
        ]
    )

    # Pre-split static region overlays so per-frame work touches ONLY the hero panel box!
    top_has_alpha = top_overlay_rgba[..., 3] > 0
    # Compute dirty bounding box covering hero panel + overflow pad (and whole frame only if needed)
    ox0 = max(0, lx - fb_pad)
    oy0 = max(0, ly - fb_pad)
    ox1 = min(stage_w, lx + lw + fb_pad)
    oy1 = min(stage_h, ly + lh + fb_pad)

    # Pre-composite static areas OUTSIDE dirty box once
    static_frame = base_stage_rgb.copy()
    _alpha_paste_np(static_frame, top_overlay_rgba, 0, 0)
    top_dirty = top_overlay_rgba[oy0:oy1, ox0:ox1]
    base_dirty = base_stage_rgb[oy0:oy1, ox0:ox1]
    panel_base_arr = np.asarray(panel_src_for_glow, dtype=np.float32)

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=_creation_flags(),
    )
    assert proc.stdin is not None
    try:
        frame = static_frame.copy()
        for f_i in range(n_frames):
            if is_cancelled is not None and is_cancelled():
                proc.kill()
                raise RuntimeError("MP4 导出任务已取消")
            t = f_i / float(fps)
            frac = min(1.0, max(0.0, t / max(0.6, dur_sec)))
            # Monotonic one-way cubic ease-out: ZERO oscillating bounce!
            u = 1.0 - (1.0 - frac) ** 3

            # Reset dirty slice to un-overlayed page base (which preserves black panel border & white gutter!)
            frame[oy0:oy1, ox0:ox1] = base_dirty

            if arch == "energy_pulse_mask":
                # 0.0px movement on faces/ink — ONLY emissive glow pixels breathe smoothly!
                pulse = 0.5 * (1.0 - math.cos(2.0 * math.pi * t / 3.2))
                gain = (0.18 + 0.42 * pulse) * inten
                lit = np.clip(panel_base_arr + glow_f * gain, 0.0, 255.0).astype(np.uint8)
                _write_panel_clipped(frame, lit)

            elif arch == "frame_break_pop":
                # Plane 0: BG clipped strictly inside panel polygon / black border
                bg_f = _affine_subpixel_pil(
                    bg_src, lw, lh,
                    scale=1.06 + 0.028 * u,
                    tx=-0.012 * lw * u,
                    ty=0.005 * lh * u,
                )
                _write_panel_clipped(frame, np.asarray(bg_f, dtype=np.uint8))

                # Optional crisp 1-shot impact pulse ONLY on first 140ms if panel carries boom/punch SFX
                imp_dx, imp_dy, flash_v = 0.0, 0.0, 0.0
                if sfx_text and re.search(r"轰|砰|一击|爆|啪嚓|BOOM|POW", sfx_text, re.I) and t <= 0.16:
                    a_px = min(5.5, 3.8 + 1.7 * inten)
                    imp_dx = a_px * math.exp(-20.0 * t) * math.sin(44.0 * t)
                    imp_dy = a_px * 0.55 * math.exp(-22.0 * t) * math.cos(38.0 * t)
                    if t < 0.055:
                        flash_v = 0.16 * (1.0 - t / 0.055)

                # Plane 2: FG Character Cutout breaks OUT past black panel border onto white gutter with volumetric shadow!
                if fg_has_pixels:
                    ow_p, oh_p = fg_padded.size
                    fg_scale = 1.00 + (0.078 + 0.024 * inten) * u
                    fg_tx = 0.012 * lw * u + imp_dx
                    fg_ty = -(0.046 + 0.018 * inten) * lh * u + imp_dy
                    fg_t = _affine_subpixel_pil(
                        fg_padded, ow_p, oh_p,
                        scale=fg_scale, tx=fg_tx, ty=fg_ty, fill_transparent=True,
                    )
                    # Volumetric drop shadow cast onto white gutter & black border right underneath FG
                    sh_alpha = fg_t.getchannel("A").filter(ImageFilter.GaussianBlur(radius=7))
                    sh_arr = np.zeros((oh_p, ow_p, 4), dtype=np.uint8)
                    sh_arr[..., 3] = np.clip(np.asarray(sh_alpha, dtype=np.float32) * (0.48 * min(1.0, 0.35 + 0.65 * u)), 0, 255).astype(np.uint8)
                    _alpha_paste_np(frame, sh_arr, lx - fb_pad + 5, ly - fb_pad + 8)
                    _alpha_paste_np(frame, np.asarray(fg_t, dtype=np.uint8), lx - fb_pad, ly - fb_pad)

                if flash_v > 0.005:
                    sl = frame[ly : ly + lh, lx : lx + lw].astype(np.float32)
                    _write_panel_clipped(frame, np.clip(sl + 255.0 * flash_v, 0.0, 255.0).astype(np.uint8))

            elif arch == "atmosphere_depth":
                # Plane 0: BG drifting gently
                bg_f = _affine_subpixel_pil(
                    bg_src, lw, lh,
                    scale=1.05 + 0.024 * u,
                    tx=-0.012 * lw * u,
                    ty=0.003 * lh * u,
                )
                panel_comp = np.array(bg_f, dtype=np.uint8, copy=True)
                # Plane 1: Atmospheric VFX strictly BEHIND FG character cutout (ZERO dots on faces!)
                vfx_rgba = np.asarray(_render_behind_fg_vfx_frame(lw, lh, atmosphere, t, inten, particles), dtype=np.uint8)
                _alpha_paste_np(panel_comp, vfx_rgba, 0, 0)
                # Plane 2: Clean FG cutout on top of VFX
                if fg_has_pixels:
                    fg_t = _affine_subpixel_pil(
                        fg_src, lw, lh,
                        scale=1.00 + 0.022 * u,
                        tx=0.006 * lw * u,
                        ty=-0.003 * lh * u,
                        fill_transparent=True,
                    )
                    _alpha_paste_np(panel_comp, np.asarray(fg_t, dtype=np.uint8), 0, 0)
                _write_panel_clipped(frame, panel_comp)

            elif arch == "kinetic_impact":
                # STRICTLY ONE-SHOT (t <= 0.16s): 140ms damped recoil + 55ms flash -> 100.0% dead-still for t > 0.22s!
                u_imp = 1.0 - (1.0 - min(1.0, t / 0.22)) ** 3
                if t <= 0.16:
                    a_px = min(6.0, 4.2 + 1.8 * inten)
                    dx = a_px * math.exp(-20.0 * t) * math.sin(44.0 * t)
                    dy = a_px * 0.55 * math.exp(-22.0 * t) * math.cos(38.0 * t)
                else:
                    dx, dy = 0.0, 0.0
                flash_v = (0.18 * (1.0 - t / 0.055)) if t < 0.055 else 0.0

                bg_f = _affine_subpixel_pil(
                    bg_src, lw, lh,
                    scale=1.05 + 0.022 * u_imp,
                    tx=-0.008 * lw * u_imp + dx * 0.55,
                    ty=dy * 0.55,
                )
                panel_comp = np.array(bg_f, dtype=np.uint8, copy=True)
                if fg_has_pixels:
                    fg_t = _affine_subpixel_pil(
                        fg_src, lw, lh,
                        scale=1.00 + 0.045 * u_imp,
                        tx=0.010 * lw * u_imp + dx,
                        ty=-0.005 * lh * u_imp + dy,
                        fill_transparent=True,
                    )
                    _alpha_paste_np(panel_comp, np.asarray(fg_t, dtype=np.uint8), 0, 0)
                if flash_v > 0.005:
                    panel_comp = np.clip(panel_comp.astype(np.float32) + 255.0 * flash_v, 0.0, 255.0).astype(np.uint8)
                _write_panel_clipped(frame, panel_comp)

            else:  # parallax_dolly (default 2.5D depth parallax — smooth monotonic counter-glide!)
                if parallax_fg_locked:
                    # Partial-subject split fallback: gentle unified zoom on intact full artwork (ZERO detached hair!)
                    uni_f = _affine_subpixel_pil(
                        panel_src_for_glow, lw, lh,
                        scale=1.00 + 0.022 * u,
                        tx=0.0,
                        ty=0.0,
                    )
                    _write_panel_clipped(frame, np.asarray(uni_f, dtype=np.uint8))
                else:
                    bg_f = _affine_subpixel_pil(
                        bg_src, lw, lh,
                        scale=1.06 + 0.032 * u,
                        tx=-0.016 * lw * u,
                        ty=0.004 * lh * u,
                    )
                    panel_comp = np.array(bg_f, dtype=np.uint8, copy=True)
                    if fg_has_pixels:
                        fg_t = _affine_subpixel_pil(
                            fg_src, lw, lh,
                            scale=1.00 + 0.062 * u,
                            tx=0.020 * lw * u,
                            ty=-0.008 * lh * u,
                            fill_transparent=True,
                        )
                        _alpha_paste_np(panel_comp, np.asarray(fg_t, dtype=np.uint8), 0, 0)
                    _write_panel_clipped(frame, panel_comp)

            # Plane 3: Razor-sharp speech bubbles, focus rim & cinema subtitles strictly on top!
            _alpha_paste_np(frame, top_dirty, ox0, oy0)
            proc.stdin.write(frame.tobytes())

        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        rc = proc.wait(timeout=120.0)
        if rc != 0 or not out_mp4.is_file():
            raise RuntimeError(f"CPU 2.5D 渲染失败 (rc={rc}): {stderr_bytes.decode('utf-8', errors='replace')[:300]}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)


def render_project_animatic_mp4_sync(
    projects_dir: Path,
    project_id: str,
    *,
    aspect: str = "16:9",
    resolution: str = "720p",
    fps: int = 24,
    lang: str | None = None,
    page_start: int | None = None,
    page_end: int | None = None,
    enable_tts: bool = True,
    enable_sfx: bool = True,
    tts_provider: str = "edge",
    burn_subtitles: bool = True,
    use_gflow_clips: bool = True,
    bgm_path: str = "",
    bgm_preset: str = "",
    bgm_volume: float = 0.25,
    duck_music: bool = True,
    render_mode: str = "living_manga",
    auto_pick_hero_panels: bool = True,
    voice_overrides: dict[str, Any] | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Synchronously render a real Zero-VRAM MP4 Dynamic Motion Manga (动态漫画) + AI Voiceover + .srt subtitle track.

    - `render_mode="living_manga"` (DEFAULT): Renders the REAL FULL MANGA PAGE (multi-panel layout, borders & gutters intact)
      with designated Living Panels animated IN-PLACE inside their exact panel borders (splicing `gflow_video` clips or
      zero-VRAM CPU `living_fx` breathing/rain/shimmer/sakura/speed/neon overlays) while speech bubbles stay razor-sharp ON TOP!
    - `render_mode="panel_cinematic"`: Full-screen panel-by-panel Ken Burns slideshow mode.
    """
    ffmpeg_exe = find_ffmpeg_exe()
    if not ffmpeg_exe:
        raise RuntimeError("未检测到 CPU ffmpeg 编码器（请安装 imageio-ffmpeg）。")

    eff_render_mode = "panel_cinematic" if str(render_mode or "living_manga").strip().lower() == "panel_cinematic" else "living_manga"
    eff_aspect = "9:16" if str(aspect).strip() == "9:16" else "16:9"
    eff_res = "1080p" if str(resolution).strip() == "1080p" else "720p"
    eff_fps = max(12, min(30, int(fps or 24)))
    if eff_aspect == "16:9":
        stage_w, stage_h = (1920, 1080) if eff_res == "1080p" else (1280, 720)
    else:
        stage_w, stage_h = (1080, 1920) if eff_res == "1080p" else (720, 1280)

    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest = _read_json(pdir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    wb_meta = load_workbench_meta(pdir)
    active_lang = str(wb_meta.get("active_language") or manifest.get("language") or "zh")
    eff_lang = normalize_lang_code(lang) if lang else (active_lang if active_lang in VOICE_CATALOG_BY_LANG else "zh")

    all_page_nums = sorted(int(pg.get("page") or 1) for pg in (manifest.get("pages") or []))
    if not all_page_nums:
        raise ValueError("项目尚无已规划分镜页，无法导出动态漫画 MP4。")

    p_lo = int(page_start) if page_start is not None else all_page_nums[0]
    p_hi = int(page_end) if page_end is not None else all_page_nums[-1]
    selected_pages = [p for p in all_page_nums if p_lo <= p <= p_hi]
    if not selected_pages:
        selected_pages = all_page_nums

    timeline = build_animatic_timeline(projects_dir, project_id, language=eff_lang, pages=selected_pages)
    beats = list(timeline.get("beats") or [])
    if not beats:
        raise ValueError("所选页码区间内没有可渲染的分格镜头。")

    # Voice casting map
    voice_cast = get_animatic_voice_cast(projects_dir, project_id, lang=eff_lang)
    voice_by_speaker = {
        str(s["speaker"]): {"voice": str(s["voice"]), "rate": str(s.get("rate") or "+0%"), "pitch": str(s.get("pitch") or "+0Hz")}
        for s in (voice_cast.get("speakers") or [])
    }
    if isinstance(voice_overrides, dict):
        for sp, spec in voice_overrides.items():
            if isinstance(spec, dict) and spec.get("voice"):
                voice_by_speaker[str(sp)] = {
                    "voice": str(spec["voice"]),
                    "rate": str(spec.get("rate") or "+0%"),
                    "pitch": str(spec.get("pitch") or "+0Hz"),
                }
            elif isinstance(spec, str) and spec.strip():
                voice_by_speaker[str(sp)] = {"voice": spec.strip(), "rate": "+0%", "pitch": "+0Hz"}
    default_voice_spec = voice_by_speaker.get("旁白") or {
        "voice": VOICE_CATALOG_BY_LANG[eff_lang][0]["id"],
        "rate": "+0%",
        "pitch": "+0Hz",
    }

    def _emit_prog(stage: str, stage_label: str, progress: int, current_beat: int) -> None:
        if on_progress is not None:
            on_progress(
                {
                    "stage": stage,
                    "stage_label": stage_label,
                    "progress": max(0, min(100, int(progress))),
                    "overall_pct": max(0, min(100, int(progress))),
                    "current_beat": int(current_beat),
                    "total_beats": len(beats),
                }
            )

    def _check_cancel() -> None:
        if is_cancelled is not None and is_cancelled():
            raise RuntimeError("MP4 导出任务已取消")

    gflow_exe = find_gflow_exe()
    tts_cache_dir = pdir / "animatic_cache" / "tts"
    clips_dir = pdir / "animatic_clips"
    style = manifest.get("style") or {}
    pg_map = {int(pg.get("page") or 0): pg for pg in (manifest.get("pages") or [])}

    # Step A: Serial AI Voiceover synthesis via `gflow voice tts --provider edge` (0 Flow credits, 0 GPU VRAM)
    beat_audio_paths: list[Path | None] = []
    beat_durations: list[float] = []
    tts_synthesized = 0
    _emit_prog("tts", f"1/3 AI 角色配音合成（共 {len(beats)} 镜）…", 5, 0)

    for b_idx, beat in enumerate(beats):
        _check_cancel()
        cap = str(beat.get("caption_text") or "").strip()
        audio_p: Path | None = None
        dur_sec = max(1.8, float(beat.get("duration_ms") or 2600) / 1000.0)

        if enable_tts and cap:
            sp = str(beat.get("speaker") or "").strip() or "旁白"
            vspec = voice_by_speaker.get(sp, default_voice_spec)
            audio_p = _synthesize_beat_tts_audio(
                gflow_exe=gflow_exe,
                cache_dir=tts_cache_dir,
                text=cap,
                provider=tts_provider,
                voice=vspec["voice"],
                rate=vspec["rate"],
                pitch=vspec["pitch"],
            )
            if audio_p is not None and audio_p.is_file():
                tts_synthesized += 1
                a_dur = probe_media_duration_sec(ffmpeg_exe, audio_p)
                if a_dur > 0.15:
                    # Fit beat cleanly to spoken voiceover + gentle 0.55s breathing tail
                    dur_sec = max(1.8, a_dur + 0.55)

        beat_audio_paths.append(audio_p)
        beat_durations.append(round(dur_sec, 3))
        pct = 5 + int(round(30.0 * (b_idx + 1) / max(1, len(beats))))
        _emit_prog("tts", f"1/3 AI 角色配音合成 ({b_idx + 1}/{len(beats)})…", pct, b_idx + 1)

    # Pre-load or render needed page images + transparent bubble overlays (for Living Manga mode!)
    living_info = get_animatic_living_panels(projects_dir, project_id)
    living_panels_map = living_info.get("panels") or {}
    auto_hero_set = set(living_info.get("auto_hero_panels") or [])

    page_images: dict[int, Image.Image] = {}
    page_bubble_overlays: dict[int, Image.Image] = {}
    page_bubble_only_overlays: dict[int, Image.Image] = {}
    page_scenes_cache: dict[int, dict[str, Any]] = {}
    try:
        for pg_num in selected_pages:
            pg_dict = pg_map.get(pg_num) or {"page": pg_num, "panels": []}
            sc = load_page_scene(projects_dir, project_id, pg_num, refresh_panels=True)
            if eff_lang != str(sc.get("active_language") or "zh"):
                sc = build_localized_scene_view(sc, eff_lang, style)
            page_scenes_cache[pg_num] = sc

            if eff_render_mode == "living_manga":
                page_bubble_overlays[pg_num] = render_scene_bubbles_overlay_rgba(pg_dict, sc, style, include_borders=True)
                page_bubble_only_overlays[pg_num] = render_scene_bubbles_overlay_rgba(pg_dict, sc, style, include_borders=False)

            if eff_lang == active_lang:
                rp = resolve_project_asset(
                    pdir, pg_dict.get("composed_image_path"), [pdir / "pages" / f"page_{pg_num:02d}.png"]
                )
                if rp is not None and rp.is_file():
                    with Image.open(rp) as im:
                        page_images[pg_num] = im.convert("RGB").copy()
                    continue
            page_images[pg_num] = render_scene_page_image(pdir, pg_dict, sc, style, resolve_project_asset)

        # Pre-determine active hero panels across selected pages & batch-load/cache their 2.5D layers ONCE (0 GPU VRAM!)
        hero_panel_cfg_by_id: dict[str, dict[str, Any]] = {}
        if eff_render_mode == "living_manga":
            for pg_num in selected_pages:
                sc_pg = page_scenes_cache[pg_num]
                pg_pids = [str(p.get("id") or "") for p in (sc_pg.get("panels") or [])]
                has_manual = any(
                    str((living_panels_map.get(ppid) or {}).get("mode") or "static") in ("living_fx", "gflow_video")
                    for ppid in pg_pids
                )
                for ppid in pg_pids:
                    lp = living_panels_map.get(ppid) or {}
                    lmode = str(lp.get("mode") or "static")
                    if lmode == "static" and not has_manual and auto_pick_hero_panels and ppid in auto_hero_set:
                        lmode = "living_fx"
                    if lmode != "static":
                        hero_panel_cfg_by_id[ppid] = {**lp, "effective_mode": lmode}

        layers_by_panel: dict[str, dict[str, Any]] = {}
        layer_pids_needed = [
            ppid
            for ppid, cfg_lp in hero_panel_cfg_by_id.items()
            if cfg_lp.get("effective_mode") == "living_fx"
        ]
        if layer_pids_needed:
            from .living_layers import ensure_panels_25d_layers_batch

            _emit_prog("render_beats", f"2/3 正在准备 {len(layer_pids_needed)} 格 2.5D 景深图层（零显存）…", 35, 0)
            try:
                layers_by_panel = ensure_panels_25d_layers_batch(projects_dir, project_id, layer_pids_needed)
            except Exception as exc:
                LOGGER.warning("Batch 2.5D layer load fallback: %s", exc)

        # Step B: Prepare True 2.5D Sub-Pixel Hero Beats + Crisp Static Beats + Comic SFX Mixing!
        from .sfx_studio import ensure_comic_sfx_mp3, match_beat_sfx_cue

        mode_zh = "2.5D 动态漫画整页渲染" if eff_render_mode == "living_manga" else "零显存运镜渲染"
        _emit_prog("render_beats", f"2/3 {mode_zh}（准备素材 0/{len(beats)} 镜）…", 36, 0)
        gflow_clips_used = 0
        sfx_cues_used = 0
        archetypes_used: dict[str, int] = {}
        living_panels_animated: set[str] = set()
        srt_lines: list[str] = []
        srt_idx = 1
        t_cursor = 0.0
        t_render_start = time.monotonic()
        seen_pages_for_beat: set[int] = set()

        with tempfile.TemporaryDirectory(prefix="mf_animatic_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            beat_mp4s: list[Path] = []
            # Each task is either ("ffmpeg", idx, cmd, mp4_path) or ("py_25d", idx, kwargs_dict, mp4_path)
            beat_render_tasks: list[tuple[str, int, Any, Path]] = []

            for b_idx, beat in enumerate(beats):
                _check_cancel()
                pg_num = int(beat["page"])
                pid = str(beat.get("panel_id") or "")
                dur_sec = beat_durations[b_idx]
                audio_p = beat_audio_paths[b_idx]
                cap = str(beat.get("caption_text") or "").strip()
                speaker = str(beat.get("speaker") or "").strip()
                sfx_text = str(beat.get("sfx_text") or "").strip()
                is_first_on_page = pg_num not in seen_pages_for_beat
                seen_pages_for_beat.add(pg_num)

                if cap:
                    beat_kind = str(beat.get("kind") or "speech")
                    loc_speaker = _localize_speaker_label(speaker, beat_kind, eff_lang) if speaker else ""
                    srt_sep = ": " if eff_lang in ("en", "ko") else "："
                    srt_label = f"{loc_speaker}{srt_sep}{cap}" if loc_speaker else cap
                    srt_lines.append(
                        f"{srt_idx}\n"
                        f"{_format_srt_timestamp(t_cursor)} --> {_format_srt_timestamp(t_cursor + max(0.4, dur_sec - 0.15))}\n"
                        f"{srt_label}\n"
                    )
                    srt_idx += 1
                t_cursor += dur_sec

                ov_png = tmp_dir / f"ov_{b_idx:04d}.png"
                _render_subtitle_overlay_png(
                    stage_w,
                    stage_h,
                    speaker=speaker,
                    caption_text=cap,
                    sfx_text=sfx_text,
                    kind=str(beat.get("kind") or "speech"),
                    lang=eff_lang,
                    burn_subtitles=burn_subtitles,
                    out_png=ov_png,
                )

                beat_mp4 = tmp_dir / f"beat_{b_idx:04d}.mp4"

                # Resolve matched procedural Comic SFX cue (max 1 per beat, 0 GPU VRAM)
                active_hero_cfg = hero_panel_cfg_by_id.get(pid) if eff_render_mode == "living_manga" else None
                active_arch = (
                    "gflow_ai_living"
                    if (active_hero_cfg and active_hero_cfg.get("effective_mode") == "gflow_video")
                    else (
                        normalize_living_archetype(active_hero_cfg.get("archetype") or active_hero_cfg.get("preset"))
                        if active_hero_cfg
                        else "static"
                    )
                )
                active_atm = (
                    infer_atmosphere_kind(active_hero_cfg.get("preset"), active_hero_cfg.get("atmosphere"))
                    if active_hero_cfg
                    else ""
                )
                sfx_mp3_p: Path | None = None
                if enable_sfx:
                    cue_id = match_beat_sfx_cue(
                        sfx_text=sfx_text,
                        caption_text=cap,
                        archetype=active_arch,
                        atmosphere_kind=active_atm,
                        is_first_beat_on_page=is_first_on_page,
                    )
                    if cue_id:
                        try:
                            sfx_mp3_p = ensure_comic_sfx_mp3(cue_id)
                            sfx_cues_used += 1
                        except Exception as sfx_exc:
                            LOGGER.debug("Skipping comic SFX '%s': %s", cue_id, sfx_exc)

                if eff_render_mode == "living_manga":
                    # === TRUE 2.5D LIVING MOTION MANGA: Active-Panel Focus + 4-Plane Sub-Pixel Depth (ZERO JITTER!) ===
                    pg_im = page_images[pg_num]
                    cw_im, ch_im = pg_im.size
                    px, py, pw, ph, _sc_fit = _compute_living_page_placement(cw_im, ch_im, stage_w, stage_h, beat["norm_rect"])

                    # Base full-page frame on obsidian reading mat with subtle 0.85 inactive-panel focus choreography!
                    base_stage = Image.new("RGB", (stage_w, stage_h), (10, 12, 18))
                    fitted_page = pg_im.resize((pw, ph), Image.Resampling.LANCZOS)
                    anr = beat["norm_rect"]
                    ax0 = px + int(round(anr["x"] * pw))
                    ay0 = py + int(round(anr["y"] * ph))
                    ax1 = px + int(round((anr["x"] + anr["w"]) * pw))
                    ay1 = py + int(round((anr["y"] + anr["h"]) * ph))

                    base_stage.paste(fitted_page, (px, py))
                    base_arr = np.asarray(base_stage, dtype=np.uint8).copy()
                    # Dim inactive page area softly to 0.85 while illuminating active panel 1.00 (skip if splash covers >85% page)
                    if (anr["w"] * anr["h"]) < 0.82:
                        page_slice = base_arr[py : py + ph, px : px + pw].astype(np.float32) * 0.85
                        base_arr[py : py + ph, px : px + pw] = page_slice.astype(np.uint8)
                        # Restore crisp 1.00 brightness inside active panel rect
                        fx0, fy0 = max(px, ax0), max(py, ay0)
                        fx1, fy1 = min(px + pw, ax1), min(py + ph, ay1)
                        if fx1 > fx0 and fy1 > fy0:
                            orig_fp = np.asarray(fitted_page, dtype=np.uint8)
                            base_arr[fy0:fy1, fx0:fx1] = orig_fp[fy0 - py : fy1 - py, fx0 - px : fx1 - px]

                    # Build crisp top overlay (for frame_break_pop: omit borders so FG breaks OVER black border while bubbles stay on top!)
                    top_rgba_im = Image.new("RGBA", (stage_w, stage_h), (0, 0, 0, 0))
                    bub_ov = (
                        page_bubble_only_overlays.get(pg_num)
                        if active_arch == "frame_break_pop"
                        else page_bubble_overlays.get(pg_num)
                    )
                    if bub_ov is not None:
                        fitted_bub = bub_ov.resize((pw, ph), Image.Resampling.LANCZOS)
                        top_rgba_im.alpha_composite(fitted_bub, (px, py))

                    # Clean golden active-panel focus rim (supports diagonal polygons too; omitted on frame_break_pop!)
                    if active_arch != "frame_break_pop":
                        tdraw = ImageDraw.Draw(top_rgba_im)
                        rim_w = max(3, int(round(min(stage_w, stage_h) * 0.0045)))
                        p_poly_n = (active_hero_cfg.get("polygon_norm") if active_hero_cfg else None) or (living_panels_map.get(pid) or {}).get("polygon_norm")
                        if isinstance(p_poly_n, list) and len(p_poly_n) >= 3:
                            stage_poly = [(px + float(pt[0]) * pw, py + float(pt[1]) * ph) for pt in p_poly_n]
                            tdraw.line(stage_poly + [stage_poly[0]], fill=(245, 158, 11, 210), width=rim_w, joint="curve")
                        else:
                            tdraw.rectangle([ax0, ay0, ax1, ay1], outline=(245, 158, 11, 210), width=rim_w)

                    with Image.open(ov_png) as sub_im:
                        top_rgba_im.alpha_composite(sub_im.convert("RGBA"), (0, 0))
                    top_rgba_arr = np.asarray(top_rgba_im, dtype=np.uint8)

                    # Case 1: Active panel is a cloud `gflow_video` clip
                    cloud_p = (
                        (clips_dir / f"{pid}.mp4")
                        if (use_gflow_clips and active_hero_cfg and active_hero_cfg.get("effective_mode") == "gflow_video")
                        else None
                    )
                    if cloud_p is not None and cloud_p.is_file() and cloud_p.stat().st_size > 2048:
                        gflow_clips_used += 1
                        living_panels_animated.add(pid)
                        archetypes_used["gflow_ai_living"] = archetypes_used.get("gflow_ai_living", 0) + 1
                        bn = active_hero_cfg.get("bbox_norm") or [anr["x"], anr["y"], anr["w"], anr["h"]]
                        lx = px + int(round(bn[0] * pw))
                        ly = py + int(round(bn[1] * ph))
                        lw = max(24, int(round(bn[2] * pw)) // 2 * 2)
                        lh = max(24, int(round(bn[3] * ph)) // 2 * 2)
                        base_stage_png = tmp_dir / f"lm_base_{b_idx:04d}.png"
                        top_ov_png = tmp_dir / f"lm_top_{b_idx:04d}.png"
                        Image.fromarray(base_arr, mode="RGB").save(base_stage_png, format="PNG")
                        top_rgba_im.save(top_ov_png, format="PNG")
                        cmd = [
                            ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
                            "-loop", "1", "-framerate", str(eff_fps), "-t", f"{dur_sec:.3f}", "-i", str(base_stage_png),
                            "-loop", "1", "-framerate", str(eff_fps), "-t", f"{dur_sec:.3f}", "-i", str(top_ov_png),
                            "-stream_loop", "-1", "-t", f"{dur_sec:.3f}", "-i", str(cloud_p),
                        ]
                        fc_parts = [
                            f"[0:v]setsar=1[v0];"
                            f"[2:v]scale={lw}:{lh}:force_original_aspect_ratio=increase,crop={lw}:{lh},fps={eff_fps},setsar=1[lpv];"
                            f"[v0][lpv]overlay={lx}:{ly}:shortest=1[vm];"
                            f"[vm][1:v]overlay=0:0:shortest=1[v]"
                        ]
                        in_a = 3
                        if audio_p is not None and audio_p.is_file() and sfx_mp3_p is not None:
                            cmd.extend(["-i", str(audio_p), "-i", str(sfx_mp3_p)])
                            fc_parts.append(
                                f"[{in_a}:a]apad=whole_dur={dur_sec:.3f},aresample=44100,aformat=channel_layouts=stereo[vo];"
                                f"[{in_a+1}:a]aresample=44100,aformat=channel_layouts=stereo,adelay=50|50,apad=whole_dur={dur_sec:.3f}[sfx];"
                                f"[vo][sfx]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.89:attack=5:release=50[a]"
                            )
                            a_map = "[a]"
                        elif audio_p is not None and audio_p.is_file():
                            cmd.extend(["-i", str(audio_p)])
                            fc_parts.append(f"[{in_a}:a]apad=whole_dur={dur_sec:.3f},aresample=44100,aformat=channel_layouts=stereo,alimiter=limit=0.89:attack=5:release=50[a]")
                            a_map = "[a]"
                        elif sfx_mp3_p is not None:
                            cmd.extend(["-i", str(sfx_mp3_p)])
                            fc_parts.append(f"[{in_a}:a]aresample=44100,aformat=channel_layouts=stereo,adelay=50|50,apad=whole_dur={dur_sec:.3f},alimiter=limit=0.89:attack=5:release=50[a]")
                            a_map = "[a]"
                        else:
                            cmd.extend(["-f", "lavfi", "-t", f"{dur_sec:.3f}", "-i", "anullsrc=r=44100:cl=stereo"])
                            a_map = f"{in_a}:a"
                        cmd.extend([
                            "-filter_complex", ";".join(fc_parts), "-map", "[v]", "-map", a_map,
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
                            "-r", str(eff_fps), "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
                            "-t", f"{dur_sec:.3f}", str(beat_mp4),
                        ])
                        beat_render_tasks.append(("ffmpeg", b_idx, cmd, beat_mp4))
                        beat_mp4s.append(beat_mp4)
                        continue

                    # Case 2: Active panel is a True 2.5D Living Hero Panel (`parallax_dolly` / `frame_break_pop` / `energy_pulse_mask` / `atmosphere_depth` / `kinetic_impact`)
                    lp_layers = layers_by_panel.get(pid) if (active_hero_cfg and active_hero_cfg.get("effective_mode") == "living_fx") else None
                    if lp_layers is not None and active_hero_cfg is not None:
                        living_panels_animated.add(pid)
                        archetypes_used[active_arch] = archetypes_used.get(active_arch, 0) + 1
                        bn = active_hero_cfg.get("bbox_norm") or [anr["x"], anr["y"], anr["w"], anr["h"]]
                        lx = max(0, px + int(round(bn[0] * pw)))
                        ly = max(0, py + int(round(bn[1] * ph)))
                        lw = max(24, min(stage_w - lx, int(round(bn[2] * pw)) // 2 * 2))
                        lh = max(24, min(stage_h - ly, int(round(bn[3] * ph)) // 2 * 2))
                        p_poly_n = active_hero_cfg.get("polygon_norm") or (living_panels_map.get(pid) or {}).get("polygon_norm")
                        poly_local_pts: list[tuple[float, float]] | None = None
                        if isinstance(p_poly_n, list) and len(p_poly_n) >= 3:
                            poly_local_pts = [
                                ((px + float(pt[0]) * pw) - lx, (py + float(pt[1]) * ph) - ly)
                                for pt in p_poly_n
                            ]
                        art_p = resolve_project_asset(pdir, None, [pdir / "panels" / f"{pid}.png"])
                        beat_render_tasks.append(
                            (
                                "py_25d",
                                b_idx,
                                {
                                    "ffmpeg_exe": ffmpeg_exe,
                                    "stage_w": stage_w,
                                    "stage_h": stage_h,
                                    "fps": eff_fps,
                                    "dur_sec": dur_sec,
                                    "base_stage_rgb": base_arr,
                                    "top_overlay_rgba": top_rgba_arr,
                                    "panel_rect": (lx, ly, lw, lh),
                                    "panel_polygon_local": poly_local_pts,
                                    "archetype": active_arch,
                                    "atmosphere": active_atm,
                                    "intensity": float(active_hero_cfg.get("intensity", 0.68)),
                                    "panel_id": pid,
                                    "bg_path": Path(lp_layers["bg_path"]),
                                    "fg_path": Path(lp_layers["fg_path"]),
                                    "glow_path": Path(lp_layers["glow_mask_path"]),
                                    "panel_art_path": art_p,
                                    "sfx_text": sfx_text,
                                    "audio_path": audio_p,
                                    "sfx_mp3_path": sfx_mp3_p,
                                    "out_mp4": beat_mp4,
                                },
                                beat_mp4,
                            )
                        )
                        beat_mp4s.append(beat_mp4)
                        continue

                    # Case 3: Noble Rock-Steady Print Manga Beat (80% of book — 0 jitter, crisp focus illumination + SFX!)
                    _alpha_paste_np(base_arr, top_rgba_arr, 0, 0)
                    static_png = tmp_dir / f"lm_static_{b_idx:04d}.png"
                    Image.fromarray(base_arr, mode="RGB").save(static_png, format="PNG")
                    cmd = [
                        ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
                        "-loop", "1", "-framerate", str(eff_fps), "-t", f"{dur_sec:.3f}", "-i", str(static_png),
                    ]
                    fc_parts = ["[0:v]setsar=1[v]"]
                    if audio_p is not None and audio_p.is_file() and sfx_mp3_p is not None:
                        cmd.extend(["-i", str(audio_p), "-i", str(sfx_mp3_p)])
                        fc_parts.append(
                            f"[1:a]apad=whole_dur={dur_sec:.3f},aresample=44100,aformat=channel_layouts=stereo[vo];"
                            f"[2:a]aresample=44100,aformat=channel_layouts=stereo,adelay=50|50,apad=whole_dur={dur_sec:.3f}[sfx];"
                            f"[vo][sfx]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.89:attack=5:release=50[a]"
                        )
                        a_map = "[a]"
                    elif audio_p is not None and audio_p.is_file():
                        cmd.extend(["-i", str(audio_p)])
                        fc_parts.append(f"[1:a]apad=whole_dur={dur_sec:.3f},aresample=44100,aformat=channel_layouts=stereo,alimiter=limit=0.89:attack=5:release=50[a]")
                        a_map = "[a]"
                    elif sfx_mp3_p is not None:
                        cmd.extend(["-i", str(sfx_mp3_p)])
                        fc_parts.append(f"[1:a]aresample=44100,aformat=channel_layouts=stereo,adelay=50|50,apad=whole_dur={dur_sec:.3f},alimiter=limit=0.89:attack=5:release=50[a]")
                        a_map = "[a]"
                    else:
                        cmd.extend(["-f", "lavfi", "-t", f"{dur_sec:.3f}", "-i", "anullsrc=r=44100:cl=stereo"])
                        a_map = "1:a"
                    cmd.extend([
                        "-filter_complex", ";".join(fc_parts), "-map", "[v]", "-map", a_map,
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
                        "-r", str(eff_fps), "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
                        "-t", f"{dur_sec:.3f}", str(beat_mp4),
                    ])
                    beat_render_tasks.append(("ffmpeg", b_idx, cmd, beat_mp4))
                    beat_mp4s.append(beat_mp4)
                    continue
                else:
                    # === PANEL CINEMATIC MODE (Secondary full-screen panel-by-panel mode) ===
                    cloud_clip = (clips_dir / f"{pid}.mp4") if (use_gflow_clips and pid) else None
                    use_cloud = bool(cloud_clip is not None and cloud_clip.is_file() and cloud_clip.stat().st_size > 2048)

                    if use_cloud and cloud_clip is not None:
                        gflow_clips_used += 1
                        vf_clip = (
                            f"[0:v]scale={stage_w}:{stage_h}:force_original_aspect_ratio=decrease,"
                            f"pad={stage_w}:{stage_h}:(ow-iw)/2:(oh-ih)/2:color=#080a10,fps={eff_fps},setsar=1[bg];"
                            f"[bg][1:v]overlay=0:0:shortest=1[v]"
                        )
                        cmd = [
                            ffmpeg_exe,
                            "-y",
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-stream_loop",
                            "-1",
                            "-t",
                            f"{dur_sec:.3f}",
                            "-i",
                            str(cloud_clip),
                            "-i",
                            str(ov_png),
                        ]
                    else:
                        src_png = tmp_dir / f"src_{b_idx:04d}.png"
                        _render_beat_stage_source_png(
                            page_images[pg_num],
                            beat["norm_rect"],
                            stage_w,
                            stage_h,
                            src_png,
                        )
                        kb_filter = _ken_burns_zoompan_filter(
                            str(beat.get("pan_preset") or "slow_drift"), stage_w, stage_h, dur_sec, eff_fps
                        )
                        vf_clip = f"[0:v]{kb_filter}[bg];[bg][1:v]overlay=0:0:shortest=1[v]"
                        cmd = [
                            ffmpeg_exe,
                            "-y",
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-i",
                            str(src_png),
                            "-loop",
                            "1",
                            "-framerate",
                            str(eff_fps),
                            "-t",
                            f"{dur_sec:.3f}",
                            "-i",
                            str(ov_png),
                        ]

                    if audio_p is not None and audio_p.is_file():
                        cmd.extend(
                            [
                                "-i",
                                str(audio_p),
                                "-filter_complex",
                                f"{vf_clip};[2:a]apad=whole_dur={dur_sec:.3f},aresample=44100,aformat=channel_layouts=stereo[a]",
                                "-map",
                                "[v]",
                                "-map",
                                "[a]",
                            ]
                        )
                    else:
                        cmd.extend(
                            [
                                "-f",
                                "lavfi",
                                "-t",
                                f"{dur_sec:.3f}",
                                "-i",
                                "anullsrc=r=44100:cl=stereo",
                                "-filter_complex",
                                vf_clip,
                                "-map",
                                "[v]",
                                "-map",
                                "2:a",
                            ]
                        )

                cmd.extend(
                    [
                        "-c:v",
                        "libx264",
                        "-preset",
                        "veryfast",
                        "-crf",
                        "22",
                        "-pix_fmt",
                        "yuv420p",
                        "-r",
                        str(eff_fps),
                        "-c:a",
                        "aac",
                        "-b:a",
                        "128k",
                        "-ar",
                        "44100",
                        "-ac",
                        "2",
                        "-t",
                        f"{dur_sec:.3f}",
                        str(beat_mp4),
                    ]
                )
                beat_render_tasks.append(("ffmpeg", b_idx, cmd, beat_mp4))
                beat_mp4s.append(beat_mp4)

            # Release full-resolution page PIL images BEFORE spawning parallel CPU workers so RAM stays low on 24p books!
            for im in list(page_images.values()):
                try:
                    im.close()
                except Exception:
                    pass
            page_images.clear()
            for ov_im in list(page_bubble_overlays.values()) + list(page_bubble_only_overlays.values()):
                try:
                    ov_im.close()
                except Exception:
                    pass
            page_bubble_overlays.clear()
            page_bubble_only_overlays.clear()

            # Execute CPU beat renders in bounded multi-core worker pool (0 GPU VRAM, ~2.5-3.5x faster on 24p!)
            max_cpu_workers = max(1, min(4, (os.cpu_count() or 4) // 2, len(beat_render_tasks)))
            t_encode_start = time.monotonic()
            done_beats = 0

            def _run_one_beat(task_item: tuple[str, int, Any, Path]) -> tuple[int, Path]:
                kind_b, idx_b, payload_b, mp4_b = task_item
                if is_cancelled is not None and is_cancelled():
                    raise RuntimeError("MP4 导出任务已取消")
                if kind_b == "py_25d":
                    _render_25d_living_beat_to_mp4(**payload_b, is_cancelled=is_cancelled)
                    return idx_b, mp4_b
                proc_b = subprocess.run(
                    payload_b,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=120.0,
                    creationflags=_creation_flags(),
                )
                if proc_b.returncode != 0 or not mp4_b.is_file():
                    raise RuntimeError(f"CPU ffmpeg 渲染第 {idx_b + 1} 镜失败：{proc_b.stderr.strip()[:300]}")
                return idx_b, mp4_b

            if max_cpu_workers <= 1:
                for task_item in beat_render_tasks:
                    _check_cancel()
                    _run_one_beat(task_item)
                    done_beats += 1
                    elapsed = max(0.1, time.monotonic() - t_encode_start)
                    eta_s = int(round((elapsed / done_beats) * max(0, len(beat_render_tasks) - done_beats)))
                    pct = 36 + int(round(50.0 * done_beats / max(1, len(beat_render_tasks))))
                    if on_progress is not None:
                        on_progress(
                            {
                                "stage": "render_beats",
                                "stage_label": f"2/3 {mode_zh} ({done_beats}/{len(beats)} 镜 · 预计剩余 {eta_s}s)…",
                                "progress": max(0, min(100, pct)),
                                "overall_pct": max(0, min(100, pct)),
                                "current_beat": done_beats,
                                "total_beats": len(beats),
                                "elapsed_sec": round(time.monotonic() - t_render_start, 1),
                                "eta_sec": eta_s,
                            }
                        )
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_cpu_workers) as pool:
                    fut_map = {pool.submit(_run_one_beat, item): item[1] for item in beat_render_tasks}
                    for fut in concurrent.futures.as_completed(fut_map):
                        fut.result()
                        done_beats += 1
                        elapsed = max(0.1, time.monotonic() - t_encode_start)
                        eta_s = int(round((elapsed / done_beats) * max(0, len(beat_render_tasks) - done_beats)))
                        pct = 36 + int(round(50.0 * done_beats / max(1, len(beat_render_tasks))))
                        if on_progress is not None:
                            on_progress(
                                {
                                    "stage": "render_beats",
                                    "stage_label": f"2/3 {mode_zh} ({done_beats}/{len(beats)} 镜 · {max_cpu_workers} 核并行 · 剩余约 {eta_s}s)…",
                                    "progress": max(0, min(100, pct)),
                                    "overall_pct": max(0, min(100, pct)),
                                    "current_beat": done_beats,
                                    "total_beats": len(beats),
                                    "elapsed_sec": round(time.monotonic() - t_render_start, 1),
                                    "eta_sec": eta_s,
                                }
                            )

            # Step C: Final Assembly + Optional BGM Audio Ducking + Synchronized .SRT
            _check_cancel()
            _emit_prog("assemble", "3/3 音画混流与 MP4 封装…", 88, len(beats))

            pages_dir = pdir / "pages"
            pages_dir.mkdir(parents=True, exist_ok=True)
            aspect_slug = "9x16" if eff_aspect == "9:16" else "16x9"
            out_mp4 = pages_dir / f"{project_id}_animatic_{aspect_slug}_{eff_lang}.mp4"
            out_srt = pages_dir / f"{project_id}_animatic_{aspect_slug}_{eff_lang}.srt"
            tmp_concat_mp4 = tmp_dir / "concat_raw.mp4"
            tmp_final_mp4 = pages_dir / f".{out_mp4.name}.tmp.{uuid.uuid4().hex[:6]}.mp4"

            concat_list = tmp_dir / "concat.txt"
            concat_lines = [f"file '{bp.as_posix().replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'" for bp in beat_mp4s]
            concat_list.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

            proc_cat = subprocess.run(
                [
                    ffmpeg_exe,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_list),
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(tmp_concat_mp4),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120.0,
                creationflags=_creation_flags(),
            )
            if proc_cat.returncode != 0 or not tmp_concat_mp4.is_file():
                raise RuntimeError(f"MP4 拼接失败：{proc_cat.stderr.strip()[:300]}")

            bgm_file = Path(str(bgm_path).strip()) if str(bgm_path or "").strip() else None
            resolved_bgm_preset = str(bgm_preset or "").strip().lower()
            if (bgm_file is None or not bgm_file.is_file()) and resolved_bgm_preset:
                from .bgm_studio import ensure_bgm_preset_mp3

                bgm_file = ensure_bgm_preset_mp3(resolved_bgm_preset)
                # Persist last-used BGM preset into animatic_config.json for Project Switcher 3D Cards
                try:
                    cfg_bgm = _load_animatic_config(pdir)
                    if cfg_bgm.get("bgm_preset") != resolved_bgm_preset:
                        cfg_bgm["bgm_preset"] = resolved_bgm_preset
                        cfg_bgm["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                        _write_json(_animatic_config_path(pdir), cfg_bgm)
                except Exception:
                    pass
            if bgm_file is not None and bgm_file.is_file():
                assembled_via_gflow = False
                eff_bgm_vol = max(0.02, min(1.0, float(bgm_volume if bgm_volume is not None else 0.25)))
                if gflow_exe and duck_music:
                    try:
                        proc_gf = subprocess.run(
                            [
                                gflow_exe,
                                "video",
                                "assemble",
                                str(tmp_concat_mp4),
                                "--music",
                                str(bgm_file),
                                "--music-volume",
                                f"{eff_bgm_vol:.2f}",
                                "--duck",
                                "--out-file",
                                str(tmp_final_mp4),
                                "--json",
                            ],
                            capture_output=True,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            timeout=120.0,
                            env=_gflow_env(),
                            creationflags=_creation_flags(),
                        )
                        if proc_gf.returncode == 0 and tmp_final_mp4.is_file() and tmp_final_mp4.stat().st_size > 2048:
                            assembled_via_gflow = True
                    except Exception:
                        assembled_via_gflow = False

                if not assembled_via_gflow:
                    if tmp_final_mp4.exists():
                        tmp_final_mp4.unlink(missing_ok=True)
                    if duck_music:
                        af = (
                            f"[1:a]volume={eff_bgm_vol:.3f}[bgm];"
                            f"[0:a]asplit=2[vo_sc][vo_mix];"
                            f"[bgm][vo_sc]sidechaincompress=threshold=0.03:ratio=6:attack=25:release=320[bgm_duck];"
                            f"[vo_mix][bgm_duck]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.89:attack=5:release=50[aout]"
                        )
                    else:
                        af = f"[1:a]volume={eff_bgm_vol:.3f}[bgm];[0:a][bgm]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.89:attack=5:release=50[aout]"
                    proc_mix = subprocess.run(
                        [
                            ffmpeg_exe,
                            "-y",
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-i",
                            str(tmp_concat_mp4),
                            "-stream_loop",
                            "-1",
                            "-i",
                            str(bgm_file),
                            "-filter_complex",
                            af,
                            "-map",
                            "0:v",
                            "-map",
                            "[aout]",
                            "-c:v",
                            "copy",
                            "-c:a",
                            "aac",
                            "-b:a",
                            "128k",
                            "-shortest",
                            "-movflags",
                            "+faststart",
                            str(tmp_final_mp4),
                        ],
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=120.0,
                        creationflags=_creation_flags(),
                    )
                    if proc_mix.returncode != 0 or not tmp_final_mp4.is_file():
                        raise RuntimeError(f"BGM 混音封装失败：{proc_mix.stderr.strip()[:300]}")
            else:
                shutil.copy2(tmp_concat_mp4, tmp_final_mp4)

            _windows_safe_replace(tmp_final_mp4, out_mp4)
            atomic_write_bytes(out_srt, ("\n".join(srt_lines)).encode("utf-8"))

    finally:
        for im in page_images.values():
            try:
                im.close()
            except Exception:
                pass

    final_dur = probe_media_duration_sec(ffmpeg_exe, out_mp4) or round(sum(beat_durations), 2)
    mtime_ms = int(out_mp4.stat().st_mtime * 1000)
    mp4_url = f"{_file_url_for(pdir, out_mp4)}?t={mtime_ms}"
    srt_url = f"{_file_url_for(pdir, out_srt)}?t={mtime_ms}"
    _emit_prog("done", "动态漫画 MP4 导出完成！", 100, len(beats))

    return {
        "ok": True,
        "project_id": project_id,
        "mp4_url": mp4_url,
        "mp4_path": str(out_mp4),
        "mp4_filename": out_mp4.name,
        "mp4_size_bytes": int(out_mp4.stat().st_size),
        "srt_url": srt_url,
        "srt_path": str(out_srt),
        "srt_filename": out_srt.name,
        "duration_sec": round(float(final_dur), 2),
        "total_beats": len(beats),
        "pages_included": selected_pages,
        "tts_beats_synthesized": tts_synthesized,
        "gflow_clips_used": gflow_clips_used,
        "sfx_cues_used": sfx_cues_used,
        "archetypes_used": archetypes_used,
        "render_mode": eff_render_mode,
        "living_panels_animated": sorted(living_panels_animated),
        "aspect": eff_aspect,
        "resolution": eff_res,
        "fps": eff_fps,
        "lang": eff_lang,
        "bgm_preset": resolved_bgm_preset or "",
        "zero_vram": True,
    }


# ============================================================================
# 4. Single-Shot Cloud AI Video Upgrade (`gflow video i2v` — Strict Guardrails)
# ============================================================================

def _clips_meta_path(pdir: Path) -> Path:
    return pdir / "animatic_clips" / "clips_meta.json"


def list_animatic_clips(projects_dir: Path, project_id: str) -> dict[str, Any]:
    """List cached cloud-upgraded AI video clips per panel for a project."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    clips_dir = pdir / "animatic_clips"
    raw_meta = _read_json(_clips_meta_path(pdir))
    meta_by_panel = raw_meta if isinstance(raw_meta, dict) else {}

    clips_out: list[dict[str, Any]] = []
    by_panel: dict[str, dict[str, Any]] = {}
    if clips_dir.is_dir():
        for mp4 in sorted(clips_dir.glob("*.mp4")):
            if mp4.name.startswith("."):
                continue
            pid = mp4.stem
            m = meta_by_panel.get(pid) if isinstance(meta_by_panel.get(pid), dict) else {}
            url = f"{_file_url_for(pdir, mp4)}?t={int(mp4.stat().st_mtime * 1000)}"
            entry = {
                "panel_id": pid,
                "page": int(m.get("page") or 1),
                "clip_url": url,
                "clip_path": str(mp4),
                "model": str(m.get("model") or "veo-lite"),
                "duration": int(m.get("duration") or 4),
                "aspect": str(m.get("aspect") or "16:9"),
                "prompt": str(m.get("prompt") or ""),
                "created_at": str(m.get("created_at") or ""),
                "size_bytes": int(mp4.stat().st_size),
            }
            clips_out.append(entry)
            by_panel[pid] = entry

    return {
        "ok": True,
        "project_id": project_id,
        "clips": clips_out,
        "by_panel": by_panel,
        "count": len(clips_out),
    }


def _find_panel_context(pdir: Path, panel_id: str, page_hint: int | None = None) -> tuple[int, dict[str, Any], Path]:
    manifest = _read_json(pdir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {pdir.name}")
    for pg in manifest.get("pages") or []:
        pg_num = int(pg.get("page") or 1)
        if page_hint is not None and pg_num != int(page_hint):
            continue
        for pnl in pg.get("panels") or []:
            if str(pnl.get("id") or "") == panel_id:
                img_p = resolve_project_asset(pdir, pnl.get("image_path"), [pdir / "panels" / f"{panel_id}.png"])
                if img_p is None or not img_p.is_file():
                    raise FileNotFoundError(f"Panel '{panel_id}' has no rendered artwork PNG yet.")
                return pg_num, pnl, img_p
    raise FileNotFoundError(f"Panel '{panel_id}' not found in project '{pdir.name}'")


def upgrade_beat_gflow_video(
    projects_dir: Path,
    project_id: str,
    *,
    panel_id: str,
    page: int | None = None,
    model: str = "veo-lite",
    duration: int = 4,
    aspect: str = "16:9",
    prompt: str = "",
    max_credits: int = 30,
    confirm_spend: bool = False,
) -> dict[str, Any]:
    """Single-shot cloud AI motion-clip upgrade for ONE panel via `gflow video i2v` (strict anti-spend safety!)."""
    pid = str(panel_id or "").strip()
    if not pid:
        raise ValueError("panel_id is required.")

    raw_model = str(model or "veo-lite").strip().lower()
    if raw_model in _RETIRED_VIDEO_MODELS:
        raise ValueError(f"Model '{model}' is retired on Google Flow. Use an active model: 'veo-lite', 'omni-1.2-flash', or 'veo-lite-lp'.")
    cli_model = _CANONICAL_CLI_MODEL_ALIASES.get(raw_model)
    if not cli_model:
        raise ValueError(f"Unsupported video model '{model}'. Allowed active models: veo-lite, omni-1.2-flash, veo-lite-lp.")

    eff_aspect = "9:16" if str(aspect).strip() == "9:16" else "16:9"
    eff_dur = int(duration or 4)
    if cli_model.startswith("veo") and eff_dur not in (4, 6, 8):
        raise ValueError(f"Model '{cli_model}' supports durations 4, 6, or 8 seconds (got {eff_dur}).")
    if cli_model == "omni-1.2-flash" and not (3 <= eff_dur <= 15):
        raise ValueError(f"Model 'omni-1.2-flash' supports durations 3..15 seconds (got {eff_dur}).")

    eff_cap = max(1, min(500, int(max_credits if max_credits is not None else 30)))

    pdir = _resolve_project_dir(projects_dir, project_id)
    pg_num, pnl, start_frame = _find_panel_context(pdir, pid, page_hint=page)
    start_frame_url = f"{_file_url_for(pdir, start_frame)}?t={int(start_frame.stat().st_mtime * 1000)}"

    eff_prompt = str(prompt or "").strip()
    if not eff_prompt:
        beat_txt = str(pnl.get("beat_summary") or pnl.get("action_and_expression") or "").strip()
        eff_prompt = (
            "Static locked tripod camera, zero camera pan, zero zoom, zero camera shake; preserve exact manga panel "
            "composition, ink linework, and character face; animate ONLY subtle natural secondary motion of hair, "
            f"cape, flames, smoke, or lighting. {beat_txt}".strip()
        )

    # STRICT 0-CREDIT DRY-RUN GATE whenever confirm_spend is NOT explicitly True!
    if confirm_spend is not True:
        status = get_gflow_status()
        return {
            "ok": True,
            "requires_confirmation": True,
            "panel_id": pid,
            "page": pg_num,
            "model": cli_model,
            "duration": eff_dur,
            "aspect": eff_aspect,
            "max_credits": eff_cap,
            "count": 1,
            "prompt": eff_prompt,
            "credits_balance": status.get("credits"),
            "gflow_ready": bool(status.get("installed") and status.get("authenticated")),
            "start_frame_path": str(start_frame),
            "start_frame_url": start_frame_url,
            "single_task_guard": True,
            "zero_vram": True,
            "warning_zh": (
                f"确认后将向 Google Flow 云端提交 1 条单任务（模型 {cli_model} · {eff_dur}秒 · {eff_aspect} · "
                f"扣点上限 {eff_cap} Credits，零本地显存消耗；如遇超时绝不自动重试以防重复扣点）。"
            ),
        }

    gflow_exe = find_gflow_exe()
    if not gflow_exe:
        raise RuntimeError("未检测到本地 gflow CLI，请先安装并登录 gflow。")

    # STRICT GLOBAL CONCURRENCY = 1 LOCK (HTTP 409 if another gflow video job is active)
    if not _GFLOW_VIDEO_LOCK.acquire(blocking=False):
        raise GflowBusyError("已有 1 个云端 AI 动态镜头任务正在执行（单任务并发锁防误扣点，请等待当前任务完成后再试）。")

    clips_dir = pdir / "animatic_clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    dest_mp4 = clips_dir / f"{pid}.mp4"
    tmp_mp4 = clips_dir / f".{pid}_{uuid.uuid4().hex[:6]}.mp4"

    try:
        # ALWAYS force --count 1 and --max-credits <cap>, NEVER auto-retry!
        cmd = [
            gflow_exe,
            "video",
            "i2v",
            "--initial-frame",
            str(start_frame),
            eff_prompt,
            "--model",
            cli_model,
            "--aspect",
            eff_aspect,
            "--duration",
            str(eff_dur),
            "--count",
            "1",
            "--max-credits",
            str(eff_cap),
            "--out-file",
            str(tmp_mp4),
            "--json",
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600.0,
            env=_gflow_env(),
            creationflags=_creation_flags(),
        )
        parsed_out = _extract_json_from_cli(proc.stdout) or _extract_json_from_cli(proc.stderr) or {}

        if proc.returncode != 0 or not tmp_mp4.is_file() or tmp_mp4.stat().st_size < 1024:
            # Parse RFC 9457 error envelope — NEVER auto-retry!
            err_obj = parsed_out if isinstance(parsed_out, dict) else {}
            charged = str(err_obj.get("charged") or ("no" if proc.returncode in (11, 28) else "unknown")).lower()
            next_action = str(err_obj.get("next_action") or "")
            operation_id = str(err_obj.get("operation_id") or "")
            detail = str(err_obj.get("detail") or err_obj.get("title") or proc.stderr.strip() or proc.stdout.strip() or f"gflow exit {proc.returncode}")
            reconcile_required = charged != "no"
            return {
                "ok": False,
                "panel_id": pid,
                "page": pg_num,
                "error": detail[:500],
                "exit_code": int(proc.returncode),
                "charged": charged,
                "next_action": next_action,
                "operation_id": operation_id,
                "reconcile_required": reconcile_required,
                "retried": False,
            }

        _windows_safe_replace(tmp_mp4, dest_mp4)
        credits_spent = parsed_out.get("credits_spent") if isinstance(parsed_out, dict) else None

        meta = _read_json(_clips_meta_path(pdir))
        meta_dict = meta if isinstance(meta, dict) else {}
        meta_dict[pid] = {
            "panel_id": pid,
            "page": pg_num,
            "model": cli_model,
            "duration": eff_dur,
            "aspect": eff_aspect,
            "prompt": eff_prompt,
            "credits_spent": credits_spent,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        _write_json(_clips_meta_path(pdir), meta_dict)

        # Auto-mark this panel as `mode: "gflow_video"` in animatic_config.json for Living Motion Manga!
        try:
            set_animatic_living_panel(
                projects_dir,
                project_id,
                panel_id=pid,
                page=pg_num,
                mode="gflow_video",
                loop=True,
            )
        except Exception:
            pass

        clip_url = f"{_file_url_for(pdir, dest_mp4)}?t={int(dest_mp4.stat().st_mtime * 1000)}"
        return {
            "ok": True,
            "panel_id": pid,
            "page": pg_num,
            "clip_url": clip_url,
            "clip_path": str(dest_mp4),
            "model": cli_model,
            "duration": eff_dur,
            "aspect": eff_aspect,
            "prompt": eff_prompt,
            "credits_spent": credits_spent,
            "size_bytes": int(dest_mp4.stat().st_size),
            "zero_vram": True,
        }
    finally:
        invalidate_gflow_status_cache()
        if tmp_mp4.exists():
            tmp_mp4.unlink(missing_ok=True)
        _GFLOW_VIDEO_LOCK.release()


# ============================================================================
# 5. Real Audio Waveform Envelope API (`GET /pages/{page}/waveform`, 0 VRAM)
# ============================================================================

_WAVEFORM_CACHE_LOCK = threading.Lock()
_WAVEFORM_CACHE: dict[tuple[str, int, int], tuple[list[float], float]] = {}


def _decode_mp3_pcm_mono_8k(ffmpeg_exe: str, mp3_path: Path) -> np.ndarray | None:
    """Decode an MP3 file into normalized mono float32 PCM (`-1..1` @ 8kHz) via static CPU ffmpeg (0 GPU VRAM)."""
    try:
        proc = subprocess.run(
            [
                ffmpeg_exe,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(mp3_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "8000",
                "-f",
                "s16le",
                "pipe:1",
            ],
            capture_output=True,
            timeout=12.0,
            creationflags=_creation_flags(),
        )
        if proc.returncode != 0 or not proc.stdout or len(proc.stdout) < 32:
            return None
        n_samples = len(proc.stdout) // 2
        pcm = np.frombuffer(proc.stdout[: n_samples * 2], dtype=np.int16).astype(np.float32) / 32768.0
        return pcm
    except Exception as exc:
        LOGGER.debug("waveform ffmpeg decode failed for %s: %s", mp3_path.name, exc)
        return None


def _pcm_to_waveform_peaks(pcm: np.ndarray, bins: int) -> list[float]:
    """Compute normalized `0..1` visual amplitude envelope across `bins` buckets from mono PCM samples."""
    n_bins = max(8, min(64, int(bins or 24)))
    if pcm.size == 0:
        return [0.06] * n_bins
    chunks = np.array_split(pcm, n_bins)
    raw_vals: list[float] = []
    for ch in chunks:
        if ch.size == 0:
            raw_vals.append(0.0)
            continue
        rms = float(np.sqrt(np.mean(ch * ch)))
        peak = float(np.max(np.abs(ch)))
        # Blend RMS (65%) + Peak (35%) for lively voice waveform articulation
        raw_vals.append(0.65 * rms + 0.35 * peak)
    max_v = max(raw_vals) if raw_vals else 0.0
    if max_v <= 1e-5:
        return [0.06] * n_bins
    peaks: list[float] = []
    for v in raw_vals:
        norm = v / max_v
        # Gentle power curve (^0.78) lifts quiet syllables without clipping loud peaks
        shaped = (norm ** 0.78) if norm > 0.0 else 0.0
        peaks.append(round(max(0.0, min(1.0, shaped)), 3))
    return peaks


def _extract_mp3_waveform_cached(ffmpeg_exe: str, mp3_paths: list[Path], bins: int) -> tuple[list[float], float] | None:
    """Decode one or more cached TTS MP3s into normalized `0..1` peaks + total duration (cached by path + mtime_ns)."""
    valid_paths = [p.resolve() for p in mp3_paths if p is not None and p.is_file() and p.stat().st_size > 256]
    if not valid_paths:
        return None

    if len(valid_paths) == 1:
        p0 = valid_paths[0]
        key = (str(p0), int(p0.stat().st_mtime_ns), int(bins))
        with _WAVEFORM_CACHE_LOCK:
            hit = _WAVEFORM_CACHE.get(key)
        if hit is not None:
            return list(hit[0]), float(hit[1])
        pcm = _decode_mp3_pcm_mono_8k(ffmpeg_exe, p0)
        if pcm is None or pcm.size < 16:
            return None
        peaks = _pcm_to_waveform_peaks(pcm, bins)
        dur = round(float(pcm.size) / 8000.0, 3)
        with _WAVEFORM_CACHE_LOCK:
            if len(_WAVEFORM_CACHE) > 512:
                _WAVEFORM_CACHE.clear()
            _WAVEFORM_CACHE[key] = (list(peaks), dur)
        return peaks, dur

    segments: list[np.ndarray] = []
    gap = np.zeros(int(8000 * 0.16), dtype=np.float32)
    for idx, mp in enumerate(valid_paths):
        pcm = _decode_mp3_pcm_mono_8k(ffmpeg_exe, mp)
        if pcm is not None and pcm.size >= 16:
            if segments:
                segments.append(gap)
            segments.append(pcm)
    if not segments:
        return None
    joined = np.concatenate(segments)
    return _pcm_to_waveform_peaks(joined, bins), round(float(joined.size) / 8000.0, 3)


def _synthesize_text_rhythm_peaks(text: str, bins: int) -> list[float]:
    """Deterministic, natural speech-cadence `0..1` waveform fallback when TTS MP3 is not yet cached."""
    n_bins = max(8, min(64, int(bins or 24)))
    clean = str(text or "").strip()
    if not clean:
        return _synthesize_silent_peaks(n_bins)

    seed = int(hashlib.sha256(f"wave|{clean}".encode("utf-8")).hexdigest()[:12], 16)
    rng = random.Random(seed)
    chars = list(clean)
    n_chars = len(chars)
    pause_chars = set("，、。,.…·;:；： ")
    shout_chars = set("！!？?—~～")

    peaks: list[float] = []
    for i in range(n_bins):
        # Map bin index across character sequence
        c_idx = min(n_chars - 1, int((i / float(max(1, n_bins))) * n_chars))
        ch = chars[c_idx]
        t = i / float(max(1, n_bins - 1))
        # Natural phrase envelope (soft attack & release)
        env = math.sin(math.pi * (0.08 + 0.84 * t)) ** 0.55
        if ch in pause_chars:
            val = 0.10 + 0.10 * rng.random()
        elif ch in shout_chars:
            val = 0.78 + 0.22 * rng.random()
        else:
            syllable = 0.42 + 0.42 * (0.5 + 0.5 * math.sin(i * 1.45 + (seed % 7))) + 0.14 * rng.random()
            val = syllable * env
        peaks.append(round(max(0.06, min(1.0, val)), 3))
    # Ensure visual contrast reaches near-top for expressive non-silent dialogue
    mx = max(peaks) if peaks else 1.0
    if 0.0 < mx < 0.82:
        scale = 0.88 / mx
        peaks = [round(max(0.06, min(1.0, p * scale)), 3) for p in peaks]
    return peaks


def _synthesize_silent_peaks(bins: int) -> list[float]:
    n_bins = max(8, min(64, int(bins or 24)))
    return [round(0.06 + 0.04 * math.sin(i * 0.7), 3) for i in range(n_bins)]


def _find_cached_tts_mp3(
    cache_dir: Path,
    text: str,
    voice_spec: dict[str, str],
) -> Path | None:
    """Locate an existing SHA-256 cached TTS `.mp3` for a beat (checking active voice across edge/gemini providers)."""
    clean = str(text or "").strip()
    if not clean or not cache_dir.is_dir():
        return None
    voice = _normalize_live_voice_id(str(voice_spec.get("voice") or ""))
    rate = str(voice_spec.get("rate") or "+0%")
    pitch = str(voice_spec.get("pitch") or "+0Hz")
    for prov in ("edge", "gemini"):
        key = hashlib.sha256(f"{prov}|{voice}|{rate}|{pitch}|{clean}".encode("utf-8")).hexdigest()[:24]
        cand = cache_dir / f"{key}.mp3"
        if cand.is_file() and cand.stat().st_size > 256:
            return cand
    return None


def compute_page_audio_waveform(
    projects_dir: Path,
    project_id: str,
    page_num: int,
    *,
    lang: str | None = None,
    bins: int = 24,
) -> dict[str, Any]:
    """Return normalized `0..1` audio amplitude waveform envelopes per panel (and per beat) for a manga page.

    Uses real decoded amplitude peaks from cached TTS `.mp3` files under `animatic_cache/tts/` via static CPU ffmpeg
    (0 GPU VRAM, mtime-cached), falling back cleanly to a deterministic text-rhythm curve for uncached dialogue lines.
    """
    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest = _read_json(pdir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    pg_no = max(1, int(page_num or 1))
    pg_obj = next((pg for pg in (manifest.get("pages") or []) if int(pg.get("page") or 0) == pg_no), None)
    if pg_obj is None:
        raise FileNotFoundError(f"Page {pg_no} not found in project '{project_id}'")

    wb_meta = load_workbench_meta(pdir)
    active_lang = str(wb_meta.get("active_language") or manifest.get("language") or "zh")
    eff_lang = normalize_lang_code(lang) if lang else (active_lang if active_lang in VOICE_CATALOG_BY_LANG else "zh")
    n_bins = max(8, min(64, int(bins or 24)))

    timeline = build_animatic_timeline(projects_dir, project_id, language=eff_lang, pages=[pg_no])
    beats = list(timeline.get("beats") or [])
    voice_cast = get_animatic_voice_cast(projects_dir, project_id, lang=eff_lang)
    voice_by_speaker = {
        str(s["speaker"]): {
            "voice": str(s["voice"]),
            "rate": str(s.get("rate") or "+0%"),
            "pitch": str(s.get("pitch") or "+0Hz"),
        }
        for s in (voice_cast.get("speakers") or [])
    }
    default_voice_spec = voice_by_speaker.get("旁白") or {
        "voice": VOICE_CATALOG_BY_LANG.get(eff_lang, VOICE_CATALOG_BY_LANG["zh"])[0]["id"],
        "rate": "+0%",
        "pitch": "+0Hz",
    }

    tts_cache_dir = pdir / "animatic_cache" / "tts"
    ffmpeg_exe = find_ffmpeg_exe()

    beats_out: list[dict[str, Any]] = []
    beats_by_panel: dict[str, list[dict[str, Any]]] = {}
    mp3s_by_panel: dict[str, list[Path]] = {}

    for b_idx, beat in enumerate(beats):
        pid = str(beat.get("panel_id") or "")
        cap = str(beat.get("caption_text") or "").strip()
        speaker = str(beat.get("speaker") or "").strip() or ("旁白" if cap else "")
        est_dur = round(max(1.2, float(beat.get("duration_ms") or 2400) / 1000.0), 3)

        vspec = voice_by_speaker.get(speaker, default_voice_spec)
        mp3_p = _find_cached_tts_mp3(tts_cache_dir, cap, vspec) if cap else None

        source = "silent"
        peaks: list[float]
        dur_sec = est_dur
        if mp3_p is not None and ffmpeg_exe:
            extracted = _extract_mp3_waveform_cached(ffmpeg_exe, [mp3_p], n_bins)
            if extracted is not None:
                peaks, real_dur = extracted
                source = "tts_mp3"
                dur_sec = max(0.3, real_dur)
                mp3s_by_panel.setdefault(pid, []).append(mp3_p)
            else:
                peaks = _synthesize_text_rhythm_peaks(cap, n_bins)
                source = "text_rhythm"
        elif cap:
            peaks = _synthesize_text_rhythm_peaks(cap, n_bins)
            source = "text_rhythm"
        else:
            peaks = _synthesize_silent_peaks(n_bins)
            source = "silent"

        b_entry = {
            "beat_index": b_idx,
            "panel_id": pid,
            "speaker": speaker,
            "caption_text": cap,
            "duration_sec": dur_sec,
            "source": source,
            "has_cached_audio": source == "tts_mp3",
            "peaks": peaks,
        }
        beats_out.append(b_entry)
        beats_by_panel.setdefault(pid, []).append(b_entry)

    # Aggregate clean per-panel waveforms in reading order across all panels on the page
    scene = load_page_scene(projects_dir, project_id, pg_no, refresh_panels=False)
    ordered_panels = sorted(scene.get("panels") or [], key=lambda p: int(p.get("index_in_page") or 0))
    panels_out: list[dict[str, Any]] = []
    by_panel: dict[str, dict[str, Any]] = {}
    cached_audio_panels = 0

    for p_idx, sp in enumerate(ordered_panels):
        pid = str(sp.get("id") or f"p{pg_no}_{p_idx + 1}")
        p_beats = beats_by_panel.get(pid) or []
        p_mp3s = mp3s_by_panel.get(pid) or []
        joined_cap = " ".join(b["caption_text"] for b in p_beats if b["caption_text"]).strip()
        first_speaker = next((b["speaker"] for b in p_beats if b["speaker"]), "")
        total_dur = round(sum(float(b["duration_sec"]) for b in p_beats), 3) if p_beats else 2.2

        if p_mp3s and ffmpeg_exe:
            extracted = _extract_mp3_waveform_cached(ffmpeg_exe, p_mp3s, n_bins)
            if extracted is not None:
                p_peaks, real_dur = extracted
                p_source = "tts_mp3"
                total_dur = max(0.3, real_dur)
            else:
                p_peaks = _synthesize_text_rhythm_peaks(joined_cap, n_bins) if joined_cap else _synthesize_silent_peaks(n_bins)
                p_source = "text_rhythm" if joined_cap else "silent"
        elif joined_cap:
            p_peaks = _synthesize_text_rhythm_peaks(joined_cap, n_bins)
            p_source = "text_rhythm"
        else:
            p_peaks = _synthesize_silent_peaks(n_bins)
            p_source = "silent"

        if p_source == "tts_mp3":
            cached_audio_panels += 1

        entry = {
            "panel_id": pid,
            "index": p_idx,
            "speaker": first_speaker,
            "caption_text": joined_cap,
            "duration_sec": total_dur,
            "source": p_source,
            "has_cached_audio": p_source == "tts_mp3",
            "beats_count": len(p_beats),
            "peaks": p_peaks,
        }
        panels_out.append(entry)
        by_panel[pid] = entry

    return {
        "ok": True,
        "project_id": project_id,
        "page": pg_no,
        "language": eff_lang,
        "bins": n_bins,
        "cached_audio_panels": cached_audio_panels,
        "total_panels": len(panels_out),
        "panels": panels_out,
        "by_panel": by_panel,
        "beats": beats_out,
    }
