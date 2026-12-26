"""Zero-VRAM Procedural Comic Sound-Effect Studio (`sfx_studio.py`) for True Dynamic Manga.

Synthesizes 8 crisp, authentic commercial comic SFX cues at 44.1kHz stereo using pure NumPy DSP
(sub-bass drops, resonant swept bandpasses, FM metallic locks, stereo spark transients, taiko blooms)
encoded via bundled static CPU `imageio-ffmpeg` (`libmp3lame`, ~15-35 KB each) into `assets/sfx/`.

ZERO local GPU VRAM, ZERO external copyright/CDN audio dependencies.
"""

from __future__ import annotations

import copy
import math
import re
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from . import WORKSPACE_ROOT
from .animatic_video import _creation_flags, find_ffmpeg_exe
from .lettering_export import _windows_safe_replace

SFX_ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets" / "sfx"
_SFX_BUILD_LOCK = threading.Lock()

COMIC_SFX_PRESETS: list[dict[str, Any]] = [
    {
        "id": "explosion_boom",
        "name": "爆破轰鸣",
        "en_name": "Explosion Boom",
        "duration_sec": 1.60,
        "target_db": -5.0,
        "triggers": r"轰隆|轰——|轰[!！]|爆炸|引爆|BOOM|EXPLOD",
        "description": "低频次声下潜 + 宽频冲击波轰鸣，适配大爆炸与毁灭场面",
    },
    {
        "id": "punch_impact",
        "name": "重拳受击",
        "en_name": "Punch Impact",
        "duration_sec": 0.75,
        "target_db": -4.0,
        "triggers": r"一击|砰|咚|啪嚓|撞击|重拳|BAM|POW|CRACK|SMASH",
        "description": "12ms 清脆打击瞬态 + 重拳低频冲击，适配必杀一击与格斗定格",
    },
    {
        "id": "electric_crackle",
        "name": "电流脉冲",
        "en_name": "Electric Crackle",
        "duration_sec": 1.10,
        "target_db": -9.0,
        "triggers": r"滋啦|滋滋|嗡嗡|嗡——|沙沙|电流|闪电|断讯|BZZT|ZAP",
        "description": "高频电弧噼啪脉冲 + 等离子电流底噪，适配闪电、全息与断讯画面",
    },
    {
        "id": "whoosh_speed",
        "name": "疾风破空",
        "en_name": "Speed Whoosh",
        "duration_sec": 0.65,
        "target_db": -7.0,
        "triggers": r"呼——|唰|咻|疾风|闪现|掠过|WHOOSH|SWOOSH",
        "description": "左右声道多普勒扫频破风声，适配瞬移营救与高速突进",
    },
    {
        "id": "mech_click",
        "name": "机械脆响",
        "en_name": "Mechanical Click",
        "duration_sec": 0.45,
        "target_db": -6.0,
        "triggers": r"咔哒|咔嚓|咔咔|当啷|锁扣|开关|CLANG|CLICK|CLANK",
        "description": "双段金属 FM 清脆咬合声，适配机械义体、工具与门锁特写",
    },
    {
        "id": "rain_patter",
        "name": "细雨微声",
        "en_name": "Rain Patter",
        "duration_sec": 2.40,
        "target_db": -14.0,
        "triggers": r"哗啦|细雨|夜雨|暴雨|滴答|SPLASH|RAIN",
        "description": "柔和立体声雨幕与稀疏水滴环境床，绝不遮蔽角色对白",
    },
    {
        "id": "wind_cliff",
        "name": "暮风低吟",
        "en_name": "Cliff Breeze",
        "duration_sec": 2.20,
        "target_db": -15.0,
        "triggers": r"……嘶|嘶。|晚风|天台|高崖|海风|微风",
        "description": "空旷高处微风吹拂氛围，适配黄昏悬崖与抒情远景",
    },
    {
        "id": "dramatic_hit",
        "name": "宿命定音",
        "en_name": "Dramatic Taiko Hit",
        "duration_sec": 1.20,
        "target_db": -8.0,
        "triggers": r"正义|执行|暴躁|未检出|啪嗒|登场|惊愕",
        "description": "深沉太鼓重音 + 金属余韵，适配主角破格而出与名场面定格",
    },
]

_SFX_PRESET_MAP: dict[str, dict[str, Any]] = {p["id"]: p for p in COMIC_SFX_PRESETS}
_SFX_COMPILED_TRIGGERS: list[tuple[str, re.Pattern[str]]] = [
    (p["id"], re.compile(str(p["triggers"]), re.I)) for p in COMIC_SFX_PRESETS
]


def list_comic_sfx_presets() -> list[dict[str, Any]]:
    """Return metadata for all 8 procedural comic SFX cues with HTTP preview URLs."""
    out: list[dict[str, Any]] = []
    for p in COMIC_SFX_PRESETS:
        item = copy.deepcopy(p)
        item["preview_url"] = f"/api/workbench/sfx/preview/{p['id']}"
        out.append(item)
    return out


def _fft_band_filter(sig: np.ndarray, sr: int, low_hz: float = 20.0, high_hz: float = 16000.0) -> np.ndarray:
    spec = np.fft.rfft(sig)
    freqs = np.fft.rfftfreq(sig.shape[0], d=1.0 / sr)
    lp = 1.0 / np.sqrt(1.0 + (freqs / max(40.0, high_hz)) ** 4)
    hp = 1.0 / np.sqrt(1.0 + (max(1.0, low_hz) / np.maximum(freqs, 1.0)) ** 4)
    hp[0] = 0.0
    return np.fft.irfft(spec * lp * hp, n=sig.shape[0])


def _normalize_stereo_db(buf_l: np.ndarray, buf_r: np.ndarray, target_db: float) -> np.ndarray:
    peak = max(float(np.max(np.abs(buf_l))), float(np.max(np.abs(buf_r))), 1e-6)
    target_lin = min(0.95, 10.0 ** (float(target_db) / 20.0))
    scale = target_lin / peak
    l_out = np.tanh(buf_l * scale * 1.08) / 1.08
    r_out = np.tanh(buf_r * scale * 1.08) / 1.08
    # Short 4ms click-free fade-in / 25ms fade-out
    n = l_out.shape[0]
    fi = min(n // 8, 176)
    fo = min(n // 4, 1100)
    if fi > 1:
        ramp_in = np.linspace(0.0, 1.0, fi)
        l_out[:fi] *= ramp_in
        r_out[:fi] *= ramp_in
    if fo > 1:
        ramp_out = np.linspace(1.0, 0.0, fo)
        l_out[-fo:] *= ramp_out
        r_out[-fo:] *= ramp_out
    stereo = np.stack([l_out, r_out], axis=1)
    return np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)


def synthesize_comic_sfx_pcm_stereo(sfx_id: str, *, sr: int = 44100) -> np.ndarray:
    """Synthesize one of the 8 commercial comic SFX cues in pure NumPy stereo int16 PCM (0 GPU VRAM)."""
    sid = str(sfx_id or "").strip().lower()
    if sid not in _SFX_PRESET_MAP:
        raise ValueError(f"Unknown comic SFX '{sfx_id}'. Valid SFX: {', '.join(_SFX_PRESET_MAP.keys())}")

    spec = _SFX_PRESET_MAP[sid]
    dur = float(spec["duration_sec"])
    n = int(round(sr * dur))
    t = np.arange(n, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(abs(hash(f"mf_sfx_{sid}")) % (2**31))

    if sid == "explosion_boom":
        # Sub sine drop 110->28Hz + LP 420Hz stereo pink roar + crackle debris tail
        f_sub = 28.0 + 82.0 * np.exp(-t * 4.2)
        phase = 2.0 * np.pi * np.cumsum(f_sub) / sr
        sub = np.sin(phase) * np.exp(-t * 2.1) * 0.95
        # Initial punch crack
        crack = _fft_band_filter(rng.standard_normal(n), sr, 600.0, 5200.0) * np.exp(-t * 26.0) * 0.65
        # Stereo low rumble roar
        roar_l = _fft_band_filter(rng.standard_normal(n), sr, 35.0, 420.0) * (1.0 - np.exp(-t * 35.0)) * np.exp(-t * 1.9) * 0.85
        roar_r = _fft_band_filter(rng.standard_normal(n), sr, 35.0, 400.0) * (1.0 - np.exp(-t * 35.0)) * np.exp(-t * 1.85) * 0.85
        # Sparse crackling debris tail
        debris_l = _fft_band_filter(rng.standard_normal(n) * (rng.random(n) > 0.985), sr, 1200.0, 6800.0) * np.exp(-np.maximum(0.0, t - 0.15) * 2.4) * 0.45
        debris_r = _fft_band_filter(rng.standard_normal(n) * (rng.random(n) > 0.985), sr, 1200.0, 6800.0) * np.exp(-np.maximum(0.0, t - 0.15) * 2.4) * 0.45
        buf_l = sub + crack + roar_l + debris_l
        buf_r = sub + crack * 0.95 + roar_r + debris_r

    elif sid == "punch_impact":
        # 12ms 2.2kHz slap transient + 140->36Hz sub thump + short air shockwave tail
        slap = (_fft_band_filter(rng.standard_normal(n), sr, 1400.0, 4200.0) + np.sin(2.0 * np.pi * 2200.0 * t) * 0.35) * np.exp(-t / 0.012) * 0.95
        f_thump = 36.0 + 104.0 * np.exp(-t * 16.0)
        thump = np.sin(2.0 * np.pi * np.cumsum(f_thump) / sr) * np.exp(-t * 6.5) * 1.05
        air_l = _fft_band_filter(rng.standard_normal(n), sr, 180.0, 1200.0) * np.exp(-t * 5.2) * 0.48
        air_r = _fft_band_filter(rng.standard_normal(n), sr, 180.0, 1200.0) * np.exp(-t * 5.0) * 0.48
        buf_l = slap + thump + air_l
        buf_r = slap * 0.96 + thump + air_r

    elif sid == "electric_crackle":
        # HP 1.8-6kHz sparse spark bursts + 60/120Hz plasma hum
        env = np.minimum(1.0, t / 0.03) * np.exp(-t * 1.45)
        hum = (0.55 * np.sin(2.0 * np.pi * 60.0 * t) + 0.35 * np.sin(2.0 * np.pi * 120.0 * t) + 0.18 * np.sin(2.0 * np.pi * 180.0 * t)) * env * 0.32
        sparks_l = np.zeros(n, dtype=np.float64)
        sparks_r = np.zeros(n, dtype=np.float64)
        for burst_t in (0.02, 0.09, 0.18, 0.31, 0.44, 0.58, 0.72, 0.89):
            i0 = int(burst_t * sr)
            blen = min(n - i0, int(0.055 * sr))
            if blen > 16:
                bt = np.arange(blen, dtype=np.float64) / sr
                b_env = np.exp(-bt * 48.0) * (0.6 + 0.4 * np.sin(2.0 * np.pi * 240.0 * bt))
                pan = float(rng.uniform(-0.65, 0.65))
                burst = _fft_band_filter(rng.standard_normal(blen), sr, 1800.0, 6200.0) * b_env
                sparks_l[i0 : i0 + blen] += burst * math.cos((pan + 1.0) * math.pi * 0.25)
                sparks_r[i0 : i0 + blen] += burst * math.sin((pan + 1.0) * math.pi * 0.25)
        buf_l = hum + sparks_l * 0.85
        buf_r = hum + sparks_r * 0.85

    elif sid == "whoosh_speed":
        # Swept bandpass 300->2400->400Hz noise with L->R stereo Doppler pan
        env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 1.4
        # Layer 3 staggered bands weighted across time for smooth Doppler sweep
        n_low = _fft_band_filter(rng.standard_normal(n), sr, 240.0, 750.0)
        n_mid = _fft_band_filter(rng.standard_normal(n), sr, 700.0, 1650.0)
        n_hi = _fft_band_filter(rng.standard_normal(n), sr, 1500.0, 3200.0)
        u = np.clip(t / dur, 0.0, 1.0)
        w_hi = np.exp(-((u - 0.45) / 0.18) ** 2)
        w_mid = np.exp(-((u - 0.50) / 0.32) ** 2)
        w_low = 0.65 * (1.0 - 0.5 * w_hi)
        mono = (n_low * w_low + n_mid * w_mid * 1.15 + n_hi * w_hi * 1.35) * env
        # Smooth L->R pan
        ang = (0.15 + 0.70 * u) * (np.pi * 0.5)
        buf_l = mono * np.cos(ang)
        buf_r = mono * np.sin(ang)

    elif sid == "mech_click":
        # Dual 3.4kHz + 5.8kHz damped metallic FM pings (28ms apart) + crisp lock thud
        buf_l = np.zeros(n, dtype=np.float64)
        buf_r = np.zeros(n, dtype=np.float64)
        for off_s, f_c, f_m, gain, pan in (
            (0.005, 3400.0, 1180.0, 0.85, -0.25),
            (0.033, 5800.0, 1920.0, 0.78, 0.28),
        ):
            i0 = int(off_s * sr)
            mlen = n - i0
            mt = np.arange(mlen, dtype=np.float64) / sr
            mod = 2.6 * np.exp(-mt * 75.0) * np.sin(2.0 * np.pi * f_m * mt)
            ping = np.sin(2.0 * np.pi * f_c * mt + mod) * np.exp(-mt * 38.0)
            thud = np.sin(2.0 * np.pi * 220.0 * mt) * np.exp(-mt * 65.0) * 0.45
            sig = (ping + thud) * gain
            buf_l[i0:] += sig * math.cos((pan + 1.0) * math.pi * 0.25)
            buf_r[i0:] += sig * math.sin((pan + 1.0) * math.pi * 0.25)

    elif sid == "rain_patter":
        # BP 900-5000Hz soft rain sheet + subtle random droplet pings
        env = np.minimum(1.0, t / 0.25) * np.minimum(1.0, np.maximum(0.0, (dur - t) / 0.35))
        sheet_l = _fft_band_filter(rng.standard_normal(n), sr, 900.0, 4800.0) * env * 0.48
        sheet_r = _fft_band_filter(rng.standard_normal(n), sr, 950.0, 5000.0) * env * 0.48
        drops_l = np.zeros(n, dtype=np.float64)
        drops_r = np.zeros(n, dtype=np.float64)
        for _ in range(36):
            i0 = int(rng.uniform(0.08, dur - 0.12) * sr)
            dlen = min(n - i0, int(0.035 * sr))
            dt = np.arange(dlen, dtype=np.float64) / sr
            df = float(rng.uniform(1600.0, 3800.0))
            drop = np.sin(2.0 * np.pi * (df + 320.0 * dt * 18.0) * dt) * np.exp(-dt * 95.0) * float(rng.uniform(0.08, 0.22))
            pan = float(rng.uniform(-0.8, 0.8))
            drops_l[i0 : i0 + dlen] += drop * math.cos((pan + 1.0) * math.pi * 0.25)
            drops_r[i0 : i0 + dlen] += drop * math.sin((pan + 1.0) * math.pi * 0.25)
        buf_l = sheet_l + drops_l
        buf_r = sheet_r + drops_r

    elif sid == "wind_cliff":
        # Slow resonant BP 220-680Hz breeze + airy stereo swell
        swell = (0.45 + 0.55 * np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 1.2)
        lfo = 0.72 + 0.28 * np.sin(2.0 * np.pi * 0.55 * t)
        w_l = _fft_band_filter(rng.standard_normal(n), sr, 210.0, 640.0) * swell * lfo
        w_r = _fft_band_filter(rng.standard_normal(n), sr, 230.0, 700.0) * swell * (0.72 + 0.28 * np.cos(2.0 * np.pi * 0.55 * t))
        air = _fft_band_filter(rng.standard_normal(n), sr, 850.0, 2100.0) * swell * 0.18
        buf_l = w_l + air
        buf_r = w_r + air

    else:  # dramatic_hit
        # Deep taiko 75Hz+150Hz boom + 0.9s shimmering metallic resonance tail
        f_taiko = 68.0 + 36.0 * np.exp(-t * 14.0)
        taiko = (
            np.sin(2.0 * np.pi * np.cumsum(f_taiko) / sr) * 0.90
            + np.sin(2.0 * np.pi * 150.0 * t) * np.exp(-t * 6.0) * 0.40
        ) * np.exp(-t * 2.9)
        shim_l = (
            0.35 * np.sin(2.0 * np.pi * 1046.5 * t)
            + 0.25 * np.sin(2.0 * np.pi * 1568.0 * t)
            + 0.15 * _fft_band_filter(rng.standard_normal(n), sr, 2600.0, 7200.0)
        ) * np.exp(-t * 2.2) * 0.42
        shim_r = (
            0.35 * np.sin(2.0 * np.pi * 1052.0 * t)
            + 0.25 * np.sin(2.0 * np.pi * 1561.0 * t)
            + 0.15 * _fft_band_filter(rng.standard_normal(n), sr, 2600.0, 7200.0)
        ) * np.exp(-t * 2.2) * 0.42
        buf_l = taiko + shim_l
        buf_r = taiko + shim_r

    return _normalize_stereo_db(buf_l, buf_r, float(spec["target_db"]))


def ensure_comic_sfx_mp3(sfx_id: str) -> Path:
    """Return cached `.mp3` path under `assets/sfx/` for one of the 8 procedural comic SFX cues (0 VRAM)."""
    sid = str(sfx_id or "").strip().lower()
    if sid not in _SFX_PRESET_MAP:
        raise ValueError(f"Unknown comic SFX '{sfx_id}'. Valid SFX: {', '.join(_SFX_PRESET_MAP.keys())}")

    target = SFX_ASSETS_DIR / f"{sid}.mp3"
    if target.is_file() and target.stat().st_size > 1024:
        return target

    with _SFX_BUILD_LOCK:
        if target.is_file() and target.stat().st_size > 1024:
            return target
        ffmpeg_exe = find_ffmpeg_exe()
        if not ffmpeg_exe:
            raise RuntimeError("CPU ffmpeg (imageio-ffmpeg) is required to encode comic SFX MP3s.")
        SFX_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
        pcm = synthesize_comic_sfx_pcm_stereo(sid, sr=44100)
        tmp_mp3 = SFX_ASSETS_DIR / f".{sid}_{uuid.uuid4().hex[:6]}.mp3"
        try:
            proc = subprocess.run(
                [
                    ffmpeg_exe,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "s16le",
                    "-ar",
                    "44100",
                    "-ac",
                    "2",
                    "-i",
                    "pipe:0",
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    "128k",
                    str(tmp_mp3),
                ],
                input=pcm.tobytes(),
                capture_output=True,
                timeout=30.0,
                creationflags=_creation_flags(),
            )
            if proc.returncode != 0 or not tmp_mp3.is_file() or tmp_mp3.stat().st_size < 1024:
                err_txt = (proc.stderr or b"").decode("utf-8", errors="replace")[:260]
                raise RuntimeError(f"Failed encoding SFX '{sid}': {err_txt}")
            _windows_safe_replace(tmp_mp3, target)
            return target
        finally:
            if tmp_mp3.exists():
                tmp_mp3.unlink(missing_ok=True)


def match_beat_sfx_cue(
    *,
    sfx_text: str = "",
    caption_text: str = "",
    archetype: str = "static",
    atmosphere_kind: str = "",
    is_first_beat_on_page: bool = False,
) -> str | None:
    """Choose at most ONE crisp comic SFX cue for a beat based on manga SFX bubbles, archetype, and mood.

    Priority:
      1. Explicit `sfx_text` regex match (exact manga onomatopoeia like `轰——！！`, `咔哒`, `呼——！！`, `滋啦`)
      2. Explicit hero archetype hit (`kinetic_impact` -> `punch_impact`/`explosion_boom`; `frame_break_pop` -> `dramatic_hit`)
      3. Subtle ambient bed ONLY on the first beat of a page with `atmosphere_depth` (`rain` -> `rain_patter`, `sunset`/`sakura` -> `wind_cliff`)
    """
    sx = str(sfx_text or "").strip()
    cap = str(caption_text or "").strip()
    arch = str(archetype or "static").strip().lower()
    atm = str(atmosphere_kind or "").strip().lower()

    # 1. Explicit manga SFX bubble text always wins
    if sx:
        for sid, pat in _SFX_COMPILED_TRIGGERS:
            if pat.search(sx):
                return sid

    # 2. Hero archetype punctuation
    if arch == "kinetic_impact":
        if re.search(r"爆|轰|毁|炸|BOOM|EXPLOD", f"{sx} {cap}", re.I):
            return "explosion_boom"
        return "punch_impact"
    if arch == "frame_break_pop":
        if re.search(r"一击|拳|轰|爆", f"{sx} {cap}", re.I):
            return "punch_impact"
        return "dramatic_hit"
    if arch == "energy_pulse_mask" and re.search(r"滋|电|闪|断讯|全息|电流|ZAP|BZZT", f"{sx} {cap}", re.I):
        return "electric_crackle"

    # 3. Caption keyword match only for sharp diegetic triggers
    if cap:
        for sid in ("explosion_boom", "mech_click", "electric_crackle"):
            pat = next(p for k, p in _SFX_COMPILED_TRIGGERS if k == sid)
            if pat.search(cap):
                return sid

    # 4. Subtle ambient bed on first beat of atmospheric pages
    if is_first_beat_on_page and arch == "atmosphere_depth":
        if atm in ("rain", "rain_drift"):
            return "rain_patter"
        if atm in ("sunset", "sunset_shimmer", "sakura", "sakura_snow", "embers"):
            return "wind_cliff"

    return None


def prebake_all_comic_sfx_mp3s() -> list[Path]:
    """Pre-bake all 8 procedural comic SFX `.mp3` files into `MangaFlowStudio/assets/sfx/`."""
    return [ensure_comic_sfx_mp3(p["id"]) for p in COMIC_SFX_PRESETS]
