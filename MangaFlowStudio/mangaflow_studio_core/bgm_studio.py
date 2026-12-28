"""Commercial Procedural Manga BGM Studio + 2100 Studio Telemetry & Auto-Palette Engine.

Zero GPU VRAM, zero external CDN or audio copyright dependencies:
1. Synthesizes 6 royalty-free, musically lush, mathematically seamless-loopable stereo ambient
   BGM tracks at 44.1kHz using pure NumPy harmonic synthesis + circular ping-pong delay reverb,
   encoded once via bundled static CPU `imageio-ffmpeg` into cached `.mp3` files under
   `MangaFlowStudio/assets/bgm/`.
2. Extracts fast mtime-cached 3-stop RGB ambient cinema palettes from any manga page (`page_XX.png`)
   with automatic `living_fx` & `bgm_preset` mood recommendations for the Year-2100 Spatial Canvas.
3. Aggregates instant project-level Studio Telemetry (pages, panels, bubbles, living panels,
   cloud clips, localized tracks, source pages, recommended BGM, and recent export artifacts).
"""

from __future__ import annotations

import colorsys
import copy
import math
import os
import re
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import WORKSPACE_ROOT
from .animatic_video import (
    _creation_flags,
    find_ffmpeg_exe,
    get_animatic_living_panels,
    list_animatic_clips,
)
from .lettering_export import _pick_cjk_font, _windows_safe_replace, atomic_save_image
from .project_service import (
    _file_url_for,
    _read_json,
    _resolve_project_dir,
    get_project_source_pages_info,
    load_workbench_meta,
    resolve_project_asset,
)
from .scene_store import load_page_scene

STUDIO_ROOT = Path(__file__).resolve().parent.parent
BGM_ASSETS_DIR = STUDIO_ROOT / "assets" / "bgm"
BGM_FALLBACK_CACHE_DIR = Path.home() / ".mangaflow" / "bgm_cache"

_BGM_SYNTH_LOCK = threading.Lock()
_PALETTE_CACHE_LOCK = threading.Lock()
_PALETTE_CACHE: dict[tuple[str, int], dict[str, Any]] = {}

# ============================================================================
# 1. Six Commercial Procedural Manga BGM Presets
# ============================================================================

BGM_PRESETS: list[dict[str, Any]] = [
    {
        "id": "sunset_melancholy",
        "name": "暮光钢琴",
        "mood": "治愈抒情",
        "bpm": 76,
        "duration_sec": 16.0,
        "accent": "#f59e0b",
        "description": "温润电钢与大七和弦轻柔流淌，自带剧场版黄昏余晖治愈感",
        "recommended_for": ["治愈日常", "夕阳抒情", "温情科幻", "大结局"],
    },
    {
        "id": "rain_noir",
        "name": "雨夜微光",
        "mood": "忧郁氛围",
        "bpm": 68,
        "duration_sec": 16.0,
        "accent": "#38bdf8",
        "description": "柔和细雨底噪叠加小九和弦暖垫音，烘托雨夜思念与情绪张力",
        "recommended_for": ["雨夜", "伤感", "思念", "都市独白"],
    },
    {
        "id": "cyber_holo",
        "name": "霓虹全息",
        "mood": "未来科幻",
        "bpm": 104,
        "duration_sec": 16.0,
        "accent": "#22d3ee",
        "description": "立体声全息合成琶音与深沉脉动低音，适合赛博都市与科技镜头",
        "recommended_for": ["赛博科幻", "全息科技", "机械实验室", "未来都市"],
    },
    {
        "id": "shonen_impact",
        "name": "燃魂决战",
        "mood": "热血打斗",
        "bpm": 132,
        "duration_sec": 16.0,
        "accent": "#ef4444",
        "description": "疾走驱动低音线搭配史诗五度铜管质感与鼓点，引爆一拳高潮",
        "recommended_for": ["热血战斗", "一拳高潮", "速度线爆发", "英雄登场"],
    },
    {
        "id": "comedy_deadpan",
        "name": "日常吐槽",
        "mood": "轻快喜剧",
        "bpm": 116,
        "duration_sec": 16.0,
        "accent": "#fbbf24",
        "description": "灵动木琴拨弦切分节拍与弹性贝斯，演绎反差萌与轻松吐槽",
        "recommended_for": ["日常喜剧", "反差萌", "轻松对话", "搞笑吐槽"],
    },
    {
        "id": "nostalgia_box",
        "name": "时光八音盒",
        "mood": "温柔回忆",
        "bpm": 84,
        "duration_sec": 16.0,
        "accent": "#f472b6",
        "description": "清澈钢片琴八音盒泛音与温柔华尔兹和声，定格童年与岁月跨越",
        "recommended_for": ["童年回忆", "岁月蒙太奇", "五十年跨越", "温柔治愈"],
    },
]

_BGM_PRESET_MAP: dict[str, dict[str, Any]] = {p["id"]: p for p in BGM_PRESETS}


def list_bgm_presets() -> list[dict[str, Any]]:
    """Return the 6 built-in commercial procedural BGM presets with preview URLs."""
    out: list[dict[str, Any]] = []
    for item in BGM_PRESETS:
        entry = copy.deepcopy(item)
        entry["preview_url"] = f"/api/workbench/bgm/preview/{item['id']}"
        out.append(entry)
    return out


def get_bgm_preset_spec(preset_id: str | None) -> dict[str, Any] | None:
    if not preset_id:
        return None
    spec = _BGM_PRESET_MAP.get(str(preset_id).strip().lower())
    if spec is None:
        return None
    entry = copy.deepcopy(spec)
    entry["preview_url"] = f"/api/workbench/bgm/preview/{spec['id']}"
    return entry


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _add_circular(buf_l: np.ndarray, buf_r: np.ndarray, start_i: int, sig_l: np.ndarray, sig_r: np.ndarray) -> None:
    """Mix a stereo note/event into buffers with circular wrap-around so loops are 100% click-free."""
    n = buf_l.shape[0]
    m = sig_l.shape[0]
    if m <= 0:
        return
    idx = (start_i + np.arange(m, dtype=np.int64)) % n
    np.add.at(buf_l, idx, sig_l)
    np.add.at(buf_r, idx, sig_r)


def _synth_rhodes_note(sr: int, freq: float, dur: float, gain: float, pan: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    n = max(1, int(round(sr * dur)))
    t = np.arange(n, dtype=np.float64) / sr
    atk = 1.0 - np.exp(-t * 95.0)
    dec = np.exp(-t * (1.25 + 0.0012 * freq))
    rel = np.clip((dur - t) / 0.12, 0.0, 1.0)
    env = atk * dec * rel
    # Warm Rhodes/felt piano harmonic blend with subtle L/R detune chorus
    w1_l = np.sin(2.0 * math.pi * (freq - 0.35) * t)
    w1_r = np.sin(2.0 * math.pi * (freq + 0.35) * t)
    h2 = 0.24 * np.sin(2.0 * math.pi * (freq * 2.0) * t) * np.exp(-t * 3.5)
    h3 = 0.06 * np.sin(2.0 * math.pi * (freq * 3.0) * t) * np.exp(-t * 6.5)
    sig_l = (w1_l + h2 + h3) * env * gain * (0.5 - 0.35 * pan) * 1.4
    sig_r = (w1_r + h2 + h3) * env * gain * (0.5 + 0.35 * pan) * 1.4
    return sig_l, sig_r


def _synth_warm_pad(sr: int, freq: float, dur: float, gain: float, pan: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    n = max(1, int(round(sr * dur)))
    t = np.arange(n, dtype=np.float64) / sr
    env = np.sin(math.pi * np.clip(t / max(0.1, dur), 0.0, 1.0)) ** 1.35
    lfo = 1.0 + 0.08 * np.sin(2.0 * math.pi * 0.35 * t)
    s_l = (np.sin(2.0 * math.pi * (freq - 0.45) * t) + 0.28 * np.sin(2.0 * math.pi * (freq * 2.0 - 0.3) * t)) * env * lfo
    s_r = (np.sin(2.0 * math.pi * (freq + 0.45) * t) + 0.28 * np.sin(2.0 * math.pi * (freq * 2.0 + 0.3) * t)) * env * lfo
    return s_l * gain * (0.5 - 0.3 * pan) * 1.4, s_r * gain * (0.5 + 0.3 * pan) * 1.4


def _synth_bell_box_note(sr: int, freq: float, dur: float, gain: float, pan: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    n = max(1, int(round(sr * dur)))
    t = np.arange(n, dtype=np.float64) / sr
    atk = 1.0 - np.exp(-t * 280.0)
    env = atk * np.exp(-t * 1.85) * np.clip((dur - t) / 0.08, 0.0, 1.0)
    sparkle = 0.26 * np.sin(2.0 * math.pi * (freq * 2.0) * t) * np.exp(-t * 3.8) + 0.10 * np.sin(2.0 * math.pi * (freq * 3.01) * t) * np.exp(-t * 6.2)
    base = np.sin(2.0 * math.pi * freq * t) + sparkle
    return base * env * gain * (0.5 - 0.4 * pan) * 1.4, base * env * gain * (0.5 + 0.4 * pan) * 1.4


def _synth_marimba_pluck(sr: int, freq: float, dur: float, gain: float, pan: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    n = max(1, int(round(sr * dur)))
    t = np.arange(n, dtype=np.float64) / sr
    atk = 1.0 - np.exp(-t * 320.0)
    env = atk * np.exp(-t * 7.8) * np.clip((dur - t) / 0.04, 0.0, 1.0)
    wood = np.sin(2.0 * math.pi * freq * t) + 0.28 * np.sin(2.0 * math.pi * (freq * 4.0) * t) * np.exp(-t * 22.0)
    return wood * env * gain * (0.5 - 0.35 * pan) * 1.4, wood * env * gain * (0.5 + 0.35 * pan) * 1.4


def _synth_kick(sr: int, gain: float) -> np.ndarray:
    n = int(round(sr * 0.22))
    t = np.arange(n, dtype=np.float64) / sr
    # Pitch sweeps smoothly from 125 Hz down to 44 Hz
    phase = 2.0 * math.pi * (44.0 * t + (125.0 - 44.0) / 28.0 * (1.0 - np.exp(-28.0 * t)))
    return np.sin(phase) * np.exp(-t * 14.0) * (1.0 - np.exp(-t * 400.0)) * gain


def _apply_circular_stereo_reverb(buf_l: np.ndarray, buf_r: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Add smooth circular ping-pong delay reverb (preserves 100% seamless loop boundary)."""
    out_l = buf_l.copy()
    out_r = buf_r.copy()
    for delay_sec, g_same, g_cross in ((0.24, 0.16, 0.11), (0.49, 0.09, 0.13), (0.77, 0.05, 0.07)):
        shift = int(round(sr * delay_sec))
        out_l += np.roll(buf_l, shift) * g_same + np.roll(buf_r, shift) * g_cross
        out_r += np.roll(buf_r, shift) * g_same + np.roll(buf_l, shift) * g_cross
    return out_l, out_r


def _soft_lowpass_fft(sig: np.ndarray, sr: int, cutoff_hz: float, highpass_hz: float = 28.0) -> np.ndarray:
    spec = np.fft.rfft(sig)
    freqs = np.fft.rfftfreq(sig.shape[0], d=1.0 / sr)
    lp = 1.0 / np.sqrt(1.0 + (freqs / max(100.0, cutoff_hz)) ** 4)
    hp = 1.0 / np.sqrt(1.0 + (max(1.0, highpass_hz) / np.maximum(freqs, 1.0)) ** 4)
    hp[0] = 0.0
    return np.fft.irfft(spec * lp * hp, n=sig.shape[0])


def synthesize_bgm_pcm_stereo(preset_id: str, *, sr: int = 44100) -> np.ndarray:
    """Synthesize a seamless 16-second stereo int16 PCM array for one of the 6 commercial BGM presets."""
    pid = str(preset_id or "").strip().lower()
    if pid not in _BGM_PRESET_MAP:
        raise ValueError(f"Unknown BGM preset '{preset_id}'. Valid presets: {', '.join(_BGM_PRESET_MAP.keys())}")

    dur_sec = float(_BGM_PRESET_MAP[pid]["duration_sec"])
    n_total = int(round(sr * dur_sec))
    buf_l = np.zeros(n_total, dtype=np.float64)
    buf_r = np.zeros(n_total, dtype=np.float64)

    if pid == "sunset_melancholy":
        # Fmaj7 -> G6 -> Em7 -> Am9 (4 bars x 4s = 16s), warm Rhodes chords + tender top melody
        chords = [
            [53, 57, 60, 64, 67],  # Fmaj9
            [55, 59, 62, 64, 67],  # G6
            [52, 55, 59, 62, 67],  # Em7
            [57, 60, 64, 67, 71],  # Am9
        ]
        melody = [
            (0.5, 76, 1.8), (2.25, 74, 1.5), (3.5, 72, 1.2),
            (4.5, 74, 1.8), (6.5, 79, 1.8),
            (8.5, 76, 1.6), (10.25, 74, 1.4), (11.5, 71, 1.4),
            (12.5, 72, 2.2), (14.75, 74, 1.3),
        ]
        for bar_i, chord in enumerate(chords):
            bar_t = bar_i * 4.0
            sl, sr_a = _synth_warm_pad(sr, _midi_to_hz(chord[0] - 12), 4.4, 0.16, pan=0.0)
            _add_circular(buf_l, buf_r, int(bar_t * sr), sl, sr_a)
            for n_i, midi in enumerate(chord):
                pan = -0.35 + 0.18 * n_i
                sl, sr_a = _synth_rhodes_note(sr, _midi_to_hz(midi), 3.6, 0.15, pan=pan)
                _add_circular(buf_l, buf_r, int((bar_t + n_i * 0.085) * sr), sl, sr_a)
        for t_s, midi, d_s in melody:
            sl, sr_a = _synth_rhodes_note(sr, _midi_to_hz(midi), d_s, 0.16, pan=0.22)
            _add_circular(buf_l, buf_r, int(t_s * sr), sl, sr_a)
        buf_l, buf_r = _apply_circular_stereo_reverb(buf_l, buf_r, sr)
        buf_l = _soft_lowpass_fft(buf_l, sr, 4200.0)
        buf_r = _soft_lowpass_fft(buf_r, sr, 4200.0)

    elif pid == "rain_noir":
        # Soft filtered stereo rain bed + slow Dm9 -> Bbmaj7 -> Gm9 -> A7sus4 pads & sparse piano drops
        rng = np.random.default_rng(210002)
        rain_l = _soft_lowpass_fft(rng.standard_normal(n_total), sr, cutoff_hz=2800.0, highpass_hz=320.0) * 0.045
        rain_r = _soft_lowpass_fft(rng.standard_normal(n_total), sr, cutoff_hz=2600.0, highpass_hz=340.0) * 0.045
        buf_l += rain_l
        buf_r += rain_r

        chords = [
            [50, 53, 57, 60, 64],  # Dm9
            [46, 50, 53, 57, 62],  # Bbmaj7
            [43, 46, 50, 53, 57],  # Gm9
            [45, 50, 52, 55, 57],  # A7sus4
        ]
        drops = [(0.8, 74), (2.4, 72), (5.0, 69), (7.2, 65), (9.2, 70), (11.0, 69), (13.4, 67), (14.8, 69)]
        for bar_i, chord in enumerate(chords):
            bar_t = bar_i * 4.0
            for n_i, midi in enumerate(chord):
                pan = -0.4 + 0.2 * n_i
                sl, sr_a = _synth_warm_pad(sr, _midi_to_hz(midi), 4.6, 0.12, pan=pan)
                _add_circular(buf_l, buf_r, int(bar_t * sr), sl, sr_a)
        for idx_d, (t_s, midi) in enumerate(drops):
            sl, sr_a = _synth_rhodes_note(sr, _midi_to_hz(midi), 2.4, 0.14, pan=-0.25 if idx_d % 2 == 0 else 0.25)
            _add_circular(buf_l, buf_r, int(t_s * sr), sl, sr_a)
        buf_l, buf_r = _apply_circular_stereo_reverb(buf_l, buf_r, sr)
        buf_l = _soft_lowpass_fft(buf_l, sr, 3600.0)
        buf_r = _soft_lowpass_fft(buf_r, sr, 3600.0)

    elif pid == "cyber_holo":
        # Shimmering Cm9 -> Abmaj7 -> Fm9 -> G7 stereo synth arpeggio + sub pulse
        prog = [
            (36, [60, 63, 67, 70, 74]),  # Cm9
            (44, [56, 60, 63, 67, 72]),  # Abmaj7
            (41, [53, 56, 60, 63, 67]),  # Fm9
            (43, [55, 59, 62, 65, 67]),  # G7
        ]
        step = 0.25  # 16th/8th feel at 16s
        for bar_i, (bass_m, arp) in enumerate(prog):
            bar_t = bar_i * 4.0
            # Warm airy fifth pad
            for p_m in (bass_m + 12, bass_m + 19, arp[2]):
                sl, sr_a = _synth_warm_pad(sr, _midi_to_hz(p_m), 4.2, 0.11, pan=0.0)
                _add_circular(buf_l, buf_r, int(bar_t * sr), sl, sr_a)
            # Pulsing warm sub-bass on quarter notes
            for q in range(8):
                sl, sr_a = _synth_rhodes_note(sr, _midi_to_hz(bass_m), 0.45, 0.22, pan=0.0)
                _add_circular(buf_l, buf_r, int((bar_t + q * 0.5) * sr), sl, sr_a)
            # Crystalline stereo arpeggio
            for st_i in range(16):
                midi = arp[st_i % len(arp)] + (12 if (st_i // len(arp)) % 2 == 1 else 0)
                pan = -0.45 if st_i % 2 == 0 else 0.45
                sl, sr_a = _synth_bell_box_note(sr, _midi_to_hz(midi), 0.55, 0.13, pan=pan)
                _add_circular(buf_l, buf_r, int((bar_t + st_i * step) * sr), sl, sr_a)
        buf_l, buf_r = _apply_circular_stereo_reverb(buf_l, buf_r, sr)
        buf_l = _soft_lowpass_fft(buf_l, sr, 5800.0)
        buf_r = _soft_lowpass_fft(buf_r, sr, 5800.0)

    elif pid == "shonen_impact":
        # High-energy Em -> C -> G -> D driving bass + epic brassy power-fifths + tight kick/hat groove
        prog = [
            (40, [52, 59, 64, 67]),  # Em
            (36, [48, 55, 60, 64]),  # C
            (43, [55, 62, 67, 71]),  # G
            (38, [50, 57, 62, 66]),  # D
        ]
        kick = _synth_kick(sr, 0.34)
        rng = np.random.default_rng(210004)
        hat_n = int(round(sr * 0.045))
        hat = _soft_lowpass_fft(rng.standard_normal(hat_n), sr, cutoff_hz=7200.0, highpass_hz=3500.0) * np.exp(-np.arange(hat_n) / (sr * 0.012)) * 0.10

        for bar_i, (bass_m, fifths) in enumerate(prog):
            bar_t = bar_i * 4.0
            # Epic heroic brassy fifth pad (warm saw-like odd/even harmonics)
            for idx_f, m_f in enumerate(fifths):
                sl, sr_a = _synth_warm_pad(sr, _midi_to_hz(m_f), 3.9, 0.13, pan=-0.3 + 0.2 * idx_f)
                _add_circular(buf_l, buf_r, int(bar_t * sr), sl, sr_a)
            # Driving 8th-note bass & drum pulse (16 steps per 4s bar)
            for s_i in range(16):
                t_st = bar_t + s_i * 0.25
                idx_st = int(round(t_st * sr))
                bm = bass_m + (12 if s_i % 4 == 3 else 0)
                sl, sr_a = _synth_marimba_pluck(sr, _midi_to_hz(bm), 0.28, 0.24, pan=0.0)
                _add_circular(buf_l, buf_r, idx_st, sl, sr_a)
                if s_i % 4 in (0, 2) or s_i == 14:
                    _add_circular(buf_l, buf_r, idx_st, kick, kick)
                if s_i % 2 == 1:
                    _add_circular(buf_l, buf_r, idx_st, hat * 0.9, hat * 1.1)
            # Heroic lead motif accents
            lead_m = fifths[-1] + 12
            for off_s, d_m in ((0.0, 0), (0.75, -2), (1.5, 0), (2.5, 2), (3.25, 0)):
                sl, sr_a = _synth_rhodes_note(sr, _midi_to_hz(lead_m + d_m), 0.55, 0.15, pan=0.18)
                _add_circular(buf_l, buf_r, int((bar_t + off_s) * sr), sl, sr_a)
        buf_l, buf_r = _apply_circular_stereo_reverb(buf_l, buf_r, sr)
        buf_l = _soft_lowpass_fft(buf_l, sr, 5200.0)
        buf_r = _soft_lowpass_fft(buf_r, sr, 5200.0)

    elif pid == "comedy_deadpan":
        # Bouncy C -> Am -> F -> G7 playful marimba & pizzicato walking bass
        prog = [
            (48, [60, 64, 67, 72]),  # C
            (45, [57, 60, 64, 69]),  # Am
            (41, [53, 57, 60, 65]),  # F
            (43, [55, 59, 62, 65]),  # G7
        ]
        pattern = [(0.0, 0), (0.5, 2), (0.75, 1), (1.25, 3), (1.75, 2), (2.25, 1), (2.75, 2), (3.25, 3), (3.5, 2)]
        for bar_i, (bass_m, chord) in enumerate(prog):
            bar_t = bar_i * 4.0
            for q in range(4):
                b_note = bass_m if q % 2 == 0 else bass_m + 7
                sl, sr_a = _synth_marimba_pluck(sr, _midi_to_hz(b_note), 0.42, 0.24, pan=-0.1)
                _add_circular(buf_l, buf_r, int((bar_t + q * 1.0) * sr), sl, sr_a)
            for p_idx, (off_s, deg) in enumerate(pattern):
                midi = chord[deg] + (12 if p_idx % 3 == 0 else 0)
                pan = -0.35 if p_idx % 2 == 0 else 0.35
                sl, sr_a = _synth_marimba_pluck(sr, _midi_to_hz(midi), 0.36, 0.18, pan=pan)
                _add_circular(buf_l, buf_r, int((bar_t + off_s) * sr), sl, sr_a)
        buf_l, buf_r = _apply_circular_stereo_reverb(buf_l, buf_r, sr)
        buf_l = _soft_lowpass_fft(buf_l, sr, 5400.0)
        buf_r = _soft_lowpass_fft(buf_r, sr, 5400.0)

    else:  # nostalgia_box
        # Delicate music-box celesta waltz/arpeggio over Gmaj7 -> Em7 -> Cmaj7 -> D6
        chords = [
            [55, 59, 62, 66, 71, 74],  # Gmaj7
            [52, 55, 59, 62, 67, 71],  # Em7
            [48, 52, 55, 59, 64, 67],  # Cmaj7
            [50, 54, 57, 59, 66, 69],  # D6
        ]
        for bar_i, chord in enumerate(chords):
            bar_t = bar_i * 4.0
            sl, sr_a = _synth_warm_pad(sr, _midi_to_hz(chord[0]), 4.3, 0.10, pan=0.0)
            _add_circular(buf_l, buf_r, int(bar_t * sr), sl, sr_a)
            for s_i in range(8):
                midi = chord[s_i % len(chord)] + 12
                pan = -0.35 + (s_i % 4) * 0.22
                sl, sr_a = _synth_bell_box_note(sr, _midi_to_hz(midi), 2.1, 0.16, pan=pan)
                _add_circular(buf_l, buf_r, int((bar_t + s_i * 0.5) * sr), sl, sr_a)
        buf_l, buf_r = _apply_circular_stereo_reverb(buf_l, buf_r, sr)
        buf_l = _soft_lowpass_fft(buf_l, sr, 6200.0)
        buf_r = _soft_lowpass_fft(buf_r, sr, 6200.0)

    # Smooth peak normalization (`0.78` peak, gentle soft clip guard) -> interleaved int16 stereo
    stereo = np.stack([buf_l, buf_r], axis=-1)
    peak = float(np.max(np.abs(stereo))) if stereo.size else 1.0
    if peak > 1e-6:
        stereo = stereo * (0.78 / peak)
    stereo = np.tanh(stereo * 1.08) * 0.92
    return np.clip(stereo * 32767.0, -32767.0, 32767.0).astype(np.int16)


def _resolve_bgm_storage_dir() -> Path:
    for cand in (BGM_ASSETS_DIR, BGM_FALLBACK_CACHE_DIR):
        try:
            cand.mkdir(parents=True, exist_ok=True)
            test_f = cand / f".w_{os.getpid()}"
            test_f.write_bytes(b"ok")
            test_f.unlink(missing_ok=True)
            return cand
        except Exception:
            continue
    BGM_FALLBACK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return BGM_FALLBACK_CACHE_DIR


def ensure_bgm_preset_mp3(preset_id: str, *, force_rebuild: bool = False) -> Path:
    """Return the cached `.mp3` path for a built-in BGM preset, synthesizing on demand via pure NumPy + CPU ffmpeg."""
    pid = str(preset_id or "").strip().lower()
    if pid not in _BGM_PRESET_MAP:
        raise ValueError(f"Unknown BGM preset '{preset_id}'. Valid presets: {', '.join(_BGM_PRESET_MAP.keys())}")

    # Check pre-baked read-only assets dir first before touching cache
    prebuilt = BGM_ASSETS_DIR / f"{pid}.mp3"
    if not force_rebuild and prebuilt.is_file() and prebuilt.stat().st_size > 4096:
        return prebuilt

    with _BGM_SYNTH_LOCK:
        if not force_rebuild and prebuilt.is_file() and prebuilt.stat().st_size > 4096:
            return prebuilt
        target_dir = _resolve_bgm_storage_dir()
        dest_mp3 = target_dir / f"{pid}.mp3"
        if not force_rebuild and dest_mp3.is_file() and dest_mp3.stat().st_size > 4096:
            return dest_mp3

        ffmpeg_exe = find_ffmpeg_exe()
        if not ffmpeg_exe:
            raise RuntimeError("CPU ffmpeg (imageio-ffmpeg) is required to encode BGM presets.")

        pcm_i16 = synthesize_bgm_pcm_stereo(pid, sr=44100)
        tmp_mp3 = target_dir / f".{pid}_{uuid.uuid4().hex[:6]}.mp3"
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
                input=pcm_i16.tobytes(),
                capture_output=True,
                timeout=30.0,
                creationflags=_creation_flags(),
            )
            if proc.returncode != 0 or not tmp_mp3.is_file() or tmp_mp3.stat().st_size < 2048:
                err = (proc.stderr or b"").decode("utf-8", errors="replace")[:240]
                raise RuntimeError(f"Failed encoding BGM preset '{pid}': {err}")
            _windows_safe_replace(tmp_mp3, dest_mp3)
            return dest_mp3
        finally:
            if tmp_mp3.exists():
                tmp_mp3.unlink(missing_ok=True)


def ensure_all_bgm_presets_cached() -> list[Path]:
    """Pre-bake all 6 built-in commercial BGM `.mp3` tracks into `assets/bgm/`."""
    return [ensure_bgm_preset_mp3(p["id"]) for p in BGM_PRESETS]


# ============================================================================
# 2. 2100 Auto-Palette Extractor (`GET /projects/{id}/pages/{page}/palette`)
# ============================================================================

def _recommend_bgm_from_text(text: str, warmth: str = "neutral") -> str:
    ctx = str(text or "").lower()
    if re.search(r"一拳|战斗|打斗|爆|怪人|疫苗人|英雄|热血|冲击|fight|battle|punch|hero|shonen|impact", ctx, re.I):
        return "shonen_impact"
    if re.search(r"吐槽|喜剧|搞笑|日常|爆笑|deadpan|comedy|funny", ctx, re.I):
        return "comedy_deadpan"
    if re.search(r"赛博|霓虹|全息|机甲|科幻|实验室|cyber|neon|holo|scifi|sci-fi", ctx, re.I):
        return "cyber_holo"
    if re.search(r"雨夜|暴雨|阴雨|孤独|失落|rain|noir|storm|sorrow", ctx, re.I):
        return "rain_noir"
    if re.search(r"回忆|童年|五十年|往事|时光|flashback|memory|nostalgia|time_bridge", ctx, re.I):
        return "nostalgia_box"
    if warmth == "cool":
        return "cyber_holo"
    return "sunset_melancholy"


def _extract_3stop_palette_from_image(img_path: Path) -> dict[str, Any]:
    """Extract 3 visually distinct cinema RGB stops + warmth/FX/BGM hints from an image (<25ms)."""
    with Image.open(img_path) as raw:
        small = raw.convert("RGB").resize((48, 48), Image.Resampling.BILINEAR)
        px = small.load()

    # Quantize pixels into 12 hue buckets + warm/cool accumulators, ignoring pure white paper & black gutters
    buckets: dict[int, list[tuple[int, int, int, float]]] = {}
    warm_sum = 0.0
    lum_sum = 0.0
    cnt = 0
    for yy in range(48):
        for xx in range(48):
            r, g, b = px[xx, yy]
            h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
            if (v > 0.94 and s < 0.08) or v < 0.08:
                continue
            weight = 0.35 + s * 1.4 + (0.45 if 0.25 <= v <= 0.85 else 0.1)
            b_idx = int(h * 12) % 12 if s >= 0.12 else 12  # 12 = neutral/muted slate
            buckets.setdefault(b_idx, []).append((r, g, b, weight))
            warm_sum += (r - b) / 255.0
            lum_sum += v
            cnt += 1

    def _bucket_avg(items: list[tuple[int, int, int, float]]) -> tuple[float, list[int]]:
        tw = sum(w for _r, _g, _b, w in items) or 1.0
        rr = int(round(sum(r * w for r, _g, _b, w in items) / tw))
        gg = int(round(sum(g * w for _r, g, _b, w in items) / tw))
        bb = int(round(sum(b * w for _r, _g, b, w in items) / tw))
        # Clamp vibrancy softly so ambient cinema backdrop glows luxuriously without neon harshness
        hh, ss, vv = colorsys.rgb_to_hsv(rr / 255.0, gg / 255.0, bb / 255.0)
        ss = min(0.78, max(0.24, ss))
        vv = min(0.84, max(0.30, vv))
        cr, cg, cb = colorsys.hsv_to_rgb(hh, ss, vv)
        return tw, [int(round(cr * 255)), int(round(cg * 255)), int(round(cb * 255))]

    ranked = sorted((_bucket_avg(v) for v in buckets.values() if v), key=lambda x: -x[0])
    stops: list[list[int]] = []
    for _w, rgb in ranked:
        if all(sum(abs(a - b) for a, b in zip(rgb, ex)) >= 85 for ex in stops):
            stops.append(rgb)
        if len(stops) == 3:
            break
    defaults = [[226, 134, 72], [99, 102, 241], [56, 189, 248]]
    while len(stops) < 3:
        stops.append(defaults[len(stops)])

    avg_warm = warm_sum / max(1, cnt)
    avg_lum = lum_sum / max(1, cnt)
    warmth = "warm" if avg_warm >= 0.06 else ("cool" if avg_warm <= -0.05 else "neutral")

    if avg_lum < 0.36 and warmth == "cool":
        sug_fx, sug_bgm = "rain_drift", "rain_noir"
    elif warmth == "cool":
        sug_fx, sug_bgm = "neon_flicker", "cyber_holo"
    elif warmth == "warm" and avg_lum >= 0.50:
        sug_fx, sug_bgm = "sunset_shimmer", "sunset_melancholy"
    else:
        sug_fx, sug_bgm = "breathe", "nostalgia_box"

    hex_stops = [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in stops]
    return {
        "stops_rgb": stops,
        "primary_rgb": stops[0],
        "secondary_rgb": stops[1],
        "tertiary_rgb": stops[2],
        "hex_stops": hex_stops,
        "css_vars": {
            "--ambient-c1": f"{stops[0][0]}, {stops[0][1]}, {stops[0][2]}",
            "--ambient-c2": f"{stops[1][0]}, {stops[1][1]}, {stops[1][2]}",
            "--ambient-c3": f"{stops[2][0]}, {stops[2][1]}, {stops[2][2]}",
        },
        "warmth": warmth,
        "avg_luminance": round(avg_lum, 3),
        "suggested_living_fx": sug_fx,
        "suggested_bgm_preset": sug_bgm,
    }


def compute_page_ambient_palette(projects_dir: Path, project_id: str, page_num: int) -> dict[str, Any]:
    """Return fast mtime-cached 3-stop ambient RGB palette + suggested living_fx & bgm_preset for a manga page."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest = _read_json(pdir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    pg_no = max(1, int(page_num or 1))
    pg_obj = next((pg for pg in (manifest.get("pages") or []) if int(pg.get("page") or 0) == pg_no), None)
    if pg_obj is None:
        raise FileNotFoundError(f"Page {pg_no} not found in project '{project_id}'")

    # Prefer composed page_XX.png; fall back to first rendered panel on that page
    target_img = resolve_project_asset(pdir, pg_obj.get("composed_image_path"), [pdir / "pages" / f"page_{pg_no:02d}.png"])
    if target_img is None or not target_img.is_file():
        for pnl in pg_obj.get("panels") or []:
            cand = resolve_project_asset(pdir, pnl.get("image_path"), [pdir / "panels" / f"{pnl.get('id')}.png"])
            if cand is not None and cand.is_file():
                target_img = cand
                break

    if target_img is None or not target_img.is_file():
        stops = [[99, 102, 241], [245, 158, 11], [56, 189, 248]]
        return {
            "ok": True,
            "project_id": project_id,
            "page": pg_no,
            "source": "default_fallback",
            "stops_rgb": stops,
            "primary_rgb": stops[0],
            "secondary_rgb": stops[1],
            "tertiary_rgb": stops[2],
            "hex_stops": [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in stops],
            "css_vars": {
                "--ambient-c1": "99, 102, 241",
                "--ambient-c2": "245, 158, 11",
                "--ambient-c3": "56, 189, 248",
            },
            "warmth": "neutral",
            "avg_luminance": 0.5,
            "suggested_living_fx": "breathe",
            "suggested_bgm_preset": _recommend_bgm_from_text(str(pg_obj.get("summary") or manifest.get("title") or "")),
        }

    mtime_ns = target_img.stat().st_mtime_ns
    cache_key = (str(target_img.resolve()), mtime_ns)
    with _PALETTE_CACHE_LOCK:
        cached = _PALETTE_CACHE.get(cache_key)
    if cached is not None:
        return {**copy.deepcopy(cached), "project_id": project_id, "page": pg_no}

    pal = _extract_3stop_palette_from_image(target_img)
    pg_mood = str(pg_obj.get("page_mood") or "present").lower()
    if pg_mood in ("flashback", "time_bridge"):
        pal["suggested_living_fx"] = "sakura_snow"
        pal["suggested_bgm_preset"] = "nostalgia_box"
    else:
        ctx_txt = f"{pg_obj.get('summary') or ''} {' '.join(str(p.get('beat_summary') or '') for p in (pg_obj.get('panels') or []))}"
        if ctx_txt.strip():
            pal["suggested_bgm_preset"] = _recommend_bgm_from_text(ctx_txt, warmth=pal["warmth"])

    payload = {
        "ok": True,
        "project_id": project_id,
        "page": pg_no,
        "source": target_img.name,
        **pal,
    }
    with _PALETTE_CACHE_LOCK:
        if len(_PALETTE_CACHE) > 256:
            _PALETTE_CACHE.clear()
        _PALETTE_CACHE[cache_key] = copy.deepcopy(payload)
    return payload


# ============================================================================
# 3. 2100 Project Studio Telemetry (`GET /projects/{id}/telemetry`)
# ============================================================================

def compute_project_studio_telemetry(projects_dir: Path, project_id: str) -> dict[str, Any]:
    """Aggregate instant project-level 2100 telemetry, recommended BGM, living panel counts, and recent exports."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest = _read_json(pdir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    wb_meta = load_workbench_meta(pdir)
    pages = sorted(manifest.get("pages") or [], key=lambda x: int(x.get("page") or 0))
    total_pages = len(pages)
    total_panels = 0
    rendered_panels = 0
    total_bubbles = 0

    for pg in pages:
        pg_num = int(pg.get("page") or 1)
        pnls = pg.get("panels") or []
        total_panels += len(pnls)
        for pnl in pnls:
            pid = str(pnl.get("id") or "")
            if resolve_project_asset(pdir, pnl.get("image_path"), [pdir / "panels" / f"{pid}.png"]) is not None:
                rendered_panels += 1
        sc = load_page_scene(projects_dir, project_id, pg_num, refresh_panels=False)
        total_bubbles += len(sc.get("bubbles") or [])

    living_info = get_animatic_living_panels(projects_dir, project_id)
    clips_info = list_animatic_clips(projects_dir, project_id)
    src_info = get_project_source_pages_info(projects_dir, project_id)

    active_lang = str(wb_meta.get("active_language") or manifest.get("language") or "zh")
    avail_langs = wb_meta.get("available_languages") if isinstance(wb_meta.get("available_languages"), list) else ["zh"]
    localized_langs = [c for c in ("zh", "en", "ja", "ko") if c in set(avail_langs) | {"zh", active_lang}]

    # Scan recent export artifacts under `pages/`, `export/`, and project root
    recent_exports: list[dict[str, Any]] = []
    scan_dirs = [pdir / "pages", pdir / "export", pdir]
    seen_paths: set[Path] = set()
    ext_kind_map = {
        ".mp4": "mp4",
        ".srt": "srt",
        ".pdf": "pdf",
        ".cbz": "cbz",
        ".html": "animatic_html",
    }
    for sdir in scan_dirs:
        if not sdir.is_dir():
            continue
        for f in sdir.iterdir():
            if not f.is_file() or f.name.startswith("."):
                continue
            ext = f.suffix.lower()
            kind = ext_kind_map.get(ext)
            if kind is None and ext == ".png" and "webtoon" in f.name.lower():
                kind = "webtoon_png"
            elif kind is None and ext == ".png" and "share_poster" in f.name.lower():
                kind = "share_poster"
            elif kind is None and ext == ".zip" and "collector_bundle" in f.name.lower():
                kind = "collector_bundle"
            if kind is None:
                continue
            rp = f.resolve()
            if rp in seen_paths:
                continue
            seen_paths.add(rp)
            st = f.stat()
            recent_exports.append(
                {
                    "kind": kind,
                    "filename": f.name,
                    "url": f"{_file_url_for(pdir, f)}?t={int(st.st_mtime * 1000)}",
                    "size_bytes": int(st.st_size),
                    "mtime": float(st.st_mtime),
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
                }
            )
    recent_exports.sort(key=lambda x: -float(x["mtime"]))
    for ex in recent_exports:
        ex.pop("mtime", None)

    ctx_for_bgm = f"{manifest.get('title') or ''} {manifest.get('source_story') or ''}"[:1500]
    rec_bgm_id = _recommend_bgm_from_text(ctx_for_bgm)
    rec_bgm_spec = _BGM_PRESET_MAP.get(rec_bgm_id, BGM_PRESETS[0])

    return {
        "ok": True,
        "project_id": project_id,
        "title": str(manifest.get("title") or project_id),
        "total_pages": total_pages,
        "total_panels": total_panels,
        "rendered_panels": rendered_panels,
        "total_bubbles": total_bubbles,
        "living_panels_count": int(living_info.get("configured_living_count") or 0),
        "auto_hero_panels_count": len(living_info.get("auto_hero_panels") or []),
        "gflow_clips_count": int(clips_info.get("count") or 0),
        "localized_languages": localized_langs,
        "active_language": active_lang,
        "has_source_pages": bool(src_info.get("has_source_pages")),
        "source_pages_count": int(src_info.get("source_pages_count") or 0),
        "recommended_bgm_preset": rec_bgm_id,
        "recommended_bgm_name": str(rec_bgm_spec["name"]),
        "estimated_mp4_render_sec": int(living_info.get("estimated_render_sec") or 12),
        "recent_exports": recent_exports[:12],
    }


# ============================================================================
# 4. 2100 Commercial Share Poster Exporter (`1200x1600` PNG, 0 GPU VRAM)
# ============================================================================

def _wrap_poster_text_px(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: Any,
    max_width: int,
    max_lines: int = 2,
) -> list[str]:
    """Wrap CJK/Latin poster titles strictly by measured pixel width without ugly mid-word splits."""
    clean = " ".join(str(text or "").strip().split())
    if not clean:
        return []
    if draw.textbbox((0, 0), clean, font=font)[2] <= max_width:
        return [clean]

    lines: list[str] = []
    cur = ""
    for ch in clean:
        cand = cur + ch
        if draw.textbbox((0, 0), cand, font=font)[2] <= max_width or not cur:
            cur = cand
        else:
            lines.append(cur.strip())
            cur = ch.lstrip()
            if len(lines) >= max_lines - 1:
                break
    if cur:
        rem = cur
        if len(lines) == max_lines - 1:
            consumed = sum(len(ln) for ln in lines)
            tail = clean[consumed:].strip()
            if draw.textbbox((0, 0), tail, font=font)[2] <= max_width:
                lines.append(tail)
            else:
                trimmed = tail
                while trimmed and draw.textbbox((0, 0), trimmed + "…", font=font)[2] > max_width:
                    trimmed = trimmed[:-1]
                lines.append((trimmed + "…") if trimmed else "…")
        else:
            lines.append(rem.strip())
    return lines[:max_lines]


def _make_radial_glow_layer(
    size: tuple[int, int],
    center: tuple[float, float],
    radius: float,
    rgb: tuple[int, int, int],
    peak_alpha: int,
) -> Image.Image:
    """Fast vectorized radial aurora glow layer for 2100 Share Posters (0 GPU VRAM)."""
    w, h = size
    sw, sh = max(32, w // 4), max(32, h // 4)
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    cx, cy = center[0] / 4.0, center[1] / 4.0
    rr = max(16.0, radius / 4.0)
    dist2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (rr * rr)
    falloff = np.exp(-dist2 * 2.2)
    arr = np.zeros((sh, sw, 4), dtype=np.uint8)
    arr[:, :, 0] = int(rgb[0])
    arr[:, :, 1] = int(rgb[1])
    arr[:, :, 2] = int(rgb[2])
    arr[:, :, 3] = np.clip(falloff * float(peak_alpha), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGBA").resize((w, h), Image.Resampling.BICUBIC)


def export_project_share_poster(
    projects_dir: Path,
    project_id: str,
    *,
    page: int = 1,
    theme: str = "obsidian",
    title_override: str = "",
    tagline: str = "",
) -> dict[str, Any]:
    """Render a crisp `1200x1600` (3:4) 2100 Commercial Share Poster PNG for Xiaohongshu / Bilibili / X (0 GPU VRAM).

    Composites a blurred adaptive ambient backdrop, luminous dual-accent aurora orbs, framed hero cover with
    multi-pass drop shadow & specular glass edge, bold bundled CJK typography, page/living-panel/BGM badges,
    and subtle `MangaFlowStudio 2100` luxury footer.
    """
    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest = _read_json(pdir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    eff_theme = "porcelain" if str(theme or "obsidian").strip().lower() == "porcelain" else "obsidian"
    pages_meta = sorted(manifest.get("pages") or [], key=lambda x: int(x.get("page") or 0))
    if not pages_meta:
        raise ValueError("项目尚无已规划分镜页，无法生成分享海报。")

    req_page = max(1, int(page or 1))
    pg_obj = next((pg for pg in pages_meta if int(pg.get("page") or 0) == req_page), pages_meta[0])
    eff_page = int(pg_obj.get("page") or 1)

    cover_path = resolve_project_asset(pdir, pg_obj.get("composed_image_path"), [pdir / "pages" / f"page_{eff_page:02d}.png"])
    if cover_path is None or not cover_path.is_file():
        for pg in pages_meta:
            pn = int(pg.get("page") or 1)
            cand = resolve_project_asset(pdir, pg.get("composed_image_path"), [pdir / "pages" / f"page_{pn:02d}.png"])
            if cand is not None and cand.is_file():
                cover_path = cand
                eff_page = pn
                break
    if cover_path is None or not cover_path.is_file():
        for pnl in pg_obj.get("panels") or []:
            cand = resolve_project_asset(pdir, pnl.get("image_path"), [pdir / "panels" / f"{pnl.get('id')}.png"])
            if cand is not None and cand.is_file():
                cover_path = cand
                break

    palette = compute_page_ambient_palette(projects_dir, project_id, eff_page)
    telemetry = compute_project_studio_telemetry(projects_dir, project_id)
    stops = palette.get("stops_rgb") or [[99, 102, 241], [245, 158, 11], [56, 189, 248]]
    c1 = (int(stops[0][0]), int(stops[0][1]), int(stops[0][2]))
    c2 = (int(stops[1][0]), int(stops[1][1]), int(stops[1][2]))

    W, H = 1200, 1600
    is_dark = eff_theme == "obsidian"

    if cover_path is not None and cover_path.is_file():
        with Image.open(cover_path) as im_raw:
            hero_rgb = im_raw.convert("RGB").copy()
    else:
        hero_rgb = Image.new("RGB", (760, 1074), c1)

    # 1. Adaptive blurred ambient backdrop + smooth obsidian/porcelain tint
    hw, hh = hero_rgb.size
    cover_ratio = max(W / float(max(1, hw)), H / float(max(1, hh)))
    bg_w, bg_h = max(W, int(round(hw * cover_ratio))), max(H, int(round(hh * cover_ratio)))
    bg_scaled = hero_rgb.resize((bg_w, bg_h), Image.Resampling.BILINEAR)
    bx0, by0 = (bg_w - W) // 2, (bg_h - H) // 2
    bg_crop = bg_scaled.crop((bx0, by0, bx0 + W, by0 + H)).filter(ImageFilter.GaussianBlur(radius=48))

    base_tint_rgb = (8, 10, 18) if is_dark else (244, 246, 250)
    bg_blend = Image.blend(bg_crop, Image.new("RGB", (W, H), base_tint_rgb), 0.72 if is_dark else 0.80)
    poster = bg_blend.convert("RGBA")

    poster.alpha_composite(_make_radial_glow_layer((W, H), (240.0, 260.0), 620.0, c1, 78 if is_dark else 42))
    poster.alpha_composite(_make_radial_glow_layer((W, H), (980.0, 1180.0), 680.0, c2, 68 if is_dark else 38))

    scrim_h = 520
    scrim_arr = np.zeros((scrim_h, 1, 4), dtype=np.uint8)
    grad = np.linspace(0.0, 1.0, scrim_h, dtype=np.float32) ** 1.35
    scrim_rgb = (6, 8, 14) if is_dark else (244, 246, 250)
    scrim_arr[:, 0, 0] = scrim_rgb[0]
    scrim_arr[:, 0, 1] = scrim_rgb[1]
    scrim_arr[:, 0, 2] = scrim_rgb[2]
    scrim_arr[:, 0, 3] = np.clip(grad * (210 if is_dark else 225), 0, 255).astype(np.uint8)
    scrim_img = Image.fromarray(scrim_arr, mode="RGBA").resize((W, scrim_h), Image.Resampling.BILINEAR)
    poster.alpha_composite(scrim_img, (0, H - scrim_h))

    draw = ImageDraw.Draw(poster)

    # 2. Top subtle 2100 header pills (`y = 46..86`)
    pill_font_sm = _pick_cjk_font(20, bold=True, serif=False, font_family="noto_sans_sc", kind="speech")
    has_src = bool(telemetry.get("has_source_pages"))
    is_redraw = has_src or str(manifest.get("mode") or "").strip().lower() == "manga2manga"
    left_tag = "MANGAFLOWSTUDIO · 2100"
    right_tag = "商业重绘 · 全彩精制" if is_redraw else "商业漫画 · 原创连载"
    pill_fill = (18, 22, 36, 175) if is_dark else (255, 255, 255, 200)
    pill_stroke = (255, 255, 255, 48) if is_dark else (15, 23, 42, 32)
    pill_txt_col = (226, 232, 240, 255) if is_dark else (30, 41, 59, 255)

    for align_right, label in ((False, left_tag), (True, right_tag)):
        bb = draw.textbbox((0, 0), label, font=pill_font_sm)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        pw, ph = tw + 34, 40
        px = (W - 64 - pw) if align_right else 64
        py = 46
        draw.rounded_rectangle([px, py, px + pw, py + ph], radius=20, fill=pill_fill, outline=pill_stroke, width=1)
        draw.text((px + (pw - tw) / 2.0 - bb[0], py + (ph - th) / 2.0 - bb[1]), label, font=pill_font_sm, fill=pill_txt_col)

    # 3. Framed Hero Cover Showcase (`y = 114..1136`, centered)
    max_fw, max_fh = 780, 1000
    f_scale = min(max_fw / float(max(1, hw)), max_fh / float(max(1, hh)))
    fw = max(240, int(round(hw * f_scale)))
    fh = max(240, int(round(hh * f_scale)))
    fx = (W - fw) // 2
    fy = 116 + (max_fh - fh) // 2
    corner_r = 24

    sh_pad = 72
    sh_layer = Image.new("RGBA", (fw + sh_pad * 2, fh + sh_pad * 2), (0, 0, 0, 0))
    sh_draw = ImageDraw.Draw(sh_layer)
    sh_col = (2, 4, 10, 185) if is_dark else (15, 23, 42, 72)
    sh_draw.rounded_rectangle([sh_pad, sh_pad + 18, sh_pad + fw, sh_pad + fh + 18], radius=corner_r, fill=sh_col)
    sh_layer = sh_layer.filter(ImageFilter.GaussianBlur(radius=30))
    poster.alpha_composite(sh_layer, (fx - sh_pad, fy - sh_pad))

    fitted_hero = hero_rgb.resize((fw, fh), Image.Resampling.LANCZOS).convert("RGBA")
    mask = Image.new("L", (fw, fh), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, fw, fh], radius=corner_r, fill=255)
    rounded_hero = Image.new("RGBA", (fw, fh), (0, 0, 0, 0))
    rounded_hero.paste(fitted_hero, (0, 0), mask)
    poster.alpha_composite(rounded_hero, (fx, fy))

    rim_col = (255, 255, 255, 85) if is_dark else (15, 23, 42, 40)
    draw.rounded_rectangle([fx, fy, fx + fw, fy + fh], radius=corner_r, outline=rim_col, width=2)
    draw.line([(fx + 14, fy + corner_r), (fx + 14, fy + fh - corner_r)], fill=(255, 255, 255, 42), width=2)

    living_cnt = int(telemetry.get("living_panels_count") or 0)
    if living_cnt > 0:
        # Pure CJK/ASCII label + crisp vector-drawn 4-point sparkle star (zero Unicode tofu-box risk in any TTF!)
        lv_label = f"{living_cnt} 动态分格"
        lv_font = _pick_cjk_font(21, bold=True, serif=False, font_family="noto_sans_sc", kind="speech")
        lbb = draw.textbbox((0, 0), lv_label, font=lv_font)
        star_w = 24
        lw, lh = (lbb[2] - lbb[0]) + star_w + 32, 42
        lx, ly = fx + fw - lw - 18, fy + 18
        draw.rounded_rectangle([lx, ly, lx + lw, ly + lh], radius=21, fill=(245, 158, 11, 232), outline=(254, 243, 199, 200), width=1)
        # Draw crisp 4-point diamond star sparkle on left inside pill
        scx, scy = lx + 22.0, ly + lh / 2.0
        r_out, r_in = 8.5, 2.8
        star_pts = [
            (scx, scy - r_out),
            (scx + r_in, scy - r_in),
            (scx + r_out, scy),
            (scx + r_in, scy + r_in),
            (scx, scy + r_out),
            (scx - r_in, scy + r_in),
            (scx - r_out, scy),
            (scx - r_in, scy - r_in),
        ]
        draw.polygon(star_pts, fill=(15, 23, 42, 255))
        draw.text(
            (lx + 16 + star_w - lbb[0], ly + (lh - (lbb[3] - lbb[1])) / 2.0 - lbb[1]),
            lv_label,
            font=lv_font,
            fill=(15, 23, 42, 255),
        )

    # 4. Crisp 2100 Typography Block (`y = 1170..1555`)
    display_title = str(title_override or manifest.get("title") or project_id).strip()
    title_col = (248, 250, 252, 255) if is_dark else (15, 23, 42, 255)
    sub_col = (148, 163, 184, 255) if is_dark else (71, 85, 105, 255)

    title_lines: list[str] = []
    chosen_tfont = None
    chosen_tfs = 56
    for tfs in (58, 52, 46, 40):
        tf = _pick_cjk_font(tfs, bold=True, serif=False, font_family="smiley_sans", kind="sfx")
        wrapped = _wrap_poster_text_px(draw, display_title, tf, 1040, max_lines=2)
        chosen_tfont = tf
        chosen_tfs = tfs
        title_lines = wrapped
        if len(wrapped) == 1 or tfs <= 46:
            break

    cur_y = 1170
    line_step = int(round(chosen_tfs * 1.22))
    for ln in title_lines:
        bb = draw.textbbox((0, 0), ln, font=chosen_tfont)
        tw = bb[2] - bb[0]
        draw.text(((W - tw) / 2.0 - bb[0], cur_y - bb[1]), ln, font=chosen_tfont, fill=title_col)
        cur_y += line_step

    style_obj = manifest.get("style") or {}
    style_preset = str(style_obj.get("preset") or "").lower()
    color_mode = str(style_obj.get("color_mode") or "").lower()
    pacing_mode = str((manifest.get("metadata") or {}).get("pacing_mode") or "").lower()
    rec_bgm_id = str(telemetry.get("recommended_bgm_preset") or "")
    has_living = living_cnt > 0
    suffix = " · 动态漫画版" if has_living else " · 商业精绘连载"
    if is_redraw:
        auto_tagline = "原作全彩精绘重制 · 商业漫画"
    elif color_mode == "monochrome" or "ink" in style_preset or "seinen" in style_preset or "shonen" in style_preset:
        auto_tagline = f"商业黑白网点精绘{suffix}"
    elif "webtoon" in style_preset or "manhua" in style_preset:
        auto_tagline = f"全彩商业条漫{suffix}"
    elif "wuxia" in style_preset or "guofeng" in style_preset or "chinese" in style_preset:
        auto_tagline = f"东方国风全彩漫画{suffix}"
    elif "watercolor" in style_preset or "shojo" in style_preset or pacing_mode == "lyrical":
        auto_tagline = f"全彩手绘治愈漫画{suffix}"
    elif rec_bgm_id in ("cyber_holo", "rain_noir") or "cyber" in style_preset or "scifi" in style_preset:
        auto_tagline = f"科幻全彩商业漫画{suffix}"
    elif rec_bgm_id == "shonen_impact" and pacing_mode == "action":
        auto_tagline = f"热血全彩商业漫画{suffix}"
    else:
        auto_tagline = f"全彩商业精绘漫画{suffix}"
    eff_tagline = str(tagline or "").strip() or auto_tagline
    tag_font = _pick_cjk_font(26, bold=False, serif=True, font_family="lxgw_wenkai", kind="narration")
    tag_lines = _wrap_poster_text_px(draw, eff_tagline, tag_font, 1020, max_lines=1)
    if tag_lines:
        cur_y += 10
        tbb = draw.textbbox((0, 0), tag_lines[0], font=tag_font)
        draw.text(((W - (tbb[2] - tbb[0])) / 2.0 - tbb[0], cur_y - tbb[1]), tag_lines[0], font=tag_font, fill=sub_col)
        cur_y += 42

    # 5. Frosted Telemetry Pills Strip
    total_pages = int(telemetry.get("total_pages") or len(pages_meta))
    total_panels = int(telemetry.get("total_panels") or 0)
    bgm_name = str(telemetry.get("recommended_bgm_name") or "暮光钢琴")
    langs = list(telemetry.get("localized_languages") or ["zh"])

    chips = [f"{total_pages} 页 · {total_panels} 分格"]
    if has_living:
        chips.append(f"动态分格 × {living_cnt}")
        chips.append(f"配乐 · {bgm_name}")
    else:
        style_badge = "黑白精绘" if color_mode == "monochrome" else ("原作重绘" if is_redraw else "全彩精绘")
        chips.append(style_badge)
    if len(langs) > 1:
        chips.append(f"{len(langs)} 语全球版")

    chip_font = _pick_cjk_font(21, bold=True, serif=False, font_family="noto_sans_sc", kind="speech")
    chip_metrics = []
    gap_x = 16
    total_chip_w = 0
    for ch_txt in chips:
        cbb = draw.textbbox((0, 0), ch_txt, font=chip_font)
        cw_c = (cbb[2] - cbb[0]) + 36
        chip_metrics.append((ch_txt, cbb, cw_c))
        total_chip_w += cw_c
    total_chip_w += gap_x * max(0, len(chip_metrics) - 1)

    cx = (W - total_chip_w) / 2.0
    cy = max(cur_y + 18, 1396)
    chip_h = 44
    for ch_txt, cbb, cw_c in chip_metrics:
        draw.rounded_rectangle([cx, cy, cx + cw_c, cy + chip_h], radius=22, fill=pill_fill, outline=pill_stroke, width=1)
        draw.text(
            (cx + (cw_c - (cbb[2] - cbb[0])) / 2.0 - cbb[0], cy + (chip_h - (cbb[3] - cbb[1])) / 2.0 - cbb[1]),
            ch_txt,
            font=chip_font,
            fill=pill_txt_col,
        )
        cx += cw_c + gap_x

    # 6. Subtle Accent Hairline & Luxury Footer (`y = 1488..1555`)
    bar_y = 1488
    bar_w = 420
    bx_start = (W - bar_w) // 2
    for i_x in range(bar_w):
        t_mix = i_x / float(max(1, bar_w - 1))
        r_m = int(round(c1[0] * (1.0 - t_mix) + c2[0] * t_mix))
        g_m = int(round(c1[1] * (1.0 - t_mix) + c2[1] * t_mix))
        b_m = int(round(c1[2] * (1.0 - t_mix) + c2[2] * t_mix))
        a_m = int(round(math.sin(math.pi * t_mix) * (180 if is_dark else 140)))
        draw.line([(bx_start + i_x, bar_y), (bx_start + i_x, bar_y + 2)], fill=(r_m, g_m, b_m, a_m))

    foot_txt = "MANGAFLOWSTUDIO 2100 · SPATIAL AI MANGA WORKSTATION"
    foot_font = _pick_cjk_font(18, bold=True, serif=False, font_family="noto_sans_sc", kind="speech")
    fbb = draw.textbbox((0, 0), foot_txt, font=foot_font)
    foot_col = (148, 163, 184, 195) if is_dark else (100, 116, 139, 210)
    draw.text(((W - (fbb[2] - fbb[0])) / 2.0 - fbb[0], 1514 - fbb[1]), foot_txt, font=foot_font, fill=foot_col)

    export_dir = pdir / "export"
    export_dir.mkdir(parents=True, exist_ok=True)
    poster_name = f"{project_id}_share_poster_{eff_theme}.png"
    poster_path = export_dir / poster_name
    atomic_save_image(poster.convert("RGB"), poster_path, fmt="PNG")

    st = poster_path.stat()
    ts_ms = int(st.st_mtime * 1000)
    return {
        "ok": True,
        "project_id": project_id,
        "title": display_title,
        "theme": eff_theme,
        "page": eff_page,
        "width": W,
        "height": H,
        "filename": poster_name,
        "poster_path": str(poster_path),
        "download_url": f"/api/workbench/projects/{project_id}/export/file?name={poster_name}&t={ts_ms}",
        "file_url": f"{_file_url_for(pdir, poster_path)}?t={ts_ms}",
        "size_bytes": int(st.st_size),
        "palette": palette,
        "tagline": eff_tagline,
        "edition_badge": right_tag,
        "zero_vram": True,
    }
