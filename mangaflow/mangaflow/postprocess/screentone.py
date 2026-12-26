"""Morphological Black-Hat + (4,2) 26.6° Integer-Lattice Halftone Screentone Engine.

Faithful NumPy implementation of the verified `s10/s11` algorithm documented in
`manga-editor-desu/llm_doc/tone-conversion.md`:
- Separates ink lines from flat tonal surfaces via morphological closing black-hat (`closing(g) - g`),
  which returns mathematically 0.0 on monotonic color edges (eliminating halo outlines around hair highlights!).
- Preserves white lines inside solid black areas via opening white-hat (`g - opening(g)`).
- Fixed black point (0.10) + bright-mode white point (`mode - margin * span`) prevents shadow crushing.
- Smooths tonal face with `tone_r = 2` (eliminating dark leakage onto adjacent skin).
- Renders dots via a precomputed `(4, 2)` integer-lattice supercell LUT (pitch 4.472px, 26.6°, 10x10 minimal tile)
  with 7th-order linearized density threshold polynomial and anti-alias paper-white guard.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image


SCREENTONE_PRESETS: dict[str, dict[str, float]] = {
    "light": {"black": 0.08, "white_margin": 0.18, "gamma": 1.15, "line_lo": 0.06, "line_hi": 0.22},
    "medium": {"black": 0.10, "white_margin": 0.15, "gamma": 1.00, "line_lo": 0.055, "line_hi": 0.19},
    "dark": {"black": 0.12, "white_margin": 0.11, "gamma": 0.88, "line_lo": 0.048, "line_hi": 0.16},
    "rough": {"black": 0.10, "white_margin": 0.16, "gamma": 1.05, "line_lo": 0.042, "line_hi": 0.14},
}


def _sliding_extreme_1d(arr: np.ndarray, radius: int, *, is_max: bool, axis: int) -> np.ndarray:
    """Fast vectorized 1D sliding max/min filter for small morphological radii."""
    if radius <= 0:
        return arr.copy()
    pad_spec = [(radius, radius), (0, 0)] if axis == 0 else [(0, 0), (radius, radius)]
    padded = np.pad(arr, pad_spec, mode="edge")
    op = np.maximum if is_max else np.minimum
    n = arr.shape[axis]
    out = padded[:n, :].copy() if axis == 0 else padded[:, :n].copy()
    for offset in range(1, 2 * radius + 1):
        sl = padded[offset : offset + n, :] if axis == 0 else padded[:, offset : offset + n]
        out = op(out, sl)
    return out


def _morph_dilate(g: np.ndarray, r: int) -> np.ndarray:
    tmp = _sliding_extreme_1d(g, r, is_max=True, axis=1)
    return _sliding_extreme_1d(tmp, r, is_max=True, axis=0)


def _morph_erode(g: np.ndarray, r: int) -> np.ndarray:
    tmp = _sliding_extreme_1d(g, r, is_max=False, axis=1)
    return _sliding_extreme_1d(tmp, r, is_max=False, axis=0)


def _box_blur(g: np.ndarray, r: int) -> np.ndarray:
    """Separable exact box blur via integral sums."""
    if r <= 0:
        return g.copy()
    k = 2 * r + 1
    # Horizontal
    pad_h = np.pad(g, ((0, 0), (r, r)), mode="edge")
    cs_h = np.cumsum(np.pad(pad_h, ((0, 0), (1, 0)), mode="constant"), axis=1)
    h_blur = (cs_h[:, k:] - cs_h[:, :-k]) / float(k)
    # Vertical
    pad_v = np.pad(h_blur, ((r, r), (0, 0)), mode="edge")
    cs_v = np.cumsum(np.pad(pad_v, ((1, 0), (0, 0)), mode="constant"), axis=0)
    return (cs_v[k:, :] - cs_v[:-k, :]) / float(k)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@lru_cache(maxsize=8)
def _build_supercell_lut(a: int = 4, b: int = 2, ss: int = 2, aa: float = 0.65) -> np.ndarray:
    """Precompute 2D LUT of shape (256, T, T) for integer lattice (a, b) with 7th-order linearized density."""
    g_cd = math.gcd(a, b)
    tile = (a * a + b * b) // g_cd  # For (4,2): (16+4)/2 = 10 -> 10x10 minimal tile!
    denom = float(a * a + b * b)

    # Evaluate cosine dot field at subpixel positions
    sub_offsets = (np.arange(ss, dtype=np.float64) + 0.5) / ss
    yy, xx = np.meshgrid(np.arange(tile, dtype=np.float64), np.arange(tile, dtype=np.float64), indexing="ij")

    fields = []
    grad_mags = []
    for dy in sub_offsets:
        for dx in sub_offsets:
            px = xx + dx
            py = yy + dy
            u = 2.0 * math.pi * (a * px + b * py) / denom
            v = 2.0 * math.pi * (-b * px + a * py) / denom
            # Classic circular dot field in [-1, 1]
            f = 0.5 * (np.cos(u) + np.cos(v))
            # Local gradient magnitude for accurate AA guard
            du_dx = 2.0 * math.pi * a / denom
            du_dy = 2.0 * math.pi * b / denom
            dv_dx = -2.0 * math.pi * b / denom
            dv_dy = 2.0 * math.pi * a / denom
            df_dx = -0.5 * (np.sin(u) * du_dx + np.sin(v) * dv_dx)
            df_dy = -0.5 * (np.sin(u) * du_dy + np.sin(v) * dv_dy)
            gmag = np.sqrt(df_dx * df_dx + df_dy * df_dy) + 1e-6
            fields.append(f)
            grad_mags.append(gmag)

    # Paper-white guard: ensures cov==0 yields strictly 1.0 everywhere even with AA band
    max_f_plus_aa = max(float(np.max(f + 0.5 * aa * gm)) for f, gm in zip(fields, grad_mags))
    guard = max(1.02, max_f_plus_aa)

    lut = np.empty((256, tile, tile), dtype=np.float32)
    for level in range(256):
        tone = level / 255.0  # 1.0 = white paper, 0.0 = solid black
        cov = 1.0 - tone      # ink coverage in [0, 1]
        if cov <= 0.002:
            lut[level] = 1.0
            continue
        if cov >= 0.998:
            lut[level] = 0.0
            continue
        # 7th-order odd polynomial linearization (from tone-conversion.md 2-3)
        x = 1.0 - 2.0 * cov
        x2 = x * x
        thr = x * (0.507524 + x2 * (1.061313 + x2 * (-1.026793 + x2 * 0.464224)))
        thr *= guard
        acc = np.zeros((tile, tile), dtype=np.float64)
        for f, gm in zip(fields, grad_mags):
            half_w = np.maximum(0.5 * aa * gm, 1e-4)
            # f > thr -> ink dot (0.0), f < thr -> white paper (1.0)
            dot_white = np.clip((thr - f) / (2.0 * half_w) + 0.5, 0.0, 1.0)
            acc += dot_white
        lut[level] = (acc / len(fields)).astype(np.float32)
    return lut


def convert_to_screentone(
    img: Image.Image,
    *,
    preset: str = "medium",
    close_radius: int = 3,
    tone_blur_radius: int = 2,
) -> Image.Image:
    """Convert any RGB/RGBA illustration into clean Japanese manga ink + (4,2) 26.6° halftone screentone."""
    params = SCREENTONE_PRESETS.get(preset, SCREENTONE_PRESETS["medium"])
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    # BT.601 luminance
    g = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    # 1) Morphological closing (removes dark ink lines to estimate underlying surface luminance)
    closed = _morph_erode(_morph_dilate(g, close_radius), close_radius)
    # Black-hat line detection (strictly 0 on monotonic shading steps!)
    black_hat = np.maximum(0.0, closed - g)
    line = _smoothstep(params["line_lo"], params["line_hi"], black_hat)

    # White-hat white-line protection inside dark areas
    opened = _morph_dilate(_morph_erode(g, 2), 2)
    white_hat = np.maximum(0.0, g - opened)
    dark_region = (_box_blur(g, 4) < 0.35).astype(np.float32)
    wline = _smoothstep(0.10, 0.24, white_hat) * dark_region

    # 2) Auto white point (bright-half mode - margin * span) + fixed black point
    black_pt = params["black"]
    bright_lo = black_pt + 0.5 * (1.0 - black_pt)
    bright_vals = closed[closed >= bright_lo]
    if bright_vals.size > 64:
        hist, edges = np.histogram(bright_vals, bins=64, range=(bright_lo, 1.0))
        peak_idx = int(np.argmax(hist))
        mode_val = 0.5 * (edges[peak_idx] + edges[peak_idx + 1])
    else:
        mode_val = 0.96
    span = max(0.15, mode_val - black_pt)
    white_pt = max(black_pt + 0.20, min(0.99, mode_val - params["white_margin"] * span))

    # 3) Tonal surface smoothing (tone_r = 2 prevents dark bleeding onto bright skin)
    face = _box_blur(closed, tone_blur_radius)
    tone = np.clip((face - black_pt) / max(white_pt - black_pt, 1e-4), 0.0, 1.0)
    if abs(params["gamma"] - 1.0) > 1e-3:
        tone = np.power(tone, params["gamma"])

    # 4) Integer-lattice (4,2) 26.6° supercell LUT lookup
    lut = _build_supercell_lut(a=4, b=2, ss=2, aa=0.65)
    tile = lut.shape[1]
    h, w = tone.shape
    lvl = np.clip(np.rint(tone * 255.0), 0, 255).astype(np.int32)
    ty = np.arange(h) % tile
    tx = np.arange(w) % tile
    dots = lut[lvl, ty[:, None], tx[None, :]]

    # 5) Alpha composition (preserves thin anti-aliased lines + white creases in solid black)
    out = dots * (1.0 - line)
    out = out + (1.0 - out) * wline
    out_u8 = np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(out_u8, mode="L").convert("RGB")


def convert_file_to_screentone(src_path: str | Path, dst_path: str | Path, preset: str = "medium") -> str:
    img = Image.open(src_path)
    toned = convert_to_screentone(img, preset=preset)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    toned.save(dst)
    return str(dst)
