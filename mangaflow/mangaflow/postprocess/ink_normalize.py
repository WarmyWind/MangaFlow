"""Print-grade monochrome manga ink & paper calibration.

Ensures every separately generated monochrome panel across a multi-page manga shares
identical crisp white paper stock (#FFFFFF), rich publication black ink (#0A0A0A),
zero color cast (eliminating faint sepia/cyan tint), and tack-sharp G-pen line edges
while preserving delicate grayscale halftone screentone midtones.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def detect_color_cast(
    img_or_path: Image.Image | str | Path,
    *,
    chroma_threshold: float = 12.0,
    ratio_threshold: float = 0.012,
    p99_threshold: float = 14.0,
) -> dict[str, float | bool]:
    """Measure RGB color saturation / color cast on an image meant to be monochrome.

    Returns a dictionary containing `has_color_cast`, `colored_pixel_ratio`,
    `p99_chroma`, and `mean_chroma`. Catches yellowed hair, sepia washes, or stray
    colored accents on B&W reference sheets and panels.
    """
    img = Image.open(img_or_path) if isinstance(img_or_path, (str, Path)) else img_or_path
    rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) > 512:
        s = 512.0 / max(w, h)
        rgb = rgb.resize((max(1, int(round(w * s))), max(1, int(round(h * s)))), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32)
    chroma = np.max(arr, axis=2) - np.min(arr, axis=2)
    colored_ratio = float(np.mean(chroma > chroma_threshold))
    p99_chroma = float(np.percentile(chroma, 99.0))
    mean_chroma = float(np.mean(chroma))
    has_cast = (colored_ratio > ratio_threshold) or (p99_chroma > p99_threshold)
    return {
        "has_color_cast": has_cast,
        "colored_pixel_ratio": round(colored_ratio, 5),
        "p99_chroma": round(p99_chroma, 2),
        "mean_chroma": round(mean_chroma, 2),
    }


def trim_baked_panel_borders(img: Image.Image, max_trim_ratio: float = 0.055) -> Image.Image:
    """Automatically trim accidental white margins or thin black comic frames baked inside generated panel art.

    Prevents ugly double-borders when compositing panels into crisp polygon frames.
    """
    def _trim_once(cur: Image.Image) -> Image.Image:
        rgb = cur.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32)
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        h, w = gray.shape
        if h < 120 or w < 120:
            return cur
        max_x = max(4, int(w * max_trim_ratio))
        max_y = max(4, int(h * max_trim_ratio))

        def _is_border_line(line: np.ndarray) -> bool:
            mean_v = float(np.mean(line))
            std_v = float(np.std(line))
            if std_v < 16.0 and (mean_v > 235.0 or mean_v < 30.0):
                return True
            if float(np.mean(line >= 240.0)) > 0.90 or float(np.mean(line <= 30.0)) > 0.90:
                return True
            return False

        top = 0
        while top < max_y and _is_border_line(gray[top, :]):
            top += 1
        bottom = h
        while bottom > h - max_y and _is_border_line(gray[bottom - 1, :]):
            bottom -= 1
        left = 0
        while left < max_x and _is_border_line(gray[:, left]):
            left += 1
        right = w
        while right > w - max_x and _is_border_line(gray[:, right - 1]):
            right -= 1

        if top > 0:
            top = min(max_y, top + 2)
        if bottom < h:
            bottom = max(h - max_y, bottom - 2)
        if left > 0:
            left = min(max_x, left + 2)
        if right < w:
            right = max(w - max_x, right - 2)

        if top > 0 or left > 0 or bottom < h or right < w:
            if right - left >= int(w * 0.85) and bottom - top >= int(h * 0.85):
                return cur.crop((left, top, right, bottom))
        return cur

    # Run 2 passes to cleanly peel nested white-margin + black-frame baked borders
    out = _trim_once(img)
    out = _trim_once(out)
    return out


def normalize_monochrome_image(
    img: Image.Image,
    *,
    black_pct: float = 1.2,
    white_pct: float = 97.2,
    black_floor: float = 10.0,
    white_ceil: float = 255.0,
    sharpen: bool = True,
    print_grain: bool = False,
    grain_strength: float = 3.5,
) -> Image.Image:
    """Calibrate a monochrome manga panel to uniform print paper white and India-ink black.

    Optionally applies subtle traditional print/screentone micro-grain (`print_grain=True`)
    strictly to midtone grays to eliminate plastic digital airbrush gradients while keeping
    pure white paper (#FFFFFF) and India-ink black fills completely crisp.
    """
    gray = img.convert("L")
    arr = np.asarray(gray, dtype=np.float32)

    # Guard against nearly flat solid panels (e.g. pure black silence panel)
    lo = float(np.percentile(arr, black_pct))
    hi = float(np.percentile(arr, white_pct))
    span = hi - lo
    if span >= 35.0:
        # Clamp calibration bounds so we gently anchor true paper/ink without blowing out moody night scenes
        eff_lo = min(lo, 48.0)
        eff_hi = max(hi, 212.0)
        if eff_hi > eff_lo + 20.0:
            scaled = (arr - eff_lo) / (eff_hi - eff_lo)
            scaled = np.clip(scaled, 0.0, 1.0)
            arr = black_floor + scaled * (white_ceil - black_floor)
            # Snap near-white paper speckles cleanly to pure white
            arr = np.where(arr >= 249.0, 255.0, arr)
            # Deepen near-black ink fills cleanly to publication ink
            arr = np.where(arr <= 16.0, 8.0, arr)

    if print_grain and grain_strength > 0.0:
        # Deterministic subtle paper/halftone micro-texture applied strictly to midtones (pure float32, low RAM)
        h, w = arr.shape
        rng = np.random.default_rng((h * 1315423911 + w * 2654435761) & 0xFFFFFFFF)
        noise = rng.standard_normal(size=(h, w), dtype=np.float32)
        noise *= np.float32(grain_strength)
        # Subtle 2x2 print dot modulation blended with micro paper grain without large int32 broadcast matrices
        yy = (np.arange(h, dtype=np.uint8) & 1)[:, None]
        xx = (np.arange(w, dtype=np.uint8) & 1)[None, :]
        dot = ((xx ^ yy).astype(np.float32) * 2.0 - 1.0) * np.float32(grain_strength * 0.45)
        mid_mask = np.clip((arr - 24.0) / 30.0, 0.0, 1.0)
        mid_mask *= np.clip((242.0 - arr) / 28.0, 0.0, 1.0)
        noise += dot
        noise *= mid_mask
        arr += noise
        np.clip(arr, 0.0, 255.0, out=arr)
        arr = np.where(arr >= 249.0, 255.0, arr)
        arr = np.where(arr <= 16.0, 8.0, arr)

    calibrated = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
    if sharpen:
        calibrated = calibrated.filter(ImageFilter.UnsharpMask(radius=0.85, percent=45, threshold=4))
    return calibrated.convert("RGB")
