"""Universal single-panel generation, regeneration, localized edit, and masked partial redraw engine.

Supports both image generation backends seamlessly:
1. ComfyUI (Anima UNET / MOSS-Image / Flux + LoraLoaderModelOnly OR SDXL Checkpoint + LoraLoader + SetLatentNoiseMask Inpaint + live WS progress)
2. External API (Google Nano Banana Interactions/GenerateContent/Vertex AI OR OpenAI-compatible Images API)
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import logging
import math
import os
import random
import re
import shutil
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable

import aiohttp
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from .lettering_export import render_scene_page_image
from .project_service import (
    DEFAULT_ANIMA_MODEL,
    DEFAULT_BG_DEDETAIL_SETTINGS,
    DEFAULT_MOSS_MODEL,
    LEGACY_AGY_PROVIDERS,
    _file_url_for,
    _read_json,
    _resolve_project_dir,
    _write_json,
    atomic_save_image,
    atomic_write_bytes,
    get_panel_generation_params,
    load_workbench_meta,
    resolve_project_asset,
    save_workbench_panel_params,
)

LOGGER = logging.getLogger("mangaflow_studio.panel_ops")

DEFAULT_BG_DEDETAIL_PROMPT = (
    "Minimalist hand-painted Japanese anime and manga background illustration, soft painterly brushwork, "
    "broad atmospheric color blocks, simplified clean architectural silhouettes, gentle muted lighting and depth haze, "
    "flat cel-shaded watercolor wash aesthetic, low visual clutter, subtle paper texture, "
    "NO hyper-detailed micro-textures, NO cluttered props, NO photorealistic CGI noise, NO glossy AI artifacts, "
    "NO text, NO speech bubbles, NO watermarks."
)
DEFAULT_BG_DEDETAIL_NEGATIVE = (
    "hyper-detailed background, cluttered micro-details, busy textures, photorealistic, 3d render, CGI, "
    "plastic gloss, over-sharpened, chaotic lines, text, watermark, speech bubble, extra person, duplicate character"
)

BG_DEDETAIL_PARAM_KEYS: tuple[str, ...] = tuple(DEFAULT_BG_DEDETAIL_SETTINGS.keys())

ProgressCallback = Callable[[dict[str, Any]], Awaitable[None]]


class ComfyConnectionError(RuntimeError):
    """Raised when the local/remote ComfyUI server is unreachable or refuses connection."""


def _decode_data_url(data_url: str) -> bytes:
    if "," in data_url:
        return base64.b64decode(data_url.split(",", 1)[1])
    return base64.b64decode(data_url)


def _pil_to_data_url(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    if fmt.upper() == "JPEG" and img.mode == "RGBA":
        img = img.convert("RGB")
    img.save(buf, format=fmt.upper())
    mime = "image/jpeg" if fmt.upper() == "JPEG" else f"image/{fmt.lower()}"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def composite_masked_inpaint(
    original_img: Image.Image,
    generated_img: Image.Image,
    mask_img: Image.Image,
    feather_radius: int = 8,
) -> Image.Image:
    """Blend `generated_img` ONLY over white pixels of `mask_img` with smooth feathered edges."""
    orig = original_img.convert("RGB")
    gen = generated_img.convert("RGB")
    if gen.size != orig.size:
        gen = gen.resize(orig.size, Image.Resampling.LANCZOS)
    mask = mask_img.convert("L")
    if mask.size != orig.size:
        mask = mask.resize(orig.size, Image.Resampling.NEAREST)
    if feather_radius > 0:
        # Feather inward. Gaussian tails must never expand a user's selection.
        mask = ImageChops.darker(mask, mask.filter(ImageFilter.GaussianBlur(radius=feather_radius)))
    return Image.composite(gen, orig, mask)


def _inpaint_metrics(original: Image.Image, result: Image.Image, mask: Image.Image) -> dict[str, float | int]:
    """Measure the actual RGB difference on every protected pixel, including mask holes."""
    diff = ImageChops.difference(original, result)
    selected = mask.point(lambda v: 255 if v else 0)
    diff.paste((0, 0, 0), mask=selected)
    return {
        "outside_mask_max_diff": max(hi for _, hi in diff.getextrema()),
        "masked_area_ratio": selected.histogram()[255] / (mask.width * mask.height),
    }


def crop_for_masked_inpaint(
    orig_img: Image.Image,
    mask_img: Image.Image,
    padding: int = 64,
) -> tuple[Image.Image, Image.Image, tuple[int, int, int, int]]:
    """Compute tight bounding box around mask > 24 expanded by `padding` px (min 128x128 clamped to bounds)."""
    orig = orig_img.convert("RGB")
    mask = mask_img.convert("L")
    if mask.size != orig.size:
        mask = mask.resize(orig.size, Image.Resampling.NEAREST)
    w, h = orig.size
    bin_mask = mask.point(lambda p: 255 if p > 24 else 0)
    bbox = bin_mask.getbbox()
    if bbox is None:
        return orig, mask, (0, 0, w, h)

    pad = max(0, min(512, int(padding)))
    x0 = max(0, bbox[0] - pad)
    y0 = max(0, bbox[1] - pad)
    x1 = min(w, bbox[2] + pad)
    y1 = min(h, bbox[3] + pad)

    min_w = min(128, w)
    min_h = min(128, h)
    if (x1 - x0) < min_w:
        cx = (x0 + x1) // 2
        x0 = max(0, cx - min_w // 2)
        x1 = min(w, x0 + min_w)
        x0 = max(0, x1 - min_w)
    if (y1 - y0) < min_h:
        cy = (y0 + y1) // 2
        y0 = max(0, cy - min_h // 2)
        y1 = min(h, y0 + min_h)
        y0 = max(0, y1 - min_h)

    box = (int(x0), int(y0), int(x1), int(y1))
    return orig.crop(box), mask.crop(box), box


def _archive_aux_asset(project_dir: Path, bucket: str, existing_path: Path | None) -> Path | None:
    """Archive an existing character/location/page PNG into `history/<bucket>/vNNN.png` before overwriting."""
    if existing_path is None or not existing_path.is_file():
        return None
    safe_bucket = re.sub(r"[^0-9A-Za-z_-]+", "_", bucket).strip("_") or "asset"
    hdir = project_dir / "history" / safe_bucket
    hdir.mkdir(parents=True, exist_ok=True)
    existing = sorted(hdir.glob("v*.png"))
    next_n = len(existing) + 1
    dst = hdir / f"v{next_n:03d}.png"
    shutil.copy2(existing_path, dst)
    return dst


def pick_moss_panel_size(
    rect_w: float,
    rect_h: float,
    *,
    target_pixels: int = 1060000,
    min_dim: int = 704,
    avoid_tall_portrait: bool = True,
) -> tuple[int, int]:
    """Compute a 16px-aligned MOSS-Image `(width, height)` matching the panel rect's exact aspect ratio.

    - Prevents severe cover-crop loss and vertical proportion squishing on wide impact panels
      (e.g. `1152x564` -> `1472x720` instead of overly cramped `1536x640`).
    - When `avoid_tall_portrait=True` (default), moderately vertical manga slots (`0.64 <= ar <= 1.12`,
      e.g. `421x564`) snap to canonical `1024x1024` (`1:1`) for clean center cover-cropping, avoiding
      MOSS's tall-portrait (`896x1184`) semi-realistic illustration/photo bias so 2D anime linework
      and facial stylization stay 100% consistent across the page!
    """
    rw = max(1.0, float(rect_w))
    rh = max(1.0, float(rect_h))
    # Cap ultra-wide panel AR at 2.20 (with min height >= 704) so panoramic panels
    # never render as cramped 4-koma-prone strips (e.g. 1536x640 -> 1552x704).
    ar = max(0.45, min(2.20, rw / rh))
    if avoid_tall_portrait and 0.64 <= ar <= 1.12:
        return 1024, 1024
    raw_h = math.sqrt(float(target_pixels) / ar)
    raw_w = raw_h * ar
    if raw_h < min_dim and ar > 1.0:
        scale = min_dim / max(1.0, raw_h)
        raw_h *= scale
        raw_w *= scale
    elif raw_w < min_dim and ar < 1.0:
        scale = min_dim / max(1.0, raw_w)
        raw_w *= scale
        raw_h *= scale
    # Keep within safe 24GB VRAM bounds (<= 1664 on long side)
    if max(raw_w, raw_h) > 1664.0:
        s_cap = 1664.0 / max(raw_w, raw_h)
        raw_w *= s_cap
        raw_h *= s_cap
    w = max(512, int(round(raw_w / 16.0) * 16))
    h = max(512, int(round(raw_h / 16.0) * 16))
    return w, h


def _prepare_moss_charref_bytes(ref_path: str, *, panel_role: str = "", crop_single: bool = True) -> bytes:
    """Prepare an optimal single-view CharRef image for MOSS-Image Qwen3.5-9B (384x384 VLM).

    - Single-portrait images (e.g. `ref_<cid>_portrait.png` or square/vertical bust sheets) are uploaded untouched.
    - Wide 3-view full-body turnarounds (`[front | side | back]`) are cropped cleanly to the front view;
      for `closeup`/`insert` we focus on the upper 52% head-and-shoulders bust, and for `medium`/`impact`
      we focus on the upper 68% waist-up torso so Qwen3.5-9B gets ~2x sharper eyes, nose, hair & watercolor
      shading instead of a blurry 37px full-body face!
    """
    p = Path(ref_path)
    raw_bytes = p.read_bytes()
    if not crop_single:
        return raw_bytes
    try:
        from mangaflow.providers.comfyui import ComfyUIProvider
    except Exception:
        return raw_bytes

    role_low = str(panel_role or "").strip().lower()
    with Image.open(p) as raw_im:
        orig_w, orig_h = raw_im.size
    # Already a dedicated portrait or single-view image -> keep untouched!
    if orig_w < 768 or (orig_w / max(1, orig_h)) < 1.28:
        return raw_bytes

    # Let ComfyUIProvider isolate the single front/3-4 turnaround view first (avoiding neighboring views!)
    base_crop_bytes = ComfyUIProvider._extract_single_view_from_sheet(ref_path, panel_role="full")
    if base_crop_bytes is None:
        return raw_bytes

    if role_low not in ("closeup", "insert", "medium", "impact"):
        return base_crop_bytes

    with Image.open(io.BytesIO(base_crop_bytes)) as view_im:
        vim = view_im.convert("RGB")
        vw, vh = vim.size
        # Crop full-body standing turnaround to head-and-upper-chest (62% on closeup — avoids hyper-tight
        # digital-portrait semi-realism bias!) or knee-up three-quarter (72% on medium/impact)
        keep_frac = 0.62 if role_low in ("closeup", "insert") else 0.72
        crop_h = max(256, int(round(vh * keep_frac)))
        bust = vim.crop((0, 0, vw, crop_h))
        # Pad gently to near-square only if unusually narrow, using corner background color
        bw, bh = bust.size
        if bw < int(bh * 0.78):
            bg = bust.getpixel((2, 2))
            tw = int(round(bh * 0.80))
            padded = Image.new("RGB", (tw, bh), bg)
            padded.paste(bust, ((tw - bw) // 2, 0))
            bust = padded
        buf = io.BytesIO()
        bust.save(buf, format="PNG")
        return buf.getvalue()


def _fill_mask_from_boundary(im: Image.Image, mask: Any) -> Image.Image:
    """Seamless 4-way unmasked boundary interpolation (fills removed credit boxes cleanly with surrounding paper/margin)."""
    import numpy as np
    from PIL import ImageFilter

    mask_bool = np.asarray(mask, dtype=np.uint8) > 127
    if not mask_bool.any():
        return im
    w, h = im.size
    orig_arr = np.asarray(im, dtype=np.float32)
    valid = ~mask_bool
    fallback_rgb = orig_arr[valid].mean(axis=0) if valid.any() else np.array([248.0, 248.0, 248.0], dtype=np.float32)

    iw = min(w, 512)
    ih = max(32, int(round(h * iw / float(w))))
    small_im = im.resize((iw, ih), Image.Resampling.BILINEAR)
    # Lightly pre-smooth boundary colors used ONLY for 4-way extrapolation into the mask so
    # halftone dots or ink strokes along a corner edge never extrude into 1D barcode stripes.
    small_rgb = np.asarray(small_im.filter(ImageFilter.GaussianBlur(radius=1.8)), dtype=np.float32)
    mask_img = Image.fromarray((mask_bool.astype(np.uint8) * 255), mode="L")
    small_m = np.asarray(mask_img.resize((iw, ih), Image.Resampling.NEAREST), dtype=np.uint8) > 127
    small_v = ~small_m
    inf_d = float(iw + ih)

    l_col = small_rgb.copy(); l_dist = np.where(small_v, 0.0, inf_d)
    for x in range(1, iw):
        m_x = small_m[:, x]
        l_col[m_x, x] = l_col[m_x, x - 1]
        l_dist[m_x, x] = l_dist[m_x, x - 1] + 1.0
    r_col = small_rgb.copy(); r_dist = np.where(small_v, 0.0, inf_d)
    for x in range(iw - 2, -1, -1):
        m_x = small_m[:, x]
        r_col[m_x, x] = r_col[m_x, x + 1]
        r_dist[m_x, x] = r_dist[m_x, x + 1] + 1.0
    t_col = small_rgb.copy(); t_dist = np.where(small_v, 0.0, inf_d)
    for y in range(1, ih):
        m_y = small_m[y, :]
        t_col[y, m_y] = t_col[y - 1, m_y]
        t_dist[y, m_y] = t_dist[y - 1, m_y] + 1.0
    b_col = small_rgb.copy(); b_dist = np.where(small_v, 0.0, inf_d)
    for y in range(ih - 2, -1, -1):
        m_y = small_m[y, :]
        b_col[y, m_y] = b_col[y + 1, m_y]
        b_dist[y, m_y] = b_dist[y + 1, m_y] + 1.0

    wl = np.where(l_dist < inf_d * 0.5, 1.0 / np.maximum(1.0, l_dist), 0.0)[..., None]
    wr = np.where(r_dist < inf_d * 0.5, 1.0 / np.maximum(1.0, r_dist), 0.0)[..., None]
    wt = np.where(t_dist < inf_d * 0.5, 1.0 / np.maximum(1.0, t_dist), 0.0)[..., None]
    wb = np.where(b_dist < inf_d * 0.5, 1.0 / np.maximum(1.0, b_dist), 0.0)[..., None]
    wsum = wl + wr + wt + wb
    interp_small = np.where(
        wsum > 1e-6,
        (l_col * wl + r_col * wr + t_col * wt + b_col * wb) / np.maximum(wsum, 1e-6),
        fallback_rgb,
    )
    interp_full = np.asarray(
        Image.fromarray(np.clip(interp_small, 0, 255).astype(np.uint8), mode="RGB").resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    work = orig_arr.copy()
    work[mask_bool] = interp_full[mask_bool]
    # Gently smooth strictly inside the filled mask region to eliminate 1D boundary-interpolation
    # striping (e.g. after corner-stamp removal) while leaving unmasked artwork 100% untouched.
    smooth_fill = np.asarray(
        Image.fromarray(np.clip(work, 0, 255).astype(np.uint8), mode="RGB").filter(
            ImageFilter.GaussianBlur(radius=4.0)
        ),
        dtype=np.float32,
    )
    work[mask_bool] = work[mask_bool] * 0.25 + smooth_fill[mask_bool] * 0.75
    soft_m = np.asarray(mask_img.filter(ImageFilter.GaussianBlur(radius=2.5)), dtype=np.float32)[:, :, None] / 255.0
    final_arr = np.clip(orig_arr * (1.0 - soft_m) + work * soft_m, 0, 255).astype(np.uint8)
    return Image.fromarray(final_arr, mode="RGB")


def _trim_white_scan_margins(im: Image.Image) -> Image.Image:
    """Trim outer pure-white page/gutter strips bounded inward by a straight dark panel frame.

    Handles sliced comic redraw crops where a 1-3px outermost scan whisker prevented the panel
    splitter from stripping a 4..64px white page margin (e.g. `opm_mobi/p1_src2` right strip).
    Zero false positives on white-sky artwork because an authentic dark frame line (`>=45%` ink)
    must appear immediately inside the white band.
    """
    import numpy as np

    fw, fh = im.size
    if min(fw, fh) < 80:
        return im
    gray = np.asarray(im.convert("L"), dtype=np.int16)
    max_x = min(64, max(8, int(fw * 0.08)))
    max_y = min(64, max(8, int(fh * 0.08)))
    cuts = {"L": 0, "R": 0, "T": 0, "B": 0}
    specs = (
        ("T", [gray[i, :] for i in range(max_y)]),
        ("B", [gray[fh - 1 - i, :] for i in range(max_y)]),
        ("L", [gray[:, i] for i in range(max_x)]),
        ("R", [gray[:, fw - 1 - i] for i in range(max_x)]),
    )
    for side, lines in specs:
        start = 0
        while start < min(4, len(lines)) and float((lines[start] >= 240).mean()) < 0.92:
            start += 1
        end = start
        while end < len(lines) and float((lines[end] >= 240).mean()) >= 0.92:
            end += 1
        if (end - start) >= 4 and end < len(lines):
            border_d = max(
                float((lines[k] < 100).mean())
                for k in range(end, min(len(lines), end + 4))
            )
            if border_d >= 0.72:
                cuts[side] = end
    if any(cuts.values()):
        x0, y0 = cuts["L"], cuts["T"]
        x1, y1 = fw - cuts["R"], fh - cuts["B"]
        if (x1 - x0) >= int(fw * 0.80) and (y1 - y0) >= int(fh * 0.80):
            return im.crop((x0, y0, x1, y1))
    return im


def _fill_bw_sfx_clean(im: Image.Image, mask_l: Image.Image, *, corner_mode: bool = False) -> Image.Image:
    """Seamless tone-matched, zero-ghost-outline fill for monochrome rough-sketch SFX & corner stamps.

    - Keeps 100% opaque replacement strictly across `mask_bool` and feathers ONLY into a 2px
      outer skirt, eliminating faint anti-aliased ghost outlines (`ゴゴゴ`/`イウウウ`) that MOSS
      would otherwise re-trace!
    - Per connected mask component, checks the 12px exterior ring:
      * White-sky components (`>=68%` exterior pixels `>=220`) fill with crisp uniform `253` paper.
      * Shaded smoke/building components (`opm_pdf/p2_4` bottom-right stamp & mid-left margin) fill
        with a silky smooth non-black (`>=85`) luminance gradient — ZERO white rectangular cutout
        and ZERO blocky dark-ink blur smears!
    """
    import numpy as np
    from mangaflow.director.manga_redraw import _connected_components_with_stats

    mask_bool = np.asarray(mask_l, dtype=np.uint8) > 127
    if not mask_bool.any():
        return im
    w, h = im.size
    orig = np.asarray(im, dtype=np.float32)
    gray = 0.299 * orig[:, :, 0] + 0.587 * orig[:, :, 1] + 0.114 * orig[:, :, 2]

    iw = min(w, 320)
    ih = max(32, int(round(h * iw / float(w))))
    small_gray_im = im.convert("L").resize((iw, ih), Image.Resampling.BILINEAR)
    s_g = np.asarray(small_gray_im, dtype=np.float32)
    s_g_smooth = np.asarray(small_gray_im.filter(ImageFilter.GaussianBlur(radius=3.5)), dtype=np.float32)
    s_m = np.asarray(mask_l.resize((iw, ih), Image.Resampling.NEAREST), dtype=np.uint8) > 127
    s_v = (~s_m) & (s_g >= 85.0)
    if not s_v.any():
        s_v = ~s_m
    donor = np.where(s_g >= 220.0, 253.0, np.clip(s_g_smooth, 95.0, 253.0))
    prop_m = ~s_v
    inf_d = float(iw + ih)
    l_c = donor.copy(); l_d = np.where(s_v, 0.0, inf_d)
    for x in range(1, iw):
        m = prop_m[:, x]; l_c[m, x] = l_c[m, x - 1]; l_d[m, x] = l_d[m, x - 1] + 1.0
    r_c = donor.copy(); r_d = np.where(s_v, 0.0, inf_d)
    for x in range(iw - 2, -1, -1):
        m = prop_m[:, x]; r_c[m, x] = r_c[m, x + 1]; r_d[m, x] = r_d[m, x + 1] + 1.0
    t_c = donor.copy(); t_d = np.where(s_v, 0.0, inf_d)
    for y in range(1, ih):
        m = prop_m[y, :]; t_c[y, m] = t_c[y - 1, m]; t_d[y, m] = t_d[y - 1, m] + 1.0
    b_c = donor.copy(); b_d = np.where(s_v, 0.0, inf_d)
    for y in range(ih - 2, -1, -1):
        m = prop_m[y, :]; b_c[y, m] = b_c[y + 1, m]; b_d[y, m] = b_d[y + 1, m] + 1.0
    wl = np.where(l_d < inf_d * 0.5, 1.0 / np.maximum(1.0, l_d), 0.0)
    wr = np.where(r_d < inf_d * 0.5, 1.0 / np.maximum(1.0, r_d), 0.0)
    wt = np.where(t_d < inf_d * 0.5, 1.0 / np.maximum(1.0, t_d), 0.0)
    wb = np.where(b_d < inf_d * 0.5, 1.0 / np.maximum(1.0, b_d), 0.0)
    ws = wl + wr + wt + wb
    tone_small = np.where(ws > 1e-6, (l_c * wl + r_c * wr + t_c * wt + b_c * wb) / np.maximum(ws, 1e-6), 252.0)
    blur_r = 7.0 if corner_mode else 4.0
    tone_img = Image.fromarray(np.clip(tone_small, 0, 255).astype(np.uint8), mode="L").filter(
        ImageFilter.GaussianBlur(radius=blur_r)
    )
    fill_luma = np.asarray(tone_img.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)

    for bx, by, bw, bh, _ in _connected_components_with_stats(mask_bool, min_pixel_area=4, min_bbox_area=4):
        rx0, ry0 = max(0, bx - 12), max(0, by - 12)
        rx1, ry1 = min(w, bx + bw + 12), min(h, by + bh + 12)
        ring_m = ~mask_bool[ry0:ry1, rx0:rx1]
        ring_g = gray[ry0:ry1, rx0:rx1][ring_m]
        if ring_g.size and float((ring_g >= 220.0).mean()) >= 0.68:
            sub_m = mask_bool[by : by + bh, bx : bx + bw]
            fill_luma[by : by + bh, bx : bx + bw][sub_m] = 253.0

    fill_rgb = np.stack([fill_luma, fill_luma, fill_luma], axis=2)
    outer_skirt = mask_l.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(radius=1.5))
    alpha = np.maximum(
        mask_bool.astype(np.float32),
        np.asarray(outer_skirt, dtype=np.float32) / 255.0,
    )[:, :, None]
    out = np.clip(orig * (1.0 - alpha) + fill_rgb * alpha, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def clean_redraw_source(source: Path, *, redraw_mode: str = "") -> bytes:
    """Make a clean conditioning image without ever smearing artwork or faces.

    0. Trims outer pure-white scan/gutter strips bounded inward by a dark panel frame
       (curing thin white margin bands on sliced crops like `opm_mobi/p1_src2`).
    1. Replaces continuous dark original outer panel-frame strips at the crop edges
       with nearest clean interior margin pixels (detaching corner stamps from panel borders
       and preventing double borders on composed pages).
    2. Detects and cleanly removes closed rectangular corner scanlation credit boxes
       (e.g. boxed corner stamps with dark borders and white interiors) BEFORE bubble
       suppression runs, swallowing the entire black frame and filling purely from
       surrounding unmasked pixels.
    3. Runs bubble suppression on remaining verified closed speech bubbles.
    4. Removes compact outer-margin scan credit strings.
    5. Removes hand-drawn katakana SFX (`ゴゴゴ`, `ズズズ`, `イウウウ`) strictly on pure
       white-paper rough B&W webcomics (never running on dense halftone/published colorize).
    """
    import tempfile
    import numpy as np
    from PIL import ImageFilter
    from mangaflow.providers.comfyui import ComfyUIProvider

    with Image.open(source) as opened:
        im = opened.convert("RGB")

    # Step 0: Trim outer pure-white scan/gutter strips bounded inward by a dark panel border.
    im = _trim_white_scan_margins(im)

    # Step 1: Strip ONLY thin, solid black original outer panel-frame lines (<= 10px) so
    # corner scanlation boxes detach cleanly without ever eating dark sky/artwork or extruding
    # halftone dots into barcode stripes along the edges.
    if min(im.size) >= 80:
        full_gray = np.asarray(im.convert("L"), dtype=np.int16)
        fw, fh = im.size
        edge_limit = min(10, max(3, int(round(min(fw, fh) * 0.022))))
        full_arr = np.asarray(im, dtype=np.uint8).copy()
        smooth_arr = np.asarray(im.filter(ImageFilter.GaussianBlur(radius=2.0)), dtype=np.uint8)

        def _solid_ink_run(lines_gray: Any) -> int:
            run = 0
            for idx in range(edge_limit):
                if float((lines_gray[idx] < 75).mean()) >= 0.88:
                    run = idx + 1
                elif run > 0:
                    break
            # If the dark region continues right through `edge_limit`, it is dark artwork/sky, NOT a frame line!
            if run >= edge_limit:
                return 0
            return run

        top_run = _solid_ink_run([full_gray[i, :] for i in range(edge_limit)])
        if 1 <= top_run < edge_limit and top_run + 3 < fh:
            full_arr[: top_run + 1, :] = smooth_arr[top_run + 2 : top_run + 3, :]
        bot_run = _solid_ink_run([full_gray[fh - 1 - i, :] for i in range(edge_limit)])
        if 1 <= bot_run < edge_limit and fh - bot_run - 4 >= 0:
            full_arr[fh - bot_run - 1 :, :] = smooth_arr[fh - bot_run - 3 : fh - bot_run - 2, :]
        left_run = _solid_ink_run([full_gray[:, i] for i in range(edge_limit)])
        if 1 <= left_run < edge_limit and left_run + 3 < fw:
            full_arr[:, : left_run + 1] = smooth_arr[:, left_run + 2 : left_run + 3]
        right_run = _solid_ink_run([full_gray[:, fw - 1 - i] for i in range(edge_limit)])
        if 1 <= right_run < edge_limit and fw - right_run - 4 >= 0:
            full_arr[:, fw - right_run - 1 :] = smooth_arr[:, fw - right_run - 3 : fw - right_run - 2]
        im = Image.fromarray(full_arr, mode="RGB")

    # Step 2: Detect & completely erase closed rectangular corner scanlation stamp boxes BEFORE
    # bubble suppression blurs their interiors!
    if min(im.size) >= 80:
        from mangaflow.director.manga_redraw import _connected_components_bboxes

        preview = im.copy()
        preview.thumbnail((900, 900))
        w, h = preview.size
        gray_preview = np.asarray(preview.convert("L"), dtype=np.int16)
        dark = gray_preview < 96
        corner_mask = np.zeros((h, w), dtype=np.uint8)
        # Scan corner regions explicitly for rectangular dark-bordered scanlation stamp boxes
        # (even when the inner logo/mascot splits the white interior into multiple pockets).
        def _find_corner_stamp_box(q_x0: int, q_y0: int, q_x1: int, q_y1: int, corner_lr: str, corner_tb: str) -> tuple[int, int, int, int] | None:
            sub = dark[q_y0:q_y1, q_x0:q_x1]
            sub_g = gray_preview[q_y0:q_y1, q_x0:q_x1]
            sh, sw = sub.shape
            if sh < 24 or sw < 24:
                return None
            # Find strong straight horizontal & vertical border lines inside this corner quadrant
            row_dens = sub.mean(axis=1)
            col_dens = sub.mean(axis=0)
            # Inner border line facing into the panel (top wall for bottom corners, bottom wall for top corners)
            h_cands = [i for i in range(sh) if row_dens[i] >= 0.45]
            v_cands = [j for j in range(sw) if col_dens[j] >= 0.45]
            if not h_cands or not v_cands:
                return None
            # Walk outward-facing walls to find a tight rectangular box flush toward the corner
            best_box: tuple[int, int, int, int] | None = None
            h_iter = h_cands if corner_tb == "bottom" else list(reversed(h_cands))
            v_iter = v_cands if corner_lr == "right" else list(reversed(v_cands))
            for hi in h_iter:
                for vi in v_iter:
                    bx0, bx1 = (vi, sw) if corner_lr == "right" else (0, vi + 1)
                    by0, by1 = (hi, sh) if corner_tb == "bottom" else (0, hi + 1)
                    bw, bh = bx1 - bx0, by1 - by0
                    if not (w * 0.08 <= bw <= w * 0.48 and h * 0.08 <= bh <= h * 0.36):
                        continue
                    if bw * bh > w * h * 0.16:
                        continue
                    # Verify the two interior-facing walls are razor-straight dark strokes (>=86% dark on 2px band)
                    wall_h = (
                        float(sub[hi : min(sh, hi + 2), bx0:bx1].any(axis=0).mean())
                        if corner_tb == "bottom"
                        else float(sub[max(0, hi - 1) : hi + 1, bx0:bx1].any(axis=0).mean())
                    )
                    wall_v = (
                        float(sub[by0:by1, vi : min(sw, vi + 2)].any(axis=1).mean())
                        if corner_lr == "right"
                        else float(sub[by0:by1, max(0, vi - 1) : vi + 1].any(axis=1).mean())
                    )
                    if wall_h < 0.86 or wall_v < 0.86:
                        continue
                    # Verify a clean uniform bright interior margin immediately inside BOTH straight walls
                    # (real scanlation boxes have a clean light margin around their logo/text, whereas
                    # shaded manga rubble/anatomy has chaotic dark hatching right behind any edge).
                    pad = max(3, min(6, int(round(min(bw, bh) * 0.06))))
                    in_h = (
                        sub_g[min(sh - 1, hi + 3) : min(sh, hi + 9), bx0 + pad : max(bx0 + pad + 1, bx1 - pad)]
                        if corner_tb == "bottom"
                        else sub_g[max(0, hi - 8) : max(1, hi - 2), bx0 + pad : max(bx0 + pad + 1, bx1 - pad)]
                    )
                    in_v = (
                        sub_g[by0 + pad : max(by0 + pad + 1, by1 - pad), min(sw - 1, vi + 3) : min(sw, vi + 9)]
                        if corner_lr == "right"
                        else sub_g[by0 + pad : max(by0 + pad + 1, by1 - pad), max(0, vi - 8) : max(1, vi - 2)]
                    )
                    in_h_bright = float((in_h >= 185).mean(axis=1).max()) if in_h.size else 0.0
                    in_v_bright = float((in_v >= 185).mean(axis=0).max()) if in_v.size else 0.0
                    if in_h_bright < 0.72 or in_v_bright < 0.72:
                        continue
                    # Verify bright white stamp interior with small text/mascot ink (not dark character body)
                    inner = sub_g[by0 + pad : max(by0 + pad + 1, by1 - pad), bx0 + pad : max(bx0 + pad + 1, bx1 - pad)]
                    if inner.size == 0:
                        continue
                    white_r = float((inner >= 190).mean())
                    dark_r = float((inner < 105).mean())
                    if white_r >= 0.48 and 0.05 <= dark_r <= 0.45:
                        cand = (q_x0 + bx0, q_y0 + by0, q_x0 + bx1, q_y0 + by1)
                        if best_box is None or (bw * bh) > ((best_box[2] - best_box[0]) * (best_box[3] - best_box[1])):
                            best_box = cand
            return best_box

        qw, qh = int(round(w * 0.50)), int(round(h * 0.38))
        for q_args in (
            (0, 0, qw, qh, "left", "top"),
            (w - qw, 0, w, qh, "right", "top"),
            (0, h - qh, qw, h, "left", "bottom"),
            (w - qw, h - qh, w, h, "right", "bottom"),
        ):
            found_box = _find_corner_stamp_box(*q_args)
            if found_box is not None:
                fx0, fy0, fx1, fy1 = found_box
                pad_x = max(5, int(round((fx1 - fx0) * 0.06)))
                pad_y = max(5, int(round((fy1 - fy0) * 0.06)))
                corner_mask[max(0, fy0 - pad_y):min(h, fy1 + pad_y), max(0, fx0 - pad_x):min(w, fx1 + pad_x)] = 255
        if corner_mask.any():
            full_cmask = Image.fromarray(corner_mask, mode="L").resize(im.size, Image.Resampling.NEAREST)
            # On pure white-paper rough B&W webcomics, fill removed corner stamp boxes with clean smooth
            # paper tone instead of 4-way dark-building blur smears (curing blocky patches on `opm_pdf/p2_4`).
            arr_c = np.asarray(preview, dtype=np.float32)
            ch_c = float(np.mean(arr_c.max(axis=2) - arr_c.min(axis=2)))
            wh_c = float((gray_preview >= 232).mean())
            if ch_c < 12.0 and wh_c >= 0.44:
                im = _fill_bw_sfx_clean(im, full_cmask, corner_mode=True)
            else:
                im = _fill_mask_from_boundary(im, full_cmask)

    # Step 3: Suppress remaining verified closed speech bubbles on the border-cleaned image
    pre_buf = io.BytesIO()
    im.save(pre_buf, format="PNG")
    cleaned: bytes | None = None
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tf.write(pre_buf.getvalue())
        tmp_path = tf.name
    try:
        cleaned = ComfyUIProvider._suppress_source_bubbles_for_depth(tmp_path)
    finally:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except OSError:
            pass
    if cleaned:
        with Image.open(io.BytesIO(cleaned)) as opened2:
            im = opened2.convert("RGB")

    # Step 4: Remove compact outer-margin scan credit strings (e.g. colored corner URLs)
    if min(im.size) >= 80:
        from mangaflow.director.manga_redraw import _connected_components_bboxes

        preview = im.copy()
        preview.thumbnail((900, 900))
        w, h = preview.size
        arr = np.asarray(preview, dtype=np.int16)
        base = np.asarray(preview.filter(ImageFilter.GaussianBlur(3)), dtype=np.int16)
        contrast = np.max(np.abs(arr - base), axis=2)
        mask = np.zeros((h, w), dtype=np.uint8)
        band = max(8, round(h * 0.12))
        for top in (0, h - band):
            diff = contrast[top:top + band]
            rgb = arr[top:top + band]
            sat_ink = (diff > 62) & (np.ptp(rgb, axis=2) > 95)
            neutral_ink = (diff > 62) & ((rgb.max(axis=2) < 85) | (rgb.min(axis=2) > 184)) & ~sat_ink
            for is_sat, ink in ((True, sat_ink), (False, neutral_ink)):
                letters = [b for b in _connected_components_bboxes(
                    ink, min_pixel_area=4, min_bbox_area=6,
                ) if 2 <= b[2] <= w * 0.10 and 3 <= b[3] <= h * 0.065]
                if not is_sat and len(letters) > 28:
                    continue
                for x, y, cw, ch in letters:
                    if x > w * 0.36 and x + cw < w * 0.64:
                        continue
                    peers = [b for b in letters if abs(b[1] + b[3] / 2 - y - ch / 2) <= ch * 0.35
                             and abs(b[0] - x) < ch * 5 and ch * 0.5 <= b[3] <= ch * 1.8]
                    if len(peers) >= 3:
                        if not is_sat:
                            px0 = max(0, min(b[0] for b in peers) - 4)
                            px1 = min(w, max(b[0] + b[2] for b in peers) + 4)
                            py0 = max(0, min(b[1] for b in peers) - 4)
                            py1 = min(band, max(b[1] + b[3] for b in peers) + 4)
                            if (px1 - px0) > w * 0.34:
                                continue
                            surround = base[top + py0 : top + py1, px0:px1]
                            if surround.size and float(surround.std()) > 22.0:
                                continue
                        patch = mask[top + y:top + y + ch, x:x + cw]
                        patch[ink[y:y + ch, x:x + cw]] = 255
        if mask.any():
            full_mask = Image.fromarray(mask, mode="L").resize(im.size, Image.Resampling.NEAREST)
            im = _fill_mask_from_boundary(im, full_mask)

    # Step 5: Rough-sketch white-paper hand-drawn katakana SFX removal (`ゴゴゴ`, `ズズズ`, `イウウウ`).
    # Strictly gated away from published dense-halftone colorize (`bw_to_full_color` / `colorize`) AND
    # strictly requires pure white-paper rough B&W webcomic statistics (`chroma < 12`, `white >= 0.44`,
    # `dark <= 0.24`), guaranteeing zero false positives on Murata/published manga or full-bleed color!
    rm_clean_low = str(redraw_mode or "").strip().lower()
    allow_rough_sfx_clean = rm_clean_low not in ("bw_to_full_color", "colorize", "bw_remaster_hd")
    if allow_rough_sfx_clean and min(im.size) >= 160:
        from mangaflow.director.manga_redraw import _connected_components_bboxes, _connected_components_with_stats

        preview5 = im.copy()
        preview5.thumbnail((640, 640), Image.Resampling.LANCZOS)
        w5, h5 = preview5.size
        arr5 = np.asarray(preview5, dtype=np.float32)
        chroma5 = float(np.mean(arr5.max(axis=2) - arr5.min(axis=2)))
        gray5 = np.asarray(preview5.convert("L"), dtype=np.int16)
        white5 = float((gray5 >= 232).mean())
        dark5 = float((gray5 < 80).mean())
        if chroma5 < 12.0 and white5 >= 0.36 and dark5 <= 0.24:
            sfx_mask = np.zeros((h5, w5), dtype=np.uint8)
            # Protect solid mid-gray shaded character faces/bodies (`gray 62..178`) from hollow/margin cleaners
            mg_raw = ((gray5 >= 62) & (gray5 <= 178)).astype(np.uint8) * 255
            mg_core = Image.fromarray(mg_raw, mode="L").filter(ImageFilter.MinFilter(3))
            mid_gray_protect = np.asarray(mg_core.filter(ImageFilter.MaxFilter(7)), dtype=np.uint8) > 127

            # Step 5a: Thick pure-black brush-marker SFX (`ゴゴゴ`, `ズズズ`, `ド`) via morphological opening.
            # 1-2px sketch outlines, clouds, buildings, and speedlines vanish under MinFilter(5), leaving
            # ONLY heavy brush-marker katakana strokes + nearby floating dakuten dots!
            k_erode = 5 if min(w5, h5) >= 180 else 3
            pure_black = (gray5 < 48).astype(np.uint8) * 255
            eroded = np.asarray(Image.fromarray(pure_black, mode="L").filter(ImageFilter.MinFilter(k_erode)), dtype=np.uint8) > 127
            t_comps = _connected_components_with_stats(eroded, min_pixel_area=8, min_bbox_area=12)
            valid_thick: list[tuple[int, int, int, int, int]] = []
            for bx, by, bw, bh, pcnt in t_comps:
                if bw > w5 * 0.46 or bh > h5 * 0.52 or pcnt > w5 * h5 * 0.14:
                    continue
                # Genuine brush-marker strokes have compact eroded cores (`b_fill >= 0.18`);
                # sprawling diagonal crosshatched corner rubble has sparse fragmented cores (`b_fill ~ 0.09`).
                b_fill = pcnt / float(max(1, bw * bh))
                if b_fill < 0.18:
                    continue
                cx, cy = (bx + bw * 0.5) / float(w5), (by + bh * 0.5) / float(h5)
                if not ((cy < 0.48) or (cx < 0.32) or (cx > 0.68) or (cy > 0.72)):
                    continue
                # Bottom-zone ground/rubble guard: require genuinely bold brush strokes (`pcnt >= 70`, `min_side >= 8`)
                # so thin corner crosshatching intersections are NEVER mistaken for bottom-margin SFX!
                if cy > 0.66 and (pcnt < 70 or min(bw, bh) < 8):
                    continue
                # Guard against small standing center-frame human silhouettes (tall narrow solid dark figure)
                if 0.36 <= cx <= 0.64 and 0.42 <= cy <= 0.78 and bh > bw * 1.4:
                    continue
                rx0, ry0 = max(0, bx - 14), max(0, by - 14)
                rx1, ry1 = min(w5, bx + bw + 14), min(h5, by + bh + 14)
                if float((gray5[ry0:ry1, rx0:rx1] >= 180).mean()) < 0.30:
                    continue
                valid_thick.append((bx, by, bw, bh, pcnt))

            if len(valid_thick) >= 2:
                seed_t = np.zeros((h5, w5), dtype=bool)
                core_boxes = np.zeros((h5, w5), dtype=np.uint8)
                for bx, by, bw, bh, _ in valid_thick:
                    seed_t[by : by + bh, bx : bx + bw] |= eroded[by : by + bh, bx : bx + bw]
                    pad = k_erode + 7
                    core_boxes[max(0, by - pad) : min(h5, by + bh + pad), max(0, bx - pad) : min(w5, bx + bw + pad)] = 255
                cur_t = seed_t.copy()
                ink_brush = (gray5 < 135) & (~mid_gray_protect)
                reach_box = np.asarray(Image.fromarray(core_boxes, mode="L").filter(ImageFilter.MaxFilter(33)), dtype=np.uint8) > 127
                for _step in range(18):
                    nxt_t = np.asarray(Image.fromarray((cur_t.astype(np.uint8) * 255), mode="L").filter(ImageFilter.MaxFilter(3)), dtype=np.uint8) > 127
                    cur_t = cur_t | (nxt_t & ink_brush & reach_box)
                k_dil = 7 if min(w5, h5) >= 240 else 5
                sel_thick = np.asarray(Image.fromarray((cur_t.astype(np.uint8) * 255), mode="L").filter(ImageFilter.MaxFilter(k_dil)), dtype=np.uint8) > 127
                # Also sweep tiny floating dakuten dots (`゛`) within 32px of validated thick SFX cores
                near_thick = np.asarray(Image.fromarray(core_boxes, mode="L").filter(ImageFilter.MaxFilter(33)), dtype=np.uint8) > 127
                all_dark5 = (gray5 < 110) & (~mid_gray_protect)
                for dx, dy, dw, dh, _dcnt in _connected_components_with_stats(all_dark5, min_pixel_area=4, min_bbox_area=5):
                    if dw <= w5 * 0.09 and dh <= h5 * 0.10 and near_thick[dy : dy + dh, dx : dx + dw].any():
                        rx0, ry0 = max(0, dx - 5), max(0, dy - 5)
                        rx1, ry1 = min(w5, dx + dw + 5), min(h5, dy + dh + 5)
                        if float((gray5[ry0:ry1, rx0:rx1] >= 210).mean()) >= 0.50:
                            sel_thick[max(0, dy - 4) : min(h5, dy + dh + 4), max(0, dx - 4) : min(w5, dx + dw + 4)] = True
                sfx_mask[sel_thick & (~mid_gray_protect)] = 255

            # Step 5b: Hollow white-filled outlined katakana (`ゴゴゴ`, `イウウウ`) on open white paper
            # beside a shaded mid-gray character subject (strictly protecting `mid_gray_protect` faces/horns).
            if float(mid_gray_protect.mean()) >= 0.10:
                ink_h = (gray5 < 160) & (~mid_gray_protect) & (sfx_mask == 0)
                h_comps = _connected_components_with_stats(ink_h, min_pixel_area=16, min_bbox_area=45)
                hollow_cands: list[tuple[int, int, int, int]] = []
                for bx, by, bw, bh, pcnt in h_comps:
                    if bw < max(10, w5 * 0.025) or bh < max(14, h5 * 0.055):
                        continue
                    if bw > w5 * 0.50 or bh > h5 * 0.65:
                        continue
                    if float(mid_gray_protect[by : by + bh, bx : bx + bw].mean()) > 0.14:
                        continue
                    sub_g = gray5[by : by + bh, bx : bx + bw]
                    bbox_white = float((sub_g >= 225).mean())
                    ink_fill = pcnt / float(max(1, bw * bh))
                    if bbox_white < 0.45 or not (0.04 <= ink_fill <= 0.44):
                        continue
                    rx0, ry0 = max(0, bx - 6), max(0, by - 6)
                    rx1, ry1 = min(w5, bx + bw + 6), min(h5, by + bh + 6)
                    ring = gray5[ry0:ry1, rx0:rx1]
                    imask = np.zeros_like(ring, dtype=bool)
                    imask[by - ry0 : by + bh - ry0, bx - rx0 : bx + bw - rx0] = True
                    rpx = ring[~imask]
                    if rpx.size == 0 or float((rpx >= 218).mean()) < 0.58:
                        continue
                    sub_ink = sub_g < 165
                    has_l = np.maximum.accumulate(sub_ink, axis=1)
                    has_r = np.maximum.accumulate(sub_ink[:, ::-1], axis=1)[:, ::-1]
                    has_t = np.maximum.accumulate(sub_ink, axis=0)
                    has_b = np.maximum.accumulate(sub_ink[::-1, :], axis=0)[::-1, :]
                    enclosed_w = float(((~sub_ink) & (sub_g >= 225) & has_l & has_r & has_t & has_b).mean())
                    if enclosed_w >= 0.12:
                        hollow_cands.append((bx, by, bw, bh))
                if len(hollow_cands) >= 2:
                    for bx, by, bw, bh in hollow_cands:
                        sub_m = (gray5[by : by + bh, bx : bx + bw] < 185) & (~mid_gray_protect[by : by + bh, bx : bx + bw])
                        sub_m = (
                            np.asarray(Image.fromarray((sub_m.astype(np.uint8) * 255), mode="L").filter(ImageFilter.MaxFilter(7)), dtype=np.uint8)
                            > 127
                        )
                        sub_m &= ~mid_gray_protect[by : by + bh, bx : bx + bw]
                        sfx_mask[by : by + bh, bx : bx + bw][sub_m] = 255

            # Step 5c: Legacy narrow outer vertical-margin isolated katakana glyphs (fallback if 5a/5b found none)
            if not sfx_mask.any():
                strip_w = max(16, int(round(w5 * 0.15)))
                for sx0, sx1 in ((0, strip_w), (w5 - strip_w, w5)):
                    sub_g = gray5[:, sx0:sx1]
                    if float((sub_g >= 232).mean()) < 0.68:
                        continue
                    ink5 = sub_g < 105
                    comps = [
                        b for b in _connected_components_bboxes(ink5, min_pixel_area=10, min_bbox_area=20)
                        if max(6, w5 * 0.012) <= b[2] <= w5 * 0.115
                        and max(8, h5 * 0.015) <= b[3] <= h5 * 0.095
                    ]
                    if len(comps) < 2 or len(comps) > 22:
                        continue
                    isolated: list[tuple[int, int, int, int]] = []
                    for bx, by, bw, bh in comps:
                        gx0, gy0, gx1, gy1 = sx0 + bx, by, sx0 + bx + bw, by + bh
                        if sx0 == 0 and gx1 >= sx1 - 3:
                            continue
                        if sx0 > 0 and gx0 <= sx0 + 3:
                            continue
                        rx0, ry0 = max(0, gx0 - 4), max(0, gy0 - 4)
                        rx1, ry1 = min(w5, gx1 + 4), min(h5, gy1 + 4)
                        ring = gray5[ry0:ry1, rx0:rx1].copy()
                        inner_mask = np.zeros_like(ring, dtype=bool)
                        inner_mask[gy0 - ry0 : gy1 - ry0, gx0 - rx0 : gx1 - rx0] = True
                        ring_px = ring[~inner_mask]
                        if ring_px.size < 12 or float((ring_px >= 228).mean()) < 0.80:
                            continue
                        isolated.append((gx0, gy0, bw, bh))
                    for gx0, gy0, bw, bh in isolated:
                        cx = gx0 + bw * 0.5
                        cy = gy0 + bh * 0.5
                        peers = [
                            o for o in isolated
                            if abs((o[0] + o[2] * 0.5) - cx) <= max(bw, o[2], 14) * 1.15
                            and abs((o[1] + o[3] * 0.5) - cy) <= max(bh, o[3], 16) * 4.5
                        ]
                        if len(peers) >= 2:
                            px0, py0 = max(0, gx0 - 3), max(0, gy0 - 3)
                            px1, py1 = min(w5, gx0 + bw + 3), min(h5, gy0 + bh + 3)
                            sfx_mask[py0:py1, px0:px1] = 255

            if sfx_mask.any():
                full_smask = Image.fromarray(sfx_mask, mode="L").resize(im.size, Image.Resampling.NEAREST)
                im = _fill_bw_sfx_clean(im, full_smask)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _sparse_manga_source(source: bytes | str) -> bool:
    """Measure local contrast at a bounded resolution, catching both pure-white sparse sketches
    and minimalist halftone-screentone crops (where halftone dots inflate raw pixel edges)."""
    import numpy as np
    from PIL import ImageFilter

    try:
        with Image.open(io.BytesIO(source) if isinstance(source, bytes) else source) as image:
            gray = image.convert("L")
            gray.thumbnail((512, 512), Image.Resampling.LANCZOS)
    except (OSError, ValueError):
        return False
    values = np.asarray(gray, dtype=np.int16)
    edges = np.zeros(values.shape, dtype=bool)
    edges[:, 1:] |= np.abs(np.diff(values, axis=1)) > 32
    edges[1:, :] |= np.abs(np.diff(values, axis=0)) > 32
    if (values < 160).mean() < 0.035 or (edges.mean() < 0.035 and (values > 225).mean() > 0.70):
        return True
    # Halftone-robust structural sparsity check: when dense 1-2px screentone dots inflate raw edges
    # on a minimalist gray-toned sky/background (`edges>=0.25` & `white<0.65`), blur out dots to measure true macro contours.
    if edges.mean() >= 0.25 and (values > 225).mean() < 0.65:
        smooth = np.asarray(gray.filter(ImageFilter.GaussianBlur(radius=2.0)), dtype=np.int16)
        s_edges = np.zeros(smooth.shape, dtype=bool)
        s_edges[:, 1:] |= np.abs(np.diff(smooth, axis=1)) > 24
        s_edges[1:, :] |= np.abs(np.diff(smooth, axis=0)) > 24
        if s_edges.mean() < 0.006 and (smooth < 110).mean() < 0.08:
            return True
    return False


def _build_comfyui_workflow(
    *,
    prompt: str,
    negative: str,
    width: int,
    height: int,
    seed: int,
    steps: int,
    cfg: float,
    sampler_name: str,
    scheduler: str,
    model_name: str,
    architecture: str = "anima",
    clip_name: str = "qwen_3_06b_base.safetensors",
    clip_type: str = "",
    clip_device: str = "default",
    vae_name: str = "qwen_image_vae.safetensors",
    loras: list[dict[str, Any]] | None = None,
    mode: str = "t2i",  # "t2i" | "i2i" | "inpaint"
    denoise: float = 0.65,
    mask_expand: int = 8,
    uploaded_image_name: str = "",
    uploaded_mask_name: str = "",
    vae_tiled: bool = False,
    flow_shift: float | None = None,
    moss_skip_neg_layer: int | None = 22,
    moss_edit_backend: str = "none",  # "native" | "ostris_edit" | "none"
    moss_edit_format: str = "ai-toolkit",
    moss_kv_cache: bool = True,
    moss_image_strength: float = 1.0,
    uploaded_moss_refs: list[tuple[Any, ...]] | None = None,
    available_nodes: set[str] | None = None,
    source_panel_path: str = "",
    source_image_bytes: bytes | None = None,
    moss_structure_retry: bool = False,
    moss_depth_control_lora: str = "",
    moss_depth_strength: float | None = None,
    moss_depth_end: float | None = None,
    anima_lllite_model: str = "",
    is_monochrome: bool = False,
    moss_commercial_redraw: bool = False,
) -> dict[str, Any]:
    """Construct a ComfyUI API workflow supporting Anima, MOSS-Image (v0.49 native CharRef + SLG + AuraFlow), Flux, SDXL, Custom, LoRAs, I2I, and Inpaint."""
    if negative:
        _seen_neg: set[str] = set()
        _dedup_neg: list[str] = []
        for _tok in str(negative).split(","):
            _clean = _tok.strip()
            if not _clean:
                continue
            _key = re.sub(r"\s+", " ", _clean.lower())
            if _key not in _seen_neg:
                _seen_neg.add(_key)
                _dedup_neg.append(_clean)
        negative = ", ".join(_dedup_neg)
    arch = (architecture or "anima").lower()
    if source_panel_path:
        mode = "inpaint" if mode == "inpaint" else "i2i"
    if mode in ("i2i", "inpaint") and not uploaded_image_name:
        raise ValueError("Source-conditioned generation requires an uploaded image")
    if mode == "inpaint" and not uploaded_mask_name:
        raise ValueError("Inpaint requires an uploaded mask")
    use_moss_source_edit = bool(
        arch == "moss_image"
        and source_panel_path
        and mode == "i2i"
        and moss_edit_backend == "native"
        and uploaded_moss_refs
        and any(len(r) >= 2 and r[1] == "source" for r in uploaded_moss_refs)
    )
    if source_panel_path and mode == "i2i" and not use_moss_source_edit:
        denoise = max(0.05, min(0.68, float(denoise)))
    nodes = available_nodes or set()
    use_depth = (
        arch == "moss_image"
        and mode == "i2i"
        and not use_moss_source_edit
        and bool(moss_depth_control_lora)
        and {"MOSSImageControl", "DepthAnythingV2Preprocessor"} <= nodes
    )
    if use_depth:
        loras = [l for l in loras or [] if l.get("name") != moss_depth_control_lora]
        loras.append({
            "name": moss_depth_control_lora,
            "strength": 0.88 if moss_commercial_redraw else 1.0,
        })
    is_sdxl = arch == "sdxl" or (
        arch in ("auto", "custom")
        and "anima" not in model_name.lower()
        and "moss" not in model_name.lower()
        and "flux" not in model_name.lower()
        and any(k in model_name.lower() for k in ("sdxl", "illustrious", "pony", "max2eps", "xl"))
    )
    wf: dict[str, Any] = {}
    if is_sdxl:
        wf["1"] = {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": model_name}}
        model_ref: list[Any] = ["1", 0]
        clip_ref: list[Any] = ["1", 1]
        vae_ref: list[Any] = ["1", 2]
    else:
        resolved_clip_type = clip_type
        if not resolved_clip_type:
            if arch == "moss_image":
                resolved_clip_type = "moss_image"
            elif arch == "flux":
                resolved_clip_type = "flux"
            else:
                resolved_clip_type = "qwen_image"
        resolved_clip_name = clip_name or (
            "qwen3.5_9b_int8_convrot.safetensors" if arch == "moss_image" else "qwen_3_06b_base.safetensors"
        )
        resolved_vae_name = vae_name or (
            "flux2-vae.safetensors" if arch == "moss_image" else "qwen_image_vae.safetensors"
        )
        resolved_clip_device = clip_device if clip_device in ("default", "cpu") else "default"
        wf["1"] = {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": model_name or DEFAULT_ANIMA_MODEL, "weight_dtype": "default"},
            "_meta": {"title": f"MangaFlowStudio ({arch})"},
        }
        wf["2"] = {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": resolved_clip_name, "type": resolved_clip_type, "device": resolved_clip_device},
        }
        wf["3"] = {"class_type": "VAELoader", "inputs": {"vae_name": resolved_vae_name}}
        model_ref = ["1", 0]
        clip_ref = ["2", 0]
        vae_ref = ["3", 0]

    # Stack LoRAs cleanly (LoraLoaderModelOnly for Anima/MOSS/Flux to protect CLIP; LoraLoader for SDXL)
    for idx, lora in enumerate(loras or []):
        if not isinstance(lora, dict):
            continue
        if lora.get("enabled", True) is False:
            continue
        lname = str(lora.get("name") or "").strip()
        strength = float(lora.get("strength", 0.7))
        if not lname or abs(strength) < 1e-4:
            continue
        lid = f"lora_{idx}"
        if is_sdxl:
            wf[lid] = {
                "class_type": "LoraLoader",
                "inputs": {
                    "model": model_ref,
                    "clip": clip_ref,
                    "lora_name": lname,
                    "strength_model": strength,
                    "strength_clip": strength,
                },
            }
            model_ref = [lid, 0]
            clip_ref = [lid, 1]
        else:
            wf[lid] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {"model": model_ref, "lora_name": lname, "strength_model": strength},
            }
            model_ref = [lid, 0]

    # MOSS-Image flow shift (ModelSamplingAuraFlow 5.0) & negative Skip-Layer Guidance (layer 22; skip on Moss-Image-Edit!)
    nodes_avail = available_nodes
    if arch == "moss_image":
        eff_shift = (4.5 if use_moss_source_edit else 5.0) if flow_shift is None else float(flow_shift)
        if nodes_avail is not None and "ModelSamplingAuraFlow" in nodes_avail:
            wf["moss_shift"] = {
                "class_type": "ModelSamplingAuraFlow",
                "inputs": {"model": model_ref, "shift": eff_shift},
            }
            model_ref = ["moss_shift", 0]
        if (
            not use_moss_source_edit
            and moss_skip_neg_layer is not None
            and nodes_avail is not None
            and "SkipLayerGuidanceDiTSimple" in nodes_avail
        ):
            wf["moss_slg"] = {
                "class_type": "SkipLayerGuidanceDiTSimple",
                "inputs": {
                    "model": model_ref,
                    "double_layers": "",
                    "single_layers": str(int(moss_skip_neg_layer)),
                    "start_percent": 0.0,
                    "end_percent": 1.0,
                },
            }
            model_ref = ["moss_slg", 0]

    align = 16 if arch == "moss_image" else 8
    w = max(256, int(round(width / align) * align))
    h = max(256, int(round(height / align) * align))

    scaled_source = None
    moss_refs = list(uploaded_moss_refs or [])
    if arch == "moss_image" and moss_refs and moss_edit_backend == "native":
        can_scale = nodes_avail is None or "FluxKontextImageScale" in nodes_avail
        img_inputs: dict[str, list[Any]] = {}
        # Lift cap to 4 resolution-weighted multi-refs (CharRef 1..2 @ ~1MP, Style Anchor @ 512px, Scene Chain @ 384px)!
        for r_idx, ref_tuple in enumerate(moss_refs[:4]):
            up_name = str(ref_tuple[0])
            ref_role = str(ref_tuple[1]) if len(ref_tuple) >= 2 else ""
            target_scale_px = int(ref_tuple[3]) if len(ref_tuple) >= 4 and ref_tuple[3] else 0
            lid = f"moss_ref_load_{r_idx}"
            wf[lid] = {"class_type": "LoadImage", "inputs": {"image": up_name}}
            ref_out: list[Any] = [lid, 0]
            if use_moss_source_edit and ref_role == "source":
                # Moss-Image-Edit RoPE requires exact 1:1 token-grid match between source image_0 and target latent (w, h)!
                sid = f"moss_ref_scale_{r_idx}"
                wf[sid] = {
                    "class_type": "ImageScale",
                    "inputs": {
                        "image": [lid, 0],
                        "upscale_method": "lanczos",
                        "width": w,
                        "height": h,
                        "crop": "disabled",
                    },
                }
                ref_out = scaled_source = [sid, 0]
            elif target_scale_px > 0:
                sid = f"moss_ref_scale_{r_idx}"
                wf[sid] = {
                    "class_type": "ImageScale",
                    "inputs": {
                        "image": [lid, 0],
                        "upscale_method": "lanczos",
                        "width": target_scale_px,
                        "height": target_scale_px,
                        "crop": "center",
                    },
                }
                ref_out = [sid, 0]
            elif can_scale:
                sid = f"moss_ref_scale_{r_idx}"
                wf[sid] = {"class_type": "FluxKontextImageScale", "inputs": {"image": [lid, 0]}}
                ref_out = [sid, 0]
            img_inputs[f"images.image_{r_idx}"] = ref_out
        wf["4"] = {
            "class_type": "TextEncodeMOSSImageEdit",
            "inputs": {
                "clip": clip_ref,
                "vae": vae_ref,
                "prompt": prompt,
                "edit_format": moss_edit_format,
                "image_strength": float(moss_image_strength),
                **img_inputs,
            },
        }
        if moss_edit_format == "Moss-Image-Edit":
            # Moss-Image-Edit (vision=False): use text-only CLIPTextEncode (NO `images` / NO `ref_kv`)
            # so CFG never subtracts Picture 1's spatial `ref_kv` out, while still applying concise
            # negative text suppression (against rough sketches, baked katakana, corner boxes, washout)!
            wf["5"] = {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": clip_ref}}
        else:
            wf["5"] = {
                "class_type": "TextEncodeMOSSImageEdit",
                "inputs": {
                    "clip": clip_ref,
                    "vae": vae_ref,
                    "prompt": negative,
                    "edit_format": moss_edit_format,
                    "image_strength": float(moss_image_strength),
                    **img_inputs,
                },
            }
    elif arch == "moss_image" and moss_refs and moss_edit_backend == "ostris_edit":
        wf["moss_ostris_patch"] = {
            "class_type": "MOSSImageOstrisEditModelPatch",
            "inputs": {"model": model_ref, "kv_cache": bool(moss_kv_cache)},
        }
        model_ref = ["moss_ostris_patch", 0]
        enc_in: dict[str, Any] = {"clip": clip_ref, "vae": vae_ref, "prompt": prompt}
        for r_idx, ref_tuple in enumerate(moss_refs[:3], start=1):
            up_name = str(ref_tuple[0])
            lid = f"moss_ref_load_{r_idx}"
            wf[lid] = {"class_type": "LoadImage", "inputs": {"image": up_name}}
            enc_in[f"image{r_idx}"] = [lid, 0]
        wf["4"] = {"class_type": "TextEncodeMOSSImageOstrisEdit", "inputs": enc_in}
        wf["5"] = {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": clip_ref}}
    else:
        wf["4"] = {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": clip_ref}}
        wf["5"] = {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": clip_ref}}

    if mode in ("i2i", "inpaint") and uploaded_image_name and not use_moss_source_edit:
        wf["10"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_image_name}}
        wf["11"] = {
            "class_type": "ImageScale",
            "inputs": {"image": ["10", 0], "upscale_method": "lanczos", "width": w, "height": h, "crop": "disabled"},
        }
        if use_depth and moss_commercial_redraw and mode == "i2i":
            # Commercial rough-sketch redraw via DepthControl: feed source strictly to DepthAnythingV2,
            # while starting the sampler from pure EmptyFlux2LatentImage (denoise=1.0) so rough sketch pixels
            # never leak into the rendered anime lineart!
            wf["6"] = {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}}
            latent_ref = ["6", 0]
            eff_denoise = 1.0
        else:
            if vae_tiled:
                wf["6"] = {
                    "class_type": "VAEEncodeTiled",
                    "inputs": {
                        "pixels": ["11", 0],
                        "vae": vae_ref,
                        "tile_size": 512,
                        "overlap": 64,
                        "temporal_size": 64,
                        "temporal_overlap": 8,
                    },
                }
            else:
                wf["6"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["11", 0], "vae": vae_ref}}
            latent_ref = ["6", 0]

            if mode == "inpaint" and uploaded_mask_name:
                wf["12"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_mask_name}}
                wf["13"] = {
                    "class_type": "ImageScale",
                    "inputs": {"image": ["12", 0], "upscale_method": "nearest-exact", "width": w, "height": h, "crop": "disabled"},
                }
                wf["14"] = {"class_type": "ImageToMask", "inputs": {"image": ["13", 0], "channel": "red"}}
                exp_px = max(0, min(64, int(mask_expand)))
                if exp_px > 0:
                    wf["15"] = {
                        "class_type": "GrowMask",
                        "inputs": {"mask": ["14", 0], "expand": exp_px, "tapered_corners": True},
                    }
                    mask_ref: list[Any] = ["15", 0]
                else:
                    mask_ref = ["14", 0]
                wf["16"] = {
                    "class_type": "SetLatentNoiseMask",
                    "inputs": {"samples": latent_ref, "mask": mask_ref},
                }
                latent_ref = ["16", 0]
            eff_denoise = max(0.05, min(1.0, float(denoise)))
    elif (
        scaled_source is not None
        and not moss_commercial_redraw
        and (moss_structure_retry or _sparse_manga_source(source_image_bytes or source_panel_path))
    ):
        # Share the exact token grid used by TextEncodeMOSSImageEdit (only for exact-lineart colorize,
        # NEVER for rough-sketch commercial redraw where EmptyFlux2LatentImage is needed to redraw lineart!).
        wf["6"] = {"class_type": "VAEEncode", "inputs": {"pixels": scaled_source, "vae": vae_ref}}
        latent_ref = ["6", 0]
        eff_denoise = 0.72 if moss_structure_retry else 0.78
    else:
        latent_cls = "EmptyFlux2LatentImage" if arch == "moss_image" else "EmptyLatentImage"
        wf["6"] = {"class_type": latent_cls, "inputs": {"width": w, "height": h, "batch_size": 1}}
        latent_ref = ["6", 0]
        eff_denoise = 1.0

    # Keep the VAE source latent even when an optional control node is active.
    # The same scaled image feeds both branches, without a second center crop.
    positive, negative_ref = ["4", 0], ["5", 0]
    if use_depth:
        wf["depth"] = {
            "class_type": "DepthAnythingV2Preprocessor",
            "inputs": {"image": ["11", 0], "resolution": max(w, h),
                       "ckpt_name": "depth_anything_v2_vitl.pth"},
        }
        wf["depth_scale"] = {
            "class_type": "ImageScale",
            "inputs": {**wf["11"]["inputs"], "image": ["depth", 0]},
        }
        eff_depth_str = (
            float(moss_depth_strength)
            if moss_depth_strength is not None
            else (0.50 if moss_commercial_redraw else 0.85)
        )
        eff_depth_end = (
            float(moss_depth_end)
            if moss_depth_end is not None
            else (0.52 if moss_commercial_redraw else 0.78)
        )
        wf["depth_control"] = {
            "class_type": "MOSSImageControl",
            "inputs": {"positive": positive, "negative": negative_ref, "vae": vae_ref,
                       "depth_map": ["depth_scale", 0], "strength": eff_depth_str,
                       "start_percent": 0.0, "end_percent": eff_depth_end},
        }
        positive, negative_ref = ["depth_control", 0], ["depth_control", 1]
        eff_denoise = 1.0 if moss_commercial_redraw else max(eff_denoise, 0.72)
    if arch == "anima" and mode == "i2i" and anima_lllite_model:
        ctrl = {"model": model_ref, "image": ["11", 0], "strength": 0.8,
                "start_percent": 0.0, "end_percent": 0.9}
        if "AnimaLLLiteApply_sdscripts" in nodes:
            wf["lllite"] = {
                "class_type": "AnimaLLLiteApply_sdscripts",
                "inputs": {**ctrl, "lllite_name": anima_lllite_model, "preserve_wrapper": True},
            }
        elif {"AnimaLLLiteApply", "ModelPatchLoader"} <= nodes:
            wf["patch"] = {"class_type": "ModelPatchLoader", "inputs": {"name": anima_lllite_model}}
            wf["lllite"] = {
                "class_type": "AnimaLLLiteApply",
                "inputs": {**ctrl, "model_patch": ["patch", 0]},
            }
        if "lllite" in wf:
            model_ref = ["lllite", 0]
    wf["7"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "positive": positive,
            "negative": negative_ref,
            "latent_image": latent_ref,
            "seed": seed,
            "steps": max(1, min(100, int(steps))),
            "cfg": max(0.5, min(30.0, float(cfg))),
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "denoise": eff_denoise,
        },
    }
    if vae_tiled:
        wf["8"] = {
            "class_type": "VAEDecodeTiled",
            "inputs": {
                "samples": ["7", 0],
                "vae": vae_ref,
                "tile_size": 512,
                "overlap": 64,
                "temporal_size": 64,
                "temporal_overlap": 8,
            },
        }
    else:
        wf["8"] = {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": vae_ref}}
    wf["9"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["8", 0], "filename_prefix": "mangaflow_studio/panel"},
    }
    return wf


async def _comfy_upload_bytes(session: aiohttp.ClientSession, comfy_url: str, img_bytes: bytes, filename: str) -> str:
    base = comfy_url.rstrip("/")
    form = aiohttp.FormData()
    form.add_field("image", img_bytes, filename=filename, content_type="image/png")
    form.add_field("overwrite", "true")
    try:
        async with session.post(f"{base}/upload/image", data=form) as resp:
            if resp.status >= 400:
                raise RuntimeError(f"ComfyUI upload failed ({resp.status}): {(await resp.text())[:300]}")
            data = await resp.json()
            return str(data.get("name") or filename)
    except (aiohttp.ClientConnectorError, aiohttp.ClientOSError, ConnectionError, OSError) as exc:
        raise ComfyConnectionError(
            f"ComfyUI 本地服务未连接 ({base})，请先启动 ComfyUI，或切换到「外部生图 API」继续创作。"
        ) from exc


def _extract_comfy_combo_options(input_def: Any) -> list[str]:
    """Parse both legacy ComfyUI `[[...]]` and v0.49+ `['COMBO', {'options': [...]}]` definitions."""
    if isinstance(input_def, list) and input_def:
        if isinstance(input_def[0], list):
            return [str(x) for x in input_def[0]]
        if input_def[0] == "COMBO" and len(input_def) > 1 and isinstance(input_def[1], dict):
            opts = input_def[1].get("options")
            if isinstance(opts, list):
                return [str(x) for x in opts]
    return []


def _match_comfy_lora_name(requested: str, available_loras: set[str], loras_probed: bool) -> str | None:
    """Resolve a requested LoRA against ComfyUI's live LoRA list (handles Windows `\\` vs POSIX `/` and `-ComfyUI` suffix)."""
    req = str(requested or "").strip()
    if not req:
        return None
    if not loras_probed:
        return req
    if not available_loras:
        return None
    from mangaflow.providers.comfyui import resolve_comfyui_lora_name

    return resolve_comfyui_lora_name(req, sorted(available_loras))


async def _probe_comfy_moss_nodes(session: aiohttp.ClientSession, base: str) -> tuple[set[str], set[str], bool]:
    """Lightweight probe of MOSS-Image native nodes and available LoRAs on the target ComfyUI server."""
    found_nodes: set[str] = set()
    available_loras: set[str] = set()
    loras_probed = False
    timeout = aiohttp.ClientTimeout(total=4)
    for node_name in (
        "ModelSamplingAuraFlow",
        "SkipLayerGuidanceDiTSimple",
        "TextEncodeMOSSImageEdit",
        "FluxKontextImageScale",
        "TextEncodeMOSSImageOstrisEdit",
        "MOSSImageOstrisEditModelPatch",
        "MOSSImageControl",
        "DepthAnythingV2Preprocessor",
    ):
        try:
            async with session.get(f"{base}/object_info/{node_name}", timeout=timeout) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    if isinstance(data, dict) and node_name in data:
                        found_nodes.add(node_name)
        except Exception:
            continue
    try:
        async with session.get(f"{base}/object_info/LoraLoaderModelOnly", timeout=timeout) as resp:
            if resp.status == 200:
                data = await resp.json()
                node_def = data.get("LoraLoaderModelOnly") if isinstance(data, dict) else None
                if isinstance(node_def, dict):
                    loras_probed = True
                    req = node_def.get("input", {}).get("required", {})
                    opts = _extract_comfy_combo_options(req.get("lora_name"))
                    available_loras = set(opts)
    except Exception:
        pass
    return found_nodes, available_loras, loras_probed


async def _probe_anima_control(
    session: aiohttp.ClientSession, base: str, requested: str,
) -> tuple[set[str], str]:
    """Select an installed LLLite model for the node that actually exposes it."""
    async def definition(name: str) -> dict[str, Any] | None:
        try:
            async with session.get(f"{base}/object_info/{name}", timeout=aiohttp.ClientTimeout(total=4)) as response:
                if response.status == 200:
                    return (await response.json()).get(name)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, AttributeError):
            pass
        return None

    for node, field in (("AnimaLLLiteApply_sdscripts", "lllite_name"), ("ModelPatchLoader", "name")):
        spec = await definition(node)
        if not spec:
            continue
        options = _extract_comfy_combo_options(spec.get("input", {}).get("required", {}).get(field))
        name = _match_comfy_lora_name(requested, set(options), bool(options))
        if not name and not requested:
            name = next((v for v in options if "anima" in v.lower() and "lllite" in v.lower()), "")
        if name:
            if node == "ModelPatchLoader":
                if await definition("AnimaLLLiteApply") is None:
                    continue
                return {node, "AnimaLLLiteApply"}, name
            return {node}, name
    return set(), ""


def is_monochrome_panel(style: dict[str, Any], page: dict[str, Any], metadata: dict[str, Any]) -> bool:
    """A page-level color exception (e.g. a color frontispiece) wins over the book."""
    override = page.get("color_mode_override")
    if override:
        return override == "monochrome"
    if metadata.get("redraw_mode") == "bw_remaster_hd":
        return True
    if style.get("color_mode"):
        return style["color_mode"] == "monochrome"
    return style.get("preset") in ("monochrome_seinen", "shonen_action_ink", "bw_remaster_hd")


def normalize_panel_output(raw: bytes, monochrome: bool) -> bytes:
    if not monochrome:
        return raw
    from mangaflow.postprocess.ink_normalize import normalize_monochrome_image

    buf = io.BytesIO()
    with Image.open(io.BytesIO(raw)) as image:
        normalize_monochrome_image(image).save(buf, format="PNG")
    return buf.getvalue()


def bind_panel_source(
    project_dir: Path, manifest: dict[str, Any], page: dict[str, Any], panel: dict[str, Any],
    params: dict[str, Any], *, denoise_override: float | None = None,
) -> bytes | None:
    """Resolve the binding fail-closed for first render, page jobs and single-panel retries."""
    meta = manifest.get("metadata") or {}
    params["monochrome"] = is_monochrome_panel(manifest.get("style") or {}, page, meta)
    params["studio_visual"] = True
    binding = (meta.get("source_panels") or {}).get(panel["id"]) or {}
    raw_path = panel.get("source_panel_path") or panel.get("redraw_source_path") or binding.get("source_panel_path")
    if not raw_path and manifest.get("mode") not in ("manga2manga", "comic_to_manga"):
        return None
    source = resolve_project_asset(project_dir, raw_path)
    if not source:
        raise FileNotFoundError(f"Missing redraw source for {panel['id']}. Replan or restore the source crop.")
    denoise = denoise_override if denoise_override is not None else panel.get("redraw_denoise", 0.6)
    eff_rm = str(meta.get("redraw_mode_id") or meta.get("redraw_mode") or "")
    params.update(source_panel_path=str(source), mode="i2i", denoise=max(0.05, min(0.68, float(denoise))))
    if eff_rm and not params.get("redraw_mode_id"):
        params["redraw_mode_id"] = eff_rm
    if binding.get("source_panel_path") and Path(binding["source_panel_path"]).name == source.name:
        return source.read_bytes()
    # Imported and older projects can point directly at the untreated crop.
    return clean_redraw_source(source, redraw_mode=eff_rm)


async def _submit_comfyui_workflow_and_wait(
    session: aiohttp.ClientSession,
    base: str,
    wf: dict[str, Any],
    *,
    timeout_seconds: float = 600.0,
    on_progress: ProgressCallback | None = None,
) -> bytes:
    """Submit a ComfyUI API workflow, track live WS progress, and return output PNG bytes."""
    client_id = uuid.uuid4().hex
    ws_url = base.replace("https://", "wss://").replace("http://", "ws://") + f"/ws?clientId={client_id}"

    ws_conn = None
    try:
        ws_conn = await session.ws_connect(ws_url, heartbeat=25, timeout=aiohttp.ClientWSTimeout(ws_close=15))
    except Exception:
        ws_conn = None

    try:
        try:
            async with session.post(f"{base}/prompt", json={"prompt": wf, "client_id": client_id}) as resp:
                if resp.status >= 400:
                    raise RuntimeError(f"ComfyUI /prompt rejected ({resp.status}): {(await resp.text())[:400]}")
                pdata = await resp.json()
                prompt_id = str(pdata.get("prompt_id") or "")
                if not prompt_id:
                    raise RuntimeError(f"ComfyUI returned no prompt_id: {pdata}")
        except (aiohttp.ClientConnectorError, aiohttp.ClientOSError, ConnectionError, OSError) as exc:
            raise ComfyConnectionError(
                f"ComfyUI 本地服务未连接 ({base})，请先启动 ComfyUI，或切换到「外部生图 API」继续创作。"
            ) from exc

        done = False
        deadline = time.monotonic() + float(timeout_seconds)
        if ws_conn is not None:
            while time.monotonic() < deadline and not done:
                try:
                    msg = await ws_conn.receive(timeout=2.0)
                except asyncio.TimeoutError:
                    async with session.get(f"{base}/history/{prompt_id}") as hr:
                        if hr.status == 200:
                            hdata = await hr.json()
                            if prompt_id in hdata:
                                done = True
                                break
                    continue
                if msg.type == aiohttp.WSMsgType.TEXT:
                    evt = json.loads(msg.data)
                    etype = evt.get("type")
                    edata = evt.get("data") or {}
                    if etype == "progress" and edata.get("prompt_id") in (None, prompt_id):
                        val = int(edata.get("value") or 0)
                        mx = max(1, int(edata.get("max") or 1))
                        if on_progress:
                            await on_progress({"step": val, "max_steps": mx, "pct": int(round(100 * val / mx))})
                    elif etype == "execution_error" and edata.get("prompt_id") == prompt_id:
                        raise RuntimeError(f"ComfyUI execution error: {edata.get('exception_message') or edata}")
                    elif etype == "executing" and edata.get("prompt_id") == prompt_id and edata.get("node") is None:
                        done = True
                        break
                elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    break

        while time.monotonic() < deadline:
            async with session.get(f"{base}/history/{prompt_id}") as hr:
                if hr.status == 200:
                    hdata = await hr.json()
                    if prompt_id in hdata:
                        outputs = hdata[prompt_id].get("outputs") or {}
                        for node_out in outputs.values():
                            imgs = node_out.get("images") or []
                            if imgs:
                                img_info = imgs[0]
                                params_q = {
                                    "filename": img_info["filename"],
                                    "subfolder": img_info.get("subfolder", ""),
                                    "type": img_info.get("type", "output"),
                                }
                                async with session.get(f"{base}/view", params=params_q) as vr:
                                    vr.raise_for_status()
                                    return await vr.read()
                        raise RuntimeError(f"ComfyUI finished prompt {prompt_id} with no image output")
            await asyncio.sleep(0.5)
        raise TimeoutError(f"ComfyUI generation timed out for prompt_id={prompt_id}")
    finally:
        if ws_conn is not None and not ws_conn.closed:
            await ws_conn.close()


async def run_comfyui_bg_dedetail(
    session: aiohttp.ClientSession,
    comfy_url: str,
    src_png_bytes: bytes,
    params: dict[str, Any] | None = None,
    *,
    on_progress: ProgressCallback | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Background-only de-detailing with BiRefNet character foreground protection (pixel-lossless character restore).

    Pipeline:
      1. ComfyUI native `LoadBackgroundRemovalModel("birefnet.safetensors")` + `RemoveBackground` + `GrowMask`
         extracts character foreground mask.
      2. Immediately calls `POST /free {"unload_models": true, "free_memory": true}` to fully unload BiRefNet VRAM.
      3. Computes foreground ratio safely (Pillow 12+ histogram); skips pure scenery (<2%) or extreme close-ups (>94%).
      4. Feathers foreground alpha (`fg_soft`) and inverts to background mask (`bg_soft`).
      5. Repaints ONLY `bg_soft` via MOSS-Image `VAEEncode` + `SetLatentNoiseMask` (Detail Tweaker negative weight
         + optional painterly LoRA; missing LoRAs are safely ignored without crashing).
      6. Composites original foreground pixels back losslessly via `Image.composite(im_fg, im_bg, fg_soft)`.
    """
    t0 = time.monotonic()
    cfg_in = {**DEFAULT_BG_DEDETAIL_SETTINGS, **(params or {})}
    base = comfy_url.rstrip("/")

    im_fg = Image.open(io.BytesIO(src_png_bytes)).convert("RGB")
    orig_w, orig_h = im_fg.size

    bg_denoise = max(0.05, min(0.95, float(cfg_in.get("bg_dedetail_denoise") if cfg_in.get("bg_dedetail_denoise") is not None else 0.68)))
    tweaker_lora = str(cfg_in.get("bg_dedetail_tweaker_lora") if cfg_in.get("bg_dedetail_tweaker_lora") is not None else DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_tweaker_lora"]).strip()
    tweaker_strength = float(cfg_in.get("bg_dedetail_tweaker_strength") if cfg_in.get("bg_dedetail_tweaker_strength") is not None else -0.95)
    style_lora = str(cfg_in.get("bg_dedetail_style_lora") if cfg_in.get("bg_dedetail_style_lora") is not None else DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_style_lora"]).strip()
    style_strength = float(cfg_in.get("bg_dedetail_style_strength") if cfg_in.get("bg_dedetail_style_strength") is not None else 0.50)
    fg_expand = max(0, min(64, int(cfg_in.get("bg_dedetail_fg_expand") if cfg_in.get("bg_dedetail_fg_expand") is not None else 8)))
    feather = max(0.0, min(48.0, float(cfg_in.get("bg_dedetail_feather") if cfg_in.get("bg_dedetail_feather") is not None else 6.0)))
    steps = max(4, min(60, int(cfg_in.get("bg_dedetail_steps") if cfg_in.get("bg_dedetail_steps") is not None else 18)))
    cfg_scale = max(0.5, min(15.0, float(cfg_in.get("bg_dedetail_cfg") if cfg_in.get("bg_dedetail_cfg") is not None else 2.4)))
    flow_shift = float(cfg_in.get("bg_dedetail_flow_shift") if cfg_in.get("bg_dedetail_flow_shift") is not None else 4.5)
    bg_prompt = str(cfg_in.get("bg_dedetail_prompt") or "").strip() or DEFAULT_BG_DEDETAIL_PROMPT
    birefnet_model = str(cfg_in.get("bg_dedetail_birefnet_model") or "birefnet.safetensors").strip()

    seed_raw = cfg_in.get("bg_dedetail_seed")
    if seed_raw is None:
        seed_raw = cfg_in.get("seed", -1)
    seed = int(seed_raw) if seed_raw is not None else -1
    if seed < 0:
        seed = random.randint(1, 2**31 - 1)

    # Probe BiRefNet model dropdown so exact installed filename is matched when available
    try:
        async with session.get(f"{base}/object_info/LoadBackgroundRemovalModel", timeout=aiohttp.ClientTimeout(total=4)) as resp:
            if resp.status == 200:
                bdata = await resp.json()
                bnode = bdata.get("LoadBackgroundRemovalModel") if isinstance(bdata, dict) else None
                if isinstance(bnode, dict):
                    bopts = _extract_comfy_combo_options(bnode.get("input", {}).get("required", {}).get("bg_removal_name"))
                    if bopts and birefnet_model not in bopts:
                        bmatch = next((o for o in bopts if "birefnet" in o.lower()), bopts[0])
                        birefnet_model = bmatch
    except Exception:
        pass

    # Pass 1: Upload source PNG & run native ComfyUI BiRefNet foreground segmentation
    uploaded_src = await _comfy_upload_bytes(session, base, src_png_bytes, f"mf_bgdd_src_{uuid.uuid4().hex[:8]}.png")
    wf_mask: dict[str, Any] = {
        "1": {
            "class_type": "LoadBackgroundRemovalModel",
            "inputs": {"bg_removal_name": birefnet_model},
        },
        "2": {
            "class_type": "LoadImage",
            "inputs": {"image": uploaded_src},
        },
        "3": {
            "class_type": "RemoveBackground",
            "inputs": {
                "bg_removal_model": ["1", 0],
                "image": ["2", 0],
                "resolution": 1024,
            },
        },
        "4": {
            "class_type": "GrowMask",
            "inputs": {
                "mask": ["3", 0],
                "expand": fg_expand,
                "tapered_corners": True,
            },
        },
        "5": {
            "class_type": "MaskToImage",
            "inputs": {"mask": ["4", 0]},
        },
        "9": {
            "class_type": "SaveImage",
            "inputs": {"images": ["5", 0], "filename_prefix": "mangaflow_studio/bg_dedetail_mask"},
        },
    }
    mask_png_bytes = await _submit_comfyui_workflow_and_wait(
        session,
        base,
        wf_mask,
        timeout_seconds=float(cfg_in.get("timeout_seconds") or 180.0),
    )

    # CRITICAL VRAM HYGIENE: unload BiRefNet cleanly BEFORE loading MOSS-Image Pass 2!
    try:
        async with session.post(
            f"{base}/free",
            json={"unload_models": True, "free_memory": True},
            timeout=aiohttp.ClientTimeout(total=8),
        ) as _free_resp:
            await _free_resp.read()
    except Exception as exc:
        LOGGER.warning("ComfyUI /free unload after BiRefNet failed (continuing): %s", exc)

    # Pillow 12+ compatible foreground mask analysis (histogram -> zero DeprecationWarning)
    fg_raw = Image.open(io.BytesIO(mask_png_bytes)).convert("L")
    if fg_raw.size != (orig_w, orig_h):
        fg_raw = fg_raw.resize((orig_w, orig_h), Image.Resampling.BILINEAR)
    hist = fg_raw.histogram()
    total_px = max(1, sum(hist))
    fg_ratio = sum(hist[128:]) / float(total_px)

    if fg_ratio < 0.02:
        return src_png_bytes, {
            "fg_ratio": round(fg_ratio, 4),
            "skipped": True,
            "skip_reason": "foreground_too_small",
            "message": f"未检测到明显前景角色（前景占比 {fg_ratio:.1%} < 2%），已跳过以免破坏纯风景画面。",
            "seed": seed,
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
    if fg_ratio > 0.94:
        return src_png_bytes, {
            "fg_ratio": round(fg_ratio, 4),
            "skipped": True,
            "skip_reason": "foreground_too_large",
            "message": f"前景角色占比过高（{fg_ratio:.1%} > 94%，疑似全屏大特写），已跳过以免影响人物主体。",
            "seed": seed,
            "elapsed_s": round(time.monotonic() - t0, 2),
        }

    # Opaque-Core Anti-Ghosting BiRefNet Guard (permanently blocks backlit white-dress semi-transparency like `p22_3`!)
    sb_cfg = cfg_in.get("style_bible") if isinstance(cfg_in.get("style_bible"), dict) else {}
    opaque_core_guard = bool(
        cfg_in.get("opaque_core_birefnet_guard")
        if cfg_in.get("opaque_core_birefnet_guard") is not None
        else sb_cfg.get("opaque_core_birefnet_guard", True)
    )
    mid_alpha_ratio = 0.0
    if opaque_core_guard:
        from .style_lock import harden_birefnet_fg_alpha

        fg_soft, bg_soft, alpha_diag = harden_birefnet_fg_alpha(fg_raw, feather_px=min(3.0, feather))
        mid_alpha_ratio = float(alpha_diag.get("mid_alpha_ratio") or 0.0)
        if bool(alpha_diag.get("confidence_collapsed")):
            return src_png_bytes, {
                "fg_ratio": round(fg_ratio, 4),
                "mid_alpha_ratio": round(mid_alpha_ratio, 4),
                "skipped": True,
                "skip_reason": "birefnet_low_confidence_backlit_subject",
                "message": (
                    f"检测到逆光/白衣主体 BiRefNet 半透明置信度偏低（过渡区占比 {mid_alpha_ratio:.1%} > 28%），"
                    "已自动跳过背景降细节并保留 100% 实心前景原画，防止人物穿透变透明。"
                ),
                "seed": seed,
                "elapsed_s": round(time.monotonic() - t0, 2),
            }
    else:
        fg_soft = fg_raw.filter(ImageFilter.GaussianBlur(radius=feather)) if feather > 0 else fg_raw
        bg_soft = fg_soft.point(lambda p: 255 - p)

    bg_mask_buf = io.BytesIO()
    bg_soft.save(bg_mask_buf, format="PNG")
    uploaded_bg_mask = await _comfy_upload_bytes(
        session, base, bg_mask_buf.getvalue(), f"mf_bgdd_bgmask_{uuid.uuid4().hex[:8]}.png"
    )

    # Probe MOSS nodes & available LoRAs; safely skip missing LoRAs instead of crashing
    found_nodes, avail_loras, loras_probed = await _probe_comfy_moss_nodes(session, base)
    bg_loras: list[dict[str, Any]] = []
    applied_loras: list[str] = []
    missing_loras: list[str] = []

    if tweaker_lora and abs(tweaker_strength) >= 1e-4:
        matched_tw = _match_comfy_lora_name(tweaker_lora, avail_loras, loras_probed)
        if matched_tw:
            bg_loras.append({"name": matched_tw, "strength": tweaker_strength, "enabled": True})
            applied_loras.append(f"{matched_tw}@{tweaker_strength:.2f}")
        else:
            missing_loras.append(tweaker_lora)
            LOGGER.warning("bg_dedetail tweaker LoRA not found in ComfyUI (skipping): %s", tweaker_lora)

    if style_lora and abs(style_strength) >= 1e-4:
        matched_st = _match_comfy_lora_name(style_lora, avail_loras, loras_probed)
        if matched_st:
            bg_loras.append({"name": matched_st, "strength": style_strength, "enabled": True})
            applied_loras.append(f"{matched_st}@{style_strength:.2f}")
        else:
            missing_loras.append(style_lora)
            LOGGER.warning("bg_dedetail style LoRA not found in ComfyUI (skipping): %s", style_lora)

    raw_model = str(cfg_in.get("bg_dedetail_model") or cfg_in.get("model") or "")
    moss_model = raw_model if "moss" in raw_model.lower() else DEFAULT_MOSS_MODEL
    raw_clip = str(cfg_in.get("clip_name") or "")
    moss_clip = raw_clip if "qwen3.5" in raw_clip.lower() else "qwen3.5_9b_int8_convrot.safetensors"
    raw_vae = str(cfg_in.get("vae_name") or "")
    moss_vae = raw_vae if "flux2" in raw_vae.lower() else "flux2-vae.safetensors"

    # Pass 2: MOSS-Image background-only repaint using SetLatentNoiseMask (`mask_expand=0` since bg_soft is ready!)
    wf_bg = _build_comfyui_workflow(
        prompt=bg_prompt,
        negative=DEFAULT_BG_DEDETAIL_NEGATIVE,
        width=orig_w,
        height=orig_h,
        seed=seed,
        steps=steps,
        cfg=cfg_scale,
        sampler_name="euler",
        scheduler="simple",
        model_name=moss_model,
        architecture="moss_image",
        clip_name=moss_clip,
        clip_device=str(cfg_in.get("clip_device") or "default"),
        vae_name=moss_vae,
        vae_tiled=bool(cfg_in.get("vae_tiled", False)),
        loras=bg_loras,
        mode="inpaint",
        denoise=bg_denoise,
        mask_expand=0,
        uploaded_image_name=uploaded_src,
        uploaded_mask_name=uploaded_bg_mask,
        flow_shift=flow_shift,
        # Disable SkipLayerGuidance on Pass 2 so high-frequency texture enhancement doesn't fight Detail Tweaker!
        moss_skip_neg_layer=None,
        moss_edit_backend="none",
        available_nodes=found_nodes,
    )
    bg_png_bytes = await _submit_comfyui_workflow_and_wait(
        session,
        base,
        wf_bg,
        timeout_seconds=float(cfg_in.get("timeout_seconds") or 360.0),
        on_progress=on_progress,
    )

    # Pixel-exact lossless foreground composite back onto simplified background
    im_bg = Image.open(io.BytesIO(bg_png_bytes)).convert("RGB")
    if im_bg.size != (orig_w, orig_h):
        im_bg = im_bg.resize((orig_w, orig_h), Image.Resampling.LANCZOS)
    im_out = Image.composite(im_fg, im_bg, fg_soft)

    out_buf = io.BytesIO()
    im_out.save(out_buf, format="PNG")
    out_bytes = out_buf.getvalue()

    meta = {
        "fg_ratio": round(fg_ratio, 4),
        "skipped": False,
        "skip_reason": "",
        "seed": seed,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "applied_loras": applied_loras,
        "missing_loras": missing_loras,
        "denoise": bg_denoise,
        "tweaker_strength": tweaker_strength,
        "style_strength": style_strength,
        "fg_expand": fg_expand,
        "feather": feather,
        "steps": steps,
        "cfg": cfg_scale,
        "flow_shift": flow_shift,
    }
    return out_bytes, meta


_PINK_ELEPHANT_POSITIVE_RE = re.compile(
    r"(?:,?\s*\b(?:no|zero|without|free\s+of|remove|removing)\s+"
    r"(?:any\s+|printed\s+)?(?:text|letters?|lettering|words?|watermarks?|stamps?|logos?|signatures?|"
    r"speech\s+bubbles?|word\s+balloons?|captions?|caption\s+boxes?|dialogue\s+boxes?|sfx|onomatopoeia|"
    r"katakana|kanji|hiragana|credits?|book\s+covers?|page\s+numbers?)\b[^,.;\n]*)",
    re.I,
)


def _strip_pink_elephant_text_words(text: str) -> str:
    """Remove negated text/bubble/watermark/stamp phrases from positive MOSS prompts (preventing pink-elephant hallucination)."""
    if not text:
        return ""
    cleaned = _PINK_ELEPHANT_POSITIVE_RE.sub("", text)
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,.;")
    return cleaned


def _inject_prompt_directive(prompt_text: str, directive: str) -> str:
    """Inject a positive visual directive into either MOSS JSON (`summary.caption`) or plain-text prompt."""
    d = _strip_pink_elephant_text_words(str(directive or "").strip())
    if not d:
        return prompt_text
    if d.lower() in prompt_text.lower():
        return prompt_text
    if prompt_text.lstrip().startswith("{"):
        try:
            parsed = json.loads(prompt_text)
            if isinstance(parsed, dict) and isinstance(parsed.get("summary"), dict):
                cur = str(parsed["summary"].get("caption") or "").strip()
                parsed["summary"]["caption"] = f"{cur} {d}".strip() if cur else d
                return json.dumps(parsed, ensure_ascii=False)
        except Exception:
            pass
    return f"{prompt_text}, {d}".strip(", ") if prompt_text else d


def build_defect_repair_overrides(
    panel_plan: dict[str, Any],
    base_params: dict[str, Any],
    attempt: int,
    *,
    is_redraw: bool = False,
    scene_env_lock: str = "",
) -> dict[str, Any]:
    """Map structured Visual QA / Style Lock defects into targeted, bounded repair generation overrides."""
    dtypes: set[str] = set()
    for d in (panel_plan.get("defects") or []):
        if isinstance(d, dict):
            dt = str(d.get("defect_type") or d.get("type") or "").strip().lower()
            if dt:
                dtypes.add(dt)
        elif isinstance(d, str) and d.strip():
            dtypes.add(d.strip().lower())
    for flag in (panel_plan.get("p0_flags") or []):
        if str(flag).strip():
            dtypes.add(str(flag).strip().lower())
    for flag in (panel_plan.get("p1_flags") or []):
        if str(flag).strip():
            dtypes.add(str(flag).strip().lower())

    base_seed = int(base_params.get("seed") or 0)
    if base_seed <= 0:
        base_seed = 1001
    new_seed = int((base_seed + 104729 * max(1, int(attempt))) % (2**31 - 1)) or 104729

    pos_cues: list[str] = []
    neg_cues: list[str] = []
    overrides: dict[str, Any] = {"seed": new_seed}

    rec_pos = str(panel_plan.get("recommended_repair_prompt") or "").strip()
    if rec_pos:
        pos_cues.append(_strip_pink_elephant_text_words(rec_pos))
    rec_neg = str(panel_plan.get("recommended_repair_negative") or "").strip()
    if rec_neg:
        neg_cues.append(rec_neg)
    for d in (panel_plan.get("defects") or []):
        if not isinstance(d, dict):
            continue
        dp = _strip_pink_elephant_text_words(str(d.get("repair_prompt") or "").strip())
        if dp:
            pos_cues.append(dp)
        dn = str(d.get("repair_negative") or d.get("negative_additions") or "").strip()
        if dn:
            neg_cues.append(dn)
        cov = d.get("conditioning_overrides")
        if isinstance(cov, dict):
            if cov.get("force_monochrome"):
                overrides["monochrome"] = True
            if cov.get("moss_use_json_layout") is False:
                overrides["moss_use_json_layout"] = False
                overrides["moss_json_prompt"] = ""
            if cov.get("recommended_denoise") is not None:
                try:
                    overrides["denoise"] = max(0.35, min(0.95, float(cov["recommended_denoise"])))
                except (TypeError, ValueError):
                    pass

    if dtypes & {"ai_baked_text_or_bubble", "text_artifact", "corner_watermark_artifact", "baked_text"}:
        pos_cues.append(
            "clean unobstructed full-bleed 2D anime illustration with continuous natural background across every corner and margin"
        )
        neg_cues.append(
            "speech bubble, word balloon, dashed speech bubble, caption box, corner text box, faux japanese text, "
            "katakana sfx, hiragana, kanji, chinese text, watermark, corner stamp, logo, signature, page number"
        )

    if dtypes & {"highlight_washout", "blown_highlights"}:
        pos_cues.append(
            "balanced rich midtone exposure, grounded deep ink shadows, soft controlled specular highlights, "
            "richly tinted atmospheric sky and grounded environment depth"
        )
        neg_cues.append(
            "overexposed whiteout, washed out highlights, bleached blank white background, blown out glare, pale low-contrast haze"
        )

    if dtypes & {"foreground_translucency_bleed", "translucency_bleed"}:
        pos_cues.append(
            "100% solid opaque foreground character body, dense opaque hair and garments cleanly separated from background"
        )
        neg_cues.append(
            "translucent body, semi-transparent character, ghostly figure, background bleeding through hair or clothes"
        )
        overrides["bg_dedetail_enabled"] = False

    drift_sigma = float(panel_plan.get("drift_sigma") or 0.0)
    if (
        dtypes & {"style_drift", "airbrush_otome_drift", "intra_page_style_jump", "style_signature_drift", "style_realism_drift"}
        or drift_sigma >= 2.2
    ):
        pos_cues.append(
            "strictly match Master Style Anchor 2D Japanese anime G-pen ink linework, crisp flat-to-soft cel shading, "
            "consistent warm skin palette and unified line weight"
        )
        neg_cues.append(
            "otome airbrush, soft painterly portrait, semi-realistic 3D shading, oil painting, glossy digital portrait, "
            "heavy western comic cross-hatching"
        )

    if dtypes & {"scene_palette_drift", "scene_prop_drift"}:
        if scene_env_lock:
            pos_cues.append(f"maintain continuous scene lighting and palette: {scene_env_lock}")
        pos_cues.append("match exact ambient lighting temperature and background color palette of the continuous scene")

    if "source_structure_mismatch" in dtypes:
        pos_cues.append("faithfully preserve exact original subject poses, silhouettes, camera framing, and spatial layout without adding new figures")
        if is_redraw:
            # Keep visual `clean_source` conditioning via Moss-Image-Edit + VAEEncode lock (NEVER drop visual source!)
            overrides["_force_depth_control"] = False
            overrides["_moss_structure_retry"] = True
            overrides["denoise"] = 0.68 if int(attempt) <= 1 else 0.58

    if "monochrome_color_bleed" in dtypes:
        overrides["monochrome"] = True
        pos_cues.append("strict pure monochrome black and white Japanese manga ink lineart with clean gray halftone screentones")
        neg_cues.append("color, full color, pastel tint, sepia tint, chromatic tint")

    if "blank_or_low_entropy_panel" in dtypes:
        pos_cues.append(
            "clear richly composed focal subject with crisp dark ink outlines, distinct foreground-background contrast, "
            "and grounded environmental depth"
        )
        neg_cues.append("blank frame, empty solid color, featureless fog, low-contrast washout")

    if dtypes & {"clone_defect", "duplicate_character"}:
        pos_cues.append("single unified focal composition with distinct unique character posing and clean uncluttered framing")
        neg_cues.append(
            "duplicate character, clone person, twin copy, two identical people, mirrored character, split screen, turnaround sheet"
        )

    if dtypes & {"internal_panel_split", "split_panel", "multi_panel_split"}:
        overrides["moss_use_json_layout"] = False
        overrides["moss_json_prompt"] = ""
        pos_cues.append(
            "one single unified unbroken continuous full-bleed scene across the entire canvas, "
            "all subjects sharing one continuous background and single camera view without any dividing borders or gutters"
        )
        neg_cues.append(
            "4koma, yonkoma, four-panel, comic strip, multi-panel comic page, split screen, diptych, triptych, "
            "collage, vertical divider, horizontal divider, white gutter, black divider line, panel border, "
            "panel grid, storyboard grid, split frame"
        )
        bw = int(base_params.get("width") or 0)
        bh = int(base_params.get("height") or 0)
        if bw > 0 and bh > 0 and ((bw / float(bh)) > 2.15 or (bw > bh and bh < 704)):
            clamped_h = max(704, int(round(bh / 16.0) * 16))
            clamped_w = min(bw, int(round((clamped_h * 2.15) / 16.0) * 16))
            overrides["width"] = max(704, clamped_w)
            overrides["height"] = clamped_h

    def _dedup_join(items: list[str], sep: str) -> str:
        seen_k: set[str] = set()
        out_l: list[str] = []
        for it in items:
            s = str(it or "").strip(" ,.;")
            if not s or s.lower() in seen_k:
                continue
            seen_k.add(s.lower())
            out_l.append(s)
        return sep.join(out_l)

    if pos_cues:
        overrides["repair_prompt"] = _dedup_join(pos_cues, "; ")
    if neg_cues:
        overrides["repair_negative"] = _dedup_join(neg_cues, ", ")
    return overrides


_WD14_DROP_TAGS: frozenset[str] = frozenset({
    "monochrome", "greyscale", "grayscale", "comic", "manga", "sketch", "rough sketch",
    "lineart", "speech bubble", "thought bubble", "text", "english text", "japanese text",
    "chinese text", "korean text", "sound effects", "sfx", "katakana", "hiragana", "kanji",
    "watermark", "signature", "artist name", "web address", "screentone", "halftone",
    "white background", "simple background", "grey background", "gray background",
    "transparent background", "traditional media", "ink", "pen", "pencil", "graphite",
    "scan", "paper", "border", "white border", "black border", "frame", "panel",
    "4koma", "multiple views", "no humans", "silent comic", "chibi", "parody",
})

_BOILERPLATE_REDRAW_RE = re.compile(
    r"(?:commercial theatrical full-color japanese anime|murata-grade heroic anatomy|"
    r"vibrant commercial japanese full-color anime|high-resolution commercial japanese monochrome|"
    r"authentic hand-drawn 2d japanese anime manga style transfer|"
    r"redraw and completely elevate this rough|redraw this comic panel|colorize this black and white|"
    r"single continuous borderless full-bleed artwork|one single unified unbroken scene)",
    re.I,
)


def _filter_wd14_tags_for_redraw(raw_tags: str, *, max_tags: int = 14) -> str:
    """Filter medium/sketch/meta/text tags from WD14 output, preserving clean subject & setting cues."""
    if not raw_tags:
        return ""
    cleaned: list[str] = []
    seen: set[str] = set()
    for part in re.split(r"[,;\n]+", str(raw_tags)):
        tok = part.strip().replace("_", " ")
        tok = re.sub(r"\s+", " ", tok).strip(" .,:;")
        low = tok.lower()
        if not low or low in seen or low in _WD14_DROP_TAGS:
            continue
        if any(bad in low for bad in ("text", "bubble", "watermark", "monochrome", "greyscale", "grayscale", "comic", "manga", "sketch", "background", "border", "screentone", "koma", "signature")):
            continue
        if re.search(r"[^\x20-\x7e]", tok):
            continue
        seen.add(low)
        cleaned.append(tok)
        if len(cleaned) >= max_tags:
            break
    return ", ".join(cleaned)


_OFFLINE_BEAT_BOILERPLATE_RE = re.compile(
    r"\b(?:wide\s+horizontal\s+staging|compact\s+central\s+framing|vertical\s+silhouette\s+composition|"
    r"high\s+key\s+negative\s+space|balanced\s+midtones|low\s+key\s+dramatic\s+contrast|"
    r"tall\s+vertical\s+framing|square\s+balanced\s+framing)\b",
    re.I,
)


def _extract_non_boilerplate_redraw_cues(raw_prompt: str, beat_summary: str = "") -> str:
    """Return user/VLM scene & character description ONLY when it contains genuine non-boilerplate cues.

    Offline comic redraw manifests populate `prompt_natural` with `pro_presets.COMIC_REDRAW_MODES`
    directives + `"Match the supplied image exactly: ..."` + style descriptors (`watercolor_shojo`, etc.)
    and populate `beat_summary` with generic framing labels (`wide horizontal staging, high key negative space`).
    Those MUST return `""` so local offline `WD14Tagger|pysssss` runs and supplies real visual subject tags!
    """
    prompt_txt = _strip_pink_elephant_text_words(str(raw_prompt or "").strip())
    is_offline_prompt = bool(
        not prompt_txt
        or prompt_txt.lstrip().startswith("{")
        or "match the supplied image exactly" in prompt_txt.lower()
        or "restore the underlying scenery behind erased marks" in prompt_txt.lower()
        or _BOILERPLATE_REDRAW_RE.search(prompt_txt)
    )
    if not is_offline_prompt:
        try:
            from .pro_presets import COMIC_REDRAW_MODES

            p_low = prompt_txt.lower()
            for rm_spec in COMIC_REDRAW_MODES:
                d_str = str(rm_spec.get("prompt_directive") or "").strip().lower()
                if d_str and d_str[:48] in p_low:
                    is_offline_prompt = True
                    break
        except Exception:
            pass

    candidates: list[str] = []
    if not is_offline_prompt:
        candidates.append(prompt_txt)
    beat_txt = _strip_pink_elephant_text_words(str(beat_summary or "").strip())
    if beat_txt and not _OFFLINE_BEAT_BOILERPLATE_RE.search(beat_txt):
        candidates.append(beat_txt)

    stop_words = {
        "the", "and", "with", "for", "from", "into", "this", "that", "clean", "unlettered",
        "illustration", "single", "continuous", "borderless", "artwork", "panel", "page",
        "anime", "style", "full", "color", "bleed", "frame", "scene", "original", "image",
    }
    for cand in candidates:
        if not cand or cand.lstrip().startswith("{"):
            continue
        stripped = _BOILERPLATE_REDRAW_RE.sub("", cand)
        stripped = _OFFLINE_BEAT_BOILERPLATE_RE.sub("", stripped)
        stripped = re.sub(r"[^\x20-\x7e]+", " ", stripped)
        words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9'-]{2,}", stripped) if w.lower() not in stop_words]
        if len(words) >= 6:
            return re.sub(r"\s+", " ", stripped).strip(" ,.;")[:260]
    return ""


_WD14_CIRCUIT_BROKEN_BASES: set[str] = set()


def _select_preferred_wd14_model(
    avail_models: list[str],
    preferred: str = "wd-eva02-large-tagger-v3",
    cached_models_dir: Path | None = None,
) -> str:
    """Prefer an already-cached local WD14 ONNX model when available; otherwise fall back cleanly."""
    if cached_models_dir is not None and cached_models_dir.is_dir():
        cached_stems = {p.stem.lower() for p in cached_models_dir.glob("*.onnx")}
        if preferred.lower() in cached_stems and (not avail_models or preferred in avail_models):
            return preferred
        for cand in avail_models:
            if cand.lower() in cached_stems:
                return cand
    if avail_models and preferred not in avail_models:
        return avail_models[0]
    return preferred


async def _tag_image_with_comfy_wd14(
    session: aiohttp.ClientSession,
    base: str,
    uploaded_img: str,
    *,
    source_bytes: bytes | None = None,
    source_path: str = "",
    model_name: str = "wd-eva02-large-tagger-v3",
    cached_models_dir: Path | None = None,
) -> str:
    """Optionally tag a cleaned rough-sketch crop locally via ComfyUI `WD14Tagger|pysssss`.

    Disk-cached per crop hash in `<source_dir>/.wd14_tags_cache.json`. Strictly graceful no-op (`""`)
    whenever the node is unavailable, offline weights fail to download (circuit-broken per base URL
    so subsequent panels pay 0ms delay), errors, times out, or is unmocked in offline unit tests.
    """
    if not uploaded_img:
        return ""
    cache_file: Path | None = None
    cache_key = ""
    if source_bytes:
        cache_key = hashlib.sha1(source_bytes).hexdigest()[:16]
    elif source_path and Path(source_path).is_file():
        try:
            cache_key = hashlib.sha1(Path(source_path).read_bytes()).hexdigest()[:16]
        except OSError:
            cache_key = ""
    if source_path:
        try:
            sp = Path(source_path)
            if sp.parent.is_dir():
                cache_file = sp.parent / ".wd14_tags_cache.json"
        except Exception:
            cache_file = None

    if cache_file is not None and cache_key and cache_file.is_file():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cache_key in cached:
                return _filter_wd14_tags_for_redraw(str(cached[cache_key] or ""))
        except Exception:
            pass

    if base in _WD14_CIRCUIT_BROKEN_BASES:
        return ""

    node_name = "WD14Tagger|pysssss"
    encoded_node = urllib.parse.quote(node_name, safe="")
    try:
        async with session.get(f"{base}/object_info/{encoded_node}", timeout=aiohttp.ClientTimeout(total=3)) as resp:
            if resp.status != 200:
                return ""
            info = await resp.json()
            if not isinstance(info, dict) or node_name not in info:
                return ""
            req_in = info[node_name].get("input", {}).get("required", {})
            avail_models = _extract_comfy_combo_options(req_in.get("model"))
            model_name = _select_preferred_wd14_model(avail_models, preferred=model_name, cached_models_dir=cached_models_dir)
    except Exception:
        return ""

    tag_wf = {
        "1": {"class_type": "LoadImage", "inputs": {"image": uploaded_img}},
        "2": {
            "class_type": node_name,
            "inputs": {
                "image": ["1", 0],
                "model": model_name,
                "threshold": 0.35,
                "character_threshold": 0.85,
                "replace_underscore": True,
                "trailing_comma": False,
                "exclude_tags": "",
            },
        },
    }
    raw_tags = ""
    try:
        async with session.post(
            f"{base}/prompt",
            json={"prompt": tag_wf, "client_id": uuid.uuid4().hex},
            timeout=aiohttp.ClientTimeout(total=8),
        ) as pr:
            if pr.status >= 400:
                return ""
            pdata = await pr.json()
            pid = str(pdata.get("prompt_id") or "")
            if not pid:
                return ""
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            async with session.get(f"{base}/history/{pid}", timeout=aiohttp.ClientTimeout(total=4)) as hr:
                if hr.status == 200:
                    hdata = await hr.json()
                    if isinstance(hdata, dict) and pid in hdata:
                        h_entry = hdata[pid] or {}
                        st = h_entry.get("status") or {}
                        if isinstance(st, dict) and str(st.get("status_str") or "").lower() == "error":
                            _WD14_CIRCUIT_BROKEN_BASES.add(base)
                            LOGGER.warning("WD14Tagger|pysssss execution failed on %s (offline/SSL); disabling for session.", base)
                            return ""
                        outputs = h_entry.get("outputs") or {}
                        node_out = outputs.get("2") if isinstance(outputs, dict) else None
                        if isinstance(node_out, dict):
                            for k in ("tags", "text", "string"):
                                val = node_out.get(k)
                                if isinstance(val, list) and val:
                                    raw_tags = ", ".join(str(x) for x in val if x)
                                    break
                                if isinstance(val, str) and val.strip():
                                    raw_tags = val.strip()
                                    break
                            if not raw_tags:
                                for val in node_out.values():
                                    if isinstance(val, list) and val and all(isinstance(x, str) for x in val):
                                        raw_tags = ", ".join(val)
                                        break
                        break
            await asyncio.sleep(0.35)
    except Exception as exc:
        LOGGER.warning("Local WD14Tagger|pysssss fallback (skipped): %s", exc)
        return ""

    if raw_tags and cache_file is not None and cache_key:
        try:
            existing: dict[str, str] = {}
            if cache_file.is_file():
                loaded = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = {str(k): str(v) for k, v in loaded.items()}
            existing[cache_key] = raw_tags
            cache_file.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
    return _filter_wd14_tags_for_redraw(raw_tags)


async def run_comfyui_generation(
    session: aiohttp.ClientSession,
    comfy_url: str,
    params: dict[str, Any],
    *,
    source_image_bytes: bytes | None = None,
    mask_image_bytes: bytes | None = None,
    on_progress: ProgressCallback | None = None,
) -> tuple[bytes, int]:
    """Submit a workflow to ComfyUI, track live WS sampling progress, and return (png_bytes, actual_seed)."""
    base = comfy_url.rstrip("/")
    seed = int(params.get("seed", -1))
    if seed < 0:
        seed = random.randint(1, 2**31 - 1)

    mode = str(params.get("mode") or "t2i").lower()
    architecture = str(params.get("architecture") or "anima").lower()
    source_path = str(params.get("source_panel_path") or params.get("redraw_source_path") or "")
    if source_path:
        if not source_image_bytes:
            raise FileNotFoundError("Missing prepared source image for comic redraw")
        mode = "inpaint" if mode == "inpaint" else "i2i"
    if mode in ("i2i", "inpaint") and not source_image_bytes:
        raise ValueError("Source-conditioned generation requires image bytes")
    uploaded_img = ""
    uploaded_mask = ""
    if source_image_bytes and mode in ("i2i", "inpaint"):
        uploaded_img = await _comfy_upload_bytes(session, base, source_image_bytes, f"mf_src_{uuid.uuid4().hex[:8]}.png")
    if mask_image_bytes and mode == "inpaint":
        uploaded_mask = await _comfy_upload_bytes(session, base, mask_image_bytes, f"mf_mask_{uuid.uuid4().hex[:8]}.png")

    if architecture == "moss_image":
        use_json_flag = params.get("moss_use_json_layout", True) is not False
        prompt_text = str(
            (params.get("moss_json_prompt") if use_json_flag else "")
            or params.get("prompt_natural")
            or params.get("prompt")
            or params.get("prompt_danbooru")
            or ""
        ).strip()
    elif architecture == "flux":
        prompt_text = str(params.get("prompt_natural") or params.get("prompt") or params.get("prompt_danbooru") or "").strip()
    else:
        prompt_text = str(params.get("prompt_danbooru") or params.get("prompt") or params.get("prompt_natural") or "").strip()
    negative_text = str(params.get("negative_prompt") or "low quality, worst quality, blurry, watermark, text, speech bubble").strip()
    repair_prompt_text = str(params.get("repair_prompt") or "").strip()
    repair_negative_text = str(params.get("repair_negative") or "").strip()
    if repair_negative_text:
        try:
            from .style_lock import union_negative_prompts

            negative_text = union_negative_prompts(negative_text, repair_negative_text)
        except Exception:
            if repair_negative_text.lower() not in negative_text.lower():
                negative_text = f"{negative_text}, {repair_negative_text}".strip(", ")
    if repair_prompt_text:
        prompt_text = _inject_prompt_directive(prompt_text, repair_prompt_text)

    # Apply visual prompt lock BEFORE MOSS Picture-N reference bindings so raw prose is stripped
    # while explicit user inpaint edit_instruction and MOSS Picture-to-Character bindings stay intact.
    if source_path or params.get("studio_visual") or params.get("monochrome"):
        from mangaflow.director.prompt_compiler import lock_visual_prompt

        edit_instr_raw = str(params.get("edit_instruction") or "").strip()
        if mode == "inpaint" and edit_instr_raw:
            base_wo_instr = prompt_text
            if base_wo_instr.startswith(edit_instr_raw):
                base_wo_instr = base_wo_instr[len(edit_instr_raw):].lstrip(",;:. \n")
            locked_base, negative_text = lock_visual_prompt(base_wo_instr, negative_text, bool(params.get("monochrome")))
            prompt_text = f"{edit_instr_raw}, {locked_base}" if locked_base else edit_instr_raw
        else:
            prompt_text, negative_text = lock_visual_prompt(prompt_text, negative_text, bool(params.get("monochrome")))

    loras_list: list[dict[str, Any]] = [dict(l) for l in (params.get("loras") or []) if isinstance(l, dict)]
    moss_nodes: set[str] | None = None
    depth_lora, lllite = "", ""
    if architecture == "anima" and source_path and mode == "i2i":
        moss_nodes, lllite = await _probe_anima_control(
            session, base, str(params.get("anima_lllite_model") or ""),
        )
    moss_edit_backend = "none"
    moss_edit_format = "ai-toolkit"
    uploaded_moss_refs: list[tuple[str, str, str, int]] = []
    style_bible_in = params.get("style_bible") if isinstance(params.get("style_bible"), dict) else {}
    chars_meta_in = params.get("characters_meta") if isinstance(params.get("characters_meta"), list) else []

    # Render-time Style Template negative & prompt fallback (idempotent when panel wasn't recompiled yet)
    tpl_neg = str(params.get("style_negative_prompt") or "").strip()
    if tpl_neg:
        try:
            from .style_lock import union_negative_prompts

            negative_text = union_negative_prompts(negative_text, tpl_neg)
        except Exception:
            if tpl_neg.lower() not in negative_text.lower():
                negative_text = f"{negative_text}, {tpl_neg}".strip(", ")
    tpl_pos_hint = (
        str(params.get("style_prompt_natural") or "").strip()
        if architecture in ("moss_image", "flux")
        else str(params.get("style_tags_danbooru") or "").strip()
    )
    if tpl_pos_hint and tpl_pos_hint[:48].lower() not in prompt_text.lower() and not prompt_text.lstrip().startswith("{"):
        prompt_text = _inject_prompt_directive(prompt_text, tpl_pos_hint)

    # Style Lock v2: Unified Guard Compiler across ALL modes (t2i, i2i, inpaint, face_detailer!)
    # Enforces Immutable 2D Style Shield + Male Gender Anti-Feminization Shield + Solid Anti-Ghosting Shield!
    # Respects explicit `is_anime_like=False` for Western Superhero / Franco-Belgian Ligne Claire / Painterly templates.
    try:
        from .style_lock import apply_unified_consistency_guards

        explicit_anime = params.get("is_anime_like")
        if explicit_anime is None and isinstance(style_bible_in, dict) and "is_anime_like" in style_bible_in:
            explicit_anime = style_bible_in.get("is_anime_like")
        if explicit_anime is False:
            is_anime_like = False
        elif explicit_anime is True:
            is_anime_like = True
        else:
            is_anime_like = bool(
                architecture == "moss_image"
                or re.search(r"\banime\b|\bmanga\b|\bwatercolor\b|水彩|日漫|动画", prompt_text, re.I)
            )
        prompt_text, negative_text, _guard_meta = apply_unified_consistency_guards(
            prompt_text,
            negative_text,
            characters=chars_meta_in,
            style_bible=style_bible_in,
            mode=mode,
            is_anime_style=is_anime_like,
        )
    except Exception:
        pass

    is_sketch_commercial_redraw = False
    prefer_depth_redraw = False
    avail_loras_all: set[str] = set()
    loras_probed_all = False
    if architecture == "moss_image":
        found_nodes, avail_loras, _loras_probed = await _probe_comfy_moss_nodes(session, base)
        moss_nodes = found_nodes
        avail_loras_all, loras_probed_all = avail_loras, _loras_probed
    elif loras_list:
        # Reconcile LoRA names for Anima / SDXL / Flux / Custom against live ComfyUI enum strings too
        # (preserves verbatim Windows Chinese subfolder paths like `Anima\画风\ClearAnime_softdetails_Anima.safetensors`
        # and safely skips unavailable optional LoRAs without crashing!).
        _, avail_loras_all, loras_probed_all = await _probe_comfy_moss_nodes(session, base)

    if loras_probed_all and loras_list:
        reconciled_loras: list[dict[str, Any]] = []
        for entry in loras_list:
            if entry.get("enabled", True) is False:
                reconciled_loras.append(entry)
                continue
            req_name = str(entry.get("name") or "").strip()
            if not req_name:
                continue
            matched = _match_comfy_lora_name(req_name, avail_loras_all, loras_probed_all)
            if matched:
                reconciled_loras.append({**entry, "name": matched})
            else:
                LOGGER.warning("Skipping unavailable ComfyUI LoRA '%s' (not found in %d installed LoRAs)", req_name, len(avail_loras_all))
        loras_list = reconciled_loras

    # Idempotently inject active LoRA trigger words (e.g. `@dayama`, `Colorful Line Art`, `@soft details`)
    for entry in loras_list:
        if entry.get("enabled", True) is False:
            continue
        trig = str(entry.get("trigger") or "").strip()
        if trig and trig.lower() not in prompt_text.lower():
            if prompt_text.lstrip().startswith("{"):
                try:
                    parsed_js = json.loads(prompt_text)
                    if isinstance(parsed_js, dict):
                        if isinstance(parsed_js.get("summary"), dict) and isinstance(parsed_js["summary"].get("caption"), str):
                            parsed_js["summary"]["caption"] = f"{trig}. {parsed_js['summary']['caption']}"
                            prompt_text = json.dumps(parsed_js, ensure_ascii=False)
                        elif isinstance(parsed_js.get("summary"), str):
                            parsed_js["summary"] = f"{trig}. {parsed_js['summary']}"
                            prompt_text = json.dumps(parsed_js, ensure_ascii=False)
                except Exception:
                    pass
            else:
                prompt_text = f"{trig}, {prompt_text}" if prompt_text else trig

    if architecture == "moss_image":
        found_nodes = moss_nodes or set()
        avail_loras, _loras_probed = avail_loras_all, loras_probed_all
        edit_mode = str(params.get("moss_edit_node_mode") or "auto").lower()
        rm_id = str(params.get("redraw_mode_id") or "").lower().strip()
        rm_low = str(params.get("redraw_mode") or "").lower().strip()
        is_sketch_commercial_redraw = (
            bool(source_path)
            and mode == "i2i"
            and not bool(params.get("monochrome"))
            and (rm_id == "webcomic_to_anime_color" or rm_low in ("remaster", "artist_style"))
        )
        # Auto-attach recommended Anime Style LoRA for commercial color redraws when installed and no style LoRA is active
        if source_path and mode == "i2i" and not bool(params.get("monochrome")) and _loras_probed and avail_loras:
            _utility_lora_keys = ("edit", "depth", "control", "charref", "detail")
            has_style_lora = any(
                l.get("enabled", True) is not False
                and not any(uk in str(l.get("name") or "").lower() for uk in _utility_lora_keys)
                for l in loras_list
            )
            if not has_style_lora:
                try:
                    from .pro_presets import resolve_comic_redraw_loras

                    for rec_l in resolve_comic_redraw_loras(rm_id or rm_low, architecture="moss_image"):
                        m_rec = _match_comfy_lora_name(str(rec_l.get("name") or ""), avail_loras, _loras_probed)
                        if m_rec and not any(str(x.get("name") or "").lower() == m_rec.lower() for x in loras_list):
                            loras_list.append({
                                "name": m_rec,
                                "strength": float(rec_l.get("strength", 0.18 if is_sketch_commercial_redraw else 0.36)),
                                "enabled": True,
                            })
                except Exception:
                    pass
        # Cap MOSS-Image-Anime-LoRA strength during rough-sketch Moss-Image-Edit (`webcomic_to_anime_color`)
        # at <= 0.18 so its strong `1girl` portrait prior NEVER paints phantom anime girls into cleared white sky voids!
        if is_sketch_commercial_redraw and loras_list:
            for l_item in loras_list:
                lname_low = str(l_item.get("name") or "").lower()
                if "anime-lora" in lname_low or "anime_lora" in lname_low:
                    l_item["strength"] = min(float(l_item.get("strength", 0.18)), 0.18)

        # Check DepthControl availability as fallback or explicit `_force_depth_control`,
        # while ALWAYS preferring native `Moss-Image-Edit` (visual `clean_source` 1:1 `ref_kv`!)
        # for ALL manga/webcomic redraws (`webcomic_to_anime_color`, `bw_to_full_color`, `bw_remaster_hd`)
        # because monocular depth on flat 2D B&W sketches loses all semantic silhouette information!
        has_depth_nodes = {"MOSSImageControl", "DepthAnythingV2Preprocessor"}.issubset(found_nodes)
        requested_depth = str(params.get("moss_depth_control_lora") or "moss_image_color_depth_control.safetensors")
        matched_depth_lora = _match_comfy_lora_name(requested_depth, avail_loras, _loras_probed) or ""
        if not matched_depth_lora and _loras_probed:
            matched_depth_lora = next(
                (name for name in sorted(avail_loras) if all(k in name.lower() for k in ("moss", "depth", "control"))),
                "",
            )
        prefer_depth_redraw = bool(
            source_path
            and mode == "i2i"
            and uploaded_img
            and has_depth_nodes
            and matched_depth_lora
            and bool(params.get("_force_depth_control"))
        )

        # Prefer native MOSS-Image-Edit (visual clean_source `ref_kv` + Edit LoRA + Anime Style LoRA +
        # concise text-only negative CFG) for BOTH rough-sketch commercial redraw AND published manga colorization!
        moss_source_edit_lora = ""
        if (
            not prefer_depth_redraw
            and source_path
            and mode == "i2i"
            and uploaded_img
            and edit_mode != "none"
            and "TextEncodeMOSSImageEdit" in found_nodes
            and _loras_probed
        ):
            moss_source_edit_lora = _match_comfy_lora_name(
                str(params.get("moss_edit_lora") or "moss_image_edit_lora_rank_64_bf16.safetensors"),
                avail_loras,
                _loras_probed,
            ) or next(
                (
                    name for name in sorted(avail_loras)
                    if "moss" in name.lower() and "edit" in name.lower() and "charref" not in name.lower()
                ),
                "",
            )
        if moss_source_edit_lora:
            moss_edit_backend = "native"
            moss_edit_format = "Moss-Image-Edit"
            uploaded_moss_refs.append((uploaded_img, "source", "Original Manga Panel", 0))
            edit_strength = 0.72 if is_sketch_commercial_redraw else 1.0
            if not any(str(l.get("name") or "").lower() == moss_source_edit_lora.lower() for l in loras_list):
                loras_list.append({"name": moss_source_edit_lora, "strength": edit_strength, "enabled": True})
            env_cue = _strip_pink_elephant_text_words(str(params.get("scene_environment_lock") or "").strip())
            rep_cue = _strip_pink_elephant_text_words(repair_prompt_text)
            extra_cues = ". ".join(x for x in (env_cue, rep_cue) if x)
            is_sparse_src = _sparse_manga_source(source_image_bytes or source_path)
            if is_sketch_commercial_redraw:
                # Commercial rough-sketch-to-anime redraw via visual `clean_source` + gentle Anime LoRA (<=0.18)
                # + strong Edit LoRA (0.72) + moss_image_strength (0.72) + anti-phantom sky-void negatives!
                # Zero blanket portrait-eye triggers (which hallucinated giant anime girls in empty skies).
                semantic_cue = _extract_non_boilerplate_redraw_cues(
                    str(params.get("prompt_natural") or ""),
                    str(params.get("beat_summary") or ""),
                )
                if not semantic_cue and bool(params.get("enable_local_wd14_tagger", True)):
                    wd14_tags = await _tag_image_with_comfy_wd14(
                        session,
                        base,
                        uploaded_img,
                        source_bytes=source_image_bytes,
                        source_path=source_path,
                    )
                    if wd14_tags:
                        semantic_cue = f"Recognized scene subjects and details: {wd14_tags}"
                semantic_clause = f" {semantic_cue}." if semantic_cue else ""
                has_female_cue = bool(
                    re.search(
                        r"\b(?:1girl|girl|girls|woman|women|female|lady|maiden|schoolgirl|princess|heroine)\b|少女|女生|女孩|女子",
                        semantic_cue,
                        re.I,
                    )
                )
                anti_phantom_neg = (
                    "1girl, anime girl, girls, woman, female, schoolgirl, white dress, extra people, crowd, "
                    "giant person in sky, ghost face, double exposure, overlaid portrait, hallucinated figure, "
                    if not has_female_cue
                    else "extra people, crowd, giant person in sky, ghost face, double exposure, overlaid portrait, hallucinated figure, "
                )
                prompt_text = (
                    "Colorize and cleanly elevate this rough black-and-white sketch into a vivid, richly saturated "
                    "commercial Japanese theatrical full-color 2D anime frame with crisp thin G-pen ink linework, "
                    "vibrant cel shading, grounded deep ink shadows, and balanced rich midtone exposure. "
                    "Completely paint over ALL white paper areas with empty dramatic sunset sky, warm amber-gold "
                    "and slate-blue clouds, glowing embers, billowing smoke, and colored ruined scenery — "
                    "empty dramatic sunset sky and billowing smoke in open background areas with zero extra characters "
                    "and zero uncolored white paper."
                    f"{semantic_clause} "
                    "Strictly preserve ONLY the exact existing drawn subjects, silhouettes, poses, and perspective "
                    "already visible in the source drawing without inventing any new people, faces, or figures, "
                    "in one clean borderless unlettered full-bleed frame."
                )
                negative_text = (
                    f"{anti_phantom_neg}"
                    "uncolored white paper, monochrome background, pale desaturated greyscale, unfinished coloring, "
                    "white paper void, rough amateur sketch, wobbly sketchy lines, goofy doodle face, unfinished webcomic, "
                    "monochrome sketch, lipstick, glossy red lips, feminine makeup, rouge, blush, "
                    "speech bubble, word balloon, caption box, corner text box, faux japanese text, katakana, "
                    "hiragana, kanji, chinese text, watermark, corner stamp, overexposed whiteout, washed out highlights, "
                    "blurry"
                )
            elif bool(params.get("monochrome")) or rm_low in ("monochrome_ink", "bw_remaster_hd", "remaster"):
                prompt_text = (
                    "Redraw this comic panel into crisp authentic Japanese black-and-white manga ink lineart with "
                    "clean halftone screentones and balanced deep black contrast. Keep every ink line, subject, pose, "
                    "composition, and background detail completely identical to the original image in one clean borderless frame."
                )
                negative_text = (
                    "color, full color, speech bubble, caption box, corner text box, katakana, watermark, blurry, "
                    "extra added characters, unrelated figures"
                )
            elif rm_low in ("colorize", "bw_to_full_color", "auto", ""):
                if is_sparse_src:
                    # Minimalist / halftone-sky / non-figure crop: zero character/pose buzzwords so MOSS never invents people,
                    # while actively replacing flat gray halftone dots with vibrant sunset-amber & twilight-violet anime color!
                    prompt_text = (
                        "Colorize this black and white manga panel into a vivid, richly saturated full-color Japanese "
                        "anime illustration: replace flat gray halftone screentone dots with a lush warm amber-gold and "
                        "twilight-violet atmospheric anime sky gradient, rich vibrant cel coloring on the existing drawn "
                        "objects, crisp clean G-pen ink outlines, grounded deep shadows, and luminous warm rim highlights. "
                        "Keep every existing shape, object, silhouette, and spatial layout completely identical to the "
                        "original image without adding any new characters, people, or objects in one clean borderless frame."
                    )
                else:
                    prompt_text = (
                        "Colorize this black and white manga panel into a vibrant full-color Japanese anime illustration "
                        "with crisp G-pen ink, rich cel shading, grounded deep shadows, balanced midtone exposure, and dramatic "
                        "atmospheric lighting. Keep every ink line, existing subject, silhouette, composition, and background "
                        "detail completely identical to the original image without adding any new figures in one clean borderless frame."
                    )
                negative_text = (
                    "speech bubble, word balloon, caption box, corner text box, faux japanese text, katakana, "
                    "chinese text, watermark, corner stamp, overexposed whiteout, washed out highlights, "
                    "extra added characters, unrelated figures, anime group portrait, blurry"
                )
            else:
                prompt_text = (
                    "Redraw this comic panel into polished full-color Japanese anime manga artwork with clean G-pen lineart, "
                    "balanced midtone exposure, and cinematic cel lighting. Keep every existing subject, silhouette, "
                    "composition, and background detail completely identical to the original image without adding new figures "
                    "in one clean borderless frame."
                )
                negative_text = (
                    "speech bubble, caption box, corner text box, katakana, chinese text, watermark, "
                    "overexposed whiteout, extra added characters, unrelated figures, blurry"
                )
            if extra_cues:
                prompt_text = f"{prompt_text} {extra_cues}."
            if repair_negative_text:
                negative_text = f"{negative_text}, {repair_negative_text}".strip(", ")
        elif source_path and mode == "i2i":
            if prefer_depth_redraw:
                depth_lora = matched_depth_lora
                if is_sketch_commercial_redraw:
                    env_cue = _strip_pink_elephant_text_words(str(params.get("scene_environment_lock") or "").strip())
                    rep_cue = _strip_pink_elephant_text_words(repair_prompt_text)
                    base_clean = _strip_pink_elephant_text_words(prompt_text)
                    commercial_core = (
                        "Modern Japanese theatrical full-color anime manga illustration, crisp controlled G-pen ink linework, "
                        "refined anime anatomy and facial proportions matching the depth composition, dynamic cel shading, "
                        "grounded deep ink shadows, balanced rich midtone exposure, atmospheric lighting and cinematic depth, "
                        "single continuous borderless full-bleed unlettered artwork"
                    )
                    prompt_text = ". ".join(x for x in (commercial_core, env_cue, rep_cue, base_clean[:320]) if x)
                depth_neg_boost = (
                    "rough amateur sketch, wobbly sketchy lines, unfinished webcomic, faux japanese caption box, "
                    "corner text box, speech bubble, word balloon, katakana sfx, chinese text, watermark, corner stamp, "
                    "overexposed whiteout, washed out highlights, bleached blank background"
                )
                try:
                    from .style_lock import union_negative_prompts

                    negative_text = union_negative_prompts(depth_neg_boost, negative_text)
                except Exception:
                    if "rough amateur sketch" not in negative_text.lower():
                        negative_text = f"{depth_neg_boost}, {negative_text}".strip(", ")
            else:
                depth_lora = matched_depth_lora if (_loras_probed or params.get("moss_depth_control_lora")) else ""
        if not moss_source_edit_lora and edit_mode != "none" and (
            mode == "t2i"
            or (mode == "inpaint" and bool(params.get("moss_inpaint_use_charref", True)))
            or prefer_depth_redraw
        ):
            if edit_mode in ("auto", "native") and "TextEncodeMOSSImageEdit" in found_nodes:
                moss_edit_backend = "native"
            elif edit_mode in ("auto", "ostris_edit") and {"TextEncodeMOSSImageOstrisEdit", "MOSSImageOstrisEditModelPatch"}.issubset(found_nodes):
                moss_edit_backend = "ostris_edit"

        # Collect CharRefs (~1MP), Cast-Safe Master Style Anchor (512px), and Cast-Safe Scene-Chain Anchor (384px)!
        from .style_lock import is_anchor_cast_compatible

        panel_cids_gate: list[str] = [
            str(c).strip()
            for c in (
                params.get("character_ids")
                or [cm.get("id") for cm in chars_meta_in if isinstance(cm, dict) and cm.get("id")]
            )
            if str(c).strip()
        ]
        raw_refs = params.get("references") or []
        char_refs: list[dict[str, Any]] = []
        style_refs: list[dict[str, Any]] = []
        scene_chain_refs: list[dict[str, Any]] = []
        seen_up_paths: set[str] = set()
        style_blocked_by_cast_guard = False
        for r in raw_refs:
            if not isinstance(r, dict) or not r.get("path"):
                continue
            rp_str = str(r["path"])
            if not Path(rp_str).is_file() or rp_str in seen_up_paths:
                continue
            r_role = str(r.get("role") or "").strip().lower()
            stem_low = Path(rp_str).stem.lower()
            if r_role == "style":
                r_anc_cids = r.get("anchor_char_ids") if isinstance(r.get("anchor_char_ids"), list) else r.get("character_ids")
                if isinstance(r_anc_cids, list) and not is_anchor_cast_compatible(r_anc_cids, panel_cids_gate):
                    style_blocked_by_cast_guard = True
                    LOGGER.info(
                        "Cast-Subset Anchor Safety Gate blocked multi-char style anchor %s (%s) on panel cast %s",
                        Path(rp_str).name,
                        r_anc_cids,
                        panel_cids_gate,
                    )
                    continue
                style_refs.append(r)
                seen_up_paths.add(rp_str)
            elif r_role == "scene_chain":
                r_anc_cids = r.get("anchor_char_ids") if isinstance(r.get("anchor_char_ids"), list) else r.get("character_ids")
                if isinstance(r_anc_cids, list) and not is_anchor_cast_compatible(r_anc_cids, panel_cids_gate):
                    LOGGER.info(
                        "Cast-Subset Anchor Safety Gate blocked scene_chain anchor %s (%s) on panel cast %s",
                        Path(rp_str).name,
                        r_anc_cids,
                        panel_cids_gate,
                    )
                    continue
                scene_chain_refs.append(r)
                seen_up_paths.add(rp_str)
            elif r_role in ("background", "location", "source", "mask", "other"):
                continue
            elif r_role == "character" or (
                not stem_low.endswith(("_wide", "_establishing"))
                and "/panels/" not in rp_str.replace("\\", "/").lower()
            ):
                char_refs.append(r)
                seen_up_paths.add(rp_str)

        if style_blocked_by_cast_guard and not style_refs:
            params["style_anchor_skipped_reason"] = "cast_subset_guard"
            params["_effective_style_anchor_path"] = ""

        # Also pick up explicit project style_reference_paths (only if not already blocked by cast_subset_guard!)
        if not params.get("style_anchor_skipped_reason"):
            for sp_raw in (params.get("style_reference_paths") or []):
                sp_str = str(sp_raw or "").strip()
                if sp_str and Path(sp_str).is_file() and sp_str not in seen_up_paths:
                    style_refs.append({"name": f"Style Anchor ({Path(sp_str).stem})", "role": "style", "path": sp_str})
                    seen_up_paths.add(sp_str)

        enable_style_anchor = bool(
            params.get("moss_allow_style_picture_ref")
            if params.get("moss_allow_style_picture_ref") is not None
            else style_bible_in.get("enable_style_anchor_ref", True)
        )
        style_anchor_px = max(256, min(1024, int(style_bible_in.get("style_anchor_size") or 512)))
        enable_scene_chain = bool(style_bible_in.get("enable_scene_chain_ref", True))
        scene_chain_px = max(256, min(768, int(style_bible_in.get("scene_chain_size") or 384)))

        has_active_moss_refs = (
            bool(char_refs)
            if mode == "inpaint"
            else (
                False
                if moss_source_edit_lora
                else bool(char_refs or style_refs or scene_chain_refs)
            )
        )
        if moss_edit_backend != "none" and has_active_moss_refs:
            crop_single = bool(params.get("moss_charref_crop_single_view", True))
            panel_role = str(params.get("role") or params.get("panel_role") or "").lower()
            try:
                from mangaflow.providers.comfyui import ComfyUIProvider
                from mangaflow.director.prompt_compiler import bind_moss_json_picture_refs
            except Exception:
                ComfyUIProvider = None  # type: ignore[assignment]
                bind_moss_json_picture_refs = None  # type: ignore[assignment]

            max_char_slots = 2 if (moss_edit_backend == "native" and enable_style_anchor and style_refs and mode == "t2i" and len(char_refs) <= 2) else 3
            for r in char_refs[:max_char_slots]:
                rpath = str(r["path"])
                rname = str(r.get("name") or Path(rpath).stem)
                up_bytes = _prepare_moss_charref_bytes(rpath, panel_role=panel_role, crop_single=crop_single)
                up_n = await _comfy_upload_bytes(session, base, up_bytes, f"mf_moss_ref_{uuid.uuid4().hex[:8]}.png")
                # target_scale_px=0 -> ~1MP FluxKontextImageScale (4096 tokens) for razor-sharp character identity!
                uploaded_moss_refs.append((up_n, "character", rname, 0))

            # Style Lock v2: Master Style Anchor ACTIVE on character panels & depth-redraw panels at 512x512!
            max_total_slots = 4 if moss_edit_backend == "native" else 3
            style_pic_idx: int | None = None
            if enable_style_anchor and len(uploaded_moss_refs) < max_total_slots and style_refs:
                sr = style_refs[0]
                sr_path = str(sr["path"])
                sr_name = str(sr.get("name") or "Master Style Anchor")
                up_n = await _comfy_upload_bytes(session, base, Path(sr_path).read_bytes(), f"mf_moss_style_{uuid.uuid4().hex[:8]}.png")
                uploaded_moss_refs.append((up_n, "style", sr_name, style_anchor_px))
                style_pic_idx = len(uploaded_moss_refs)

            # Optional Previous Approved Same-Scene Panel at 384x384 (576 VAE tokens) for seamless lighting/palette!
            scene_pic_idx: int | None = None
            if enable_scene_chain and (mode == "t2i" or prefer_depth_redraw) and len(uploaded_moss_refs) < max_total_slots and scene_chain_refs:
                sc_r = scene_chain_refs[0]
                sc_path = str(sc_r["path"])
                sc_name = str(sc_r.get("name") or "Previous Scene Anchor")
                up_n = await _comfy_upload_bytes(session, base, Path(sc_path).read_bytes(), f"mf_moss_scene_{uuid.uuid4().hex[:8]}.png")
                uploaded_moss_refs.append((up_n, "scene_chain", sc_name, scene_chain_px))
                scene_pic_idx = len(uploaded_moss_refs)

            char_only_refs = [(u, rl, nm) for (u, rl, nm, _sc) in uploaded_moss_refs if rl == "character"]
            if char_only_refs and bind_moss_json_picture_refs is not None:
                prompt_text = bind_moss_json_picture_refs(prompt_text, [(u, rl, nm) for (u, rl, nm, _sc) in uploaded_moss_refs])

            # Strip raw CJK character/location names from base/JSON prompt AFTER Picture N binding
            # and BEFORE single_guard (matching comfyui.py:1381) so Qwen3.5-9B never typesets CJK names.
            if mode != "inpaint" and ComfyUIProvider is not None:
                try:
                    prompt_text = ComfyUIProvider._strip_cjk_for_moss_textless_prompt(prompt_text)
                except Exception:
                    pass

            if style_pic_idx is not None:
                style_guard = (
                    f"ART STYLE ANCHOR (Picture {style_pic_idx}): Match the exact 2D anime G-pen ink line-weight, "
                    f"cel-shading flatness, skin palette, and eye proportions of Picture {style_pic_idx}; "
                    f"do NOT copy Picture {style_pic_idx}'s pose, characters, outfits, or composition."
                )
                if f"ART STYLE ANCHOR (Picture {style_pic_idx})" not in prompt_text:
                    prompt_text = f"{style_guard}\n\n{prompt_text}"

            if scene_pic_idx is not None:
                scene_guard = (
                    f"SAME-SCENE CONTINUITY ANCHOR (Picture {scene_pic_idx}): Match Picture {scene_pic_idx}'s "
                    f"continuous ambient lighting temperature, background palette, and rendering texture without copying its pose or framing."
                )
                if f"SAME-SCENE CONTINUITY ANCHOR (Picture {scene_pic_idx})" not in prompt_text:
                    prompt_text = f"{scene_guard}\n\n{prompt_text}"

            # Single-frame & solo-character structural guard for MOSS-Image (t2i full-frame generation)
            if mode == "t2i":
                scene_env_lock = str(params.get("scene_environment_lock") or "").strip()
                from mangaflow.director.prompt_compiler import is_avatar_scene

                avatar = is_avatar_scene(prompt_text)
                if scene_env_lock and not avatar and "CONTINUOUS SCENE & LIGHTING LOCK" not in prompt_text:
                    prompt_text = f"CONTINUOUS SCENE & LIGHTING LOCK: {scene_env_lock}\n\n{prompt_text}"
                single_guard = (
                    "SINGLE UNDIVIDED FULL-BLEED FRAME: render strictly ONE continuous borderless unlettered illustration "
                    "filling 100% of the canvas edge-to-edge with unified single-camera framing and clean open margins."
                )
                _crowd_or_bg_people_re = re.compile(
                    r"\b(?:crowd|commuters?|passengers?|coworkers?|colleagues?|other\s+androids?|companion\s+androids?|"
                    r"modern\s+androids?|sleek\s+androids?|android\s+assistants?|android\s+maids?|background\s+people|"
                    r"bystanders?|audience|queue|lining\s+up|pedestrians?)\b|"
                    r"社畜|同事|人群|乘客|路人|围观|观众|其他机器人|新款机器人|排着队|满是|周围",
                    re.I,
                )
                _beat_and_prompt = f"{prompt_text} {params.get('beat_summary') or ''}"
                if len(char_only_refs) == 1:
                    if _crowd_or_bg_people_re.search(_beat_and_prompt):
                        c1_name = str(char_only_refs[0][2] or "focal character")
                        single_guard += (
                            f" ENSEMBLE / CROWD SCENE GUARD: strictly match Picture 1 ONLY for the focal character ({c1_name}) "
                            "with ZERO duplicate clones of Picture 1; visibly depict the surrounding commuters, coworkers, or sleek modern companion androids "
                            "as distinct supporting figures so the contrast with the focal character reads clearly at a glance."
                        )
                    else:
                        if panel_role in ("closeup", "insert"):
                            single_guard += (
                                " SOLO CLOSE-UP ONLY: depict strictly ONE person centered as a tight head-and-shoulders "
                                "close-up with softly blurred background — strictly NEVER place a second standing body, "
                                "foreground face beside a background clone, or twin copy."
                            )
                        else:
                            single_guard += " SOLO CHARACTER ONLY: depict strictly ONE person in the entire scene — strictly NO second person, NO duplicate character, NO clone."
                        solo_clone_neg = (
                            "duplicate character, clone, twin copy, two identical girls, two identical boys, "
                            "double portrait, foreground face with background body"
                        )
                        if "foreground face with background body" not in negative_text.lower():
                            negative_text = f"{solo_clone_neg}, {negative_text}".strip(", ")
                elif len(char_only_refs) >= 2:
                    pic_bindings = "; ".join(
                        f"Picture {idx_p} = {str(nm or f'Character {idx_p}')}"
                        for idx_p, (_u, rl, nm, _sc) in enumerate(uploaded_moss_refs, start=1)
                        if rl == "character"
                    )
                    if avatar:
                        single_guard += (
                            f" CHARACTER-TO-PICTURE BINDING ({pic_bindings}): match faces and hairstyle only. "
                            "Dress each adventurer exclusively in the specified scene costume."
                        )
                    else:
                        single_guard += (
                            f" CHARACTER-TO-PICTURE BINDING ({pic_bindings}): strictly preserve EACH character's exact face, age, hairstyle, hair color, "
                            "eyewear/headwear, and STRICT COSTUME & SILHOUETTE FIDELITY (COMPLETE canonical outfit: sleeves, vest/waistcoat, apron, skirt cut/length, colors) verbatim from their assigned Picture "
                            "— NEVER swap traits, hair colors, or garments between Pictures and NEVER invent unshown outfits! "
                            "MULTI-CHARACTER STYLE, COSTUME & PROPORTION LOCK: render ALL characters in the EXACT SAME unified delicate hand-drawn anime watercolor "
                            "line weight, skin shading, and warm paper texture; strictly preserve each character's own eye color without cross-character color bleed; "
                            "strictly maintain natural slender 6.5-to-7.5-head anime body proportions (NO chibi, NO oversized head, NO squished torso)."
                        )
                    gaze_dir = str(params.get("gaze_direction") or "looking at another").strip().lower()
                    if gaze_dir != "looking at viewer":
                        single_guard += (
                            " DIALOGUE EYE-LINE & INTERACTION LOCK: characters MUST turn their heads and eyes naturally toward EACH OTHER in genuine "
                            "active conversation and spatial interaction (angled three-quarter toward their conversation partner, making authentic inter-character eye contact) "
                            "— strictly NEVER stare straight into the camera lens like a group selfie or promotional pose."
                        )
                    if re.search(r"holographic|translucent|pearlescent|iridescent|nano[\s-]*light|全息|清透|珠光|纳米", prompt_text, re.I):
                        single_guard += (
                            " HOLOGRAPHIC MATERIAL CONTRAST PRESERVATION: preserve crystal-clear translucent glowing cyan holographic optics, "
                            "luminous light-projection lace/headband/neck circuits, iridescent starry fabric sheen, and pearlescent gloss highlights on sci-fi android elements "
                            "— NEVER flatten glowing translucent holograms into dull opaque matte chalk."
                        )
                if "SINGLE UNDIVIDED FULL-BLEED FRAME" not in prompt_text:
                    if re.search(r"\banime\b|\bmanga\b|\bwatercolor\b|水彩|日漫|动画", prompt_text, re.I):
                        single_guard += (
                            " HARD 2D ANIME STYLE & SKIN-TONE LOCK: render strictly in unified modern Japanese 2D cel-watercolor anime lineart "
                            "with crisp thin dark-sepia G-pen outlines, clean flat-to-soft 2D cel skin shading, and consistent fair-light warm pale-ivory "
                            "anime skin tone matching each character's reference Picture verbatim — strictly NO semi-realistic skin pores, NO heavy Western "
                            "cross-hatching, NO oil-painterly bronze/olive tanned skin drift."
                        )
                    if prompt_text.lstrip().startswith("{"):
                        try:
                            _pg = json.loads(prompt_text)
                            if isinstance(_pg, dict) and isinstance(_pg.get("summary"), dict):
                                _pg["summary"]["caption"] = f"{single_guard} {_pg['summary'].get('caption', '')}".strip()
                                prompt_text = json.dumps(_pg, ensure_ascii=False)
                        except Exception:
                            prompt_text = f"{single_guard}\n\n{prompt_text}"
                    else:
                        prompt_text = f"{single_guard}\n\n{prompt_text}"

            if "multi-panel comic page" not in negative_text.lower():
                negative_text = (
                    f"{negative_text}, multi-panel comic page, multiple panels, split screen, vertical panel divider, "
                    "horizontal panel border, speech bubble, dialogue text, chinese text, japanese katakana, "
                    "multiple views, character turnaround sheet, duplicate clone person, two identical people, "
                    "cross-eyed, strabismus, misaligned pupils, claw hand, deformed fingers, extra fingers"
                ).strip(", ")
            if (
                mode == "t2i"
                and re.search(r"\banime\b|\bmanga\b|\bwatercolor\b|水彩|日漫|动画", prompt_text, re.I)
                and "semi-realistic" not in negative_text.lower()
            ):
                negative_text = (
                    f"{negative_text}, semi-realistic, realistic skin pores, photorealistic lighting, heavy realistic skin shading, "
                    "heavy realistic cross-hatching, Western comic shading, oil painting, 3D subsurface scattering, "
                    "darkened tanned skin drift, bronze olive skin drift, realistic nose, realistic lips, "
                    "digital art portrait, 3d shading, western fine art portrait, thick painted eyelashes"
                ).strip(", ")
            gaze_dir_neg = str(params.get("gaze_direction") or "looking at another").strip().lower()
            if (
                mode == "t2i"
                and len(char_only_refs) >= 2
                and gaze_dir_neg != "looking at viewer"
                and "looking at viewer" not in negative_text.lower()
            ):
                negative_text = (
                    f"{negative_text}, looking at viewer, staring at camera, direct eye contact with camera, "
                    "facing straight at camera, group photo pose, posing for camera, camera selfie"
                ).strip(", ")

            # Auto-attach CharRef LoRA when configured & available on ComfyUI!
            charref_lora = str(params.get("moss_charref_lora") if params.get("moss_charref_lora") is not None else "moss_image_charref_v2.safetensors").strip()
            existing_l = {str(l.get("name") or "").lower() for l in loras_list}
            if charref_lora and charref_lora.lower() not in existing_l:
                matched_cr = _match_comfy_lora_name(charref_lora, avail_loras, _loras_probed)
                if matched_cr or not avail_loras:
                    eff_cr_str = (
                        0.65
                        if (prefer_depth_redraw and not char_only_refs)
                        else float(params.get("moss_charref_strength") if params.get("moss_charref_strength") is not None else 0.90)
                    )
                    loras_list.append({
                        "name": matched_cr or charref_lora,
                        "strength": eff_cr_str,
                        "enabled": True,
                    })

            req_fmt = str(params.get("moss_edit_format") or "auto")
            if req_fmt != "auto":
                moss_edit_format = req_fmt
            elif any(("moss_image_edit" in str(l.get("name") or "").lower() or "moss-image-edit" in str(l.get("name") or "").lower()) and "charref" not in str(l.get("name") or "").lower() for l in loras_list):
                moss_edit_format = "Moss-Image-Edit"
            else:
                moss_edit_format = "ai-toolkit" if bool(params.get("moss_kv_cache", True)) else "ai-toolkit (kv_cache off)"

        # Also strip raw CJK tokens when running without active MOSS refs (e.g. Panel-1 depth redraw or ref-less T2I)
        if mode != "inpaint" and not (moss_edit_backend != "none" and has_active_moss_refs):
            try:
                from mangaflow.providers.comfyui import ComfyUIProvider

                prompt_text = ComfyUIProvider._strip_cjk_for_moss_textless_prompt(prompt_text)
            except Exception:
                pass

        # Prepend high-priority anti-bubble/anti-text/anti-washout tokens at the FRONT of negative_text
        # on all non-Moss-Image-Edit MOSS paths for maximum Qwen3.5-9B negative CFG suppression.
        if moss_edit_format != "Moss-Image-Edit" and "dashed speech bubble" not in negative_text.lower():
            front_neg = (
                "4koma, yonkoma, four-panel, comic strip, multi-panel comic page, split screen, diptych, triptych, "
                "vertical divider, white gutter, black divider line, panel grid, collage, "
                "speech bubble, word balloon, dashed speech bubble, thought bubble, caption box, corner text box, "
                "dialogue text, japanese text, hiragana, katakana, kanji, chinese text, sfx text, onomatopoeia, "
                "watermark, signature, overexposed whiteout, bleached highlights"
            )
            negative_text = f"{front_neg}, {negative_text}".strip(", ")

    # On multi-character MOSS-Image scenes, calibrate image_strength when at default >=1.0:
    # - 2 characters: x0.90 preserves hand-drawn watercolor softness without white-BG turnaround flattening;
    # - 3+ characters: x0.95 counteracts 3-way Qwen3.5-9B vision attention dilution so costume cuts stay faithful!
    raw_img_str = float(params.get("moss_image_strength") if params.get("moss_image_strength") is not None else 1.0)
    if architecture == "moss_image" and is_sketch_commercial_redraw and raw_img_str >= 0.90:
        eff_moss_img_str = 0.72 if moss_edit_format == "Moss-Image-Edit" else 0.80
    elif architecture == "moss_image" and raw_img_str >= 0.98 and len(uploaded_moss_refs) >= 3:
        eff_moss_img_str = round(max(0.80, raw_img_str * 0.95), 3)
    elif architecture == "moss_image" and raw_img_str >= 0.98 and len(uploaded_moss_refs) == 2:
        eff_moss_img_str = round(max(0.75, raw_img_str * 0.90), 3)
    else:
        eff_moss_img_str = raw_img_str

    wf = _build_comfyui_workflow(
        prompt=prompt_text,
        negative=negative_text,
        width=int(params.get("width") or 1024),
        height=int(params.get("height") or 1024),
        seed=seed,
        steps=int(params.get("steps") or (36 if architecture == "moss_image" else 28)),
        cfg=float(
            (3.0 if is_sketch_commercial_redraw else min(2.5, float(params.get("cfg") or 2.5)))
            if (architecture == "moss_image" and moss_edit_format == "Moss-Image-Edit" and source_path)
            else (params.get("cfg") or (3.0 if architecture == "moss_image" else 4.5))
        ),
        sampler_name=str(params.get("sampler_name") or ("euler" if architecture == "moss_image" else "er_sde")),
        scheduler=str(params.get("scheduler") or "simple"),
        model_name=str(params.get("model") or (DEFAULT_MOSS_MODEL if architecture == "moss_image" else DEFAULT_ANIMA_MODEL)),
        architecture=architecture,
        clip_name=str(params.get("clip_name") or ""),
        clip_device=str(params.get("clip_device") or "default"),
        vae_name=str(params.get("vae_name") or ""),
        vae_tiled=bool(params.get("vae_tiled", False)),
        loras=loras_list,
        mode=mode,
        denoise=float(params.get("denoise") if params.get("denoise") is not None else 0.65),
        mask_expand=int(params.get("mask_expand") if params.get("mask_expand") is not None else 8),
        uploaded_image_name=uploaded_img,
        uploaded_mask_name=uploaded_mask,
        flow_shift=params.get("flow_shift"),
        moss_skip_neg_layer=params.get("moss_skip_neg_layer", 22),
        moss_edit_backend=moss_edit_backend,
        moss_edit_format=moss_edit_format,
        moss_kv_cache=bool(params.get("moss_kv_cache", True)),
        moss_image_strength=eff_moss_img_str,
        uploaded_moss_refs=uploaded_moss_refs,
        available_nodes=moss_nodes,
        source_panel_path=source_path,
        source_image_bytes=source_image_bytes,
        moss_structure_retry=bool(params.get("_moss_structure_retry")),
        moss_depth_control_lora=depth_lora,
        moss_depth_strength=params.get("_depth_strength"),
        moss_depth_end=params.get("_depth_end"),
        anima_lllite_model=lllite,
        is_monochrome=bool(params.get("monochrome")),
        moss_commercial_redraw=is_sketch_commercial_redraw or bool(params.get("_force_depth_control")),
    )

    if source_path and mode == "i2i" and architecture == "moss_image":
        params["_moss_source_edit"] = bool(moss_source_edit_lora)
        if moss_source_edit_lora:
            params["denoise"] = wf["7"]["inputs"]["denoise"]

    # Automatic VRAM hygiene for heavy MOSS-Image multi-ref workflows (prevents 24GB WDDM shared-VRAM thrash!)
    if architecture == "moss_image":
        try:
            need_unload = len(uploaded_moss_refs) >= 2
            if not need_unload:
                async with session.get(f"{base}/system_stats", timeout=aiohttp.ClientTimeout(total=3)) as sr:
                    if sr.status == 200:
                        sdata = await sr.json()
                        devs = sdata.get("devices") or []
                        if devs and int(devs[0].get("vram_free") or 0) < 7 * 1024 * 1024 * 1024:
                            need_unload = True
            async with session.post(
                f"{base}/free",
                json={"unload_models": bool(need_unload), "free_memory": True},
                timeout=aiohttp.ClientTimeout(total=5),
            ) as _fr:
                await _fr.read()
        except Exception:
            pass

    raw_png = await _submit_comfyui_workflow_and_wait(
        session,
        base,
        wf,
        timeout_seconds=float(params.get("timeout_seconds") or 360),
        on_progress=on_progress,
    )
    return raw_png, seed


async def run_external_api_generation(
    session: aiohttp.ClientSession,
    params: dict[str, Any],
    *,
    source_image_bytes: bytes | None = None,
    mask_image_bytes: bytes | None = None,
    reference_paths: list[str] | None = None,
) -> tuple[bytes, int]:
    """Run image generation/edit via External API (Google Nano Banana OR OpenAI-compatible endpoint)."""
    api_type = str(params.get("api_type") or "nano_banana").lower()
    model = str(params.get("model") or ("gemini-3.1-flash-image" if api_type == "nano_banana" else "gpt-image-1"))
    api_key = str(params.get("api_key") or "").strip()
    base_url = str(params.get("base_url") or "").strip()
    prompt = str(params.get("prompt_natural") or params.get("prompt") or params.get("prompt_danbooru") or "").strip()
    negative = str(params.get("negative_prompt") or "").strip()
    mode = str(params.get("mode") or "t2i").lower()
    width = int(params.get("width") or 1024)
    height = int(params.get("height") or 1024)
    seed = int(params.get("seed", -1))
    if seed < 0:
        seed = random.randint(1, 2**31 - 1)

    if mode == "inpaint" and mask_image_bytes:
        prompt = (
            "Localized manga panel edit: ONLY modify the area marked white in the provided mask image "
            "while keeping everything outside the mask 100% identical in style, linework, colors, and composition. "
            f"Edit instruction: {prompt}"
        )
    if negative:
        prompt = f"{prompt}\nAvoid: {negative}"

    if api_type == "nano_banana":
        from mangaflow.core.config import AuthConfig, NanoBananaConfig
        from mangaflow.providers.base import ImageGenRequest, ReferenceAttachment
        from mangaflow.providers.nano_banana import NanoBananaProvider

        protocol = str(params.get("protocol") or "interactions")
        resolved_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        auth_mode = str(params.get("auth_mode") or ("api_key" if resolved_key else "gcloud_adc"))
        nb_cfg = NanoBananaConfig(
            protocol=protocol if protocol in ("interactions", "generate_content", "vertex_ai", "openai_compat") else "interactions",
            base_url=base_url or "https://generativelanguage.googleapis.com/v1beta",
            model=model,
            image_size=str(params.get("image_size") or "2K") if params.get("image_size") in ("1K", "2K", "4K", "") else "2K",
            auth=AuthConfig(
                mode=auth_mode if auth_mode in ("api_key", "bearer_token", "gcloud_adc", "none") else "api_key",
                api_key=resolved_key,
                bearer_token=api_key if auth_mode == "bearer_token" else "",
            ),
            min_request_interval_seconds=1.0,
        )
        provider = NanoBananaProvider(nb_cfg)
        tmp_dir = Path(os.environ.get("TEMP", ".")) / "mangaflow_studio_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        out_p = tmp_dir / f"nb_{uuid.uuid4().hex[:10]}.png"
        src_p: str | None = None
        refs: list[ReferenceAttachment] = []
        if source_image_bytes:
            sp = tmp_dir / f"nb_src_{uuid.uuid4().hex[:8]}.png"
            sp.write_bytes(source_image_bytes)
            src_p = str(sp)
        if mask_image_bytes and mode == "inpaint":
            mp = tmp_dir / f"nb_mask_{uuid.uuid4().hex[:8]}.png"
            mp.write_bytes(mask_image_bytes)
            refs.append(ReferenceAttachment(id="mask", path=str(mp), role="other", name="inpaint mask (white = edit region)"))
        for i, rp in enumerate(reference_paths or []):
            if rp and Path(rp).is_file():
                refs.append(ReferenceAttachment(id=f"ref_{i}", path=rp, role="character", name=Path(rp).stem))
        req = ImageGenRequest(
            panel_id=str(params.get("panel_id") or "studio_panel"),
            prompt_natural=prompt,
            negative_prompt=negative,
            width=width,
            height=height,
            seed=seed,
            source_image_path=src_p,
            references=refs,
            output_path=str(out_p),
        )
        res = await provider.generate(req)
        return Path(res.output_path).read_bytes(), seed

    # OpenAI-compatible image endpoint (`/v1/images/generations` or `/v1/images/edits`)
    resolved_key = api_key or os.environ.get("OPENAI_API_KEY") or ""
    endpoint_base = (base_url or "https://api.openai.com/v1").rstrip("/")
    headers = {"Authorization": f"Bearer {resolved_key}"} if resolved_key else {}

    ratio = width / max(1, height)
    size = "1536x1024" if ratio > 1.2 else ("1024x1536" if ratio < 0.83 else "1024x1024")
    if source_image_bytes and mode in ("i2i", "inpaint"):
        form = aiohttp.FormData()
        form.add_field("model", model)
        form.add_field("prompt", prompt)
        form.add_field("size", size)
        form.add_field("image", source_image_bytes, filename="source.png", content_type="image/png")
        if mask_image_bytes and mode == "inpaint":
            m_l = Image.open(io.BytesIO(mask_image_bytes)).convert("L")
            rgba_mask = Image.new("RGBA", m_l.size, (0, 0, 0, 255))
            inv_alpha = m_l.point(lambda p: 0 if p > 127 else 255)
            rgba_mask.putalpha(inv_alpha)
            mbuf = io.BytesIO()
            rgba_mask.save(mbuf, format="PNG")
            form.add_field("mask", mbuf.getvalue(), filename="mask.png", content_type="image/png")
        async with session.post(f"{endpoint_base}/images/edits", headers=headers, data=form) as resp:
            if resp.status >= 400:
                raise RuntimeError(f"External API edit failed ({resp.status}): {(await resp.text())[:400]}")
            data = await resp.json()
    else:
        payload = {
            "model": model,
            "prompt": prompt,
            "size": size,
            "response_format": "b64_json",
        }
        async with session.post(
            f"{endpoint_base}/images/generations",
            headers={**headers, "Content-Type": "application/json"},
            json=payload,
        ) as resp:
            if resp.status >= 400:
                raise RuntimeError(f"External API generation failed ({resp.status}): {(await resp.text())[:400]}")
            data = await resp.json()

    entry = (data.get("data") or [{}])[0]
    if entry.get("b64_json"):
        return base64.b64decode(entry["b64_json"]), seed
    if entry.get("url"):
        async with session.get(entry["url"]) as ir:
            ir.raise_for_status()
            return await ir.read(), seed
    raise RuntimeError(f"External API returned no image: {str(data)[:300]}")


def _ensure_baseline_v1_archived(project_dir: Path, panel_id: str, existing_img: Path | None) -> None:
    """Archive pre-edit artwork as v1 WITH full params, or backfill legacy v1 lacking nested `generation_params`."""
    if existing_img is None or not existing_img.is_file():
        return
    vpath = project_dir / "history" / panel_id / "versions.json"
    existing_versions = _read_json(vpath)
    param_keys = (
        "provider", "model", "architecture", "clip_name", "clip_device", "vae_name", "vae_tiled", "loras",
        "steps", "cfg", "sampler_name", "scheduler", "seed", "width", "height",
        "denoise", "redraw_mode", "prompt_natural", "prompt_danbooru",
        "negative_prompt", "enable_pop_out", "bg_focus_strength", "style_overrides",
        *BG_DEDETAIL_PARAM_KEYS,
    )
    if isinstance(existing_versions, list) and len(existing_versions) > 0:
        # Backfill a legacy single-version v1 lacking `generation_params` BEFORE v2 mutates manifest/meta!
        if len(existing_versions) == 1 and not isinstance(existing_versions[0].get("generation_params"), dict):
            try:
                pre_params = get_panel_generation_params(project_dir, panel_id)
                existing_versions[0]["generation_params"] = {k: pre_params.get(k) for k in param_keys}
                _write_json(vpath, existing_versions)
            except Exception:
                pass
        return
    try:
        from mangaflow.core.history import RenderHistoryStore

        pre_params = get_panel_generation_params(project_dir, panel_id)
        store = RenderHistoryStore(project_dir)
        store.record(
            panel_id,
            existing_img,
            action="initial",
            provider=str(pre_params.get("provider") or ""),
            model=str(pre_params.get("model") or ""),
            seed=int(pre_params.get("seed") or 0),
            prompt=str(pre_params.get("prompt_danbooru") or pre_params.get("prompt_natural") or ""),
            references=[r["path"] for r in (pre_params.get("references") or []) if isinstance(r, dict) and r.get("path")],
        )
        versions = _read_json(vpath) or []
        if versions:
            versions[-1]["generation_params"] = {k: pre_params.get(k) for k in param_keys}
            _write_json(vpath, versions)
    except Exception:
        pass


def record_panel_render(
    project_dir: Path,
    panel_id: str,
    image_path: Path,
    *,
    params: dict[str, Any],
    action: str = "regenerate",
    provider: str = "",
    model: str = "",
    seed: int = 0,
    edit_instruction: str = "",
) -> dict[str, Any]:
    """Archive render into `history/<panel_id>/versions.json` WITH full `generation_params` + update manifest & workbench_meta."""
    from mangaflow.core.history import RenderHistoryStore

    store = RenderHistoryStore(project_dir)
    prompt_str = str(params.get("prompt_danbooru") or params.get("prompt_natural") or params.get("prompt") or "")
    entry = store.record(
        panel_id,
        image_path,
        action=action,
        provider=provider or str(params.get("provider") or ""),
        model=model or str(params.get("model") or ""),
        seed=int(seed),
        prompt=prompt_str,
        edit_instruction=edit_instruction,
        references=[r["path"] for r in (params.get("references") or []) if isinstance(r, dict) and r.get("path")],
    )
    vpath = project_dir / "history" / panel_id / "versions.json"
    versions = _read_json(vpath) or []
    version_num = int((versions[-1].get("version") if versions else 1) or len(versions) or 1)
    clean_params: dict[str, Any] = {
        "provider": provider or str(params.get("provider") or ""),
        "model": model or str(params.get("model") or ""),
        "architecture": str(params.get("architecture") or "anima"),
        "clip_name": str(params.get("clip_name") or ""),
        "clip_device": str(params.get("clip_device") or "default"),
        "vae_name": str(params.get("vae_name") or ""),
        "vae_tiled": bool(params.get("vae_tiled", False)),
        "loras": params.get("loras") or [],
        "steps": int(params.get("steps") or 28),
        "cfg": float(params.get("cfg") or 4.5),
        "sampler_name": str(params.get("sampler_name") or "er_sde"),
        "scheduler": str(params.get("scheduler") or "simple"),
        "seed": int(seed),
        "width": int(params.get("width") or 1024),
        "height": int(params.get("height") or 1024),
        "denoise": float(params.get("denoise") if params.get("denoise") is not None else 0.65),
        "redraw_mode": str(params.get("redraw_mode") or "auto"),
        "prompt_natural": str(params.get("prompt_natural") or params.get("prompt") or ""),
        "prompt_danbooru": str(params.get("prompt_danbooru") or params.get("prompt") or ""),
        "negative_prompt": str(params.get("negative_prompt") or ""),
        "flow_shift": float(params["flow_shift"]) if params.get("flow_shift") is not None else None,
        "moss_skip_neg_layer": params.get("moss_skip_neg_layer"),
        "moss_image_strength": float(params["moss_image_strength"]) if params.get("moss_image_strength") is not None else None,
        "moss_charref_strength": float(params["moss_charref_strength"]) if params.get("moss_charref_strength") is not None else None,
        "moss_edit_format": str(params.get("moss_edit_format") or ""),
        "style_anchor_used": (
            ""
            if str(params.get("style_anchor_skipped_reason") or "").strip()
            else str(
                params.get("_effective_style_anchor_path")
                or (
                    (params.get("style_bible") or {}).get("master_style_anchor_path")
                    if isinstance(params.get("style_bible"), dict)
                    else ""
                )
                or ""
            )
        ),
        "style_anchor_skipped_reason": str(params.get("style_anchor_skipped_reason") or ""),
        "active_version": version_num,
    }
    if "enable_pop_out" in params and params["enable_pop_out"] is not None:
        clean_params["enable_pop_out"] = bool(params["enable_pop_out"])
    if "bg_focus_strength" in params and params["bg_focus_strength"] is not None:
        clean_params["bg_focus_strength"] = max(0.0, min(1.0, float(params["bg_focus_strength"])))
    if isinstance(params.get("style_overrides"), dict):
        clean_params["style_overrides"] = params["style_overrides"]
    for bg_k in BG_DEDETAIL_PARAM_KEYS:
        if bg_k in params and params[bg_k] is not None:
            clean_params[bg_k] = params[bg_k]
    if versions:
        versions[-1]["generation_params"] = clean_params
        _write_json(vpath, versions)
        entry = versions[-1]

    save_workbench_panel_params(project_dir, panel_id, clean_params)

    mpath = project_dir / "manifest.json"
    manifest = _read_json(mpath)
    if isinstance(manifest, dict):
        for pg in manifest.get("pages") or []:
            for pnl in pg.get("panels") or []:
                if pnl.get("id") == panel_id:
                    pnl["image_path"] = str(image_path)
                    pnl["seed"] = int(seed)
                    pnl["status"] = "generated"
                    if clean_params["prompt_natural"]:
                        pnl["prompt_natural"] = clean_params["prompt_natural"]
                    if clean_params["prompt_danbooru"]:
                        pnl["prompt_danbooru"] = clean_params["prompt_danbooru"]
                    if clean_params["negative_prompt"]:
                        pnl["negative_prompt"] = clean_params["negative_prompt"]
                    pnl["gen_size"] = [clean_params["width"], clean_params["height"]]
        _write_json(mpath, manifest)

    try:
        full_params = get_panel_generation_params(project_dir, panel_id)
    except Exception:
        full_params = {**clean_params, "panel_id": panel_id, "references": [], "versions": versions}

    return {"version_entry": entry, "generation_params": full_params}


async def execute_panel_operation(
    *,
    session: aiohttp.ClientSession,
    projects_dir: Path,
    comfy_url: str,
    payload: dict[str, Any],
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Unified handler for single-panel / arbitrary-image regenerate (T2I/I2I), localized edit, or masked inpaint.

    Supports `target_kind`:
      - "panel" (default): saves to `<project>/panels/<panel_id>.png` + archives render version
      - "character_ref": saves to `<project>/references/ref_<target_id>.png` + updates manifest character ref
      - "location_ref": saves to `<project>/references/ref_<target_id>_establishing.png` + updates manifest location ref
      - "page": saves to `<project>/pages/page_<NN>.png`
      - "standalone": arbitrary uploaded/local image without requiring a project; saves to `_inpaint_outputs/`
    """
    raw_provider = str(payload.get("provider") or "comfyui").strip().lower()
    if raw_provider in LEGACY_AGY_PROVIDERS:
        raise ValueError("不支持 provider='agy_image_generator'，工作台仅支持 'comfyui' 与 'external_api' 生图。")
    provider = "external_api" if raw_provider in ("external_api", "nano_banana", "openai", "openai_compat") else "comfyui"
    mode = str(payload.get("mode") or "t2i").lower()
    if mode == "edit":
        mode = "i2i"
    target_kind = str(payload.get("target_kind") or "panel").lower()
    if target_kind not in ("panel", "character_ref", "location_ref", "page", "standalone"):
        target_kind = "panel"

    project_id = str(payload.get("project_id") or "").strip()
    if not project_id or target_kind == "standalone":
        project_id = "_scratch" if target_kind == "standalone" else (project_id or "_scratch")
    target_id = str(payload.get("target_id") or payload.get("panel_id") or "").strip()
    panel_id = str(payload.get("panel_id") or target_id or f"img_{uuid.uuid4().hex[:6]}").strip()
    target_id = target_id or panel_id
    edit_instruction = str(payload.get("edit_instruction") or "").strip()

    params = dict(payload)
    if edit_instruction:
        base_nat = str(params.get("prompt_natural") or params.get("prompt") or "").strip()
        base_dan = str(params.get("prompt_danbooru") or base_nat).strip()
        if not base_nat:
            params["prompt_natural"] = edit_instruction
        elif not base_nat.startswith(edit_instruction):
            params["prompt_natural"] = f"{edit_instruction}. {base_nat}".strip(". ")
        if not base_dan:
            params["prompt_danbooru"] = edit_instruction
        elif not base_dan.startswith(edit_instruction):
            params["prompt_danbooru"] = f"{edit_instruction}, {base_dan}".strip(", ")

    pdir: Path | None = None
    if target_kind != "standalone" and project_id and project_id != "_scratch":
        try:
            pdir = _resolve_project_dir(projects_dir, project_id)
        except FileNotFoundError:
            if target_kind in ("character_ref", "location_ref", "page"):
                raise
            pdir = None

    # Resolve target output path & existing image candidate
    existing_target_file: Path | None = None
    safe_tid = re.sub(r"[^0-9A-Za-z_-]+", "_", target_id).strip("_") or "asset"
    if target_kind == "standalone":
        out_dir = projects_dir / "_inpaint_outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"inpaint_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.png"
    elif target_kind == "character_ref" and pdir is not None:
        mdata = _read_json(pdir / "manifest.json") or {}
        ch_entry = next((c for c in (mdata.get("characters") or []) if isinstance(c, dict) and c.get("id") == target_id), None)
        existing_target_file = resolve_project_asset(
            pdir,
            (ch_entry or {}).get("reference_sheet_path"),
            [pdir / "references" / f"ref_{safe_tid}.png"],
        )
        out_path = pdir / "references" / f"ref_{safe_tid}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
    elif target_kind == "location_ref" and pdir is not None:
        mdata = _read_json(pdir / "manifest.json") or {}
        loc_entry = next((l for l in (mdata.get("locations") or []) if isinstance(l, dict) and l.get("id") == target_id), None)
        ref_map = (loc_entry or {}).get("reference_sheet_paths") or {}
        existing_target_file = resolve_project_asset(
            pdir,
            ref_map.get("wide") or ref_map.get("establishing"),
            [
                pdir / "references" / f"ref_{safe_tid}_establishing.png",
                pdir / "references" / f"ref_{safe_tid}_wide.png",
            ],
        )
        out_path = existing_target_file or (pdir / "references" / f"ref_{safe_tid}_establishing.png")
        out_path.parent.mkdir(parents=True, exist_ok=True)
    elif target_kind == "page" and pdir is not None:
        pg_num = max(1, int(re.sub(r"[^0-9]", "", target_id) or "1"))
        out_path = pdir / "pages" / f"page_{pg_num:02d}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        existing_target_file = out_path if out_path.is_file() else None
    elif pdir is not None:
        out_dir = pdir / "panels"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{panel_id}.png"
        existing_target_file = resolve_project_asset(pdir, None, [out_path])
    else:
        out_path = projects_dir / "_studio_scratch" / f"{panel_id}_{uuid.uuid4().hex[:6]}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Resolve source_bytes (explicit data URL -> explicit local path -> target file on disk)
    source_bytes: bytes | None = None
    mask_bytes: bytes | None = None
    if payload.get("source_image_data_url"):
        source_bytes = _decode_data_url(str(payload["source_image_data_url"]))
    elif payload.get("source_image_path"):
        sp = Path(str(payload["source_image_path"]))
        if not sp.is_file():
            raise FileNotFoundError(f"source_image_path not found: {sp}")
        source_bytes = sp.read_bytes()
    elif existing_target_file is not None and mode in ("i2i", "inpaint"):
        source_bytes = existing_target_file.read_bytes()

    source_params: dict[str, Any] = {}
    if pdir is not None and target_kind == "panel":
        manifest = _read_json(pdir / "manifest.json") or {}
        match = next(((pg, pnl) for pg in manifest.get("pages", []) for pnl in pg.get("panels", [])
                      if pnl.get("id") == panel_id), None)
        if match:
            page, panel = match
            original = bind_panel_source(pdir, manifest, page, panel, source_params,
                                         denoise_override=payload.get("denoise"))
            if original is not None:
                if mode == "inpaint":
                    # The mask belongs to the current render. Preserve those exact pixels.
                    source_bytes = source_bytes or original
                    source_params["mode"] = "inpaint"
                else:
                    source_bytes, mode = original, "i2i"
        elif manifest.get("mode") == "manga2manga":
            raise ValueError(f"Unknown redraw panel {panel_id}")
    if payload.get("mask_image_data_url"):
        mask_bytes = _decode_data_url(str(payload["mask_image_data_url"]))
    elif payload.get("mask_path"):
        mp = Path(str(payload["mask_path"]))
        if not mp.is_file():
            raise FileNotFoundError(f"mask_path not found: {mp}")
        mask_bytes = mp.read_bytes()

    # Pre-edit archival backup
    if pdir is not None and existing_target_file is not None:
        if target_kind == "panel":
            _ensure_baseline_v1_archived(pdir, panel_id, existing_target_file)
        elif target_kind in ("character_ref", "location_ref"):
            _archive_aux_asset(pdir, f"ref_{safe_tid}", existing_target_file)
        elif target_kind == "page":
            pg_num = max(1, int(re.sub(r"[^0-9]", "", target_id) or "1"))
            _archive_aux_asset(pdir, f"page_{pg_num:02d}", existing_target_file)

    # Prepare Before-image data URL + optional Crop-Only High-Detail Inpaint
    orig_full_img: Image.Image | None = None
    mask_full_img: Image.Image | None = None
    before_data_url = ""
    if source_bytes:
        orig_full_img = Image.open(io.BytesIO(source_bytes)).convert("RGB")
        before_data_url = _pil_to_data_url(orig_full_img, "PNG")
    if mask_bytes:
        mask_full_img = Image.open(io.BytesIO(mask_bytes)).convert("L")
        if orig_full_img is not None and mask_full_img.size != orig_full_img.size:
            mask_full_img = mask_full_img.resize(orig_full_img.size, Image.Resampling.NEAREST)

    inpaint_crop_only = bool(payload.get("inpaint_crop_only", False))
    crop_padding = max(0, min(512, int(payload.get("crop_padding") if payload.get("crop_padding") is not None else 64)))
    feather = max(0, min(64, int(payload.get("feather_radius") if payload.get("feather_radius") is not None else 8)))
    keep_original_size = bool(payload.get("keep_original_size", False))

    backend_source_bytes = source_bytes
    backend_mask_bytes = mask_bytes
    crop_box: tuple[int, int, int, int] | None = None
    # Inherit locked project defaults & panel metadata BEFORE overlaying explicit payload overrides
    # so single-panel regeneration / MCP / RightInspector NEVER drops locked style LoRAs, sampler,
    # CFG, steps, negative prompt, CharRef sheets, or Golden Style Anchor!
    inherited_base: dict[str, Any] = {}
    if pdir is not None:
        wb_meta = load_workbench_meta(pdir)
        wb_defs = wb_meta.get("defaults") if isinstance(wb_meta.get("defaults"), dict) else {}
        if target_kind == "panel":
            try:
                panel_gp = get_panel_generation_params(pdir, panel_id)
                if bool(params.get("use_project_defaults", False)):
                    # Reset style/engine knobs cleanly back to locked project defaults while keeping panel prompt/refs/size
                    reset_keys = (
                        "provider", "architecture", "model", "clip_name", "clip_device", "vae_name", "vae_tiled",
                        "loras", "steps", "cfg", "sampler_name", "scheduler", "flow_shift",
                        "moss_skip_neg_layer", "moss_kv_cache", "moss_charref_lora", "moss_charref_strength",
                        "moss_image_strength", "moss_charref_crop_single_view", "moss_edit_node_mode", "moss_edit_format",
                        *BG_DEDETAIL_PARAM_KEYS,
                    )
                    inherited_base = dict(panel_gp)
                    for rk in reset_keys:
                        if rk in wb_defs and wb_defs[rk] is not None:
                            inherited_base[rk] = wb_defs[rk]
                else:
                    inherited_base = {**wb_defs, **panel_gp}
                    # Guard against a previously drifted empty-LoRA history snapshot shadowing locked project LoRAs
                    saved_pm = (wb_meta.get("panels") or {}).get(panel_id) or {}
                    if "loras" not in saved_pm and wb_defs.get("loras") and not inherited_base.get("loras"):
                        inherited_base["loras"] = wb_defs["loras"]
            except Exception:
                inherited_base = dict(wb_defs)
        else:
            inherited_base = dict(wb_defs)

    explicit_overrides = {k: v for k, v in params.items() if v is not None}
    # Preserve inherited list/string defaults when payload omits them or passes empty string for non-prompt tech fields
    if inherited_base:
        for keep_key in ("model", "clip_name", "vae_name", "sampler_name", "scheduler", "negative_prompt", "moss_charref_lora", "moss_edit_node_mode", "moss_edit_format"):
            if keep_key in explicit_overrides and explicit_overrides[keep_key] == "" and inherited_base.get(keep_key):
                explicit_overrides.pop(keep_key, None)
        # Style Lock v2: UNION-merge negative_prompt instead of overwriting base character/style guards!
        if inherited_base.get("negative_prompt") and explicit_overrides.get("negative_prompt"):
            from .style_lock import union_negative_prompts

            explicit_overrides["negative_prompt"] = union_negative_prompts(
                str(inherited_base.get("negative_prompt") or ""),
                str(explicit_overrides.get("negative_prompt") or ""),
            )
        # If payload passes explicit references without `style` anchor, append project's inherited `style` anchor automatically
        if isinstance(explicit_overrides.get("references"), list) and inherited_base.get("references"):
            exp_paths = {str(r.get("path") or "") for r in explicit_overrides["references"] if isinstance(r, dict)}
            inherited_styles = [
                r for r in inherited_base["references"]
                if isinstance(r, dict) and str(r.get("role") or "").lower() == "style" and str(r.get("path") or "") not in exp_paths
            ]
            if inherited_styles:
                explicit_overrides["references"] = [*explicit_overrides["references"], *inherited_styles]

    eff_params = {**inherited_base, **explicit_overrides, **source_params}
    # Defense-in-depth Cast-Subset Anchor Safety Gate (`#324`) for explicit caller-supplied `style`/`scene_chain` refs:
    if pdir is not None and isinstance(eff_params.get("references"), list):
        from .style_lock import resolve_panel_cast_ids_for_asset

        m_gate = _read_json(pdir / "manifest.json")
        if isinstance(m_gate, dict):
            enriched_refs: list[dict[str, Any]] = []
            for r_item in eff_params["references"]:
                if isinstance(r_item, dict) and str(r_item.get("role") or "").lower() in ("style", "scene_chain") and "anchor_char_ids" not in r_item and r_item.get("path"):
                    r_copy = dict(r_item)
                    r_copy["anchor_char_ids"] = resolve_panel_cast_ids_for_asset(pdir, m_gate, r_item["path"])
                    enriched_refs.append(r_copy)
                else:
                    enriched_refs.append(r_item)
            eff_params["references"] = enriched_refs
    # Optional per-inpaint material profile (e.g. `holographic_gloss` dials down matte watercolor LoRA ONLY on the
    # masked futuristic sci-fi character while preserving locked project LoRAs in workbench_meta.json!)
    mat_profile = str(payload.get("material_profile") or "").strip().lower()
    if mode == "inpaint" and mat_profile == "holographic_gloss" and not payload.get("loras"):
        tuned_loras: list[dict[str, Any]] = []
        for lr in (eff_params.get("loras") or []):
            if not isinstance(lr, dict):
                continue
            item = dict(lr)
            ln_low = str(item.get("name") or "").lower()
            if "watercolor" in ln_low or "dayama" in ln_low:
                item["strength"] = round(min(float(item.get("strength") or 0.4), 0.10), 2)
            elif "anime" in ln_low:
                item["strength"] = round(max(float(item.get("strength") or 0.38), 0.45), 2)
            tuned_loras.append(item)
        eff_params["loras"] = tuned_loras
    # Respect explicit provider switch (e.g. comfyui -> external_api) without leaking mismatched model names
    if payload.get("provider") and provider == "external_api" and not payload.get("model"):
        if str(eff_params.get("model") or "").endswith(".safetensors"):
            eff_params["model"] = "gpt-image-1" if str(eff_params.get("api_type") or "") == "openai_compat" else "gemini-3.1-flash-image"
    elif payload.get("provider") and provider == "comfyui" and not payload.get("model"):
        cur_m = str(eff_params.get("model") or "")
        if cur_m.startswith(("gemini-", "gpt-", "dall-e")):
            eff_params["model"] = DEFAULT_MOSS_MODEL if str(eff_params.get("architecture") or "").lower() == "moss_image" else DEFAULT_ANIMA_MODEL

    if mode == "inpaint" and inpaint_crop_only and orig_full_img is not None and mask_full_img is not None:
        c_orig, c_mask, crop_box = crop_for_masked_inpaint(orig_full_img, mask_full_img, padding=crop_padding)
        s_buf = io.BytesIO()
        c_orig.save(s_buf, format="PNG")
        backend_source_bytes = s_buf.getvalue()
        m_buf = io.BytesIO()
        c_mask.save(m_buf, format="PNG")
        backend_mask_bytes = m_buf.getvalue()
        if keep_original_size or (not payload.get("width") and not payload.get("height")):
            cw, ch = c_orig.size
            # Enforce >= 960px long side (~0.85 MP+) on MOSS crop-only inpaint to prevent low-res painterly drift!
            min_inpaint_side = 960.0 if str(eff_params.get("architecture") or "").lower() == "moss_image" else 512.0
            scale = max(1.0, min_inpaint_side / max(1, max(cw, ch))) if max(cw, ch) < min_inpaint_side else 1.0
            eff_params["width"] = max(256, int(round((cw * scale) / 16) * 16))
            eff_params["height"] = max(256, int(round((ch * scale) / 16) * 16))
    elif keep_original_size and orig_full_img is not None:
        eff_params["width"] = max(256, int(round(orig_full_img.width / 16) * 16))
        eff_params["height"] = max(256, int(round(orig_full_img.height / 16) * 16))

    if provider == "external_api":
        raw_bytes, actual_seed = await run_external_api_generation(
            session,
            {**eff_params, "mode": mode},
            source_image_bytes=backend_source_bytes,
            mask_image_bytes=backend_mask_bytes,
            reference_paths=[r["path"] for r in (eff_params.get("references") or []) if isinstance(r, dict) and r.get("path")],
        )
        used_model = str(eff_params.get("model") or "gemini-3.1-flash-image")
    else:
        run_params = {**eff_params, "mode": mode}
        raw_bytes, actual_seed = await run_comfyui_generation(
            session,
            str(eff_params.get("comfy_url") or comfy_url),
            run_params,
            source_image_bytes=backend_source_bytes,
            mask_image_bytes=backend_mask_bytes,
            on_progress=on_progress,
        )
        if run_params.get("style_anchor_skipped_reason"):
            eff_params["style_anchor_skipped_reason"] = run_params["style_anchor_skipped_reason"]
            eff_params["_effective_style_anchor_path"] = ""
        elif run_params.get("_effective_style_anchor_path"):
            eff_params["_effective_style_anchor_path"] = run_params["_effective_style_anchor_path"]
        used_model = str(
            eff_params.get("model")
            or (DEFAULT_MOSS_MODEL if str(eff_params.get("architecture") or "").lower() == "moss_image" else DEFAULT_ANIMA_MODEL)
        )
        # Auto-chain BiRefNet background-only de-detailing when enabled on MOSS-Image (non-inpaint panels)
        bg_dd_params = dict(eff_params)
        if target_kind == "panel" and pdir is not None and "bg_dedetail_enabled" not in payload:
            wb_defs = (load_workbench_meta(pdir).get("defaults") or {})
            # When the user enables bg_dedetail at the project level (`PUT /config`), honor project defaults
            # unless the caller explicitly passed `bg_dedetail_enabled` on this panel request!
            if bool(wb_defs.get("bg_dedetail_enabled")):
                for bk in BG_DEDETAIL_PARAM_KEYS:
                    if bk not in payload and bk in wb_defs and wb_defs[bk] is not None:
                        bg_dd_params[bk] = wb_defs[bk]
            else:
                for bk in BG_DEDETAIL_PARAM_KEYS:
                    if bk not in bg_dd_params and bk in wb_defs:
                        bg_dd_params[bk] = wb_defs[bk]
        # Style Lock v2: Auto-skip BiRefNet bg_dedetail on inpaint (prevents stacked 5x alpha erosion like p22_3!)
        sb_for_bg = bg_dd_params.get("style_bible") if isinstance(bg_dd_params.get("style_bible"), dict) else {}
        skip_bg_on_inpaint = bool(sb_for_bg.get("auto_skip_bg_dedetail_on_inpaint", True))
        if (
            target_kind == "panel"
            and (mode != "inpaint" or not skip_bg_on_inpaint)
            and mode != "inpaint"
            and str(bg_dd_params.get("architecture") or "").lower() == "moss_image"
            and bool(bg_dd_params.get("bg_dedetail_enabled"))
        ):
            try:
                raw_bytes, _bg_meta = await run_comfyui_bg_dedetail(
                    session,
                    str(bg_dd_params.get("comfy_url") or comfy_url),
                    raw_bytes,
                    bg_dd_params,
                )
            except Exception as _bg_exc:
                LOGGER.warning(
                    "Auto bg_dedetail failed for panel %s (keeping Pass 1 output): %s",
                    panel_id,
                    _bg_exc,
                )

    final_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    if source_params.get("monochrome", eff_params.get("monochrome", False)):
        from mangaflow.postprocess.ink_normalize import normalize_monochrome_image

        final_img = normalize_monochrome_image(final_img)

    protection = {}
    if mode == "inpaint" and orig_full_img is not None and mask_full_img is not None:
        if crop_box is not None:
            x0, y0, x1, y1 = crop_box
            resized_crop = final_img.resize((max(1, x1 - x0), max(1, y1 - y0)), Image.Resampling.LANCZOS)
            final_img = orig_full_img.copy()
            final_img.paste(resized_crop, (x0, y0))
        # Final pixel operation. Even a global grayscale conversion here would damage the source.
        final_img = composite_masked_inpaint(orig_full_img, final_img, mask_full_img, feather_radius=feather)
        protection = _inpaint_metrics(orig_full_img, final_img, mask_full_img)
    atomic_save_image(final_img, out_path, fmt="PNG")
    data_url = _pil_to_data_url(final_img, "PNG")

    recorded: dict[str, Any] = {}
    if target_kind == "panel" and pdir is not None:
        rec_params = dict(eff_params)
        if mode == "inpaint" and orig_full_img is not None:
            # Never overwrite the panel's true full canvas dimensions (e.g. 1472x720) with the local crop size!
            rec_params["width"] = final_img.width
            rec_params["height"] = final_img.height
            # Preserve panel's full scene prompt, full cast references & locked project LoRAs during localized inpaint!
            if inherited_base.get("prompt_natural"):
                rec_params["prompt_natural"] = inherited_base["prompt_natural"]
            if inherited_base.get("prompt_danbooru"):
                rec_params["prompt_danbooru"] = inherited_base["prompt_danbooru"]
            if inherited_base.get("references"):
                rec_params["references"] = inherited_base["references"]
            if inherited_base.get("loras"):
                rec_params["loras"] = inherited_base["loras"]
        recorded = record_panel_render(
            pdir,
            panel_id,
            out_path,
            params=rec_params,
            action=mode,
            provider=provider,
            model=used_model,
            seed=actual_seed,
            edit_instruction=edit_instruction,
        )
    elif target_kind == "character_ref" and pdir is not None:
        mpath = pdir / "manifest.json"
        mdata = _read_json(mpath)
        if isinstance(mdata, dict):
            for ch in mdata.get("characters") or []:
                if isinstance(ch, dict) and ch.get("id") == target_id:
                    ch["reference_sheet_path"] = str(out_path)
                    break
            _write_json(mpath, mdata)
    elif target_kind == "location_ref" and pdir is not None:
        mpath = pdir / "manifest.json"
        mdata = _read_json(mpath)
        if isinstance(mdata, dict):
            for loc in mdata.get("locations") or []:
                if isinstance(loc, dict) and loc.get("id") == target_id:
                    rpaths = loc.get("reference_sheet_paths")
                    if not isinstance(rpaths, dict):
                        rpaths = {}
                    rpaths["wide"] = str(out_path)
                    rpaths["establishing"] = str(out_path)
                    loc["reference_sheet_paths"] = rpaths
                    break
            _write_json(mpath, mdata)

    if target_kind == "standalone":
        out_url = f"/api/workbench/inpaint/outputs/{out_path.name}"
    else:
        out_url = f"{_file_url_for(pdir, out_path)}?t={int(time.time() * 1000)}" if pdir else ""

    final_params = recorded.get("generation_params") or {
        "panel_id": panel_id,
        "page": int(eff_params.get("page") or 1),
        "index_in_page": int(eff_params.get("index_in_page") or 1),
        "role": str(eff_params.get("role") or "medium"),
        "status": "generated",
        "provider": provider,
        "model": used_model,
        "architecture": str(eff_params.get("architecture") or "anima"),
        "clip_name": str(eff_params.get("clip_name") or ""),
        "vae_name": str(eff_params.get("vae_name") or ""),
        "loras": eff_params.get("loras") or [],
        "steps": int(eff_params.get("steps") or 28),
        "cfg": float(eff_params.get("cfg") or 4.5),
        "sampler_name": str(eff_params.get("sampler_name") or "er_sde"),
        "scheduler": str(eff_params.get("scheduler") or "simple"),
        "seed": actual_seed,
        "width": final_img.width,
        "height": final_img.height,
        "aspect_ratio": str(eff_params.get("aspect_ratio") or "1:1"),
        "denoise": float(eff_params.get("denoise") if eff_params.get("denoise") is not None else 0.65),
        "redraw_mode": str(eff_params.get("redraw_mode") or "auto"),
        "prompt_natural": str(eff_params.get("prompt_natural") or eff_params.get("prompt") or ""),
        "prompt_danbooru": str(eff_params.get("prompt_danbooru") or eff_params.get("prompt") or ""),
        "negative_prompt": str(eff_params.get("negative_prompt") or ""),
        "beat_summary": str(eff_params.get("beat_summary") or ""),
        "qa_score": eff_params.get("qa_score"),
        "qa_feedback": str(eff_params.get("qa_feedback") or ""),
        "enable_pop_out": bool(eff_params.get("enable_pop_out", True)),
        "bg_focus_strength": float(eff_params.get("bg_focus_strength", 0.65)),
        "style_overrides": eff_params.get("style_overrides") or {},
        "references": eff_params.get("references") or [],
        "versions": eff_params.get("versions") or [],
        "image_url": out_url,
    }

    return {
        "status": "done",
        "provider": provider,
        "model": used_model,
        "panel_id": panel_id,
        "project_id": project_id,
        "target_kind": target_kind,
        "target_id": target_id,
        "seed": actual_seed,
        "width": final_img.width,
        "height": final_img.height,
        "crop_box": list(crop_box) if crop_box else None,
        **protection,
        "before_data_url": before_data_url,
        "image_data_url": data_url,
        "image_url": out_url,
        "output_path": str(out_path),
        "generation_params": final_params,
        "version_entry": recorded.get("version_entry"),
    }


async def apply_panel_bg_dedetail(
    session: aiohttp.ClientSession,
    projects_dir: Path,
    project_id: str,
    panel_id: str,
    comfy_url: str,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Single-panel postprocess: BiRefNet foreground-protected background-only de-detailing with rollback archival."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    mpath = pdir / "manifest.json"
    manifest = _read_json(mpath)
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    target_pg_num: int | None = None
    target_pnl: dict[str, Any] | None = None
    for pg in manifest.get("pages") or []:
        for pnl in pg.get("panels") or []:
            if pnl.get("id") == panel_id:
                target_pg_num = int(pg.get("page") or 1)
                target_pnl = pnl
                break
        if target_pnl is not None:
            break
    if target_pnl is None or target_pg_num is None:
        raise FileNotFoundError(f"Panel '{panel_id}' not found in '{project_id}'")

    existing_img = resolve_project_asset(
        pdir,
        target_pnl.get("image_path"),
        [pdir / "panels" / f"{panel_id}.png"],
    )
    if existing_img is None or not existing_img.is_file():
        raise FileNotFoundError(f"Panel '{panel_id}' has no rendered artwork yet.")

    # Always archive pre-edit artwork as v1 before overwriting so one-click rollback is guaranteed!
    _ensure_baseline_v1_archived(pdir, panel_id, existing_img)

    wb_meta = load_workbench_meta(pdir)
    wb_defaults = wb_meta.get("defaults") if isinstance(wb_meta.get("defaults"), dict) else {}
    panel_gp = get_panel_generation_params(pdir, panel_id)
    clean_ov = {k: v for k, v in (overrides or {}).items() if v is not None}
    merged_params: dict[str, Any] = {
        **DEFAULT_BG_DEDETAIL_SETTINGS,
        **wb_defaults,
        **panel_gp,
        **clean_ov,
    }

    src_bytes = existing_img.read_bytes()
    out_bytes, meta = await run_comfyui_bg_dedetail(
        session,
        str(merged_params.get("comfy_url") or comfy_url),
        src_bytes,
        merged_params,
    )

    if meta.get("skipped"):
        return {
            "ok": True,
            "panel_id": panel_id,
            "page": target_pg_num,
            "skipped": True,
            "skip_reason": str(meta.get("skip_reason") or ""),
            "message": str(meta.get("message") or ""),
            "fg_ratio": float(meta.get("fg_ratio") or 0.0),
            "elapsed_s": float(meta.get("elapsed_s") or 0.0),
            "image_url": str(panel_gp.get("image_url") or ""),
            "active_version": panel_gp.get("active_version"),
            "generation_params": panel_gp,
            "meta": meta,
        }

    dest_path = pdir / "panels" / f"{panel_id}.png"
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    mono = is_monochrome_panel(manifest.get("style") or {}, pg, manifest.get("metadata") or {})
    out_bytes = normalize_panel_output(out_bytes, mono)
    atomic_write_bytes(dest_path, out_bytes)

    used_seed = int(meta.get("seed") or panel_gp.get("seed") or 0)
    used_model = str(merged_params.get("model") or DEFAULT_MOSS_MODEL)
    edit_note = (
        f"bg_dedetail (denoise={float(meta.get('denoise', 0.62)):.2f}, "
        f"tweaker={float(meta.get('tweaker_strength', -0.90)):.2f}, "
        f"style={float(meta.get('style_strength', 0.45)):.2f}, "
        f"fg={float(meta.get('fg_ratio', 0.0)):.1%})"
    )
    recorded = record_panel_render(
        pdir,
        panel_id,
        dest_path,
        params=merged_params,
        action="bg_dedetail",
        provider="comfyui",
        model=used_model,
        seed=used_seed,
        edit_instruction=edit_note,
    )

    # Refresh canonical page scene & composed preview PNG for the affected page
    try:
        from .scene_store import load_page_scene

        scene = load_page_scene(projects_dir, project_id, target_pg_num, refresh_panels=True)
        fresh_m = _read_json(mpath)
        if isinstance(fresh_m, dict):
            pg_dict = next(
                (p for p in (fresh_m.get("pages") or []) if int(p.get("page") or 0) == target_pg_num),
                None,
            )
            if pg_dict is not None:
                pages_dir = pdir / "pages"
                pages_dir.mkdir(parents=True, exist_ok=True)
                composed_im = render_scene_page_image(
                    pdir,
                    pg_dict,
                    scene,
                    fresh_m.get("style") or {},
                    resolve_project_asset,
                )
                out_page_png = pages_dir / f"page_{target_pg_num:02d}.png"
                atomic_save_image(composed_im, out_page_png, fmt="PNG")
                pg_dict["composed_image_path"] = str(out_page_png)
                _write_json(mpath, fresh_m)
    except Exception as exc:
        LOGGER.warning("Refreshing composed preview after bg_dedetail failed for %s/%s: %s", project_id, panel_id, exc)

    out_im = Image.open(io.BytesIO(out_bytes)).convert("RGB")
    image_data_url = _pil_to_data_url(out_im, "PNG")
    image_url = f"{_file_url_for(pdir, dest_path)}?t={int(dest_path.stat().st_mtime * 1000)}"
    full_gp = recorded["generation_params"]

    return {
        "ok": True,
        "panel_id": panel_id,
        "page": target_pg_num,
        "skipped": False,
        "fg_ratio": float(meta.get("fg_ratio") or 0.0),
        "seed": used_seed,
        "elapsed_s": float(meta.get("elapsed_s") or 0.0),
        "image_url": image_url,
        "image_data_url": image_data_url,
        "active_version": full_gp.get("active_version"),
        "generation_params": full_gp,
        "version_entry": recorded.get("version_entry"),
        "meta": meta,
    }


def _resolve_character_portrait_ref(pdir: Path, manifest: dict[str, Any], char_id: str) -> tuple[Path, str]:
    """Locate the highest-fidelity style-compatible single-portrait reference for `char_id`,
    falling back to the canonical turnaround sheet if a portrait sheet exhibits airbrushed style drift."""
    from .style_lock import is_portrait_ref_style_compatible

    cid = str(char_id or "").strip()
    ch_entry = next(
        (c for c in (manifest.get("characters") or []) if isinstance(c, dict) and str(c.get("id") or "") == cid),
        None,
    )
    char_name = str((ch_entry or {}).get("name") or cid or "Character")

    # Resolve canonical turnaround sheet first so we can style-check any separate portrait sheet against it
    turnaround_cands: list[Path] = []
    if isinstance(ch_entry, dict) and ch_entry.get("reference_sheet_path"):
        turnaround_cands.append(Path(str(ch_entry["reference_sheet_path"])))
    turnaround_cands.append(pdir / "references" / f"ref_{cid}.png")
    turnaround_resolved: Path | None = None
    for tc in turnaround_cands:
        res_t = resolve_project_asset(pdir, str(tc), [tc])
        if res_t is not None and res_t.is_file():
            turnaround_resolved = res_t
            break

    portrait_cands: list[Path] = []
    if isinstance(ch_entry, dict):
        srefs = ch_entry.get("state_reference_paths")
        if isinstance(srefs, dict):
            for key in ("portrait", "closeup", "bust", "default"):
                raw = srefs.get(key)
                if raw:
                    portrait_cands.append(Path(str(raw)))
    portrait_cands.append(pdir / "references" / f"ref_{cid}_portrait.png")

    for cand in portrait_cands:
        resolved = resolve_project_asset(pdir, str(cand), [cand])
        if resolved is not None and resolved.is_file():
            if turnaround_resolved is not None and resolved.resolve() != turnaround_resolved.resolve():
                if not is_portrait_ref_style_compatible(resolved, turnaround_resolved):
                    LOGGER.warning(
                        "FaceDetailer skipped style-drifted portrait ref %s in favor of canonical turnaround %s",
                        resolved.name,
                        turnaround_resolved.name,
                    )
                    continue
            return resolved, char_name

    if turnaround_resolved is not None and turnaround_resolved.is_file():
        return turnaround_resolved, char_name
    raise FileNotFoundError(f"No character portrait/reference sheet found for '{cid}' in '{pdir.name}'")


async def refine_panel_character_face(
    *,
    session: aiohttp.ClientSession,
    projects_dir: Path,
    project_id: str,
    panel_id: str,
    char_id: str,
    head_bbox: tuple[int, int, int, int],
    comfy_url: str = "http://127.0.0.1:8088",
    expression_hint: str = "",
    extra_negative: str = "",
    denoise: float = 0.66,
    moss_image_strength: float = 0.96,
    seed: int = -1,
    feather: int = 10,
    target_crop_long_side: int = 1024,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """CharRef-powered Small-Face Detailer for distant/full-body wide shots.

    Why needed:
      MOSS-Image's Flux2 16x16 VAE gives a 54x62 px distant face only ~3x4 = 12-13 latent tokens,
      making fine facial geometry (tapered V-chin jawline, bangs, narrow anime eyes) physically
      impossible to preserve in full-body Pass 1 even with strong CharRef conditioning.

    Pipeline:
      1. Builds an elliptical head/jaw/upper-neck mask over `head_bbox`.
      2. Pads the crop generously (`~1.45x head_span`, clamped 120..260px) to include shoulders, collar,
         and room scale so MOSS never inflates head size ("giant floating head").
      3. Upscales the crop to `target_crop_long_side` (default 1024px -> ~12-16x more latent tokens on the face!).
      4. Runs MOSS `TextEncodeMOSSImageEdit` (Picture 1 = `ref_<char_id>_portrait.png`) + `SetLatentNoiseMask`
         at scale-safe `denoise` (clamped `0.35..0.75`) with locked project LoRAs.
      5. Composites seamlessly back onto the full-res panel while preserving full canvas dimensions,
         full cast references, and rollback history in `workbench_meta.json`.
    """
    pdir = _resolve_project_dir(projects_dir, project_id)
    mpath = pdir / "manifest.json"
    manifest = _read_json(mpath)
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    panel_path = resolve_project_asset(pdir, None, [pdir / "panels" / f"{panel_id}.png"])
    if panel_path is None or not panel_path.is_file():
        raise FileNotFoundError(f"Panel '{panel_id}' has no rendered artwork yet in '{project_id}'")

    ref_path, char_name = _resolve_character_portrait_ref(pdir, manifest, char_id)

    with Image.open(panel_path) as raw_im:
        orig_img = raw_im.convert("RGB")
        img_w, img_h = orig_img.size

    rx0, ry0, rx1, ry1 = [int(round(v)) for v in head_bbox]
    x0 = max(0, min(img_w - 2, rx0))
    y0 = max(0, min(img_h - 2, ry0))
    x1 = max(x0 + 2, min(img_w, rx1))
    y1 = max(y0 + 2, min(img_h, ry1))

    mask_im = Image.new("L", (img_w, img_h), 0)
    ImageDraw.Draw(mask_im).ellipse((x0, y0, x1, y1), fill=255)
    mask_du = _pil_to_data_url(mask_im, "PNG")

    head_w = x1 - x0
    head_h = y1 - y0
    head_span = max(head_w, head_h)
    crop_padding = max(120, min(260, int(round(head_span * 1.45))))

    c_orig, _c_mask, crop_box = crop_for_masked_inpaint(orig_img, mask_im, padding=crop_padding)
    cw, ch = c_orig.size
    long_target = float(max(768, min(1152, int(target_crop_long_side))))
    scale = max(1.0, long_target / max(1, max(cw, ch)))
    target_w = max(256, int(round((cw * scale) / 16) * 16))
    target_h = max(256, int(round((ch * scale) / 16) * 16))

    # Scale-safe denoise clamp prevents giant-head scale drift observed at >=0.85!
    eff_denoise = round(max(0.35, min(0.75, float(denoise))), 3)
    eff_img_strength = round(max(0.50, min(1.0, float(moss_image_strength))), 3)

    expr = str(expression_hint or "").strip()
    prompt_parts = [
        f"Modern 2025 refined Japanese theatrical hand-drawn full-color 2D anime character face and head detail for {char_name} (Picture 1), "
        "strictly preserving Picture 1's exact slender facial bone structure, jawline taper, chin shape, hairstyle silhouette, eye shape, and eye color, "
        "rendered with clean delicate G-pen anime ink linework and soft flat cel-watercolor skin shading matching the surrounding shoulders and clothing seamlessly, "
        "strictly maintaining the EXACT original head size and anatomical scale relative to the neck and collar.",
    ]
    if expr:
        prompt_parts.append(expr)
    prompt_text = " ".join(prompt_parts)

    neg_base = (
        "semi-realistic, realistic skin rendering, oil painting, 3d render, digital art portrait, western comic face, "
        "oversized head, giant head, bobblehead, misaligned neck, seam line, blurry face, cross-eyed, strabismus, "
        "speech bubble, text, watermark"
    )
    extra_neg_clean = str(extra_negative or "").strip()
    negative_text = f"{neg_base}, {extra_neg_clean}".strip(", ") if extra_neg_clean else neg_base

    op_payload: dict[str, Any] = {
        "project_id": project_id,
        "panel_id": panel_id,
        "target_kind": "panel",
        "mode": "inpaint",
        "role": "medium",
        "use_project_defaults": True,
        "prompt_natural": prompt_text,
        "prompt_danbooru": prompt_text,
        "negative_prompt": negative_text,
        "mask_image_data_url": mask_du,
        "inpaint_crop_only": True,
        "crop_padding": crop_padding,
        "feather_radius": max(0, min(48, int(feather))),
        "mask_expand": 8,
        "width": target_w,
        "height": target_h,
        "denoise": eff_denoise,
        "moss_inpaint_use_charref": True,
        "moss_image_strength": eff_img_strength,
        "seed": int(seed),
        "character_ids": [char_id],
        "references": [{"name": char_name, "role": "character", "path": str(ref_path)}],
    }
    res = await execute_panel_operation(
        session=session,
        projects_dir=projects_dir,
        comfy_url=comfy_url,
        payload=op_payload,
        on_progress=on_progress,
    )
    res["face_detailer"] = {
        "char_id": char_id,
        "char_name": char_name,
        "ref_path": str(ref_path),
        "head_bbox": [x0, y0, x1, y1],
        "crop_box": list(crop_box),
        "crop_padding": crop_padding,
        "upscaled_size": [target_w, target_h],
        "orig_head_px": [head_w, head_h],
        "upscaled_head_px": [int(round(head_w * (target_w / max(1, cw)))), int(round(head_h * (target_h / max(1, ch))))],
        "denoise": eff_denoise,
        "moss_image_strength": eff_img_strength,
    }
    return res
