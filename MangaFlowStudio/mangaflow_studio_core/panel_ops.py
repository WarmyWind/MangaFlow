"""Universal single-panel generation, regeneration, localized edit, and masked partial redraw engine.

Supports both image generation backends seamlessly:
1. ComfyUI (Anima UNET / MOSS-Image / Flux + LoraLoaderModelOnly OR SDXL Checkpoint + LoraLoader + SetLatentNoiseMask Inpaint + live WS progress)
2. External API (Google Nano Banana Interactions/GenerateContent/Vertex AI OR OpenAI-compatible Images API)
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import math
import os
import random
import re
import shutil
import time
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
    ar = max(0.45, min(2.45, rw / rh))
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


def clean_redraw_source(source: Path) -> bytes:
    """Make a conditioning image, keeping the archival crop completely untouched."""
    import numpy as np
    from PIL import ImageFilter
    from mangaflow.providers.comfyui import ComfyUIProvider

    cleaned = ComfyUIProvider._suppress_source_bubbles_for_depth(str(source))
    with Image.open(io.BytesIO(cleaned) if cleaned else source) as opened:
        im = opened.convert("RGB")
    # Only treat a compact run of contrasting, text-sized components at the outer
    # margin as a possible scan credit. Keep broad contours and isolated highlights.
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
            # Saturated corner stamps (e.g. red/blue/green scanlation watermarks) are always targeted.
            # Neutral B&W credits are ONLY targeted when sitting on a uniform flat strip, never dense manga rubble/hatching.
            sat_ink = (diff > 62) & (np.ptp(rgb, axis=2) > 95)
            neutral_ink = (diff > 62) & ((rgb.max(axis=2) < 85) | (rgb.min(axis=2) > 184)) & ~sat_ink
            for is_sat, ink in ((True, sat_ink), (False, neutral_ink)):
                letters = [b for b in _connected_components_bboxes(
                    ink, min_pixel_area=4, min_bbox_area=6,
                ) if 2 <= b[2] <= w * 0.10 and 3 <= b[3] <= h * 0.065]
                if not is_sat and len(letters) > 28:
                    # Dense cross-hatching / debris texture along margin, not a compact scan credit
                    continue
                for x, y, cw, ch in letters:
                    if x > w * 0.36 and x + cw < w * 0.64:
                        continue
                    peers = [b for b in letters if abs(b[1] + b[3] / 2 - y - ch / 2) <= ch * 0.35
                             and abs(b[0] - x) < ch * 5 and ch * 0.5 <= b[3] <= ch * 1.8]
                    if len(peers) >= 3:
                        if not is_sat:
                            # Require compact cluster & low surrounding texture variance so rubble lineart is untouched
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
            dilated = Image.fromarray(mask).filter(ImageFilter.MaxFilter(5))
            smooth = preview.filter(ImageFilter.GaussianBlur(max(4, min(w, h) / 44)))
            im.paste(smooth.resize(im.size), (0, 0), dilated.resize(im.size))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _sparse_manga_source(source: bytes | str) -> bool:
    """Measure local contrast at a bounded resolution, excluding artificial frame edges."""
    import numpy as np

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
    return bool((values < 160).mean() < 0.035 or (edges.mean() < 0.035 and (values > 225).mean() > 0.70))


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
    anima_lllite_model: str = "",
    is_monochrome: bool = False,
) -> dict[str, Any]:
    """Construct a ComfyUI API workflow supporting Anima, MOSS-Image (v0.49 native CharRef + SLG + AuraFlow), Flux, SDXL, Custom, LoRAs, I2I, and Inpaint."""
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
        loras.append({"name": moss_depth_control_lora, "strength": 1.0})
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
            # Moss-Image-Edit (vision=False) requires unconditioned CLIPTextEncode("") negative
            # so CFG doesn't subtract Picture 1's ref_kv out!
            wf["5"] = {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": clip_ref}}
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
        latent_ref: list[Any] = ["6", 0]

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
    elif scaled_source is not None and (moss_structure_retry or _sparse_manga_source(source_image_bytes or source_panel_path)):
        # Share the exact token grid used by TextEncodeMOSSImageEdit.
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
        wf["depth_control"] = {
            "class_type": "MOSSImageControl",
            "inputs": {"positive": positive, "negative": negative_ref, "vae": vae_ref,
                       "depth_map": ["depth_scale", 0], "strength": 0.85,
                       "start_percent": 0.0, "end_percent": 0.78},
        }
        positive, negative_ref = ["depth_control", 0], ["depth_control", 1]
        eff_denoise = max(eff_denoise, 0.72)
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
    """Resolve a requested LoRA against ComfyUI's live LoRA list (handles Windows `\\` vs POSIX `/`)."""
    req = str(requested or "").strip()
    if not req:
        return None
    if not loras_probed:
        return req
    if not available_loras:
        return None
    req_norm = req.replace("\\", "/").lower()
    req_base = Path(req_norm).name
    for cand in available_loras:
        if cand.replace("\\", "/").lower() == req_norm:
            return cand
    base_matches = [cand for cand in available_loras if Path(cand.replace("\\", "/")).name.lower() == req_base]
    if len(base_matches) == 1:
        return base_matches[0]
    return None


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
    params.update(source_panel_path=str(source), mode="i2i", denoise=max(0.05, min(0.68, float(denoise))))
    if binding.get("source_panel_path") and Path(binding["source_panel_path"]).name == source.name:
        return source.read_bytes()
    # Imported and older projects can point directly at the untreated crop.
    return clean_redraw_source(source)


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
        prompt_text = str(
            params.get("moss_json_prompt")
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

    # Style Lock v2: Unified Guard Compiler across ALL modes (t2i, i2i, inpaint, face_detailer!)
    # Enforces Immutable 2D Style Shield + Male Gender Anti-Feminization Shield + Solid Anti-Ghosting Shield!
    try:
        from .style_lock import apply_unified_consistency_guards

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

    if architecture == "moss_image":
        found_nodes, avail_loras, _loras_probed = await _probe_comfy_moss_nodes(session, base)
        moss_nodes = found_nodes
        edit_mode = str(params.get("moss_edit_node_mode") or "auto").lower()
        # Prefer native MOSS-Image-Edit (Qwen3.5-9B multimodal vision + Edit LoRA) for comic redraws when installed!
        # Unlike blind depth-only ControlNet, MOSS-Image-Edit sees the exact B&W/3D source panel pixels and colorizes/redraws
        # in-place with near-100% lineart & silhouette fidelity and zero hallucinated scenery.
        moss_source_edit_lora = ""
        if (
            source_path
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
            if not any(str(l.get("name") or "").lower() == moss_source_edit_lora.lower() for l in loras_list):
                loras_list.append({"name": moss_source_edit_lora, "strength": 1.0, "enabled": True})
            # Moss-Image-Edit uses vision=False (source pixels live purely in VAE ref_kv), so keep the edit prompt
            # concise & direct without generic character-description buzzwords that hallucinate people into landscapes!
            rm_low = str(params.get("redraw_mode") or "").lower()
            if bool(params.get("monochrome")) or rm_low in ("monochrome_ink", "bw_remaster_hd", "remaster"):
                prompt_text = (
                    "Redraw this comic panel into crisp authentic Japanese black-and-white manga ink lineart with "
                    "clean halftone screentones. Keep every ink line, subject, pose, composition, and background "
                    "detail completely identical to the original image while removing any printed text or watermarks."
                )
            elif rm_low in ("colorize", "bw_to_full_color", "webcomic_to_anime_color", "auto", ""):
                prompt_text = (
                    "Colorize this black and white manga panel into a vibrant full-color Japanese anime illustration "
                    "with rich cel shading and dramatic atmospheric lighting. Keep every ink line, subject, anatomy, "
                    "expression, and background detail completely identical to the original image."
                )
            else:
                prompt_text = (
                    "Redraw this comic panel into polished full-color Japanese anime manga artwork with clean lineart "
                    "and cinematic lighting. Keep every subject, pose, composition, and background detail completely "
                    "identical to the original image while removing any printed text or watermarks."
                )
        elif source_path and mode == "i2i":
            requested = str(params.get("moss_depth_control_lora") or "moss_image_color_depth_control.safetensors")
            depth_lora = _match_comfy_lora_name(requested, avail_loras, _loras_probed) or ""
            if not _loras_probed and not params.get("moss_depth_control_lora"):
                depth_lora = ""
            if not depth_lora and not params.get("moss_depth_control_lora"):
                depth_lora = next((name for name in sorted(avail_loras)
                                   if all(k in name.lower() for k in ("moss", "depth", "control"))), "")
        if not moss_source_edit_lora and edit_mode != "none" and (
            mode == "t2i"
            or (mode == "inpaint" and bool(params.get("moss_inpaint_use_charref", True)))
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

        has_active_moss_refs = bool(char_refs) if mode == "inpaint" else bool(char_refs or style_refs or scene_chain_refs)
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

            # Style Lock v2: Master Style Anchor ACTIVE on character panels too at 512x512 (1024 VAE tokens)!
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
            if enable_scene_chain and mode == "t2i" and len(uploaded_moss_refs) < max_total_slots and scene_chain_refs:
                sc_r = scene_chain_refs[0]
                sc_path = str(sc_r["path"])
                sc_name = str(sc_r.get("name") or "Previous Scene Anchor")
                up_n = await _comfy_upload_bytes(session, base, Path(sc_path).read_bytes(), f"mf_moss_scene_{uuid.uuid4().hex[:8]}.png")
                uploaded_moss_refs.append((up_n, "scene_chain", sc_name, scene_chain_px))
                scene_pic_idx = len(uploaded_moss_refs)

            char_only_refs = [(u, rl, nm) for (u, rl, nm, _sc) in uploaded_moss_refs if rl == "character"]
            if char_only_refs and bind_moss_json_picture_refs is not None:
                prompt_text = bind_moss_json_picture_refs(prompt_text, [(u, rl, nm) for (u, rl, nm, _sc) in uploaded_moss_refs])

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
                    "SINGLE UNDIVIDED FULL-BLEED FRAME: render strictly ONE continuous borderless illustration filling 100% of the canvas edge-to-edge "
                    "with ZERO internal panel borders, ZERO comic gutters, ZERO split-screen lines, ZERO speech bubbles, and ZERO printed text/letters/SFX."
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
                        single_guard += " SOLO CHARACTER ONLY: depict strictly ONE person in the entire scene — strictly NO second person, NO duplicate character, NO clone."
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
                if not avail_loras or any(al.replace("\\", "/").lower() == charref_lora.replace("\\", "/").lower() for al in avail_loras):
                    loras_list.append({
                        "name": charref_lora,
                        "strength": float(params.get("moss_charref_strength") if params.get("moss_charref_strength") is not None else 0.90),
                        "enabled": True,
                    })

            req_fmt = str(params.get("moss_edit_format") or "auto")
            if req_fmt != "auto":
                moss_edit_format = req_fmt
            elif any(("moss_image_edit" in str(l.get("name") or "").lower() or "moss-image-edit" in str(l.get("name") or "").lower()) and "charref" not in str(l.get("name") or "").lower() for l in loras_list):
                moss_edit_format = "Moss-Image-Edit"
            else:
                moss_edit_format = "ai-toolkit" if bool(params.get("moss_kv_cache", True)) else "ai-toolkit (kv_cache off)"

    # On multi-character MOSS-Image scenes, calibrate image_strength when at default >=1.0:
    # - 2 characters: x0.90 preserves hand-drawn watercolor softness without white-BG turnaround flattening;
    # - 3+ characters: x0.95 counteracts 3-way Qwen3.5-9B vision attention dilution so costume cuts stay faithful!
    raw_img_str = float(params.get("moss_image_strength") if params.get("moss_image_strength") is not None else 1.0)
    if architecture == "moss_image" and raw_img_str >= 0.98 and len(uploaded_moss_refs) >= 3:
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
            min(2.5, float(params.get("cfg") or 2.5))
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
        anima_lllite_model=lllite,
        is_monochrome=bool(params.get("monochrome")),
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
