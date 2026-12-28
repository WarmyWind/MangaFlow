"""Local & RunPod ComfyUI Provider with production Anima/SDXL/Flux, LLLite, Artist Mixer, LoRA, I2I, and 24G VRAM lifecycle support.

Key production capabilities verified empirically on RTX 3090 + ComfyUI 0.37+:
- First-class **Anima DiT** support (`oneObsessionBranch_matureAnimaV1`, `anima_aesthetic_v11`, `anima_turboV11`)
  with `qwen_3_06b_base` (`type=qwen_image`) and `qwen_image_vae`, `er_sde`/`simple` (or Turbo `euler`/`simple`),
  and `LoraLoaderModelOnly` protecting Qwen3 CLIP.
- **Anima ControlNet-LLLite** (`AnimaLLLiteApply_sdscripts` / core `ModelPatchLoader` + `AnimaLLLiteApply`)
  with smart per-`redraw_mode` routing (`colorize`/`remaster`/`monochrome_ink`/`2d_to_3d` -> LLLite empty-latent
  redraw eliminating source speech bubbles & color contamination; `3d_to_2d`/`edit` -> clean VAE I2I).
- **Anima-Artist-Mixer** (`AnimaArtistPack` + `AnimaArtistAdapterMixer` / `AnimaArtistCrossAttn`) for locked
  cross-panel manga artist style consistency.
- Optional **ANIMA_BOOSTER** (`AnimaBoosterLoader` + `AnimaTeaCache`), `ModelSamplingAuraFlow`, and anime
  post-upscaling (`UpscaleModelLoader` + `ImageUpscaleWithModel`).
- Content-hashed upload filenames (`mf_<sha8>_<name>`) preventing input collisions across panels/projects.
- Exact O(1) `/history/{prompt_id}` polling + `/queue` watchdog + deep `/object_info` model & node health checks.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import io
import json
import logging
import mimetypes
import re
import time
import urllib.parse
from collections import deque
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ..core.config import ComfyUIConfig
from ..director.prompt_compiler import bind_moss_json_picture_refs, build_moss_reference_prefix
from .base import ImageGenRequest, ImageGenResult, ImageProvider, pick_sdxl_bucket

logger = logging.getLogger("mangaflow")


def _parse_semver_tuple(ver: str) -> tuple[int, int, int] | None:
    m = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", str(ver or ""))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)


def _align16(v: int) -> int:
    return max(64, int(round(v / 16.0)) * 16)


def normalize_comfyui_lora_path(value: str) -> str:
    """Normalize a LoRA name to the slash form accepted by ComfyUI."""
    return re.sub(r"/+", "/", str(value or "").strip().replace("\\", "/")).strip("/")


def _compact_lora_key(value: str) -> str:
    normalized = normalize_comfyui_lora_path(value).lower()
    stem, dot, suffix = normalized.rpartition(".")
    if dot and suffix == "safetensors":
        normalized = stem
    normalized = re.sub(r"(?:[-_ ]?comfyui)$", "", normalized)
    return re.sub(r"[\\/_.\-\s]+", "", normalized)


def resolve_comfyui_lora_name(
    requested: str,
    available: list[str] | tuple[str, ...] | set[str] | None,
) -> str | None:
    """Resolve a requested LoRA against ComfyUI's live or cached model enum.

    Matching ignores slash style (`/` vs `\\`), case, and optional `-ComfyUI` suffix,
    while returning the exact verbatim enum string from `available` (required by
    Windows ComfyUI `/prompt` validation).
    """
    raw_req = str(requested or "").strip()
    wanted = normalize_comfyui_lora_path(raw_req)
    if not wanted or available is None:
        return raw_req or None
    pairs = [
        (str(item).strip(), normalize_comfyui_lora_path(str(item)))
        for item in available
        if str(item).strip()
    ]
    exact = next((raw for raw, norm in pairs if norm.lower() == wanted.lower()), None)
    if exact:
        return exact
    compact = _compact_lora_key(wanted)
    matches = [(raw, norm) for raw, norm in pairs if _compact_lora_key(norm) == compact]
    if not matches:
        req_base = _compact_lora_key(wanted.rsplit("/", 1)[-1])
        matches = [
            (raw, norm)
            for raw, norm in pairs
            if _compact_lora_key(norm.rsplit("/", 1)[-1]) == req_base
        ]
    if not matches:
        return None
    return sorted(matches, key=lambda pair: (len(pair[1]), pair[1].lower()))[0][0]


_PREPROCESSOR_NODES: dict[str, tuple[str, dict[str, Any]]] = {
    "manga_lineart": ("Manga2Anime_LineArt_Preprocessor", {}),
    "anime_lineart": ("AnimeLineArtPreprocessor", {}),
    "canny": ("CannyEdgePreprocessor", {"low_threshold": 80, "high_threshold": 200}),
    "depth": ("DepthAnythingV2Preprocessor", {"ckpt_name": "depth_anything_v2_vitl.pth"}),
}


class ComfyUIProvider(ImageProvider):
    """Production ComfyUI backend supporting local 24G GPUs and cloud RunPod instances."""

    name = "comfyui"

    def __init__(self, config: ComfyUIConfig) -> None:
        self.cfg = config
        self._qwen_was_unloaded = False
        self._caps_cache: dict[str, Any] | None = None

    @property
    def supports_multi_reference(self) -> bool:
        return bool(
            self.cfg.ipadapter_preset
            or (self.cfg.architecture == "anima" and self.cfg.enable_visual_reference)
            or self.cfg.architecture == "moss_image"
        )

    @property
    def prefers_danbooru_tags(self) -> bool:
        return self.cfg.architecture in ("anima", "sdxl")

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        secret = self.cfg.auth.resolve_secret()
        if secret:
            if self.cfg.auth.mode == "bearer_token":
                headers["Authorization"] = f"Bearer {secret}"
            elif self.cfg.auth.mode == "api_key":
                key_hdr = self.cfg.auth.header_name or "Authorization"
                headers[key_hdr] = f"Bearer {secret}" if key_hdr.lower() == "authorization" else secret
        return headers

    async def _probe_capabilities(self, session: aiohttp.ClientSession, *, force: bool = False) -> dict[str, Any]:
        """Inspect available ComfyUI nodes and installed model filenames once per provider lifecycle."""
        if self._caps_cache is not None and not force:
            return self._caps_cache
        base = self.cfg.base_url.rstrip("/")
        caps: dict[str, Any] = {
            "object_info_ok": False,
            "nodes": set(),
            "diffusion_models": [],
            "checkpoints": [],
            "text_encoders": [],
            "clip_types": [],
            "vae": [],
            "loras": [],
            "controlnet": [],
            "model_patches": [],
            "upscale_models": [],
        }
        try:
            async with session.get(f"{base}/object_info", headers=self._headers()) as resp:
                if resp.status == 200:
                    info = await resp.json()
                    caps["object_info_ok"] = True
                    caps["nodes"] = set(info.keys())
                    def _extract_enum(node_name: str, field_name: str) -> list[str]:
                        node = info.get(node_name) or {}
                        req = (node.get("input") or {}).get("required") or {}
                        spec = req.get(field_name)
                        if isinstance(spec, list) and spec and isinstance(spec[0], list):
                            return [str(x) for x in spec[0]]
                        return []
                    caps["diffusion_models"] = _extract_enum("UNETLoader", "unet_name")
                    caps["checkpoints"] = _extract_enum("CheckpointLoaderSimple", "ckpt_name")
                    caps["text_encoders"] = _extract_enum("CLIPLoader", "clip_name")
                    caps["clip_types"] = _extract_enum("CLIPLoader", "type")
                    caps["vae"] = _extract_enum("VAELoader", "vae_name")
                    caps["loras"] = _extract_enum("LoraLoaderModelOnly", "lora_name") or _extract_enum("LoraLoader", "lora_name")
                    caps["controlnet"] = _extract_enum("ControlNetLoader", "control_net_name")
                    caps["model_patches"] = _extract_enum("ModelPatchLoader", "name")
                    caps["upscale_models"] = _extract_enum("UpscaleModelLoader", "model_name")
        except Exception:
            pass
        self._caps_cache = caps
        return caps

    async def _upload_bytes(self, session: aiohttp.ClientSession, raw: bytes, stem: str, ext: str = ".png") -> str:
        """Upload raw image bytes to ComfyUI `/upload/image` using a content-hashed filename."""
        sha8 = hashlib.sha256(raw).hexdigest()[:8]
        safe_stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", stem)[:48] or "img"
        upload_name = f"mf_{sha8}_{safe_stem}{ext}"
        mime = mimetypes.guess_type(upload_name)[0] or "image/png"
        form = aiohttp.FormData()
        form.add_field("image", raw, filename=upload_name, content_type=mime)
        form.add_field("overwrite", "true")
        url = self.cfg.base_url.rstrip("/") + "/upload/image"
        async with session.post(url, headers=self._headers(), data=form) as resp:
            if resp.status >= 400:
                raise RuntimeError(f"ComfyUI image upload failed HTTP {resp.status}: {(await resp.text())[:300]}")
            data = await resp.json()
            subfolder = data.get("subfolder", "")
            name = data["name"]
            return f"{subfolder}/{name}" if subfolder else name

    async def _upload_image(self, session: aiohttp.ClientSession, local_path: str) -> str:
        """Upload source or reference image to ComfyUI `/upload/image` using content-hashed filename to prevent collisions."""
        p = Path(local_path)
        raw = p.read_bytes()
        ext = p.suffix.lower() if p.suffix else ".png"
        return await self._upload_bytes(session, raw, p.stem, ext=ext)

    def _select_visual_reference(
        self,
        request: ImageGenRequest,
        *,
        available_nodes: set[str] | None = None,
    ) -> tuple[str, str] | None:
        """Select the best character visual reference `(image_path, description)` for Anima DiT Top-Strip conditioning.

        Activates on pure T2I and LLLite EmptyLatent redraws for character-focused panels (`full`/`medium`/`closeup`/
        `impact`/`cover`), skipping `scenery`/`insert`/`establishing`, surgical `edit`, `whole_page`, and VAE I2I
        (where source pixels already occupy the latent).
        """
        if self.cfg.architecture != "anima" or not self.cfg.enable_visual_reference:
            return None
        if available_nodes is not None:
            needed = {"VAEEncode", "SetLatentNoiseMask", "ImageToMask", "ConditioningSetAreaPercentageVideo", "ConditioningCombine"}
            if not needed.issubset(available_nodes):
                return None

        meta = request.metadata or {}
        mode_tag = str(meta.get("workflow_mode", "")).lower().strip()
        redraw_mode = str(meta.get("redraw_mode", "auto")).lower().strip()
        redraw_mode_id = str(meta.get("redraw_mode_id", "")).lower().strip()
        commercial_redraw = redraw_mode in ("remaster",) or redraw_mode_id == "webcomic_to_anime_color"
        if mode_tag in ("edit", "whole_page"):
            return None
        panel_role = str(meta.get("panel_role", "")).lower().strip()
        if panel_role in ("scenery", "insert", "establishing"):
            return None
        # Skip when a custom workflow template handles generation
        if request.source_image_path and self.cfg.custom_workflow_i2i:
            return None
        if not request.source_image_path and self.cfg.custom_workflow_t2i:
            return None
        # Skip VAE I2I (e.g. 3d_to_2d) where source pixels are already encoded into the latent
        if request.source_image_path and self._resolve_lllite_spec(request, available_nodes=available_nodes) is None:
            return None

        # Skip pixel-locked Top-Strip when the character ALREADY has a trained Character Micro-LoRA active:
        # Micro-LoRA (+ Regional Hook LoRA) locks fine details cleanly across angles without top-edge boundary bleed
        # and runs 2.5x faster; Top-Strip stays active automatically as the zero-training fallback for un-LoRA'd characters!
        default_lora_names = {str(d.get("name", "")).strip() for d in self.cfg.default_loras}
        req_char_loras = [
            str(l.get("name", "")).strip()
            for l in request.loras
            if str(l.get("name", "")).strip() and str(l.get("name", "")).strip() not in default_lora_names
        ]
        if req_char_loras:
            return None

        char_summary = str(meta.get("character_summary", "")).strip()
        # Priority 1: Dedicated character reference sheet(s) (best single-character identity anchor!)
        char_refs = [r for r in request.references if r.role == "character" and r.path and Path(r.path).is_file()]
        if len(char_refs) == 1:
            desc = char_summary or f"{char_refs[0].name}: {char_refs[0].note}".strip(": ")
            return char_refs[0].path, desc
        # Priority 2: Explicit same-character earlier rendered panel passed by runner
        same_char_prev = str(meta.get("same_char_prev_panel_path", "")).strip()
        if same_char_prev and Path(same_char_prev).is_file():
            return same_char_prev, char_summary or "consistent manga character"
        # Priority 3: Attached `prev_panel` reference (e.g. direct API caller)
        prev_refs = [r for r in request.references if r.role == "prev_panel" and r.path and Path(r.path).is_file()]
        if prev_refs:
            return prev_refs[0].path, char_summary or prev_refs[0].name or "consistent manga character"
        return None

    def _select_dual_visual_references(
        self,
        request: ImageGenRequest,
        *,
        available_nodes: set[str] | None = None,
    ) -> list[tuple[str, str]] | None:
        """Select left-to-right paired character reference sheets for 2-character regional panels on Anima DiT.

        Matches each character in `regional_prompts.regions` (ordered left -> right) to their attached
        `role='character'` reference sheet so the Top-Strip Visual Reference can stitch `[left_char | right_char]`
        directly above the left/right regional prompt & Hook LoRA zones!
        """
        if self.cfg.architecture != "anima" or not self.cfg.enable_visual_reference:
            return None
        if available_nodes is not None:
            needed = {"VAEEncode", "SetLatentNoiseMask", "ImageToMask", "ConditioningSetAreaPercentageVideo", "ConditioningCombine"}
            if not needed.issubset(available_nodes):
                return None

        meta = request.metadata or {}
        mode_tag = str(meta.get("workflow_mode", "")).lower().strip()
        if mode_tag in ("edit", "whole_page"):
            return None
        panel_role = str(meta.get("panel_role", "")).lower().strip()
        if panel_role in ("scenery", "insert", "establishing"):
            return None
        if request.source_image_path and self.cfg.custom_workflow_i2i:
            return None
        if not request.source_image_path and self.cfg.custom_workflow_t2i:
            return None
        if request.source_image_path and self._resolve_lllite_spec(request, available_nodes=available_nodes) is None:
            return None

        regional_spec = meta.get("regional_prompts")
        regions = (regional_spec.get("regions") or []) if isinstance(regional_spec, dict) else []
        if len(regions) != 2:
            return None
        # Skip pixel-locked Dual Top-Strip when BOTH regional characters already have trained Character Micro-LoRAs
        # (Regional Hook LoRA + Regional Prompts lock both characters cleanly without top-edge bleed!)
        if all(str(reg.get("lora_name", "")).strip() for reg in regions):
            return None

        char_refs = [r for r in request.references if r.role == "character" and r.path and Path(r.path).is_file()]
        if len(char_refs) < 2:
            return None

        matched: list[tuple[str, str]] = []
        used_paths: set[str] = set()
        for reg in regions:
            cid = str(reg.get("character_id", "")).strip()
            cname = str(reg.get("character_name", "")).strip().lower()
            found_ref = None
            for r in char_refs:
                if r.path in used_paths:
                    continue
                rid_low = (r.id or "").lower()
                rname_low = (r.name or "").lower()
                if (cid and (cid.lower() in rid_low or rid_low.endswith(cid.lower()))) or (cname and cname in rname_low):
                    found_ref = r
                    break
            if found_ref is None:
                return None
            used_paths.add(found_ref.path)
            desc = f"{found_ref.name}: {found_ref.note}".strip(": ") or str(reg.get("character_name", "character"))
            matched.append((found_ref.path, desc))
        return matched if len(matched) == 2 else None

    def _select_anima_ref_adapter_image(
        self,
        request: ImageGenRequest,
        *,
        available_nodes: set[str] | None = None,
    ) -> str | None:
        """Return a character reference image path when `ArcAnima/ComfyUI-Anima-Ref-Adapter` is configured and available."""
        if self.cfg.architecture != "anima" or not self.cfg.anima_ref_adapter_model.strip():
            return None
        if available_nodes is not None and "AnimaRefAdapter" not in available_nodes:
            return None
        meta = request.metadata or {}
        if str(meta.get("workflow_mode", "")).lower().strip() in ("edit", "whole_page"):
            return None
        if str(meta.get("panel_role", "")).lower().strip() in ("scenery", "insert", "character_sheet"):
            return None
        char_refs = [r for r in request.references if r.role == "character" and r.path and Path(r.path).is_file()]
        if len(char_refs) == 1:
            return char_refs[0].path
        return None

    @staticmethod
    def _extract_strip_portrait(rim: Image.Image, target_w: int, target_h: int, *, single_slot: bool = True) -> Image.Image:
        """Crop a crisp upper-body / head-focused portrait from a 3-view character sheet or reference panel for the top strip."""
        sr = rim.width / max(1, rim.height)
        dr = target_w / max(1, target_h)
        # If reference is a wide 3-view turnaround sheet (~3:2), crop ONLY the single center 3/4 portrait
        # (never all 3 views side-by-side, which can leak duplicate heads/horns near the top edge!)
        if sr >= 1.35 and rim.width >= 800:
            cx0, cx1 = int(round(rim.width * 0.31)), int(round(rim.width * 0.69))
            cy1 = int(round(rim.height * 0.68))
            rim = rim.crop((cx0, 0, max(cx0 + 32, cx1), max(32, cy1)))
            sr = rim.width / max(1, rim.height)

        if sr < dr * 0.72:
            scale = target_h / max(1, rim.height)
            nw = min(target_w, max(64, int(round(rim.width * scale))))
            resized = rim.resize((nw, target_h), Image.Resampling.LANCZOS)
            strip = Image.new("RGB", (target_w, target_h), (242, 242, 242))
            strip.paste(resized, ((target_w - nw) // 2, 0))
            return strip
        ch = min(rim.height, max(1, int(round(rim.width / dr))))
        y0 = max(0, int(round((rim.height - ch) * 0.10)))
        return rim.crop((0, y0, rim.width, y0 + ch)).resize((target_w, target_h), Image.Resampling.LANCZOS)

    def _prepare_top_ref_canvases(
        self,
        ref_path: str,
        target_w: int,
        target_h: int,
        *,
        ctrl_src_path: str | None = None,
        dual_ref_paths: tuple[str, str] | None = None,
    ) -> dict[str, Any]:
        """Compose pixel-locked TOP reference strip (single OR dual side-by-side `[left | right]`) + masked BOTTOM target canvas."""
        strip_cfg = max(224, min(352, int(self.cfg.visual_reference_strip_height)))
        ref_h = max(224, min(strip_cfg, (int(round(target_h * 0.38)) // 32) * 32))
        if ref_h < 224:
            ref_h = 224
        total_w = ((target_w + 31) // 32) * 32
        total_h = ((ref_h + target_h + 31) // 32) * 32
        actual_th = total_h - ref_h

        sep_h = 18
        inner_ref_h = max(128, ref_h - sep_h)

        if dual_ref_paths is not None:
            left_p, right_p = dual_ref_paths
            half_w = (total_w - 8) // 2
            right_w = total_w - 8 - half_w
            ref_inner = Image.new("RGB", (total_w, inner_ref_h), (245, 245, 245))
            with Image.open(left_p) as lim:
                left_slot = self._extract_strip_portrait(lim.convert("RGB"), half_w, inner_ref_h, single_slot=False)
            with Image.open(right_p) as rim:
                right_slot = self._extract_strip_portrait(rim.convert("RGB"), right_w, inner_ref_h, single_slot=False)
            ref_inner.paste(left_slot, (0, 0))
            ref_inner.paste(right_slot, (half_w + 8, 0))
            d_div = ImageDraw.Draw(ref_inner)
            d_div.rectangle([half_w, 0, half_w + 7, inner_ref_h], fill=(248, 248, 248))
            d_div.rectangle([half_w + 3, 0, half_w + 4, inner_ref_h], fill=(30, 30, 30))
        else:
            with Image.open(ref_path) as rim:
                ref_inner = self._extract_strip_portrait(rim.convert("RGB"), total_w, inner_ref_h, single_slot=True)

        canvas = Image.new("RGB", (total_w, total_h), (128, 128, 128))
        # Leave a clean 14px white separation band + 4px crisp black rule at bottom of reference strip (inside mask=0)
        # so the reference portrait's eyes/features NEVER press directly against the target panel's top edge!
        canvas.paste(ref_inner, (0, 0))
        d_can = ImageDraw.Draw(canvas)
        d_can.rectangle([0, inner_ref_h, total_w, ref_h - 4], fill=(248, 248, 248))
        d_can.rectangle([0, ref_h - 4, total_w, ref_h], fill=(15, 15, 15))

        mask_img = Image.new("L", (total_w, total_h), 0)
        mask_img.paste(255, (0, ref_h, total_w, total_h))

        def _png_bytes(im: Image.Image) -> bytes:
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            return buf.getvalue()

        ctrl_bytes: bytes | None = None
        if ctrl_src_path and Path(ctrl_src_path).is_file():
            with Image.open(ctrl_src_path) as cim:
                cim = cim.convert("RGB").resize((total_w, actual_th), Image.Resampling.LANCZOS)
            ctrl_canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
            ctrl_canvas.paste(ref_inner, (0, 0))
            ctrl_canvas.paste(cim, (0, ref_h))
            ctrl_bytes = _png_bytes(ctrl_canvas)

        return {
            "canvas_bytes": _png_bytes(canvas),
            "mask_bytes": _png_bytes(mask_img),
            "ctrl_bytes": ctrl_bytes,
            "total_w": total_w,
            "total_h": total_h,
            "ref_h": ref_h,
            "crop_y0": ref_h + 6,
            "target_w": target_w,
            "target_h": target_h,
            "is_dual": dual_ref_paths is not None,
        }

    def _collect_loras(
        self,
        request: ImageGenRequest,
        available_loras: list[str] | tuple[str, ...] | set[str] | None = None,
    ) -> list[dict[str, Any]]:
        merged: list[dict[str, Any]] = []
        seen: set[str] = set()
        for entry in list(self.cfg.default_loras) + list(request.loras):
            requested_name = str(entry.get("name", "")).strip()
            if not requested_name:
                continue
            name = resolve_comfyui_lora_name(requested_name, available_loras)
            if name is None:
                logger.warning("[ComfyUI] LoRA 未安装，已跳过: %s", requested_name)
                continue
            if name in seen:
                continue
            seen.add(name)
            merged.append(
                {
                    "name": name,
                    "strength": float(entry.get("strength", 0.65)),
                    "strength_clip": float(entry.get("strength_clip", entry.get("strength", 0.65))),
                }
            )
        return merged

    def _resolve_lllite_spec(
        self,
        request: ImageGenRequest,
        *,
        available_nodes: set[str] | None = None,
    ) -> tuple[str, float, float, float, str] | None:
        """Decide whether Anima LLLite should be attached and return (mode, strength, start_pct, end_pct, preprocessor).

        `mode` is one of: `"lllite_t2i"`, `"lllite_i2i"`, or `None` (pure I2I / legacy ControlNet).
        """
        if self.cfg.architecture != "anima" or not self.cfg.anima_lllite_model:
            return None

        meta = request.metadata or {}
        workflow_mode = str(meta.get("workflow_mode", "")).lower().strip()
        if workflow_mode == "edit":
            return None  # Localized surgical edits preserve existing image cleanly via low-denoise I2I

        strategy = self.cfg.redraw_strategy
        if strategy in ("i2i", "controlnet"):
            return None

        # Verify LLLite node exists when server capabilities have been probed
        if available_nodes is not None:
            has_sd = "AnimaLLLiteApply_sdscripts" in available_nodes
            has_core = "AnimaLLLiteApply" in available_nodes and "ModelPatchLoader" in available_nodes
            if not (has_sd or has_core):
                return None

        base_str = float(self.cfg.anima_lllite_strength)
        base_start = float(self.cfg.anima_lllite_start_percent)
        base_end = float(self.cfg.anima_lllite_end_percent)
        prep = self.cfg.anima_lllite_preprocessor

        if strategy == "lllite":
            return ("lllite_t2i", base_str, base_start, base_end, prep)
        if strategy == "lllite_i2i":
            return ("lllite_i2i", base_str, base_start, base_end, prep)

        # Smart "auto" routing empirically calibrated for manga2manga on Anima:
        redraw_mode = str(meta.get("redraw_mode", "auto")).lower().strip()
        redraw_mode_id = str(meta.get("redraw_mode_id", "")).lower().strip()
        layout_mode = str(meta.get("redraw_layout_mode", "preserve")).lower().strip()
        pose_fidelity = str(meta.get("pose_fidelity", "balanced")).lower().strip()

        if redraw_mode == "colorize":
            # B&W -> Color: EmptyLatent + LLLite eliminates grayscale latent bleed AND erases source bubbles!
            if pose_fidelity == "strict":
                return ("lllite_t2i", min(0.90, max(0.84, base_str + 0.06)), base_start, min(0.86, max(0.82, base_end + 0.04)), prep)
            return ("lllite_t2i", min(0.86, max(0.74, base_str)), base_start, min(0.84, max(0.75, base_end)), prep)
        if redraw_mode in ("monochrome_ink", "2d_to_3d", "artist_style"):
            return ("lllite_t2i", min(0.82, max(0.65, base_str)), base_start, min(0.80, max(0.65, base_end)), prep)
        if redraw_mode == "remaster":
            if layout_mode == "recompose" or pose_fidelity == "creative":
                # When a Character Micro-LoRA already locks character identity/silhouettes, relax rough-sketch LLLite
                # slightly so legacy blocky SFX scribbles on rough webcomic drafts never turn into floating ink shapes!
                default_ln = {str(d.get("name", "")).strip() for d in self.cfg.default_loras}
                has_char_lora = any(
                    str(l.get("name", "")).strip() and str(l.get("name", "")).strip() not in default_ln
                    for l in request.loras
                )
                if has_char_lora:
                    return ("lllite_t2i", min(0.42, max(0.36, base_str * 0.52)), base_start, min(0.46, max(0.40, base_end * 0.58)), prep)
                # Balanced structural anchor preserves key character silhouettes (e.g. horns/weapons) while upgrading perspective
                return ("lllite_t2i", min(0.60, max(0.54, base_str * 0.74)), base_start, min(0.66, max(0.60, base_end * 0.82)), prep)
            return ("lllite_t2i", min(0.68, base_str * 0.85), base_start, min(0.72, base_end * 0.90), prep)
        if redraw_mode in ("3d_to_2d", "genre_shift", "auto"):
            # 3D-to-2D / genre_shift: VAE I2I dissolves 3D bubbles & watermarks without white-pillow artifacts!
            return None
        return None

    def _resolve_artist_mixer_chain(self, request: ImageGenRequest) -> str:
        if self.cfg.architecture != "anima":
            return ""
        if self.cfg.artist_mixer_chain.strip():
            return self.cfg.artist_mixer_chain.strip()
        if self.cfg.use_artist_mixer_for_style_tags:
            tags = (request.metadata or {}).get("artist_tags") or []
            cleaned = [str(t).strip() for t in tags if str(t).strip()]
            if cleaned:
                return ", ".join(cleaned)
        return ""

    # ---------------- MOSS-Image Second Engine Helpers (ComfyUI >= 0.42.0) ----------------

    def _resolve_moss_control_lora(self, request: ImageGenRequest) -> tuple[str, float] | None:
        """Select a configured lightweight MOSS-Image Control LoRA (~290MB) matching the active redraw mode."""
        if self.cfg.architecture != "moss_image" or not self.cfg.moss_control_loras:
            return None
        meta = request.metadata or {}
        mode_tag = str(meta.get("workflow_mode", "")).lower().strip()
        if mode_tag == "edit":
            return None
        if not request.source_image_path and mode_tag != "whole_page":
            return None
        cmap = {str(k).lower().strip(): str(v).strip() for k, v in self.cfg.moss_control_loras.items() if str(v).strip()}
        if not cmap:
            return None

        redraw_mode = str(meta.get("redraw_mode", "auto")).lower().strip()
        pref_order: list[str]
        if mode_tag == "whole_page":
            pref_order = ["lineart", "canny", "scribble"]
        elif redraw_mode in ("colorize", "monochrome_ink", "artist_style"):
            pref_order = [redraw_mode, "lineart", "canny", "scribble"]
        elif redraw_mode == "remaster":
            pref_order = ["remaster", "scribble", "lineart", "canny", "dwpose"]
        elif redraw_mode in ("3d_to_2d", "2d_to_3d"):
            pref_order = [redraw_mode, "depth", "lineart", "dwpose", "normal", "canny"]
        else:
            pref_order = [redraw_mode, "lineart", "depth", "canny", "dwpose", "scribble"]

        for key in pref_order:
            if key in cmap:
                return cmap[key], float(self.cfg.moss_control_strength)
        return None

    def _select_moss_edit_backend(self, available_nodes: set[str] | None) -> str:
        """Choose the active MOSS-Image multi-reference edit node backend (`native`, `ostris_edit`, or `none`).

        ComfyUI >= 0.49.0 ships native `TextEncodeMOSSImageEdit` + core `MOSSImage.preprocess_refs()` KV-cache
        (which supersedes and breaks the legacy v0.42 `MOSSImageOstrisEditModelPatch` `pe_embedder` monkeypatch).
        In `auto` mode we always prefer `native` when `TextEncodeMOSSImageEdit` is present, and seamlessly fall back
        to `ostris_edit` on ComfyUI 0.42–0.48 servers.
        """
        mode = self.cfg.moss_edit_node_mode
        if mode == "none":
            return "none"
        has_native = available_nodes is None or "TextEncodeMOSSImageEdit" in available_nodes
        has_ostris = available_nodes is None or {"TextEncodeMOSSImageOstrisEdit", "MOSSImageOstrisEditModelPatch"}.issubset(available_nodes)
        if mode == "native":
            return "native" if has_native else "none"
        if mode == "ostris_edit":
            return "ostris_edit" if has_ostris else "none"
        # mode == "auto"
        if available_nodes is not None and "TextEncodeMOSSImageEdit" in available_nodes:
            return "native"
        if has_ostris:
            return "ostris_edit"
        return "none"

    def _can_use_moss_ostris_edit(self, available_nodes: set[str] | None) -> bool:
        return self._select_moss_edit_backend(available_nodes) != "none"

    def _resolve_moss_edit_format(self, active_loras: list[dict[str, Any]]) -> str:
        """Pick the exact ComfyUI v0.49+ `TextEncodeMOSSImageEdit.edit_format` matching the active LoRA."""
        if self.cfg.moss_edit_format != "auto":
            return self.cfg.moss_edit_format
        for lora in active_loras:
            ln = str(lora.get("name", "")).lower()
            if ("moss_image_edit" in ln or "moss-image-edit" in ln) and "charref" not in ln and "ostris" not in ln:
                return "Moss-Image-Edit"
        return "ai-toolkit" if self.cfg.moss_kv_cache else "ai-toolkit (kv_cache off)"

    @staticmethod
    def _extract_single_view_from_sheet(ref_path: str, *, panel_role: str = "") -> bytes | None:
        """Detect a wide multi-view character turnaround sheet (2/3/4 views) and isolate the optimal single view.

        - On a 3-view canonical sheet `[full-body | wide 3/4 hero portrait | side profile]`, picks the
          high-detail center 3/4 portrait (`spans[1]`) for close-up / medium / insert / impact shots (giving
          Qwen3.5-9B & FLUX.2 VAE ~2.5x sharper facial/hair pixels) and the full-body frontal view (`spans[0]`)
          for full / cover / establishing shots.
        - On equal-width 2-view or 4-view turnaround sheets, isolates the leftmost frontal view (`spans[0]`).
        - Returns `None` when the input is already a single-subject portrait/illustration (upload untouched).
        """
        p = Path(ref_path)
        if not p.is_file():
            return None
        try:
            with Image.open(p) as raw_im:
                im = raw_im.convert("RGB")
                w, h = im.size
                if w < 768 or (w / max(1, h)) < 1.28:
                    return None

                # Downsample to a fast analysis strip to locate vertical background gutters between turnaround views
                aw = 320
                ah = max(64, int(round(h * aw / w)))
                small = im.resize((aw, ah), Image.Resampling.BILINEAR)
                px = small.load()
                corners = [px[2, 2], px[aw - 3, 2], px[2, ah - 3], px[aw - 3, ah - 3]]
                bg = tuple(int(round(sum(c[ch] for c in corners) / 4.0)) for ch in range(3))

                # Scan upper 66% first so weapons/staves/capes near the bottom never bridge adjacent turnaround views!
                upper_ah = max(32, int(round(ah * 0.66)))

                def _find_spans(y_limit: int) -> list[tuple[int, int]]:
                    col_fg: list[float] = []
                    for x in range(aw):
                        fg_cnt = 0
                        for y in range(y_limit):
                            r, g, b = px[x, y]
                            if abs(r - bg[0]) + abs(g - bg[1]) + abs(b - bg[2]) > 42:
                                fg_cnt += 1
                        col_fg.append(fg_cnt / float(y_limit))
                    res_spans: list[tuple[int, int]] = []
                    in_s = False
                    s0_i = 0
                    for x, frac in enumerate(col_fg):
                        if frac >= 0.035:
                            if not in_s:
                                in_s = True
                                s0_i = x
                        else:
                            if in_s:
                                if (x - s0_i) >= max(16, int(aw * 0.08)):
                                    res_spans.append((s0_i, x))
                                in_s = False
                    if in_s and (aw - s0_i) >= max(16, int(aw * 0.08)):
                        res_spans.append((s0_i, aw))
                    return res_spans

                spans = _find_spans(upper_ah)
                if len(spans) < 2:
                    spans = _find_spans(ah)

                if len(spans) < 2:
                    return None

                # Smart role-aware view choice: on 3-view `[full | wider 3/4 hero portrait | profile]` sheets,
                # pick the crisp center 3/4 portrait for closeup/medium/insert/impact/establishing framing
                # so Qwen3.5-9B (384x384 VLM) always gets sharp hairstyle/bangs/face pixels!
                chosen_idx = 0
                role_low = (panel_role or "").lower().strip()
                if len(spans) == 3 and role_low in ("closeup", "medium", "insert", "impact", "establishing"):
                    w0 = spans[0][1] - spans[0][0]
                    w1 = spans[1][1] - spans[1][0]
                    if w1 >= w0 * 1.12:
                        chosen_idx = 1

                sx0, sx1 = spans[chosen_idx]
                span_w = max(1, sx1 - sx0)
                pad = max(4, int(round(span_w * 0.12)))
                cx0 = max(0, int(round((sx0 - pad) * w / aw)))
                cx1 = min(w, int(round((sx1 + pad) * w / aw)))
                # Clamp strictly inside midpoints to adjacent views so neighboring views NEVER leak into the crop
                if chosen_idx > 0:
                    mid_prev = int(round(((spans[chosen_idx - 1][1] + sx0) * 0.5) * w / aw))
                    cx0 = max(cx0, min(cx1 - 64, mid_prev))
                if chosen_idx + 1 < len(spans):
                    mid_next = int(round(((sx1 + spans[chosen_idx + 1][0]) * 0.5) * w / aw))
                    cx1 = min(cx1, max(cx0 + 64, mid_next))
                if (cx1 - cx0) < 128 or (cx1 - cx0) > int(w * 0.72):
                    return None

                # For close-ups, focus strictly on the upper head-and-shoulders bust (68% height) so MOSS gets sharper
                # facial/hair detail and NEVER echoes a full-body standing pose from the reference sheet!
                cy1 = max(256, int(round(h * 0.68))) if role_low == "closeup" else h
                cropped = im.crop((cx0, 0, cx1, cy1))
                # Pad narrow full-body crops slightly on left/right with background color to avoid extreme aspect distortion
                cw, ch = cropped.size
                target_w = max(cw, int(round(ch * 0.72)))
                if target_w > cw:
                    padded = Image.new("RGB", (target_w, ch), bg)
                    padded.paste(cropped, ((target_w - cw) // 2, 0))
                    cropped = padded
                buf = io.BytesIO()
                cropped.save(buf, format="PNG")
                return buf.getvalue()
        except Exception:
            return None

    def _resolve_moss_depth_control(
        self,
        request: ImageGenRequest,
        *,
        available_nodes: set[str] | None = None,
    ) -> tuple[str, float, float] | None:
        """Resolve native ComfyUI v0.49+ `MOSSImageControl(depth_map)` + `moss_depth_control_lora` for `comic2manga`.

        Returns `(lora_name, strength, end_percent)` when a source panel is being redrawn (`workflow_mode != 'edit'`)
        and both `MOSSImageControl` & `DepthAnythingV2Preprocessor` are available. Stacks natively with `CharRef v2`!
        """
        if self.cfg.architecture != "moss_image":
            return None
        lora_name = self.cfg.moss_depth_control_lora.strip()
        if not lora_name or not request.source_image_path:
            return None
        meta = request.metadata or {}
        mode_tag = str(meta.get("workflow_mode", "")).lower().strip()
        if mode_tag in ("edit", "whole_page"):
            return None
        if available_nodes is not None:
            if not {"MOSSImageControl", "DepthAnythingV2Preprocessor"}.issubset(available_nodes):
                return None

        redraw_mode = str(meta.get("redraw_mode", "auto")).lower().strip()
        redraw_mode_id = str(meta.get("redraw_mode_id", "")).lower().strip()
        layout_mode = str(meta.get("redraw_layout_mode", "preserve")).lower().strip()
        pose_fidelity = str(meta.get("pose_fidelity", "balanced")).lower().strip()
        base_str = float(self.cfg.moss_depth_control_strength)
        base_end = float(self.cfg.moss_depth_control_end)

        if redraw_mode_id == "bw_to_full_color" or (redraw_mode == "colorize" and redraw_mode_id != "webcomic_to_anime_color"):
            return lora_name, min(0.82, max(0.78, base_str + 0.06)), min(0.64, max(0.58, base_end))
        if redraw_mode == "remaster" or redraw_mode_id == "webcomic_to_anime_color":
            # Commercial redraw uses depth only as a light composition hint. It must retain enough
            # denoising freedom to replace rough lines, SFX and scanlation artifacts completely.
            return lora_name, min(0.50, max(0.38, base_str * 0.66)), min(0.48, max(0.38, base_end * 0.72))
        if redraw_mode in ("3d_to_2d", "2d_to_3d", "genre_shift", "auto"):
            return lora_name, min(0.72, base_str), min(0.56, base_end - 0.04)
        return lora_name, base_str, base_end

    @staticmethod
    def _suppress_source_bubbles_for_depth(img_path: str) -> bytes | None:
        """Pure-NumPy/PIL general speech-bubble & caption-box suppressor for `comic2manga` depth conditioning.

        Detects enclosed uniform bright/neutral regions containing floating dark text strokes (never touching faces,
        clothing, or open paper backgrounds), expands slightly to cover bubble outlines, and smoothly diffuses
        surrounding colors inward so `DepthAnythingV2` sees continuous geometry instead of legacy bubble cutouts.
        Returns cleaned PNG bytes when at least one bubble/caption box is removed, else `None`.
        """
        p = Path(img_path)
        if not p.is_file():
            return None
        try:
            with Image.open(p) as raw_im:
                im = raw_im.convert("RGB")
            w, h = im.size
            if w < 64 or h < 64:
                return None

            # Fast analysis grid (<= 360px max side keeps pure-Python BFS < 40ms with zero OpenCV dependency)
            max_side = 360
            scale = min(1.0, max_side / float(max(w, h)))
            aw = max(32, int(round(w * scale)))
            ah = max(32, int(round(h * scale)))
            small = im.resize((aw, ah), Image.Resampling.BILINEAR)
            s_arr = np.asarray(small, dtype=np.float32)
            gray = 0.299 * s_arr[:, :, 0] + 0.587 * s_arr[:, :, 1] + 0.114 * s_arr[:, :, 2]
            chroma = s_arr.max(axis=2) - s_arr.min(axis=2)
            # Strictly bright white achromatic paper fill (gray >= 225, chroma <= 18 excludes shaded gray characters & skin tones!)
            bright = (gray >= 225.0) & (chroma <= 18.0)

            visited = np.zeros((ah, aw), dtype=np.bool_)
            bubble_small = np.zeros((ah, aw), dtype=np.bool_)
            total_area = float(aw * ah)
            min_area = max(36, int(total_area * 0.004))
            max_area = int(total_area * 0.18)
            found_any = False

            ys, xs = np.nonzero(bright)
            for idx_p in range(len(ys)):
                sy, sx = int(ys[idx_p]), int(xs[idx_p])
                if visited[sy, sx]:
                    continue
                # 4-connected BFS for this achromatic bright region
                q: deque[tuple[int, int]] = deque([(sy, sx)])
                visited[sy, sx] = True
                pts: list[tuple[int, int]] = []
                min_y = max_y = sy
                min_x = max_x = sx
                while q:
                    cy, cx = q.popleft()
                    pts.append((cy, cx))
                    if cy < min_y:
                        min_y = cy
                    elif cy > max_y:
                        max_y = cy
                    if cx < min_x:
                        min_x = cx
                    elif cx > max_x:
                        max_x = cx
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < ah and 0 <= nx < aw and bright[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))

                area = len(pts)
                if area < min_area or area > max_area:
                    continue
                touches_edges = int(min_x == 0) + int(min_y == 0) + int(max_x == aw - 1) + int(max_y == ah - 1)
                if touches_edges >= 3:
                    continue

                bh = max_y - min_y + 1
                bw = max_x - min_x + 1
                # Genuine speech bubbles/caption boxes are compact and never sprawl across half the panel width
                if bw > aw * 0.45 or bh > ah * 0.72:
                    continue
                comp = np.zeros((bh, bw), dtype=np.bool_)
                for py, px in pts:
                    comp[py - min_y, px - min_x] = True

                sub_gray = gray[min_y : max_y + 1, min_x : max_x + 1]
                interior_vals = sub_gray[comp]
                interior_mean = float(interior_vals.mean())
                if interior_mean < 228.0 or float(interior_vals.std()) > 16.0:
                    continue

                # Flood-fill exterior around a 1px border to isolate strictly interior holes (floating dark text glyphs!)
                pad = np.zeros((bh + 2, bw + 2), dtype=np.bool_)
                pad[1:-1, 1:-1] = comp
                ext = np.zeros_like(pad)
                eq: deque[tuple[int, int]] = deque([(0, 0)])
                ext[0, 0] = True
                ph, pw = bh + 2, bw + 2
                while eq:
                    cy, cx = eq.popleft()
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < ph and 0 <= nx < pw and not pad[ny, nx] and not ext[ny, nx]:
                            ext[ny, nx] = True
                            eq.append((ny, nx))
                filled = ~ext[1:-1, 1:-1]
                holes = filled & (~comp)
                filled_area = int(filled.sum())
                hole_pixels = int(holes.sum())
                if filled_area < 40:
                    continue
                # Compactness / rectangularity gate (oval ~0.78, rect ~1.0, starburst ~0.70;
                # ragged character faces/shoulders & sprawling B&W rubble <=0.54!)
                bbox_fill_ratio = filled_area / float(bw * bh)
                if bbox_fill_ratio < 0.56:
                    continue
                hole_ratio = hole_pixels / float(filled_area)
                if not (0.005 <= hole_ratio <= 0.45):
                    continue

                # Perimeter contrast check: genuine speech bubbles/caption boxes have a darker ink border along >=50% of boundary
                y0_b = max(0, min_y - 2)
                y1_b = min(ah, max_y + 3)
                x0_b = max(0, min_x - 2)
                x1_b = min(aw, max_x + 3)
                local_mask = np.zeros((y1_b - y0_b, x1_b - x0_b), dtype=np.uint8)
                local_mask[min_y - y0_b : max_y + 1 - y0_b, min_x - x0_b : max_x + 1 - x0_b] = filled.astype(np.uint8) * 255
                local_dil = np.asarray(Image.fromarray(local_mask, mode="L").filter(ImageFilter.MaxFilter(size=5)), dtype=np.uint8) > 127
                perim_ring = local_dil & (local_mask == 0)
                if perim_ring.any():
                    perim_gray = gray[y0_b:y1_b, x0_b:x1_b][perim_ring]
                    dark_border_frac = float((perim_gray < interior_mean - 35.0).mean())
                    if dark_border_frac < 0.45:
                        continue

                # Count disconnected dark text-glyph islands strictly inside the filled bubble
                h_vis = np.zeros((bh, bw), dtype=np.bool_)
                dark_glyphs = 0
                hys, hxs = np.nonzero(holes)
                max_glyph_area = max(180, int(filled_area * 0.18))
                for hi in range(len(hys)):
                    gy, gx = int(hys[hi]), int(hxs[hi])
                    if h_vis[gy, gx]:
                        continue
                    gq: deque[tuple[int, int]] = deque([(gy, gx)])
                    h_vis[gy, gx] = True
                    g_pts: list[tuple[int, int]] = []
                    while gq:
                        cy, cx = gq.popleft()
                        g_pts.append((cy, cx))
                        for dy in (-1, 0, 1):
                            for dx in (-1, 0, 1):
                                if dy == 0 and dx == 0:
                                    continue
                                ny, nx = cy + dy, cx + dx
                                if 0 <= ny < bh and 0 <= nx < bw and holes[ny, nx] and not h_vis[ny, nx]:
                                    h_vis[ny, nx] = True
                                    gq.append((ny, nx))
                    ga = len(g_pts)
                    if 2 <= ga <= max_glyph_area:
                        g_mean = float(np.mean([sub_gray[py, px] for py, px in g_pts]))
                        if g_mean < 130.0:
                            dark_glyphs += 1

                aspect_elong = max(bh / max(1.0, bw), bw / max(1.0, bh))
                if (
                    dark_glyphs >= 3
                    or (dark_glyphs >= 2 and bbox_fill_ratio >= 0.65)
                    or (dark_glyphs >= 1 and aspect_elong >= 1.45 and bbox_fill_ratio >= 0.62)
                ):
                    bubble_small[min_y : max_y + 1, min_x : max_x + 1] |= filled
                    found_any = True

            # General bottom-margin watermark suppressor (catches white-outlined dark text stamps on COLOR / 3D frames;
            # skip on pure monochrome B&W ink scans where white paper + black rubble/hatching fills every column!)
            is_colored_source = float((chroma >= 24.0).mean()) >= 0.08
            wm_y0 = max(0, int(round(ah * 0.925)))
            wm_band = gray[wm_y0:ah, :]
            wm_ch = chroma[wm_y0:ah, :]
            if is_colored_source and wm_band.size > 0:
                hi_pix = (wm_band >= 215.0) & (wm_ch <= 24.0)
                lo_pix = wm_band <= 75.0
                # Columns containing BOTH stark white halo/text AND pitch-black ink stroke inside the bottom 7.5% strip
                col_has_pair = hi_pix.any(axis=0) & lo_pix.any(axis=0)
                # Group contiguous/near-contiguous columns (gap <= 6px) into candidate watermark spans
                wm_spans: list[tuple[int, int]] = []
                x_i = 0
                while x_i < aw:
                    if col_has_pair[x_i]:
                        xs0 = x_i
                        last_hit = x_i
                        hits = 1
                        x_i += 1
                        while x_i < aw and (x_i - last_hit) <= 6:
                            if col_has_pair[x_i]:
                                last_hit = x_i
                                hits += 1
                            x_i += 1
                        span_w = last_hit - xs0 + 1
                        if hits >= 8 and int(aw * 0.08) <= span_w <= int(aw * 0.52):
                            wm_spans.append((xs0, last_hit + 1))
                    else:
                        x_i += 1
                for xs0, xs1 in wm_spans:
                    sub_hi = hi_pix[:, xs0:xs1]
                    sub_lo = lo_pix[:, xs0:xs1]
                    # Verify genuine horizontal text-stroke alternation (high edge transition density)
                    transitions = int(np.abs(np.diff(sub_lo.astype(np.int8), axis=1)).sum())
                    if transitions >= 12 and float(sub_hi.mean()) >= 0.05:
                        bubble_small[wm_y0:ah, max(0, xs0 - 3) : min(aw, xs1 + 3)] = True
                        found_any = True

            if not found_any:
                return None

            # Upscale mask to full resolution with tight dilation so black bubble outlines are
            # cleanly swallowed without expanding 15-30px into dark roofs, faces, or neighboring ink!
            mask_img = Image.fromarray((bubble_small.astype(np.uint8) * 255), mode="L").resize((w, h), Image.Resampling.NEAREST)
            dilate_k = max(5, min(11, int(round(min(w, h) * 0.016)) | 1))
            rem = dilate_k
            while rem > 1:
                step_k = min(9, rem if rem % 2 == 1 else rem + 1)
                mask_img = mask_img.filter(ImageFilter.MaxFilter(size=step_k))
                rem = max(0, rem - (step_k - 1))

            mask_bool = np.asarray(mask_img, dtype=np.uint8) > 127
            if not mask_bool.any():
                return None

            # Seamless 2D directional boundary interpolation (eliminates flat oval depth blobs AND
            # prevents pitch-black bubble-border/roof ink from bleeding dark smudges into B&W fills!)
            orig_arr = np.asarray(im, dtype=np.float32)
            valid = ~mask_bool
            fallback_rgb = orig_arr[valid].mean(axis=0) if valid.any() else np.array([235.0, 235.0, 235.0], dtype=np.float32)

            # Work on a <=512px grid for instant (<15ms) 4-way boundary color + distance propagation, then upscale smoothly
            iw = min(w, 512)
            ih = max(32, int(round(h * iw / float(w))))
            small_im = im.resize((iw, ih), Image.Resampling.BILINEAR)
            small_raw = np.asarray(small_im, dtype=np.float32)
            small_rgb = np.asarray(small_im.filter(ImageFilter.GaussianBlur(radius=1.2)), dtype=np.float32)
            small_m = np.asarray(mask_img.resize((iw, ih), Image.Resampling.NEAREST), dtype=np.uint8) > 127
            small_v = ~small_m
            if not is_colored_source:
                # On monochrome B&W manga panels, skip dark ink borders/hatched roof edges (<185) as color
                # donors so erased speech bubbles fill cleanly with surrounding bright paper/ceiling tone
                # instead of dark charcoal/brown smudges!
                small_g = 0.299 * small_raw[:, :, 0] + 0.587 * small_raw[:, :, 1] + 0.114 * small_raw[:, :, 2]
                light_v = small_v & (small_g >= 185.0)
                if light_v.any():
                    small_v = light_v
                    small_rgb = small_raw
                    fallback_rgb = np.array([242.0, 242.0, 242.0], dtype=np.float32)

            prop_m = ~small_v
            inf_d = float(iw + ih)
            # Horizontal left->right & right->left nearest-boundary propagation
            l_col = small_rgb.copy(); l_dist = np.where(small_v, 0.0, inf_d)
            for x in range(1, iw):
                m_x = prop_m[:, x]
                l_col[m_x, x] = l_col[m_x, x - 1]
                l_dist[m_x, x] = l_dist[m_x, x - 1] + 1.0
            r_col = small_rgb.copy(); r_dist = np.where(small_v, 0.0, inf_d)
            for x in range(iw - 2, -1, -1):
                m_x = prop_m[:, x]
                r_col[m_x, x] = r_col[m_x, x + 1]
                r_dist[m_x, x] = r_dist[m_x, x + 1] + 1.0
            # Vertical top->bottom & bottom->top nearest-boundary propagation
            t_col = small_rgb.copy(); t_dist = np.where(small_v, 0.0, inf_d)
            for y in range(1, ih):
                m_y = prop_m[y, :]
                t_col[y, m_y] = t_col[y - 1, m_y]
                t_dist[y, m_y] = t_dist[y - 1, m_y] + 1.0
            b_col = small_rgb.copy(); b_dist = np.where(small_v, 0.0, inf_d)
            for y in range(ih - 2, -1, -1):
                m_y = prop_m[y, :]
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
            if not is_colored_source:
                # Enforce pure neutral monochrome luminance on B&W manga bubble fills so erased shout
                # bubbles (e.g. dark train ceilings) never inherit chromatic brown/tan tints!
                iluma = (
                    0.299 * interp_small[:, :, 0]
                    + 0.587 * interp_small[:, :, 1]
                    + 0.114 * interp_small[:, :, 2]
                )
                iluma = np.clip(iluma, 175.0, 252.0)
                interp_small = np.stack([iluma, iluma, iluma], axis=2)
            interp_full = np.asarray(
                Image.fromarray(np.clip(interp_small, 0, 255).astype(np.uint8), mode="RGB").resize((w, h), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            work = orig_arr.copy()
            work[mask_bool] = interp_full[mask_bool]
            for rad in (16, 9, 4):
                blurred = np.asarray(
                    Image.fromarray(np.clip(work, 0, 255).astype(np.uint8), mode="RGB").filter(ImageFilter.GaussianBlur(radius=rad)),
                    dtype=np.float32,
                )
                work[mask_bool] = blurred[mask_bool]
            # Blend outer feather cleanly so DepthAnythingV2 never detects a hard polygon step
            soft_m = np.asarray(mask_img.filter(ImageFilter.GaussianBlur(radius=5.0)), dtype=np.float32)[:, :, None] / 255.0
            final_arr = np.clip(orig_arr * (1.0 - soft_m) + work * soft_m, 0, 255).astype(np.uint8)
            buf = io.BytesIO()
            Image.fromarray(final_arr, mode="RGB").save(buf, format="PNG")
            return buf.getvalue()
        except Exception:
            return None

    def _select_moss_edit_refs(
        self,
        request: ImageGenRequest,
        *,
        available_nodes: set[str] | None = None,
    ) -> list[tuple[str, str, str]]:
        """Collect up to 3 `(path, role, label)` reference images for MOSS-Image Edit / CharRef KV-Cache injection."""
        if self.cfg.architecture != "moss_image" or self.cfg.moss_edit_node_mode == "none":
            return []
        if not self._can_use_moss_ostris_edit(available_nodes):
            return []

        meta = request.metadata or {}
        mode_tag = str(meta.get("workflow_mode", "")).lower().strip()
        panel_role = str(meta.get("panel_role", "")).lower().strip()
        redraw_mode = str(meta.get("redraw_mode", "auto")).lower().strip()
        redraw_mode_id = str(meta.get("redraw_mode_id", "")).lower().strip()
        commercial_redraw = redraw_mode == "remaster" or redraw_mode_id == "webcomic_to_anime_color"
        if panel_role == "character_sheet":
            return []

        depth_ctrl = self._resolve_moss_depth_control(request, available_nodes=available_nodes)
        ctrl_spec = self._resolve_moss_control_lora(request)
        has_charref = bool(self.cfg.moss_charref_lora.strip())
        has_edit_lora = bool(self.cfg.moss_edit_lora.strip())
        selected: list[tuple[str, str, str]] = []
        seen: set[str] = set()

        def _add(path: str | None, role: str, label: str) -> None:
            if len(selected) >= 3 or not path:
                return
            p = Path(path)
            if not p.is_file():
                return
            rp = str(p.resolve())
            if rp in seen:
                return
            seen.add(rp)
            selected.append((str(p), role, label))

        # Surgical localized edit mode (`workflow_mode == 'edit'`) with official Moss-Image-Edit LoRA:
        # pass ONLY the target panel as image_0 so `Moss-Image-Edit` preserves untouched pixels cleanly!
        if mode_tag == "edit" and request.source_image_path and has_edit_lora:
            _add(request.source_image_path, "source", "target panel")
            return selected

        # When MOSSImageControl(depth_map) handles source composition, NEVER feed source_image_path into
        # TextEncodeMOSSImageEdit (prevents legacy bubble copying and duplicate character clones!).
        if request.source_image_path and not commercial_redraw and depth_ctrl is None and (ctrl_spec is not None or mode_tag in ("edit", "whole_page")):
            _add(request.source_image_path, "source", "source panel" if mode_tag != "whole_page" else "page blueprint")

        if has_charref or ctrl_spec is not None or mode_tag == "edit":
            char_refs = [r for r in request.references if r.role == "character"]
            # CRITICAL FOR 2-3 CHAR SPATIAL FIDELITY: order Picture 1..N strictly LEFT -> RIGHT matching
            # `regional_prompts.regions` so Picture 1 ALWAYS aligns with the LEFT BBox and Picture 2 with the RIGHT BBox!
            # Prevents cross-panel outfit/color swaps when blocking reverses between adjacent shots!
            regional_spec = meta.get("regional_prompts")
            regions = (regional_spec.get("regions") or []) if isinstance(regional_spec, dict) else []
            if len(char_refs) >= 2 and len(regions) >= 2:
                ordered_chars: list[Any] = []
                used_idx: set[int] = set()
                for reg in regions:
                    cid = str(reg.get("character_id", "")).strip().lower()
                    cname = str(reg.get("character_name", "")).strip().lower()
                    base_cname = re.sub(r"\s*\([^)]*\)\s*$", "", cname).strip()
                    matched_i = None
                    for i_r, r in enumerate(char_refs):
                        if i_r in used_idx:
                            continue
                        rid_l = (r.id or "").lower()
                        rname_l = re.sub(r"\s*\([^)]*\)\s*$", "", (r.name or "").lower()).strip()
                        if (cid and (cid in rid_l or rid_l.endswith(cid))) or (
                            base_cname and (rname_l == base_cname or base_cname in rname_l or rname_l in base_cname)
                        ):
                            matched_i = i_r
                            break
                    if matched_i is not None:
                        used_idx.add(matched_i)
                        ordered_chars.append(char_refs[matched_i])
                for i_r, r in enumerate(char_refs):
                    if i_r not in used_idx:
                        ordered_chars.append(r)
                char_refs = ordered_chars
            for r in char_refs:
                _add(r.path, "character", r.name or "character")
            if has_charref:
                for r in request.references:
                    if r.role == "style":
                        _add(r.path, "style", r.name or "style reference")

        return selected

    @staticmethod
    def _strip_cjk_for_moss_textless_prompt(text: str) -> str:
        """Strip raw CJK character/location names from MOSS textless image prompts AFTER Picture N binding.

        MOSS-Image's Qwen3.5-9B encoder has strong native Chinese/Japanese typography rendering, so any raw
        Chinese character name (e.g. `Picture 1 (噬魂（主角）)`) or Chinese location name (`落魂谷鬼洞`) left
        inside a textless panel/cover prompt can be literally typeset onto the image as giant cover logos or
        speech bubbles! Removing CJK tokens while preserving 100% of English visual traits & `Picture 1..N`
        bindings eliminates baked CJK text universally across novels & comics.
        """
        if not text:
            return text
        cjk_re = re.compile(r"[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]+")

        def _clean_str(s: str) -> str:
            if not cjk_re.search(s):
                return s
            # Remove parenthetical wrappers that only held CJK (e.g. "(噬魂（主角）)" or "(贝微微 / 芦苇微微)")
            out = re.sub(r"\(\s*[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef/\s_-]*\)", "", s)
            # A free-form CJK scene description is the content, not an English prompt's name label.
            # Keep descriptive prose when stripping the labels would leave no visual instruction.
            prose = re.findall(r"[\u3040-\u30ff\u3400-\u9fff]", out)
            if len(prose) >= 6 and len(prose) > len(re.findall(r"[a-zA-Z]", out)):
                return out.strip()
            # Remove remaining CJK spans and clean orphaned punctuation/whitespace
            out = cjk_re.sub("", out)
            out = re.sub(r"\(\s*\)", "", out)
            out = re.sub(r"\s*/\s*(?=[:.,;)\s]|$)", "", out)
            out = re.sub(r"(?:^|(?<=[\s\n-])):\s*", "", out)
            out = re.sub(r"\s+([,.;:])", r"\1", out)
            out = re.sub(r"[ \t]{2,}", " ", out)
            return out.strip()

        if text.lstrip().startswith("{"):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    if isinstance(parsed.get("summary"), dict) and isinstance(parsed["summary"].get("caption"), str):
                        parsed["summary"]["caption"] = _clean_str(parsed["summary"]["caption"])
                    if isinstance(parsed.get("items"), list):
                        for item in parsed["items"]:
                            if isinstance(item, dict) and isinstance(item.get("caption"), str):
                                item["caption"] = _clean_str(item["caption"])
                    return json.dumps(parsed, ensure_ascii=False)
            except Exception:
                pass
        return _clean_str(text)

    def _build_moss_workflow(
        self,
        request: ImageGenRequest,
        *,
        uploaded_source_name: str | None = None,
        uploaded_moss_refs: list[tuple[str, str, str]] | None = None,
        resolved_seed: int,
        available_nodes: set[str] | None = None,
        available_loras: list[str] | tuple[str, ...] | set[str] | None = None,
    ) -> dict[str, Any]:
        """Construct ComfyUI API graph for MOSS-Image (5B single-stream DiT + Qwen3.5-9B + FLUX.2 VAE).

        Supports:
        - Native JSON/BBox multi-subject & whole-page layouts
        - `ModelSamplingAuraFlow` (default shift=5.0) + `SkipLayerGuidanceDiTSimple` (default layer 22, graceful skip)
        - Zero-shot `CharRef` LoRA & lightweight `Control LoRAs` via `LoraLoaderModelOnly` (protecting Qwen3.5-9B!)
        - `ostris/ComfyUI-MOSS-Image-Ostris-Edit` KV-Cache multi-reference injection (`image1`..`image3`) with
          automatic graceful fallback to text + JSON/BBox layout when the custom node is not installed!
        """
        meta = request.metadata or {}
        mode_tag = str(meta.get("workflow_mode", "")).lower().strip()
        redraw_mode = str(meta.get("redraw_mode", "auto")).lower().strip()
        redraw_mode_id = str(meta.get("redraw_mode_id", "")).lower().strip()
        commercial_redraw = redraw_mode == "remaster" or redraw_mode_id == "webcomic_to_anime_color"
        if mode_tag == "whole_page":
            w, h = _align16(request.width), _align16(request.height)
        else:
            bw, bh = pick_sdxl_bucket(request.width, request.height)
            w, h = _align16(bw), _align16(bh)

        nodes_avail = available_nodes
        edit_backend = self._select_moss_edit_backend(nodes_avail)
        moss_refs = list(uploaded_moss_refs or [])
        use_edit_refs = bool(moss_refs and edit_backend != "none")
        depth_ctrl = (
            self._resolve_moss_depth_control(request, available_nodes=nodes_avail)
            if uploaded_source_name
            else None
        )
        use_depth_control = bool(depth_ctrl is not None and uploaded_source_name)
        is_surgical_edit = bool(
            mode_tag == "edit"
            and use_edit_refs
            and edit_backend == "native"
            and self.cfg.moss_edit_lora.strip()
        )
        if moss_refs and edit_backend == "none":
            logger.warning(
                "[MOSS-Image] Neither native TextEncodeMOSSImageEdit (ComfyUI >= 0.49) nor "
                "ComfyUI-MOSS-Image-Ostris-Edit nodes detected; gracefully falling back to native JSON/BBox + text prompt."
            )

        # Prompt selection: prefer rich MOSS JSON/BBox layout or natural language (never compress to Danbooru tags!)
        moss_prompt_raw = str(meta.get("moss_json_prompt", "")).strip()
        base_prompt = moss_prompt_raw or request.prompt_natural.strip() or request.prompt_danbooru.strip()
        if commercial_redraw:
            base_prompt = (
                "COMMERCIAL ANIME REDRAW: freely reconstruct the rough source into clean professional Japanese anime manga artwork, "
                "crisp controlled G-pen lineart, refined anatomy, theatrical cel and volumetric lighting with grounded deep ink shadows "
                "and balanced midtone exposure, preserve only the story beat, camera intent and major silhouettes. "
                "Do not trace or pixel-lock the source lines.\n" + base_prompt
            ).strip()

        # When MOSSImageControl(depth_map) drives comic2manga composition while Picture 1..N are strictly character sheets,
        # rewrite legacy Nano-Banana "Image 1" source-crop references so MOSS never mistakes Picture 1's standing sheet for the scene pose!
        if use_depth_control and use_edit_refs and all(role != "source" for _, role, _ in moss_refs):
            base_prompt = re.sub(r"\bImage\s*1's\b", "the depth-guided source scene's", base_prompt)
            base_prompt = re.sub(r"\bImage\s*1\b", "the depth-guided source scene", base_prompt)

        # Sanitize MOSS-specific text/magazine-cover AND pink-elephant bubble/watermark triggers so MOSS's strong
        # native text renderer NEVER bakes fake magazine logos, speech bubbles, caption boxes, or watermarks!
        panel_role_l = str(meta.get("panel_role", "")).lower().strip()
        if not is_surgical_edit and mode_tag != "whole_page":
            # Strip positive-prompt "pink elephant" clauses that name speech bubbles, caption boxes, katakana, or watermarks!
            base_prompt = re.sub(
                r"(?i)EXPLICIT\s+SOURCE\s+ARTIFACT\s+ERASURE\s*:[^\n]*(?:\n|$)",
                "",
                base_prompt,
            )
            base_prompt = re.sub(
                r"(?i)TEXT\s*&\s*BUBBLE\s+CLEANUP\s*:[^\n]*(?:\n|$)",
                "",
                base_prompt,
            )
            base_prompt = re.sub(
                r"(?i)CRITICAL\s+POST-PRODUCTION\s+TEXT\s+RULE\s*:[^\n]*(?:\n|$)",
                "",
                base_prompt,
            )
            base_prompt = re.sub(
                r"(?i)Composition\s+Headroom\s*\([^)]*\)\s*:[^\n]*(?:\n|$)",
                "",
                base_prompt,
            )
            base_prompt = re.sub(
                r"(?i)STRICT\s+OUTPUT\s+CLEANLINESS\s*:[^\n]*(?:\n|$)",
                "Clean full-bleed continuous edge-to-edge artwork.",
                base_prompt,
            )
            if panel_role_l == "cover":
                base_prompt = re.sub(
                    r"(?i)\b(manga\s+magazine\s+color\s+lead\s*/?\s*cover\s+illustration|manga\s+chapter\s+cover\s+illustration|cover\s+illustration|manga\s+magazine|poster\s+illustration|key[\s-]*visual\s+illustration)\b",
                    "cinematic anime scene illustration",
                    base_prompt,
                )
                base_prompt = re.sub(
                    r"(?i)\bfor\s+the\s+title\s+logo\b",
                    "of calm empty night sky",
                    base_prompt,
                )
            base_prompt = re.sub(r"(?i)\bmanga\s+page\s+artwork\b", "clean wordless manga illustration artwork", base_prompt)

        # Single-panel structural guard: prevent MOSS-Image SFT from subdividing tall/wide single panels into multi-panel pages
        # and prevent solo CharRef panels from duplicating the reference character!
        char_ref_count = sum(1 for _, role, _ in moss_refs if role == "character")
        num_chars_meta = meta.get("num_characters")
        is_no_human_panel = bool(
            char_ref_count == 0
            and (
                num_chars_meta == 0
                or panel_role_l in ("insert", "scenery")
                or "no humans present in frame" in base_prompt.lower()
            )
        )
        if is_no_human_panel and not is_surgical_edit:
            # Remove action-line buzzwords that trigger MOSS to invent slashing fighters & katakana SFX in empty scenery/establishing shots
            base_prompt = re.sub(r"(?i),?\s*expressive\s+kinetic\s+impact\s+lines", "", base_prompt)
        single_frame_guard = ""
        if mode_tag != "whole_page":
            single_frame_guard = (
                "SINGLE UNDIVIDED FULL-BLEED TEXTLESS FRAME: render strictly ONE continuous borderless artwork filling 100% of the canvas edge-to-edge cleanly without overlays."
            )
            if is_no_human_panel:
                single_frame_guard += (
                    " STRICTLY NO HUMANS & NO INSETS: depict ONLY the described environment/object cleanly as one unified scenic shot."
                )
            elif (use_edit_refs and char_ref_count == 1) or (
                num_chars_meta == 1 and panel_role_l not in ("group", "crowd", "establishing")
            ):
                single_frame_guard += (
                    " SOLO SINGLE CHARACTER ONLY: solo, single main character focus, depict strictly ONE person drawn ONCE in the entire frame — "
                    "never draw a second background figure, full-body echo, or split foreground+background pose."
                )
            elif use_edit_refs and char_ref_count >= 2:
                single_frame_guard += (
                    " EXACT CHARACTER COUNT: depict each reference character STRICTLY ONCE in the scene — "
                    "never duplicate or clone any reference character into background seats or empty areas."
                )
            if use_depth_control and char_ref_count > 0:
                single_frame_guard += " CHARACTER IDENTITY ONLY: use Picture references strictly for face, hair, and outfit identity while following the scene composition and poses from the depth structure."

        if use_edit_refs and not is_surgical_edit:
            base_prompt = bind_moss_json_picture_refs(base_prompt, moss_refs)
        if not is_surgical_edit and mode_tag != "whole_page":
            base_prompt = self._strip_cjk_for_moss_textless_prompt(base_prompt)
        if single_frame_guard and not is_surgical_edit and "SINGLE UNDIVIDED FULL-BLEED TEXTLESS FRAME" not in base_prompt:
            if base_prompt.lstrip().startswith("{"):
                try:
                    parsed_g = json.loads(base_prompt)
                    if isinstance(parsed_g, dict) and isinstance(parsed_g.get("summary"), dict):
                        cur_c = str(parsed_g["summary"].get("caption", "")).strip()
                        parsed_g["summary"]["caption"] = f"{single_frame_guard} {cur_c}".strip()
                        base_prompt = json.dumps(parsed_g, ensure_ascii=False)
                except Exception:
                    base_prompt = f"{single_frame_guard}\n\n{base_prompt}"
            else:
                base_prompt = f"{single_frame_guard}\n\n{base_prompt}"

        neg_text = request.negative_prompt.strip()
        if mode_tag != "whole_page":
            # Prepend anti-bubble & anti-CJK/Japanese text tokens AT THE FRONT of negative prompt so Qwen3.5-9B
            # applies maximum negative CFG suppression against baked speech bubbles, captions, watermarks & glyphs!
            extra_single_neg = (
                "speech bubble, word balloon, dashed speech bubble, thought bubble, caption box, dialogue text, "
                "japanese text, hiragana, katakana, kanji, chinese text, english letters, sfx text, onomatopoeia, "
                "watermark, signature, multi-panel comic page, multiple panels, split screen, vertical panel divider, "
                "horizontal panel border, comic gutter, panel frames, magazine cover text, title logo, typography, credits"
            )
            if "dashed speech bubble" not in neg_text.lower():
                neg_text = f"{extra_single_neg}, {neg_text}".strip(", ")
        if commercial_redraw:
            redraw_neg = (
                "rough amateur sketch, wobbly doodle lines, uneven ink borders, japanese katakana sfx, "
                "faux japanese caption box, corner text box, scanlation credit box, copied source lineart, "
                "pixel-locked tracing, muddy watercolor wash, overexposed whiteout, washed out highlights, "
                "bleached blank background, unfinished anatomy, duplicate character, clone, multiple identical people"
            )
            if "rough amateur sketch" not in neg_text.lower():
                neg_text = f"{redraw_neg}, {neg_text}".strip(", ")
        if use_edit_refs and char_ref_count > 0:
            extra_ref_neg = "multiple views, character turnaround sheet, duplicate clone person, two identical people, background figure echo, double exposure"
            if "turnaround sheet" not in neg_text.lower():
                neg_text = f"{neg_text}, {extra_ref_neg}".strip(", ")
        if num_chars_meta == 1 and panel_role_l not in ("group", "crowd", "establishing"):
            solo_neg = "duplicate character, clone, multiple identical people, twin copy, crowd of identical outfits"
            if "twin copy" not in neg_text.lower():
                neg_text = f"{neg_text}, {solo_neg}".strip(", ")
        if is_no_human_panel:
            extra_nohuman_neg = "1boy, 1girl, human face, anime face, character portrait, picture in picture, inset panel, floating frames, comic collage"
            if "picture in picture" not in neg_text.lower():
                neg_text = f"{neg_text}, {extra_nohuman_neg}".strip(", ")
        prefix = f"mangaflow/{request.panel_id}"

        wf: dict[str, Any] = {}
        # 1) Core MOSS-Image loaders (5B DiT + Qwen3.5-9B clip_type="moss_image" + FLUX.2 VAE)
        wf["1"] = {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": self.cfg.unet_name, "weight_dtype": "default"},
            "_meta": {"title": "MOSS-Image DiT"},
        }
        wf["2"] = {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": self.cfg.clip_name,
                "type": self.cfg.clip_type or "moss_image",
                "device": self.cfg.clip_device,
            },
            "_meta": {"title": "Qwen3.5-9B (moss_image)"},
        }
        wf["3"] = {
            "class_type": "VAELoader",
            "inputs": {"vae_name": self.cfg.vae_name},
            "_meta": {"title": "FLUX.2 VAE"},
        }
        model_ref: list[Any] = ["1", 0]
        clip_ref: list[Any] = ["2", 0]
        vae_ref: list[Any] = ["3", 0]

        # 2) Model-only LoRA chain (protects Qwen3.5-9B CLIP): default/style/character LoRAs + DepthControl / Edit / CharRef LoRA
        loras = list(self._collect_loras(request, available_loras))
        existing_lora_names = {l["name"] for l in loras}
        ctrl_spec = self._resolve_moss_control_lora(request)
        if use_depth_control and depth_ctrl is not None and depth_ctrl[0] not in existing_lora_names:
            loras.append({"name": depth_ctrl[0], "strength": 0.90, "strength_clip": 0.90})
            existing_lora_names.add(depth_ctrl[0])
        elif use_edit_refs and ctrl_spec is not None and ctrl_spec[0] not in existing_lora_names:
            loras.append({"name": ctrl_spec[0], "strength": ctrl_spec[1], "strength_clip": ctrl_spec[1]})
            existing_lora_names.add(ctrl_spec[0])

        if is_surgical_edit:
            e_name = self.cfg.moss_edit_lora.strip()
            if e_name and e_name not in existing_lora_names:
                e_str = float(self.cfg.moss_edit_strength)
                loras.append({"name": e_name, "strength": e_str, "strength_clip": e_str})
                existing_lora_names.add(e_name)
        else:
            has_char_ref_img = any(role == "character" for _, role, _ in moss_refs)
            if (
                use_edit_refs
                and has_char_ref_img
                and self.cfg.moss_charref_lora.strip()
                and self.cfg.moss_charref_lora.strip() not in existing_lora_names
            ):
                c_name = self.cfg.moss_charref_lora.strip()
                # Gently balance CharRef strength when stacking DepthControl with 2+ characters so identity transfers
                # cleanly without spawning extra clones in empty background areas!
                eff_cr_str = (
                    min(0.84, float(self.cfg.moss_charref_strength))
                    if (use_depth_control and char_ref_count >= 2)
                    else float(self.cfg.moss_charref_strength)
                )
                loras.append({"name": c_name, "strength": eff_cr_str, "strength_clip": eff_cr_str})
                existing_lora_names.add(c_name)

        # Resolve injected control/edit/CharRef LoRAs as well as user-configured ones.
        resolved_loras: list[dict[str, Any]] = []
        for lora in loras:
            requested_name = str(lora.get("name", "")).strip()
            resolved_name = resolve_comfyui_lora_name(requested_name, available_loras)
            if resolved_name is None:
                logger.warning("[ComfyUI] LoRA 未安装，已跳过: %s", requested_name)
                continue
            resolved_loras.append({**lora, "name": resolved_name})
        loras = resolved_loras

        next_id = 10
        for lora in loras:
            while str(next_id) in wf or next_id in (15, 17, 28, 30, 31, 32, 33, 34):
                next_id += 1
            nid = str(next_id)
            next_id += 1
            wf[nid] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": model_ref,
                    "lora_name": lora["name"],
                    "strength_model": float(lora["strength"]),
                },
            }
            model_ref = [nid, 0]

        # 3) Flow-matching AuraFlow shift (default 5.0) + Negative Skip-Layer Guidance (default layer 22; skip on Moss-Image-Edit!)
        eff_shift = 5.0 if self.cfg.flow_shift is None else float(self.cfg.flow_shift)
        if nodes_avail is None or "ModelSamplingAuraFlow" in nodes_avail:
            wf["15"] = {
                "class_type": "ModelSamplingAuraFlow",
                "inputs": {"model": model_ref, "shift": eff_shift},
            }
            model_ref = ["15", 0]

        if (
            not is_surgical_edit
            and self.cfg.moss_skip_neg_layer is not None
            and (nodes_avail is None or "SkipLayerGuidanceDiTSimple" in nodes_avail)
        ):
            wf["17"] = {
                "class_type": "SkipLayerGuidanceDiTSimple",
                "inputs": {
                    "model": model_ref,
                    "double_layers": "",
                    "single_layers": str(int(self.cfg.moss_skip_neg_layer)),
                    "start_percent": 0.0,
                    "end_percent": 1.0,
                },
            }
            model_ref = ["17", 0]

        # 4) Positive / Negative conditioning (v0.49+ native TextEncodeMOSSImageEdit OR v0.42–0.48 Ostris-Edit OR CLIPTextEncode)
        if use_edit_refs and edit_backend == "native":
            edit_fmt = "Moss-Image-Edit" if is_surgical_edit else self._resolve_moss_edit_format(loras)
            can_kontext_scale = nodes_avail is None or "FluxKontextImageScale" in nodes_avail
            img_refs_for_encode: dict[str, list[Any]] = {}
            img_node_id = 20
            # Cap multi-ref count to 2 when stacking MOSSImageControl(depth) on 24GB GPUs AND scale character refs
            # to crisp 640px (cuts ref_kv VRAM by 61% while exceeding Qwen3.5-9B's 384px vision cap by 2.7x!)
            max_refs = 2 if use_depth_control else 3
            for idx_r, (up_name, role, _lbl) in enumerate(moss_refs[:max_refs]):
                lid = str(img_node_id); img_node_id += 1
                wf[lid] = {"class_type": "LoadImage", "inputs": {"image": up_name}}
                img_out_ref: list[Any] = [lid, 0]
                if role == "source":
                    sid = str(img_node_id); img_node_id += 1
                    wf[sid] = {
                        "class_type": "ImageScale",
                        "inputs": {
                            "image": [lid, 0],
                            "upscale_method": "lanczos",
                            "width": w,
                            "height": h,
                            "crop": "center",
                        },
                    }
                    img_out_ref = [sid, 0]
                elif use_depth_control and role == "character":
                    sid = str(img_node_id); img_node_id += 1
                    wf[sid] = {
                        "class_type": "ImageScale",
                        "inputs": {
                            "image": [lid, 0],
                            "upscale_method": "lanczos",
                            "width": 640,
                            "height": 640,
                            "crop": "center",
                        },
                    }
                    img_out_ref = [sid, 0]
                elif can_kontext_scale:
                    sid = str(img_node_id); img_node_id += 1
                    wf[sid] = {"class_type": "FluxKontextImageScale", "inputs": {"image": [lid, 0]}}
                    img_out_ref = [sid, 0]
                img_refs_for_encode[f"images.image_{idx_r}"] = img_out_ref

            img_str = float(self.cfg.moss_image_strength)
            if char_ref_count == 1 and float(request.width) / max(1.0, float(request.height)) >= 1.35:
                img_str = min(img_str, 0.86)
            wf["4"] = {
                "class_type": "TextEncodeMOSSImageEdit",
                "inputs": {
                    "clip": clip_ref,
                    "vae": vae_ref,
                    "prompt": base_prompt,
                    "edit_format": edit_fmt,
                    "image_strength": img_str,
                    **img_refs_for_encode,
                },
            }
            # Empirically verified: Moss-Image-Edit (vision=False) requires unconditioned CLIPTextEncode("") negative
            # so CFG doesn't subtract ref_kv out, whereas ai-toolkit (CharRef) passes references to both pos & neg!
            if is_surgical_edit:
                wf["5"] = {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": clip_ref}}
            else:
                wf["5"] = {
                    "class_type": "TextEncodeMOSSImageEdit",
                    "inputs": {
                        "clip": clip_ref,
                        "vae": vae_ref,
                        "prompt": neg_text,
                        "edit_format": edit_fmt,
                        "image_strength": img_str,
                        **img_refs_for_encode,
                    },
                }
        elif use_edit_refs and edit_backend == "ostris_edit":
            wf["28"] = {
                "class_type": "MOSSImageOstrisEditModelPatch",
                "inputs": {"model": model_ref, "kv_cache": bool(self.cfg.moss_kv_cache)},
            }
            model_ref = ["28", 0]
            enc_inputs: dict[str, Any] = {
                "clip": clip_ref,
                "vae": vae_ref,
                "prompt": base_prompt,
            }
            img_node_id = 20
            for idx_r, (up_name, role, _lbl) in enumerate(moss_refs[:3], start=1):
                lid = str(img_node_id); img_node_id += 1
                wf[lid] = {"class_type": "LoadImage", "inputs": {"image": up_name}}
                img_out_ref = [lid, 0]
                if role == "source":
                    sid = str(img_node_id); img_node_id += 1
                    wf[sid] = {
                        "class_type": "ImageScale",
                        "inputs": {
                            "image": [lid, 0],
                            "upscale_method": "lanczos",
                            "width": w,
                            "height": h,
                            "crop": "center",
                        },
                    }
                    img_out_ref = [sid, 0]
                enc_inputs[f"image{idx_r}"] = img_out_ref
            wf["4"] = {"class_type": "TextEncodeMOSSImageOstrisEdit", "inputs": enc_inputs}
            wf["5"] = {"class_type": "CLIPTextEncode", "inputs": {"text": neg_text, "clip": clip_ref}}
        else:
            wf["4"] = {"class_type": "CLIPTextEncode", "inputs": {"text": base_prompt, "clip": clip_ref}}
            wf["5"] = {"class_type": "CLIPTextEncode", "inputs": {"text": neg_text, "clip": clip_ref}}

        pos_ref: list[Any] = ["4", 0]
        neg_ref: list[Any] = ["5", 0]

        # 4b) Native MOSSImageControl(depth_map) for comic2manga (locks source depth/composition while stacking with CharRef!)
        if use_depth_control and depth_ctrl is not None and uploaded_source_name:
            _dlora, d_str, d_end = depth_ctrl
            wf["30"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_source_name}}
            wf["31"] = {
                "class_type": "ImageScale",
                "inputs": {
                    "image": ["30", 0],
                    "upscale_method": "lanczos",
                    "width": w,
                    "height": h,
                    "crop": "center",
                },
            }
            wf["32"] = {
                "class_type": "DepthAnythingV2Preprocessor",
                "inputs": {
                    "image": ["31", 0],
                    "ckpt_name": "depth_anything_v2_vitl.pth",
                    "resolution": max(w, h),
                },
            }
            wf["33"] = {
                "class_type": "ImageScale",
                "inputs": {
                    "image": ["32", 0],
                    "upscale_method": "lanczos",
                    "width": w,
                    "height": h,
                    "crop": "center",
                },
            }
            wf["34"] = {
                "class_type": "MOSSImageControl",
                "inputs": {
                    "positive": pos_ref,
                    "negative": neg_ref,
                    "vae": vae_ref,
                    "depth_map": ["33", 0],
                    "strength": float(d_str),
                    "start_percent": 0.0,
                    "end_percent": float(d_end),
                },
            }
            pos_ref = ["34", 0]
            neg_ref = ["34", 1]

        # 5) FLUX.2 Latent (or fallback VAEEncode I2I when redrawing without DepthControl / reference-edit)
        if not use_depth_control and not use_edit_refs and uploaded_source_name:
            wf["20"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_source_name}}
            wf["21"] = {
                "class_type": "ImageScale",
                "inputs": {
                    "image": ["20", 0],
                    "upscale_method": "lanczos",
                    "width": w,
                    "height": h,
                    "crop": "center",
                },
            }
            wf["6"] = self._make_vae_encode(["21", 0], vae_ref)
            denoise = max(0.2, min(1.0, float(request.denoise)))
        else:
            wf["6"] = {
                "class_type": "EmptyFlux2LatentImage",
                "inputs": {"width": w, "height": h, "batch_size": 1},
            }
            denoise = 1.0

        # 6) KSampler + VAEDecode + optional Upscaler + SaveImage
        wf["7"] = {
            "class_type": "KSampler",
            "inputs": {
                "model": model_ref,
                "positive": pos_ref,
                "negative": neg_ref,
                "latent_image": ["6", 0],
                "seed": resolved_seed,
                "steps": self.cfg.steps,
                "cfg": self.cfg.cfg,
                "sampler_name": self.cfg.sampler_name,
                "scheduler": self.cfg.scheduler,
                "denoise": denoise,
            },
        }
        wf["8"] = self._make_vae_decode(["7", 0], vae_ref)
        final_img_ref: list[Any] = ["8", 0]

        if (
            self.cfg.upscale_model
            and self.cfg.upscale_target_scale > 1.01
            and (nodes_avail is None or ("UpscaleModelLoader" in nodes_avail and "ImageUpscaleWithModel" in nodes_avail))
        ):
            wf["40"] = {"class_type": "UpscaleModelLoader", "inputs": {"model_name": self.cfg.upscale_model}}
            wf["41"] = {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["40", 0], "image": final_img_ref}}
            wf["42"] = {
                "class_type": "ImageScale",
                "inputs": {
                    "image": ["41", 0],
                    "upscale_method": "lanczos",
                    "width": _align16(int(round(w * self.cfg.upscale_target_scale))),
                    "height": _align16(int(round(h * self.cfg.upscale_target_scale))),
                    "crop": "disabled",
                },
            }
            final_img_ref = ["42", 0]

        wf["9"] = {"class_type": "SaveImage", "inputs": {"images": final_img_ref, "filename_prefix": prefix}}
        return wf

    def build_workflow(
        self,
        request: ImageGenRequest,
        *,
        uploaded_source_name: str | None = None,
        uploaded_control_name: str | None = None,
        resolved_seed: int | None = None,
        available_nodes: set[str] | None = None,
        available_loras: list[str] | tuple[str, ...] | set[str] | None = None,
        visual_ref_inputs: dict[str, Any] | None = None,
        uploaded_ref_adapter_name: str | None = None,
        uploaded_moss_refs: list[tuple[str, str, str]] | None = None,
    ) -> dict[str, Any]:
        """Construct ComfyUI API prompt graph for Anima/MOSS-Image/SDXL/Flux T2I, I2I, Redraw, or Custom Templates."""
        prompt_text = (
            (str((request.metadata or {}).get("moss_json_prompt", "")).strip() or request.prompt_natural.strip() or request.prompt_danbooru.strip())
            if self.cfg.architecture == "moss_image"
            else (request.prompt_danbooru.strip() or request.prompt_natural.strip())
        )
        neg_text = request.negative_prompt.strip()
        w, h = pick_sdxl_bucket(request.width, request.height)
        seed = (
            int(resolved_seed)
            if resolved_seed is not None
            else (request.seed if request.seed > 0 else int(time.time() * 1000) % (2**31 - 1))
        )
        loras = self._collect_loras(request, available_loras)
        prefix = f"mangaflow/{request.panel_id}"

        # Custom workflow template substitution mode (supports edit / whole_page / i2i / t2i + {{var:default}} syntax!)
        mode_tag = str(request.metadata.get("workflow_mode", ""))
        custom_path = ""
        if mode_tag == "edit" and self.cfg.custom_workflow_edit:
            custom_path = self.cfg.custom_workflow_edit
        elif mode_tag == "whole_page" and self.cfg.custom_workflow_whole_page:
            custom_path = self.cfg.custom_workflow_whole_page
        elif uploaded_source_name and self.cfg.custom_workflow_i2i:
            custom_path = self.cfg.custom_workflow_i2i
        elif self.cfg.custom_workflow_t2i:
            custom_path = self.cfg.custom_workflow_t2i

        if custom_path and Path(custom_path).is_file():
            moss_ctrl = self._resolve_moss_control_lora(request)
            return self._populate_custom_workflow(
                json.loads(Path(custom_path).read_text(encoding="utf-8")),
                prompt=prompt_text,
                negative=neg_text,
                width=_align16(w) if self.cfg.architecture == "moss_image" else w,
                height=_align16(h) if self.cfg.architecture == "moss_image" else h,
                steps=self.cfg.steps,
                cfg=self.cfg.cfg,
                sampler_name=self.cfg.sampler_name,
                scheduler=self.cfg.scheduler,
                seed=seed,
                denoise=request.denoise if uploaded_source_name else 1.0,
                image=uploaded_source_name or (uploaded_moss_refs[0][0] if uploaded_moss_refs else ""),
                layout_image=uploaded_control_name or uploaded_source_name or "",
                prefix=prefix,
                unet_name=self.cfg.unet_name,
                clip_name=self.cfg.clip_name,
                vae_name=self.cfg.vae_name,
                lllite_model=self.cfg.anima_lllite_model,
                lllite_strength=self.cfg.anima_lllite_strength,
                charref_lora=self.cfg.moss_charref_lora,
                charref_strength=self.cfg.moss_charref_strength,
                control_lora=moss_ctrl[0] if moss_ctrl else "",
                control_strength=moss_ctrl[1] if moss_ctrl else self.cfg.moss_control_strength,
            )

        if self.cfg.architecture == "moss_image":
            return self._build_moss_workflow(
                request,
                uploaded_source_name=uploaded_source_name,
                uploaded_moss_refs=uploaded_moss_refs,
                resolved_seed=seed,
                available_nodes=available_nodes,
                available_loras=available_loras,
            )

        wf: dict[str, Any] = {}
        nodes_avail = available_nodes

        # 1) Model / CLIP / VAE loaders
        if self.cfg.architecture == "sdxl" and self.cfg.checkpoint_name:
            wf["1"] = {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": self.cfg.checkpoint_name}}
            model_ref: list[Any] = ["1", 0]
            clip_ref: list[Any] = ["1", 1]
            vae_ref: list[Any] = ["1", 2]
        else:
            use_booster = (
                self.cfg.architecture == "anima"
                and self.cfg.use_anima_booster
                and (nodes_avail is None or "AnimaBoosterLoader" in nodes_avail)
            )
            if use_booster:
                wf["1"] = {
                    "class_type": "AnimaBoosterLoader",
                    "inputs": {
                        "model_name": self.cfg.unet_name,
                        "sage_attention": self.cfg.booster_sage_attention,
                        "torch_compile": bool(self.cfg.booster_torch_compile),
                    },
                    "_meta": {"title": "Anima Booster Loader"},
                }
            else:
                wf["1"] = {
                    "class_type": "UNETLoader",
                    "inputs": {"unet_name": self.cfg.unet_name, "weight_dtype": "default"},
                    "_meta": {"title": "Anima UNET" if self.cfg.architecture == "anima" else "UNETLoader"},
                }
            wf["2"] = {
                "class_type": "CLIPLoader",
                "inputs": {"clip_name": self.cfg.clip_name, "type": self.cfg.clip_type, "device": self.cfg.clip_device},
            }
            wf["3"] = {"class_type": "VAELoader", "inputs": {"vae_name": self.cfg.vae_name}}
            model_ref = ["1", 0]
            clip_ref = ["2", 0]
            vae_ref = ["3", 0]

        # Optional ModelSamplingAuraFlow shift
        if self.cfg.flow_shift is not None and (nodes_avail is None or "ModelSamplingAuraFlow" in nodes_avail):
            wf["15"] = {
                "class_type": "ModelSamplingAuraFlow",
                "inputs": {"model": model_ref, "shift": float(self.cfg.flow_shift)},
            }
            model_ref = ["15", 0]

        # Optional AnimaTeaCache acceleration
        if (
            self.cfg.architecture == "anima"
            and self.cfg.teacache_threshold > 0
            and (nodes_avail is None or "AnimaTeaCache" in nodes_avail)
        ):
            wf["16"] = {
                "class_type": "AnimaTeaCache",
                "inputs": {
                    "model": model_ref,
                    "threshold": float(self.cfg.teacache_threshold),
                    "teacache_version": "v2 (Standard Precise)",
                    "adaptive_mode": True,
                    "early_steps_factor": 0.4,
                    "late_steps_factor": 1.8,
                    "start_percent": 0.15,
                    "end_percent": 1.0,
                    "cache_device": "cuda",
                },
            }
            model_ref = ["16", 0]

        # 2) Pre-analyze regional conditioning & Regional Hook LoRAs BEFORE building the global LoRA chain
        #    so character LoRAs bound spatially via CreateHookLoraModelOnly are NEVER loaded globally (zero bleed!)
        meta = request.metadata or {}
        regional_spec = (
            meta.get("regional_prompts")
            if self.cfg.enable_regional_conditioning and isinstance(meta.get("regional_prompts"), dict)
            else None
        )
        regions_list = (regional_spec.get("regions") or []) if regional_spec else []
        area_node_cls = (
            "ConditioningSetAreaPercentageVideo"
            if self.cfg.architecture == "anima"
            else "ConditioningSetAreaPercentage"
        )
        can_use_regions = bool(
            len(regions_list) >= 2
            and (nodes_avail is None or (area_node_cls in nodes_avail and "ConditioningCombine" in nodes_avail))
        )
        can_use_hook_loras = bool(
            self.cfg.architecture == "anima"
            and (nodes_avail is None or ("CreateHookLoraModelOnly" in nodes_avail and "ConditioningSetProperties" in nodes_avail))
        )
        raw_spatial_hooks = meta.get("regional_lora_hooks")
        spatial_hooks_list: list[dict[str, Any]] = (
            [h for h in raw_spatial_hooks if isinstance(h, dict) and h.get("lora_name")]
            if isinstance(raw_spatial_hooks, list)
            else []
        )
        use_spatial_lora_hooks = bool(
            not can_use_regions
            and spatial_hooks_list
            and can_use_hook_loras
            and (nodes_avail is None or ("ConditioningSetAreaPercentageVideo" in nodes_avail and "ConditioningCombine" in nodes_avail))
        )
        hooked_lora_names: set[str] = set()
        if can_use_regions and can_use_hook_loras:
            for reg in regions_list:
                ln = str(reg.get("lora_name", "")).strip()
                if ln:
                    hooked_lora_names.add(ln)
        elif use_spatial_lora_hooks:
            for hk in spatial_hooks_list:
                ln = str(hk.get("lora_name", "")).strip()
                if ln:
                    hooked_lora_names.add(ln)

        # Global LoRA chain (excludes regionally hooked character LoRAs; gently damps stacked global char LoRAs
        # AND damps character LoRAs on VAE I2I redraws like 3d_to_2d where source pixels already lock pose/framing!)
        global_loras = [l for l in loras if l["name"] not in hooked_lora_names]
        default_lora_names = {str(d.get("name", "")).strip() for d in self.cfg.default_loras}
        req_global_char_loras = [l for l in global_loras if l["name"] not in default_lora_names]
        multi_char_damp = 0.78 if len(req_global_char_loras) >= 2 else 1.0
        is_vae_i2i_redraw = bool(
            uploaded_source_name
            and self._resolve_lllite_spec(request, available_nodes=nodes_avail) is None
            and mode_tag != "edit"
        )
        i2i_char_damp = 0.65 if is_vae_i2i_redraw else 1.0

        next_id = 10
        for lora in global_loras:
            while str(next_id) in wf or next_id in (15, 16, 18, 19):
                next_id += 1
            nid = str(next_id)
            next_id += 1
            eff_str = (
                round(lora["strength"] * multi_char_damp * i2i_char_damp, 3)
                if lora["name"] not in default_lora_names
                else lora["strength"]
            )
            if self.cfg.architecture == "anima":
                wf[nid] = {
                    "class_type": "LoraLoaderModelOnly",
                    "inputs": {
                        "model": model_ref,
                        "lora_name": lora["name"],
                        "strength_model": eff_str,
                    },
                }
                model_ref = [nid, 0]
            else:
                wf[nid] = {
                    "class_type": "LoraLoader",
                    "inputs": {
                        "model": model_ref,
                        "clip": clip_ref,
                        "lora_name": lora["name"],
                        "strength_model": eff_str,
                        "strength_clip": lora["strength_clip"],
                    },
                }
                model_ref = [nid, 0]
                clip_ref = [nid, 1]

        # Optional ArcAnima/ComfyUI-Anima-Ref-Adapter (Offset-RoPE zero-shot reference frame injection!)
        if (
            uploaded_ref_adapter_name
            and self.cfg.architecture == "anima"
            and self.cfg.anima_ref_adapter_model.strip()
            and (nodes_avail is None or "AnimaRefAdapter" in nodes_avail)
        ):
            wf["26"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_ref_adapter_name}}
            wf["27"] = {
                "class_type": "AnimaRefAdapter",
                "inputs": {
                    "model": model_ref,
                    "vae": vae_ref,
                    "image": ["26", 0],
                    "adapter": self.cfg.anima_ref_adapter_model.strip(),
                    "ref_guidance": float(self.cfg.anima_ref_guidance),
                    "ref_guidance_type": self.cfg.anima_ref_guidance_type,
                    "ref_megapixels": float(self.cfg.anima_ref_megapixels),
                    "ref_start": float(self.cfg.anima_ref_start),
                    "ref_end": float(self.cfg.anima_ref_end),
                },
            }
            model_ref = ["27", 0]

        # 3) Positive / Negative conditioning (Anima-Artist-Mixer / Regional Hook LoRAs / Dual Top-Strip Visual Reference!)
        use_visual_ref = bool(
            visual_ref_inputs
            and not uploaded_ref_adapter_name
            and self.cfg.architecture == "anima"
            and (nodes_avail is None or ("ConditioningSetAreaPercentageVideo" in nodes_avail and "ConditioningCombine" in nodes_avail))
        )

        artist_chain = self._resolve_artist_mixer_chain(request)
        mixer_node = (
            "AnimaArtistAdapterMixer"
            if self.cfg.artist_mixer_mode == "adapter"
            else "AnimaArtistCrossAttn"
        )
        can_use_mixer = bool(
            artist_chain
            and not can_use_regions
            and not use_visual_ref
            and not use_spatial_lora_hooks
            and (
                nodes_avail is None
                or ("AnimaArtistPack" in nodes_avail and mixer_node in nodes_avail)
            )
        )
        if can_use_mixer:
            wf["18"] = {
                "class_type": "AnimaArtistPack",
                "inputs": {
                    "clip": clip_ref,
                    "artist_chain": artist_chain,
                    "base_prompt": prompt_text,
                },
            }
            if mixer_node == "AnimaArtistAdapterMixer":
                wf["19"] = {
                    "class_type": "AnimaArtistAdapterMixer",
                    "inputs": {
                        "model": model_ref,
                        "artist_pack": ["18", 0],
                        "strength": float(self.cfg.artist_mixer_strength),
                        "normalize_weights": True,
                        "alignment_mode": "base_anchored",
                        "enabled": True,
                        "apply_to_uncond": False,
                        "uncond_strength": 0.0,
                    },
                }
            else:
                wf["19"] = {
                    "class_type": "AnimaArtistCrossAttn",
                    "inputs": {
                        "model": model_ref,
                        "artist_pack": ["18", 0],
                        "combine_mode": "output_avg",
                        "fusion_mode": "interpolate",
                        "strength": float(self.cfg.artist_mixer_strength),
                        "enabled": True,
                        "apply_to_uncond": False,
                        "uncond_strength": 0.0,
                    },
                }
            model_ref = ["19", 0]
            pos_ref: list[Any] = ["19", 1]
        else:
            base_pos_text = (
                str(regional_spec.get("global_prompt", "")).strip() or prompt_text
                if can_use_regions and regional_spec
                else prompt_text
            )
            if use_visual_ref and visual_ref_inputs:
                ref_desc = str(visual_ref_inputs.get("ref_desc", "")).strip()
                base_pos_text = f"masterpiece, best quality, newest, highres, consistent character ({ref_desc}), no text, no speech bubbles" if ref_desc else base_pos_text
            wf["4"] = {"class_type": "CLIPTextEncode", "inputs": {"text": base_pos_text, "clip": clip_ref}}
            pos_ref = ["4", 0]

            next_reg_id = 50

            def _attach_region_hook(area_node_ref: list[Any], reg_dict: dict[str, Any], *, boost: float = 1.12) -> list[Any]:
                nonlocal next_reg_id
                rlora = str(reg_dict.get("lora_name", "")).strip()
                if not (can_use_hook_loras and rlora):
                    return area_node_ref
                rstr = min(1.05, round(float(reg_dict.get("lora_strength", 0.85)) * boost, 3))
                hk_id = str(next_reg_id); next_reg_id += 1
                prop_id = str(next_reg_id); next_reg_id += 1
                wf[hk_id] = {
                    "class_type": "CreateHookLoraModelOnly",
                    "inputs": {"lora_name": rlora, "strength_model": rstr},
                }
                wf[prop_id] = {
                    "class_type": "ConditioningSetProperties",
                    "inputs": {
                        "cond_NEW": area_node_ref,
                        "strength": 1.0,
                        "set_cond_area": "default",
                        "hooks": [hk_id, 0],
                    },
                }
                return [prop_id, 0]

            if use_visual_ref and visual_ref_inputs:
                total_h_vr = float(visual_ref_inputs["total_h"])
                ref_h_vr = float(visual_ref_inputs["ref_h"])
                ref_frac = round(ref_h_vr / max(1.0, total_h_vr), 4)
                tgt_frac = round(max(0.05, 1.0 - ref_frac), 4)
                dual_descs = visual_ref_inputs.get("dual_descs")

                # Top reference strip conditioning (`y = 0 .. ref_frac`), single OR dual left/right!
                if isinstance(dual_descs, list) and len(dual_descs) == 2:
                    for slot_x, slot_desc in ((0.0, dual_descs[0]), (0.5, dual_descs[1])):
                        enc_ref_id = str(next_reg_id); next_reg_id += 1
                        area_ref_id = str(next_reg_id); next_reg_id += 1
                        comb_ref_id = str(next_reg_id); next_reg_id += 1
                        wf[enc_ref_id] = {"class_type": "CLIPTextEncode", "inputs": {"text": f"character reference portrait: {slot_desc}", "clip": clip_ref}}
                        wf[area_ref_id] = {
                            "class_type": "ConditioningSetAreaPercentageVideo",
                            "inputs": {"conditioning": [enc_ref_id, 0], "width": 0.5, "height": ref_frac, "temporal": 1.0, "x": slot_x, "y": 0.0, "z": 0.0, "strength": 1.0},
                        }
                        wf[comb_ref_id] = {"class_type": "ConditioningCombine", "inputs": {"conditioning_1": pos_ref, "conditioning_2": [area_ref_id, 0]}}
                        pos_ref = [comb_ref_id, 0]
                else:
                    ref_desc = str(visual_ref_inputs.get("ref_desc", "")).strip() or "character reference"
                    enc_ref_id = str(next_reg_id); next_reg_id += 1
                    area_ref_id = str(next_reg_id); next_reg_id += 1
                    comb_ref_id = str(next_reg_id); next_reg_id += 1
                    wf[enc_ref_id] = {"class_type": "CLIPTextEncode", "inputs": {"text": f"character reference portrait: {ref_desc}", "clip": clip_ref}}
                    wf[area_ref_id] = {
                        "class_type": "ConditioningSetAreaPercentageVideo",
                        "inputs": {"conditioning": [enc_ref_id, 0], "width": 1.0, "height": ref_frac, "temporal": 1.0, "x": 0.0, "y": 0.0, "z": 0.0, "strength": 1.0},
                    }
                    wf[comb_ref_id] = {"class_type": "ConditioningCombine", "inputs": {"conditioning_1": pos_ref, "conditioning_2": [area_ref_id, 0]}}
                    pos_ref = [comb_ref_id, 0]

                # Bottom target panel conditioning (`y = ref_frac .. 1.0`, optionally subdivided into character regions + Hook LoRAs!)
                if can_use_regions:
                    for reg in regions_list:
                        r_enc = str(next_reg_id); next_reg_id += 1
                        r_area = str(next_reg_id); next_reg_id += 1
                        wf[r_enc] = {"class_type": "CLIPTextEncode", "inputs": {"text": str(reg.get("prompt", "")), "clip": clip_ref}}
                        has_rlora = bool(can_use_hook_loras and str(reg.get("lora_name", "")).strip())
                        wf[r_area] = {
                            "class_type": "ConditioningSetAreaPercentageVideo",
                            "inputs": {
                                "conditioning": [r_enc, 0],
                                "width": float(reg.get("width", 0.54)),
                                "height": tgt_frac,
                                "temporal": 1.0,
                                "x": float(reg.get("x", 0.0)),
                                "y": ref_frac,
                                "z": 0.0,
                                "strength": max(1.40 if has_rlora else 1.28, float(self.cfg.regional_strength)),
                            },
                        }
                        cond_out = _attach_region_hook([r_area, 0], reg, boost=1.12)
                        r_comb = str(next_reg_id); next_reg_id += 1
                        wf[r_comb] = {"class_type": "ConditioningCombine", "inputs": {"conditioning_1": pos_ref, "conditioning_2": cond_out}}
                        pos_ref = [r_comb, 0]
                else:
                    enc_tgt_id = str(next_reg_id); next_reg_id += 1
                    area_tgt_id = str(next_reg_id); next_reg_id += 1
                    comb_tgt_id = str(next_reg_id); next_reg_id += 1
                    wf[enc_tgt_id] = {"class_type": "CLIPTextEncode", "inputs": {"text": prompt_text, "clip": clip_ref}}
                    wf[area_tgt_id] = {
                        "class_type": "ConditioningSetAreaPercentageVideo",
                        "inputs": {"conditioning": [enc_tgt_id, 0], "width": 1.0, "height": tgt_frac, "temporal": 1.0, "x": 0.0, "y": ref_frac, "z": 0.0, "strength": 1.35},
                    }
                    wf[comb_tgt_id] = {"class_type": "ConditioningCombine", "inputs": {"conditioning_1": pos_ref, "conditioning_2": [area_tgt_id, 0]}}
                    pos_ref = [comb_tgt_id, 0]
            elif can_use_regions:
                # Full-canvas multi-character regional isolation + per-character Regional Hook LoRAs!
                reg_strength = float(self.cfg.regional_strength)
                for reg in regions_list:
                    r_enc = str(next_reg_id); next_reg_id += 1
                    r_area = str(next_reg_id); next_reg_id += 1
                    wf[r_enc] = {"class_type": "CLIPTextEncode", "inputs": {"text": str(reg.get("prompt", "")), "clip": clip_ref}}
                    has_rlora = bool(can_use_hook_loras and str(reg.get("lora_name", "")).strip())
                    eff_reg_str = max(1.38, reg_strength) if has_rlora else reg_strength
                    if area_node_cls == "ConditioningSetAreaPercentageVideo":
                        wf[r_area] = {
                            "class_type": "ConditioningSetAreaPercentageVideo",
                            "inputs": {
                                "conditioning": [r_enc, 0],
                                "width": float(reg.get("width", 0.54)),
                                "height": float(reg.get("height", 1.0)),
                                "temporal": 1.0,
                                "x": float(reg.get("x", 0.0)),
                                "y": float(reg.get("y", 0.0)),
                                "z": 0.0,
                                "strength": eff_reg_str,
                            },
                        }
                    else:
                        wf[r_area] = {
                            "class_type": "ConditioningSetAreaPercentage",
                            "inputs": {
                                "conditioning": [r_enc, 0],
                                "width": float(reg.get("width", 0.54)),
                                "height": float(reg.get("height", 1.0)),
                                "x": float(reg.get("x", 0.0)),
                                "y": float(reg.get("y", 0.0)),
                                "strength": eff_reg_str,
                            },
                        }
                    cond_out = _attach_region_hook([r_area, 0], reg, boost=1.12)
                    r_comb = str(next_reg_id); next_reg_id += 1
                    wf[r_comb] = {"class_type": "ConditioningCombine", "inputs": {"conditioning_1": pos_ref, "conditioning_2": cond_out}}
                    pos_ref = [r_comb, 0]
            elif use_spatial_lora_hooks:
                # Lightweight spatial Character LoRA Hooks (for 2-char 3d_to_2d / over-the-shoulder panels!)
                hk_boost = 0.72 if is_vae_i2i_redraw else 1.05
                for hk in spatial_hooks_list:
                    r_enc = str(next_reg_id); next_reg_id += 1
                    r_area = str(next_reg_id); next_reg_id += 1
                    wf[r_enc] = {"class_type": "CLIPTextEncode", "inputs": {"text": str(hk.get("prompt", "")), "clip": clip_ref}}
                    wf[r_area] = {
                        "class_type": "ConditioningSetAreaPercentageVideo",
                        "inputs": {
                            "conditioning": [r_enc, 0],
                            "width": float(hk.get("width", 0.54)),
                            "height": float(hk.get("height", 1.0)),
                            "temporal": 1.0,
                            "x": float(hk.get("x", 0.0)),
                            "y": float(hk.get("y", 0.0)),
                            "z": 0.0,
                            "strength": 0.85 if is_vae_i2i_redraw else 1.05,
                        },
                    }
                    cond_out = _attach_region_hook([r_area, 0], hk, boost=hk_boost)
                    r_comb = str(next_reg_id); next_reg_id += 1
                    wf[r_comb] = {"class_type": "ConditioningCombine", "inputs": {"conditioning_1": pos_ref, "conditioning_2": cond_out}}
                    pos_ref = [r_comb, 0]

        eff_neg_text = (
            f"{neg_text}, split screen, multiple panels, panel grid, vertical divider"
            if use_visual_ref and "split screen" not in neg_text.lower()
            else neg_text
        )
        wf["5"] = {"class_type": "CLIPTextEncode", "inputs": {"text": eff_neg_text, "clip": clip_ref}}
        neg_ref: list[Any] = ["5", 0]

        # 4) Latent & Source Image / Anima LLLite / Top-Strip Visual Reference / Legacy ControlNet routing
        lllite_spec = (
            self._resolve_lllite_spec(request, available_nodes=nodes_avail)
            if (uploaded_source_name or uploaded_control_name or (use_visual_ref and visual_ref_inputs and visual_ref_inputs.get("ctrl_name")))
            else None
        )

        source_loaded_ref: list[Any] | None = None
        if use_visual_ref and visual_ref_inputs:
            # Top-Strip pixel-locked reference canvas (`mask=0` on top strip, `mask=1` on bottom target panel)
            wf["20"] = {"class_type": "LoadImage", "inputs": {"image": visual_ref_inputs["canvas_name"]}}
            wf["22"] = {"class_type": "LoadImage", "inputs": {"image": visual_ref_inputs["mask_name"]}}
            wf["23"] = {"class_type": "ImageToMask", "inputs": {"image": ["22", 0], "channel": "red"}}
            if visual_ref_inputs.get("ctrl_name"):
                wf["21"] = {"class_type": "LoadImage", "inputs": {"image": visual_ref_inputs["ctrl_name"]}}
                source_loaded_ref = ["21", 0]
        elif uploaded_source_name:
            wf["20"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_source_name}}
            wf["21"] = {
                "class_type": "ImageScale",
                "inputs": {
                    "image": ["20", 0],
                    "upscale_method": "lanczos",
                    "width": w,
                    "height": h,
                    "crop": "center",
                },
            }
            source_loaded_ref = ["21", 0]

        if lllite_spec is not None:
            ll_mode, ll_str, ll_start, ll_end, ll_prep = lllite_spec
            # When combining Visual Reference + remaster/recompose LLLite, relax LLLite slightly so rough sketch SFX scribbles don't hallucinate artifacts!
            if use_visual_ref and str(meta.get("redraw_mode", "")).lower() == "remaster" and str(meta.get("redraw_layout_mode", "")).lower() == "recompose":
                ll_str = min(ll_str, 0.50)
                ll_end = min(ll_end, 0.56)
            ctrl_img_ref = source_loaded_ref
            if ctrl_img_ref is None and uploaded_control_name:
                wf["20"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_control_name}}
                wf["21"] = {
                    "class_type": "ImageScale",
                    "inputs": {
                        "image": ["20", 0],
                        "upscale_method": "lanczos",
                        "width": w,
                        "height": h,
                        "crop": "center",
                    },
                }
                ctrl_img_ref = ["21", 0]

            if ll_prep != "none" and ll_prep in _PREPROCESSOR_NODES and ctrl_img_ref is not None:
                prep_cls, prep_extra = _PREPROCESSOR_NODES[ll_prep]
                if nodes_avail is None or prep_cls in nodes_avail:
                    wf["25"] = {
                        "class_type": prep_cls,
                        "inputs": {"image": ctrl_img_ref, "resolution": max(w, h), **prep_extra},
                    }
                    ctrl_img_ref = ["25", 0]

            # Prefer `AnimaLLLiteApply_sdscripts` (wrapper-preserving) unless user explicitly selects `core`
            use_core_lllite = (
                self.cfg.anima_lllite_node == "core"
                or (
                    self.cfg.anima_lllite_node == "auto"
                    and nodes_avail is not None
                    and "AnimaLLLiteApply_sdscripts" not in nodes_avail
                    and "AnimaLLLiteApply" in nodes_avail
                    and "ModelPatchLoader" in nodes_avail
                )
            )
            if use_core_lllite:
                wf["29"] = {
                    "class_type": "ModelPatchLoader",
                    "inputs": {"name": self.cfg.anima_lllite_model},
                }
                wf["30"] = {
                    "class_type": "AnimaLLLiteApply",
                    "inputs": {
                        "model": model_ref,
                        "model_patch": ["29", 0],
                        "image": ctrl_img_ref,
                        "strength": ll_str,
                        "start_percent": ll_start,
                        "end_percent": ll_end,
                    },
                }
            else:
                wf["30"] = {
                    "class_type": "AnimaLLLiteApply_sdscripts",
                    "inputs": {
                        "model": model_ref,
                        "lllite_name": self.cfg.anima_lllite_model,
                        "image": ctrl_img_ref,
                        "strength": ll_str,
                        "start_percent": ll_start,
                        "end_percent": ll_end,
                        "preserve_wrapper": True,
                    },
                }
            model_ref = ["30", 0]

            if use_visual_ref:
                wf["24"] = self._make_vae_encode(["20", 0], vae_ref)
                wf["6"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["24", 0], "mask": ["23", 0]}}
                denoise = 1.0
            elif ll_mode == "lllite_i2i" and source_loaded_ref is not None:
                wf["6"] = self._make_vae_encode(source_loaded_ref, vae_ref)
                denoise = max(0.2, min(1.0, float(request.denoise)))
            else:
                wf["6"] = {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}}
                denoise = 1.0
        elif use_visual_ref:
            wf["24"] = self._make_vae_encode(["20", 0], vae_ref)
            wf["6"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["24", 0], "mask": ["23", 0]}}
            denoise = 1.0
        elif source_loaded_ref is not None:
            wf["6"] = self._make_vae_encode(source_loaded_ref, vae_ref)
            # In 3D-to-2D Anima redraws, keep ~0.70 denoise so 3D speech bubbles & PBR shine dissolve while hair silhouettes hold steady
            redraw_mode = str((request.metadata or {}).get("redraw_mode", "")).lower().strip()
            raw_denoise = float(request.denoise)
            if self.cfg.architecture == "anima" and redraw_mode == "3d_to_2d" and mode_tag != "edit":
                raw_denoise = max(0.72, raw_denoise)
            denoise = max(0.2, min(1.0, raw_denoise))
        else:
            wf["6"] = {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}}
            denoise = 1.0

        # 5) Legacy SDXL/Flux ControlNet (kept 100% compatible when `controlnet_lineart_model` is explicitly set!)
        ctrl_img_name = uploaded_control_name or uploaded_source_name
        if lllite_spec is None and ctrl_img_name and self.cfg.controlnet_lineart_model:
            wf["30"] = {
                "class_type": "ControlNetLoader",
                "inputs": {"control_net_name": self.cfg.controlnet_lineart_model},
            }
            ctrl_img_ref = ["21", 0] if uploaded_source_name else ["31", 0]
            if not uploaded_source_name:
                wf["31"] = {"class_type": "LoadImage", "inputs": {"image": ctrl_img_name}}
            wf["32"] = {
                "class_type": "ControlNetApplyAdvanced",
                "inputs": {
                    "positive": pos_ref,
                    "negative": neg_ref,
                    "control_net": ["30", 0],
                    "image": ctrl_img_ref,
                    "strength": self.cfg.controlnet_strength,
                    "start_percent": 0.0,
                    "end_percent": 0.85,
                },
            }
            pos_ref = ["32", 0]
            neg_ref = ["32", 1]

        # 6) KSampler + VAEDecode (or VAEDecodeTiled) + optional Anime Upscaler + SaveImage
        wf["7"] = {
            "class_type": "KSampler",
            "inputs": {
                "model": model_ref,
                "positive": pos_ref,
                "negative": neg_ref,
                "latent_image": ["6", 0],
                "seed": seed,
                "steps": self.cfg.steps,
                "cfg": self.cfg.cfg,
                "sampler_name": self.cfg.sampler_name,
                "scheduler": self.cfg.scheduler,
                "denoise": denoise,
            },
        }
        wf["8"] = self._make_vae_decode(["7", 0], vae_ref)
        final_img_ref: list[Any] = ["8", 0]

        if (
            self.cfg.upscale_model
            and self.cfg.upscale_target_scale > 1.01
            and (nodes_avail is None or ("UpscaleModelLoader" in nodes_avail and "ImageUpscaleWithModel" in nodes_avail))
        ):
            wf["40"] = {"class_type": "UpscaleModelLoader", "inputs": {"model_name": self.cfg.upscale_model}}
            wf["41"] = {
                "class_type": "ImageUpscaleWithModel",
                "inputs": {"upscale_model": ["40", 0], "image": final_img_ref},
            }
            target_w = int(round(w * self.cfg.upscale_target_scale))
            target_h = int(round(h * self.cfg.upscale_target_scale))
            wf["42"] = {
                "class_type": "ImageScale",
                "inputs": {
                    "image": ["41", 0],
                    "upscale_method": "lanczos",
                    "width": target_w,
                    "height": target_h,
                    "crop": "disabled",
                },
            }
            final_img_ref = ["42", 0]

        wf["9"] = {"class_type": "SaveImage", "inputs": {"images": final_img_ref, "filename_prefix": prefix}}
        return wf

    def _make_vae_encode(self, pixels_ref: list[Any], vae_ref: list[Any]) -> dict[str, Any]:
        if self.cfg.vae_tiled:
            return {
                "class_type": "VAEEncodeTiled",
                "inputs": {
                    "pixels": pixels_ref,
                    "vae": vae_ref,
                    "tile_size": self.cfg.vae_tile_size,
                    "overlap": 64,
                    "temporal_size": 64,
                    "temporal_overlap": 8,
                },
            }
        return {"class_type": "VAEEncode", "inputs": {"pixels": pixels_ref, "vae": vae_ref}}

    def _make_vae_decode(self, samples_ref: list[Any], vae_ref: list[Any]) -> dict[str, Any]:
        if self.cfg.vae_tiled:
            return {
                "class_type": "VAEDecodeTiled",
                "inputs": {
                    "samples": samples_ref,
                    "vae": vae_ref,
                    "tile_size": self.cfg.vae_tile_size,
                    "overlap": 64,
                    "temporal_size": 64,
                    "temporal_overlap": 8,
                },
            }
        return {"class_type": "VAEDecode", "inputs": {"samples": samples_ref, "vae": vae_ref}}

    def _populate_custom_workflow(self, template: dict[str, Any], **vals: Any) -> dict[str, Any]:
        """Inject both legacy `%var%` and moss-manga-studio-style typed `{{var:default}}` placeholders."""
        wf = copy.deepcopy(template)
        exact_repl = {
            "%prompt%": vals["prompt"],
            "%negative%": vals["negative"],
            "%width%": vals["width"],
            "%height%": vals["height"],
            "%steps%": vals["steps"],
            "%cfg%": vals["cfg"],
            "%seed%": vals["seed"],
            "%denoise%": vals["denoise"],
            "%image%": vals["image"],
            "%layout_image%": vals["layout_image"],
            "%prefix%": vals["prefix"],
        }
        mustache_exact = re.compile(r"^\{\{\s*([a-zA-Z0-9_]+)(?::([^}]+))?\s*\}\}$")
        mustache_inline = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)(?::([^}]+))?\s*\}\}")

        def _cast_default(raw_def: str) -> Any:
            s = raw_def.strip()
            if s.lower() in ("true", "false"):
                return s.lower() == "true"
            try:
                return int(s)
            except ValueError:
                pass
            try:
                return float(s)
            except ValueError:
                return s

        for node in wf.values():
            if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
                continue
            for k, v in list(node["inputs"].items()):
                if not isinstance(v, str):
                    continue
                if v in exact_repl:
                    node["inputs"][k] = exact_repl[v]
                    continue
                m = mustache_exact.match(v)
                if m:
                    var_name, default_raw = m.group(1), m.group(2)
                    if var_name in vals and vals[var_name] not in ("", None):
                        node["inputs"][k] = vals[var_name]
                    elif default_raw is not None:
                        node["inputs"][k] = _cast_default(default_raw)
                    else:
                        node["inputs"][k] = vals.get(var_name, "")
                elif "{{" in v:
                    def _sub(match: re.Match[str]) -> str:
                        vn, dr = match.group(1), match.group(2)
                        val = vals.get(vn)
                        if val not in ("", None):
                            return str(val)
                        return dr.strip() if dr is not None else ""
                    node["inputs"][k] = mustache_inline.sub(_sub, v)
        return wf

    async def generate(self, request: ImageGenRequest) -> ImageGenResult:
        base = self.cfg.base_url.rstrip("/")
        headers = self._headers()
        timeout = aiohttp.ClientTimeout(total=self.cfg.timeout_seconds + 30)
        resolved_seed = request.seed if request.seed > 0 else int(time.time() * 1000) % (2**31 - 1)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            caps = await self._probe_capabilities(session)
            nodes_set = caps.get("nodes") or None
            uploaded_src: str | None = None
            uploaded_ref_adapter: str | None = None
            uploaded_moss_refs: list[tuple[str, str, str]] | None = None
            visual_ref_inputs: dict[str, Any] | None = None
            crop_meta: dict[str, int] | None = None

            if self.cfg.architecture == "moss_image":
                moss_ref_specs = self._select_moss_edit_refs(request, available_nodes=nodes_set)
                panel_role_meta = str((request.metadata or {}).get("panel_role", "")).lower().strip()
                if moss_ref_specs:
                    uploaded_moss_refs = []
                    for rpath, rrole, rlbl in moss_ref_specs:
                        cropped_bytes = (
                            self._extract_single_view_from_sheet(rpath, panel_role=panel_role_meta)
                            if (rrole == "character" and self.cfg.moss_charref_crop_single_view)
                            else None
                        )
                        if cropped_bytes is not None:
                            up_n = await self._upload_bytes(session, cropped_bytes, f"moss_ref_{Path(rpath).stem}")
                        else:
                            up_n = await self._upload_image(session, rpath)
                        uploaded_moss_refs.append((up_n, rrole, rlbl))
                if request.source_image_path and Path(request.source_image_path).is_file():
                    if uploaded_moss_refs and uploaded_moss_refs[0][1] == "source":
                        uploaded_src = uploaded_moss_refs[0][0]
                    else:
                        use_depth_clean = (
                            self._resolve_moss_depth_control(request, available_nodes=nodes_set) is not None
                            and self.cfg.moss_clean_source_bubbles
                        )
                        cleaned_src_bytes = (
                            self._suppress_source_bubbles_for_depth(request.source_image_path)
                            if use_depth_clean
                            else None
                        )
                        if cleaned_src_bytes is not None:
                            uploaded_src = await self._upload_bytes(
                                session, cleaned_src_bytes, f"moss_clean_{Path(request.source_image_path).stem}"
                            )
                        else:
                            uploaded_src = await self._upload_image(session, request.source_image_path)
            else:
                # Priority 1: Optional ArcAnima/ComfyUI-Anima-Ref-Adapter (Offset-RoPE native reference injection)
                ref_adapter_path = self._select_anima_ref_adapter_image(request, available_nodes=nodes_set)
                if ref_adapter_path is not None:
                    uploaded_ref_adapter = await self._upload_image(session, ref_adapter_path)

                # Priority 2: Native Anima DiT Top-Strip Visual Reference (Single OR Dual `[left | right]` side-by-side!)
                sel_dual = (
                    self._select_dual_visual_references(request, available_nodes=nodes_set)
                    if uploaded_ref_adapter is None
                    else None
                )
                sel_vref = (
                    self._select_visual_reference(request, available_nodes=nodes_set)
                    if (uploaded_ref_adapter is None and sel_dual is None)
                    else None
                )
                if sel_dual is not None or sel_vref is not None:
                    bw, bh = pick_sdxl_bucket(request.width, request.height)
                    src_for_ctrl = (
                        request.source_image_path
                        if (request.source_image_path and Path(request.source_image_path).is_file())
                        else None
                    )
                    if sel_dual is not None:
                        (lp, ld), (rp, rd) = sel_dual
                        prep = self._prepare_top_ref_canvases(lp, bw, bh, ctrl_src_path=src_for_ctrl, dual_ref_paths=(lp, rp))
                        ref_desc = f"{ld}; {rd}"
                        dual_descs: list[str] | None = [ld, rd]
                    else:
                        assert sel_vref is not None
                        ref_path, ref_desc = sel_vref
                        prep = self._prepare_top_ref_canvases(ref_path, bw, bh, ctrl_src_path=src_for_ctrl)
                        dual_descs = None
                    up_canvas = await self._upload_bytes(session, prep["canvas_bytes"], f"{request.panel_id}_vref_canvas")
                    up_mask = await self._upload_bytes(session, prep["mask_bytes"], f"{request.panel_id}_vref_mask")
                    up_ctrl = (
                        await self._upload_bytes(session, prep["ctrl_bytes"], f"{request.panel_id}_vref_ctrl")
                        if prep["ctrl_bytes"] is not None
                        else None
                    )
                    visual_ref_inputs = {
                        "canvas_name": up_canvas,
                        "mask_name": up_mask,
                        "ctrl_name": up_ctrl,
                        "total_w": prep["total_w"],
                        "total_h": prep["total_h"],
                        "ref_h": prep["ref_h"],
                        "ref_desc": ref_desc,
                        "dual_descs": dual_descs,
                    }
                    crop_meta = {
                        "crop_y0": prep["crop_y0"],
                        "total_w": prep["total_w"],
                        "total_h": prep["total_h"],
                        "target_w": bw,
                        "target_h": bh,
                    }
                elif request.source_image_path and Path(request.source_image_path).is_file():
                    uploaded_src = await self._upload_image(session, request.source_image_path)

            wf = self.build_workflow(
                request,
                uploaded_source_name=uploaded_src,
                resolved_seed=resolved_seed,
                available_nodes=nodes_set,
                available_loras=(caps.get("loras") if caps.get("object_info_ok") else None),
                visual_ref_inputs=visual_ref_inputs,
                uploaded_ref_adapter_name=uploaded_ref_adapter,
                uploaded_moss_refs=uploaded_moss_refs,
            )
            async with session.post(
                f"{base}/prompt",
                headers={**headers, "Content-Type": "application/json"},
                json={"prompt": wf, "client_id": "mangaflow-engine"},
            ) as resp:
                body = await resp.text()
                if resp.status >= 400:
                    raise RuntimeError(f"ComfyUI /prompt HTTP {resp.status}: {body[:400]}")
                queued = json.loads(body)

            prompt_uuid = queued.get("prompt_id")
            if not prompt_uuid:
                raise RuntimeError(f"ComfyUI did not return prompt_id: {body[:300]}")

            # Exact O(1) polling by prompt_uuid + queue watchdog!
            deadline = time.monotonic() + self.cfg.timeout_seconds
            entry: dict[str, Any] | None = None
            missing_from_queue_ticks = 0
            while time.monotonic() < deadline:
                await asyncio.sleep(1.2)
                async with session.get(f"{base}/history/{prompt_uuid}", headers=headers) as hresp:
                    if hresp.status == 200:
                        hist = await hresp.json()
                        if prompt_uuid in hist:
                            entry = hist[prompt_uuid]
                            break

                # Check queue so evicted/crashed prompts don't stall for minutes
                async with session.get(f"{base}/queue", headers=headers) as qresp:
                    if qresp.status == 200:
                        qdata = await qresp.json()
                        active_ids = {
                            item[1]
                            for item in (qdata.get("queue_running", []) + qdata.get("queue_pending", []))
                            if isinstance(item, list) and len(item) > 1
                        }
                        if prompt_uuid not in active_ids:
                            missing_from_queue_ticks += 1
                            if missing_from_queue_ticks >= 4:
                                async with session.get(f"{base}/history/{prompt_uuid}", headers=headers) as final_h:
                                    if final_h.status == 200:
                                        hist = await final_h.json()
                                        if prompt_uuid in hist:
                                            entry = hist[prompt_uuid]
                                            break
                                raise RuntimeError(
                                    f"ComfyUI prompt {prompt_uuid} disappeared from queue without history output."
                                )
                        else:
                            missing_from_queue_ticks = 0

            if entry is None:
                raise TimeoutError(f"ComfyUI generation timed out after {self.cfg.timeout_seconds}s ({prompt_uuid})")

            if (entry.get("status") or {}).get("status_str") == "error":
                errors = (entry["status"].get("messages") or [])
                error = next((msg[1] for msg in reversed(errors)
                              if isinstance(msg, (tuple, list)) and len(msg) > 1
                              and msg[0] == "execution_error" and isinstance(msg[1], dict)), {})
                detail = str(error.get("exception_message") or "No error details").strip()[:500]
                node = f"{error.get('node_type', '?')} #{error.get('node_id', '?')}"
                raise RuntimeError(f"ComfyUI execution error ({prompt_uuid}, {node}): {detail}")

            # Download first saved image
            for node_out in (entry.get("outputs") or {}).values():
                for img_meta in node_out.get("images", []) or []:
                    fname = img_meta.get("filename")
                    if not fname:
                        continue
                    sub = img_meta.get("subfolder", "")
                    img_type = img_meta.get("type", "output")
                    view_url = (
                        f"{base}/view?filename={urllib.parse.quote(fname)}"
                        f"&subfolder={urllib.parse.quote(sub)}&type={urllib.parse.quote(img_type)}"
                    )
                    async with session.get(view_url, headers=headers) as vresp:
                        vresp.raise_for_status()
                        raw = await vresp.read()
                    out_p = Path(request.output_path)
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    if crop_meta is not None:
                        with Image.open(io.BytesIO(raw)) as full_im:
                            # Scale crop_y0 proportionally in case an upscaler scaled the output!
                            sc_y = full_im.height / max(1.0, float(crop_meta["total_h"]))
                            y0_px = min(full_im.height - 16, int(round(crop_meta["crop_y0"] * sc_y)))
                            cropped = full_im.crop((0, y0_px, full_im.width, full_im.height)).convert("RGB")
                            cropped.save(out_p, format="PNG")
                    else:
                        out_p.write_bytes(raw)
                    with Image.open(out_p) as im_chk:
                        w, h = im_chk.size
                    return ImageGenResult(
                        output_path=str(out_p),
                        provider=self.name,
                        model=self.cfg.unet_name or self.cfg.checkpoint_name,
                        seed=resolved_seed,
                        width=w,
                        height=h,
                    )
            raise RuntimeError(f"ComfyUI prompt {prompt_uuid} produced no downloadable images.")

    async def extract_foreground_mask(
        self,
        image_path: str | Path,
        output_mask_path: str | Path,
    ) -> str | None:
        """Extract a pixel-accurate foreground silhouette mask (white=subject, black=background) via ComfyUI BiRefNet (~0.9s).

        Returns the saved grayscale PNG path, or `None` gracefully when ComfyUI/BiRefNet is unavailable.
        """
        src = Path(image_path)
        if not src.is_file() or not self.cfg.extract_fg_masks:
            return None
        base = self.cfg.base_url.rstrip("/")
        headers = self._headers()
        timeout = aiohttp.ClientTimeout(total=90)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                caps = await self._probe_capabilities(session)
                nodes = caps.get("nodes") or set()
                if "MaskToImage" not in nodes:
                    return None
                has_native_bg = "LoadBackgroundRemovalModel" in nodes and "RemoveBackground" in nodes
                has_pixaroma = "PixaromaRemoveBackground" in nodes
                if not (has_native_bg or has_pixaroma):
                    return None
                up_name = await self._upload_image(session, str(src))
                if has_native_bg:
                    # ComfyUI >= 0.49 native BiRefNet loader (supersedes PixaromaRemoveBackground!)
                    wf = {
                        "1": {"class_type": "LoadImage", "inputs": {"image": up_name}},
                        "2": {"class_type": "LoadBackgroundRemovalModel", "inputs": {"bg_removal_name": self.cfg.fg_mask_model}},
                        "3": {"class_type": "RemoveBackground", "inputs": {"bg_removal_model": ["2", 0], "image": ["1", 0], "resolution": 1024}},
                        "4": {"class_type": "MaskToImage", "inputs": {"mask": ["3", 0]}},
                        "5": {"class_type": "SaveImage", "inputs": {"images": ["4", 0], "filename_prefix": f"mangaflow/masks/{src.stem}"}},
                    }
                else:
                    wf = {
                        "1": {"class_type": "LoadImage", "inputs": {"image": up_name}},
                        "2": {
                            "class_type": "PixaromaRemoveBackground",
                            "inputs": {
                                "image": ["1", 0],
                                "model": self.cfg.fg_mask_model,
                                "device": "auto",
                                "invert_mask": False,
                                "background_color": "transparent",
                            },
                        },
                        # Output index 1 is foreground MASK (white=subject, black=background)
                        "3": {"class_type": "MaskToImage", "inputs": {"mask": ["2", 1]}},
                        "4": {"class_type": "SaveImage", "inputs": {"images": ["3", 0], "filename_prefix": f"mangaflow/masks/{src.stem}"}},
                    }
                async with session.post(
                    f"{base}/prompt",
                    headers={**headers, "Content-Type": "application/json"},
                    json={"prompt": wf, "client_id": "mangaflow-mask"},
                ) as resp:
                    if resp.status >= 400:
                        return None
                    pid = (await resp.json()).get("prompt_id")
                if not pid:
                    return None

                deadline = time.monotonic() + 60.0
                entry: dict[str, Any] | None = None
                while time.monotonic() < deadline:
                    await asyncio.sleep(0.35)
                    async with session.get(f"{base}/history/{pid}", headers=headers) as hresp:
                        if hresp.status == 200:
                            hist = await hresp.json()
                            if pid in hist:
                                entry = hist[pid]
                                break
                if not entry or (entry.get("status") or {}).get("status_str") == "error":
                    return None

                for node_out in (entry.get("outputs") or {}).values():
                    for img_meta in node_out.get("images", []) or []:
                        fname = img_meta.get("filename")
                        if not fname:
                            continue
                        sub = img_meta.get("subfolder", "")
                        img_type = img_meta.get("type", "output")
                        view_url = (
                            f"{base}/view?filename={urllib.parse.quote(fname)}"
                            f"&subfolder={urllib.parse.quote(sub)}&type={urllib.parse.quote(img_type)}"
                        )
                        async with session.get(view_url, headers=headers) as vresp:
                            if vresp.status != 200:
                                continue
                            raw = await vresp.read()
                        dest = Path(output_mask_path)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with Image.open(io.BytesIO(raw)) as mim:
                            mim.convert("L").save(dest, format="PNG")
                        return str(dest)
        except Exception:
            return None
        return None

    async def prepare_batch(self) -> None:
        """Optionally unload Xinference Qwen on 24G single-GPU setups before running ComfyUI."""
        if not self.cfg.manage_vram_with_xinference:
            return
        cred_path = Path("~/.config/xinference/credentials.json").expanduser()
        if not cred_path.is_file():
            return
        creds = json.loads(cred_path.read_text(encoding="utf-8"))
        xinf = self.cfg.xinference_url.rstrip("/")
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as session:
            async with session.post(
                f"{xinf}/token", json={"username": creds["username"], "password": creds["password"]}
            ) as tr:
                if tr.status >= 400:
                    return
                token = (await tr.json())["access_token"]
            hdr = {"Authorization": f"Bearer {token}"}
            async with session.get(f"{xinf}/v1/models", headers=hdr) as mr:
                models = [m["id"] for m in (await mr.json()).get("data", [])]
            if self.cfg.xinference_model_uid in models:
                async with session.delete(f"{xinf}/v1/models/{self.cfg.xinference_model_uid}", headers=hdr) as dr:
                    if dr.status < 400:
                        self._qwen_was_unloaded = True
                        await asyncio.sleep(3)

    async def finish_batch(self) -> None:
        """Free ComfyUI VRAM cache and optionally restore Xinference Qwen."""
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as session:
                await session.post(
                    self.cfg.base_url.rstrip("/") + "/free",
                    headers={**self._headers(), "Content-Type": "application/json"},
                    json={"unload_models": True, "free_memory": True},
                )
        except Exception:
            pass
        if self._qwen_was_unloaded and self.cfg.xinference_reload_cmd:
            proc = await asyncio.create_subprocess_shell(self.cfg.xinference_reload_cmd)
            await proc.communicate()
            self._qwen_was_unloaded = False

    async def health_check(self) -> dict[str, Any]:
        """Verify ComfyUI reachability AND validate configured Anima/SDXL/Flux models & nodes."""
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as session:
                async with session.get(self.cfg.base_url.rstrip("/") + "/system_stats", headers=self._headers()) as r:
                    if r.status != 200:
                        return {
                            "provider": self.name,
                            "base_url": self.cfg.base_url,
                            "architecture": self.cfg.architecture,
                            "model": self.cfg.unet_name or self.cfg.checkpoint_name,
                            "ok": False,
                            "detail": f"HTTP {r.status}",
                        }
                    stats = await r.json()

                caps = await self._probe_capabilities(session, force=True)
                missing: list[str] = []
                notes: list[str] = []
                nodes = caps.get("nodes") or set()

                def _has_model(pool: list[str], target: str) -> bool:
                    if not target or not pool:
                        return True
                    norm_t = target.replace("\\", "/").lower()
                    return any(item.replace("\\", "/").lower() == norm_t for item in pool)

                if self.cfg.architecture == "sdxl" and self.cfg.checkpoint_name:
                    if not _has_model(caps["checkpoints"], self.cfg.checkpoint_name):
                        missing.append(f"checkpoint:{self.cfg.checkpoint_name}")
                else:
                    if not _has_model(caps["diffusion_models"], self.cfg.unet_name):
                        missing.append(f"unet:{self.cfg.unet_name}")
                    if not _has_model(caps["text_encoders"], self.cfg.clip_name):
                        missing.append(f"clip:{self.cfg.clip_name}")
                    if not _has_model(caps["vae"], self.cfg.vae_name):
                        missing.append(f"vae:{self.cfg.vae_name}")

                for lora in self.cfg.default_loras:
                    lname = str(lora.get("name", "")).strip()
                    if lname and not _has_model(caps["loras"], lname):
                        missing.append(f"lora:{lname}")

                if self.cfg.anima_lllite_model:
                    has_sd = "AnimaLLLiteApply_sdscripts" in nodes and _has_model(caps["controlnet"], self.cfg.anima_lllite_model)
                    has_core = (
                        "AnimaLLLiteApply" in nodes
                        and "ModelPatchLoader" in nodes
                        and _has_model(caps["model_patches"], self.cfg.anima_lllite_model)
                    )
                    if not (has_sd or has_core):
                        missing.append(f"lllite:{self.cfg.anima_lllite_model}")
                    else:
                        notes.append("lllite=ready")

                if self.cfg.artist_mixer_chain.strip():
                    if "AnimaArtistPack" in nodes and (
                        "AnimaArtistAdapterMixer" in nodes or "AnimaArtistCrossAttn" in nodes
                    ):
                        notes.append("artist_mixer=ready")
                    else:
                        missing.append("nodes:Anima-Artist-Mixer")

                if self.cfg.use_anima_booster and "AnimaBoosterLoader" not in nodes:
                    missing.append("nodes:AnimaBoosterLoader")

                if self.cfg.upscale_model and self.cfg.upscale_target_scale > 1.01:
                    if not _has_model(caps["upscale_models"], self.cfg.upscale_model):
                        missing.append(f"upscaler:{self.cfg.upscale_model}")

                if (
                    self.cfg.architecture != "moss_image"
                    and self.cfg.enable_regional_conditioning
                    and (("ConditioningSetAreaPercentageVideo" in nodes) if self.cfg.architecture == "anima" else ("ConditioningSetAreaPercentage" in nodes))
                ):
                    notes.append("regional=ready")
                if self.cfg.architecture == "anima" and "CreateHookLoraModelOnly" in nodes and "ConditioningSetProperties" in nodes:
                    notes.append("hook_lora=ready")
                if self.cfg.architecture == "anima" and self.cfg.anima_ref_adapter_model.strip():
                    if "AnimaRefAdapter" in nodes and _has_model(caps["loras"], self.cfg.anima_ref_adapter_model.strip()):
                        notes.append("anima_ref_adapter=ready")
                    else:
                        missing.append(f"anima_ref_adapter:{self.cfg.anima_ref_adapter_model.strip()}")
                if self.cfg.architecture == "anima" and self.cfg.enable_visual_reference and "SetLatentNoiseMask" in nodes:
                    notes.append("visual_ref=ready")
                if self.cfg.architecture == "anima" and self.cfg.auto_train_character_loras:
                    from ..training.anima_lora_trainer import discover_comfyui_runtime
                    notes.append("char_lora_trainer=ready" if discover_comfyui_runtime(self.cfg) is not None else "char_lora_trainer=local_runtime_not_found")
                cver = str((stats.get("system") or {}).get("comfyui_version", "?"))
                upgrade_hint = ""

                if self.cfg.architecture == "moss_image":
                    ver_t = _parse_semver_tuple(cver)
                    if ver_t is not None and ver_t < (0, 42, 0):
                        missing.append(f"comfyui>=0.42.0(current:{cver})")
                    if caps["clip_types"] and "moss_image" not in caps["clip_types"]:
                        missing.append("clip_type:moss_image")
                    if nodes and "EmptyFlux2LatentImage" not in nodes:
                        missing.append("nodes:EmptyFlux2LatentImage")
                    if self.cfg.moss_skip_neg_layer is not None:
                        notes.append("skip_layer=ready" if "SkipLayerGuidanceDiTSimple" in nodes else "skip_layer=optional_missing")
                    if self.cfg.moss_use_json_layout:
                        notes.append("json_bbox=ready")
                    has_native_edit = "TextEncodeMOSSImageEdit" in nodes
                    has_ostris = {"TextEncodeMOSSImageOstrisEdit", "MOSSImageOstrisEditModelPatch"}.issubset(nodes)
                    if has_native_edit:
                        notes.append("moss_edit=native_ready")
                    elif has_ostris:
                        notes.append("ostris_edit=ready")
                    else:
                        notes.append("ostris_edit=not_installed(fallback_json_bbox)")
                    if "MOSSImageControl" in nodes:
                        notes.append("moss_control=ready")
                    if self.cfg.moss_charref_lora.strip():
                        if not _has_model(caps["loras"], self.cfg.moss_charref_lora.strip()):
                            missing.append(f"charref_lora:{self.cfg.moss_charref_lora.strip()}")
                        elif has_native_edit or has_ostris:
                            notes.append("charref=ready")
                    if self.cfg.moss_depth_control_lora.strip():
                        if not _has_model(caps["loras"], self.cfg.moss_depth_control_lora.strip()):
                            missing.append(f"depth_control_lora:{self.cfg.moss_depth_control_lora.strip()}")
                        elif "MOSSImageControl" in nodes and "DepthAnythingV2Preprocessor" in nodes:
                            notes.append("depth_control=ready")
                    if self.cfg.moss_edit_lora.strip():
                        if not _has_model(caps["loras"], self.cfg.moss_edit_lora.strip()):
                            missing.append(f"edit_lora:{self.cfg.moss_edit_lora.strip()}")
                        elif has_native_edit:
                            notes.append("edit_lora=ready")
                    for ck, clora in (self.cfg.moss_control_loras or {}).items():
                        cln = str(clora).strip()
                        if cln and not _has_model(caps["loras"], cln):
                            missing.append(f"control_lora[{ck}]:{cln}")
                    if missing:
                        upgrade_hint = (
                            "MOSS-Image requires ComfyUI >= 0.42.0 (recommended 0.43.0+) with "
                            "moss_image_sft_int8_convrot.safetensors, qwen3.5_9b_int8_convrot.safetensors, "
                            "and flux2-vae.safetensors (optional: ostris/ComfyUI-MOSS-Image-Ostris-Edit for CharRef/Control KV-Cache)."
                        )

                if self.cfg.extract_fg_masks and (
                    ("LoadBackgroundRemovalModel" in nodes and "RemoveBackground" in nodes)
                    or "PixaromaRemoveBackground" in nodes
                ):
                    notes.append("birefnet=ready")

                devs = stats.get("devices") or []
                gpu_info = ""
                if devs:
                    d0 = devs[0]
                    raw_gpu = str(d0.get("name", "GPU"))
                    gpu_clean = re.sub(r"^cuda:\d+\s*", "", raw_gpu).split(" : ")[0].strip() or raw_gpu
                    vtot = float(d0.get("vram_total", 0)) / (1024**3)
                    vfree = float(d0.get("vram_free", 0)) / (1024**3)
                    gpu_info = f"{gpu_clean} ({vfree:.1f}/{vtot:.1f}GB VRAM)"

                ok = len(missing) == 0
                detail_parts = [f"ComfyUI {cver}"]
                if gpu_info:
                    detail_parts.append(gpu_info)
                detail_parts.extend(notes)
                if missing:
                    detail_parts.append("MISSING: " + ", ".join(missing))

                res_dict: dict[str, Any] = {
                    "provider": self.name,
                    "protocol": self.cfg.architecture,
                    "base_url": self.cfg.base_url,
                    "architecture": self.cfg.architecture,
                    "model": self.cfg.unet_name or self.cfg.checkpoint_name,
                    "comfyui_version": cver,
                    "ok": ok,
                    "detail": " | ".join(detail_parts),
                    "missing": missing,
                    "available_anima_models": [
                        m for m in caps["diffusion_models"] if "anima" in m.lower()
                    ],
                    "available_moss_models": [
                        m for m in caps["diffusion_models"] if "moss" in m.lower()
                    ],
                }
                if upgrade_hint:
                    res_dict["upgrade_hint"] = upgrade_hint
                return res_dict
        except Exception as exc:
            return {
                "provider": self.name,
                "protocol": self.cfg.architecture,
                "base_url": self.cfg.base_url,
                "architecture": self.cfg.architecture,
                "model": self.cfg.unet_name or self.cfg.checkpoint_name,
                "ok": False,
                "detail": str(exc),
            }
