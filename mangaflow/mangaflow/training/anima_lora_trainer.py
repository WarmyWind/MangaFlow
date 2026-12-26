"""Universal In-Session Anima Character Micro-LoRA Trainer & Multi-View Sheet Slicer.

Automates the proven "Character Reference Sheet -> Multi-View + Head-Close-Up Slicing ->
Identity-Free Minimal-Caption Rectified-Flow LoRA -> Regional Hook LoRA + Visual Ref + Prompt"
pipeline so fine-grained character details (bangs, horn count/shape/color, glasses, facial geometry,
outfits) remain rock-solid across arbitrary angles, multi-character panels, and `3d_to_2d` redraws.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..core.config import ComfyUIConfig
from ..core.models import CharacterBible, ColorMode, StyleSpec
from ..director.prompt_compiler import STYLE_PRESET_DANBOORU_PREFIX, _ASYMMETRIC_TRAIT_RE, sanitize_for_monochrome

logger = logging.getLogger("mangaflow")

# Rare non-word alphabet ensuring Qwen3/CLIP trigger tokens NEVER collide with English or Danbooru vocabulary!
_RARE_TRIGGER_ALPHABET = "zqxvkjwym"

_STYLE_PREFIX_SHORT: dict[str, str] = {
    "monochrome_seinen": "seinen manga, g-pen ink lineart, halftone screentone",
    "shonen_action_ink": "shonen action manga, bold brush ink lineart, halftone screentone",
    "color_to_screentone": "anime manga illustration, crisp dark ink outlines, cel shading",
    "full_color_anime": "anime manga illustration, crisp ink lineart, cel shading",
    "webtoon_color": "modern full-color webtoon illustration, clean digital lineart, cel shading",
    "watercolor_shojo": "shojo manga illustration, fine lineart, watercolor wash",
    "cyberpunk_duotone": "cyberpunk seinen manga, sharp ink lineart, monochrome halftone",
    "guofeng_ink_wash": "chinese wuxia ink-wash manga, calligraphic brushwork",
    "seinen_gritty_realistic": "gritty realistic seinen manga, dense pen cross-hatching",
    "retro_90s_anime": "1990s retro cel anime illustration, hand-inked outlines",
    "franco_belgian_ligne_claire": "ligne claire comic illustration, uniform ink contour lines",
    "noir_graphic_novel": "noir graphic novel, bold solid ink silhouettes",
    "cinematic_3d_comic": "3d cgi graphic novel render, pbr materials",
    "stylized_3d_anime": "3d cgi anime render, sculpted 3d character",
}


def make_character_trigger_token(project_id: str, char_id: str) -> str:
    """Generate a deterministic, compact, non-English 5-character rare trigger token for a character.

    Avoids words/underscores (like `horn`, `girl`, `01`) that split into semantic Qwen3 subwords.
    """
    digest = hashlib.sha256(f"mangaflow-trigger:{project_id}:{char_id}".encode("utf-8")).digest()
    chars = [_RARE_TRIGGER_ALPHABET[b % len(_RARE_TRIGGER_ALPHABET)] for b in digest[:5]]
    return "".join(chars)


def character_has_asymmetric_traits(char: CharacterBible) -> bool:
    """Detect whether a character has left/right asymmetric traits (asymmetric horns, eyepatch, scar, etc.)."""
    blob = " ".join(
        p
        for p in (
            char.slots.head,
            char.slots.signature_anchor,
            char.slots.upper,
            char.slots.monochrome_translation,
        )
        if p
    )
    return bool(_ASYMMETRIC_TRAIT_RE.search(blob))


def build_identity_free_training_caption(
    char: CharacterBible,
    style: StyleSpec,
    trigger_token: str,
    view_tag: str,
) -> str:
    """Construct a minimal identity-free training caption following the Trigger-Absorption Rule.

    Intentionally OMITS all permanent visual character attributes (hairstyle/bangs, hair color, horn shape/color,
    skin tone, eye shape, glasses, default outfit) so the rare `trigger_token` absorbs 100% of micro-details!
    """
    style_short = _STYLE_PREFIX_SHORT.get(style.preset)
    if not style_short:
        raw_pref = STYLE_PRESET_DANBOORU_PREFIX.get(style.preset, "anime manga illustration, crisp ink lineart")
        style_short = re.sub(r"^(?:masterpiece|best quality|newest|highres)[,\s]*", "", raw_pref, flags=re.I)
    if style.color_mode == ColorMode.MONOCHROME:
        style_short = sanitize_for_monochrome(style_short)

    parts = [
        style_short,
        char.gender_tag or "1other",
        "solo",
        trigger_token.strip(),
        view_tag.strip(),
        "white background",
    ]
    if style.color_mode == ColorMode.MONOCHROME:
        parts.append("monochrome, greyscale")
    elif style.color_mode == ColorMode.DUOTONE:
        parts.append("monochrome, greyscale, spot color")
    else:
        parts.append("full color")
    return ", ".join(p for p in parts if p)


def _pad_to_square(im: Image.Image, target_size: int, bg_color: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    """Pad an RGB crop cleanly onto a centered square canvas and resize to `target_size x target_size`."""
    w, h = im.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), bg_color)
    canvas.paste(im, ((side - w) // 2, (side - h) // 2))
    return canvas.resize((target_size, target_size), Image.Resampling.LANCZOS)


def _find_sheet_column_splits(gray: np.ndarray) -> list[tuple[int, int]]:
    """Auto-detect all distinct subject figure columns (2..5) on a character model sheet via whitespace gaps.

    Prevents 4-figure turnaround sheets from merging 2 figures into one double-person crop!
    """
    h, w = gray.shape
    # Project upper 80% (y: 5%..85%) so ground/foot shadows NEVER bridge distinct standing figures!
    y0, y1 = int(h * 0.05), int(h * 0.85)
    ink = (gray[y0:y1, :] < 240).astype(np.float32)
    col_density = ink.mean(axis=0)

    win = max(3, int(w * 0.004) | 1)
    kernel = np.ones(win, dtype=np.float32) / float(win)
    smooth = np.convolve(col_density, kernel, mode="same")

    # 1) Connected foreground horizontal bands separated by clean whitespace valleys (`smooth < 0.012`)
    min_band_w = max(48, int(w * 0.06))
    active = smooth >= 0.012
    bands: list[tuple[int, int]] = []
    in_band = False
    start = 0
    for x in range(w):
        if active[x] and not in_band:
            start = x
            in_band = True
        elif not active[x] and in_band:
            if (x - start) >= min_band_w:
                bands.append((start, x))
            in_band = False
    if in_band and (w - start) >= min_band_w:
        bands.append((start, w))

    # Merge tiny sub-gaps smaller than 1.2% of sheet width (e.g. thin sleeve separation) without bridging adjacent figures!
    merged: list[tuple[int, int]] = []
    for bx0, bx1 in bands:
        if merged and (bx0 - merged[-1][1]) < int(w * 0.012):
            merged[-1] = (merged[-1][0], bx1)
        else:
            merged.append((bx0, bx1))

    if 2 <= len(merged) <= 5:
        # Expand each band cleanly to midpoints between neighbors so hair/ears/shoulders keep breathing room
        padded: list[tuple[int, int]] = []
        for i, (bx0, bx1) in enumerate(merged):
            left_lim = 0 if i == 0 else (merged[i - 1][1] + bx0) // 2
            right_lim = w if i == len(merged) - 1 else (bx1 + merged[i + 1][0]) // 2
            padded.append((left_lim, right_lim))
        # On 4-column turnaround sheets (front, side-L, side-R, rear), drop the trailing rear column if it's faceless
        if len(padded) >= 4:
            padded = padded[:3]
        return padded

    # 2) Fallback: two lowest-density valleys around 1/3 and 2/3 (or equal thirds for shaded studio sheets)
    a0, a1 = int(w * 0.22), int(w * 0.45)
    b0, b1 = int(w * 0.55), int(w * 0.78)
    s1 = a0 + int(np.argmin(smooth[a0:a1])) if a1 > a0 else w // 3
    s2 = b0 + int(np.argmin(smooth[b0:b1])) if b1 > b0 else (2 * w) // 3
    if smooth[s1] > 0.22 or smooth[s2] > 0.22 or (s2 - s1) < int(w * 0.20):
        s1 = w // 3
        s2 = (2 * w) // 3
    return [(0, s1), (s1, s2), (s2, w)]


def slice_character_sheet_for_lora(
    sheet_path: str | Path,
    out_dir: str | Path,
    *,
    train_res: int = 512,
    extra_images: list[tuple[str | Path, str]] | None = None,
) -> list[tuple[Path, str]]:
    """Slice a 3-view character reference sheet into crisp upper/full + tight head close-up crops for LoRA training.

    Returns a list of `(saved_crop_path, view_caption_tag)` tuples (typically 6 views: 3 upper/full + 3 tight face crops).
    """
    src = Path(sheet_path)
    if not src.is_file():
        raise FileNotFoundError(f"Character reference sheet not found: {src}")
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    with Image.open(src) as raw_im:
        im = raw_im.convert("RGB")
        w, h = im.size
        gray = np.asarray(im.convert("L"))

        # Estimate border background color from top corners (usually pure white 255,255,255 on manga model sheets)
        corners = np.concatenate(
            [
                np.asarray(im)[0:8, 0:8].reshape(-1, 3),
                np.asarray(im)[0:8, max(0, w - 8) : w].reshape(-1, 3),
            ],
            axis=0,
        )
        med_bg = tuple(int(v) for v in np.median(corners, axis=0))
        is_light_bg = sum(med_bg) >= 680

        splits = _find_sheet_column_splits(gray)
        full_view_tags = (
            "front view, upper body",
            "three-quarter view, upper body",
            "side profile view, upper body",
        )
        head_view_tags = (
            "close-up, front view, face focus, portrait",
            "close-up, three-quarter view, face focus, portrait",
            "close-up, side profile, face focus, portrait",
        )

        crops: list[tuple[Path, str]] = []
        idx = 0
        for col_i, (cx0, cx1) in enumerate(splits):
            if cx1 - cx0 < 32:
                continue
            col_im = im.crop((cx0, 0, cx1, h))
            col_gray = gray[:, cx0:cx1]

            # Tighten bounding box around non-background ink when background is light/white
            if is_light_bg:
                fg = col_gray < 242
                ys, xs = np.nonzero(fg)
                if len(xs) >= 100 and len(ys) >= 100:
                    bx0, bx1 = int(xs.min()), int(xs.max())
                    by0, by1 = int(ys.min()), int(ys.max())
                    bw = max(16, bx1 - bx0)
                    bh = max(16, by1 - by0)
                    pad_x = int(round(bw * 0.08))
                    pad_y = int(round(bh * 0.05))
                    rx0 = max(0, bx0 - pad_x)
                    ry0 = max(0, by0 - pad_y)
                    rx1 = min(col_im.width, bx1 + pad_x)
                    ry1 = min(col_im.height, by1 + pad_y)
                    subj = col_im.crop((rx0, ry0, rx1, ry1))
                else:
                    subj = col_im
            else:
                subj = col_im

            # 1) Full / upper-body balanced crop: use actual subject height relative to sheet height `h`
            #    (a full-body figure spans >=78% of sheet height; a bust/portrait spans <78% even with tall horns/hats!)
            sw, sh = subj.size
            is_full_body_col = sh >= int(round(h * 0.78))
            is_tall_standing = is_full_body_col and (sh >= int(round(sw * 1.9)))
            if is_tall_standing:
                upper_crop = subj.crop((0, 0, sw, int(round(sh * 0.56))))
            elif is_full_body_col and sh > int(sw * 1.35):
                upper_crop = subj.crop((0, 0, sw, int(round(sh * 0.72))))
            else:
                upper_crop = subj
            p_full = dest / f"crop_{idx:02d}_view.png"
            _pad_to_square(upper_crop, train_res, bg_color=med_bg).save(p_full, format="PNG")
            crops.append((p_full, full_view_tags[col_i % len(full_view_tags)]))
            idx += 1

            # 2) Tight head-and-shoulders close-up crop (critical for locking bangs, horns, eyes & glasses!)
            #    Tall head-to-toe standing figure -> top 30% frames head + bangs + eyes + collar HUGE at 512x512!
            #    Waist-up/knee-up full-height column -> top 46% frames full head + headgear + shoulders;
            #    bust/portrait column -> top 82% keeps full face, eyes, chin & collar intact without slicing across eyes!
            head_frac = 0.30 if is_tall_standing else (0.46 if is_full_body_col else 0.82)
            head_h = max(64, int(round(sh * head_frac)))
            head_band = subj.crop((0, 0, sw, min(sh, head_h)))
            # Center horizontally on the head's ink center of mass when light background
            if is_light_bg:
                hb_gray = np.asarray(head_band.convert("L"))
                hy, hx = np.nonzero(hb_gray < 240)
                if len(hx) >= 60:
                    hx0, hx1 = int(hx.min()), int(hx.max())
                    h_pad = max(12, int(round((hx1 - hx0) * 0.14)))
                    head_band = head_band.crop((max(0, hx0 - h_pad), 0, min(sw, hx1 + h_pad), head_band.height))
            p_head = dest / f"crop_{idx:02d}_head.png"
            _pad_to_square(head_band, train_res, bg_color=med_bg).save(p_head, format="PNG")
            crops.append((p_head, head_view_tags[col_i % len(head_view_tags)]))
            idx += 1

    # Optional extra clean portrait images
    for extra_p, extra_tag in extra_images or []:
        ep = Path(extra_p)
        if not ep.is_file():
            continue
        with Image.open(ep) as eim:
            p_ex = dest / f"crop_{idx:02d}_extra.png"
            _pad_to_square(eim.convert("RGB"), train_res).save(p_ex, format="PNG")
            crops.append((p_ex, extra_tag or "portrait, upper body"))
            idx += 1

    return crops


def _is_localhost_url(url: str) -> bool:
    try:
        host = (urllib.parse.urlparse(url).hostname or "").lower()
        return host in ("127.0.0.1", "localhost", "::1", "0.0.0.0")
    except Exception:
        return False


def discover_comfyui_runtime(cfg: ComfyUIConfig) -> tuple[Path, Path] | None:
    """Locate local `(comfyui_dir, comfyui_python)` automatically from config or ComfyUI `/system_stats` argv.

    Returns `None` cleanly if ComfyUI is remote or no valid local installation/Python is found.
    """
    comfy_dir: Path | None = None
    if cfg.comfyui_dir.strip():
        cand = Path(cfg.comfyui_dir.strip()).expanduser().resolve()
        if (cand / "main.py").is_file() or (cand / "comfy").is_dir():
            comfy_dir = cand

    # Probe local ComfyUI `/system_stats` -> `system.argv[0]` (e.g. `X:\ComfyUI\main.py`)
    if comfy_dir is None and _is_localhost_url(cfg.base_url):
        try:
            url = cfg.base_url.rstrip("/") + "/system_stats"
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=5) as resp:
                if resp.status == 200:
                    stats = json.loads(resp.read().decode("utf-8"))
                    argv = (stats.get("system") or {}).get("argv") or []
                    if argv and isinstance(argv[0], str):
                        p0 = Path(argv[0]).expanduser()
                        cand = p0.parent if p0.suffix.lower() == ".py" else p0
                        if (cand / "comfy").is_dir():
                            comfy_dir = cand.resolve()
        except Exception:
            pass

    if comfy_dir is None:
        return None

    # Resolve Python executable inside ComfyUI's venv / embedded distribution
    if cfg.comfyui_python.strip():
        py_cand = Path(cfg.comfyui_python.strip()).expanduser().resolve()
        if py_cand.is_file():
            return comfy_dir, py_cand

    py_candidates = [
        comfy_dir / ".venv" / "Scripts" / "python.exe",
        comfy_dir / "venv" / "Scripts" / "python.exe",
        comfy_dir.parent / "python_embeded" / "python.exe",
        comfy_dir / "python_embeded" / "python.exe",
        comfy_dir / ".venv" / "bin" / "python",
        comfy_dir / "venv" / "bin" / "python",
    ]
    for py_p in py_candidates:
        if py_p.is_file():
            return comfy_dir, py_p.resolve()
    return None


def _free_comfyui_vram(cfg: ComfyUIConfig) -> None:
    """Ask running local ComfyUI to unload models & free VRAM cleanly prior to LoRA training."""
    try:
        url = cfg.base_url.rstrip("/") + "/free"
        headers = {"Content-Type": "application/json"}
        secret = cfg.auth.resolve_secret()
        if secret:
            if cfg.auth.mode == "bearer_token":
                headers["Authorization"] = f"Bearer {secret}"
            elif cfg.auth.mode == "api_key":
                headers[cfg.auth.header_name or "Authorization"] = secret
        req = urllib.request.Request(
            url,
            data=json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8"),
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            r.read()
        time.sleep(1.2)
    except Exception:
        pass


def _safe_slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_")[:48] or "char"


def train_anima_character_lora(
    char: CharacterBible,
    style: StyleSpec,
    cfg: ComfyUIConfig,
    *,
    project_id: str,
    cache_work_dir: str | Path,
    force: bool = False,
    progress_callback: Any | None = None,
) -> dict[str, Any] | None:
    """Train (or reuse content-hashed cached) Rectified-Flow Anima Character Micro-LoRA for `char`.

    Returns `{"lora_name", "lora_trigger", "lora_strength", "output_path", "cached", ...}`,
    or `None` cleanly if local ComfyUI runtime / reference sheet is unavailable.
    """
    emit = progress_callback or (lambda m: logger.info(m))
    if cfg.architecture != "anima":
        return None
    if not char.reference_sheet_path or not Path(char.reference_sheet_path).is_file():
        return None

    runtime = discover_comfyui_runtime(cfg)
    if runtime is None:
        emit(
            f"[AnimaLoRA] Skipping auto-LoRA for {char.name} ({char.id}): "
            f"local ComfyUI runtime not found (set comfyui.comfyui_dir/comfyui_python if installed elsewhere)."
        )
        return None
    comfy_dir, comfy_python = runtime

    trigger = char.lora_trigger.strip() or make_character_trigger_token(project_id, char.id)
    allow_hflip = not character_has_asymmetric_traits(char)

    sheet_path = Path(char.reference_sheet_path).resolve()
    sheet_sha = hashlib.sha256(sheet_path.read_bytes()).hexdigest()[:16]
    cache_payload = {
        "v": 1,
        "unet": cfg.unet_name,
        "sheet_sha": sheet_sha,
        "trigger": trigger,
        "rank": int(cfg.char_lora_rank),
        "alpha": float(cfg.char_lora_alpha),
        "steps": int(cfg.char_lora_steps),
        "lr": float(cfg.char_lora_lr),
        "res": int(cfg.char_lora_resolution),
        "hflip": allow_hflip,
        "preset": style.preset,
        "color_mode": style.color_mode.value,
    }
    cache_key = hashlib.sha256(json.dumps(cache_payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    subdir_clean = cfg.char_lora_subdir.strip("/\\ ") or "mangaflow"
    # Content-addressed filename prevents Windows ComfyUI mmap file-lock (WinError 5) when re-training!
    lora_prefix = f"{_safe_slug(project_id)}_{_safe_slug(char.id)}"
    lora_stem = f"{lora_prefix}_{cache_key[:8]}"
    lora_dir = comfy_dir / "models" / "loras" / subdir_clean
    lora_dir.mkdir(parents=True, exist_ok=True)
    out_lora_path = lora_dir / f"{lora_stem}.safetensors"
    meta_path = lora_dir / f"{lora_stem}.meta.json"
    # ComfyUI on Windows enumerates subfolder LoRAs with `os.sep` (`mangaflow\xxx.safetensors`)
    lora_rel_name = str(Path(subdir_clean) / f"{lora_stem}.safetensors")

    if not force and out_lora_path.is_file() and meta_path.is_file():
        try:
            old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if old_meta.get("cache_key") == cache_key:
                emit(f"[AnimaLoRA] Reusing cached character LoRA for {char.name} ({char.id}) -> {lora_rel_name} (trigger={trigger})")
                return {
                    "lora_name": lora_rel_name,
                    "lora_trigger": trigger,
                    "lora_strength": float(cfg.char_lora_strength),
                    "output_path": str(out_lora_path),
                    "cached": True,
                    "cache_key": cache_key,
                }
        except Exception:
            pass
    elif force and out_lora_path.is_file():
        # If retraining with --force while Windows ComfyUI holds an mmap handle on `out_lora_path`,
        # write to a fresh versioned stem so training NEVER fails with WinError 5!
        ts_suffix = format(int(time.time()) & 0xFFFF, "04x")
        lora_stem = f"{lora_prefix}_{cache_key[:8]}_{ts_suffix}"
        out_lora_path = lora_dir / f"{lora_stem}.safetensors"
        meta_path = lora_dir / f"{lora_stem}.meta.json"
        lora_rel_name = str(Path(subdir_clean) / f"{lora_stem}.safetensors")

    # Prepare sliced 3-view + head-close-up training crops under project `.cache/lora_datasets/<char_id>/`
    ds_dir = Path(cache_work_dir) / ".cache" / "lora_datasets" / _safe_slug(char.id)
    crops = slice_character_sheet_for_lora(sheet_path, ds_dir, train_res=int(cfg.char_lora_resolution))
    samples = [
        {
            "image_path": str(crop_p.resolve()),
            "caption": build_identity_free_training_caption(char, style, trigger, view_tag),
        }
        for crop_p, view_tag in crops
    ]

    job_json_path = ds_dir / "train_job.json"
    res_json_path = job_json_path.with_suffix(".result.json")
    if res_json_path.is_file():
        res_json_path.unlink(missing_ok=True)

    job_spec = {
        "comfyui_dir": str(comfy_dir),
        "unet_name": cfg.unet_name,
        "clip_name": cfg.clip_name,
        "vae_name": cfg.vae_name,
        "output_path": str(out_lora_path),
        "samples": samples,
        "rank": int(cfg.char_lora_rank),
        "alpha": float(cfg.char_lora_alpha),
        "steps": int(cfg.char_lora_steps),
        "lr": float(cfg.char_lora_lr),
        "resolution": int(cfg.char_lora_resolution),
        "allow_hflip": allow_hflip,
        "seed": int(hashlib.sha256(f"{project_id}:{char.id}".encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1),
    }
    job_json_path.write_text(json.dumps(job_spec, ensure_ascii=False, indent=2), encoding="utf-8")

    worker_script = Path(__file__).resolve().parent / "_anima_lora_worker.py"
    emit(
        f"[AnimaLoRA] Training Micro-LoRA for {char.name} ({char.id}): "
        f"trigger='{trigger}', views={len(samples)}, hflip={allow_hflip}, "
        f"rank={cfg.char_lora_rank}, steps={cfg.char_lora_steps}..."
    )
    _free_comfyui_vram(cfg)

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.run(
        [str(comfy_python), str(worker_script), str(job_json_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=900,
        env=env,
    )
    if proc.returncode != 0 or not out_lora_path.is_file():
        err_tail = (proc.stderr or proc.stdout or "")[-600:]
        raise RuntimeError(f"Anima Micro-LoRA training failed for {char.id} (rc={proc.returncode}): {err_tail}")

    worker_res: dict[str, Any] = {}
    if res_json_path.is_file():
        try:
            worker_res = json.loads(res_json_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    meta_out = {
        "cache_key": cache_key,
        "project_id": project_id,
        "char_id": char.id,
        "char_name": char.name,
        "trigger": trigger,
        "lora_name": lora_rel_name,
        "config": cache_payload,
        "metrics": worker_res,
    }
    meta_path.write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")
    emit(
        f"[AnimaLoRA] Saved {lora_rel_name} ({worker_res.get('size_mb', '?')} MB, "
        f"{worker_res.get('train_seconds', '?')}s, loss {worker_res.get('loss_start', '?')} -> {worker_res.get('loss_end', '?')})"
    )
    return {
        "lora_name": lora_rel_name,
        "lora_trigger": trigger,
        "lora_strength": float(cfg.char_lora_strength),
        "output_path": str(out_lora_path),
        "cached": False,
        "cache_key": cache_key,
        **worker_res,
    }
