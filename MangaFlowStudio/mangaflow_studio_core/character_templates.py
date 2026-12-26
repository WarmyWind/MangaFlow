"""Portable Global Character Template Library (人设模板库) for MangaFlowStudio.

Stores reusable character designs outside individual projects under
`CHARACTER_TEMPLATES_DIR` (`~/.mangaflow/character_templates/` by default):
  <root>/<template_id>/
      template.json      (UTF-8 atomic JSON)
      images/            (self-contained copied PNG reference images: turnaround, costume, expression, state_variant, other)

Deleting or relocating source projects never breaks saved templates.
Supports:
- Creating from scratch OR snapshotting directly from an existing project character
  (auto-copying turnaround + state variant reference images & full generation defaults)
- Managing multiple categorized reference images per template (upload, delete, set primary)
- Editing layered visual slots, freeform `consistency_notes`, tags, state_variants, & model/LoRA params
- Compiling rich turnaround / costume / expression / state_variant prompts from character text
- Regenerating new reference images via ComfyUI or External API (including MOSS CharRef same-face outfit swap!)
- One-click applying a template into any project (add new character OR overwrite existing + optional engine defaults sync)
"""

from __future__ import annotations

import io
import json
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import aiohttp
from PIL import Image

from .continuity_engine import audit_character_design_drift_risk
from .lettering_export import atomic_save_image, atomic_write_bytes
from .panel_ops import (
    _decode_data_url,
    run_comfyui_generation,
    run_external_api_generation,
)
from .project_service import (
    DEFAULT_ANIMA_MODEL,
    DEFAULT_MOSS_MODEL,
    DEFAULT_MOSS_SETTINGS,
    _default_comfy_baseline,
    _file_url_for,
    _infer_architecture,
    _read_json,
    _resolve_project_dir,
    _write_json,
    coerce_provider_id,
    get_project_config,
    load_workbench_meta,
    resolve_project_asset,
    update_project_config,
)

# Module-level root directory (intentionally monkeypatchable in pytest!)
CHARACTER_TEMPLATES_DIR: Path = Path.home() / ".mangaflow" / "character_templates"

VALID_IMAGE_KINDS: tuple[str, ...] = (
    "turnaround",
    "costume",
    "expression",
    "state_variant",
    "other",
)
VALID_IMAGE_EXTS: set[str] = {".png", ".jpg", ".jpeg", ".webp"}
_SAFE_ID_RE = re.compile(r"^[0-9A-Za-z][0-9A-Za-z_-]{0,95}$")

SLOT_KEYS: tuple[str, ...] = (
    "head",
    "upper",
    "lower",
    "signature_anchor",
    "canonical_palette",
    "monochrome_translation",
)

IMAGE_KIND_DEFAULT_LABELS: dict[str, str] = {
    "turnaround": "主三视图",
    "costume": "服装参考图",
    "expression": "表情特写",
    "state_variant": "状态变体",
    "other": "参考图",
}


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _get_templates_root(*, create: bool = False) -> Path:
    root = Path(CHARACTER_TEMPLATES_DIR).expanduser().resolve()
    if create:
        root.mkdir(parents=True, exist_ok=True)
    return root


def _validate_template_id(template_id: str) -> str:
    tid = str(template_id or "").strip()
    if not tid or ".." in tid or "/" in tid or "\\" in tid or "\x00" in tid:
        raise ValueError(f"Invalid template_id: '{template_id}'")
    if not _SAFE_ID_RE.match(tid):
        raise ValueError(f"Invalid template_id format: '{template_id}'")
    return tid


def _resolve_template_dir(template_id: str, *, must_exist: bool = True) -> Path:
    tid = _validate_template_id(template_id)
    root = _get_templates_root(create=False)
    cand = (root / tid).resolve()
    if cand.parent != root or not cand.is_relative_to(root):
        raise ValueError(f"Invalid template_id path traversal: '{template_id}'")
    if must_exist and not (cand / "template.json").is_file():
        raise FileNotFoundError(f"Character template not found: '{tid}'")
    return cand


def _make_template_id(name: str, fallback_slug: str = "") -> str:
    seed_str = fallback_slug or name or "char"
    slug = re.sub(r"[^0-9A-Za-z_-]+", "_", seed_str).strip("_-").lower()[:32]
    if not slug or not slug[0].isalnum():
        slug = "tpl"
    return f"{slug}_{uuid.uuid4().hex[:6]}"


def _normalize_tags(raw: Any) -> list[str]:
    if isinstance(raw, str):
        items = re.split(r"[,，;；\n]+", raw)
    elif isinstance(raw, (list, tuple, set)):
        items = [str(x) for x in raw]
    else:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for it in items:
        clean = it.strip()
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            out.append(clean)
    return out


def _normalize_slots(raw: Any, base: dict[str, str] | None = None) -> dict[str, str]:
    out = {k: str((base or {}).get(k) or "") for k in SLOT_KEYS}
    if isinstance(base, dict):
        for bk, bv in base.items():
            if bk not in out and bv is not None and str(bv).strip():
                out[str(bk)] = str(bv)
    if isinstance(raw, dict):
        for k, v in raw.items():
            if v is not None:
                if k in SLOT_KEYS or str(v).strip():
                    out[str(k)] = str(v)
    return out


def _normalize_loras(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        try:
            strength = float(item.get("strength", 0.7))
        except Exception:
            strength = 0.7
        entry: dict[str, Any] = {
            "name": name,
            "strength": round(max(-2.0, min(2.0, strength)), 3),
            "enabled": bool(item.get("enabled", True)),
        }
        if item.get("trigger"):
            entry["trigger"] = str(item["trigger"])
        out.append(entry)
    return out


def _normalize_generation_params(
    raw: dict[str, Any] | None,
    base: dict[str, Any] | None = None,
) -> dict[str, Any]:
    merged: dict[str, Any] = {**(base or {}), **(raw if isinstance(raw, dict) else {})}
    raw_model = str(merged.get("model") or "").strip()
    provider = coerce_provider_id(
        merged.get("provider") or "comfyui",
        {
            "api_key": merged.get("api_key"),
            "base_url": merged.get("base_url"),
            "model": raw_model,
        },
    )
    raw_arch = str(merged.get("architecture") or "").strip()
    architecture = _infer_architecture(provider, raw_model, raw_arch or ("moss_image" if provider == "comfyui" else ""))
    baseline = _default_comfy_baseline(architecture, raw_model)

    api_type = str(merged.get("api_type") or "nano_banana").strip().lower()
    if api_type not in ("nano_banana", "openai_compat"):
        api_type = "nano_banana"

    default_model = (
        DEFAULT_MOSS_MODEL
        if (provider == "comfyui" and architecture == "moss_image")
        else (
            DEFAULT_ANIMA_MODEL
            if provider == "comfyui"
            else ("gpt-image-1" if api_type == "openai_compat" else "gemini-3.1-flash-image")
        )
    )
    model = raw_model or default_model
    if provider == "comfyui" and model.startswith(("gemini-", "gpt-", "dall-e", "agy-")):
        model = default_model

    clip_device = str(merged.get("clip_device") or baseline["clip_device"]).strip().lower()
    if clip_device not in ("default", "cpu"):
        clip_device = "default"

    try:
        steps = max(1, min(100, int(merged.get("steps") or baseline["steps"])))
    except Exception:
        steps = int(baseline["steps"])
    try:
        cfg = max(0.5, min(30.0, float(merged.get("cfg") or baseline["cfg"])))
    except Exception:
        cfg = float(baseline["cfg"])
    try:
        seed = int(merged["seed"]) if merged.get("seed") is not None and str(merged["seed"]).strip() != "" else -1
    except Exception:
        seed = -1
    try:
        width = max(256, min(2048, int(merged.get("width") or 1264)))
    except Exception:
        width = 1264
    try:
        height = max(256, min(2048, int(merged.get("height") or 848)))
    except Exception:
        height = 848

    flow_shift_raw = merged.get("flow_shift")
    if flow_shift_raw is not None and str(flow_shift_raw).strip() != "":
        try:
            flow_shift: float | None = float(flow_shift_raw)
        except Exception:
            flow_shift = DEFAULT_MOSS_SETTINGS["flow_shift"] if architecture == "moss_image" else None
    else:
        flow_shift = DEFAULT_MOSS_SETTINGS["flow_shift"] if architecture == "moss_image" else None

    try:
        moss_charref_strength = float(
            merged.get("moss_charref_strength")
            if merged.get("moss_charref_strength") is not None
            else DEFAULT_MOSS_SETTINGS["moss_charref_strength"]
        )
    except Exception:
        moss_charref_strength = float(DEFAULT_MOSS_SETTINGS["moss_charref_strength"])

    return {
        "provider": provider,
        "architecture": architecture,
        "model": model,
        "clip_name": str(merged.get("clip_name") or baseline["clip_name"]),
        "clip_device": clip_device,
        "vae_name": str(merged.get("vae_name") or baseline["vae_name"]),
        "vae_tiled": bool(merged.get("vae_tiled", baseline["vae_tiled"])),
        "steps": steps,
        "cfg": cfg,
        "sampler_name": str(merged.get("sampler_name") or baseline["sampler_name"]),
        "scheduler": str(merged.get("scheduler") or baseline["scheduler"]),
        "flow_shift": flow_shift,
        "seed": seed,
        "width": width,
        "height": height,
        "loras": _normalize_loras(merged.get("loras")),
        "moss_charref_lora": str(
            merged.get("moss_charref_lora")
            if merged.get("moss_charref_lora") is not None
            else DEFAULT_MOSS_SETTINGS["moss_charref_lora"]
        ),
        "moss_charref_strength": round(max(0.0, min(2.0, moss_charref_strength)), 3),
        "prompt_natural": str(merged.get("prompt_natural") or ""),
        "negative_prompt": str(merged.get("negative_prompt") or ""),
        "api_type": api_type,
        "base_url": str(merged.get("base_url") or ""),
        "protocol": str(merged.get("protocol") or "interactions"),
    }


def _normalize_image_kind(raw: Any) -> str:
    k = str(raw or "other").strip().lower()
    return k if k in VALID_IMAGE_KINDS else "other"


def _save_template_json(tpl_dir: Path, data: dict[str, Any]) -> None:
    """Persist template.json atomically (strips transient computed URL & lint fields before writing)."""
    to_save = {k: v for k, v in data.items() if k not in ("primary_image_url", "images_count", "drift_warnings")}
    imgs_clean: list[dict[str, Any]] = []
    for img in to_save.get("reference_images") or []:
        if isinstance(img, dict):
            imgs_clean.append({k: v for k, v in img.items() if k != "url"})
    to_save["reference_images"] = imgs_clean
    atomic_write_bytes(
        tpl_dir / "template.json",
        json.dumps(to_save, ensure_ascii=False, indent=2).encode("utf-8"),
    )


def _enrich_template(data: dict[str, Any], tpl_dir: Path) -> dict[str, Any]:
    """Attach live cache-busted image URLs and `primary_image_url` to a template dict."""
    tid = str(data.get("id") or tpl_dir.name)
    images_dir = tpl_dir / "images"
    enriched_imgs: list[dict[str, Any]] = []
    primary_url = ""

    for raw_img in data.get("reference_images") or []:
        if not isinstance(raw_img, dict):
            continue
        item = dict(raw_img)
        fname = str(item.get("filename") or "")
        img_path = (images_dir / fname) if fname else None
        if img_path is not None and img_path.is_file():
            mtime_ms = int(img_path.stat().st_mtime * 1000)
            url = f"/api/workbench/character-templates/{tid}/images/{fname}?t={mtime_ms}"
        else:
            url = ""
        item["url"] = url
        enriched_imgs.append(item)
        if item.get("is_primary") and url and not primary_url:
            primary_url = url

    if not primary_url:
        for item in enriched_imgs:
            if item.get("url"):
                primary_url = str(item["url"])
                break

    out = dict(data)
    out["id"] = tid
    out["tags"] = _normalize_tags(out.get("tags"))
    out["slots"] = _normalize_slots(out.get("slots"))
    out["consistency_notes"] = str(out.get("consistency_notes") or "")
    out["state_variants"] = dict(out.get("state_variants") or {}) if isinstance(out.get("state_variants"), dict) else {}
    out["generation_params"] = _normalize_generation_params(out.get("generation_params"))
    out["reference_images"] = enriched_imgs
    out["primary_image_url"] = primary_url
    out["images_count"] = len(enriched_imgs)
    out["lora_name"] = str(out.get("lora_name") or "")
    out["lora_strength"] = float(out.get("lora_strength") if out.get("lora_strength") is not None else 0.75)
    out["lora_trigger"] = str(out.get("lora_trigger") or "")
    out["source_project_id"] = str(out.get("source_project_id") or "")
    out["source_character_id"] = str(out.get("source_character_id") or "")
    out["drift_warnings"] = audit_character_design_drift_risk(out)
    return out


def _open_and_normalize_rgb(img_bytes: bytes) -> Image.Image:
    """Validate PIL image bytes and normalize to clean RGB (compositing transparency onto white)."""
    if not img_bytes:
        raise ValueError("Empty image payload")
    try:
        raw_im = Image.open(io.BytesIO(img_bytes))
        raw_im.load()
    except Exception as exc:
        raise ValueError(f"Invalid image file: {exc}") from exc
    if raw_im.mode in ("RGBA", "LA") or (raw_im.mode == "P" and "transparency" in raw_im.info):
        rgba = raw_im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return raw_im.convert("RGB")


def _store_image_in_template_dir(
    tpl_dir: Path,
    img_bytes: bytes,
    *,
    kind: str = "costume",
    label: str = "",
    is_primary: bool = False,
) -> dict[str, Any]:
    im = _open_and_normalize_rgb(img_bytes)
    norm_kind = _normalize_image_kind(kind)
    img_id = f"img_{uuid.uuid4().hex[:8]}"
    filename = f"{norm_kind}_{img_id}.png"
    images_dir = tpl_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    dest = images_dir / filename
    atomic_save_image(im, dest, fmt="PNG")
    return {
        "id": img_id,
        "kind": norm_kind,
        "label": str(label or "").strip() or IMAGE_KIND_DEFAULT_LABELS.get(norm_kind, "参考图"),
        "filename": filename,
        "is_primary": bool(is_primary),
        "width": int(im.width),
        "height": int(im.height),
        "created_at": _now_iso(),
    }


# ============================================================================
# Prompt Compiler for Character Templates (Turnaround / Costume / Expression / Variant)
# ============================================================================

def compile_template_prompt(
    template: dict[str, Any],
    *,
    image_kind: str = "turnaround",
    custom_instruction: str = "",
) -> dict[str, Any]:
    """Compile rich natural-language + Danbooru + negative prompts directly from template slots & consistency_notes."""
    kind = _normalize_image_kind(image_kind)
    name = str(template.get("name") or "character").strip()
    gender_tag = str(template.get("gender_tag") or "1girl").strip() or "1girl"
    age = str(template.get("age_appearance") or "").strip()
    slots = _normalize_slots(template.get("slots"))
    notes = str(template.get("consistency_notes") or "").strip()
    trigger = str(template.get("lora_trigger") or "").strip()
    extra = str(custom_instruction or "").strip()

    gender_natural = (
        "anime girl / young woman"
        if gender_tag == "1girl"
        else ("anime boy / young man" if gender_tag == "1boy" else "anime character")
    )
    identity_lead = f"{name} ({age}, {gender_natural})" if age else f"{name} ({gender_natural})"

    feature_parts: list[str] = []
    if slots["head"]:
        feature_parts.append(f"Head & hair: {slots['head']}")
    if slots["signature_anchor"]:
        feature_parts.append(f"Signature anchor: {slots['signature_anchor']}")
    if kind != "expression":
        if slots["upper"]:
            feature_parts.append(f"Upper attire: {slots['upper']}")
        if slots["lower"]:
            feature_parts.append(f"Lower attire & footwear: {slots['lower']}")
    if slots["canonical_palette"]:
        feature_parts.append(f"Canonical color palette lock: {slots['canonical_palette']}")
    if slots["monochrome_translation"]:
        feature_parts.append(f"Monochrome/ink translation: {slots['monochrome_translation']}")

    features_block = "; ".join(feature_parts)
    notes_clause = f" Strict consistency notes (MUST follow verbatim): {notes}." if notes else ""
    extra_clause = f" Specific modification / focus: {extra}." if extra else ""
    trigger_prefix = f"{trigger}, " if trigger else ""

    if kind == "turnaround":
        rec_w, rec_h = 1264, 848
        sheet_lead = (
            f"Professional 3-view full-body character turnaround model sheet of {identity_lead} on a clean plain white studio background. "
            "Show 3 consistent full-body standing views side by side at identical height and proportions: "
            "left = front full-body standing neutral view; "
            "center = side profile full-body standing view; "
            "right = back full-body standing view (clearly showing rear hair silhouette, back of outfit, and shoes)."
        )
        dan_view_tags = "character sheet, character turnaround, multiple views, three views, full body, front view, side profile, back view, standing, simple white background"
        neg_parts = [
            "low quality",
            "worst quality",
            "blurry",
            "text",
            "labels",
            "watermark",
            "speech bubble",
            "color swatches",
            "cropped feet",
            "inconsistent face",
            "inconsistent outfit",
            "busy background",
            "extra limbs",
        ]
    elif kind == "costume":
        rec_w, rec_h = 1264, 848
        sheet_lead = (
            f"Professional costume & outfit design reference sheet of {identity_lead} on a clean plain white studio background. "
            "Show front and back full-body standing views highlighting clothing silhouette, collar, fabric folds, trim details, accessories, and footwear cleanly while keeping the exact same face and hair."
        )
        dan_view_tags = "costume reference sheet, outfit design, character sheet, full body, front view, back view, detailed clothing, simple white background"
        neg_parts = [
            "low quality",
            "worst quality",
            "blurry",
            "text",
            "labels",
            "watermark",
            "speech bubble",
            "different face",
            "wrong hair",
            "busy background",
        ]
    elif kind == "expression":
        rec_w, rec_h = 1264, 848
        sheet_lead = (
            f"Professional character facial expression reference sheet of {identity_lead} on a clean plain white studio background. "
            "Arrange 6 consistent head-and-shoulders bust portraits in a neat 2x3 grid showing: "
            "neutral calm, gentle smile, surprised, determined/angry, sad, and shy/blushing expressions, "
            "preserving exact eye shape, hair cut, bangs, and head accessories across all 6 portraits."
        )
        dan_view_tags = "expression sheet, multiple expressions, 6 views, portrait, upper body, detailed face, consistent character, simple white background"
        neg_parts = [
            "low quality",
            "worst quality",
            "blurry",
            "text",
            "labels",
            "watermark",
            "speech bubble",
            "different person",
            "inconsistent hair",
            "busy background",
            "back view",
            "from behind",
        ]
    elif kind == "state_variant":
        rec_w, rec_h = 1264, 848
        sheet_lead = (
            f"Professional alternate state / outfit character reference sheet of {identity_lead} on a clean plain white studio background. "
            "Preserve the character's exact facial features, eye color, hair silhouette, and proportions while depicting this alternate state/costume clearly in front and 3/4 views."
        )
        dan_view_tags = "character sheet, alternate costume, multiple views, full body, front view, three-quarter view, consistent face, simple white background"
        neg_parts = [
            "low quality",
            "worst quality",
            "blurry",
            "text",
            "labels",
            "watermark",
            "speech bubble",
            "different face",
            "inconsistent identity",
            "busy background",
        ]
    else:
        rec_w, rec_h = 1024, 1024
        sheet_lead = (
            f"Clean studio character design illustration of {identity_lead} on a clean neutral studio background, "
            "crisp linework and faithful proportions."
        )
        dan_view_tags = "solo, character design, clean studio illustration, simple background"
        neg_parts = [
            "low quality",
            "worst quality",
            "blurry",
            "text",
            "watermark",
            "speech bubble",
            "extra limbs",
        ]

    prompt_natural = (
        f"{trigger_prefix}{sheet_lead}"
        + (f" Anchored character design details: {features_block}." if features_block else "")
        + notes_clause
        + extra_clause
        + " Clean crisp linework, exact proportions and consistent design across views; leave background completely free of text, labels, color swatches, speech bubbles, or watermarks."
    ).strip()

    dan_chunks: list[str] = ["masterpiece, best quality, newest, highres", gender_tag, dan_view_tags]
    if trigger:
        dan_chunks.append(trigger)
    for k in ("head", "signature_anchor"):
        if slots[k]:
            dan_chunks.append(slots[k])
    if kind != "expression":
        for k in ("upper", "lower"):
            if slots[k]:
                dan_chunks.append(slots[k])
    if slots["canonical_palette"]:
        dan_chunks.append(slots["canonical_palette"])
    if extra:
        dan_chunks.append(extra)
    if notes:
        dan_chunks.append(notes[:260])
    dan_chunks.append("no text, no labels, no watermark")
    prompt_danbooru = ", ".join(c.strip().strip(",") for c in dan_chunks if c and c.strip())
    negative_prompt = ", ".join(neg_parts)

    return {
        "prompt_natural": prompt_natural,
        "prompt_danbooru": prompt_danbooru,
        "negative_prompt": negative_prompt,
        "recommended_width": rec_w,
        "recommended_height": rec_h,
    }


# ============================================================================
# Core CRUD + Reference Image Operations
# ============================================================================

def _build_template_search_haystack(tpl: dict[str, Any]) -> str:
    """Build full lowercased searchable haystack covering identity, slots, notes, ref images, and model/LoRA params."""
    parts: list[str] = [
        str(tpl.get("name") or ""),
        str(tpl.get("id") or ""),
        str(tpl.get("source_character_id") or ""),
        str(tpl.get("character_id") or ""),
        str(tpl.get("source_project_id") or ""),
        str(tpl.get("role_summary") or ""),
        str(tpl.get("age_appearance") or ""),
        str(tpl.get("gender_tag") or ""),
        str(tpl.get("consistency_notes") or ""),
        str(tpl.get("lora_name") or ""),
        str(tpl.get("lora_trigger") or ""),
        " ".join(str(t) for t in (tpl.get("tags") or [])),
    ]
    slots = tpl.get("slots")
    if isinstance(slots, dict):
        for sk, sv in slots.items():
            parts.append(str(sk))
            parts.append(str(sv or ""))
    sv_map = tpl.get("state_variants")
    if isinstance(sv_map, dict):
        for k, v in sv_map.items():
            parts.append(str(k))
            parts.append(str(v or ""))
    for img in tpl.get("reference_images") or []:
        if isinstance(img, dict):
            parts.append(str(img.get("label") or ""))
            parts.append(str(img.get("notes") or ""))
            parts.append(str(img.get("kind") or ""))
            parts.append(IMAGE_KIND_DEFAULT_LABELS.get(str(img.get("kind") or ""), ""))
    gp = tpl.get("generation_params")
    if isinstance(gp, dict):
        for gk in ("provider", "architecture", "model", "prompt_natural", "positive_prompt", "moss_charref_lora", "api_type"):
            val = gp.get(gk)
            if val:
                parts.append(str(val))
        for lora in gp.get("loras") or []:
            if isinstance(lora, dict):
                parts.append(str(lora.get("name") or ""))
                parts.append(str(lora.get("trigger") or ""))
    return " ".join(p for p in parts if p).lower()


def search_character_templates(
    query: str = "",
    tag: str = "",
    tags: list[str] | str | None = None,
    tag_mode: str = "all",
) -> dict[str, Any]:
    """Scan `<root>/*/template.json`, compute global tag counts, and filter by multi-word AND query + single/multi tags."""
    root = _get_templates_root(create=False)
    if not root.is_dir():
        return {
            "templates": [],
            "matched_count": 0,
            "total_count": 0,
            "total": 0,
            "all_tags": [],
            "tags": [],
        }

    all_items: list[dict[str, Any]] = []
    tag_counts: dict[str, int] = {}
    tag_display: dict[str, str] = {}

    for child in root.iterdir():
        if not child.is_dir():
            continue
        tfile = child / "template.json"
        if not tfile.is_file():
            continue
        raw = _read_json(tfile)
        if not isinstance(raw, dict):
            continue
        tpl = _enrich_template(raw, child)
        all_items.append(tpl)
        seen_in_tpl: set[str] = set()
        for t in tpl.get("tags") or []:
            tl = str(t).strip().lower()
            if tl and tl not in seen_in_tpl:
                seen_in_tpl.add(tl)
                tag_counts[tl] = tag_counts.get(tl, 0) + 1
                tag_display.setdefault(tl, str(t).strip())

    all_items.sort(
        key=lambda x: (str(x.get("updated_at") or ""), str(x.get("created_at") or ""), str(x.get("id") or "")),
        reverse=True,
    )

    all_tags_ranked = [
        {"tag": tag_display[tl], "count": cnt}
        for tl, cnt in sorted(tag_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    # Combine `tag` and `tags` into deduplicated required lowercase filter tags
    filter_tags_raw: list[str] = []
    if str(tag or "").strip():
        filter_tags_raw.append(str(tag).strip())
    if tags is not None:
        filter_tags_raw.extend(_normalize_tags(tags))
    filter_tags_low = [t.lower() for t in _normalize_tags(filter_tags_raw)]

    eff_tag_mode = str(tag_mode or "all").strip().lower()
    if eff_tag_mode not in ("all", "any"):
        eff_tag_mode = "all"

    # Whitespace-tokenized multi-keyword AND query
    tokens = [tok.lower() for tok in re.split(r"\s+", str(query or "").strip()) if tok]

    matched: list[dict[str, Any]] = []
    for tpl in all_items:
        if filter_tags_low:
            tpl_tags_low = {str(t).strip().lower() for t in (tpl.get("tags") or []) if str(t).strip()}
            if eff_tag_mode == "any":
                if not any(ft in tpl_tags_low for ft in filter_tags_low):
                    continue
            else:
                if not all(ft in tpl_tags_low for ft in filter_tags_low):
                    continue
        if tokens:
            haystack = _build_template_search_haystack(tpl)
            if not all(tok in haystack for tok in tokens):
                continue
        matched.append(tpl)

    return {
        "templates": matched,
        "matched_count": len(matched),
        "total_count": len(all_items),
        "total": len(matched),
        "all_tags": all_tags_ranked,
        "tags": [x["tag"] for x in all_tags_ranked],
    }


def list_character_templates(
    query: str = "",
    tag: str = "",
    tags: list[str] | str | None = None,
    tag_mode: str = "all",
) -> list[dict[str, Any]]:
    """Return matching templates sorted newest-updated first."""
    return search_character_templates(query=query, tag=tag, tags=tags, tag_mode=tag_mode)["templates"]


def get_character_template(template_id: str) -> dict[str, Any]:
    tpl_dir = _resolve_template_dir(template_id, must_exist=True)
    raw = _read_json(tpl_dir / "template.json")
    if not isinstance(raw, dict):
        raise FileNotFoundError(f"Corrupt or missing template.json for '{template_id}'")
    return _enrich_template(raw, tpl_dir)


def create_character_template(
    payload: dict[str, Any],
    *,
    projects_dir: Path | None = None,
) -> dict[str, Any]:
    """Create a character template from scratch OR snapshot directly from an existing project character."""
    data = dict(payload or {})
    from_project_id = str(data.get("from_project_id") or "").strip()
    from_character_id = str(data.get("from_character_id") or "").strip()

    now = _now_iso()
    root = _get_templates_root(create=True)

    # Defaults for scratch creation
    name = str(data.get("name") or "").strip()
    tags = _normalize_tags(data.get("tags"))
    role_summary = str(data.get("role_summary") or "").strip()
    gender_tag = str(data.get("gender_tag") or "1girl").strip() or "1girl"
    age_appearance = str(data.get("age_appearance") or "").strip()
    slots = _normalize_slots(data.get("slots"))
    consistency_notes = str(data.get("consistency_notes") or "").strip()
    state_variants = dict(data.get("state_variants") or {}) if isinstance(data.get("state_variants"), dict) else {}
    gen_params_seed: dict[str, Any] = dict(data.get("generation_params") or {}) if isinstance(data.get("generation_params"), dict) else {}
    lora_name = str(data.get("lora_name") or "").strip()
    lora_strength = float(data.get("lora_strength") if data.get("lora_strength") is not None else 0.75)
    lora_trigger = str(data.get("lora_trigger") or "").strip()
    source_project_id = str(data.get("source_project_id") or from_project_id)
    source_character_id = str(data.get("source_character_id") or from_character_id)

    copied_images_plan: list[tuple[bytes, str, str, bool]] = []
    fallback_slug = ""

    if from_project_id and from_character_id:
        if projects_dir is None:
            raise ValueError("projects_dir is required when creating a template from an existing project character")
        pdir = _resolve_project_dir(projects_dir, from_project_id)
        manifest = _read_json(pdir / "manifest.json")
        if not isinstance(manifest, dict):
            raise FileNotFoundError(f"manifest.json not found in project '{from_project_id}'")
        wb_meta = load_workbench_meta(pdir)
        cfg = get_project_config(projects_dir, from_project_id)

        ch_raw = next(
            (c for c in (manifest.get("characters") or []) if isinstance(c, dict) and str(c.get("id") or "") == from_character_id),
            None,
        )
        if ch_raw is None:
            raise FileNotFoundError(f"Character '{from_character_id}' not found in project '{from_project_id}'")

        fallback_slug = from_character_id
        if not name:
            name = str(ch_raw.get("name") or from_character_id).strip()
        if not role_summary:
            role_summary = str(ch_raw.get("role_summary") or "").strip()
        if not data.get("gender_tag"):
            gender_tag = str(ch_raw.get("gender_tag") or "1girl").strip() or "1girl"
        if not age_appearance:
            age_appearance = str(ch_raw.get("age_appearance") or "").strip()

        proj_slots = _normalize_slots(ch_raw.get("slots"))
        slots = _normalize_slots(data.get("slots"), base=proj_slots)

        if not state_variants and isinstance(ch_raw.get("state_variants"), dict):
            state_variants = {str(k): str(v) for k, v in ch_raw["state_variants"].items()}

        if not lora_name:
            lora_name = str(ch_raw.get("lora_name") or "").strip()
        if data.get("lora_strength") is None and ch_raw.get("lora_strength") is not None:
            lora_strength = float(ch_raw["lora_strength"])
        if not lora_trigger:
            lora_trigger = str(ch_raw.get("lora_trigger") or "").strip()

        # Recover stored consistency_notes if previously saved/applied, or build a crisp consistency summary
        if not consistency_notes:
            meta_notes = (
                (wb_meta.get("character_consistency_notes") or {}).get(from_character_id)
                or ((manifest.get("metadata") or {}).get("character_consistency_notes") or {}).get(from_character_id)
                or ""
            )
            if str(meta_notes).strip():
                consistency_notes = str(meta_notes).strip()
            else:
                auto_notes: list[str] = []
                if age_appearance:
                    auto_notes.append(f"外观年龄定位：{age_appearance}")
                if slots["signature_anchor"]:
                    auto_notes.append(f"核心锚点：{slots['signature_anchor']}")
                if slots["canonical_palette"]:
                    auto_notes.append(f"锁定配色：{slots['canonical_palette']}")
                if slots["monochrome_translation"]:
                    auto_notes.append(f"黑白网点转译：{slots['monochrome_translation']}")
                if role_summary and not auto_notes:
                    auto_notes.append(role_summary)
                consistency_notes = "\n".join(auto_notes)

        # Auto-seed helpful tags when none explicitly supplied
        if not tags:
            auto_tags: list[str] = []
            if gender_tag == "1girl":
                auto_tags.append("女性角色")
            elif gender_tag == "1boy":
                auto_tags.append("男性角色")
            st_name = str((manifest.get("style") or {}).get("preset") or "").strip()
            if st_name:
                auto_tags.append(st_name)
            arch_tag = str((cfg.get("generation_defaults") or {}).get("architecture") or "").strip()
            if arch_tag:
                auto_tags.append(arch_tag)
            tags = _normalize_tags(auto_tags)

        # Snapshot full project generation_defaults (model, architecture, LoRAs & weights, steps, cfg, sampler, scheduler, flow_shift, moss_charref_lora, ...)
        proj_defs = cfg.get("generation_defaults") if isinstance(cfg.get("generation_defaults"), dict) else {}
        gen_params_seed = {
            "provider": proj_defs.get("provider", "comfyui"),
            "architecture": proj_defs.get("architecture", "moss_image"),
            "model": proj_defs.get("model", ""),
            "clip_name": proj_defs.get("clip_name", ""),
            "clip_device": proj_defs.get("clip_device", "default"),
            "vae_name": proj_defs.get("vae_name", ""),
            "vae_tiled": proj_defs.get("vae_tiled", False),
            "steps": proj_defs.get("steps"),
            "cfg": proj_defs.get("cfg"),
            "sampler_name": proj_defs.get("sampler_name"),
            "scheduler": proj_defs.get("scheduler"),
            "flow_shift": proj_defs.get("flow_shift"),
            "seed": -1,
            "width": 1264,
            "height": 848,
            "loras": list(proj_defs.get("loras") or []),
            "moss_charref_lora": proj_defs.get("moss_charref_lora"),
            "moss_charref_strength": proj_defs.get("moss_charref_strength"),
            "api_type": proj_defs.get("api_type", "nano_banana"),
            "base_url": proj_defs.get("base_url", ""),
            "protocol": proj_defs.get("protocol", "interactions"),
            **gen_params_seed,
        }

        # Copy primary character turnaround reference sheet if present
        primary_ref = resolve_project_asset(
            pdir,
            ch_raw.get("reference_sheet_path"),
            [pdir / "references" / f"ref_{from_character_id}.png"],
        )
        if primary_ref is not None and primary_ref.is_file():
            copied_images_plan.append((primary_ref.read_bytes(), "turnaround", "主三视图", True))

        # Copy all state_reference_paths (costume/state variants) if present
        sv_paths = ch_raw.get("state_reference_paths") if isinstance(ch_raw.get("state_reference_paths"), dict) else {}
        for sv_key, sv_raw_path in sv_paths.items():
            safe_sv = re.sub(r"[^0-9A-Za-z_-]+", "_", str(sv_key)).strip("_").lower()
            sv_asset = resolve_project_asset(
                pdir,
                str(sv_raw_path or ""),
                [pdir / "references" / f"ref_{from_character_id}_{safe_sv}.png"] if safe_sv else None,
            )
            if sv_asset is not None and sv_asset.is_file():
                is_first_img = len(copied_images_plan) == 0
                copied_images_plan.append((sv_asset.read_bytes(), "state_variant", str(sv_key), is_first_img))

    if not name:
        name = "新建人设模板"

    # Optional direct initial image data_url for scratch creation
    if isinstance(data.get("image_data_url"), str) and data["image_data_url"].strip():
        copied_images_plan.append(
            (
                _decode_data_url(data["image_data_url"]),
                _normalize_image_kind(data.get("image_kind") or "turnaround"),
                str(data.get("image_label") or "主三视图"),
                len(copied_images_plan) == 0,
            )
        )

    gen_params = _normalize_generation_params(gen_params_seed)
    tpl_id = _make_template_id(name, fallback_slug=fallback_slug)
    tpl_dir = (root / tpl_id).resolve()
    while tpl_dir.exists():
        tpl_id = _make_template_id(name, fallback_slug=fallback_slug)
        tpl_dir = (root / tpl_id).resolve()
    (tpl_dir / "images").mkdir(parents=True, exist_ok=True)

    tpl_record: dict[str, Any] = {
        "id": tpl_id,
        "name": name,
        "tags": tags,
        "role_summary": role_summary,
        "gender_tag": gender_tag,
        "age_appearance": age_appearance,
        "slots": slots,
        "consistency_notes": consistency_notes,
        "state_variants": state_variants,
        "reference_images": [],
        "generation_params": gen_params,
        "lora_name": lora_name,
        "lora_strength": lora_strength,
        "lora_trigger": lora_trigger,
        "source_project_id": source_project_id,
        "source_character_id": source_character_id,
        "created_at": now,
        "updated_at": now,
    }

    # Auto-compile initial consistency prompt if not explicitly supplied
    if not gen_params["prompt_natural"]:
        compiled = compile_template_prompt(tpl_record, image_kind="turnaround")
        tpl_record["generation_params"]["prompt_natural"] = compiled["prompt_natural"]
        if not tpl_record["generation_params"]["negative_prompt"]:
            tpl_record["generation_params"]["negative_prompt"] = compiled["negative_prompt"]

    # Materialize copied reference images inside `<tpl_dir>/images/`
    for img_bytes, img_kind, img_label, is_prim in copied_images_plan:
        try:
            img_entry = _store_image_in_template_dir(
                tpl_dir,
                img_bytes,
                kind=img_kind,
                label=img_label,
                is_primary=is_prim,
            )
            tpl_record["reference_images"].append(img_entry)
        except Exception:
            # Skip corrupted source images cleanly without aborting template save
            continue

    _save_template_json(tpl_dir, tpl_record)
    return _enrich_template(tpl_record, tpl_dir)


def update_character_template(template_id: str, patch: dict[str, Any]) -> dict[str, Any]:
    """Update metadata, layered slots, consistency_notes, state_variants, tags, and generation_params."""
    tpl_dir = _resolve_template_dir(template_id, must_exist=True)
    raw = _read_json(tpl_dir / "template.json")
    if not isinstance(raw, dict):
        raise FileNotFoundError(f"Character template not found: '{template_id}'")

    p = dict(patch or {})
    if p.get("name") is not None and str(p["name"]).strip():
        raw["name"] = str(p["name"]).strip()
    if "tags" in p and p["tags"] is not None:
        raw["tags"] = _normalize_tags(p["tags"])
    if "role_summary" in p and p["role_summary"] is not None:
        raw["role_summary"] = str(p["role_summary"])
    if "gender_tag" in p and p["gender_tag"] is not None and str(p["gender_tag"]).strip():
        raw["gender_tag"] = str(p["gender_tag"]).strip()
    if "age_appearance" in p and p["age_appearance"] is not None:
        raw["age_appearance"] = str(p["age_appearance"])
    if isinstance(p.get("slots"), dict):
        raw["slots"] = _normalize_slots(p["slots"], base=_normalize_slots(raw.get("slots")))
    if "consistency_notes" in p and p["consistency_notes"] is not None:
        raw["consistency_notes"] = str(p["consistency_notes"])
    if isinstance(p.get("state_variants"), dict):
        raw["state_variants"] = {str(k).strip(): str(v) for k, v in p["state_variants"].items() if str(k).strip()}
    if isinstance(p.get("generation_params"), dict):
        raw["generation_params"] = _normalize_generation_params(
            p["generation_params"],
            base=_normalize_generation_params(raw.get("generation_params")),
        )
    if "lora_name" in p and p["lora_name"] is not None:
        raw["lora_name"] = str(p["lora_name"]).strip()
    if "lora_strength" in p and p["lora_strength"] is not None:
        try:
            raw["lora_strength"] = round(max(-2.0, min(2.0, float(p["lora_strength"]))), 3)
        except Exception:
            pass
    if "lora_trigger" in p and p["lora_trigger"] is not None:
        raw["lora_trigger"] = str(p["lora_trigger"]).strip()

    raw["updated_at"] = _now_iso()
    _save_template_json(tpl_dir, raw)
    return _enrich_template(raw, tpl_dir)


def delete_character_template(template_id: str) -> dict[str, Any]:
    """Safely delete `<root>/<template_id>` with strict path traversal protection."""
    tpl_dir = _resolve_template_dir(template_id, must_exist=True)
    shutil.rmtree(tpl_dir)
    return {"ok": True, "deleted": template_id}


def add_template_reference_image(
    template_id: str,
    img_bytes: bytes,
    *,
    kind: str = "costume",
    label: str = "",
    set_primary: bool = False,
) -> dict[str, Any]:
    """Validate PIL image, save atomically into `<tpl_dir>/images/`, and update template metadata."""
    tpl_dir = _resolve_template_dir(template_id, must_exist=True)
    raw = _read_json(tpl_dir / "template.json")
    if not isinstance(raw, dict):
        raise FileNotFoundError(f"Character template not found: '{template_id}'")

    existing_imgs: list[dict[str, Any]] = [
        dict(x) for x in (raw.get("reference_images") or []) if isinstance(x, dict)
    ]
    make_primary = bool(set_primary) or len(existing_imgs) == 0
    if make_primary:
        for item in existing_imgs:
            item["is_primary"] = False

    new_entry = _store_image_in_template_dir(
        tpl_dir,
        img_bytes,
        kind=kind,
        label=label,
        is_primary=make_primary,
    )
    existing_imgs.append(new_entry)
    raw["reference_images"] = existing_imgs
    raw["updated_at"] = _now_iso()
    _save_template_json(tpl_dir, raw)

    enriched = _enrich_template(raw, tpl_dir)
    enriched_img = next((x for x in enriched["reference_images"] if x["id"] == new_entry["id"]), new_entry)
    return {"image": enriched_img, "template": enriched}


def delete_template_reference_image(template_id: str, image_id: str) -> dict[str, Any]:
    """Delete a reference image from a template and promote a new primary if needed."""
    tpl_dir = _resolve_template_dir(template_id, must_exist=True)
    raw = _read_json(tpl_dir / "template.json")
    if not isinstance(raw, dict):
        raise FileNotFoundError(f"Character template not found: '{template_id}'")

    imgs = [dict(x) for x in (raw.get("reference_images") or []) if isinstance(x, dict)]
    target = next((x for x in imgs if str(x.get("id") or "") == str(image_id)), None)
    if target is None:
        raise FileNotFoundError(f"Image '{image_id}' not found in template '{template_id}'")

    was_primary = bool(target.get("is_primary"))
    fname = str(target.get("filename") or "")
    if fname:
        images_dir = (tpl_dir / "images").resolve()
        fpath = (images_dir / Path(fname).name).resolve()
        if fpath.is_relative_to(images_dir) and fpath.is_file():
            fpath.unlink()

    remaining = [x for x in imgs if str(x.get("id") or "") != str(image_id)]
    if was_primary and remaining:
        turnaround = next((x for x in remaining if x.get("kind") == "turnaround"), None)
        (turnaround or remaining[0])["is_primary"] = True

    raw["reference_images"] = remaining
    raw["updated_at"] = _now_iso()
    _save_template_json(tpl_dir, raw)
    return _enrich_template(raw, tpl_dir)


def set_primary_template_image(template_id: str, image_id: str) -> dict[str, Any]:
    """Mark one reference image as the primary turnaround/identity reference for a template."""
    tpl_dir = _resolve_template_dir(template_id, must_exist=True)
    raw = _read_json(tpl_dir / "template.json")
    if not isinstance(raw, dict):
        raise FileNotFoundError(f"Character template not found: '{template_id}'")

    imgs = [dict(x) for x in (raw.get("reference_images") or []) if isinstance(x, dict)]
    if not any(str(x.get("id") or "") == str(image_id) for x in imgs):
        raise FileNotFoundError(f"Image '{image_id}' not found in template '{template_id}'")

    for item in imgs:
        item["is_primary"] = str(item.get("id") or "") == str(image_id)

    raw["reference_images"] = imgs
    raw["updated_at"] = _now_iso()
    _save_template_json(tpl_dir, raw)
    return _enrich_template(raw, tpl_dir)


def get_template_image_path(template_id: str, filename: str) -> Path:
    """Resolve a template image path strictly inside `<root>/<template_id>/images/`."""
    tpl_dir = _resolve_template_dir(template_id, must_exist=True)
    fname = str(filename or "").strip()
    if not fname or ".." in fname or "/" in fname or "\\" in fname or "\x00" in fname or Path(fname).name != fname:
        raise ValueError(f"Invalid image filename: '{filename}'")
    if Path(fname).suffix.lower() not in VALID_IMAGE_EXTS:
        raise ValueError(f"Unsupported image extension: '{filename}'")
    images_dir = (tpl_dir / "images").resolve()
    target = (images_dir / fname).resolve()
    if target.parent != images_dir or not target.is_relative_to(images_dir):
        raise ValueError(f"Image path traversal denied: '{filename}'")
    if not target.is_file():
        raise FileNotFoundError(f"Image not found: '{filename}'")
    return target


# ============================================================================
# Apply Template -> Target Manga Project
# ============================================================================

def _safe_slug(raw: str, default: str = "item") -> str:
    s = re.sub(r"[^0-9A-Za-z_-]+", "_", str(raw or "").strip()).strip("_-").lower()
    return s[:40] or default


def apply_template_to_project(
    projects_dir: Path,
    template_id: str,
    project_id: str,
    *,
    target_character_id: str = "",
    mode: str = "add",
    apply_generation_params: bool = False,
) -> dict[str, Any]:
    """Import a saved character template into a project (copying primary + secondary costume/variant refs & optional engine params)."""
    tpl_dir = _resolve_template_dir(template_id, must_exist=True)
    tpl = get_character_template(template_id)
    pdir = _resolve_project_dir(projects_dir, project_id)
    mpath = pdir / "manifest.json"
    manifest = _read_json(mpath)
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in project '{project_id}'")

    eff_mode = str(mode or "add").strip().lower()
    if eff_mode not in ("add", "overwrite"):
        raise ValueError(f"Unsupported apply mode '{mode}'. Use 'add' or 'overwrite'.")

    chars_list = manifest.get("characters")
    if not isinstance(chars_list, list):
        chars_list = []
        manifest["characters"] = chars_list

    existing_ids = {str(c.get("id") or "") for c in chars_list if isinstance(c, dict)}
    target_idx: int | None = None

    if eff_mode == "overwrite":
        req_cid = str(target_character_id or "").strip()
        if not req_cid:
            raise ValueError("target_character_id is required when mode='overwrite'")
        for idx, c in enumerate(chars_list):
            if isinstance(c, dict) and str(c.get("id") or "") == req_cid:
                target_idx = idx
                break
        if target_idx is None:
            raise FileNotFoundError(f"Character '{req_cid}' not found in project '{project_id}'")
        char_id = req_cid
    else:
        base_cid = str(target_character_id or "").strip()
        if not base_cid:
            slug_part = _safe_slug(tpl.get("source_character_id") or tpl.get("name") or tpl_id_base(template_id), "char")
            base_cid = slug_part if slug_part.startswith("char_") else f"char_{slug_part}"
        char_id = base_cid
        suffix = 2
        while char_id in existing_ids:
            char_id = f"{base_cid}_{suffix}"
            suffix += 1

    safe_cid = _safe_slug(char_id, "char")
    ref_dir = pdir / "references"
    ref_dir.mkdir(parents=True, exist_ok=True)

    # Copy primary reference image -> `<project>/references/ref_<char_id>.png`
    ref_imgs = list(tpl.get("reference_images") or [])
    primary_entry = next((x for x in ref_imgs if x.get("is_primary")), None) or (ref_imgs[0] if ref_imgs else None)
    copied_primary_path: str | None = None
    if primary_entry and primary_entry.get("filename"):
        src_p = tpl_dir / "images" / str(primary_entry["filename"])
        if src_p.is_file():
            dst_p = ref_dir / f"ref_{safe_cid}.png"
            atomic_write_bytes(dst_p, src_p.read_bytes())
            copied_primary_path = str(dst_p)

    # Copy secondary `costume` / `state_variant` images -> `<project>/references/ref_<char_id>_<safe_label>.png`
    prev_char = chars_list[target_idx] if (target_idx is not None and isinstance(chars_list[target_idx], dict)) else {}
    state_ref_paths: dict[str, str] = (
        dict(prev_char.get("state_reference_paths") or {})
        if isinstance(prev_char.get("state_reference_paths"), dict)
        else {}
    )
    state_variants: dict[str, str] = (
        dict(prev_char.get("state_variants") or {})
        if isinstance(prev_char.get("state_variants"), dict)
        else {}
    )
    for k, v in (tpl.get("state_variants") or {}).items():
        state_variants[str(k)] = str(v)

    used_state_keys: set[str] = set()
    for img_idx, img_item in enumerate(ref_imgs, start=1):
        if primary_entry is not None and img_item.get("id") == primary_entry.get("id"):
            continue
        if img_item.get("kind") not in ("costume", "state_variant"):
            continue
        fname = str(img_item.get("filename") or "")
        src_sec = tpl_dir / "images" / fname
        if not src_sec.is_file():
            continue
        raw_lbl = str(img_item.get("label") or "").strip()
        safe_lbl = _safe_slug(raw_lbl, f"{img_item.get('kind')}_{img_idx}")
        state_key = raw_lbl or safe_lbl
        if state_key in used_state_keys:
            state_key = f"{state_key}_{img_idx}"
            safe_lbl = f"{safe_lbl}_{img_idx}"
        used_state_keys.add(state_key)
        dst_sec = ref_dir / f"ref_{safe_cid}_{safe_lbl}.png"
        atomic_write_bytes(dst_sec, src_sec.read_bytes())
        state_ref_paths[state_key] = str(dst_sec)
        state_variants.setdefault(state_key, raw_lbl or f"{img_item.get('kind')} variant")

    # Merge slots + consistency_notes cleanly into the character bible
    slots_out = _normalize_slots(tpl.get("slots"))
    notes = str(tpl.get("consistency_notes") or "").strip()
    role_summary = str(tpl.get("role_summary") or "").strip()
    if notes:
        if role_summary and notes not in role_summary:
            role_summary = f"{role_summary}\n[一致性约束] {notes}"
        elif not role_summary:
            role_summary = notes
        if not slots_out["signature_anchor"]:
            slots_out["signature_anchor"] = notes[:240]

    char_entry: dict[str, Any] = {
        "id": char_id,
        "name": str(tpl.get("name") or char_id),
        "aliases": list(prev_char.get("aliases") or []) if isinstance(prev_char.get("aliases"), list) else [],
        "role_summary": role_summary,
        "gender_tag": str(tpl.get("gender_tag") or "1girl"),
        "age_appearance": str(tpl.get("age_appearance") or ""),
        "height_cm": prev_char.get("height_cm"),
        "slots": slots_out,
        "state_variants": state_variants,
        "state_palettes": dict(prev_char.get("state_palettes") or {}) if isinstance(prev_char.get("state_palettes"), dict) else {},
        "anime_anchor": str(prev_char.get("anime_anchor") or ""),
        "lora_name": str(tpl.get("lora_name") or ""),
        "lora_trigger": str(tpl.get("lora_trigger") or ""),
        "lora_strength": float(tpl.get("lora_strength") if tpl.get("lora_strength") is not None else 0.75),
        "reference_sheet_path": copied_primary_path or prev_char.get("reference_sheet_path"),
        "reference_sheet_id": prev_char.get("reference_sheet_id"),
        "state_reference_paths": state_ref_paths,
    }

    if target_idx is not None:
        chars_list[target_idx] = char_entry
    else:
        chars_list.append(char_entry)

    # Persist exact consistency_notes in manifest.metadata AND workbench_meta.json for lossless round-tripping
    meta = manifest.setdefault("metadata", {})
    if isinstance(meta, dict) and notes:
        cnotes_map = meta.setdefault("character_consistency_notes", {})
        if isinstance(cnotes_map, dict):
            cnotes_map[char_id] = notes

    _write_json(mpath, manifest)

    wb_meta = load_workbench_meta(pdir)
    if notes:
        wb_notes = wb_meta.setdefault("character_consistency_notes", {})
        if isinstance(wb_notes, dict):
            wb_notes[char_id] = notes
        _write_json(pdir / "workbench_meta.json", wb_meta)

    if apply_generation_params:
        gp = tpl.get("generation_params") if isinstance(tpl.get("generation_params"), dict) else {}
        gen_patch = {
            "provider": gp.get("provider", "comfyui"),
            "architecture": gp.get("architecture", "moss_image"),
            "model": gp.get("model", ""),
            "clip_name": gp.get("clip_name", ""),
            "clip_device": gp.get("clip_device", "default"),
            "vae_name": gp.get("vae_name", ""),
            "vae_tiled": gp.get("vae_tiled", False),
            "steps": gp.get("steps"),
            "cfg": gp.get("cfg"),
            "sampler_name": gp.get("sampler_name"),
            "scheduler": gp.get("scheduler"),
            "flow_shift": gp.get("flow_shift"),
            "loras": list(gp.get("loras") or []),
            "moss_charref_lora": gp.get("moss_charref_lora"),
            "moss_charref_strength": gp.get("moss_charref_strength"),
            "api_type": gp.get("api_type", "nano_banana"),
            "base_url": gp.get("base_url", ""),
            "protocol": gp.get("protocol", "interactions"),
        }
        update_project_config(projects_dir, project_id, {"generation_defaults": gen_patch})

    updated_cfg = get_project_config(projects_dir, project_id)
    char_cfg = next((c for c in updated_cfg["characters"] if c["id"] == char_id), None)
    return {
        "ok": True,
        "template_id": template_id,
        "project_id": project_id,
        "character_id": char_id,
        "mode": eff_mode,
        "applied_generation_params": bool(apply_generation_params),
        "character": char_cfg,
        "ref_url": (char_cfg or {}).get("ref_url") or (_file_url_for(pdir, Path(copied_primary_path)) if copied_primary_path else ""),
        "state_reference_paths": state_ref_paths,
        "project_config": updated_cfg,
    }


def tpl_id_base(template_id: str) -> str:
    return re.sub(r"_[0-9a-f]{6}$", "", str(template_id or "")) or "char"


# ============================================================================
# Live Regeneration Directly Inside Template Studio
# ============================================================================

async def regenerate_template_image(
    session: aiohttp.ClientSession,
    comfy_url: str,
    template_id: str,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a new reference image (turnaround / costume / expression / variant) using saved or overridden template params.

    When `use_primary_as_charref=True` and a primary image exists:
    - On ComfyUI `moss_image`: attaches primary image as a `character` reference so MOSS CharRef locks the exact face!
    - On External API: passes primary image in `reference_paths`!
    """
    tpl_dir = _resolve_template_dir(template_id, must_exist=True)
    p = dict(payload or {})

    # Persist inline metadata/slots/notes/generation_params edits if provided
    inline_patch: dict[str, Any] = {}
    for field in ("name", "tags", "role_summary", "gender_tag", "age_appearance", "slots", "consistency_notes", "state_variants", "lora_name", "lora_strength", "lora_trigger"):
        if field in p and p[field] is not None:
            inline_patch[field] = p[field]
    gp_override: dict[str, Any] = dict(p.get("generation_params") or {}) if isinstance(p.get("generation_params"), dict) else {}
    for top_gp_key in (
        "provider", "architecture", "model", "clip_name", "clip_device", "vae_name", "vae_tiled",
        "steps", "cfg", "sampler_name", "scheduler", "flow_shift", "seed", "width", "height",
        "loras", "moss_charref_lora", "moss_charref_strength", "prompt_natural", "negative_prompt",
        "api_type", "base_url", "protocol",
    ):
        if top_gp_key in p and p[top_gp_key] is not None:
            gp_override[top_gp_key] = p[top_gp_key]
    if gp_override:
        inline_patch["generation_params"] = gp_override
    if inline_patch:
        tpl = update_character_template(template_id, inline_patch)
    else:
        tpl = get_character_template(template_id)

    gp = dict(tpl["generation_params"])
    image_kind = _normalize_image_kind(p.get("image_kind") or "turnaround")
    custom_instruction = str(p.get("custom_instruction") or "").strip()
    label = str(p.get("label") or "").strip() or IMAGE_KIND_DEFAULT_LABELS.get(image_kind, "参考图")
    set_primary = bool(p.get("set_primary", False)) or len(tpl.get("reference_images") or []) == 0
    use_primary_as_charref = bool(p.get("use_primary_as_charref", False))

    compiled = compile_template_prompt(tpl, image_kind=image_kind, custom_instruction=custom_instruction)
    prompt_natural = str(p.get("prompt_natural") or gp.get("prompt_natural") or "").strip()
    if not prompt_natural or (custom_instruction and not p.get("prompt_natural")):
        prompt_natural = compiled["prompt_natural"]
    prompt_danbooru = str(p.get("prompt_danbooru") or compiled["prompt_danbooru"]).strip()
    negative_prompt = str(p.get("negative_prompt") or gp.get("negative_prompt") or compiled["negative_prompt"]).strip()

    # For turnaround sheets, strip 'back view'/'from behind' from negative prompt so 3-view back view renders cleanly
    if image_kind == "turnaround":
        neg_tokens = [tok.strip() for tok in negative_prompt.split(",") if tok.strip()]
        negative_prompt = ", ".join(tok for tok in neg_tokens if tok.lower() not in ("back view", "from behind"))

    width = int(p.get("width") or gp.get("width") or compiled["recommended_width"])
    height = int(p.get("height") or gp.get("height") or compiled["recommended_height"])
    seed_in = p["seed"] if ("seed" in p and p["seed"] is not None and str(p["seed"]).strip() != "") else gp.get("seed", -1)
    try:
        seed = int(seed_in)
    except Exception:
        seed = -1

    provider = coerce_provider_id(gp.get("provider"), gp)
    loras_list: list[dict[str, Any]] = [dict(l) for l in (gp.get("loras") or []) if isinstance(l, dict)]
    char_lora = str(tpl.get("lora_name") or "").strip()
    if char_lora and not any(str(l.get("name") or "").lower() == char_lora.lower() for l in loras_list):
        loras_list.append(
            {
                "name": char_lora,
                "strength": float(tpl.get("lora_strength") if tpl.get("lora_strength") is not None else 0.75),
                "enabled": True,
                "trigger": str(tpl.get("lora_trigger") or ""),
            }
        )

    # Locate primary image on disk when use_primary_as_charref=True
    references: list[dict[str, Any]] = []
    reference_paths: list[str] = []
    if use_primary_as_charref:
        imgs = list(tpl.get("reference_images") or [])
        prim = next((x for x in imgs if x.get("is_primary")), None) or (imgs[0] if imgs else None)
        if prim and prim.get("filename"):
            prim_path = (tpl_dir / "images" / str(prim["filename"])).resolve()
            if prim_path.is_file():
                references.append({"name": tpl["name"], "role": "character", "path": str(prim_path)})
                reference_paths.append(str(prim_path))

    gen_params: dict[str, Any] = {
        **gp,
        "provider": provider,
        "mode": "t2i",
        "width": width,
        "height": height,
        "seed": seed,
        "loras": loras_list,
        "prompt_natural": prompt_natural,
        "prompt_danbooru": prompt_danbooru,
        "negative_prompt": negative_prompt,
        "references": references,
        "api_key": str(p.get("api_key") or ""),
    }

    if provider == "external_api":
        raw_bytes, actual_seed = await run_external_api_generation(
            session,
            gen_params,
            reference_paths=reference_paths or None,
        )
    else:
        raw_bytes, actual_seed = await run_comfyui_generation(
            session,
            str(p.get("comfy_url") or comfy_url),
            gen_params,
        )

    added = add_template_reference_image(
        template_id,
        raw_bytes,
        kind=image_kind,
        label=label,
        set_primary=set_primary,
    )
    updated_tpl = update_character_template(
        template_id,
        {
            "generation_params": {
                "seed": actual_seed,
                "width": width,
                "height": height,
                "prompt_natural": prompt_natural,
                "negative_prompt": negative_prompt,
            }
        },
    )
    final_img = next((x for x in updated_tpl["reference_images"] if x["id"] == added["image"]["id"]), added["image"])
    return {
        "status": "done",
        "template_id": template_id,
        "provider": provider,
        "model": gen_params.get("model", ""),
        "seed": actual_seed,
        "used_primary_as_charref": bool(references),
        "image": final_img,
        "template": updated_tpl,
    }
