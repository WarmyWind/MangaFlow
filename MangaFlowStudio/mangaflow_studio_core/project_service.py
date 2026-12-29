"""MangaFlow project discovery, relocated-asset resolution, per-panel generation-params inspection, live previews, and save/export."""

from __future__ import annotations

import base64
import io
import json
import re
import shutil
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from .lettering_export import (
    _windows_safe_replace,
    atomic_save_image,
    atomic_write_bytes,
    export_pages_to_cbz,
    export_pages_to_pdf,
    export_pages_to_webtoon_strip,
    render_scene_page_image,
)

_PROJECT_IO_LOCKS_GUARD = threading.Lock()
_PROJECT_IO_LOCKS: dict[str, threading.RLock] = {}


def get_project_io_lock(project_id: str) -> threading.RLock:
    """Return a per-project lock serializing image postprocess & PDF compose/export safely."""
    with _PROJECT_IO_LOCKS_GUARD:
        lock = _PROJECT_IO_LOCKS.get(project_id)
        if lock is None:
            lock = threading.RLock()
            _PROJECT_IO_LOCKS[project_id] = lock
        return lock

DEFAULT_ANIMA_MODEL = "oneObsessionBranch_matureAnimaV1.safetensors"
DEFAULT_MOSS_MODEL = "moss_image_sft_int8_convrot.safetensors"
VALID_COMFY_ARCHS = ("anima", "moss_image", "sdxl", "flux", "custom")

DEFAULT_MOSS_SETTINGS: dict[str, Any] = {
    "flow_shift": 5.0,
    "moss_use_json_layout": True,
    "moss_skip_neg_layer": 22,
    "moss_kv_cache": True,
    "moss_charref_lora": "moss_image_charref_v2.safetensors",
    "moss_charref_strength": 0.90,
    "moss_image_strength": 1.0,
    "moss_charref_crop_single_view": True,
    "moss_depth_control_lora": "moss_image_color_depth_control.safetensors",
    "moss_depth_control_strength": 0.72,
    "moss_depth_control_end": 0.62,
    "moss_edit_lora": "moss_image_edit_lora_rank_64_bf16.safetensors",
    "moss_edit_strength": 0.90,
    "moss_clean_source_bubbles": True,
    "moss_edit_node_mode": "auto",
    "moss_edit_format": "auto",
}

DEFAULT_BG_DEDETAIL_SETTINGS: dict[str, Any] = {
    "bg_dedetail_enabled": False,
    "bg_dedetail_denoise": 0.68,
    "bg_dedetail_tweaker_lora": r"MOSS\Style\moss_context_detaile_tweaker_20261018_rank2.safetensors",
    "bg_dedetail_tweaker_strength": -0.95,
    "bg_dedetail_style_lora": r"MOSS\Style\dayama_MOSS_LoKr_v2.safetensors",
    "bg_dedetail_style_strength": 0.50,
    "bg_dedetail_fg_expand": 8,
    "bg_dedetail_feather": 6.0,
    "bg_dedetail_steps": 18,
    "bg_dedetail_cfg": 2.4,
    "bg_dedetail_prompt": "",
}


def _read_json(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _write_json(path: Path, data: Any) -> None:
    atomic_write_bytes(path, json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"))


def normalize_legacy_manifest_dict(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize legacy or partial `manifest.json` dicts before Pydantic validation.

    Fixes crashes on legacy/external manifests where:
      - `characters[i].slots` is omitted or stored under `visual_slots` (prevents `characters.0.slots Field required`)
      - `characters[i].gender_tag` is omitted or stored under `gender_token`
      - `source_story` is omitted or stored under `source_text` / `story_text`
      - `locations[i].reference_sheet_paths` is missing or null
    """
    import copy

    if not isinstance(raw, dict):
        return {}
    data = copy.deepcopy(raw)

    # 0. Hydrate missing style.color_mode from known style preset so Pydantic defaults never coerce color presets to monochrome
    raw_style = data.get("style")
    if isinstance(raw_style, dict) and raw_style.get("preset") and not raw_style.get("color_mode"):
        try:
            from mangaflow.core.styles import STYLE_PRESETS

            preset_spec = STYLE_PRESETS.get(str(raw_style.get("preset")))
            if isinstance(preset_spec, dict) and preset_spec.get("color_mode") is not None:
                cm = preset_spec["color_mode"]
                raw_style = dict(raw_style)
                raw_style["color_mode"] = cm.value if hasattr(cm, "value") else str(cm)
                data["style"] = raw_style
        except Exception:
            pass

    # 1. Story text fallback (`source_text` / `story_text` -> `source_story`)
    if not str(data.get("source_story") or "").strip():
        fallback_story = str(data.get("source_text") or data.get("story_text") or "").strip()
        if fallback_story:
            data["source_story"] = fallback_story

    # 2. Characters normalization (`visual_slots` -> `slots`, ensure `slots.head`, `gender_token` -> `gender_tag`)
    raw_chars = data.get("characters")
    if isinstance(raw_chars, list):
        norm_chars: list[dict[str, Any]] = []
        for idx, ch in enumerate(raw_chars):
            if not isinstance(ch, dict):
                continue
            item = dict(ch)
            item["id"] = str(item.get("id") or f"char_{idx + 1}").strip()
            item["name"] = str(item.get("name") or item["id"]).strip()
            if not str(item.get("gender_tag") or "").strip():
                gt = str(item.get("gender_token") or "").strip()
                if gt:
                    item["gender_tag"] = gt
            raw_slots = item.get("slots")
            if not isinstance(raw_slots, dict):
                raw_slots = item.get("visual_slots") if isinstance(item.get("visual_slots"), dict) else {}
            clean_slots = {
                "head": "",
                "upper": "",
                "lower": "",
                "signature_anchor": "",
                "monochrome_translation": "",
                "canonical_palette": "",
            }
            for sk, sv in raw_slots.items():
                if sv is not None:
                    clean_slots[str(sk)] = str(sv)
            item["slots"] = clean_slots
            if not isinstance(item.get("state_variants"), dict):
                item["state_variants"] = {}
            if not isinstance(item.get("state_reference_paths"), dict):
                item["state_reference_paths"] = {}
            norm_chars.append(item)
        data["characters"] = norm_chars

    # 3. Locations normalization
    raw_locs = data.get("locations")
    if isinstance(raw_locs, list):
        norm_locs: list[dict[str, Any]] = []
        for idx, loc in enumerate(raw_locs):
            if not isinstance(loc, dict):
                continue
            item = dict(loc)
            item["id"] = str(item.get("id") or f"loc_{idx + 1}").strip()
            item["name"] = str(item.get("name") or item["id"]).strip()
            if not isinstance(item.get("reference_sheet_paths"), dict):
                item["reference_sheet_paths"] = {}
            norm_locs.append(item)
        data["locations"] = norm_locs

    return data


def load_normalized_manifest(project_dir: Path) -> Any:
    """Load `manifest.json`, normalize legacy/partial fields (`slots`, `visual_slots`, `gender_token`, `source_text`),
    and return a validated `ProjectManifest`."""
    from mangaflow.core.models import ProjectManifest

    raw = _read_json(project_dir / "manifest.json")
    if not isinstance(raw, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_dir.name}")
    return ProjectManifest.model_validate(normalize_legacy_manifest_dict(raw))


def resolve_project_asset(
    project_dir: Path,
    raw_path: str | None,
    fallback_candidates: list[Path] | None = None,
) -> Path | None:
    """Resolve an asset strictly INSIDE `project_dir`, transparently healing copied/relocated projects.

    Never returns a file outside `project_dir` (which would cause `_file_url_for` to fail with `""`).
    """
    pdir = project_dir.resolve()

    if raw_path:
        raw_str = str(raw_path).strip()
        if raw_str:
            # 1. Exact path inside project_dir
            try:
                cand = Path(raw_str)
                if not cand.is_absolute():
                    cand = (pdir / cand).resolve()
                else:
                    cand = cand.resolve()
                if cand.is_relative_to(pdir) and cand.is_file():
                    return cand
            except Exception:
                pass

            # 2. Relocated project: extract relative tail after common asset subdir names
            norm = raw_str.replace("\\", "/")
            for marker in ("/panels/", "/pages/", "/references/", "/history/", "/source_crops/", "/source_pages/", "/scene/"):
                idx = norm.lower().rfind(marker)
                if idx != -1:
                    rel_tail = norm[idx + 1 :]
                    rel_cand = (pdir / rel_tail).resolve()
                    if rel_cand.is_relative_to(pdir) and rel_cand.is_file():
                        return rel_cand

    # 3. Caller-supplied explicit fallback candidates inside project_dir
    for fb in fallback_candidates or []:
        try:
            cand = fb.resolve()
            if cand.is_relative_to(pdir) and cand.is_file():
                return cand
        except Exception:
            continue

    # 4. Last resort: basename lookup in standard subdirectories
    if raw_path:
        bname = Path(str(raw_path).replace("\\", "/")).name
        if bname:
            for sub in ("panels", "references", "pages", "source_crops", "source_pages"):
                cand = (pdir / sub / bname).resolve()
                if cand.is_relative_to(pdir) and cand.is_file():
                    return cand
    return None


def load_workbench_meta(project_dir: Path) -> dict[str, Any]:
    data = _read_json(project_dir / "workbench_meta.json")
    return data if isinstance(data, dict) else {"panels": {}, "defaults": {}}


def save_workbench_panel_params(
    project_dir: Path,
    panel_id: str,
    params: dict[str, Any],
    *,
    replace: bool = False,
) -> dict[str, Any]:
    with get_project_io_lock(project_dir.name):
        return _save_panel_params_locked(project_dir, panel_id, params, replace=replace)


def _save_panel_params_locked(
    project_dir: Path, panel_id: str, params: dict[str, Any], *, replace: bool,
) -> dict[str, Any]:
    meta = load_workbench_meta(project_dir)
    panels = meta.setdefault("panels", {})
    prev = {} if replace else (panels.get(panel_id) or {})
    merged = {**prev, **params, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    panels[panel_id] = merged
    _write_json(project_dir / "workbench_meta.json", meta)

    style_ov = dict(params.get("style_overrides")) if isinstance(params.get("style_overrides"), dict) else {}
    if "enable_pop_out" in params and params["enable_pop_out"] is not None:
        style_ov["enable_pop_out"] = bool(params["enable_pop_out"])
    if "bg_focus_strength" in params and params["bg_focus_strength"] is not None:
        style_ov["bg_focus_strength"] = max(0.0, min(1.0, float(params["bg_focus_strength"])))
    if style_ov:
        _apply_style_overrides_to_manifest(project_dir, style_ov)

    # Also sync prompt / seed / size directly back to manifest.json so Step 4 & Step 5 never diverge (QA-V2-R1-04)
    mpath = project_dir / "manifest.json"
    manifest = _read_json(mpath)
    if isinstance(manifest, dict):
        dirty = False
        for pg in manifest.get("pages") or []:
            for pnl in pg.get("panels") or []:
                if pnl.get("id") != panel_id:
                    continue
                for key in ("qa_score", "qa_feedback"):
                    if key in params:
                        pnl[key] = params[key]
                        dirty = True
                if "prompt_natural" in params and params["prompt_natural"] is not None:
                    pnl["prompt_natural"] = str(params["prompt_natural"])
                    dirty = True
                if "prompt_danbooru" in params and params["prompt_danbooru"] is not None:
                    pnl["prompt_danbooru"] = str(params["prompt_danbooru"])
                    dirty = True
                if "negative_prompt" in params and params["negative_prompt"] is not None:
                    pnl["negative_prompt"] = str(params["negative_prompt"])
                    dirty = True
                if "seed" in params and params["seed"] is not None:
                    try:
                        s_val = int(params["seed"])
                        if s_val >= 0:
                            pnl["seed"] = s_val
                            dirty = True
                    except Exception:
                        pass
                if params.get("width") and params.get("height"):
                    try:
                        pnl["gen_size"] = [int(params["width"]), int(params["height"])]
                        dirty = True
                    except Exception:
                        pass
        if dirty:
            _write_json(mpath, manifest)

    return merged


def _apply_style_overrides_to_manifest(project_dir: Path, style_overrides: dict[str, Any]) -> dict[str, Any]:
    mpath = project_dir / "manifest.json"
    manifest = _read_json(mpath)
    if not isinstance(manifest, dict):
        return {}
    style = manifest.setdefault("style", {})
    if "enable_pop_out" in style_overrides and style_overrides["enable_pop_out"] is not None:
        style["enable_pop_out"] = bool(style_overrides["enable_pop_out"])
    if "bg_focus_strength" in style_overrides and style_overrides["bg_focus_strength"] is not None:
        style["bg_focus_strength"] = round(max(0.0, min(1.0, float(style_overrides["bg_focus_strength"]))), 3)
    _write_json(mpath, manifest)
    return style


def update_project_style_overrides(
    projects_dir: Path,
    project_id: str,
    style_overrides: dict[str, Any],
) -> dict[str, Any]:
    pdir = _resolve_project_dir(projects_dir, project_id)
    updated_style = _apply_style_overrides_to_manifest(pdir, style_overrides)
    meta = load_workbench_meta(pdir)
    defaults = meta.setdefault("defaults", {})
    prev_ov = defaults.get("style_overrides") if isinstance(defaults.get("style_overrides"), dict) else {}
    defaults["style_overrides"] = {**prev_ov, **style_overrides}
    _write_json(pdir / "workbench_meta.json", meta)
    return {"project_id": project_id, "style": updated_style}


def _resolve_project_dir(projects_dir: Path, project_id: str) -> Path:
    base = projects_dir.resolve()
    cand = (base / project_id).resolve()
    if not cand.is_relative_to(base) or not cand.is_dir():
        raise FileNotFoundError(f"Project not found: {project_id}")
    return cand


def _file_url_for(project_dir: Path, file_path: Path | None) -> str:
    if file_path is None:
        return ""
    try:
        resolved = file_path.resolve()
        if not resolved.is_file():
            return ""
        rel = resolved.relative_to(project_dir.resolve()).as_posix()
        return f"/api/workbench/projects/{project_dir.name}/files/{rel}"
    except Exception:
        return ""


def _panel_versions(project_dir: Path, panel_id: str) -> list[dict[str, Any]]:
    vpath = project_dir / "history" / panel_id / "versions.json"
    raw = _read_json(vpath)
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    hist_dir = project_dir / "history" / panel_id
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        item = dict(entry)
        ver_num = int(item.get("version") or (len(out) + 1))
        arch_raw = item.get("archived_path")
        fallbacks: list[Path] = []
        if arch_raw:
            fallbacks.append(hist_dir / Path(str(arch_raw).replace("\\", "/")).name)
        fallbacks.extend(
            [
                hist_dir / f"v{ver_num:03d}.png",
                hist_dir / f"v{ver_num}.png",
            ]
        )
        resolved = resolve_project_asset(project_dir, arch_raw, fallbacks)
        if resolved is not None:
            item["archived_path"] = str(resolved)
            item["image_url"] = _file_url_for(project_dir, resolved)
        else:
            item["image_url"] = ""
        out.append(item)
    return out


def _infer_architecture(provider: str, model: str, raw_arch: str) -> str:
    if raw_arch in VALID_COMFY_ARCHS:
        return raw_arch
    if provider != "comfyui":
        return raw_arch or provider
    mlow = model.lower()
    if "moss" in mlow:
        return "moss_image"
    if "flux" in mlow:
        return "flux"
    if "anima" in mlow:
        return "anima"
    if any(k in mlow for k in ("sdxl", "illustrious", "pony", "max2eps", "xl")):
        return "sdxl"
    return "anima"


LEGACY_AGY_PROVIDERS = ("agy_image_generator", "external_hook", "image_generator", "agy", "antigravity")


def coerce_provider_id(raw: Any, hints: dict[str, Any] | None = None) -> str:
    """Coerce any raw or legacy manifest provider string into 'comfyui' or 'external_api'."""
    s = str(raw or "").strip().lower()
    if s in ("external_api", "nano_banana", "openai", "openai_compat"):
        return "external_api"
    if s in LEGACY_AGY_PROVIDERS:
        h = hints or {}
        if str(h.get("api_key") or "").strip() or str(h.get("base_url") or "").strip():
            return "external_api"
        raw_m = str(h.get("model") or "").strip().lower()
        if raw_m.startswith(("gemini-", "gpt-", "dall-e", "flux-pro")):
            return "external_api"
        return "comfyui"
    return "comfyui"


def _default_comfy_baseline(architecture: str, model: str) -> dict[str, Any]:
    """Return clean default sampling/model parameters for a ComfyUI architecture/model."""
    is_turbo = "turbo" in str(model).lower()
    is_moss = architecture == "moss_image"
    return {
        "steps": 10 if is_turbo else (36 if is_moss else 28),
        "cfg": 1.5 if is_turbo else (3.0 if is_moss else 4.5),
        "sampler_name": "euler" if (is_turbo or is_moss) else "er_sde",
        "scheduler": "simple",
        "denoise": 0.65,
        "clip_name": "qwen3.5_9b_int8_convrot.safetensors" if is_moss else "qwen_3_06b_base.safetensors",
        "clip_device": "default",
        "vae_name": "flux2-vae.safetensors" if is_moss else "qwen_image_vae.safetensors",
        "vae_tiled": False,
    }


def extract_panel_generation_params(
    project_dir: Path,
    manifest_data: dict[str, Any],
    panel_data: dict[str, Any],
    wb_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble complete generation parameters (provider, architecture, model, loras, sampler, steps, cfg, seed, prompts, refs, versions)."""
    wb_meta = wb_meta or load_workbench_meta(project_dir)
    panel_id = str(panel_data.get("id") or "")
    saved = (wb_meta.get("panels") or {}).get(panel_id) or {}
    defaults = wb_meta.get("defaults") or {}
    m_meta = manifest_data.get("metadata") or {}
    style = manifest_data.get("style") or {}
    versions = _panel_versions(project_dir, panel_id)

    # Honor active_version when rolled back so newer version (v2+) params NEVER leak into v1!
    active_ver_num = saved.get("active_version")
    active_v: dict[str, Any] = {}
    if versions:
        if active_ver_num is not None:
            active_v = next((v for v in versions if int(v.get("version") or 0) == int(active_ver_num)), {})
        if not active_v:
            active_v = versions[-1]
    active_extra = active_v.get("generation_params") if isinstance(active_v.get("generation_params"), dict) else {}

    raw_provider = (
        saved.get("provider")
        or active_extra.get("provider")
        or active_v.get("provider")
        or defaults.get("provider")
        or m_meta.get("active_image_provider")
        or "comfyui"
    )
    raw_model = (
        saved.get("model")
        or active_extra.get("model")
        or active_v.get("model")
        or defaults.get("model")
        or m_meta.get("active_image_model")
        or ""
    )
    provider = coerce_provider_id(
        raw_provider,
        {
            "api_key": saved.get("api_key") or defaults.get("api_key"),
            "base_url": saved.get("base_url") or defaults.get("base_url"),
            "model": raw_model,
        },
    )

    raw_arch = str(
        saved.get("architecture")
        or active_extra.get("architecture")
        or defaults.get("architecture")
        or m_meta.get("active_comfy_architecture")
        or ""
    )
    architecture = _infer_architecture(provider, str(raw_model), raw_arch)
    default_comfy_model = DEFAULT_MOSS_MODEL if architecture == "moss_image" else DEFAULT_ANIMA_MODEL
    if provider == "comfyui" and (not raw_model or str(raw_model).startswith(("gemini-", "gpt-", "dall-e", "agy-"))):
        model = default_comfy_model
    else:
        model = raw_model or (default_comfy_model if provider == "comfyui" else "gemini-3.1-flash-image")
    architecture = _infer_architecture(provider, str(model), raw_arch)

    loras: list[dict[str, Any]] = []
    if isinstance(saved.get("loras"), list):
        loras = [dict(x) for x in saved["loras"]]
    elif isinstance(active_extra.get("loras"), list):
        loras = [dict(x) for x in active_extra["loras"]]
    elif isinstance(defaults.get("loras"), list) and defaults["loras"]:
        loras = [dict(x) for x in defaults["loras"]]
    else:
        for sl in style.get("loras") or []:
            if isinstance(sl, dict) and sl.get("name"):
                loras.append({"name": sl["name"], "strength": float(sl.get("strength", 0.7)), "enabled": True})
        char_map = {c.get("id"): c for c in (manifest_data.get("characters") or []) if isinstance(c, dict)}
        for cid in panel_data.get("character_ids") or []:
            ch = char_map.get(cid)
            if ch and ch.get("lora_name"):
                loras.append(
                    {
                        "name": ch["lora_name"],
                        "strength": float(ch.get("lora_strength", 0.75)),
                        "enabled": True,
                        "trigger": ch.get("lora_trigger", ""),
                    }
                )

    gen_size = panel_data.get("gen_size") or [1024, 1024]
    width = int(saved.get("width") or active_extra.get("width") or (gen_size[0] if len(gen_size) >= 2 else 1024))
    height = int(saved.get("height") or active_extra.get("height") or (gen_size[1] if len(gen_size) >= 2 else 1024))
    seed = saved.get("seed")
    if seed is None:
        seed = active_v.get("seed") if active_v.get("seed") not in (None, 0) else panel_data.get("seed", -1)

    baseline = _default_comfy_baseline(architecture, str(model))
    steps = int(
        saved.get("steps")
        or active_extra.get("steps")
        or defaults.get("steps")
        or baseline["steps"]
    )
    cfg = float(
        saved.get("cfg")
        or active_extra.get("cfg")
        or defaults.get("cfg")
        or baseline["cfg"]
    )
    sampler_name = str(
        saved.get("sampler_name")
        or active_extra.get("sampler_name")
        or defaults.get("sampler_name")
        or baseline["sampler_name"]
    )
    scheduler = str(
        saved.get("scheduler")
        or active_extra.get("scheduler")
        or defaults.get("scheduler")
        or baseline["scheduler"]
    )
    denoise = float(
        saved.get("denoise")
        if saved.get("denoise") is not None
        else (
            active_extra.get("denoise")
            if active_extra.get("denoise") is not None
            else (panel_data.get("redraw_denoise") or baseline["denoise"])
        )
    )

    default_clip = baseline["clip_name"]
    default_vae = baseline["vae_name"]

    # Resolve references strictly inside project_dir (heals copied/moved projects!)
    # IMPORTANT: Add typed manifest character/style/background refs FIRST so `active_v.references`
    # (which only stores plain paths without roles) NEVER shadows `role="character"`!
    refs: list[dict[str, Any]] = []
    seen_ref_paths: set[str] = set()

    def _add_ref(name: str, raw_p: str | None, role: str = "", fallbacks: list[Path] | None = None) -> None:
        resolved = resolve_project_asset(project_dir, raw_p, fallbacks)
        if resolved is None:
            return
        rstr = str(resolved)
        if rstr in seen_ref_paths:
            return
        url = _file_url_for(project_dir, resolved)
        if not url:
            return
        seen_ref_paths.add(rstr)
        entry: dict[str, Any] = {"name": name, "path": rstr, "url": url}
        if role:
            entry["role"] = role
        refs.append(entry)

    char_map = {c.get("id"): c for c in (manifest_data.get("characters") or []) if isinstance(c, dict)}
    char_states = panel_data.get("character_states") if isinstance(panel_data.get("character_states"), dict) else {}
    panel_role_low = str(panel_data.get("role") or "medium").strip().lower()
    prefer_portrait_ref = panel_role_low in ("closeup", "medium", "impact", "insert")
    bound_char_ids: set[str] = set()
    characters_meta: list[dict[str, Any]] = []
    from .style_lock import (
        is_anchor_cast_compatible,
        is_portrait_ref_style_compatible,
        load_project_style_bible,
        select_cast_compatible_style_anchor,
    )

    style_bible = load_project_style_bible(project_dir, manifest_data, wb_meta)
    cur_panel_cids = [str(c).strip() for c in (panel_data.get("character_ids") or []) if str(c).strip()]
    for cid in panel_data.get("character_ids") or []:
        ch = char_map.get(cid)
        if ch:
            characters_meta.append(
                {
                    "id": str(cid),
                    "name": str(ch.get("name") or cid),
                    "gender_tag": str(ch.get("gender_tag") or ""),
                    "role_summary": str(ch.get("role_summary") or ""),
                    "age_appearance": str(ch.get("age_appearance") or ""),
                    "slots": ch.get("slots") if isinstance(ch.get("slots"), dict) else {},
                }
            )
            sv = str(char_states.get(cid) or "").strip()
            sv_paths = ch.get("state_reference_paths") if isinstance(ch.get("state_reference_paths"), dict) else {}
            sv_raw = sv_paths.get(sv) if sv else None
            # Style Lock v2: Only auto-prefer `ref_<cid>_portrait.png` if its 2D cel style matches the canonical turnaround sheet!
            # Prevents silent oscillation onto airbrushed otome portraits (like `ref_xiaowang_portrait.png`!).
            turnaround_cand = resolve_project_asset(
                project_dir,
                ch.get("reference_sheet_path"),
                [project_dir / "references" / f"ref_{cid}.png"],
            )
            portrait_raw = sv_paths.get("portrait") if (prefer_portrait_ref and not sv_raw) else None
            if not portrait_raw and prefer_portrait_ref and not sv_raw:
                auto_portrait = project_dir / "references" / f"ref_{cid}_portrait.png"
                if auto_portrait.is_file():
                    portrait_raw = str(auto_portrait)
            if portrait_raw and turnaround_cand is not None and turnaround_cand.is_file():
                resolved_port = resolve_project_asset(project_dir, str(portrait_raw), [project_dir / "references" / f"ref_{cid}_portrait.png"])
                if resolved_port is not None and not is_portrait_ref_style_compatible(resolved_port, turnaround_cand):
                    portrait_raw = None
            sv_slug = re.sub(r"[^0-9A-Za-z_-]+", "_", sv).strip("_").lower() if sv else ""
            fallbacks = []
            if sv_slug:
                fallbacks.append(project_dir / "references" / f"ref_{cid}_{sv_slug}.png")
            if portrait_raw and prefer_portrait_ref and not sv_raw:
                fallbacks.append(project_dir / "references" / f"ref_{cid}_portrait.png")
            fallbacks.append(project_dir / "references" / f"ref_{cid}.png")
            ref_name = f"{ch.get('name', cid)} ({sv})" if sv else str(ch.get("name", cid))
            prev_len = len(refs)
            _add_ref(
                ref_name,
                sv_raw or portrait_raw or ch.get("reference_sheet_path"),
                role="character",
                fallbacks=fallbacks,
            )
            if len(refs) > prev_len:
                bound_char_ids.add(str(cid).lower())
    # Style Lock v2 + Cast-Subset Anchor Safety Gate (`#324`):
    # Attach Master Style Anchor ONLY if pure-scenery or cast-subset of `cur_panel_cids` (or compatible fallback)!
    anchor_pick = select_cast_compatible_style_anchor(
        project_dir,
        manifest_data,
        style_bible,
        cur_panel_cids,
        exclude_panel_id=panel_id,
    )
    style_anchor_skipped_reason = str(anchor_pick.get("skipped_reason") or "")
    effective_style_anchor_rel = str(anchor_pick.get("rel_path") or "")
    if anchor_pick.get("path"):
        prev_n = len(refs)
        _add_ref(
            str(anchor_pick.get("name") or f"Master Style Anchor ({Path(anchor_pick['path']).stem})"),
            str(anchor_pick["path"]),
            role="style",
        )
        if len(refs) > prev_n:
            refs[-1]["anchor_char_ids"] = list(anchor_pick.get("anchor_char_ids") or [])
    # Attach optional Previous Approved Same-Scene Panel (`role="scene_chain"`) ONLY if cast-compatible (`#324`)!
    if bool(style_bible.get("enable_scene_chain_ref", True)) and panel_data.get("location_id"):
        cur_loc_id = str(panel_data.get("location_id") or "")
        prev_same_scene_p: Path | None = None
        prev_same_scene_id = ""
        prev_same_scene_cids: list[str] = []
        for pg_scan in sorted(manifest_data.get("pages") or [], key=lambda x: int(x.get("page") or 0)):
            for p_scan in sorted(pg_scan.get("panels") or [], key=lambda x: int(x.get("index_in_page") or 0)):
                scan_id = str(p_scan.get("id") or "")
                if scan_id == panel_id:
                    break
                if str(p_scan.get("location_id") or "") == cur_loc_id:
                    scan_cids = [str(c).strip() for c in (p_scan.get("character_ids") or []) if str(c).strip()]
                    if not is_anchor_cast_compatible(scan_cids, cur_panel_cids):
                        continue
                    cand_p = resolve_project_asset(project_dir, p_scan.get("image_path"), [project_dir / "panels" / f"{scan_id}.png"])
                    if cand_p is not None and cand_p.is_file():
                        prev_same_scene_p = cand_p
                        prev_same_scene_id = scan_id
                        prev_same_scene_cids = scan_cids
            else:
                continue
            break
        if prev_same_scene_p is not None and prev_same_scene_id:
            prev_n = len(refs)
            _add_ref(f"Scene Chain ({prev_same_scene_id})", str(prev_same_scene_p), role="scene_chain")
            if len(refs) > prev_n:
                refs[-1]["anchor_char_ids"] = prev_same_scene_cids
    loc_map = {l.get("id"): l for l in (manifest_data.get("locations") or []) if isinstance(l, dict)}
    loc = loc_map.get(panel_data.get("location_id"))
    if loc:
        wp = (loc.get("reference_sheet_paths") or {}).get("wide")
        _add_ref(
            loc.get("name", "Location"),
            wp,
            role="background",
            fallbacks=[project_dir / "references" / f"ref_{loc.get('id', 'loc')}_wide.png"],
        )
    if panel_data.get("redraw_source_path"):
        _add_ref(
            "Source Panel",
            panel_data.get("redraw_source_path"),
            role="source",
            fallbacks=[project_dir / "source_crops" / f"{panel_id}.png"],
        )
    # Only fall back to historical `active_v.references` for non-panel custom refs (never re-inject stale `panels/p*.png`
    # scene anchors OR duplicate old turnarounds for characters already bound via portrait/state refs above!)
    for rp in active_v.get("references") or []:
        if not rp:
            continue
        rp_norm = str(rp).replace("\\", "/")
        if "/panels/" in rp_norm.lower():
            continue
        stem = Path(rp_norm).stem
        stem_low = stem.lower()
        if any(stem_low == f"ref_{bcid}" or stem_low.startswith(f"ref_{bcid}_") for bcid in bound_char_ids):
            continue
        inferred_role = (
            "character"
            if (stem_low.startswith("ref_") and not stem_low.endswith(("_wide", "_establishing")))
            else ""
        )
        _add_ref(stem, str(rp), role=inferred_role)

    resolved_panel_img = resolve_project_asset(
        project_dir,
        panel_data.get("image_path"),
        [project_dir / "panels" / f"{panel_id}.png"],
    )

    style_ov_saved = saved.get("style_overrides") if isinstance(saved.get("style_overrides"), dict) else {}
    enable_pop_out = (
        bool(saved["enable_pop_out"])
        if "enable_pop_out" in saved and saved["enable_pop_out"] is not None
        else (
            bool(style_ov_saved["enable_pop_out"])
            if "enable_pop_out" in style_ov_saved
            else bool(style.get("enable_pop_out", True))
        )
    )
    bg_focus_strength = (
        float(saved["bg_focus_strength"])
        if "bg_focus_strength" in saved and saved["bg_focus_strength"] is not None
        else (
            float(style_ov_saved["bg_focus_strength"])
            if "bg_focus_strength" in style_ov_saved
            else float(style.get("bg_focus_strength", 0.65))
        )
    )

    active_version: int | None = None
    if saved.get("active_version") is not None:
        active_version = int(saved["active_version"])
    elif versions:
        active_version = int(versions[-1].get("version") or len(versions))

    image_url = ""
    if resolved_panel_img is not None:
        base_u = _file_url_for(project_dir, resolved_panel_img)
        if base_u:
            image_url = f"{base_u}?t={int(resolved_panel_img.stat().st_mtime * 1000)}"

    return {
        "panel_id": panel_id,
        "page": int(panel_data.get("page") or 1),
        "index_in_page": int(panel_data.get("index_in_page") or 1),
        "role": panel_data.get("role") or "medium",
        "character_ids": cur_panel_cids,
        "characters_meta": characters_meta,
        "style_bible": style_bible,
        "style_anchor_skipped_reason": style_anchor_skipped_reason,
        "_effective_style_anchor_path": effective_style_anchor_rel,
        "gaze_direction": str(panel_data.get("gaze_direction") or "looking at another"),
        "has_dialogue": any(
            str(t.get("kind") or "").lower() in ("speech", "shout", "whisper")
            for t in (panel_data.get("texts") or [])
            if isinstance(t, dict) and str(t.get("text") or "").strip()
        ),
        "status": panel_data.get("status") or ("generated" if resolved_panel_img else "pending"),
        "provider": provider,
        "model": model,
        "architecture": architecture,
        "clip_name": saved.get("clip_name") or defaults.get("clip_name") or default_clip,
        "clip_device": str(saved.get("clip_device") or defaults.get("clip_device") or "default"),
        "vae_name": saved.get("vae_name") or defaults.get("vae_name") or default_vae,
        "vae_tiled": bool(
            saved.get("vae_tiled")
            if saved.get("vae_tiled") is not None
            else defaults.get("vae_tiled", False)
        ),
        "api_type": str(saved.get("api_type") or defaults.get("api_type") or "nano_banana"),
        "base_url": str(saved.get("base_url") if saved.get("base_url") is not None else (defaults.get("base_url") or "")),
        "api_key": str(saved.get("api_key") if saved.get("api_key") is not None else (defaults.get("api_key") or "")),
        "protocol": str(saved.get("protocol") or defaults.get("protocol") or "interactions"),
        "image_size": str(saved.get("image_size") or defaults.get("image_size") or "2K"),
        "loras": loras,
        "steps": steps,
        "cfg": cfg,
        "sampler_name": sampler_name,
        "scheduler": scheduler,
        "seed": int(seed) if seed is not None else -1,
        "width": width,
        "height": height,
        "aspect_ratio": panel_data.get("aspect_ratio") or "1:1",
        "denoise": denoise,
        "redraw_mode": saved.get("redraw_mode") or panel_data.get("redraw_mode") or "auto",
        "redraw_mode_id": str(m_meta.get("redraw_mode_id") or m_meta.get("redraw_mode") or ""),
        "scene_environment_lock": str(
            panel_data.get("scene_environment_lock")
            or (
                f"{loc.get('time_of_day', '')} {loc.get('lighting', '')}".strip()
                if isinstance(loc, dict) and loc.get("lighting")
                else ""
            )
        ),
        "prompt_natural": saved.get("prompt_natural") or active_extra.get("prompt_natural") or panel_data.get("prompt_natural") or active_v.get("prompt") or "",
        "prompt_danbooru": saved.get("prompt_danbooru") or active_extra.get("prompt_danbooru") or panel_data.get("prompt_danbooru") or active_v.get("prompt") or "",
        "negative_prompt": saved.get("negative_prompt") or active_extra.get("negative_prompt") or panel_data.get("negative_prompt") or "",
        "beat_summary": panel_data.get("beat_summary") or "",
        "qa_score": saved.get("qa_score") if saved.get("qa_score") is not None else panel_data.get("qa_score"),
        "qa_feedback": str(saved.get("qa_feedback") or panel_data.get("qa_feedback") or ""),
        "qa_domain_scores": (
            dict(saved["qa_domain_scores"])
            if isinstance(saved.get("qa_domain_scores"), dict)
            else None
        ),
        "qa_defects": list(saved["qa_defects"]) if isinstance(saved.get("qa_defects"), list) else [],
        "qa_unverified_dimensions": list(saved.get("qa_unverified_dimensions") or []),
        "qa_passed": (
            bool(saved["qa_passed"])
            if saved.get("qa_passed") is not None
            else (
                int(saved.get("qa_score") if saved.get("qa_score") is not None else panel_data.get("qa_score")) >= 82
                if (saved.get("qa_score") is not None or panel_data.get("qa_score") is not None)
                else None
            )
        ),
        "enable_pop_out": enable_pop_out,
        "bg_focus_strength": round(bg_focus_strength, 3),
        "style_overrides": {
            "enable_pop_out": enable_pop_out,
            "bg_focus_strength": round(bg_focus_strength, 3),
        },
        "active_version": active_version,
        "references": refs,
        "versions": versions,
        "image_url": image_url,
        "flow_shift": (
            saved.get("flow_shift")
            if saved.get("flow_shift") is not None
            else (
                defaults.get("flow_shift")
                if defaults.get("flow_shift") is not None
                else (DEFAULT_MOSS_SETTINGS["flow_shift"] if architecture == "moss_image" else None)
            )
        ),
        "moss_use_json_layout": bool(
            saved.get("moss_use_json_layout")
            if saved.get("moss_use_json_layout") is not None
            else defaults.get("moss_use_json_layout", DEFAULT_MOSS_SETTINGS["moss_use_json_layout"])
        ),
        "moss_skip_neg_layer": (
            saved.get("moss_skip_neg_layer")
            if "moss_skip_neg_layer" in saved
            else defaults.get("moss_skip_neg_layer", DEFAULT_MOSS_SETTINGS["moss_skip_neg_layer"])
        ),
        "moss_kv_cache": bool(
            saved.get("moss_kv_cache")
            if saved.get("moss_kv_cache") is not None
            else defaults.get("moss_kv_cache", DEFAULT_MOSS_SETTINGS["moss_kv_cache"])
        ),
        "moss_charref_lora": str(
            saved.get("moss_charref_lora")
            if saved.get("moss_charref_lora") is not None
            else defaults.get("moss_charref_lora", DEFAULT_MOSS_SETTINGS["moss_charref_lora"])
        ),
        "moss_charref_strength": float(
            saved.get("moss_charref_strength")
            if saved.get("moss_charref_strength") is not None
            else defaults.get("moss_charref_strength", DEFAULT_MOSS_SETTINGS["moss_charref_strength"])
        ),
        "moss_image_strength": float(
            saved.get("moss_image_strength")
            if saved.get("moss_image_strength") is not None
            else defaults.get("moss_image_strength", DEFAULT_MOSS_SETTINGS["moss_image_strength"])
        ),
        "moss_charref_crop_single_view": bool(
            saved.get("moss_charref_crop_single_view")
            if saved.get("moss_charref_crop_single_view") is not None
            else defaults.get("moss_charref_crop_single_view", DEFAULT_MOSS_SETTINGS["moss_charref_crop_single_view"])
        ),
        "moss_edit_node_mode": str(
            saved.get("moss_edit_node_mode")
            or defaults.get("moss_edit_node_mode")
            or DEFAULT_MOSS_SETTINGS["moss_edit_node_mode"]
        ),
        "moss_edit_format": str(
            saved.get("moss_edit_format")
            or defaults.get("moss_edit_format")
            or DEFAULT_MOSS_SETTINGS["moss_edit_format"]
        ),
        "bg_dedetail_enabled": bool(
            saved.get("bg_dedetail_enabled")
            if saved.get("bg_dedetail_enabled") is not None
            else (
                active_extra.get("bg_dedetail_enabled")
                if active_extra.get("bg_dedetail_enabled") is not None
                else defaults.get("bg_dedetail_enabled", DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_enabled"])
            )
        ),
        "bg_dedetail_denoise": round(
            max(
                0.05,
                min(
                    0.95,
                    float(
                        saved.get("bg_dedetail_denoise")
                        if saved.get("bg_dedetail_denoise") is not None
                        else (
                            active_extra.get("bg_dedetail_denoise")
                            if active_extra.get("bg_dedetail_denoise") is not None
                            else (
                                defaults.get("bg_dedetail_denoise")
                                if defaults.get("bg_dedetail_denoise") is not None
                                else DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_denoise"]
                            )
                        )
                    ),
                ),
            ),
            3,
        ),
        "bg_dedetail_tweaker_lora": str(
            saved.get("bg_dedetail_tweaker_lora")
            if saved.get("bg_dedetail_tweaker_lora") is not None
            else (
                active_extra.get("bg_dedetail_tweaker_lora")
                if active_extra.get("bg_dedetail_tweaker_lora") is not None
                else (
                    defaults.get("bg_dedetail_tweaker_lora")
                    if defaults.get("bg_dedetail_tweaker_lora") is not None
                    else DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_tweaker_lora"]
                )
            )
        ),
        "bg_dedetail_tweaker_strength": round(
            max(
                -2.0,
                min(
                    2.0,
                    float(
                        saved.get("bg_dedetail_tweaker_strength")
                        if saved.get("bg_dedetail_tweaker_strength") is not None
                        else (
                            active_extra.get("bg_dedetail_tweaker_strength")
                            if active_extra.get("bg_dedetail_tweaker_strength") is not None
                            else (
                                defaults.get("bg_dedetail_tweaker_strength")
                                if defaults.get("bg_dedetail_tweaker_strength") is not None
                                else DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_tweaker_strength"]
                            )
                        )
                    ),
                ),
            ),
            3,
        ),
        "bg_dedetail_style_lora": str(
            saved.get("bg_dedetail_style_lora")
            if saved.get("bg_dedetail_style_lora") is not None
            else (
                active_extra.get("bg_dedetail_style_lora")
                if active_extra.get("bg_dedetail_style_lora") is not None
                else (
                    defaults.get("bg_dedetail_style_lora")
                    if defaults.get("bg_dedetail_style_lora") is not None
                    else DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_style_lora"]
                )
            )
        ),
        "bg_dedetail_style_strength": round(
            max(
                -2.0,
                min(
                    2.0,
                    float(
                        saved.get("bg_dedetail_style_strength")
                        if saved.get("bg_dedetail_style_strength") is not None
                        else (
                            active_extra.get("bg_dedetail_style_strength")
                            if active_extra.get("bg_dedetail_style_strength") is not None
                            else (
                                defaults.get("bg_dedetail_style_strength")
                                if defaults.get("bg_dedetail_style_strength") is not None
                                else DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_style_strength"]
                            )
                        )
                    ),
                ),
            ),
            3,
        ),
        "bg_dedetail_fg_expand": max(
            0,
            min(
                64,
                int(
                    saved.get("bg_dedetail_fg_expand")
                    if saved.get("bg_dedetail_fg_expand") is not None
                    else (
                        active_extra.get("bg_dedetail_fg_expand")
                        if active_extra.get("bg_dedetail_fg_expand") is not None
                        else (
                            defaults.get("bg_dedetail_fg_expand")
                            if defaults.get("bg_dedetail_fg_expand") is not None
                            else DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_fg_expand"]
                        )
                    )
                ),
            ),
        ),
        "bg_dedetail_feather": round(
            max(
                0.0,
                min(
                    48.0,
                    float(
                        saved.get("bg_dedetail_feather")
                        if saved.get("bg_dedetail_feather") is not None
                        else (
                            active_extra.get("bg_dedetail_feather")
                            if active_extra.get("bg_dedetail_feather") is not None
                            else (
                                defaults.get("bg_dedetail_feather")
                                if defaults.get("bg_dedetail_feather") is not None
                                else DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_feather"]
                            )
                        )
                    ),
                ),
            ),
            2,
        ),
        "bg_dedetail_steps": max(
            4,
            min(
                60,
                int(
                    saved.get("bg_dedetail_steps")
                    if saved.get("bg_dedetail_steps") is not None
                    else (
                        active_extra.get("bg_dedetail_steps")
                        if active_extra.get("bg_dedetail_steps") is not None
                        else (
                            defaults.get("bg_dedetail_steps")
                            if defaults.get("bg_dedetail_steps") is not None
                            else DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_steps"]
                        )
                    )
                ),
            ),
        ),
        "bg_dedetail_cfg": round(
            max(
                0.5,
                min(
                    15.0,
                    float(
                        saved.get("bg_dedetail_cfg")
                        if saved.get("bg_dedetail_cfg") is not None
                        else (
                            active_extra.get("bg_dedetail_cfg")
                            if active_extra.get("bg_dedetail_cfg") is not None
                            else (
                                defaults.get("bg_dedetail_cfg")
                                if defaults.get("bg_dedetail_cfg") is not None
                                else DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_cfg"]
                            )
                        )
                    ),
                ),
            ),
            2,
        ),
        "bg_dedetail_prompt": str(
            saved.get("bg_dedetail_prompt")
            if saved.get("bg_dedetail_prompt") is not None
            else (
                active_extra.get("bg_dedetail_prompt")
                if active_extra.get("bg_dedetail_prompt") is not None
                else (
                    defaults.get("bg_dedetail_prompt")
                    if defaults.get("bg_dedetail_prompt") is not None
                    else DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_prompt"]
                )
            )
        ),
        "director_chips": [
            str(c)
            for c in (
                saved.get("director_chips")
                if isinstance(saved.get("director_chips"), list)
                else (panel_data.get("director_chips") or [])
            )
            if str(c).strip()
        ],
        "fx_layers": list(
            saved.get("fx_layers")
            if isinstance(saved.get("fx_layers"), list)
            else (panel_data.get("fx_layers") or [])
        ),
    }


def get_panel_generation_params(project_dir: Path, panel_id: str) -> dict[str, Any]:
    """Load complete canonical `generation_params` (including versions, references, active_version) for a panel."""
    manifest = _read_json(project_dir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_dir.name}")
    wb_meta = load_workbench_meta(project_dir)
    for pg in manifest.get("pages") or []:
        for pnl in pg.get("panels") or []:
            if pnl.get("id") == panel_id:
                return extract_panel_generation_params(project_dir, manifest, pnl, wb_meta)
    raise FileNotFoundError(f"Panel '{panel_id}' not found in '{project_dir.name}'")


def apply_director_chips_to_panel(
    projects_dir: Path,
    project_id: str,
    panel_id: str,
    chips: list[str],
) -> dict[str, Any]:
    """Compile Visual Director Chips into a panel's bilingual prompts, sync `role`, and persist."""
    from .pro_presets import compile_director_chips_into_prompts

    pdir = _resolve_project_dir(projects_dir, project_id)
    mpath = pdir / "manifest.json"
    manifest = _read_json(mpath)
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    target_page_num: int | None = None
    target_panel: dict[str, Any] | None = None
    for pg in manifest.get("pages") or []:
        for pnl in pg.get("panels") or []:
            if str(pnl.get("id") or "") == panel_id:
                target_page_num = int(pg.get("page") or 1)
                target_panel = pnl
                break
        if target_panel is not None:
            break

    if target_panel is None or target_page_num is None:
        raise FileNotFoundError(f"Panel '{panel_id}' not found in '{project_id}'")

    wb_meta = load_workbench_meta(pdir)
    saved = (wb_meta.get("panels") or {}).get(panel_id) or {}
    base_nat = str(saved.get("prompt_natural") or target_panel.get("prompt_natural") or "")
    base_dan = str(saved.get("prompt_danbooru") or target_panel.get("prompt_danbooru") or "")

    compiled = compile_director_chips_into_prompts(base_nat, base_dan, chips)

    target_panel["prompt_natural"] = compiled["prompt_natural"]
    target_panel["prompt_danbooru"] = compiled["prompt_danbooru"]
    target_panel["director_chips"] = list(compiled["chips"])
    if compiled["role_hint"]:
        target_panel["role"] = str(compiled["role_hint"])
    _write_json(mpath, manifest)

    save_workbench_panel_params(
        pdir,
        panel_id,
        {
            "director_chips": list(compiled["chips"]),
            "prompt_natural": compiled["prompt_natural"],
            "prompt_danbooru": compiled["prompt_danbooru"],
        },
    )

    # Sync panel role onto cached scene/page_XX.json if it exists
    spath = pdir / "scene" / f"page_{target_page_num:02d}.json"
    scene_raw = _read_json(spath)
    if isinstance(scene_raw, dict) and compiled["role_hint"]:
        changed = False
        for sp in scene_raw.get("panels") or []:
            if str(sp.get("id") or "") == panel_id:
                sp["role"] = str(compiled["role_hint"])
                changed = True
        if changed:
            _write_json(spath, scene_raw)

    full_params = get_panel_generation_params(pdir, panel_id)
    return {
        "ok": True,
        "project_id": project_id,
        "page": target_page_num,
        "panel_id": panel_id,
        "chips": list(compiled["chips"]),
        "role": str(target_panel.get("role") or "medium"),
        "prompt_natural": compiled["prompt_natural"],
        "prompt_danbooru": compiled["prompt_danbooru"],
        "generation_params": full_params,
    }


def compare_panel_versions(
    projects_dir: Path,
    project_id: str,
    panel_id: str,
    version_a: int,
    version_b: int,
) -> dict[str, Any]:
    """Compare any two archived render versions (e.g. v1 vs v3) of a panel with structured parameter diffs."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest = _read_json(pdir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    panel_exists = any(
        str(pnl.get("id") or "") == panel_id
        for pg in (manifest.get("pages") or [])
        for pnl in (pg.get("panels") or [])
    )
    if not panel_exists:
        raise FileNotFoundError(f"Panel '{panel_id}' not found in '{project_id}'")

    versions = _panel_versions(pdir, panel_id)
    if not versions:
        raise ValueError(f"Panel '{panel_id}' has no archived render versions yet.")

    by_num = {int(v.get("version") or idx + 1): v for idx, v in enumerate(versions)}
    va_num = int(version_a)
    vb_num = int(version_b)
    if va_num not in by_num:
        raise ValueError(f"Version v{va_num} not found for panel '{panel_id}'. Available: {sorted(by_num.keys())}")
    if vb_num not in by_num:
        raise ValueError(f"Version v{vb_num} not found for panel '{panel_id}'. Available: {sorted(by_num.keys())}")

    def _shape_version(v: dict[str, Any], ver_num: int) -> dict[str, Any]:
        gp = v.get("generation_params") if isinstance(v.get("generation_params"), dict) else {}
        return {
            "version": ver_num,
            "image_url": str(v.get("image_url") or ""),
            "seed": v.get("seed") if v.get("seed") is not None else gp.get("seed"),
            "model": str(v.get("model") or gp.get("model") or ""),
            "architecture": str(gp.get("architecture") or v.get("architecture") or ""),
            "steps": gp.get("steps"),
            "cfg": gp.get("cfg"),
            "sampler_name": str(gp.get("sampler_name") or ""),
            "scheduler": str(gp.get("scheduler") or ""),
            "prompt_natural": str(gp.get("prompt_natural") or v.get("prompt") or ""),
            "action": str(v.get("action") or ""),
            "timestamp": str(v.get("timestamp") or ""),
            "generation_params": gp,
        }

    shaped_a = _shape_version(by_num[va_num], va_num)
    shaped_b = _shape_version(by_num[vb_num], vb_num)

    diff_fields: list[tuple[str, str]] = [
        ("seed", "随机种子"),
        ("model", "生图模型"),
        ("architecture", "推理架构"),
        ("steps", "采样步数"),
        ("cfg", "引导系数 CFG"),
        ("sampler_name", "采样器"),
        ("scheduler", "调度器"),
        ("prompt_natural", "正向提示词"),
        ("action", "操作类型"),
    ]
    diffs: list[dict[str, Any]] = []
    for field, label_zh in diff_fields:
        before_val = shaped_a.get(field)
        after_val = shaped_b.get(field)
        if before_val != after_val:
            diffs.append(
                {
                    "field": field,
                    "label_zh": label_zh,
                    "before": before_val,
                    "after": after_val,
                }
            )

    # Also surface denoise & LoRA changes if recorded inside generation_params
    gpa = shaped_a["generation_params"]
    gpb = shaped_b["generation_params"]
    if gpa.get("denoise") != gpb.get("denoise"):
        diffs.append(
            {
                "field": "denoise",
                "label_zh": "重绘幅度 Denoise",
                "before": gpa.get("denoise"),
                "after": gpb.get("denoise"),
            }
        )
    if gpa.get("loras") != gpb.get("loras"):
        diffs.append(
            {
                "field": "loras",
                "label_zh": "LoRA 风格堆叠",
                "before": gpa.get("loras") or [],
                "after": gpb.get("loras") or [],
            }
        )

    return {
        "ok": True,
        "project_id": project_id,
        "panel_id": panel_id,
        "version_a": shaped_a,
        "version_b": shaped_b,
        "diffs": diffs,
    }


def list_all_projects(projects_dir: Path) -> list[dict[str, Any]]:
    """List all MangaFlow projects under `projects_dir` (resilient to copied/moved directories)."""
    if not projects_dir.is_dir():
        return []
    projects: list[dict[str, Any]] = []
    for child in sorted(projects_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not child.is_dir() or child.name.startswith("_") or child.name.startswith("."):
            continue
        mpath = child / "manifest.json"
        zips = list(child.rglob("*_desu.zip"))
        if not mpath.is_file() and not zips:
            continue
        manifest = _read_json(mpath) if mpath.is_file() else None
        pages = (manifest or {}).get("pages") or []
        total_panels = sum(len(pg.get("panels") or []) for pg in pages)
        done_panels = sum(
            1
            for pg in pages
            for pnl in (pg.get("panels") or [])
            if resolve_project_asset(child, pnl.get("image_path"), [child / "panels" / f"{pnl.get('id')}.png"])
            is not None
        )
        desu_rel = zips[0].relative_to(projects_dir).as_posix() if zips else None
        pdf_files = list((child / "pages").glob("*.pdf")) if (child / "pages").is_dir() else []
        pdf_rel = pdf_files[0].relative_to(child).as_posix() if pdf_files else None

        thumb_url = ""
        cover_url = ""
        sorted_pages = sorted(pages, key=lambda x: int(x.get("page") or 0))
        for pg in sorted_pages:
            pg_num = int(pg.get("page") or 1)
            cp = resolve_project_asset(
                child,
                pg.get("composed_image_path"),
                [child / "pages" / f"page_{pg_num:02d}.png"],
            )
            if cp is not None:
                thumb_url = _file_url_for(child, cp)
                cover_url = f"{thumb_url}?t={int(cp.stat().st_mtime * 1000)}"
                break
        if not thumb_url and (child / "pages").is_dir():
            pngs = sorted((child / "pages").glob("page_*.png"))
            if pngs:
                thumb_url = _file_url_for(child, pngs[0])
                cover_url = f"{thumb_url}?t={int(pngs[0].stat().st_mtime * 1000)}"
        if not cover_url:
            for pg in sorted_pages:
                for pnl in pg.get("panels") or []:
                    cand = resolve_project_asset(child, pnl.get("image_path"), [child / "panels" / f"{pnl.get('id')}.png"])
                    if cand is not None:
                        cover_url = f"{_file_url_for(child, cand)}?t={int(cand.stat().st_mtime * 1000)}"
                        break
                if cover_url:
                    break

        # Fast lightweight reads for 2100 Welcome HolographicBookShowcase & Project Switcher 3D Cards (zero N+1!)
        anim_cfg = _read_json(child / "animatic_config.json")
        living_map = (anim_cfg.get("living_panels") if isinstance(anim_cfg, dict) else None) or {}
        living_ids = {
            str(pid)
            for pid, spec in living_map.items()
            if isinstance(spec, dict) and str(spec.get("mode") or "") in ("living_fx", "gflow_video")
        }
        clips_dir = child / "animatic_clips"
        if clips_dir.is_dir():
            for cf in clips_dir.glob("*.mp4"):
                if not cf.name.startswith(".") and cf.stat().st_size > 256:
                    living_ids.add(cf.stem)
        living_panels_count = len(living_ids)

        sp_dir = child / "source_pages"
        has_source_pages = False
        if sp_dir.is_dir():
            for spf in sp_dir.iterdir():
                if spf.is_file() and spf.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                    has_source_pages = True
                    break
        if not has_source_pages and isinstance(manifest, dict):
            if manifest.get("source_pages") or any(
                bool(pg.get("source_manga_page_path")) for pg in sorted_pages if isinstance(pg, dict)
            ):
                has_source_pages = True

        wb_meta = load_workbench_meta(child)
        wb_defs = wb_meta.get("defaults") or {}
        raw_active_provider = (
            wb_defs.get("provider")
            or ((manifest or {}).get("metadata") or {}).get("active_image_provider")
            or "comfyui"
        )
        active_provider = coerce_provider_id(raw_active_provider, wb_defs)

        saved_bgm = ""
        if isinstance(anim_cfg, dict) and str(anim_cfg.get("bgm_preset") or "").strip():
            saved_bgm = str(anim_cfg["bgm_preset"]).strip().lower()
        elif str(wb_meta.get("bgm_preset") or wb_defs.get("bgm_preset") or "").strip():
            saved_bgm = str(wb_meta.get("bgm_preset") or wb_defs.get("bgm_preset")).strip().lower()
        if not saved_bgm:
            from .bgm_studio import _recommend_bgm_from_text

            ctx_bgm = f"{(manifest or {}).get('title') or child.name} {(manifest or {}).get('source_story') or ''}"[:600]
            saved_bgm = _recommend_bgm_from_text(ctx_bgm)

        projects.append(
            {
                "id": child.name,
                "title": (manifest or {}).get("title") or child.name,
                "mode": (manifest or {}).get("mode") or "novel2manga",
                "style": ((manifest or {}).get("style") or {}).get("preset") or "",
                "color_mode": ((manifest or {}).get("style") or {}).get("color_mode") or "",
                "provider": active_provider,
                "pages_count": len(pages),
                "total_panels": total_panels,
                "completed_panels": done_panels,
                "desu_zip": desu_rel,
                "pdf_url": f"/api/workbench/projects/{child.name}/files/{pdf_rel}" if pdf_rel else None,
                "thumb_url": thumb_url,
                "cover_url": cover_url,
                "living_panels_count": living_panels_count,
                "has_source_pages": has_source_pages,
                "bgm_preset": saved_bgm,
                "mtime": child.stat().st_mtime,
            }
        )
    return projects


def resolve_project_source_page(
    project_dir: Path,
    page_num: int,
    manifest: dict[str, Any] | None = None,
) -> Path | None:
    """Resolve the original comic source page image for Side-by-Side Source Compare (`source_pages/source_page_XX.png`)."""
    p_no = max(1, int(page_num or 1))
    m = manifest if isinstance(manifest, dict) else (_read_json(project_dir / "manifest.json") or {})
    pg_raw: str | None = None
    if isinstance(m, dict):
        pg_obj = next((pg for pg in (m.get("pages") or []) if int(pg.get("page") or 0) == p_no), None)
        if isinstance(pg_obj, dict) and pg_obj.get("source_manga_page_path"):
            pg_raw = str(pg_obj["source_manga_page_path"])
        elif isinstance(m.get("source_pages"), list) and 0 <= (p_no - 1) < len(m["source_pages"]):
            pg_raw = str(m["source_pages"][p_no - 1])

    sp_dir = project_dir / "source_pages"
    fallbacks = [
        sp_dir / f"source_page_{p_no:02d}.png",
        sp_dir / f"source_page_{p_no:02d}.jpg",
        sp_dir / f"source_page_{p_no:02d}.jpeg",
        sp_dir / f"source_page_{p_no:02d}.webp",
        sp_dir / f"page_{p_no:04d}.png",
        sp_dir / f"page_{p_no:04d}.jpg",
        sp_dir / f"page_{p_no:02d}.png",
    ]
    return resolve_project_asset(project_dir, pg_raw, fallbacks)


def get_project_source_pages_info(projects_dir: Path, project_id: str) -> dict[str, Any]:
    """Return a summary of all original comic source pages available for Side-by-Side Source Compare."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest = _read_json(pdir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")
    pages_out: list[dict[str, Any]] = []
    for pg in sorted(manifest.get("pages") or [], key=lambda x: int(x.get("page") or 0)):
        pg_num = int(pg.get("page") or 1)
        sp = resolve_project_source_page(pdir, pg_num, manifest)
        mtime = int(sp.stat().st_mtime * 1000) if (sp is not None and sp.is_file()) else 0
        pages_out.append(
            {
                "page": pg_num,
                "source_page_number": pg.get("source_page_number"),
                "source_page_numbers": pg.get("source_page_numbers") or [],
                "has_source_page": bool(sp is not None and sp.is_file()),
                "source_page_url": f"/api/workbench/projects/{project_id}/source-page/{pg_num}?t={mtime}" if sp else "",
                "source_page_path": str(sp) if sp else "",
            }
        )
    count = sum(1 for p in pages_out if p["has_source_page"])
    return {
        "ok": True,
        "project_id": project_id,
        "has_source_pages": count > 0,
        "source_pages_count": count,
        "pages": pages_out,
    }


def get_project_detail(projects_dir: Path, project_id: str) -> dict[str, Any]:
    """Return full project manifest summary, pages, panels with generation params, characters, locations, and queue."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest = _read_json(pdir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")
    wb_meta = load_workbench_meta(pdir)
    pages_out: list[dict[str, Any]] = []
    for pg in sorted(manifest.get("pages") or [], key=lambda x: int(x.get("page") or 0)):
        pg_num = int(pg.get("page") or 1)
        panels_out = []
        done = 0
        for pnl in pg.get("panels") or []:
            params = extract_panel_generation_params(pdir, manifest, pnl, wb_meta)
            has_img = bool(params["image_url"])
            if has_img:
                done += 1
            panels_out.append(
                {
                    **params,
                    "character_ids": [str(c) for c in (pnl.get("character_ids") or []) if str(c).strip()],
                    "rect": pnl.get("rect") or [0, 0, 0, 0],
                    "polygon": pnl.get("polygon") or [],
                    "texts": pnl.get("texts") or [],
                }
            )
        cp_resolved = resolve_project_asset(
            pdir,
            pg.get("composed_image_path"),
            [pdir / "pages" / f"page_{pg_num:02d}.png"],
        )
        composed_url = _file_url_for(pdir, cp_resolved) if cp_resolved is not None else ""
        live_preview_url = f"/api/workbench/projects/{project_id}/pages/{pg_num}/preview?t={int(time.time())}"
        sp_resolved = resolve_project_source_page(pdir, pg_num, manifest)
        has_sp = bool(sp_resolved is not None and sp_resolved.is_file())
        sp_mtime = int(sp_resolved.stat().st_mtime * 1000) if has_sp and sp_resolved is not None else 0
        source_page_url = f"/api/workbench/projects/{project_id}/source-page/{pg_num}?t={sp_mtime}" if has_sp else ""
        pages_out.append(
            {
                "page": pg_num,
                "template_id": pg.get("template_id") or "",
                "page_mood": str(pg.get("page_mood") or "present"),
                "summary": pg.get("summary") or "",
                "total_panels": len(panels_out),
                "completed_panels": done,
                "progress_pct": int(round(100 * done / max(1, len(panels_out)))),
                "composed_url": composed_url,
                "preview_url": composed_url or live_preview_url,
                "source_page_number": pg.get("source_page_number"),
                "source_page_numbers": pg.get("source_page_numbers") or [],
                "has_source_page": has_sp,
                "source_page_url": source_page_url,
                "panels": panels_out,
            }
        )

    chars_out = []
    for ch in manifest.get("characters") or []:
        cid = ch.get("id") or ""
        rp = resolve_project_asset(
            pdir,
            ch.get("reference_sheet_path"),
            [pdir / "references" / f"ref_{cid}.png"],
        )
        chars_out.append(
            {
                "id": cid,
                "name": ch.get("name"),
                "role_summary": ch.get("role_summary", ""),
                "lora_name": ch.get("lora_name", ""),
                "lora_strength": ch.get("lora_strength", 0.75),
                "ref_url": _file_url_for(pdir, rp) if rp is not None else "",
            }
        )

    locs_out = []
    for loc in manifest.get("locations") or []:
        lid = loc.get("id") or ""
        safe_lid = re.sub(r"[^0-9A-Za-z_-]+", "_", lid).strip("_") or "loc"
        rpaths = loc.get("reference_sheet_paths") or {}
        wp_raw = rpaths.get("wide") or rpaths.get("establishing")
        wp = resolve_project_asset(
            pdir,
            wp_raw,
            [
                pdir / "references" / f"ref_{safe_lid}_establishing.png",
                pdir / "references" / f"ref_{safe_lid}_wide.png",
                pdir / "references" / f"ref_{lid}_establishing.png",
                pdir / "references" / f"ref_{lid}_wide.png",
            ],
        )
        locs_out.append(
            {
                "id": lid,
                "name": loc.get("name"),
                "time_of_day": loc.get("time_of_day", ""),
                "ref_url": _file_url_for(pdir, wp) if wp is not None else "",
            }
        )

    zips = list(pdir.rglob("*_desu.zip"))
    desu_rel = zips[0].relative_to(projects_dir).as_posix() if zips else None
    pdf_files = list((pdir / "pages").glob("*.pdf")) if (pdir / "pages").is_dir() else []
    pdf_url = f"/api/workbench/projects/{project_id}/files/{pdf_files[0].relative_to(pdir).as_posix()}" if pdf_files else None
    export_dir = pdir / "export"
    webtoon_files = (
        sorted(export_dir.glob("*_webtoon*.png"))
        if export_dir.is_dir()
        else []
    )
    webtoon_urls = [_file_url_for(pdir, wf) for wf in webtoon_files if _file_url_for(pdir, wf)]
    cbz_files = sorted(export_dir.glob("*.cbz")) if export_dir.is_dir() else []
    cbz_url = _file_url_for(pdir, cbz_files[0]) if cbz_files else None
    animatic_files = sorted(export_dir.glob("*_animatic*.html")) if export_dir.is_dir() else []
    animatic_html_url = _file_url_for(pdir, animatic_files[0]) if animatic_files else None
    active_language = str(wb_meta.get("active_language") or manifest.get("language") or "zh")
    if active_language not in ("zh", "en", "ja", "ko"):
        active_language = "zh"
    avail_raw = wb_meta.get("available_languages") if isinstance(wb_meta.get("available_languages"), list) else ["zh"]
    available_languages = [c for c in ("zh", "en", "ja", "ko") if c in set(avail_raw) | {"zh", active_language}]
    render_queue = _read_json(pdir / "render_queue.json")

    source_pages_count = sum(1 for pg_o in pages_out if pg_o.get("has_source_page"))
    m_style = manifest.get("style") if isinstance(manifest.get("style"), dict) else {}
    active_style_tpl_id = str(
        wb_meta.get("active_style_template_id")
        or (wb_meta.get("style_bible") or {}).get("active_style_template_id")
        or m_style.get("style_template_id")
        or ""
    ).strip()
    active_style_tpl_name = str(
        wb_meta.get("style_template_name")
        or (wb_meta.get("style_bible") or {}).get("style_template_name")
        or ""
    ).strip()
    return {
        "id": project_id,
        "title": manifest.get("title") or project_id,
        "mode": manifest.get("mode") or "novel2manga",
        "language": manifest.get("language") or "zh",
        "active_language": active_language,
        "available_languages": available_languages,
        "style": manifest.get("style") or {},
        "style_template_id": active_style_tpl_id,
        "style_template_name": active_style_tpl_name,
        "desu_zip": desu_rel,
        "pdf_url": pdf_url,
        "webtoon_url": webtoon_urls[0] if webtoon_urls else None,
        "webtoon_urls": webtoon_urls,
        "cbz_url": cbz_url,
        "animatic_html_url": animatic_html_url,
        "has_source_pages": source_pages_count > 0,
        "source_pages_count": source_pages_count,
        "pages": pages_out,
        "characters": chars_out,
        "locations": locs_out,
        "render_queue": render_queue,
        "workbench_meta": wb_meta,
    }


def render_live_page_preview_bytes(projects_dir: Path, project_id: str, page_num: int, max_width: int = 720) -> bytes:
    """Render an instant live preview PNG of a page — even while only SOME panels have finished drawing."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest = _read_json(pdir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError("manifest.json missing")
    style = manifest.get("style") or {}
    cw = int(style.get("page_width") or 1240)
    ch = int(style.get("page_height") or 1754)
    page_data = next((p for p in (manifest.get("pages") or []) if int(p.get("page") or 0) == int(page_num)), None)
    if not page_data:
        raise FileNotFoundError(f"Page {page_num} not found")

    panels = sorted(page_data.get("panels") or [], key=lambda x: int(x.get("index_in_page") or 0))
    resolved_panels = [
        resolve_project_asset(pdir, p.get("image_path"), [pdir / "panels" / f"{p.get('id')}.png"])
        for p in panels
    ]
    all_done = bool(panels) and all(rp is not None for rp in resolved_panels)
    cp_resolved = resolve_project_asset(
        pdir,
        page_data.get("composed_image_path"),
        [pdir / "pages" / f"page_{int(page_num):02d}.png"],
    )
    if all_done and cp_resolved is not None:
        try:
            cp_mtime = cp_resolved.stat().st_mtime
            stale_cp = any(rp is not None and rp.stat().st_mtime > cp_mtime + 0.05 for rp in resolved_panels)
        except OSError:
            stale_cp = False
        if not stale_cp:
            im = Image.open(cp_resolved).convert("RGB")
            if im.width > max_width:
                s = max_width / im.width
                im = im.resize((max_width, max(1, int(round(im.height * s)))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            return buf.getvalue()

    scale = min(1.0, max_width / max(1, cw))
    w = max(1, int(round(cw * scale)))
    h = max(1, int(round(ch * scale)))
    canvas_img = Image.new("RGB", (w, h), (248, 249, 252))
    draw = ImageDraw.Draw(canvas_img)

    for idx_ord, (pnl, img_resolved) in enumerate(zip(panels, resolved_panels), start=1):
        rect = pnl.get("rect") or [0, 0, cw, ch]
        rx, ry, rw, rh = [int(round(v * scale)) for v in rect]
        poly_raw = pnl.get("polygon") or []
        poly_pts = (
            [(pt[0] * scale, pt[1] * scale) for pt in poly_raw]
            if poly_raw
            else [(rx, ry), (rx + rw, ry), (rx + rw, ry + rh), (rx, ry + rh)]
        )

        if img_resolved is not None:
            try:
                art = Image.open(img_resolved).convert("RGB")
                sx = max(1, rw) / max(1, art.width)
                sy = max(1, rh) / max(1, art.height)
                sc = max(sx, sy)
                nw, nh = max(1, int(round(art.width * sc))), max(1, int(round(art.height * sc)))
                art = art.resize((nw, nh), Image.Resampling.LANCZOS)
                ox = max(0, (nw - rw) // 2)
                oy = max(0, (nh - rh) // 2)
                cropped = art.crop((ox, oy, ox + max(1, rw), oy + max(1, rh)))

                mask = Image.new("L", (w, h), 0)
                ImageDraw.Draw(mask).polygon(poly_pts, fill=255)
                layer = Image.new("RGB", (w, h), (255, 255, 255))
                layer.paste(cropped, (rx, ry))
                canvas_img = Image.composite(layer, canvas_img, mask)
                draw = ImageDraw.Draw(canvas_img)
            except Exception:
                draw.polygon(poly_pts, fill=(228, 232, 240))
        else:
            fill_col = (232, 238, 248) if pnl.get("status") != "failed" else (254, 242, 242)
            draw.polygon(poly_pts, fill=fill_col)
            cx = rx + rw // 2
            cy = ry + rh // 2
            panel_idx = pnl.get("index_in_page") or idx_ord
            label = f"#{panel_idx} {pnl.get('id', '')}"
            draw.text((max(rx + 8, cx - 32), max(ry + 8, cy - 6)), label, fill=(71, 85, 105))

        if not pnl.get("bleed"):
            draw.polygon(poly_pts, outline=(24, 24, 27), width=max(1, int(round(3 * scale))))

    buf = io.BytesIO()
    canvas_img.save(buf, format="PNG")
    return buf.getvalue()


def save_edited_page_png(
    projects_dir: Path,
    project_id: str,
    page_num: int,
    data_url: str,
) -> dict[str, Any]:
    """Save a fine-tuned canvas page PNG back into `<project>/pages/page_XX.png`."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
    raw = base64.b64decode(b64)
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    pages_dir = pdir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    out_path = pages_dir / f"page_{page_num:02d}.png"
    atomic_save_image(im, out_path, fmt="PNG")

    mpath = pdir / "manifest.json"
    manifest = _read_json(mpath)
    if isinstance(manifest, dict):
        for pg in manifest.get("pages") or []:
            if int(pg.get("page") or 0) == int(page_num):
                pg["composed_image_path"] = str(out_path)
        _write_json(mpath, manifest)

    return {
        "saved": str(out_path),
        "url": _file_url_for(pdir, out_path),
        "width": im.width,
        "height": im.height,
    }


def compose_project_artifacts(projects_dir: Path, project_id: str) -> dict[str, Any]:
    """Re-compose WYSIWYG pages (vertical CJK + kinsoku + directional tails), R2L PDF, and `*_desu.zip`."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    from mangaflow.core.config import MangaFlowConfig
    from mangaflow.postprocess.desu_bridge import export_desu_project

    with get_project_io_lock(pdir.name):
        cfg = MangaFlowConfig()
        manifest = load_normalized_manifest(pdir)
        wb = load_workbench_meta(pdir)
        defaults = wb.get("defaults") or {}
        for key, source in (("active_image_provider", "provider"), ("active_image_model", "model"),
                            ("active_comfy_architecture", "architecture")):
            if not manifest.metadata.get(key) and defaults.get(source):
                manifest.metadata[key] = defaults[source]
        # Heal any relocated panel image paths before composing
        for pg in manifest.pages:
            for pnl in pg.panels:
                resolved = resolve_project_asset(pdir, pnl.image_path, [pdir / "panels" / f"{pnl.id}.png"])
                if resolved is not None:
                    pnl.image_path = str(resolved)

        # Render crisp WYSIWYG composed pages directly from canonical `scene/page_XX.json` (commercial CJK lettering & tails!)
        from .scene_store import load_page_scene

        pages_dir = pdir / "pages"
        pages_dir.mkdir(parents=True, exist_ok=True)
        style_dict = manifest.style.model_dump(mode="json")
        rendered_page_paths: list[Path] = []
        for pg in sorted(manifest.pages, key=lambda x: int(x.page)):
            pg_num = int(pg.page)
            scene = load_page_scene(projects_dir, project_id, pg_num, refresh_panels=True)
            page_img = render_scene_page_image(
                pdir,
                pg.model_dump(mode="json"),
                scene,
                style_dict,
                resolve_project_asset,
            )
            out_png = pages_dir / f"page_{pg_num:02d}.png"
            atomic_save_image(page_img, out_png, fmt="PNG")
            pg.composed_image_path = str(out_png)
            rendered_page_paths.append(out_png)

        if not rendered_page_paths:
            raise ValueError("项目还没有页面，请先规划分镜。")
        pdf_target = pages_dir / f"{pdir.name}.pdf"
        export_pages_to_pdf(rendered_page_paths, pdf_target, style=style_dict, title=manifest.title,
                            language=wb.get("active_language") or manifest.language)
        manifest.output_pdf = str(pdf_target)
        # Build the editable archive from the same final page previews, without a second compositor.
        if cfg.desu.auto_export_project:
            manifest.desu_project_zip = export_desu_project(
                manifest, pdir / "export" / f"{pdir.name}_desu.zip", config=cfg,
                embed_reference_sheets=cfg.desu.embed_reference_sheets,
            )
        # Preserve extra scene/language fields absent from the engine's Pydantic model.
        latest = _read_json(pdir / "manifest.json")
        if not isinstance(latest, dict):
            raise ValueError("合页时项目清单不可读，请恢复后重试。")
        latest["output_pdf"] = manifest.output_pdf
        latest["desu_project_zip"] = manifest.desu_project_zip
        latest.setdefault("metadata", {}).update({k: v for k, v in manifest.metadata.items()
                                                  if k.startswith("active_") and k not in (latest.get("metadata") or {})})
        outputs = {pg.page: pg.composed_image_path for pg in manifest.pages}
        for pg in latest.get("pages") or []:
            number = int(pg.get("page") or 0)
            if number in outputs:
                pg["composed_image_path"] = outputs[number]
        _write_json(pdir / "manifest.json", latest)

        desu_rel = None
        if manifest.desu_project_zip and Path(manifest.desu_project_zip).is_file():
            desu_rel = Path(manifest.desu_project_zip).resolve().relative_to(projects_dir.resolve()).as_posix()
        pdf_url = None
        if manifest.output_pdf and Path(manifest.output_pdf).is_file():
            pdf_url = _file_url_for(pdir, Path(manifest.output_pdf))

        return {
            "project_id": project_id,
            "desu_zip": desu_rel,
            "pdf_url": pdf_url,
            "pages": len(manifest.pages),
        }


def inspect_publish_artwork(pdir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Check for missing or undecodable panel files before producing a release."""
    missing: list[str] = []
    invalid: list[str] = []
    empty: list[int] = []
    total = 0
    for page in manifest.get("pages") or []:
        panels = page.get("panels") or []
        if not panels:
            empty.append(int(page.get("page") or 0))
        for panel in panels:
            total += 1
            pid = str(panel.get("id") or "?")
            path = resolve_project_asset(pdir, panel.get("image_path"), [pdir / "panels" / f"{pid}.png"])
            if path is None:
                missing.append(pid)
                continue
            try:
                with Image.open(path) as image:
                    image.load()
            except (OSError, ValueError, Image.DecompressionBombError):
                invalid.append(pid)
    return {
        "complete": bool(total) and not (empty or missing or invalid),
        "total_panels": total, "rendered_panels": total - len(missing) - len(invalid),
        "missing_panels": missing, "invalid_panels": invalid, "empty_pages": empty,
    }


class IncompleteArtwork(ValueError):
    def __init__(self, report: dict[str, Any]):
        self.report = report
        ids = report["missing_panels"] + report["invalid_panels"]
        items = ", ".join(ids[:8] + [f"第 {n} 页" for n in report["empty_pages"][:4]])
        super().__init__(f"分格完成 {report['rendered_panels']}/{report['total_panels']}，"
                         f"缺图或图片损坏（{items}）。请补齐后发布，或明确选择导出草稿。")


def export_project_publishing_suite(
    projects_dir: Path,
    project_id: str,
    *,
    formats: list[str] | None = None,
    webtoon_width: int = 800,
    webtoon_gutter: int = 36,
    webtoon_max_height: int = 16000,
    recompose: bool = True,
    allow_draft: bool = False,
    language: str | None = None,
    aspect: str = "16:9",
    bgm_preset: str | None = None,
) -> dict[str, Any]:
    """Pro Publishing Export Suite: publication PDF, Webtoon strip PNG(s), universal CBZ, and offline HTML5 Animatic.

    Supports optional `language` (`zh|en|ja|ko`) for non-destructive localized editions (e.g. `{id}_en.cbz`
    with `<LanguageISO>en</LanguageISO>`, `{id}_en.pdf`, `{id}_en_animatic.html`) without mutating the live canvas!
    """
    from .animatic import export_project_animatic_html
    from .localization import build_localized_scene_view, normalize_lang_code
    from .scene_store import load_page_scene

    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest = _read_json(pdir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    raw_formats = [str(f).lower().strip() for f in (formats or ["pdf", "webtoon", "cbz"]) if str(f).strip()]
    if "all_with_animatic" in raw_formats:
        req_formats = ["pdf", "webtoon", "cbz", "animatic_html"]
    elif "all" in raw_formats or not raw_formats:
        req_formats = ["pdf", "webtoon", "cbz"]
    else:
        valid = {"pdf", "webtoon", "cbz", "animatic_html"}
        invalid = [f for f in raw_formats if f not in valid]
        if invalid:
            raise ValueError(
                f"Unsupported export format(s): {', '.join(invalid)}. Use 'pdf', 'webtoon', 'cbz', or 'animatic_html'."
            )
        req_formats = list(dict.fromkeys(raw_formats))

    if not manifest.get("pages"):
        raise ValueError("项目还没有页面，请先规划分镜。")
    artwork = inspect_publish_artwork(pdir, manifest)
    draft = not artwork["complete"]
    if draft and not allow_draft:
        raise IncompleteArtwork(artwork)

    wb_meta = load_workbench_meta(pdir)
    active_lang = str(wb_meta.get("active_language") or manifest.get("language") or "zh")
    if active_lang not in ("zh", "en", "ja", "ko"):
        active_lang = "zh"
    explicit_lang = normalize_lang_code(language) if (language and str(language).strip()) else None
    export_lang = explicit_lang or active_lang
    use_localized_temp = draft or export_lang != active_lang
    file_suffix = f"_{export_lang}" if explicit_lang or export_lang != "zh" else ""
    if draft:
        file_suffix += "_draft"

    pages_dir = pdir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    export_dir = pdir / "export"
    export_dir.mkdir(parents=True, exist_ok=True)

    composed_res: dict[str, Any] = {}
    existing_page_pngs = sorted(pages_dir.glob("page_*.png"))
    if not use_localized_temp and (recompose or "pdf" in req_formats or not existing_page_pngs):
        composed_res = compose_project_artifacts(projects_dir, project_id)

    fresh_manifest = _read_json(pdir / "manifest.json") or manifest
    pages_meta = sorted(fresh_manifest.get("pages") or [], key=lambda x: int(x.get("page") or 0))
    style = fresh_manifest.get("style") or {}

    tmp_lang_dir: Path | None = None
    page_paths: list[Path] = []
    page_image_overrides: dict[int, Path] = {}

    try:
        if use_localized_temp:
            tmp_lang_dir = export_dir / f"._tmp_lang_{export_lang}_{uuid.uuid4().hex[:6]}"
            tmp_lang_dir.mkdir(parents=True, exist_ok=True)
            for pg in pages_meta:
                pg_num = int(pg.get("page") or 1)
                scene = load_page_scene(projects_dir, project_id, pg_num, refresh_panels=True)
                loc_scene = build_localized_scene_view(scene, export_lang, style) if export_lang != active_lang else scene
                loc_img = render_scene_page_image(pdir, pg, loc_scene, style, resolve_project_asset)
                out_loc_png = tmp_lang_dir / f"page_{pg_num:02d}.png"
                atomic_save_image(loc_img, out_loc_png, fmt="PNG")
                page_paths.append(out_loc_png)
                page_image_overrides[pg_num] = out_loc_png
        else:
            for pg in pages_meta:
                pg_num = int(pg.get("page") or 1)
                rp = resolve_project_asset(pdir, pg.get("composed_image_path"), [pages_dir / f"page_{pg_num:02d}.png"])
                if rp is not None and rp.is_file():
                    page_paths.append(rp)
                    page_image_overrides[pg_num] = rp
            if not page_paths:
                page_paths = sorted(pages_dir.glob("page_*.png"))

        if not page_paths:
            raise ValueError("项目尚未生成可导出的漫画页面，请先完成逐格绘制或合页。")

        pdf_path: Path | None = None
        pdf_url: str | None = None
        if "pdf" in req_formats:
            if use_localized_temp:
                pdf_path = export_pages_to_pdf(
                    page_paths, export_dir / f"{project_id}{file_suffix}.pdf", style=style,
                    title=str(fresh_manifest.get("title") or project_id), language=export_lang,
                )
            else:
                pdf_path = pages_dir / f"{pdir.name}.pdf"
                if file_suffix:
                    edition = export_dir / f"{project_id}{file_suffix}.pdf"
                    atomic_write_bytes(edition, pdf_path.read_bytes())
                    pdf_path = edition
            pdf_url = _file_url_for(pdir, pdf_path)
            if not pdf_url:
                raise ValueError("未生成所选语言的 PDF，请重新合页。")

        desu_zip = composed_res.get("desu_zip")
        zips = list(pdir.rglob("*_desu.zip"))
        desu_zip_url = _file_url_for(pdir, zips[0]) if zips else None
        if desu_zip is None and zips:
            desu_zip = zips[0].resolve().relative_to(projects_dir.resolve()).as_posix()

        webtoon_paths: list[Path] = []
        webtoon_urls: list[str] = []
        cbz_path: Path | None = None
        cbz_url: str | None = None
        animatic_html_path: Path | None = None
        animatic_html_url: str | None = None
        animatic_beats = 0

        with get_project_io_lock(project_id):
            if "webtoon" in req_formats:
                out_wt = export_dir / f"{project_id}{file_suffix}_webtoon.png"
                webtoon_paths = export_pages_to_webtoon_strip(
                    page_paths,
                    out_wt,
                    target_width=int(webtoon_width or 800),
                    gutter_px=int(webtoon_gutter if webtoon_gutter is not None else 36),
                    max_strip_height=int(webtoon_max_height or 16000),
                )
                webtoon_urls = [_file_url_for(pdir, wp) for wp in webtoon_paths if _file_url_for(pdir, wp)]
            else:
                existing_wt = sorted(export_dir.glob("*_webtoon*.png"))
                webtoon_paths = existing_wt
                webtoon_urls = [_file_url_for(pdir, wp) for wp in existing_wt if _file_url_for(pdir, wp)]

            if "cbz" in req_formats:
                out_cbz = export_dir / f"{project_id}{file_suffix}.cbz"
                cbz_reading = "ltr" if export_lang in ("en", "ko") else str(style.get("reading_direction") or "rtl")
                cbz_path = export_pages_to_cbz(
                    page_paths,
                    out_cbz,
                    comic_info={
                        "title": str(fresh_manifest.get("title") or project_id),
                        "summary": str(fresh_manifest.get("source_story") or "")[:300],
                        "language": export_lang,
                        "reading_direction": cbz_reading,
                    },
                )
                cbz_url = _file_url_for(pdir, cbz_path)
            else:
                existing_cbz = sorted(export_dir.glob("*.cbz"))
                if existing_cbz:
                    cbz_path = existing_cbz[0]
                    cbz_url = _file_url_for(pdir, cbz_path)

            if "animatic_html" in req_formats:
                out_html = export_dir / f"{project_id}{file_suffix}_animatic.html"
                anim_res = export_project_animatic_html(
                    projects_dir,
                    project_id,
                    out_html,
                    language=export_lang,
                    aspect=aspect,
                    bgm_preset=bgm_preset,
                    page_image_overrides=page_image_overrides,
                )
                animatic_html_path = out_html
                animatic_html_url = _file_url_for(pdir, out_html)
                animatic_beats = int(anim_res.get("total_beats") or 0)
            else:
                existing_html = sorted(export_dir.glob("*_animatic*.html"))
                if existing_html:
                    animatic_html_path = existing_html[0]
                    animatic_html_url = _file_url_for(pdir, animatic_html_path)
    finally:
        if tmp_lang_dir is not None and tmp_lang_dir.exists():
            try:
                shutil.rmtree(tmp_lang_dir, ignore_errors=True)
            except OSError:
                pass

    return {
        "ok": True,
        "project_id": project_id,
        "language": export_lang,
        "pages": len(page_paths),
        "formats_exported": req_formats,
        "draft": draft,
        "artwork": artwork,
        "pdf_url": pdf_url,
        "pdf_path": str(pdf_path) if pdf_path else None,
        "webtoon_url": webtoon_urls[0] if webtoon_urls else None,
        "webtoon_urls": webtoon_urls,
        "webtoon_paths": [str(wp) for wp in webtoon_paths],
        "cbz_url": cbz_url,
        "cbz_path": str(cbz_path) if cbz_path else None,
        "animatic_html_url": animatic_html_url,
        "animatic_html_path": str(animatic_html_path) if animatic_html_path else None,
        "animatic_beats": animatic_beats,
        "desu_zip": desu_zip,
        "desu_zip_url": desu_zip_url,
    }


def export_project_collector_bundle(
    projects_dir: Path,
    project_id: str,
    *,
    include_pages_png: bool = False,
    include_source_pages: bool = False,
) -> dict[str, Any]:
    """1-Click Collector's Edition Master Bundle (`{project_id}_collector_bundle.zip`).

    Packages all existing project exports (PDF + CBZ + Webtoon PNG + Living HTML5 + MP4/SRT + Cover + clean README.txt)
    into a single sleek archive under `<project>/export/` with instant HTTP download URL.
    """
    from .bgm_studio import _recommend_bgm_from_text

    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest = _read_json(pdir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    title = str(manifest.get("title") or project_id)
    mode = str(manifest.get("mode") or "novel2manga")
    style_preset = str((manifest.get("style") or {}).get("preset") or "")
    pages_meta = sorted(manifest.get("pages") or [], key=lambda x: int(x.get("page") or 0))
    total_pages = len(pages_meta)
    total_panels = sum(len(pg.get("panels") or []) for pg in pages_meta)

    wb_meta = load_workbench_meta(pdir)
    active_lang = str(wb_meta.get("active_language") or manifest.get("language") or "zh")
    anim_cfg = _read_json(pdir / "animatic_config.json") or {}
    living_map = anim_cfg.get("living_panels") if isinstance(anim_cfg, dict) else {}
    living_count = sum(
        1
        for spec in (living_map.values() if isinstance(living_map, dict) else [])
        if isinstance(spec, dict) and str(spec.get("mode") or "") in ("living_fx", "gflow_video")
    )
    bgm_id = str(anim_cfg.get("bgm_preset") or "").strip().lower() if isinstance(anim_cfg, dict) else ""
    if not bgm_id:
        bgm_id = _recommend_bgm_from_text(f"{title} {manifest.get('source_story') or ''}"[:800])

    export_dir = pdir / "export"
    export_dir.mkdir(parents=True, exist_ok=True)
    bundle_name = f"{project_id}_collector_bundle.zip"
    bundle_path = export_dir / bundle_name

    # Collect existing export artifacts cleanly without re-nesting prior collector zips
    scan_dirs = [pdir / "pages", export_dir, pdir]
    seen_real: set[Path] = set()
    entries: list[tuple[str, str, Path]] = []  # (kind, archive_path, disk_path)
    used_arc_names: set[str] = {"README.txt"}

    def _add_entry(kind: str, folder: str, fpath: Path, custom_name: str | None = None) -> None:
        rp = fpath.resolve()
        if rp in seen_real or not rp.is_file():
            return
        seen_real.add(rp)
        fname = custom_name or fpath.name
        arc = f"{folder}/{fname}" if folder else fname
        if arc in used_arc_names:
            stem, suf = Path(fname).stem, Path(fname).suffix
            n = 2
            while f"{folder}/{stem}_{n}{suf}" in used_arc_names:
                n += 1
            arc = f"{folder}/{stem}_{n}{suf}"
        used_arc_names.add(arc)
        entries.append((kind, arc, rp))

    for sdir in scan_dirs:
        if not sdir.is_dir():
            continue
        for f in sorted(sdir.iterdir(), key=lambda p: p.name.lower()):
            if not f.is_file() or f.name.startswith("."):
                continue
            lname = f.name.lower()
            if lname.endswith("_collector_bundle.zip") or lname.endswith("_desu.zip"):
                continue
            ext = f.suffix.lower()
            if ext == ".pdf":
                _add_entry("pdf", "print_pdf", f)
            elif ext == ".cbz":
                _add_entry("cbz", "comic_cbz", f)
            elif ext == ".png" and "webtoon" in lname:
                _add_entry("webtoon_png", "webtoon_png", f)
            elif ext == ".png" and "share_poster" in lname:
                _add_entry("share_poster", "share_poster", f)
            elif ext == ".html":
                _add_entry("animatic_html", "living_html5", f)
            elif ext == ".mp4":
                _add_entry("mp4", "motion_video", f)
            elif ext == ".srt":
                _add_entry("srt", "motion_video", f)

    # Always include Page 1 cover artwork when available
    cover_path: Path | None = None
    cover_url = ""
    for pg in pages_meta:
        pg_num = int(pg.get("page") or 1)
        cand = resolve_project_asset(pdir, pg.get("composed_image_path"), [pdir / "pages" / f"page_{pg_num:02d}.png"])
        if cand is not None and cand.is_file():
            cover_path = cand
            cover_url = f"{_file_url_for(pdir, cand)}?t={int(cand.stat().st_mtime * 1000)}"
            _add_entry("cover", "", cand, custom_name=f"cover_page_{pg_num:02d}.png")
            break

    # Optional individual composed pages or source pages (also auto-fallback to pages_png if zero export files exist yet)
    has_primary_export = any(k in ("pdf", "cbz", "webtoon_png", "animatic_html", "mp4") for k, _, _ in entries)
    if include_pages_png or not has_primary_export:
        for pg in pages_meta:
            pg_num = int(pg.get("page") or 1)
            cand = resolve_project_asset(pdir, pg.get("composed_image_path"), [pdir / "pages" / f"page_{pg_num:02d}.png"])
            if cand is not None and cand.is_file():
                _add_entry("page_png", "pages_png", cand, custom_name=f"page_{pg_num:02d}.png")

    if include_source_pages and (pdir / "source_pages").is_dir():
        for spf in sorted((pdir / "source_pages").iterdir(), key=lambda p: p.name.lower()):
            if spf.is_file() and spf.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                _add_entry("source_page", "source_pages", spf)

    included_formats = sorted({k for k, _, _ in entries if k in ("pdf", "cbz", "webtoon_png", "share_poster", "animatic_html", "mp4", "srt")})
    expected_formats = ["pdf", "cbz", "webtoon_png", "animatic_html", "mp4", "srt"]
    missing_formats = [fmt for fmt in expected_formats if fmt not in included_formats]

    def _fmt_size(n: int) -> str:
        if n >= 1024 * 1024:
            return f"{n / (1024 * 1024):.2f} MB"
        if n >= 1024:
            return f"{n / 1024:.1f} KB"
        return f"{n} B"

    now_str = time.strftime("%Y-%m-%d %H:%M:%S")
    readme_lines = [
        "====================================================================",
        f"  MangaFlowStudio Collector's Edition Master Bundle",
        f"  《{title}》 ({project_id})",
        "====================================================================",
        "",
        f"Exported At   : {now_str}",
        f"Mode / Style  : {mode} / {style_preset or 'custom'}",
        f"Language      : {active_lang}",
        f"Pages / Panels: {total_pages} pages · {total_panels} panels · {living_count} living panels",
        f"BGM Mood      : {bgm_id}",
        "",
        "--------------------------------------------------------------------",
        "Included Deliverables",
        "--------------------------------------------------------------------",
    ]
    for kind, arc, rp in entries:
        readme_lines.append(f"  [{kind:<13}] {arc}  ({_fmt_size(rp.stat().st_size)})")
    if missing_formats:
        readme_lines.extend(
            [
                "",
                "Not Yet Exported (export anytime in MangaFlowStudio -> Export Suite):",
                "  " + ", ".join(missing_formats),
            ]
        )
    readme_lines.extend(
        [
            "",
            "--------------------------------------------------------------------",
            "How to Enjoy",
            "--------------------------------------------------------------------",
            "  - print_pdf/     : High-res publication PDF for print & tablet reading",
            "  - comic_cbz/     : Universal CBZ comic archive with ComicInfo.xml",
            "  - webtoon_png/   : Seamless vertical mobile long-strip PNG",
            "  - share_poster/  : 1200x1600 commercial release poster PNG (Xiaohongshu / Bilibili / X)",
            "  - living_html5/  : 100% offline interactive Living Manga HTML5 (open in any browser)",
            "  - motion_video/  : Zero-VRAM Dynamic Motion Manga MP4 + SRT subtitles",
            "",
            "Crafted with MangaFlowStudio 2100 Edition.",
            "",
        ]
    )
    readme_text = "\n".join(readme_lines)
    readme_bytes = readme_text.encode("utf-8")

    files_included: list[dict[str, Any]] = [
        {"archive_path": "README.txt", "kind": "readme", "size_bytes": len(readme_bytes)}
    ]

    with get_project_io_lock(project_id):
        tmp_zip = export_dir / f".{project_id}_collector_{uuid.uuid4().hex[:6]}.zip"
        try:
            with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                zf.writestr("README.txt", readme_bytes)
                for kind, arc, rp in entries:
                    # MP4/PNG/PDF/CBZ are already compressed; store MP4/CBZ directly for instant bundling speed!
                    comp = zipfile.ZIP_STORED if rp.suffix.lower() in {".mp4", ".cbz", ".png", ".jpg", ".jpeg", ".webp"} else zipfile.ZIP_DEFLATED
                    zf.write(rp, arcname=arc, compress_type=comp)
                    files_included.append(
                        {
                            "archive_path": arc,
                            "kind": kind,
                            "size_bytes": int(rp.stat().st_size),
                        }
                    )
            _windows_safe_replace(tmp_zip, bundle_path)
        finally:
            if tmp_zip.exists():
                tmp_zip.unlink(missing_ok=True)

    st = bundle_path.stat()
    ts_ms = int(st.st_mtime * 1000)
    return {
        "ok": True,
        "project_id": project_id,
        "title": title,
        "filename": bundle_name,
        "bundle_path": str(bundle_path),
        "download_url": f"/api/workbench/projects/{project_id}/export/file?name={bundle_name}&t={ts_ms}",
        "file_url": f"{_file_url_for(pdir, bundle_path)}?t={ts_ms}",
        "size_bytes": int(st.st_size),
        "included_count": len(files_included),
        "included_formats": included_formats,
        "missing_formats": missing_formats,
        "files_included": files_included,
        "cover_url": cover_url,
        "readme_preview": readme_text,
        "pages": total_pages,
        "living_panels_count": living_count,
    }


def reletter_project_offline(projects_dir: Path, project_id: str) -> dict[str, Any]:
    """Run zero-cost offline MangaFlow smart re-lettering + 2D non-overlapping solver & WYSIWYG re-compose."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    from mangaflow.core.config import MangaFlowConfig
    from mangaflow.pipeline.runner import MangaPipelineRunner
    from mangaflow.postprocess.lettering_placer import optimize_manifest_lettering_offline

    with get_project_io_lock(project_id):
        cfg = MangaFlowConfig()
        runner = MangaPipelineRunner(cfg, pdir, create_dirs=False)
        manifest = load_normalized_manifest(pdir)
        for pg in manifest.pages:
            for pnl in pg.panels:
                resolved = resolve_project_asset(pdir, pnl.image_path, [pdir / "panels" / f"{pnl.id}.png"])
                if resolved is not None:
                    pnl.image_path = str(resolved)
        updated = optimize_manifest_lettering_offline(manifest)
        # Guard portrait / tall hero panels against center-top head occlusion by narration/speech boxes
        for pg in manifest.pages:
            for pnl in pg.panels:
                rect = pnl.rect or [0, 0, 1000, 1000]
                rw, rh = max(1.0, float(rect[2])), max(1.0, float(rect[3]))
                if rh >= rw * 1.15 and pnl.texts:
                    for t in pnl.texts:
                        px, py = (float(t.pos[0]), float(t.pos[1])) if (t.pos and len(t.pos) >= 2) else (0.5, 0.2)
                        if 0.28 <= px <= 0.72 and 0.06 <= py <= 0.44:
                            t.pos = (0.78, 0.85)
        runner.save_manifest(manifest)

        # Rebuild every page scene through our 2D AABB non-overlapping solver & persist back to manifest + composed PNG!
        from .scene_store import rebuild_scene_from_manifest, save_page_scene

        pages_dir = pdir / "pages"
        pages_dir.mkdir(parents=True, exist_ok=True)
        style_dict = manifest.style.model_dump(mode="json")
        for pg in sorted(manifest.pages, key=lambda x: int(x.page)):
            pg_num = int(pg.page)
            scene = rebuild_scene_from_manifest(projects_dir, project_id, pg_num)
            save_page_scene(projects_dir, project_id, pg_num, scene)
            composed_im = render_scene_page_image(
                pdir,
                pg.model_dump(mode="json"),
                scene,
                style_dict,
                resolve_project_asset,
            )
            out_png = pages_dir / f"page_{pg_num:02d}.png"
            atomic_save_image(composed_im, out_png, fmt="PNG")
            pg.composed_image_path = str(out_png)

        # Re-read manifest (synced with resolved bubbles) and record composed_image_path
        fresh_m = _read_json(pdir / "manifest.json")
        if isinstance(fresh_m, dict):
            for pg_d in fresh_m.get("pages") or []:
                pg_n = int(pg_d.get("page") or 1)
                pg_d["composed_image_path"] = str(pages_dir / f"page_{pg_n:02d}.png")
            _write_json(pdir / "manifest.json", fresh_m)

    return {
        "project_id": project_id,
        "status": "ok",
        "updated_panels": updated,
        "pages": len(manifest.pages),
    }


def rollback_panel_version(projects_dir: Path, project_id: str, panel_id: str, version: int) -> dict[str, Any]:
    """Restore BOTH artwork AND generation parameters from an archived render version."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    versions = _panel_versions(pdir, panel_id)
    target_entry = next((v for v in versions if int(v.get("version") or 0) == int(version)), None)
    if target_entry is None:
        raise ValueError(f"Version {version} not found for panel '{panel_id}'")

    hist_dir = pdir / "history" / panel_id
    src_archived = resolve_project_asset(
        pdir,
        target_entry.get("archived_path"),
        [hist_dir / f"v{int(version):03d}.png", hist_dir / f"v{int(version)}.png"],
    )
    if src_archived is None:
        raise FileNotFoundError(f"Archived image missing for {panel_id} v{version}")

    dest = pdir / "panels" / f"{panel_id}.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(dest, src_archived.read_bytes())

    restored_im = Image.open(dest).convert("RGB")
    restored_w, restored_h = restored_im.size

    mpath = pdir / "manifest.json"
    manifest = _read_json(mpath)
    panel_manifest_entry: dict[str, Any] | None = None
    if isinstance(manifest, dict):
        for pg in manifest.get("pages") or []:
            for pnl in pg.get("panels") or []:
                if pnl.get("id") == panel_id:
                    panel_manifest_entry = pnl
                    break

    # Reconstruct/replace panel parameters cleanly so rollback reverts LoRAs, steps, cfg, sampler, scheduler, size, model, prompts, seed!
    gp_nested = target_entry.get("generation_params") if isinstance(target_entry.get("generation_params"), dict) else None
    if gp_nested:
        reverted_patch: dict[str, Any] = {
            **gp_nested,
            "active_version": int(version),
        }
    else:
        # Legacy version entry (only top-level provider/model/seed/prompt) -> restore clean baseline & restored image dims!
        raw_prov = coerce_provider_id(target_entry.get("provider") or "comfyui", target_entry)
        raw_model = target_entry.get("model") or (DEFAULT_ANIMA_MODEL if raw_prov == "comfyui" else "gemini-3.1-flash-image")
        if raw_prov == "comfyui" and str(raw_model).startswith(("gemini-", "gpt-", "dall-e", "agy-")):
            raw_model = DEFAULT_ANIMA_MODEL
        arch = _infer_architecture(raw_prov, str(raw_model), str(target_entry.get("architecture") or ""))
        baseline = _default_comfy_baseline(arch, str(raw_model))
        wb_defaults = (load_workbench_meta(pdir).get("defaults") or {})
        gen_sz = (panel_manifest_entry or {}).get("gen_size") or []
        orig_w = int(target_entry.get("width") or restored_w or (gen_sz[0] if len(gen_sz) >= 2 else 1024))
        orig_h = int(target_entry.get("height") or restored_h or (gen_sz[1] if len(gen_sz) >= 2 else 1024))
        reverted_patch = {
            "provider": raw_prov,
            "model": raw_model,
            "architecture": arch,
            "clip_name": str(target_entry.get("clip_name") or wb_defaults.get("clip_name") or baseline["clip_name"]),
            "vae_name": str(target_entry.get("vae_name") or wb_defaults.get("vae_name") or baseline["vae_name"]),
            "loras": list(target_entry.get("loras")) if isinstance(target_entry.get("loras"), list) else [],
            "steps": int(target_entry.get("steps") or wb_defaults.get("steps") or baseline["steps"]),
            "cfg": float(target_entry.get("cfg") or wb_defaults.get("cfg") or baseline["cfg"]),
            "sampler_name": str(target_entry.get("sampler_name") or wb_defaults.get("sampler_name") or baseline["sampler_name"]),
            "scheduler": str(target_entry.get("scheduler") or wb_defaults.get("scheduler") or baseline["scheduler"]),
            "width": orig_w,
            "height": orig_h,
            "denoise": float(
                target_entry.get("denoise")
                if target_entry.get("denoise") is not None
                else (wb_defaults.get("denoise") if wb_defaults.get("denoise") is not None else baseline["denoise"])
            ),
            "seed": int(target_entry.get("seed") if target_entry.get("seed") is not None else -1),
            "prompt_natural": str(target_entry.get("prompt") or ""),
            "prompt_danbooru": str(target_entry.get("prompt") or ""),
            "negative_prompt": str(target_entry.get("negative_prompt") or ""),
            "active_version": int(version),
        }

    # Replace panel entry in workbench_meta.json (do NOT carry over stale v2 keys!)
    save_workbench_panel_params(pdir, panel_id, reverted_patch, replace=True)

    # Update manifest.json panel fields to match rolled-back version
    if isinstance(manifest, dict) and panel_manifest_entry is not None:
        panel_manifest_entry["image_path"] = str(dest)
        if reverted_patch.get("seed") is not None:
            panel_manifest_entry["seed"] = int(reverted_patch["seed"])
        if reverted_patch.get("width") and reverted_patch.get("height"):
            panel_manifest_entry["gen_size"] = [int(reverted_patch["width"]), int(reverted_patch["height"])]
        if reverted_patch.get("prompt_natural"):
            panel_manifest_entry["prompt_natural"] = str(reverted_patch["prompt_natural"])
        if reverted_patch.get("prompt_danbooru"):
            panel_manifest_entry["prompt_danbooru"] = str(reverted_patch["prompt_danbooru"])
        if reverted_patch.get("negative_prompt") is not None:
            panel_manifest_entry["negative_prompt"] = str(reverted_patch["negative_prompt"])
        _write_json(mpath, manifest)

    full_params = get_panel_generation_params(pdir, panel_id)

    buf = io.BytesIO()
    restored_im.save(buf, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    return {
        "panel_id": panel_id,
        "version": int(version),
        "restored": target_entry,
        "image_data_url": data_url,
        "image_url": _file_url_for(pdir, dest),
        "generation_params": full_params,
    }


# ============================================================================
# Persistent Project Profile, Bible CRUD & Incremental Continuation Metadata
# ============================================================================

def _slugify_project_id(title: str) -> str:
    clean = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_-]+", "_", title.strip()).strip("_")
    return (clean[:36] or "manga") + "_" + time.strftime("%m%d_%H%M")


def _normalize_generation_defaults(raw: dict[str, Any], manifest: dict[str, Any], project_name: str) -> dict[str, Any]:
    m_meta = manifest.get("metadata") or {}
    raw_model = str(raw.get("model") or m_meta.get("active_image_model") or "")
    raw_provider = raw.get("provider") or m_meta.get("active_image_provider") or "comfyui"
    provider = coerce_provider_id(
        raw_provider,
        {
            "api_key": raw.get("api_key"),
            "base_url": raw.get("base_url"),
            "model": raw_model,
        },
    )
    raw_arch = str(raw.get("architecture") or m_meta.get("active_comfy_architecture") or m_meta.get("active_image_protocol") or "")
    architecture = _infer_architecture(provider, raw_model, raw_arch)
    baseline = _default_comfy_baseline(architecture, raw_model)
    default_model = (
        DEFAULT_MOSS_MODEL
        if (provider == "comfyui" and architecture == "moss_image")
        else (DEFAULT_ANIMA_MODEL if provider == "comfyui" else ("gpt-image-1" if str(raw.get("api_type") or "").lower() == "openai_compat" else "gemini-3.1-flash-image"))
    )
    model = raw_model or default_model
    if provider == "comfyui" and model.startswith(("gemini-", "gpt-", "dall-e", "agy-")):
        model = default_model
    elif provider == "external_api" and (model.startswith("agy-") or model.endswith((".safetensors", ".ckpt", ".gguf"))):
        model = default_model

    raw_clip_device = str(raw.get("clip_device") or baseline["clip_device"]).strip().lower()
    clip_device = raw_clip_device if raw_clip_device in ("default", "cpu") else "default"

    return {
        "provider": provider,
        "architecture": architecture,
        "model": model,
        "clip_name": str(raw.get("clip_name") or baseline["clip_name"]),
        "clip_device": clip_device,
        "vae_name": str(raw.get("vae_name") or baseline["vae_name"]),
        "vae_tiled": bool(raw.get("vae_tiled", baseline["vae_tiled"])),
        "steps": int(raw.get("steps") or baseline["steps"]),
        "cfg": float(raw.get("cfg") or baseline["cfg"]),
        "sampler_name": str(raw.get("sampler_name") or baseline["sampler_name"]),
        "scheduler": str(raw.get("scheduler") or baseline["scheduler"]),
        "denoise": float(raw.get("denoise") if raw.get("denoise") is not None else baseline["denoise"]),
        "flow_shift": (
            float(raw["flow_shift"])
            if raw.get("flow_shift") is not None
            else (DEFAULT_MOSS_SETTINGS["flow_shift"] if architecture == "moss_image" else None)
        ),
        "loras": list(raw.get("loras")) if isinstance(raw.get("loras"), list) else [],
        "planner_mode": str(raw.get("planner_mode") or "auto"),
        "api_type": str(raw.get("api_type") or "nano_banana"),
        "base_url": str(raw.get("base_url") or ""),
        "api_key": str(raw.get("api_key") or ""),
        "protocol": str(raw.get("protocol") or "interactions"),
        "image_size": str(raw.get("image_size") or "2K"),
        # MOSS-Image consistency controls
        "moss_use_json_layout": bool(raw.get("moss_use_json_layout", DEFAULT_MOSS_SETTINGS["moss_use_json_layout"])),
        "moss_skip_neg_layer": raw.get("moss_skip_neg_layer", DEFAULT_MOSS_SETTINGS["moss_skip_neg_layer"]),
        "moss_kv_cache": bool(raw.get("moss_kv_cache", DEFAULT_MOSS_SETTINGS["moss_kv_cache"])),
        "moss_charref_lora": str(
            raw.get("moss_charref_lora")
            if raw.get("moss_charref_lora") is not None
            else DEFAULT_MOSS_SETTINGS["moss_charref_lora"]
        ),
        "moss_charref_strength": float(
            raw.get("moss_charref_strength")
            if raw.get("moss_charref_strength") is not None
            else DEFAULT_MOSS_SETTINGS["moss_charref_strength"]
        ),
        "moss_image_strength": float(
            raw.get("moss_image_strength")
            if raw.get("moss_image_strength") is not None
            else DEFAULT_MOSS_SETTINGS["moss_image_strength"]
        ),
        "moss_charref_crop_single_view": bool(
            raw.get("moss_charref_crop_single_view", DEFAULT_MOSS_SETTINGS["moss_charref_crop_single_view"])
        ),
        "moss_edit_node_mode": str(raw.get("moss_edit_node_mode") or DEFAULT_MOSS_SETTINGS["moss_edit_node_mode"]),
        "moss_edit_format": str(raw.get("moss_edit_format") or DEFAULT_MOSS_SETTINGS["moss_edit_format"]),
        # BiRefNet Foreground-Protected Background-Only De-detailing defaults
        "bg_dedetail_enabled": bool(raw.get("bg_dedetail_enabled", DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_enabled"])),
        "bg_dedetail_denoise": round(
            max(
                0.05,
                min(
                    0.95,
                    float(
                        raw.get("bg_dedetail_denoise")
                        if raw.get("bg_dedetail_denoise") is not None
                        else DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_denoise"]
                    ),
                ),
            ),
            3,
        ),
        "bg_dedetail_tweaker_lora": str(
            raw.get("bg_dedetail_tweaker_lora")
            if raw.get("bg_dedetail_tweaker_lora") is not None
            else DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_tweaker_lora"]
        ),
        "bg_dedetail_tweaker_strength": round(
            max(
                -2.0,
                min(
                    2.0,
                    float(
                        raw.get("bg_dedetail_tweaker_strength")
                        if raw.get("bg_dedetail_tweaker_strength") is not None
                        else DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_tweaker_strength"]
                    ),
                ),
            ),
            3,
        ),
        "bg_dedetail_style_lora": str(
            raw.get("bg_dedetail_style_lora")
            if raw.get("bg_dedetail_style_lora") is not None
            else DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_style_lora"]
        ),
        "bg_dedetail_style_strength": round(
            max(
                -2.0,
                min(
                    2.0,
                    float(
                        raw.get("bg_dedetail_style_strength")
                        if raw.get("bg_dedetail_style_strength") is not None
                        else DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_style_strength"]
                    ),
                ),
            ),
            3,
        ),
        "bg_dedetail_fg_expand": max(
            0,
            min(
                64,
                int(
                    raw.get("bg_dedetail_fg_expand")
                    if raw.get("bg_dedetail_fg_expand") is not None
                    else DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_fg_expand"]
                ),
            ),
        ),
        "bg_dedetail_feather": round(
            max(
                0.0,
                min(
                    48.0,
                    float(
                        raw.get("bg_dedetail_feather")
                        if raw.get("bg_dedetail_feather") is not None
                        else DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_feather"]
                    ),
                ),
            ),
            2,
        ),
        "bg_dedetail_steps": max(
            4,
            min(
                60,
                int(
                    raw.get("bg_dedetail_steps")
                    if raw.get("bg_dedetail_steps") is not None
                    else DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_steps"]
                ),
            ),
        ),
        "bg_dedetail_cfg": round(
            max(
                0.5,
                min(
                    15.0,
                    float(
                        raw.get("bg_dedetail_cfg")
                        if raw.get("bg_dedetail_cfg") is not None
                        else DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_cfg"]
                    ),
                ),
            ),
            2,
        ),
        "bg_dedetail_prompt": str(
            raw.get("bg_dedetail_prompt")
            if raw.get("bg_dedetail_prompt") is not None
            else DEFAULT_BG_DEDETAIL_SETTINGS["bg_dedetail_prompt"]
        ),
        "auto_visual_qa": bool(raw.get("auto_visual_qa", True)),
        "auto_quality_gate": bool(raw.get("auto_quality_gate", True)),
        "max_repair_retries": max(
            0,
            min(3, int(raw.get("max_repair_retries") if raw.get("max_repair_retries") is not None else 2)),
        ),
    }


def get_project_config(projects_dir: Path, project_id: str) -> dict[str, Any]:
    """Return full persistent project configuration: script/cursor, characters, locations, style, and generation defaults."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest_raw = _read_json(pdir / "manifest.json")
    if not isinstance(manifest_raw, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")
    manifest = normalize_legacy_manifest_dict(manifest_raw)
    wb_meta = load_workbench_meta(pdir)
    defaults = wb_meta.get("defaults") if isinstance(wb_meta.get("defaults"), dict) else {}
    script_meta = wb_meta.get("script") if isinstance(wb_meta.get("script"), dict) else {}
    m_meta = manifest.get("metadata") if isinstance(manifest.get("metadata"), dict) else {}

    source_story = str(
        manifest.get("source_story")
        or manifest.get("source_text")
        or manifest.get("story_text")
        or script_meta.get("source_story")
        or ""
    )
    source_path = str(script_meta.get("source_path") or m_meta.get("source_path") or "")
    cursor_char_offset = int(script_meta.get("cursor_char_offset") or m_meta.get("cursor_char_offset") or 0)
    cursor_chapter = script_meta.get("cursor_chapter") or m_meta.get("cursor_chapter")

    pages = sorted(manifest.get("pages") or [], key=lambda x: int(x.get("page") or 0))
    pending_pages: list[int] = []
    completed_pages: list[int] = []
    for pg in pages:
        pg_num = int(pg.get("page") or 1)
        pnls = pg.get("panels") or []
        done_n = sum(
            1
            for pnl in pnls
            if resolve_project_asset(pdir, pnl.get("image_path"), [pdir / "panels" / f"{pnl.get('id')}.png"]) is not None
        )
        if pnls and done_n == len(pnls):
            completed_pages.append(pg_num)
        else:
            pending_pages.append(pg_num)
    max_page_num = max((int(pg.get("page") or 0) for pg in pages), default=0)

    chars_full: list[dict[str, Any]] = []
    for ch in manifest.get("characters") or []:
        if not isinstance(ch, dict):
            continue
        cid = str(ch.get("id") or "")
        rp = resolve_project_asset(pdir, ch.get("reference_sheet_path"), [pdir / "references" / f"ref_{cid}.png"])
        slots = ch.get("slots") if isinstance(ch.get("slots"), dict) else {}
        chars_full.append(
            {
                "id": cid,
                "name": str(ch.get("name") or cid),
                "role_summary": str(ch.get("role_summary") or ""),
                "gender_tag": str(ch.get("gender_tag") or "1girl"),
                "age_appearance": str(ch.get("age_appearance") or ""),
                "slots": {
                    "head": str(slots.get("head") or ""),
                    "upper": str(slots.get("upper") or ""),
                    "lower": str(slots.get("lower") or ""),
                    "signature_anchor": str(slots.get("signature_anchor") or ""),
                    "monochrome_translation": str(slots.get("monochrome_translation") or ""),
                    "canonical_palette": str(slots.get("canonical_palette") or ""),
                },
                "state_variants": dict(ch.get("state_variants") or {}),
                "state_reference_paths": dict(ch.get("state_reference_paths") or {}),
                "reference_sheet_path": str(rp) if rp is not None else str(ch.get("reference_sheet_path") or ""),
                "ref_url": _file_url_for(pdir, rp) if rp is not None else "",
                "lora_name": str(ch.get("lora_name") or ""),
                "lora_strength": float(ch.get("lora_strength") if ch.get("lora_strength") is not None else 0.75),
                "lora_trigger": str(ch.get("lora_trigger") or ""),
            }
        )

    locs_full: list[dict[str, Any]] = []
    for loc in manifest.get("locations") or []:
        if not isinstance(loc, dict):
            continue
        lid = str(loc.get("id") or "")
        wp_raw = (loc.get("reference_sheet_paths") or {}).get("wide")
        wp = resolve_project_asset(pdir, wp_raw, [pdir / "references" / f"ref_{lid}_wide.png"])
        locs_full.append(
            {
                "id": lid,
                "name": str(loc.get("name") or lid),
                "time_of_day": str(loc.get("time_of_day") or "day"),
                "lighting": str(loc.get("lighting") or ""),
                "architecture_and_props": str(loc.get("architecture_and_props") or ""),
                "monochrome_translation": str(loc.get("monochrome_translation") or ""),
                "reference_sheet_paths": dict(loc.get("reference_sheet_paths") or {}),
                "ref_url": _file_url_for(pdir, wp) if wp is not None else "",
            }
        )

    gen_defaults = _normalize_generation_defaults(defaults, manifest, pdir.name)
    m_style_cfg = manifest.get("style") if isinstance(manifest.get("style"), dict) else {}
    return {
        "project_id": project_id,
        "title": str(manifest.get("title") or project_id),
        "mode": str(manifest.get("mode") or "novel2manga"),
        "language": str(manifest.get("language") or "zh"),
        "script": {
            "source_path": source_path,
            "source_story": source_story,
            "cursor_char_offset": cursor_char_offset,
            "cursor_chapter": cursor_chapter,
            "total_chars": len(source_story),
        },
        "style": manifest.get("style") or {},
        "style_template_id": str(wb_meta.get("active_style_template_id") or m_style_cfg.get("style_template_id") or "").strip(),
        "style_template_name": str(wb_meta.get("style_template_name") or "").strip(),
        "characters": chars_full,
        "locations": locs_full,
        "generation_defaults": gen_defaults,
        "progress": {
            "total_pages": len(pages),
            "completed_pages": completed_pages,
            "pending_pages": pending_pages,
            "next_page_num": max_page_num + 1,
        },
    }


def create_project(projects_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Create a standalone persistent MangaFlowStudio project with script, bible, style, and generation defaults."""
    from mangaflow.core.models import CharacterBible, CharacterLayeredSlots, LocationBible, ProjectManifest
    from mangaflow.core.styles import build_style_spec

    resolved_style_tpl: dict[str, Any] | None = None
    if str(payload.get("style_template_id") or "").strip():
        from .style_template_library import hydrate_payload_with_style_template

        payload, resolved_style_tpl = hydrate_payload_with_style_template(payload)

    title = str(payload.get("title") or "未命名漫画项目").strip()
    raw_pid = str(payload.get("project_id") or "").strip()
    project_id = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_-]+", "_", raw_pid).strip("_") if raw_pid else _slugify_project_id(title)
    pdir = (projects_dir.resolve() / project_id).resolve()
    if not pdir.is_relative_to(projects_dir.resolve()):
        raise ValueError("Invalid project_id")
    if (pdir / "manifest.json").is_file():
        project_id = f"{project_id}_{int(time.time()) % 10000}"
        pdir = (projects_dir.resolve() / project_id).resolve()

    for sub in ("references", "panels", "pages", "export", "history"):
        (pdir / sub).mkdir(parents=True, exist_ok=True)

    mode = str(payload.get("mode") or "novel2manga")
    if mode not in ("novel2manga", "manga2manga"):
        mode = "novel2manga"
    language = str(payload.get("language") or "zh")

    style_payload = payload.get("style") if isinstance(payload.get("style"), dict) else {}
    style_preset = str(payload.get("style_preset") or style_payload.get("preset") or "monochrome_seinen")
    style_ov = {k: v for k, v in style_payload.items() if k != "preset" and v is not None}
    if isinstance(payload.get("style_overrides"), dict):
        style_ov.update({k: v for k, v in payload["style_overrides"].items() if v is not None})
    style = build_style_spec(style_preset, style_ov)

    source_story = str(payload.get("source_story") or payload.get("story") or "").strip()
    source_path = str(payload.get("source_path") or "").strip()
    # Only read source_path as text when mode is novel2manga AND extension is a text novel (.txt/.md)!
    # Never dump binary PDF/CBZ/MOBI bytes into manifest.source_story (QA-V2-R1-03).
    if (
        mode == "novel2manga"
        and not source_story
        and source_path
        and Path(source_path).is_file()
        and Path(source_path).suffix.lower() in {".txt", ".md"}
    ):
        try:
            from mangaflow.core.novel_loader import load_novel_text

            source_story = load_novel_text(Path(source_path))[:120000]
        except Exception:
            source_story = Path(source_path).read_text(encoding="utf-8", errors="replace")[:120000]

    chars_in = payload.get("characters") if isinstance(payload.get("characters"), list) else []
    characters: list[CharacterBible] = []
    for idx, ch in enumerate(chars_in):
        if not isinstance(ch, dict):
            continue
        cid = str(ch.get("id") or f"char_{idx + 1}").strip()
        slots_d = ch.get("slots") if isinstance(ch.get("slots"), dict) else {}
        slot_kwargs = {"head": "", **{k: str(v) for k, v in slots_d.items() if k in CharacterLayeredSlots.model_fields}}
        characters.append(
            CharacterBible(
                id=cid,
                name=str(ch.get("name") or cid).strip(),
                role_summary=str(ch.get("role_summary") or ""),
                gender_tag=str(ch.get("gender_tag") or "1girl"),
                age_appearance=str(ch.get("age_appearance") or ""),
                slots=CharacterLayeredSlots(**slot_kwargs),
                state_variants=dict(ch.get("state_variants") or {}),
                reference_sheet_path=str(ch.get("reference_sheet_path") or "") or None,
                lora_name=str(ch.get("lora_name") or ""),
                lora_strength=float(ch.get("lora_strength") if ch.get("lora_strength") is not None else 0.75),
                lora_trigger=str(ch.get("lora_trigger") or ""),
            )
        )

    locs_in = payload.get("locations") if isinstance(payload.get("locations"), list) else []
    locations: list[LocationBible] = []
    for idx, loc in enumerate(locs_in):
        if not isinstance(loc, dict):
            continue
        lid = str(loc.get("id") or f"loc_{idx + 1}").strip()
        locations.append(
            LocationBible(
                id=lid,
                name=str(loc.get("name") or lid).strip(),
                time_of_day=str(loc.get("time_of_day") or "day"),
                lighting=str(loc.get("lighting") or ""),
                architecture_and_props=str(loc.get("architecture_and_props") or ""),
                monochrome_translation=str(loc.get("monochrome_translation") or ""),
            )
        )

    raw_gen = payload.get("generation_defaults") if isinstance(payload.get("generation_defaults"), dict) else {}
    for k in (
        "provider", "architecture", "model", "clip_name", "clip_device", "vae_name", "vae_tiled",
        "steps", "cfg", "sampler_name", "scheduler", "denoise", "flow_shift", "loras", "planner_mode",
        "api_type", "base_url", "api_key", "protocol", "image_size",
        "moss_use_json_layout", "moss_skip_neg_layer", "moss_kv_cache", "moss_charref_lora",
        "moss_charref_strength", "moss_image_strength", "moss_charref_crop_single_view",
        "bg_dedetail_enabled", "bg_dedetail_denoise", "bg_dedetail_tweaker_lora",
        "bg_dedetail_tweaker_strength", "bg_dedetail_style_lora", "bg_dedetail_style_strength",
        "bg_dedetail_fg_expand", "bg_dedetail_feather", "bg_dedetail_steps", "bg_dedetail_cfg",
        "bg_dedetail_prompt",
    ):
        if k in payload and payload[k] is not None and k not in raw_gen:
            raw_gen[k] = payload[k]

    manifest = ProjectManifest(
        project_id=project_id,
        title=title,
        mode=mode,  # type: ignore[arg-type]
        language=language,
        style=style,
        source_story=source_story,
        characters=characters,
        locations=locations,
        pages=[],
        metadata={
            "source_path": source_path,
            "cursor_char_offset": 0,
        },
    )
    gen_defaults = _normalize_generation_defaults(raw_gen, manifest.model_dump(mode="json"), project_id)
    manifest.metadata["active_image_provider"] = gen_defaults["provider"]
    manifest.metadata["active_image_model"] = gen_defaults["model"]
    manifest.metadata["active_comfy_architecture"] = gen_defaults["architecture"]
    if resolved_style_tpl is not None:
        manifest.metadata["active_style_template_id"] = resolved_style_tpl["id"]
        manifest.metadata["style_template_name"] = resolved_style_tpl["name"]
    (pdir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    wb_meta: dict[str, Any] = {
        "defaults": gen_defaults,
        "script": {
            "source_path": source_path,
            "cursor_char_offset": 0,
            "cursor_chapter": None,
        },
        "panels": {},
    }
    if resolved_style_tpl is not None:
        wb_meta["active_style_template_id"] = resolved_style_tpl["id"]
        wb_meta["style_template_name"] = resolved_style_tpl["name"]
        wb_meta["style_bible"] = {
            "active_style_template_id": resolved_style_tpl["id"],
            "style_template_name": resolved_style_tpl["name"],
            "is_anime_like": bool(resolved_style_tpl.get("is_anime_like", True)),
            "locked_loras": list(gen_defaults.get("loras") or []),
        }
        if isinstance(resolved_style_tpl.get("lettering_fonts"), dict):
            wb_meta["lettering_fonts"] = {
                **resolved_style_tpl["lettering_fonts"],
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
    if isinstance(payload.get("workflow_gates"), dict):
        from .workflow_protocol import normalize_workflow_gates_config

        wb_meta["workflow_gates"] = normalize_workflow_gates_config(
            payload["workflow_gates"],
            mode=mode,
            pages=int(payload.get("pages") or 4),
            default_auto_approve=True,
        )
    _write_json(pdir / "workbench_meta.json", wb_meta)
    return get_project_config(projects_dir, project_id)


def update_project_config(projects_dir: Path, project_id: str, patch: dict[str, Any]) -> dict[str, Any]:
    """Persist edits to a project's script, character/location bible, style, and default generation config."""
    from mangaflow.core.models import CharacterBible, CharacterLayeredSlots, LocationBible, ProjectManifest
    from mangaflow.core.styles import build_style_spec

    pdir = _resolve_project_dir(projects_dir, project_id)
    mpath = pdir / "manifest.json"
    raw_manifest = _read_json(mpath)
    if not isinstance(raw_manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")
    manifest = ProjectManifest.model_validate(normalize_legacy_manifest_dict(raw_manifest))
    wb_meta = load_workbench_meta(pdir)
    defaults = wb_meta.setdefault("defaults", {})
    script_meta = wb_meta.setdefault("script", {})

    if patch.get("title") is not None and str(patch["title"]).strip():
        manifest.title = str(patch["title"]).strip()
    if patch.get("mode") in ("novel2manga", "manga2manga"):
        manifest.mode = patch["mode"]
    if patch.get("language") is not None and str(patch["language"]).strip():
        manifest.language = str(patch["language"]).strip()

    # Script / cursor updates
    script_patch = patch.get("script") if isinstance(patch.get("script"), dict) else {}
    if "source_story" in script_patch and script_patch["source_story"] is not None:
        manifest.source_story = str(script_patch["source_story"])
    elif "source_story" in patch and patch["source_story"] is not None:
        manifest.source_story = str(patch["source_story"])
    if "source_path" in script_patch and script_patch["source_path"] is not None:
        sp_str = str(script_patch["source_path"]).strip()
        script_meta["source_path"] = sp_str
        manifest.metadata["source_path"] = sp_str
        if (
            manifest.mode == "novel2manga"
            and not manifest.source_story
            and sp_str
            and Path(sp_str).is_file()
            and Path(sp_str).suffix.lower() in {".txt", ".md"}
        ):
            try:
                from mangaflow.core.novel_loader import load_novel_text

                manifest.source_story = load_novel_text(Path(sp_str))[:120000]
            except Exception:
                pass
    if "cursor_char_offset" in script_patch and script_patch["cursor_char_offset"] is not None:
        off = max(0, int(script_patch["cursor_char_offset"]))
        script_meta["cursor_char_offset"] = off
        manifest.metadata["cursor_char_offset"] = off
    if "cursor_chapter" in script_patch:
        script_meta["cursor_chapter"] = script_patch["cursor_chapter"]
        manifest.metadata["cursor_chapter"] = script_patch["cursor_chapter"]

    # Style updates (supports switching preset cleanly OR patching individual style fields!)
    if isinstance(patch.get("style"), dict):
        st_patch = patch["style"]
        cur_preset = manifest.style.preset
        next_preset = str(st_patch.get("preset") or cur_preset)
        if next_preset != cur_preset:
            ov = {k: v for k, v in st_patch.items() if k != "preset" and v is not None}
            manifest.style = build_style_spec(next_preset, ov)
        else:
            cur_dict = manifest.style.model_dump(mode="json")
            for k, v in st_patch.items():
                if v is not None and k in cur_dict:
                    cur_dict[k] = v
            manifest.style = manifest.style.model_validate(cur_dict)

    # Characters CRUD (preserves existing reference_sheet_path / state_reference_paths when omitted!)
    if isinstance(patch.get("characters"), list):
        old_by_id = {c.id: c for c in manifest.characters}
        new_chars: list[CharacterBible] = []
        for idx, ch in enumerate(patch["characters"]):
            if not isinstance(ch, dict):
                continue
            cid = str(ch.get("id") or f"char_{idx + 1}").strip()
            old = old_by_id.get(cid)
            slots_raw = ch.get("slots") if isinstance(ch.get("slots"), dict) else {}
            merged_slots = old.slots.model_dump() if old else {"head": ""}
            for sk, sv in slots_raw.items():
                if sk in CharacterLayeredSlots.model_fields and sv is not None:
                    merged_slots[sk] = str(sv)
            merged_slots.setdefault("head", "")
            ref_path = ch.get("reference_sheet_path")
            if not ref_path and old:
                ref_path = old.reference_sheet_path
            state_refs = ch.get("state_reference_paths")
            if not isinstance(state_refs, dict) and old:
                state_refs = dict(old.state_reference_paths)
            new_chars.append(
                CharacterBible(
                    id=cid,
                    name=str(ch.get("name") or (old.name if old else cid)).strip(),
                    role_summary=str(ch.get("role_summary") if ch.get("role_summary") is not None else (old.role_summary if old else "")),
                    gender_tag=str(ch.get("gender_tag") or (old.gender_tag if old else "1girl")),
                    age_appearance=str(ch.get("age_appearance") if ch.get("age_appearance") is not None else (old.age_appearance if old else "")),
                    slots=CharacterLayeredSlots(**merged_slots),
                    state_variants=dict(ch.get("state_variants")) if isinstance(ch.get("state_variants"), dict) else (dict(old.state_variants) if old else {}),
                    reference_sheet_id=old.reference_sheet_id if old else None,
                    reference_sheet_path=str(ref_path) if ref_path else None,
                    state_reference_paths=dict(state_refs or {}),
                    lora_name=str(ch.get("lora_name") if ch.get("lora_name") is not None else (old.lora_name if old else "")),
                    lora_strength=float(ch.get("lora_strength") if ch.get("lora_strength") is not None else (old.lora_strength if old else 0.75)),
                    lora_trigger=str(ch.get("lora_trigger") if ch.get("lora_trigger") is not None else (old.lora_trigger if old else "")),
                )
            )
        manifest.characters = new_chars

    # Locations CRUD
    if isinstance(patch.get("locations"), list):
        old_locs = {l.id: l for l in manifest.locations}
        new_locs: list[LocationBible] = []
        for idx, loc in enumerate(patch["locations"]):
            if not isinstance(loc, dict):
                continue
            lid = str(loc.get("id") or f"loc_{idx + 1}").strip()
            old_l = old_locs.get(lid)
            ref_paths = loc.get("reference_sheet_paths")
            if not isinstance(ref_paths, dict) and old_l:
                ref_paths = dict(old_l.reference_sheet_paths)
            new_locs.append(
                LocationBible(
                    id=lid,
                    name=str(loc.get("name") or (old_l.name if old_l else lid)).strip(),
                    time_of_day=str(loc.get("time_of_day") or (old_l.time_of_day if old_l else "day")),
                    lighting=str(loc.get("lighting") if loc.get("lighting") is not None else (old_l.lighting if old_l else "")),
                    architecture_and_props=str(
                        loc.get("architecture_and_props")
                        if loc.get("architecture_and_props") is not None
                        else (old_l.architecture_and_props if old_l else "")
                    ),
                    monochrome_translation=str(
                        loc.get("monochrome_translation")
                        if loc.get("monochrome_translation") is not None
                        else (old_l.monochrome_translation if old_l else "")
                    ),
                    reference_sheet_id=old_l.reference_sheet_id if old_l else None,
                    reference_sheet_paths=dict(ref_paths or {}),
                )
            )
        manifest.locations = new_locs

    # Generation defaults updates
    if isinstance(patch.get("generation_defaults"), dict):
        merged_raw = {**defaults, **patch["generation_defaults"]}
        norm_defaults = _normalize_generation_defaults(merged_raw, manifest.model_dump(mode="json"), pdir.name)
        wb_meta["defaults"] = norm_defaults
        manifest.metadata["active_image_provider"] = norm_defaults["provider"]
        manifest.metadata["active_image_model"] = norm_defaults["model"]
        manifest.metadata["active_comfy_architecture"] = norm_defaults["architecture"]

    # Optional prompt recompilation across planned/pending panels (or all panels when requested)
    if patch.get("recompile_prompts"):
        try:
            from mangaflow.director.novel_adapter import NovelToMangaDirector

            NovelToMangaDirector.recompile_all_prompts(manifest)
        except Exception:
            pass

    mpath.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    _write_json(pdir / "workbench_meta.json", wb_meta)
    return get_project_config(projects_dir, project_id)


def bind_character_reference(
    projects_dir: Path,
    project_id: str,
    char_id: str,
    image_bytes: bytes,
) -> dict[str, Any]:
    """Save an uploaded PNG/JPG reference image as `references/ref_<char_id>.png` and bind it to the character bible."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    mpath = pdir / "manifest.json"
    manifest = _read_json(mpath)
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")
    im = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    ref_dir = pdir / "references"
    ref_dir.mkdir(parents=True, exist_ok=True)
    safe_cid = re.sub(r"[^0-9A-Za-z_-]+", "_", char_id).strip("_") or "char"
    dest = ref_dir / f"ref_{safe_cid}.png"
    atomic_save_image(im, dest, fmt="PNG")
    found = False
    for ch in manifest.get("characters") or []:
        if isinstance(ch, dict) and ch.get("id") == char_id:
            ch["reference_sheet_path"] = str(dest)
            found = True
            break
    if not found:
        raise FileNotFoundError(f"Character '{char_id}' not found in '{project_id}'")
    _write_json(mpath, manifest)
    return {
        "character_id": char_id,
        "reference_sheet_path": str(dest),
        "ref_url": _file_url_for(pdir, dest),
    }
