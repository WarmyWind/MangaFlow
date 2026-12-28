"""Single-Source-of-Truth Scene Store (`<project>/scene/page_XX.json`).

Owns the canonical, versioned page scene graph (panels + bubbles/lettering + exact coordinates)
so the React+Fabric.js Studio Canvas, MCP Server, CLI, and Function-Calling AI agents share one live state.
"""

from __future__ import annotations

import base64
import io
import math
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from PIL import Image

from .font_registry import (
    canonical_font_id,
    get_default_lettering_fonts,
    resolve_css_stack,
)
from .lettering_export import (
    _windows_safe_replace,
    atomic_save_image,
    export_pages_to_pdf,
    normalize_bubble_text,
    render_scene_page_image,
    resolve_tail_dir,
    sanitize_bubble_text,
    smart_face_avoiding_pos,
    solve_scene_bubbles_non_overlapping,
    sort_bubbles_reading_order,
)
from .visual_fx import (
    normalize_panel_fx_layers,
    normalize_sticker,
)
from .project_service import (
    _file_url_for,
    _read_json,
    _resolve_project_dir,
    _write_json,
    extract_panel_generation_params,
    get_project_io_lock,
    load_workbench_meta,
    render_live_page_preview_bytes,
    resolve_project_asset,
    resolve_project_source_page,
)


def _default_font_family_for_kind(kind: str, wb_meta: dict[str, Any] | None = None) -> str:
    """Resolve the canonical CSS font-family stack for a bubble kind from project `lettering_fonts` or bundled defaults."""
    k = str(kind or "speech").lower().strip()
    lf = (wb_meta or {}).get("lettering_fonts") if isinstance((wb_meta or {}).get("lettering_fonts"), dict) else {}
    defaults = get_default_lettering_fonts()
    if k in ("speech", "thought", "whisper"):
        spec = str(lf.get("speech_font") or defaults["speech_font"] or "")
    elif k == "narration":
        spec = str(lf.get("narration_font") or defaults["narration_font"] or "")
    elif k in ("shout", "sfx", "title"):
        spec = str(lf.get("sfx_font") or defaults["sfx_font"] or "")
    elif k == "system_ui":
        spec = str(lf.get("sfx_font") or "noto_sans_sc")
    else:
        spec = str(lf.get("speech_font") or defaults["speech_font"] or "")
    return resolve_css_stack(spec, kind=k)


def _scene_file(project_dir: Path, page_num: int) -> Path:
    return project_dir / "scene" / f"page_{int(page_num):02d}.json"


def _bubble_id_for(panel_id: str, idx: int) -> str:
    return f"b_{panel_id}_{idx}"


def _poly_to_norm(poly_pts: list[list[float]] | list[tuple[float, float]], cw: float, ch: float) -> list[list[float]]:
    w_eff = max(1.0, float(cw))
    h_eff = max(1.0, float(ch))
    return [
        [round(max(0.0, min(1.0, float(pt[0]) / w_eff)), 4), round(max(0.0, min(1.0, float(pt[1]) / h_eff)), 4)]
        for pt in (poly_pts or [])
        if isinstance(pt, (list, tuple)) and len(pt) >= 2
    ]


def _poly_norm_to_px_and_rect(poly_norm: list[list[float]], cw: float, ch: float) -> tuple[list[list[float]], list[int]]:
    poly_px = [
        [round(max(0.0, min(1.0, float(pt[0]))) * cw, 2), round(max(0.0, min(1.0, float(pt[1]))) * ch, 2)]
        for pt in poly_norm
        if isinstance(pt, (list, tuple)) and len(pt) >= 2
    ]
    if len(poly_px) < 3:
        return [[0.0, 0.0], [cw, 0.0], [cw, ch], [0.0, ch]], [0, 0, int(cw), int(ch)]
    xs = [p[0] for p in poly_px]
    ys = [p[1] for p in poly_px]
    rx = max(0, int(math.floor(min(xs))))
    ry = max(0, int(math.floor(min(ys))))
    rw = max(1, int(math.ceil(max(xs))) - rx)
    rh = max(1, int(math.ceil(max(ys))) - ry)
    return poly_px, [rx, ry, rw, rh]


def _panel_image_url(project_dir: Path, panel_id: str, img_path: str | None) -> str:
    resolved = resolve_project_asset(project_dir, img_path, [project_dir / "panels" / f"{panel_id}.png"])
    if resolved is None:
        return ""
    base_url = _file_url_for(project_dir, resolved)
    if not base_url:
        return ""
    return f"{base_url}?t={int(resolved.stat().st_mtime * 1000)}"


def _estimate_and_clamp_bubble_box(
    *,
    text: str,
    kind: str,
    orient: str,
    fs: int,
    raw_cx: float,
    raw_cy: float,
    panel_rect: tuple[float, float, float, float] | list[float],
    cw: float,
    ch: float,
    req_w: float | None = None,
    req_h: float | None = None,
) -> tuple[float, float, float, float, float, float]:
    """Compute generous CJK-safe bubble dimensions and clamp strictly inside panel + page margins."""
    rx, ry, rw, rh = [float(v) for v in panel_rect]
    pad_panel = 14.0
    pad_page = 36.0
    char_count = max(1, len(text.strip()))

    if req_w is not None and req_h is not None:
        est_w, est_h = float(req_w), float(req_h)
    elif orient == "vertical" and kind not in ("sfx", "title"):
        chars_per_col = max(4, min(10, int(max(4, (rh * 0.62) / max(12.0, fs * 1.15)))))
        cols = max(1, math.ceil(char_count / chars_per_col))
        rows = min(char_count, chars_per_col)
        shell_pad_x = 56.0 if kind in ("speech", "thought", "shout", "whisper") else 38.0
        shell_pad_y = 54.0 if kind in ("speech", "thought", "shout", "whisper") else 36.0
        est_w = max(92.0, cols * fs * 1.38 + shell_pad_x)
        est_h = max(92.0, rows * fs * 1.18 + shell_pad_y)
    else:
        max_chars_line = max(5, min(14, int(max(5, (rw * 0.72) / max(12.0, fs * 0.98)))))
        lines = max(1, math.ceil(char_count / max_chars_line))
        cols_h = min(char_count, max_chars_line)
        shell_pad_x = 56.0 if kind in ("speech", "thought", "shout", "whisper") else 38.0
        shell_pad_y = 48.0 if kind in ("speech", "thought", "shout", "whisper") else 32.0
        est_w = max(112.0, cols_h * fs * 1.02 + shell_pad_x)
        est_h = max(68.0, lines * fs * 1.32 + shell_pad_y)

    # Cap bubble size so it fits comfortably inside its panel and page margins
    max_w = max(84.0, min(rw - pad_panel * 2.0, cw - pad_page * 2.0))
    max_h = max(64.0, min(rh - pad_panel * 2.0, ch - pad_page * 2.0))
    bw = min(est_w, max_w)
    bh = min(est_h, max_h)

    # Clamp center strictly inside panel margins AND page margins
    min_x = max(rx + pad_panel + bw / 2.0, pad_page + bw / 2.0)
    max_x = min(rx + rw - pad_panel - bw / 2.0, cw - pad_page - bw / 2.0)
    min_y = max(ry + pad_panel + bh / 2.0, pad_page + bh / 2.0)
    max_y = min(ry + rh - pad_panel - bh / 2.0, ch - pad_page - bh / 2.0)

    cx = (min_x + max_x) / 2.0 if min_x > max_x else max(min_x, min(max_x, raw_cx))
    cy = (min_y + max_y) / 2.0 if min_y > max_y else max(min_y, min(max_y, raw_cy))

    px = max(0.04, min(0.96, (cx - rx) / max(1.0, rw)))
    py = max(0.04, min(0.96, (cy - ry) / max(1.0, rh)))
    return round(cx, 2), round(cy, 2), round(bw, 2), round(bh, 2), round(px, 4), round(py, 4)


def _build_scene_from_manifest(project_dir: Path, page_num: int, *, persist: bool = True) -> dict[str, Any]:
    """Hydrate a structured `scene/page_XX.json` from existing `manifest.json` + `versions.json`."""
    manifest = _read_json(project_dir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_dir.name}")
    wb_meta = load_workbench_meta(project_dir)
    style = manifest.get("style") or {}
    cw = int(style.get("page_width") or 1240)
    ch = int(style.get("page_height") or 1754)
    page_data = next(
        (pg for pg in (manifest.get("pages") or []) if int(pg.get("page") or 0) == int(page_num)),
        None,
    )
    if not page_data:
        raise FileNotFoundError(f"Page {page_num} not found in project {project_dir.name}")

    raw_bw = page_data.get("border_width") if page_data.get("border_width") is not None else style.get("border_width")
    border_width = max(0, min(16, int(raw_bw if raw_bw is not None else 4)))
    default_orient = str(style.get("text_orientation") or "vertical")
    panels_out: list[dict[str, Any]] = []
    bubbles_out: list[dict[str, Any]] = []

    for pnl in page_data.get("panels") or []:
        pid = str(pnl.get("id") or "")
        rect = pnl.get("rect") or [0, 0, cw, ch]
        rx, ry, rw, rh = [int(round(v)) for v in rect]
        if pnl.get("polygon"):
            poly_val = [[float(pt[0]), float(pt[1])] for pt in pnl["polygon"]]
        elif pnl.get("polygon_norm"):
            poly_val, rect_from_pn = _poly_norm_to_px_and_rect(pnl["polygon_norm"], float(cw), float(ch))
            rx, ry, rw, rh = rect_from_pn
        else:
            poly_val = [
                [float(rx), float(ry)],
                [float(rx + rw), float(ry)],
                [float(rx + rw), float(ry + rh)],
                [float(rx), float(ry + rh)],
            ]
        poly_norm_val = _poly_to_norm(poly_val, float(cw), float(ch))
        gen_params = extract_panel_generation_params(project_dir, manifest, pnl, wb_meta)
        resolved_img = resolve_project_asset(project_dir, pnl.get("image_path"), [project_dir / "panels" / f"{pid}.png"])
        img_path = str(resolved_img) if resolved_img is not None else ""
        saved_pnl_meta = (wb_meta.get("panels") or {}).get(pid) or {}
        fx_layers = normalize_panel_fx_layers(saved_pnl_meta.get("fx_layers") or pnl.get("fx_layers") or [])

        panels_out.append(
            {
                "id": pid,
                "index_in_page": int(pnl.get("index_in_page") or 1),
                "role": str(pnl.get("role") or "medium"),
                "character_ids": [str(c) for c in (pnl.get("character_ids") or []) if str(c).strip()],
                "rect": [rx, ry, rw, rh],
                "base_rect": list(pnl.get("base_rect") or [rx, ry, rw, rh]),
                "polygon": poly_val,
                "polygon_norm": poly_norm_val,
                "base_polygon": [list(pt) for pt in (pnl.get("base_polygon") or poly_val)],
                "bleed": bool(pnl.get("bleed", False)),
                "fx_layers": fx_layers,
                "image_path": img_path,
                "image_url": _panel_image_url(project_dir, pid, img_path),
                "status": str(pnl.get("status") or ("generated" if img_path else "pending")),
                "generation_params": gen_params,
            }
        )

        texts = sorted(pnl.get("texts") or [], key=lambda t: int(t.get("reading_order") or 1))
        for idx, t in enumerate(texts, start=1):
            kind = str(t.get("kind") or "speech")
            pos = t.get("pos") or [0.25, 0.20]
            px_in = float(pos[0]) if len(pos) >= 2 else 0.25
            py_in = float(pos[1]) if len(pos) >= 2 else 0.20
            raw_cx = rx + rw * px_in
            raw_cy = ry + rh * py_in
            orient = str(t.get("orientation") or ("horizontal" if kind in ("title", "sfx") else default_orient))
            page_scale = cw / 1240.0
            default_fs = int(round((64 if kind == "title" else (52 if kind == "sfx" else 28)) * page_scale))
            fs = int(t.get("font_size") or default_fs)
            text_val = sanitize_bubble_text(str(t.get("text") or ""), kind=kind)

            cx, cy, est_w, est_h, px, py = _estimate_and_clamp_bubble_box(
                text=text_val,
                kind=kind,
                orient=orient,
                fs=fs,
                raw_cx=raw_cx,
                raw_cy=raw_cy,
                panel_rect=[rx, ry, rw, rh],
                cw=float(cw),
                ch=float(ch),
            )

            inverted = bool(t.get("inverted", False))
            raw_tail_dir = str(t.get("tail_dir") or "").lower().strip()
            if raw_tail_dir not in ("tl", "t", "tr", "l", "r", "bl", "b", "br", "none", ""):
                raw_tail_dir = ""
            raw_ff = str(t.get("font_family") or "").strip()
            resolved_ff = resolve_css_stack(raw_ff, kind=kind) if raw_ff else _default_font_family_for_kind(kind, wb_meta)
            b_entry: dict[str, Any] = {
                "id": str(t.get("id") or _bubble_id_for(pid, idx)),
                "panel_id": pid,
                "kind": kind,
                "speaker": str(t.get("speaker") or ""),
                "text": text_val,
                "pos": [px, py],
                "tail_target": list(t["tail_target"]) if isinstance(t.get("tail_target"), (list, tuple)) and len(t["tail_target"]) == 2 else None,
                "tail_dir": raw_tail_dir,
                "x": cx,
                "y": cy,
                "width": est_w,
                "height": est_h,
                "font_size": fs,
                "font_family": resolved_ff,
                "font_weight": 900 if kind == "sfx" else (800 if kind in ("shout", "title") else 600),
                "orientation": orient,
                "rotation": float(t.get("rotation") or 0.0),
                "inverted": inverted,
                "fill": "#111111" if inverted else "#ffffff",
                "stroke": "#ffffff" if inverted else "#111111",
                "stroke_width": 2.0 if kind == "whisper" else 3.0,
                "bubble_style": str(t.get("bubble_style") or ""),
                "tail_style": str(t.get("tail_style") or "auto"),
                "reading_order": int(t.get("reading_order") or idx),
            }
            if t.get("sfx_style"):
                b_entry["sfx_style"] = str(t["sfx_style"])
            if t.get("sfx_outline_color"):
                b_entry["sfx_outline_color"] = str(t["sfx_outline_color"])
            if "sfx_shadow" in t and t.get("sfx_shadow") is not None:
                b_entry["sfx_shadow"] = bool(t["sfx_shadow"])
            if t.get("sfx_scale_y") is not None:
                b_entry["sfx_scale_y"] = float(t["sfx_scale_y"])
            if isinstance(t.get("translations"), dict):
                b_entry["translations"] = {str(k): str(v) for k, v in t["translations"].items() if str(v or "").strip()}
            for field in ("translation_quality", "translation_source", "needs_review"):
                if t.get(field) is not None:
                    b_entry[field] = t[field]
            if t.get("original_orientation"):
                b_entry["original_orientation"] = str(t["original_orientation"])
            bubbles_out.append(b_entry)

    stickers_out: list[dict[str, Any]] = []
    for raw_st in page_data.get("stickers") or []:
        if isinstance(raw_st, dict):
            try:
                norm_st = normalize_sticker(raw_st)
                if not norm_st["id"]:
                    norm_st["id"] = f"st_{uuid.uuid4().hex[:8]}"
                stickers_out.append(norm_st)
            except Exception:
                continue

    active_lang = str(page_data.get("active_language") or wb_meta.get("active_language") or manifest.get("language") or "zh")
    if active_lang not in ("zh", "en", "ja", "ko"):
        active_lang = "zh"
    avail_langs_raw = page_data.get("available_languages") or wb_meta.get("available_languages") or ["zh"]
    avail_langs = [c for c in ("zh", "en", "ja", "ko") if c in set(avail_langs_raw) | {"zh", active_lang}]

    scene = {
        "schema_version": 1,
        "revision": 1,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "project_id": project_dir.name,
        "page": int(page_num),
        "source_page_number": page_data.get("source_page_number"),
        "source_page_numbers": page_data.get("source_page_numbers") or [],
        "template_id": str(page_data.get("template_id") or ""),
        "page_mood": str(page_data.get("page_mood") or "present"),
        "active_language": active_lang,
        "available_languages": avail_langs,
        "gutter_scale": round(max(0.5, min(1.8, float(page_data.get("gutter_scale") or 1.0))), 3),
        "canvas_width": cw,
        "canvas_height": ch,
        "border_width": border_width,
        "page_width_mm": float(style.get("page_width_mm") or 210.0),
        "page_height_mm": float(style.get("page_height_mm") or 297.0),
        "panels": panels_out,
        "bubbles": bubbles_out,
        "stickers": stickers_out,
    }
    # Run explicit 2D AABB non-overlapping solver so Canvas & PDF BOTH start 100% overlap-free & panel-clamped! (BB-QA-R2-02)
    reading_dir = str(style.get("reading_direction") or "rtl")
    resolved_bubbles = solve_scene_bubbles_non_overlapping(scene, reading_direction=reading_dir)
    panel_rect_map = {str(p.get("id") or ""): p.get("rect") for p in panels_out}
    for rb in resolved_bubbles:
        rb.pop("_max_col_chars", None)
        if (
            str(rb.get("kind") or "speech") in ("speech", "whisper")
            and not str(rb.get("tail_dir") or "").strip()
            and str(rb.get("tail_style") or "").lower() != "none"
        ):
            rb["tail_dir"] = resolve_tail_dir(rb, panel_rect_map.get(str(rb.get("panel_id") or "")))
    scene["bubbles"] = resolved_bubbles
    sp_hyd = resolve_project_source_page(project_dir, page_num, manifest)
    has_sp_hyd = bool(sp_hyd is not None and sp_hyd.is_file())
    sp_m_hyd = int(sp_hyd.stat().st_mtime * 1000) if has_sp_hyd and sp_hyd is not None else 0
    scene["has_source_page"] = has_sp_hyd
    scene["source_page_url"] = f"/api/workbench/projects/{project_dir.name}/source-page/{page_num}?t={sp_m_hyd}" if has_sp_hyd else ""
    if persist:
        _write_json(_scene_file(project_dir, page_num), scene)
    return scene


def load_page_scene(projects_dir: Path, project_id: str, page_num: int, *, refresh_panels: bool = True) -> dict[str, Any]:
    """Load canonical `scene/page_XX.json` (auto-hydrating from `manifest.json` on first access)."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    spath = _scene_file(pdir, page_num)
    scene = _read_json(spath)
    if not isinstance(scene, dict) or "panels" not in scene or "bubbles" not in scene:
        with get_project_io_lock(pdir.name):
            current = _read_json(spath)
            if not isinstance(current, dict) or "panels" not in current or "bubbles" not in current:
                return _build_scene_from_manifest(pdir, page_num)
            scene = current

    # Always canonicalize project_id to the live project folder ID so copied/renamed projects never 404 on PUT /scene!
    scene["project_id"] = pdir.name
    if not isinstance(scene.get("stickers"), list):
        scene["stickers"] = []
    if scene.get("gutter_scale") is None:
        scene["gutter_scale"] = 1.0
    if scene.get("template_id") is None:
        scene["template_id"] = ""
    if scene.get("active_language") not in ("zh", "en", "ja", "ko"):
        scene["active_language"] = "zh"
    if not isinstance(scene.get("available_languages"), list) or not scene["available_languages"]:
        scene["available_languages"] = ["zh"]
    elif scene["active_language"] not in scene["available_languages"]:
        scene["available_languages"] = [
            c for c in ("zh", "en", "ja", "ko") if c in set(scene["available_languages"]) | {"zh", scene["active_language"]}
        ]

    if refresh_panels:
        manifest = _read_json(pdir / "manifest.json")
        if isinstance(manifest, dict):
            wb_meta = load_workbench_meta(pdir)
            style = manifest.get("style") or {}
            pg_data = next(
                (pg for pg in (manifest.get("pages") or []) if int(pg.get("page") or 0) == int(page_num)),
                None,
            )
            if "border_width" not in scene or scene.get("border_width") is None:
                raw_bw = (pg_data.get("border_width") if pg_data and pg_data.get("border_width") is not None else style.get("border_width"))
                scene["border_width"] = max(0, min(16, int(raw_bw if raw_bw is not None else 4)))
            if pg_data:
                scene["source_page_number"] = pg_data.get("source_page_number")
                scene["source_page_numbers"] = pg_data.get("source_page_numbers") or []
                if not scene.get("template_id") and pg_data.get("template_id"):
                    scene["template_id"] = str(pg_data["template_id"])
                if not scene.get("page_mood"):
                    scene["page_mood"] = str(pg_data.get("page_mood") or "present")
                pnl_map = {str(p.get("id") or ""): p for p in (pg_data.get("panels") or [])}
                for sp in scene.get("panels") or []:
                    pid = str(sp.get("id") or "")
                    if "base_rect" not in sp or not isinstance(sp.get("base_rect"), list):
                        sp["base_rect"] = list(sp.get("rect") or [0, 0, 1240, 1754])
                    if "base_polygon" not in sp or not isinstance(sp.get("base_polygon"), list):
                        sp["base_polygon"] = [list(pt) for pt in (sp.get("polygon") or [])]
                    if not isinstance(sp.get("polygon_norm"), list) or len(sp.get("polygon_norm") or []) < 3:
                        cw_s = float(scene.get("canvas_width") or 1240)
                        ch_s = float(scene.get("canvas_height") or 1754)
                        sp["polygon_norm"] = _poly_to_norm(sp.get("polygon") or [], cw_s, ch_s)
                    mp = pnl_map.get(pid)
                    saved_pm = (wb_meta.get("panels") or {}).get(pid) or {}
                    if mp:
                        resolved = resolve_project_asset(
                            pdir,
                            mp.get("image_path") or sp.get("image_path"),
                            [pdir / "panels" / f"{pid}.png"],
                        )
                        img_path = str(resolved) if resolved is not None else ""
                        sp["image_path"] = img_path
                        sp["image_url"] = _panel_image_url(pdir, pid, img_path)
                        sp["status"] = str(mp.get("status") or sp.get("status") or ("generated" if img_path else "pending"))
                        sp["character_ids"] = [str(c) for c in (mp.get("character_ids") or []) if str(c).strip()]
                        sp["fx_layers"] = normalize_panel_fx_layers(
                            sp.get("fx_layers") if "fx_layers" in sp else (saved_pm.get("fx_layers") or mp.get("fx_layers") or [])
                        )
                        sp["generation_params"] = extract_panel_generation_params(pdir, manifest, mp, wb_meta)
                    elif "fx_layers" not in sp:
                        sp["fx_layers"] = normalize_panel_fx_layers(saved_pm.get("fx_layers") or [])
    # Keep Canvas/PDF speech tail direction parity on cached scenes too
    sp_rect_map = {str(sp.get("id") or ""): sp.get("rect") for sp in (scene.get("panels") or [])}
    for sb in scene.get("bubbles") or []:
        if (
            str(sb.get("kind") or "speech") in ("speech", "whisper")
            and not str(sb.get("tail_dir") or "").strip()
            and str(sb.get("tail_style") or "").lower() != "none"
        ):
            td = resolve_tail_dir(sb, sp_rect_map.get(str(sb.get("panel_id") or "")))
            if td:
                sb["tail_dir"] = td
    sp_res = resolve_project_source_page(pdir, page_num)
    has_sp = bool(sp_res is not None and sp_res.is_file())
    sp_mtime = int(sp_res.stat().st_mtime * 1000) if has_sp and sp_res is not None else 0
    scene["has_source_page"] = has_sp
    scene["source_page_url"] = f"/api/workbench/projects/{pdir.name}/source-page/{page_num}?t={sp_mtime}" if has_sp else ""
    return scene


def _sync_scene_bubbles_to_manifest(project_dir: Path, page_num: int, scene: dict[str, Any]) -> None:
    """Mirror scene bubbles back into `manifest.json` with strict RTL/LTR reading order & full-width CJK punctuation."""
    mpath = project_dir / "manifest.json"
    manifest = _read_json(mpath)
    if not isinstance(manifest, dict):
        return
    pg_data = next(
        (pg for pg in (manifest.get("pages") or []) if int(pg.get("page") or 0) == int(page_num)),
        None,
    )
    if not pg_data:
        return

    reading_dir = str((manifest.get("style") or {}).get("reading_direction") or "rtl")
    by_panel: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    panels = pg_data.get("panels") or []
    panel_rects = {str(p.get("id") or ""): (p.get("rect") or [0, 0, 1240, 1754]) for p in panels}
    fallback_panel_id = str(panels[0].get("id")) if panels else ""

    for b in scene.get("bubbles") or []:
        pid = str(b.get("panel_id") or "")
        if pid not in panel_rects:
            bx, by = float(b.get("x") or 0), float(b.get("y") or 0)
            for cand_id, r in panel_rects.items():
                if r[0] <= bx <= r[0] + r[2] and r[1] <= by <= r[1] + r[3]:
                    pid = cand_id
                    break
            if pid not in panel_rects:
                pid = fallback_panel_id
        if not pid:
            continue
        r = panel_rects[pid]
        rx, ry, rw, rh = float(r[0]), float(r[1]), max(1.0, float(r[2])), max(1.0, float(r[3]))
        nx = max(0.04, min(0.96, (float(b.get("x", rx + rw * 0.5)) - rx) / rw))
        ny = max(0.04, min(0.96, (float(b.get("y", ry + rh * 0.25)) - ry) / rh))
        kind = str(b.get("kind") or "speech")
        if kind not in ("speech", "shout", "thought", "whisper", "narration", "system_ui", "sfx", "title"):
            kind = "speech"
        orient = b.get("orientation")
        if orient not in ("vertical", "horizontal"):
            orient = None
        clean_text = sanitize_bubble_text(str(b.get("text") or ""), kind=kind)
        pos_norm = [round(nx, 4), round(ny, 4)]
        b["panel_id"] = pid
        b["text"] = clean_text
        b["pos"] = pos_norm
        entry: dict[str, Any] = {
            "kind": kind,
            "speaker": str(b.get("speaker") or ""),
            "text": clean_text,
            "pos": pos_norm,
            "tail_target": b.get("tail_target"),
            "tail_dir": str(b.get("tail_dir") or ""),
            "font_size": int(b["font_size"]) if b.get("font_size") else None,
            "font_family": str(b.get("font_family") or ""),
            "orientation": orient,
            "rotation": float(b.get("rotation") or 0.0),
            "inverted": bool(b.get("inverted", False)),
            "tail_style": str(b.get("tail_style") or "auto"),
            "reading_order": int(b.get("reading_order") or 1),
        }
        if b.get("sfx_style"):
            entry["sfx_style"] = str(b["sfx_style"])
        if b.get("sfx_outline_color"):
            entry["sfx_outline_color"] = str(b["sfx_outline_color"])
        if "sfx_shadow" in b and b.get("sfx_shadow") is not None:
            entry["sfx_shadow"] = bool(b["sfx_shadow"])
        if b.get("sfx_scale_y") is not None:
            entry["sfx_scale_y"] = float(b["sfx_scale_y"])
        if isinstance(b.get("translations"), dict):
            entry["translations"] = {str(k): str(v) for k, v in b["translations"].items() if str(v or "").strip()}
        for field in ("translation_quality", "translation_source", "needs_review"):
            if field in b:
                entry[field] = b[field]
        if b.get("original_orientation"):
            entry["original_orientation"] = str(b["original_orientation"])
        by_panel.setdefault(pid, []).append((b, entry))

    scene_panel_by_id = {str(sp.get("id") or ""): sp for sp in (scene.get("panels") or [])}
    for p in panels:
        pid = str(p.get("id") or "")
        pairs = by_panel.get(pid, [])
        entries = [entry for _sb, entry in pairs]
        ordered_entries = sort_bubbles_reading_order(entries, reading_direction=reading_dir)
        # Mirror assigned strict reading_order back onto the live scene bubbles
        order_by_id = {id(entry): int(entry["reading_order"]) for entry in ordered_entries}
        for sb, entry in pairs:
            sb["reading_order"] = order_by_id[id(entry)]
        p["texts"] = ordered_entries
        sp = scene_panel_by_id.get(pid)
        if sp is not None:
            if "fx_layers" in sp:
                p["fx_layers"] = normalize_panel_fx_layers(sp.get("fx_layers"))
            if isinstance(sp.get("polygon"), list) and len(sp["polygon"]) >= 3:
                p["polygon"] = [[float(pt[0]), float(pt[1])] for pt in sp["polygon"]]
                cw_m = float(scene.get("canvas_width") or (manifest.get("style") or {}).get("page_width") or 1240)
                ch_m = float(scene.get("canvas_height") or (manifest.get("style") or {}).get("page_height") or 1754)
                p["polygon_norm"] = _poly_to_norm(p["polygon"], cw_m, ch_m)
                sp["polygon_norm"] = list(p["polygon_norm"])
            if isinstance(sp.get("rect"), list) and len(sp["rect"]) == 4:
                p["rect"] = [int(round(v)) for v in sp["rect"]]
    if isinstance(scene.get("stickers"), list):
        pg_data["stickers"] = list(scene["stickers"])
    if scene.get("page_mood"):
        pg_data["page_mood"] = str(scene["page_mood"])
    if scene.get("border_width") is not None:
        pg_data["border_width"] = max(0, min(16, int(scene["border_width"])))
    if scene.get("gutter_scale") is not None:
        pg_data["gutter_scale"] = round(max(0.5, min(1.8, float(scene["gutter_scale"]))), 3)
    if scene.get("active_language") in ("zh", "en", "ja", "ko"):
        pg_data["active_language"] = str(scene["active_language"])
    if isinstance(scene.get("available_languages"), list):
        pg_data["available_languages"] = list(scene["available_languages"])
    _write_json(mpath, manifest)


class SceneRevisionConflict(ValueError):
    """A newer edit was committed after the caller loaded its scene."""

    def __init__(self, revision: int):
        super().__init__(f"页面已更新至版本 {revision}，请合并修改后重新保存。")
        self.revision = revision


def save_page_scene(projects_dir: Path, project_id: str, page_num: int, scene: dict[str, Any]) -> dict[str, Any]:
    """Persist `scene/page_XX.json` with incremented revision, strict reading order, & sanitized full-width CJK text.

    Automatically stamps `manual_position = True` on any bubble whose `(x, y)` coordinates were explicitly
    moved compared to the previously persisted scene so WYSIWYG drags & script nudges are never silently undone!
    """
    pdir = _resolve_project_dir(projects_dir, project_id)
    with get_project_io_lock(pdir.name):
        return _save_page_scene_locked(pdir, page_num, scene)


def _save_page_scene_locked(pdir: Path, page_num: int, scene: dict[str, Any]) -> dict[str, Any]:
    prev_scene = _read_json(_scene_file(pdir, page_num))
    revision = int((prev_scene or {}).get("revision") or 0)
    if prev_scene is not None and int(scene.get("revision") or 0) != revision:
        raise SceneRevisionConflict(revision)
    prev_coords: dict[str, tuple[float, float]] = {}
    if isinstance(prev_scene, dict):
        for pb in prev_scene.get("bubbles") or []:
            if isinstance(pb, dict) and pb.get("id") and pb.get("x") is not None and pb.get("y") is not None:
                prev_coords[str(pb["id"])] = (float(pb["x"]), float(pb["y"]))

    for b in scene.get("bubbles") or []:
        if not isinstance(b, dict) or b.get("manual_position") is False:
            continue
        bid = str(b.get("id") or "")
        if bid in prev_coords and b.get("x") is not None and b.get("y") is not None:
            px_old, py_old = prev_coords[bid]
            if abs(float(b["x"]) - px_old) >= 2.0 or abs(float(b["y"]) - py_old) >= 2.0:
                b["manual_position"] = True

    scene["project_id"] = pdir.name
    scene["revision"] = revision + 1
    scene["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _sync_scene_bubbles_to_manifest(pdir, page_num, scene)
    _write_json(_scene_file(pdir, page_num), scene)
    return scene


def rebuild_scene_from_manifest(projects_dir: Path, project_id: str, page_num: int) -> dict[str, Any]:
    """Force rebuild `scene/page_XX.json` from `manifest.json` (e.g. after `reletter`), preserving font choices & strict order."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    with get_project_io_lock(pdir.name):
        return _rebuild_scene_locked(pdir, page_num)


def _rebuild_scene_locked(pdir: Path, page_num: int) -> dict[str, Any]:
    prev = _read_json(_scene_file(pdir, page_num))
    prev_rev = int(prev.get("revision") or 0) if isinstance(prev, dict) else 0
    prev_fonts_by_id: dict[str, str] = {}
    prev_fonts_by_key: dict[tuple[str, str], str] = {}
    prev_sfx_by_id: dict[str, dict[str, Any]] = {}
    prev_trans_by_id: dict[str, dict[str, str]] = {}
    prev_stickers: list[dict[str, Any]] = []
    prev_fx_by_panel: dict[str, list[dict[str, Any]]] = {}
    prev_active_lang = "zh"
    prev_avail_langs = ["zh"]
    if isinstance(prev, dict):
        if prev.get("active_language") in ("zh", "en", "ja", "ko"):
            prev_active_lang = str(prev["active_language"])
        if isinstance(prev.get("available_languages"), list) and prev["available_languages"]:
            prev_avail_langs = list(prev["available_languages"])
        if isinstance(prev.get("stickers"), list):
            prev_stickers = list(prev["stickers"])
        for pp in prev.get("panels") or []:
            if isinstance(pp, dict) and pp.get("id") and isinstance(pp.get("fx_layers"), list):
                prev_fx_by_panel[str(pp["id"])] = normalize_panel_fx_layers(pp["fx_layers"])
        for pb in prev.get("bubbles") or []:
            pff = str(pb.get("font_family") or "").strip()
            if pff:
                if pb.get("id"):
                    prev_fonts_by_id[str(pb["id"])] = pff
                prev_fonts_by_key[(str(pb.get("panel_id") or ""), str(pb.get("text") or ""))] = pff
            if pb.get("id") and pb.get("sfx_style"):
                prev_sfx_by_id[str(pb["id"])] = {
                    k: pb[k]
                    for k in ("sfx_style", "sfx_outline_color", "sfx_shadow", "sfx_scale_y")
                    if k in pb and pb[k] is not None
                }
            if pb.get("id") and isinstance(pb.get("translations"), dict):
                prev_trans_by_id[str(pb["id"])] = {
                    str(k): str(v) for k, v in pb["translations"].items() if str(v or "").strip()
                }

    # Track whether manifest explicitly carries font_family (Pydantic TextOverlay serialization may drop extra keys)
    manifest = _read_json(pdir / "manifest.json")
    manifest_has_font: set[tuple[str, str]] = set()
    if isinstance(manifest, dict):
        pg_d = next((pg for pg in (manifest.get("pages") or []) if int(pg.get("page") or 0) == int(page_num)), None)
        if pg_d:
            for pnl in pg_d.get("panels") or []:
                pid = str(pnl.get("id") or "")
                for tx in pnl.get("texts") or []:
                    if str(tx.get("font_family") or "").strip():
                        manifest_has_font.add((pid, str(tx.get("text") or "")))

    scene = _build_scene_from_manifest(pdir, page_num, persist=False)
    if isinstance(prev, dict):
        scene["active_language"] = prev_active_lang
        scene["available_languages"] = prev_avail_langs
    if not scene.get("stickers") and prev_stickers:
        scene["stickers"] = prev_stickers
    for sp in scene.get("panels") or []:
        pid = str(sp.get("id") or "")
        if not sp.get("fx_layers") and pid in prev_fx_by_panel:
            sp["fx_layers"] = prev_fx_by_panel[pid]
    for b in scene.get("bubbles") or []:
        key = (str(b.get("panel_id") or ""), str(b.get("text") or ""))
        if key not in manifest_has_font:
            preserved = prev_fonts_by_id.get(str(b.get("id") or "")) or prev_fonts_by_key.get(key)
            if preserved:
                b["font_family"] = preserved
        if not b.get("sfx_style") and str(b.get("id") or "") in prev_sfx_by_id:
            b.update(prev_sfx_by_id[str(b["id"])])
        if not b.get("translations") and str(b.get("id") or "") in prev_trans_by_id:
            b["translations"] = prev_trans_by_id[str(b["id"])]
    scene["revision"] = prev_rev + 1
    _sync_scene_bubbles_to_manifest(pdir, page_num, scene)
    _write_json(_scene_file(pdir, page_num), scene)
    return scene


def _find_panel(scene: dict[str, Any], panel_id: str | None) -> dict[str, Any] | None:
    panels = scene.get("panels") or []
    if panel_id:
        for p in panels:
            if p.get("id") == panel_id:
                return p
    return panels[0] if panels else None


def add_bubble(
    projects_dir: Path,
    project_id: str,
    page_num: int,
    *,
    text: str,
    kind: str = "speech",
    panel_id: str | None = None,
    speaker: str = "",
    pos_x: float | None = None,
    pos_y: float | None = None,
    x: float | None = None,
    y: float | None = None,
    width: float | None = None,
    height: float | None = None,
    font_size: int | None = None,
    font_family: str | None = None,
    orientation: str | None = None,
    inverted: bool = False,
    rotation: float = 0.0,
    tail_target: list[float] | None = None,
    tail_style: str = "auto",
    sfx_style: str | None = None,
    sfx_outline_color: str | None = None,
    sfx_shadow: bool | None = None,
    sfx_scale_y: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Add a new bubble/lettering item into `scene/page_XX.json` and return `(bubble, updated_scene)`."""
    scene = load_page_scene(projects_dir, project_id, page_num)
    panel = _find_panel(scene, panel_id)
    cw = float(scene.get("canvas_width") or 1240)
    ch = float(scene.get("canvas_height") or 1754)
    if panel:
        rx, ry, rw, rh = [float(v) for v in (panel.get("rect") or [0, 0, cw, ch])]
        resolved_pid = str(panel["id"])
    else:
        rx, ry, rw, rh = 0.0, 0.0, cw, ch
        resolved_pid = ""

    orient = orientation or ("horizontal" if kind in ("sfx", "title") else "vertical")
    fs = int(font_size or (52 if kind == "sfx" else (60 if kind == "title" else 28)))

    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest_raw = _read_json(pdir / "manifest.json") or {}
    reading_dir = str(((manifest_raw.get("style") or {}) if isinstance(manifest_raw, dict) else {}).get("reading_direction") or "rtl")

    if x is not None and y is not None:
        raw_cx, raw_cy = float(x), float(y)
    elif pos_x is not None or pos_y is not None:
        px_in = float(pos_x if pos_x is not None else 0.84)
        py_in = float(pos_y if pos_y is not None else 0.14)
        raw_cx = rx + rw * px_in
        raw_cy = ry + rh * py_in
    else:
        # Automatically pick a safe outer-margin corner avoiding upper-center portrait head zones & existing bubbles!
        existing_in_panel = sum(1 for b in (scene.get("bubbles") or []) if str(b.get("panel_id") or "") == resolved_pid)
        px_auto, py_auto = smart_face_avoiding_pos(
            existing_in_panel,
            existing_in_panel + 1,
            reading_dir,
            panel_aspect=rw / max(1.0, rh),
        )
        raw_cx = rx + rw * px_auto
        raw_cy = ry + rh * py_auto

    cx, cy, est_w, est_h, px, py = _estimate_and_clamp_bubble_box(
        text=text,
        kind=kind,
        orient=orient,
        fs=fs,
        raw_cx=raw_cx,
        raw_cy=raw_cy,
        panel_rect=[rx, ry, rw, rh],
        cw=cw,
        ch=ch,
        req_w=width,
        req_h=height,
    )
    wb_meta = load_workbench_meta(pdir)
    resolved_ff = (
        resolve_css_stack(font_family, kind=kind)
        if (font_family and str(font_family).strip())
        else _default_font_family_for_kind(kind, wb_meta)
    )

    bid = f"b_{uuid.uuid4().hex[:8]}"
    bubble: dict[str, Any] = {
        "id": bid,
        "panel_id": resolved_pid,
        "kind": kind,
        "speaker": speaker,
        "text": text,
        "pos": [px, py],
        "tail_target": tail_target,
        "x": cx,
        "y": cy,
        "width": est_w,
        "height": est_h,
        "font_size": fs,
        "font_family": resolved_ff,
        "font_weight": 900 if kind == "sfx" else (800 if kind in ("shout", "title") else 600),
        "orientation": orient,
        "rotation": float(rotation),
        "inverted": bool(inverted),
        "fill": "#111111" if inverted else "#ffffff",
        "stroke": "#ffffff" if inverted else "#111111",
        "stroke_width": 2.0 if kind == "whisper" else 3.0,
        "tail_style": tail_style,
        "reading_order": len(scene.get("bubbles") or []) + 1,
    }
    if sfx_style:
        bubble["sfx_style"] = str(sfx_style).strip()
    if sfx_outline_color:
        bubble["sfx_outline_color"] = str(sfx_outline_color).strip()
    if sfx_shadow is not None:
        bubble["sfx_shadow"] = bool(sfx_shadow)
    if sfx_scale_y is not None:
        bubble["sfx_scale_y"] = round(max(0.7, min(1.8, float(sfx_scale_y))), 3)
    scene.setdefault("bubbles", []).append(bubble)
    scene = save_page_scene(projects_dir, project_id, page_num, scene)
    return bubble, scene


def update_bubble(
    projects_dir: Path,
    project_id: str,
    page_num: int,
    bubble_id: str,
    patch: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Patch properties on an existing bubble."""
    scene = load_page_scene(projects_dir, project_id, page_num)
    target = next((b for b in (scene.get("bubbles") or []) if b.get("id") == bubble_id), None)
    if target is None:
        raise KeyError(f"Bubble '{bubble_id}' not found on page {page_num}")

    allowed = {
        "text", "kind", "speaker", "font_size", "font_family", "font_weight",
        "orientation", "rotation", "inverted", "fill", "stroke", "stroke_width",
        "tail_target", "tail_dir", "tail_style", "reading_order", "width", "height",
        "sfx_style", "sfx_outline_color", "sfx_shadow", "sfx_scale_y",
    }
    for k, v in patch.items():
        if k in allowed and v is not None:
            if k == "font_family":
                target[k] = resolve_css_stack(str(v), kind=str(patch.get("kind") or target.get("kind") or "speech"))
            else:
                target[k] = v

    if "inverted" in patch and patch["inverted"] is not None:
        if "fill" not in patch or patch["fill"] is None:
            target["fill"] = "#111111" if target["inverted"] else "#ffffff"
        if "stroke" not in patch or patch["stroke"] is None:
            target["stroke"] = "#ffffff" if target["inverted"] else "#111111"

    if "text" in patch and patch["text"] is not None:
        act_lang = str(scene.get("active_language") or "zh")
        if target.get("translations"):
            # Canvas edits and the translation table must agree on manual provenance.
            from .localization import _assess_project_track, _record_translation

            value = sanitize_bubble_text(str(patch["text"]), kind=target.get("kind") or "speech")
            if value != target["translations"].get(act_lang):
                _record_translation(target, act_lang, value, "manual")
                manifest = _read_json(_resolve_project_dir(projects_dir, project_id) / "manifest.json") or {}
                pages = [int(pg.get("page") or 1) for pg in manifest.get("pages") or []]
                _assess_project_track(projects_dir, project_id, pages, {page_num: scene}, act_lang)

    scene = save_page_scene(projects_dir, project_id, page_num, scene)
    return target, scene


def move_bubble(
    projects_dir: Path,
    project_id: str,
    page_num: int,
    bubble_id: str,
    *,
    x: float | None = None,
    y: float | None = None,
    pos_x: float | None = None,
    pos_y: float | None = None,
    width: float | None = None,
    height: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Move or resize a bubble in pixel or panel-normalized coordinates."""
    scene = load_page_scene(projects_dir, project_id, page_num)
    target = next((b for b in (scene.get("bubbles") or []) if b.get("id") == bubble_id), None)
    if target is None:
        raise KeyError(f"Bubble '{bubble_id}' not found on page {page_num}")

    panel = _find_panel(scene, target.get("panel_id"))
    cw = float(scene.get("canvas_width") or 1240)
    ch = float(scene.get("canvas_height") or 1754)
    rx, ry, rw, rh = [float(v) for v in ((panel or {}).get("rect") or [0, 0, cw, ch])]

    if x is not None:
        target["x"] = round(float(x), 2)
    elif pos_x is not None:
        target["x"] = round(rx + rw * float(pos_x), 2)

    if y is not None:
        target["y"] = round(float(y), 2)
    elif pos_y is not None:
        target["y"] = round(ry + rh * float(pos_y), 2)

    target["pos"] = [
        round(max(0.02, min(0.98, (float(target["x"]) - rx) / max(1.0, rw))), 4),
        round(max(0.02, min(0.98, (float(target["y"]) - ry) / max(1.0, rh))), 4),
    ]
    target["manual_position"] = True
    if width is not None:
        target["width"] = round(max(40.0, float(width)), 2)
    if height is not None:
        target["height"] = round(max(32.0, float(height)), 2)

    scene = save_page_scene(projects_dir, project_id, page_num, scene)
    return target, scene


def delete_bubble(
    projects_dir: Path,
    project_id: str,
    page_num: int,
    bubble_id: str,
) -> dict[str, Any]:
    """Delete a bubble by ID from `scene/page_XX.json`."""
    scene = load_page_scene(projects_dir, project_id, page_num)
    before = len(scene.get("bubbles") or [])
    scene["bubbles"] = [b for b in (scene.get("bubbles") or []) if b.get("id") != bubble_id]
    if len(scene["bubbles"]) == before:
        raise KeyError(f"Bubble '{bubble_id}' not found on page {page_num}")
    return save_page_scene(projects_dir, project_id, page_num, scene)


def apply_project_lettering_font(
    projects_dir: Path,
    project_id: str,
    *,
    speech_font: str = "",
    narration_font: str = "",
    sfx_font: str = "",
    font_family: str = "",
    scope: str = "project",
    page: int | None = None,
    recompose: bool = True,
) -> dict[str, Any]:
    """Batch-switch lettering fonts for one page or the entire project, persist to `workbench_meta.json`,
    update canonical `scene/page_XX.json` + `manifest.json`, and optionally re-render PNGs + PDF.
    """
    pdir = _resolve_project_dir(projects_dir, project_id)
    mpath = pdir / "manifest.json"
    manifest = _read_json(mpath)
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    norm_scope = str(scope or "project").lower().strip()
    if norm_scope not in ("project", "page"):
        raise ValueError(f"Invalid scope '{scope}': expected 'project' or 'page'.")
    if norm_scope == "page" and page is None:
        raise ValueError("'page' is required when scope='page'.")

    raw_all = str(font_family or "").strip()
    raw_speech = str(speech_font or "").strip()
    raw_narration = str(narration_font or "").strip()
    raw_sfx = str(sfx_font or "").strip()

    if not any((raw_all, raw_speech, raw_narration, raw_sfx)):
        raise ValueError("Provide at least one of speech_font, narration_font, sfx_font, or font_family.")

    all_css = resolve_css_stack(raw_all, kind="speech") if raw_all else ""
    speech_css = resolve_css_stack(raw_speech, kind="speech") if raw_speech else all_css
    narration_css = resolve_css_stack(raw_narration, kind="narration") if raw_narration else all_css
    sfx_css = resolve_css_stack(raw_sfx, kind="sfx") if raw_sfx else all_css

    # Persist active lettering font scheme into workbench_meta.json["lettering_fonts"]
    wb_meta = load_workbench_meta(pdir)
    lf = wb_meta.get("lettering_fonts") if isinstance(wb_meta.get("lettering_fonts"), dict) else {}
    defaults = get_default_lettering_fonts()
    lf.setdefault("speech_font", defaults["speech_font"])
    lf.setdefault("narration_font", defaults["narration_font"])
    lf.setdefault("sfx_font", defaults["sfx_font"])

    if raw_speech:
        lf["speech_font"] = canonical_font_id(raw_speech)
    elif raw_all:
        lf["speech_font"] = canonical_font_id(raw_all)
    if raw_narration:
        lf["narration_font"] = canonical_font_id(raw_narration)
    elif raw_all:
        lf["narration_font"] = canonical_font_id(raw_all)
    if raw_sfx:
        lf["sfx_font"] = canonical_font_id(raw_sfx)
    elif raw_all:
        lf["sfx_font"] = canonical_font_id(raw_all)
    lf["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    wb_meta["lettering_fonts"] = lf
    _write_json(pdir / "workbench_meta.json", wb_meta)

    pages_raw = sorted(manifest.get("pages") or [], key=lambda x: int(x.get("page") or 0))
    available_page_nums = [int(pg.get("page") or 0) for pg in pages_raw]
    if norm_scope == "page":
        target_p = int(page)  # type: ignore[arg-type]
        if target_p not in available_page_nums:
            raise FileNotFoundError(f"Page {target_p} not found in project '{project_id}'")
        target_pages = [target_p]
    else:
        target_pages = available_page_nums

    updated_bubbles = 0
    affected_pages: list[int] = []
    updated_scenes: dict[int, dict[str, Any]] = {}

    for pg_num in target_pages:
        scene = load_page_scene(projects_dir, project_id, pg_num, refresh_panels=True)
        for b in scene.get("bubbles") or []:
            bkind = str(b.get("kind") or "speech").lower().strip()
            next_css = ""
            if bkind in ("speech", "thought", "whisper"):
                next_css = speech_css
            elif bkind == "narration":
                next_css = narration_css
            elif bkind in ("shout", "sfx", "title", "system_ui"):
                next_css = sfx_css
            else:
                next_css = all_css or speech_css
            if next_css:
                b["font_family"] = next_css
                updated_bubbles += 1
        saved_scene = save_page_scene(projects_dir, project_id, pg_num, scene)
        updated_scenes[pg_num] = saved_scene
        affected_pages.append(pg_num)

    composed_pages_out: list[dict[str, Any]] = []
    pdf_url: str | None = None

    if recompose and affected_pages:
        with get_project_io_lock(project_id):
            fresh_manifest = _read_json(mpath)
            if isinstance(fresh_manifest, dict):
                style_dict = fresh_manifest.get("style") or {}
                pages_dir = pdir / "pages"
                pages_dir.mkdir(parents=True, exist_ok=True)
                pg_map = {int(pg.get("page") or 0): pg for pg in (fresh_manifest.get("pages") or [])}

                for pg_num in affected_pages:
                    pg_dict = pg_map.get(pg_num)
                    if not pg_dict:
                        continue
                    scene_obj = updated_scenes.get(pg_num) or load_page_scene(projects_dir, project_id, pg_num, refresh_panels=True)
                    page_img = render_scene_page_image(
                        pdir,
                        pg_dict,
                        scene_obj,
                        style_dict,
                        resolve_project_asset,
                    )
                    out_png = pages_dir / f"page_{pg_num:02d}.png"
                    atomic_save_image(page_img, out_png, fmt="PNG")
                    pg_dict["composed_image_path"] = str(out_png)
                    composed_pages_out.append(
                        {
                            "page": pg_num,
                            "url": f"{_file_url_for(pdir, out_png)}?t={int(out_png.stat().st_mtime * 1000)}",
                        }
                    )

                # Re-assemble publication PDF from all rendered page PNGs in page order
                pdf_page_paths: list[Path] = []
                for pg_num in available_page_nums:
                    cand = pages_dir / f"page_{pg_num:02d}.png"
                    if cand.is_file():
                        pdf_page_paths.append(cand)
                if pdf_page_paths:
                    raw_pdf = fresh_manifest.get("output_pdf")
                    if raw_pdf:
                        cand_pdf = Path(str(raw_pdf))
                        try:
                            pdf_target = cand_pdf if cand_pdf.resolve().is_relative_to(pdir.resolve()) else (pages_dir / f"{project_id}.pdf")
                        except Exception:
                            pdf_target = pages_dir / f"{project_id}.pdf"
                    else:
                        pdf_target = pages_dir / f"{project_id}.pdf"
                    export_pages_to_pdf(
                        pdf_page_paths, pdf_target, style=style_dict, title=fresh_manifest.get("title", ""),
                        language=load_workbench_meta(pdir).get("active_language") or fresh_manifest.get("language"),
                    )
                    fresh_manifest["output_pdf"] = str(pdf_target)
                    pdf_url = _file_url_for(pdir, pdf_target)

                _write_json(mpath, fresh_manifest)

    return {
        "ok": True,
        "project_id": project_id,
        "scope": norm_scope,
        "affected_pages": affected_pages,
        "updated_bubbles": updated_bubbles,
        "lettering_fonts": lf,
        "recomposed": bool(recompose),
        "pdf_url": pdf_url,
        "composed_pages": composed_pages_out,
    }


def build_canvas_scene_payload(projects_dir: Path, project_id: str, page_num: int) -> dict[str, Any]:
    """Build structured page scene payload tailored for the React + Fabric.js v6 Studio Canvas."""
    scene = load_page_scene(projects_dir, project_id, page_num, refresh_panels=True)
    scene["project_id"] = project_id
    return {
        "project_id": project_id,
        "page": int(page_num),
        "revision": int(scene.get("revision") or 1),
        "has_source_page": bool(scene.get("has_source_page")),
        "source_page_url": str(scene.get("source_page_url") or ""),
        "source_page_number": scene.get("source_page_number"),
        "source_page_numbers": scene.get("source_page_numbers") or [],
        "canvas_info": {
            "width": int(scene["canvas_width"]),
            "height": int(scene["canvas_height"]),
            "border_width": int(scene.get("border_width") or 4),
            "page_width_mm": float(scene.get("page_width_mm") or 210.0),
            "page_height_mm": float(scene.get("page_height_mm") or 297.0),
        },
        "scene": scene,
    }


def apply_smart_bubbles_to_page(
    projects_dir: Path,
    project_id: str,
    page_num: int,
    *,
    force_all: bool = False,
    bubble_id: str | None = None,
    recompose: bool = True,
) -> dict[str, Any]:
    """1-Click Smart Bubble Auto-Layout across a page's non-pinned bubbles (or all / one selected bubble).

    Runs anti-face-overlap & anti-edge-clipping placement solver, persists canonical `scene/page_XX.json`
    + `manifest.json`, recomposes `pages/page_XX.png`, and returns `{ok, page, relocated_count, scene, page_image_url}`.
    """
    pdir = _resolve_project_dir(projects_dir, project_id)
    mpath = pdir / "manifest.json"
    manifest = _read_json(mpath)
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")
    pg_dict = next((pg for pg in (manifest.get("pages") or []) if int(pg.get("page") or 0) == int(page_num)), None)
    if pg_dict is None:
        raise FileNotFoundError(f"Page {page_num} not found in project '{project_id}'")

    scene = load_page_scene(projects_dir, project_id, page_num, refresh_panels=True)
    style = manifest.get("style") or {}
    reading_dir = str(style.get("reading_direction") or "rtl")

    old_coords: dict[str, tuple[float, float]] = {}
    target_bid = str(bubble_id or "").strip()
    bubbles = scene.get("bubbles") or []
    for b in bubbles:
        bid = str(b.get("id") or "")
        old_coords[bid] = (float(b.get("x") or 0.0), float(b.get("y") or 0.0))
        if force_all:
            b["manual_position"] = False
        elif target_bid and bid == target_bid:
            b["manual_position"] = False

    resolved = solve_scene_bubbles_non_overlapping(scene, reading_direction=reading_dir)
    panel_rect_map = {str(p.get("id") or ""): p.get("rect") for p in (scene.get("panels") or [])}

    relocated_count = 0
    for rb in resolved:
        rb.pop("_max_col_chars", None)
        bid = str(rb.get("id") or "")
        ox, oy = old_coords.get(bid, (float(rb.get("x") or 0.0), float(rb.get("y") or 0.0)))
        nx, ny = float(rb.get("x") or 0.0), float(rb.get("y") or 0.0)
        moved = math.hypot(nx - ox, ny - oy) > 4.0
        if moved:
            relocated_count += 1
            if str(rb.get("kind") or "speech") in ("speech", "whisper") and str(rb.get("tail_style") or "").lower() != "none":
                # Refresh automatic tail direction cleanly after relocation
                rb["tail_dir"] = resolve_tail_dir({**rb, "tail_dir": ""}, panel_rect_map.get(str(rb.get("panel_id") or "")))

    scene["bubbles"] = resolved
    updated_scene = save_page_scene(projects_dir, project_id, page_num, scene)

    page_image_url = ""
    if recompose:
        with get_project_io_lock(project_id):
            fresh_manifest = _read_json(mpath)
            if isinstance(fresh_manifest, dict):
                fresh_pg = next(
                    (pg for pg in (fresh_manifest.get("pages") or []) if int(pg.get("page") or 0) == int(page_num)),
                    pg_dict,
                )
                pages_dir = pdir / "pages"
                pages_dir.mkdir(parents=True, exist_ok=True)
                page_img = render_scene_page_image(
                    pdir,
                    fresh_pg,
                    updated_scene,
                    fresh_manifest.get("style") or style,
                    resolve_project_asset,
                )
                out_png = pages_dir / f"page_{int(page_num):02d}.png"
                atomic_save_image(page_img, out_png, fmt="PNG")
                fresh_pg["composed_image_path"] = str(out_png)
                _write_json(mpath, fresh_manifest)
                page_image_url = f"{_file_url_for(pdir, out_png)}?t={int(out_png.stat().st_mtime * 1000)}"
    if not page_image_url:
        existing_png = pdir / "pages" / f"page_{int(page_num):02d}.png"
        if existing_png.is_file():
            page_image_url = f"{_file_url_for(pdir, existing_png)}?t={int(existing_png.stat().st_mtime * 1000)}"
        else:
            page_image_url = f"/api/workbench/projects/{project_id}/pages/{int(page_num)}/preview?t={int(time.time() * 1000)}"

    return {
        "ok": True,
        "project_id": project_id,
        "page": int(page_num),
        "relocated_count": relocated_count,
        "total_bubbles": len(updated_scene.get("bubbles") or []),
        "scene": updated_scene,
        "page_image_url": page_image_url,
    }


def make_page_snapshot(
    projects_dir: Path,
    project_id: str,
    page_num: int,
    *,
    include_base64: bool = False,
    max_width: int = 960,
) -> dict[str, Any]:
    """Produce a visual observation snapshot (PNG path + optional base64 + exact panel & bubble coords)."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    scene = load_page_scene(projects_dir, project_id, page_num, refresh_panels=True)
    png_bytes = render_live_page_preview_bytes(projects_dir, project_id, page_num, max_width=max_width)
    snap_dir = pdir / "scene" / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    snap_path = snap_dir / f"page_{int(page_num):02d}_rev{scene.get('revision', 1)}.png"
    snap_path.write_bytes(png_bytes)

    im = Image.open(io.BytesIO(png_bytes))
    res: dict[str, Any] = {
        "project_id": project_id,
        "page": int(page_num),
        "revision": int(scene.get("revision") or 1),
        "snapshot_path": str(snap_path),
        "snapshot_url": _file_url_for(pdir, snap_path),
        "snapshot_width": im.width,
        "snapshot_height": im.height,
        "canvas_width": scene["canvas_width"],
        "canvas_height": scene["canvas_height"],
        "panels": [
            {
                "id": p["id"],
                "role": p["role"],
                "rect": p["rect"],
                "status": p["status"],
                "image_path": p.get("image_path") or "",
                "provider": (p.get("generation_params") or {}).get("provider", ""),
                "model": (p.get("generation_params") or {}).get("model", ""),
            }
            for p in scene.get("panels") or []
        ],
        "bubbles": scene.get("bubbles") or [],
    }
    if include_base64:
        res["image_base64_png"] = base64.b64encode(png_bytes).decode("ascii")
    return res


def make_panel_snapshot(
    projects_dir: Path,
    project_id: str,
    panel_id: str,
    *,
    include_base64: bool = False,
) -> dict[str, Any]:
    """Return panel artwork path, optional base64 PNG, and full generation_params for AI inspection."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest = _read_json(pdir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")
    wb_meta = load_workbench_meta(pdir)
    for pg in manifest.get("pages") or []:
        for pnl in pg.get("panels") or []:
            if pnl.get("id") == panel_id:
                params = extract_panel_generation_params(pdir, manifest, pnl, wb_meta)
                resolved = resolve_project_asset(pdir, pnl.get("image_path"), [pdir / "panels" / f"{panel_id}.png"])
                img_path = str(resolved) if resolved is not None else ""
                out: dict[str, Any] = {
                    "project_id": project_id,
                    "page": int(pg.get("page") or 1),
                    "panel_id": panel_id,
                    "image_path": img_path,
                    "image_url": _file_url_for(pdir, resolved) if resolved is not None else "",
                    "generation_params": params,
                }
                if include_base64 and resolved is not None:
                    out["image_base64_png"] = base64.b64encode(resolved.read_bytes()).decode("ascii")
                return out
    raise FileNotFoundError(f"Panel '{panel_id}' not found in project '{project_id}'")


# ============================================================================
# Milestone 4 Wave A: Visual FX, Emotion Stickers & Live Canvas Layout Director
# ============================================================================

def _recompose_page_png(
    pdir: Path,
    project_id: str,
    page_num: int,
    scene: dict[str, Any],
) -> str:
    """Re-render `pages/page_XX.png` atomically from `scene` and return cache-busted file URL."""
    mpath = pdir / "manifest.json"
    with get_project_io_lock(project_id):
        fresh_manifest = _read_json(mpath)
        if not isinstance(fresh_manifest, dict):
            return ""
        fresh_pg = next(
            (pg for pg in (fresh_manifest.get("pages") or []) if int(pg.get("page") or 0) == int(page_num)),
            None,
        )
        if fresh_pg is None:
            return ""
        pages_dir = pdir / "pages"
        pages_dir.mkdir(parents=True, exist_ok=True)
        page_img = render_scene_page_image(
            pdir,
            fresh_pg,
            scene,
            fresh_manifest.get("style") or {},
            resolve_project_asset,
        )
        out_png = pages_dir / f"page_{int(page_num):02d}.png"
        atomic_save_image(page_img, out_png, fmt="PNG")
        fresh_pg["composed_image_path"] = str(out_png)
        _write_json(mpath, fresh_manifest)
        return f"{_file_url_for(pdir, out_png)}?t={int(out_png.stat().st_mtime * 1000)}"


def _fallback_page_image_url(pdir: Path, project_id: str, page_num: int) -> str:
    existing_png = pdir / "pages" / f"page_{int(page_num):02d}.png"
    if existing_png.is_file():
        return f"{_file_url_for(pdir, existing_png)}?t={int(existing_png.stat().st_mtime * 1000)}"
    return f"/api/workbench/projects/{project_id}/pages/{int(page_num)}/preview?t={int(time.time() * 1000)}"


def set_panel_fx(
    projects_dir: Path,
    project_id: str,
    panel_id: str,
    fx_layers: list[dict[str, Any]],
    *,
    page: int | None = None,
    recompose: bool = True,
) -> dict[str, Any]:
    """Attach/replace procedural vector FX layers (focus lines, speed lines, halftone vignette, flash burst) on a panel."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    mpath = pdir / "manifest.json"
    manifest = _read_json(mpath)
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    target_page: int | None = None
    target_pnl: dict[str, Any] | None = None
    for pg in manifest.get("pages") or []:
        if page is not None and int(pg.get("page") or 0) != int(page):
            continue
        for pnl in pg.get("panels") or []:
            if str(pnl.get("id") or "") == panel_id:
                target_page = int(pg.get("page") or 1)
                target_pnl = pnl
                break
        if target_pnl is not None:
            break

    if target_pnl is None or target_page is None:
        raise FileNotFoundError(f"Panel '{panel_id}' not found in project '{project_id}'")

    norm_layers = normalize_panel_fx_layers(fx_layers)
    target_pnl["fx_layers"] = norm_layers
    _write_json(mpath, manifest)

    wb_meta = load_workbench_meta(pdir)
    wb_panels = wb_meta.setdefault("panels", {})
    pmeta = wb_panels.get(panel_id) or {}
    pmeta["fx_layers"] = norm_layers
    pmeta["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    wb_panels[panel_id] = pmeta
    _write_json(pdir / "workbench_meta.json", wb_meta)

    scene = load_page_scene(projects_dir, project_id, target_page, refresh_panels=True)
    for sp in scene.get("panels") or []:
        if str(sp.get("id") or "") == panel_id:
            sp["fx_layers"] = norm_layers
            if isinstance(sp.get("generation_params"), dict):
                sp["generation_params"]["fx_layers"] = norm_layers
    updated_scene = save_page_scene(projects_dir, project_id, target_page, scene)

    page_image_url = (
        _recompose_page_png(pdir, project_id, target_page, updated_scene)
        if recompose
        else _fallback_page_image_url(pdir, project_id, target_page)
    )
    return {
        "ok": True,
        "project_id": project_id,
        "page": target_page,
        "panel_id": panel_id,
        "fx_layers": norm_layers,
        "scene": updated_scene,
        "page_image_url": page_image_url,
    }


def add_page_sticker(
    projects_dir: Path,
    project_id: str,
    page_num: int,
    *,
    kind: str,
    panel_id: str | None = None,
    x: float | None = None,
    y: float | None = None,
    pos_x: float | None = None,
    pos_y: float | None = None,
    size: float | None = None,
    rotation: float = 0.0,
    color: str = "",
    opacity: float = 1.0,
    recompose: bool = True,
) -> dict[str, Any]:
    """Add a vector comic emotion sticker onto a page scene and optionally recompose."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    scene = load_page_scene(projects_dir, project_id, page_num, refresh_panels=True)
    panel = _find_panel(scene, panel_id)
    cw = float(scene.get("canvas_width") or 1240)
    ch = float(scene.get("canvas_height") or 1754)
    if panel:
        rx, ry, rw, rh = [float(v) for v in (panel.get("rect") or [0, 0, cw, ch])]
        resolved_pid = str(panel.get("id") or "")
    else:
        rx, ry, rw, rh = 0.0, 0.0, cw, ch
        resolved_pid = ""

    if x is not None and y is not None:
        sx, sy = float(x), float(y)
    elif pos_x is not None or pos_y is not None:
        px_n = max(0.05, min(0.95, float(pos_x if pos_x is not None else 0.78)))
        py_n = max(0.05, min(0.95, float(pos_y if pos_y is not None else 0.22)))
        sx, sy = rx + rw * px_n, ry + rh * py_n
    else:
        existing_in_panel = sum(1 for s in (scene.get("stickers") or []) if str(s.get("panel_id") or "") == resolved_pid)
        offsets = [(0.78, 0.22), (0.22, 0.22), (0.78, 0.78), (0.22, 0.78), (0.50, 0.22)]
        ox, oy = offsets[existing_in_panel % len(offsets)]
        sx, sy = rx + rw * ox, ry + rh * oy

    sx = max(24.0, min(cw - 24.0, sx))
    sy = max(24.0, min(ch - 24.0, sy))

    sticker = normalize_sticker(
        {
            "id": f"st_{uuid.uuid4().hex[:8]}",
            "kind": kind,
            "panel_id": resolved_pid,
            "x": sx,
            "y": sy,
            "size": size,
            "rotation": rotation,
            "color": color,
            "opacity": opacity,
        },
        default_panel_id=resolved_pid,
    )
    scene.setdefault("stickers", []).append(sticker)
    updated_scene = save_page_scene(projects_dir, project_id, page_num, scene)

    page_image_url = (
        _recompose_page_png(pdir, project_id, page_num, updated_scene)
        if recompose
        else _fallback_page_image_url(pdir, project_id, page_num)
    )
    return {
        "ok": True,
        "project_id": project_id,
        "page": int(page_num),
        "sticker": sticker,
        "total_stickers": len(updated_scene.get("stickers") or []),
        "scene": updated_scene,
        "page_image_url": page_image_url,
    }


def delete_page_sticker(
    projects_dir: Path,
    project_id: str,
    page_num: int,
    sticker_id: str,
    *,
    recompose: bool = True,
) -> dict[str, Any]:
    """Delete an emotion sticker by ID from a page scene and optionally recompose."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    scene = load_page_scene(projects_dir, project_id, page_num, refresh_panels=True)
    stickers = list(scene.get("stickers") or [])
    remaining = [s for s in stickers if str(s.get("id") or "") != sticker_id]
    if len(remaining) == len(stickers):
        raise KeyError(f"Sticker '{sticker_id}' not found on page {page_num}")
    scene["stickers"] = remaining
    updated_scene = save_page_scene(projects_dir, project_id, page_num, scene)

    page_image_url = (
        _recompose_page_png(pdir, project_id, page_num, updated_scene)
        if recompose
        else _fallback_page_image_url(pdir, project_id, page_num)
    )
    return {
        "ok": True,
        "project_id": project_id,
        "page": int(page_num),
        "deleted_sticker_id": sticker_id,
        "remaining_stickers": len(remaining),
        "scene": updated_scene,
        "page_image_url": page_image_url,
    }


def apply_layout_template_to_page(
    projects_dir: Path,
    project_id: str,
    page_num: int,
    template_id: str,
    *,
    recompose: bool = True,
) -> dict[str, Any]:
    """Switch a page's panel layout template live while non-destructively preserving artworks, prompts, cast, FX & bubbles."""
    from mangaflow.core.models import StyleSpec
    from mangaflow.core.styles import build_style_spec
    from .offline_planner import materialize_studio_template
    from .pipeline_steps import list_page_templates

    tid = str(template_id or "").strip()
    valid_ids = {t["id"] for t in list_page_templates()}
    if tid not in valid_ids:
        raise ValueError(f"Unknown layout template '{tid}'. Valid templates: {', '.join(sorted(valid_ids))}")

    pdir = _resolve_project_dir(projects_dir, project_id)
    mpath = pdir / "manifest.json"
    manifest = _read_json(mpath)
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    pg_dict = next((pg for pg in (manifest.get("pages") or []) if int(pg.get("page") or 0) == int(page_num)), None)
    if pg_dict is None:
        raise FileNotFoundError(f"Page {page_num} not found in project '{project_id}'")

    scene = load_page_scene(projects_dir, project_id, page_num, refresh_panels=True)
    style_dict = manifest.get("style") or {}
    try:
        style_cfg = StyleSpec.model_validate(style_dict)
    except Exception:
        style_cfg = build_style_spec(str(style_dict.get("preset") or "watercolor_shojo"), {})
    reading_dir = str(style_dict.get("reading_direction") or "rtl")
    wb_meta = load_workbench_meta(pdir)

    slots = materialize_studio_template(tid, style_cfg)
    old_manifest_panels = list(pg_dict.get("panels") or [])
    old_scene_panels = {str(p.get("id") or ""): p for p in (scene.get("panels") or [])}
    old_id_order = [str(p.get("id") or "") for p in old_manifest_panels]
    old_rect_map = {
        str(p.get("id") or ""): [float(v) for v in (p.get("rect") or [0, 0, 1240, 1754])]
        for p in (scene.get("panels") or old_manifest_panels)
    }

    new_manifest_panels: list[dict[str, Any]] = []
    new_scene_panels: list[dict[str, Any]] = []
    old_to_new_pid: dict[str, str] = {}

    for idx, sl in enumerate(slots):
        new_pid = f"p{int(page_num)}_{idx + 1}"
        rect = [int(round(v)) for v in sl.rect]
        poly = [[float(pt[0]), float(pt[1])] for pt in sl.polygon]
        role_val = str(getattr(sl.suggested_role, "value", sl.suggested_role) or "medium")
        gen_sz = [int(sl.gen_size[0]), int(sl.gen_size[1])]
        ar_str = str(getattr(sl, "aspect_ratio", "1:1") or "1:1")
        area_pct = int(getattr(sl, "area_share_pct", 25) or 25)

        if idx < len(old_manifest_panels):
            src = dict(old_manifest_panels[idx])
            old_pid = str(src.get("id") or new_pid)
            old_to_new_pid[old_pid] = new_pid
            old_sp = old_scene_panels.get(old_pid) or {}
            fx_layers = normalize_panel_fx_layers(old_sp.get("fx_layers") or src.get("fx_layers") or [])
            src.update(
                {
                    "id": new_pid,
                    "page": int(page_num),
                    "index_in_page": idx + 1,
                    "rect": rect,
                    "polygon": poly,
                    "bleed": bool(getattr(sl, "bleed", False)),
                    "gen_size": gen_sz,
                    "aspect_ratio": ar_str,
                    "area_share_pct": area_pct,
                    "fx_layers": fx_layers,
                }
            )
            mp_new = src
        else:
            fx_layers = []
            mp_new = {
                "id": new_pid,
                "page": int(page_num),
                "index_in_page": idx + 1,
                "role": role_val,
                "rect": rect,
                "polygon": poly,
                "bleed": bool(getattr(sl, "bleed", False)),
                "gen_size": gen_sz,
                "aspect_ratio": ar_str,
                "area_share_pct": area_pct,
                "beat_summary": "",
                "character_ids": [],
                "character_states": {},
                "location_id": str(old_manifest_panels[-1].get("location_id") or "") if old_manifest_panels else "",
                "action_and_expression": "",
                "prompt_natural": "",
                "prompt_danbooru": "",
                "negative_prompt": "",
                "texts": [],
                "fx_layers": [],
                "status": "pending",
            }
        new_manifest_panels.append(mp_new)

        resolved_img = resolve_project_asset(pdir, mp_new.get("image_path"), [pdir / "panels" / f"{new_pid}.png"])
        img_path = str(resolved_img) if resolved_img is not None else ""
        if img_path:
            mp_new["image_path"] = img_path

        new_scene_panels.append(
            {
                "id": new_pid,
                "index_in_page": idx + 1,
                "role": str(mp_new.get("role") or role_val),
                "character_ids": [str(c) for c in (mp_new.get("character_ids") or []) if str(c).strip()],
                "rect": list(rect),
                "base_rect": list(rect),
                "polygon": [list(pt) for pt in poly],
                "polygon_norm": _poly_to_norm(poly, float(scene.get("canvas_width") or style_cfg.page_width or 1240), float(scene.get("canvas_height") or style_cfg.page_height or 1754)),
                "base_polygon": [list(pt) for pt in poly],
                "bleed": bool(mp_new.get("bleed", False)),
                "fx_layers": fx_layers,
                "image_path": img_path,
                "image_url": _panel_image_url(pdir, new_pid, img_path),
                "status": str(mp_new.get("status") or ("generated" if img_path else "pending")),
                "generation_params": extract_panel_generation_params(pdir, manifest, mp_new, wb_meta),
            }
        )

    last_new_pid = new_scene_panels[-1]["id"] if new_scene_panels else f"p{int(page_num)}_1"
    for old_pid in old_id_order:
        if old_pid not in old_to_new_pid:
            old_to_new_pid[old_pid] = last_new_pid

    new_rect_map = {str(p["id"]): [float(v) for v in p["rect"]] for p in new_scene_panels}

    # Reflow all bubbles cleanly into the new panel rects (zero lost dialogue!)
    reflowed_bubbles: list[dict[str, Any]] = []
    for b in scene.get("bubbles") or []:
        nb = dict(b)
        old_pid = str(nb.get("panel_id") or "")
        target_pid = old_to_new_pid.get(old_pid, new_scene_panels[0]["id"] if new_scene_panels else old_pid)
        nb["panel_id"] = target_pid
        nr = new_rect_map.get(target_pid, [44.0, 44.0, 1152.0, 1666.0])
        pos = nb.get("pos") if isinstance(nb.get("pos"), (list, tuple)) and len(nb["pos"]) >= 2 else [0.5, 0.2]
        nb["x"] = round(nr[0] + nr[2] * max(0.08, min(0.92, float(pos[0]))), 2)
        nb["y"] = round(nr[1] + nr[3] * max(0.08, min(0.92, float(pos[1]))), 2)
        nb["manual_position"] = False
        reflowed_bubbles.append(nb)

    # Re-project stickers proportionally into their new panel rects
    reflowed_stickers: list[dict[str, Any]] = []
    for st in scene.get("stickers") or []:
        ns = dict(st)
        old_pid = str(ns.get("panel_id") or "")
        target_pid = old_to_new_pid.get(old_pid, last_new_pid)
        old_r = old_rect_map.get(old_pid)
        new_r = new_rect_map.get(target_pid)
        if old_r and new_r and old_r[2] > 1 and old_r[3] > 1:
            nx = max(0.06, min(0.94, (float(ns.get("x") or 0.0) - old_r[0]) / old_r[2]))
            ny = max(0.06, min(0.94, (float(ns.get("y") or 0.0) - old_r[1]) / old_r[3]))
            ns["x"] = round(new_r[0] + new_r[2] * nx, 2)
            ns["y"] = round(new_r[1] + new_r[3] * ny, 2)
        ns["panel_id"] = target_pid
        reflowed_stickers.append(ns)

    pg_dict["template_id"] = tid
    pg_dict["gutter_scale"] = 1.0
    pg_dict["panels"] = new_manifest_panels
    _write_json(mpath, manifest)

    scene["template_id"] = tid
    scene["gutter_scale"] = 1.0
    scene["panels"] = new_scene_panels
    scene["bubbles"] = reflowed_bubbles
    scene["stickers"] = reflowed_stickers

    resolved_bubbles = solve_scene_bubbles_non_overlapping(scene, reading_direction=reading_dir)
    for rb in resolved_bubbles:
        rb.pop("_max_col_chars", None)
        if str(rb.get("kind") or "speech") in ("speech", "whisper") and str(rb.get("tail_style") or "").lower() != "none":
            rb["tail_dir"] = resolve_tail_dir({**rb, "tail_dir": ""}, new_rect_map.get(str(rb.get("panel_id") or "")))
    scene["bubbles"] = resolved_bubbles

    updated_scene = save_page_scene(projects_dir, project_id, page_num, scene)
    page_image_url = (
        _recompose_page_png(pdir, project_id, page_num, updated_scene)
        if recompose
        else _fallback_page_image_url(pdir, project_id, page_num)
    )
    return {
        "ok": True,
        "project_id": project_id,
        "page": int(page_num),
        "template_id": tid,
        "panels_count": len(new_scene_panels),
        "scene": updated_scene,
        "page_image_url": page_image_url,
    }


def _rewrite_versions_dir_paths(hist_dir: Path, old_pid: str, new_pid: str) -> None:
    """Keep archived_path values in `history/<pid>/versions.json` pointing inside the swapped panel folder."""
    vpath = hist_dir / "versions.json"
    raw = _read_json(vpath)
    if not isinstance(raw, list):
        return
    dirty = False
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        ap = str(entry.get("archived_path") or "")
        if ap:
            fname = Path(ap.replace("\\", "/")).name
            new_ap = str(hist_dir / fname)
            if new_ap != ap:
                entry["archived_path"] = new_ap
                dirty = True
    if dirty:
        _write_json(vpath, raw)


def swap_page_panels(
    projects_dir: Path,
    project_id: str,
    page_num: int,
    panel_a_id: str,
    panel_b_id: str,
    *,
    recompose: bool = True,
) -> dict[str, Any]:
    """Atomically swap two panels on a page: artworks, version histories, workbench_meta, prompts/cast/FX & bubbles."""
    pa_id = str(panel_a_id or "").strip()
    pb_id = str(panel_b_id or "").strip()
    if not pa_id or not pb_id or pa_id == pb_id:
        raise ValueError("Provide two distinct panel IDs (panel_a_id and panel_b_id) on the same page.")

    pdir = _resolve_project_dir(projects_dir, project_id)
    mpath = pdir / "manifest.json"

    with get_project_io_lock(project_id):
        manifest = _read_json(mpath)
        if not isinstance(manifest, dict):
            raise FileNotFoundError(f"manifest.json not found in {project_id}")
        pg_dict = next((pg for pg in (manifest.get("pages") or []) if int(pg.get("page") or 0) == int(page_num)), None)
        if pg_dict is None:
            raise FileNotFoundError(f"Page {page_num} not found in project '{project_id}'")

        ma = next((p for p in (pg_dict.get("panels") or []) if str(p.get("id") or "") == pa_id), None)
        mb = next((p for p in (pg_dict.get("panels") or []) if str(p.get("id") or "") == pb_id), None)
        if ma is None or mb is None:
            raise FileNotFoundError(f"Panel '{pa_id}' or '{pb_id}' not found on page {page_num} of '{project_id}'")

        scene = load_page_scene(projects_dir, project_id, page_num, refresh_panels=True)
        sa = next((p for p in (scene.get("panels") or []) if str(p.get("id") or "") == pa_id), None)
        sb = next((p for p in (scene.get("panels") or []) if str(p.get("id") or "") == pb_id), None)
        if sa is None or sb is None:
            raise FileNotFoundError(f"Scene panel '{pa_id}' or '{pb_id}' not found on page {page_num}")

        # 1. Swap panel artwork files on disk (`panels/{a}.png` <-> `panels/{b}.png`)
        panels_dir = pdir / "panels"
        panels_dir.mkdir(parents=True, exist_ok=True)
        fa = panels_dir / f"{pa_id}.png"
        fb = panels_dir / f"{pb_id}.png"
        a_exists, b_exists = fa.is_file(), fb.is_file()
        if a_exists and b_exists:
            tmp_img = panels_dir / f".swap_{uuid.uuid4().hex[:8]}.png"
            _windows_safe_replace(fa, tmp_img)
            _windows_safe_replace(fb, fa)
            _windows_safe_replace(tmp_img, fb)
        elif a_exists:
            _windows_safe_replace(fa, fb)
        elif b_exists:
            _windows_safe_replace(fb, fa)

        # 2. Swap version history folders (`history/{a}` <-> `history/{b}`)
        hist_root = pdir / "history"
        ha = hist_root / pa_id
        hb = hist_root / pb_id
        ha_exists, hb_exists = ha.is_dir(), hb.is_dir()
        if ha_exists and hb_exists:
            tmp_h = hist_root / f".swap_{uuid.uuid4().hex[:8]}"
            shutil.move(str(ha), str(tmp_h))
            shutil.move(str(hb), str(ha))
            shutil.move(str(tmp_h), str(hb))
            _rewrite_versions_dir_paths(ha, pb_id, pa_id)
            _rewrite_versions_dir_paths(hb, pa_id, pb_id)
        elif ha_exists:
            shutil.move(str(ha), str(hb))
            _rewrite_versions_dir_paths(hb, pa_id, pb_id)
        elif hb_exists:
            shutil.move(str(hb), str(ha))
            _rewrite_versions_dir_paths(ha, pb_id, pa_id)

        # 3. Swap workbench_meta panel entries
        wb_meta = load_workbench_meta(pdir)
        wb_panels = wb_meta.setdefault("panels", {})
        meta_a = wb_panels.get(pa_id)
        meta_b = wb_panels.get(pb_id)
        if meta_b is not None:
            wb_panels[pa_id] = meta_b
        else:
            wb_panels.pop(pa_id, None)
        if meta_a is not None:
            wb_panels[pb_id] = meta_a
        else:
            wb_panels.pop(pb_id, None)
        _write_json(pdir / "workbench_meta.json", wb_meta)

        # 4. Swap content fields on manifest panels while preserving each slot's geometry (rect/polygon/bleed/gen_size)
        swap_keys = (
            "role",
            "beat_summary",
            "character_ids",
            "character_states",
            "location_id",
            "action_and_expression",
            "gaze_direction",
            "prompt_natural",
            "prompt_danbooru",
            "negative_prompt",
            "seed",
            "qa_score",
            "qa_feedback",
            "status",
            "fx_layers",
            "director_chips",
            "redraw_source_path",
            "redraw_mode",
            "redraw_denoise",
        )
        for key in swap_keys:
            va = ma.get(key)
            vb = mb.get(key)
            if vb is not None:
                ma[key] = vb
            else:
                ma.pop(key, None)
            if va is not None:
                mb[key] = va
            else:
                mb.pop(key, None)

        ma["image_path"] = str(fa) if fa.is_file() else ""
        mb["image_path"] = str(fb) if fb.is_file() else ""
        _write_json(mpath, manifest)

        # 5. Swap scene panel metadata & re-anchor bubbles + stickers into the swapped rects
        rect_a = [float(v) for v in (sa.get("rect") or [0, 0, 1240, 1754])]
        rect_b = [float(v) for v in (sb.get("rect") or [0, 0, 1240, 1754])]
        for sp_key in ("role", "character_ids", "fx_layers", "status"):
            sa[sp_key], sb[sp_key] = sb.get(sp_key), sa.get(sp_key)

        sa["image_path"] = ma["image_path"]
        sa["image_url"] = _panel_image_url(pdir, pa_id, ma["image_path"])
        sa["generation_params"] = extract_panel_generation_params(pdir, manifest, ma, wb_meta)
        sb["image_path"] = mb["image_path"]
        sb["image_url"] = _panel_image_url(pdir, pb_id, mb["image_path"])
        sb["generation_params"] = extract_panel_generation_params(pdir, manifest, mb, wb_meta)

        for b in scene.get("bubbles") or []:
            pid = str(b.get("panel_id") or "")
            if pid == pa_id:
                b["panel_id"] = pb_id
                pos = b.get("pos") if isinstance(b.get("pos"), (list, tuple)) and len(b["pos"]) >= 2 else [0.5, 0.2]
                b["x"] = round(rect_b[0] + rect_b[2] * max(0.08, min(0.92, float(pos[0]))), 2)
                b["y"] = round(rect_b[1] + rect_b[3] * max(0.08, min(0.92, float(pos[1]))), 2)
                b["manual_position"] = False
            elif pid == pb_id:
                b["panel_id"] = pa_id
                pos = b.get("pos") if isinstance(b.get("pos"), (list, tuple)) and len(b["pos"]) >= 2 else [0.5, 0.2]
                b["x"] = round(rect_a[0] + rect_a[2] * max(0.08, min(0.92, float(pos[0]))), 2)
                b["y"] = round(rect_a[1] + rect_a[3] * max(0.08, min(0.92, float(pos[1]))), 2)
                b["manual_position"] = False

        for st in scene.get("stickers") or []:
            pid = str(st.get("panel_id") or "")
            if pid == pa_id and rect_a[2] > 1 and rect_a[3] > 1:
                nx = max(0.06, min(0.94, (float(st.get("x") or 0.0) - rect_a[0]) / rect_a[2]))
                ny = max(0.06, min(0.94, (float(st.get("y") or 0.0) - rect_a[1]) / rect_a[3]))
                st["panel_id"] = pb_id
                st["x"] = round(rect_b[0] + rect_b[2] * nx, 2)
                st["y"] = round(rect_b[1] + rect_b[3] * ny, 2)
            elif pid == pb_id and rect_b[2] > 1 and rect_b[3] > 1:
                nx = max(0.06, min(0.94, (float(st.get("x") or 0.0) - rect_b[0]) / rect_b[2]))
                ny = max(0.06, min(0.94, (float(st.get("y") or 0.0) - rect_b[1]) / rect_b[3]))
                st["panel_id"] = pa_id
                st["x"] = round(rect_a[0] + rect_a[2] * nx, 2)
                st["y"] = round(rect_a[1] + rect_a[3] * ny, 2)

        reading_dir = str((manifest.get("style") or {}).get("reading_direction") or "rtl")
        resolved_bubbles = solve_scene_bubbles_non_overlapping(scene, reading_direction=reading_dir)
        rect_map = {str(p["id"]): p["rect"] for p in (scene.get("panels") or [])}
        for rb in resolved_bubbles:
            rb.pop("_max_col_chars", None)
            if str(rb.get("kind") or "speech") in ("speech", "whisper") and str(rb.get("tail_style") or "").lower() != "none":
                rb["tail_dir"] = resolve_tail_dir({**rb, "tail_dir": ""}, rect_map.get(str(rb.get("panel_id") or "")))
        scene["bubbles"] = resolved_bubbles

    updated_scene = save_page_scene(projects_dir, project_id, page_num, scene)
    page_image_url = (
        _recompose_page_png(pdir, project_id, page_num, updated_scene)
        if recompose
        else _fallback_page_image_url(pdir, project_id, page_num)
    )
    return {
        "ok": True,
        "project_id": project_id,
        "page": int(page_num),
        "panel_a_id": pa_id,
        "panel_b_id": pb_id,
        "scene": updated_scene,
        "page_image_url": page_image_url,
    }


def _apply_gutter_scale_to_geometry(
    base_rect: list[float],
    base_polygon: list[list[float]],
    gutter_scale: float,
    cw: float,
    ch: float,
) -> tuple[list[int], list[list[float]]]:
    """Losslessly inset/outset panel geometry from its unscaled `base_rect`/`base_polygon`."""
    bx, by, bw, bh = [float(v) for v in base_rect]
    scale = max(0.5, min(1.8, float(gutter_scale)))
    # Positive delta when gutter_scale > 1.0 shrinks panel inward -> wider gutters; < 1.0 expands outward
    delta = (scale - 1.0) * 16.0
    max_inset_x = max(0.0, (bw - 80.0) * 0.45)
    max_inset_y = max(0.0, (bh - 80.0) * 0.45)
    dx = max(-min(bx - 8.0, cw - (bx + bw) - 8.0, 20.0), min(max_inset_x, delta))
    dy = max(-min(by - 8.0, ch - (by + bh) - 8.0, 20.0), min(max_inset_y, delta))

    nx = max(8.0, bx + dx)
    ny = max(8.0, by + dy)
    nw = max(80.0, min(cw - nx - 8.0, bw - 2.0 * dx))
    nh = max(80.0, min(ch - ny - 8.0, bh - 2.0 * dy))
    new_rect = [int(round(nx)), int(round(ny)), int(round(nw)), int(round(nh))]

    if base_polygon and bw > 1.0 and bh > 1.0:
        new_poly = [
            [
                round(nx + ((float(pt[0]) - bx) / bw) * nw, 2),
                round(ny + ((float(pt[1]) - by) / bh) * nh, 2),
            ]
            for pt in base_polygon
        ]
    else:
        new_poly = [
            [float(new_rect[0]), float(new_rect[1])],
            [float(new_rect[0] + new_rect[2]), float(new_rect[1])],
            [float(new_rect[0] + new_rect[2]), float(new_rect[1] + new_rect[3])],
            [float(new_rect[0]), float(new_rect[1] + new_rect[3])],
        ]
    return new_rect, new_poly


def update_page_style(
    projects_dir: Path,
    project_id: str,
    page_num: int,
    *,
    page_mood: str | None = None,
    border_width: int | None = None,
    gutter_scale: float | None = None,
    panel_bleed_map: dict[str, bool] | None = None,
    recompose: bool = True,
) -> dict[str, Any]:
    """Update page mood (present/flashback/time_bridge), border thickness, lossless gutter scale, and per-panel bleed."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    mpath = pdir / "manifest.json"
    manifest = _read_json(mpath)
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")
    pg_dict = next((pg for pg in (manifest.get("pages") or []) if int(pg.get("page") or 0) == int(page_num)), None)
    if pg_dict is None:
        raise FileNotFoundError(f"Page {page_num} not found in project '{project_id}'")

    scene = load_page_scene(projects_dir, project_id, page_num, refresh_panels=True)
    cw = float(scene.get("canvas_width") or 1240)
    ch = float(scene.get("canvas_height") or 1754)

    if page_mood is not None:
        norm_mood = str(page_mood).strip().lower()
        if norm_mood not in ("present", "flashback", "time_bridge"):
            raise ValueError("page_mood must be 'present', 'flashback', or 'time_bridge'.")
        scene["page_mood"] = norm_mood
        pg_dict["page_mood"] = norm_mood

    if border_width is not None:
        bw = max(0, min(16, int(border_width)))
        scene["border_width"] = bw
        pg_dict["border_width"] = bw

    mp_by_id = {str(p.get("id") or ""): p for p in (pg_dict.get("panels") or [])}

    if isinstance(panel_bleed_map, dict):
        for sp in scene.get("panels") or []:
            pid = str(sp.get("id") or "")
            if pid in panel_bleed_map:
                bval = bool(panel_bleed_map[pid])
                sp["bleed"] = bval
                if pid in mp_by_id:
                    mp_by_id[pid]["bleed"] = bval

    if gutter_scale is not None:
        gs = round(max(0.5, min(1.8, float(gutter_scale))), 3)
        scene["gutter_scale"] = gs
        pg_dict["gutter_scale"] = gs
        for sp in scene.get("panels") or []:
            pid = str(sp.get("id") or "")
            base_r = [float(v) for v in (sp.get("base_rect") or sp.get("rect") or [0, 0, cw, ch])]
            base_p = [list(pt) for pt in (sp.get("base_polygon") or sp.get("polygon") or [])]
            sp["base_rect"] = [int(round(v)) for v in base_r]
            sp["base_polygon"] = base_p
            new_r, new_p = _apply_gutter_scale_to_geometry(base_r, base_p, gs, cw, ch)
            sp["rect"] = new_r
            sp["polygon"] = new_p
            sp["polygon_norm"] = _poly_to_norm(new_p, cw, ch)
            if pid in mp_by_id:
                mp_by_id[pid]["rect"] = new_r
                mp_by_id[pid]["polygon"] = new_p
                mp_by_id[pid]["polygon_norm"] = list(sp["polygon_norm"])
                mp_by_id[pid]["base_rect"] = sp["base_rect"]
                mp_by_id[pid]["base_polygon"] = base_p
        # Keep bubbles smoothly aligned inside adjusted rects
        rect_map = {str(p["id"]): [float(v) for v in p["rect"]] for p in (scene.get("panels") or [])}
        for b in scene.get("bubbles") or []:
            r = rect_map.get(str(b.get("panel_id") or ""))
            if r:
                pos = b.get("pos") if isinstance(b.get("pos"), (list, tuple)) and len(b["pos"]) >= 2 else [0.5, 0.2]
                b["x"] = round(r[0] + r[2] * max(0.06, min(0.94, float(pos[0]))), 2)
                b["y"] = round(r[1] + r[3] * max(0.06, min(0.94, float(pos[1]))), 2)

    _write_json(mpath, manifest)
    updated_scene = save_page_scene(projects_dir, project_id, page_num, scene)

    page_image_url = (
        _recompose_page_png(pdir, project_id, page_num, updated_scene)
        if recompose
        else _fallback_page_image_url(pdir, project_id, page_num)
    )
    bleed_out = {str(p.get("id") or ""): bool(p.get("bleed", False)) for p in (updated_scene.get("panels") or [])}
    return {
        "ok": True,
        "project_id": project_id,
        "page": int(page_num),
        "page_mood": str(updated_scene.get("page_mood") or "present"),
        "border_width": int(updated_scene.get("border_width") if updated_scene.get("border_width") is not None else 4),
        "gutter_scale": float(updated_scene.get("gutter_scale") or 1.0),
        "panel_bleed_map": bleed_out,
        "scene": updated_scene,
        "page_image_url": page_image_url,
    }
