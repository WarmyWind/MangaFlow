"""Interactive Living Motion Manga / Animatic Timeline Builder & Self-Contained Offline HTML5 Motion-Comic Exporter.

Zero GPU cost, zero ffmpeg/CDN dependencies: derives deterministic Ken Burns camera keyframes
directly from each page's canonical `scene/page_XX.json` (`panels[].rect` + ordered `bubbles[]`)
and exports a 100% standalone offline `.html` motion-comic player with inlined JPEG frames.
"""

from __future__ import annotations

import base64
import html
import io
import json
import time
from pathlib import Path
from typing import Any

from PIL import Image

from .lettering_export import atomic_write_bytes, render_scene_page_image
from .localization import build_localized_scene_view, normalize_lang_code
from .project_service import (
    _file_url_for,
    _read_json,
    _resolve_project_dir,
    load_workbench_meta,
    resolve_project_asset,
)
from .scene_store import load_page_scene


def _choose_pan_preset(role: str, rw: float, rh: float, kind: str, sfx_text: str) -> str:
    r = str(role or "medium").lower().strip()
    k = str(kind or "speech").lower().strip()
    if r == "impact" or k == "shout" or bool(sfx_text):
        return "impact_shake"
    if r in ("closeup", "insert"):
        return "zoom_in"
    if r == "establishing" or (rw / max(1.0, rh)) >= 1.55:
        return "pan_lr"
    return "slow_drift"


def _compute_beat_duration_ms(caption_text: str, sfx_text: str, role: str) -> int:
    clean = str(caption_text or "").strip()
    if not clean:
        return 2400 if sfx_text else (2800 if str(role).lower() == "establishing" else 2600)
    # Latin words have more chars per word than CJK; adjust smoothly
    ascii_chars = sum(1 for ch in clean if ord(ch) < 128)
    cjk_chars = len(clean) - ascii_chars
    eff_units = cjk_chars * 1.0 + ascii_chars * 0.45
    return max(2200, min(6500, int(round(1800 + eff_units * 135))))


def build_animatic_timeline(
    projects_dir: Path,
    project_id: str,
    *,
    language: str | None = None,
    pages: list[int] | None = None,
) -> dict[str, Any]:
    """Build deterministic panel-by-panel Animatic camera & dialogue timeline from `scene/page_XX.json`."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest = _read_json(pdir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    wb_meta = load_workbench_meta(pdir)
    style = manifest.get("style") or {}
    reading_dir = str(style.get("reading_direction") or "rtl")
    active_lang = str(wb_meta.get("active_language") or manifest.get("language") or "zh")
    target_lang = normalize_lang_code(language) if language else (active_lang if active_lang in ("zh", "en", "ja", "ko") else "zh")

    pages_meta = sorted(manifest.get("pages") or [], key=lambda x: int(x.get("page") or 0))
    if pages:
        allow_set = {int(p) for p in pages}
        pages_meta = [pg for pg in pages_meta if int(pg.get("page") or 0) in allow_set]

    pages_out: list[dict[str, Any]] = []
    beats: list[dict[str, Any]] = []
    total_duration_ms = 0

    for pg in pages_meta:
        pg_num = int(pg.get("page") or 1)
        scene = load_page_scene(projects_dir, project_id, pg_num, refresh_panels=True)
        if language:
            scene = build_localized_scene_view(scene, target_lang, style)

        cw = max(1, int(scene.get("canvas_width") or style.get("page_width") or 1240))
        ch = max(1, int(scene.get("canvas_height") or style.get("page_height") or 1754))
        page_mood = str(scene.get("page_mood") or pg.get("page_mood") or "present")

        cp_resolved = resolve_project_asset(
            pdir,
            pg.get("composed_image_path"),
            [pdir / "pages" / f"page_{pg_num:02d}.png"],
        )
        if cp_resolved is not None and cp_resolved.is_file():
            page_image_url = f"{_file_url_for(pdir, cp_resolved)}?t={int(cp_resolved.stat().st_mtime * 1000)}"
        else:
            page_image_url = f"/api/workbench/projects/{project_id}/pages/{pg_num}/preview?t={int(time.time() * 1000)}"

        pages_out.append(
            {
                "page": pg_num,
                "canvas_width": cw,
                "canvas_height": ch,
                "page_mood": page_mood,
                "page_image_url": page_image_url,
            }
        )

        # Group bubbles by panel_id in reading order
        bubbles_by_panel: dict[str, list[dict[str, Any]]] = {}
        for b in sorted(scene.get("bubbles") or [], key=lambda x: int(x.get("reading_order") or 1)):
            pid = str(b.get("panel_id") or "")
            tr = b.get("translations") if isinstance(b.get("translations"), dict) else {}
            b_text = str(tr.get(target_lang) or b.get("text") or "").strip() if language else str(b.get("text") or "").strip()
            if not b_text:
                continue
            bubbles_by_panel.setdefault(pid, []).append(
                {
                    "id": str(b.get("id") or ""),
                    "kind": str(b.get("kind") or "speech"),
                    "speaker": str(b.get("speaker") or ""),
                    "text": b_text,
                    "sfx_style": str(b.get("sfx_style") or ""),
                }
            )

        ordered_panels = sorted(scene.get("panels") or [], key=lambda p: int(p.get("index_in_page") or 0))
        for p_idx, pnl in enumerate(ordered_panels, start=1):
            pid = str(pnl.get("id") or f"p{pg_num}_{p_idx}")
            role = str(pnl.get("role") or "medium")
            rect = [int(round(float(v))) for v in (pnl.get("rect") or [0, 0, cw, ch])]
            rx, ry, rw, rh = rect
            norm_rect = {
                "x": round(max(0.0, min(1.0, rx / float(cw))), 4),
                "y": round(max(0.0, min(1.0, ry / float(ch))), 4),
                "w": round(max(0.05, min(1.0, rw / float(cw))), 4),
                "h": round(max(0.05, min(1.0, rh / float(ch))), 4),
            }
            panel_image_url = str(pnl.get("image_url") or "")
            pbubbles = bubbles_by_panel.get(pid, [])
            sfx_items = [b for b in pbubbles if b["kind"] == "sfx"]
            spoken_items = [b for b in pbubbles if b["kind"] != "sfx"]
            sfx_joined = " ".join(s["text"] for s in sfx_items).strip()

            if not spoken_items:
                dur = _compute_beat_duration_ms("", sfx_joined, role)
                preset = _choose_pan_preset(role, float(rw), float(rh), "sfx" if sfx_joined else "silent", sfx_joined)
                beats.append(
                    {
                        "beat_index": len(beats),
                        "page": pg_num,
                        "panel_id": pid,
                        "panel_index": p_idx,
                        "role": role,
                        "page_mood": page_mood,
                        "canvas_width": cw,
                        "canvas_height": ch,
                        "rect": rect,
                        "norm_rect": norm_rect,
                        "page_image_url": page_image_url,
                        "panel_image_url": panel_image_url,
                        "pan_preset": preset,
                        "duration_ms": dur,
                        "speaker": "",
                        "kind": "sfx" if sfx_joined else "silent",
                        "caption_text": "",
                        "sfx_text": sfx_joined,
                        "bubbles": pbubbles,
                    }
                )
                total_duration_ms += dur
            else:
                for b_sub_idx, sb in enumerate(spoken_items):
                    sfx_here = sfx_joined if b_sub_idx == 0 else ""
                    dur = _compute_beat_duration_ms(sb["text"], sfx_here, role)
                    preset = _choose_pan_preset(role, float(rw), float(rh), sb["kind"], sfx_here)
                    beats.append(
                        {
                            "beat_index": len(beats),
                            "page": pg_num,
                            "panel_id": pid,
                            "panel_index": p_idx,
                            "role": role,
                            "page_mood": page_mood,
                            "canvas_width": cw,
                            "canvas_height": ch,
                            "rect": rect,
                            "norm_rect": norm_rect,
                            "page_image_url": page_image_url,
                            "panel_image_url": panel_image_url,
                            "pan_preset": preset,
                            "duration_ms": dur,
                            "speaker": sb["speaker"],
                            "kind": sb["kind"],
                            "caption_text": sb["text"],
                            "sfx_text": sfx_here,
                            "bubbles": pbubbles,
                        }
                    )
                    total_duration_ms += dur

    return {
        "ok": True,
        "project_id": project_id,
        "title": str(manifest.get("title") or project_id),
        "language": target_lang,
        "reading_direction": reading_dir,
        "total_pages": len(pages_out),
        "total_beats": len(beats),
        "total_duration_ms": total_duration_ms,
        "pages": pages_out,
        "beats": beats,
    }


def _image_to_inline_jpeg_data_url(im: Image.Image, *, max_width: int = 1000, quality: int = 78) -> str:
    rgb = im.convert("RGB")
    if rgb.width > max_width:
        scale = max_width / float(rgb.width)
        rgb = rgb.resize((max_width, max(1, int(round(rgb.height * scale)))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=max(45, min(95, int(quality))), optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _image_to_inline_png_data_url(im: Image.Image, *, max_width: int = 1000) -> str:
    rgba = im.convert("RGBA")
    if rgba.width > max_width:
        scale = max_width / float(rgba.width)
        rgba = rgba.resize((max_width, max(1, int(round(rgba.height * scale)))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgba.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _build_standalone_animatic_html(
    *,
    title: str,
    timeline_payload: dict[str, Any],
    frames_by_page: dict[str, str],
    default_aspect: str = "16:9",
    living_panels: dict[str, Any] | None = None,
    auto_hero_panels: list[str] | None = None,
    panel_art_frames: dict[str, str] | None = None,
    panel_25d_layers: dict[str, dict[str, str]] | None = None,
    panel_video_clips: dict[str, str] | None = None,
    bubble_overlays: dict[str, str] | None = None,
    bgm_audio_data_url: str = "",
    bgm_preset_name: str = "",
) -> str:
    """Build a 100% self-contained offline HTML5 True 2.5D Living Motion Manga (动态漫画) player (ZERO external URLs)."""
    safe_title = html.escape(title or "MangaFlowStudio Living Manga")
    eff_aspect = "9:16" if str(default_aspect).strip() == "9:16" else "16:9"
    embedded_data = {
        "title": title,
        "language": timeline_payload.get("language", "zh"),
        "default_aspect": eff_aspect,
        "default_view_mode": "living_manga",
        "total_duration_ms": timeline_payload.get("total_duration_ms", 0),
        "pages": timeline_payload.get("pages", []),
        "beats": timeline_payload.get("beats", []),
        "frames": frames_by_page,
        "living_panels": living_panels or {},
        "auto_hero_panels": auto_hero_panels or [],
        "panel_art_frames": panel_art_frames or {},
        "panel_25d_layers": panel_25d_layers or {},
        "panel_video_clips": panel_video_clips or {},
        "bubble_overlays": bubble_overlays or {},
        "bgm_audio": bgm_audio_data_url or "",
        "bgm_name": bgm_preset_name or "",
    }
    json_blob = json.dumps(embedded_data, ensure_ascii=False).replace("</", "<\\/")

    return f"""<!doctype html>
<html lang="{html.escape(str(timeline_payload.get('language') or 'zh'))}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{safe_title} — MangaFlowStudio 动态漫画</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif;
    background: #090b10;
    color: #f1f5f9;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 16px;
    user-select: none;
  }}
  .shell {{
    width: 100%;
    max-width: 1080px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}
  .header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 10px 14px;
    border-radius: 12px;
    background: #121622;
    border: 1px solid #262e42;
    flex-wrap: wrap;
  }}
  .title-wrap {{ display: flex; align-items: center; gap: 10px; min-width: 0; }}
  .badge {{
    font-size: 11px; font-weight: 700; padding: 3px 9px; border-radius: 999px;
    background: #f59e0b; color: #111827; white-space: nowrap;
  }}
  h1 {{ font-size: 15px; font-weight: 700; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .header-right {{ display: flex; align-items: center; gap: 10px; }}
  .meta {{ font-size: 12px; color: #94a3b8; white-space: nowrap; }}
  .stage-wrap {{
    width: 100%;
    display: flex;
    justify-content: center;
    align-items: center;
  }}
  .stage {{
    position: relative;
    overflow: hidden;
    border-radius: 16px;
    background: #05070c;
    border: 1px solid #2a3349;
    box-shadow: 0 24px 60px rgba(0, 0, 0, 0.65);
    transition: width 0.3s ease, height 0.3s ease;
  }}
  .stage.aspect-16-9 {{ width: 100%; max-width: 960px; aspect-ratio: 16 / 9; }}
  .stage.aspect-9-16 {{ width: min(100%, 420px); aspect-ratio: 9 / 16; }}
  .living-page-wrap {{
    position: absolute;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 10px 10px 76px 10px;
  }}
  .living-page-box {{
    position: relative;
    height: 100%;
    max-width: 100%;
    aspect-ratio: 1240 / 1754;
    box-shadow: 0 12px 36px rgba(0,0,0,0.65);
    overflow: hidden;
    border-radius: 6px;
    background: #ffffff;
  }}
  .living-page-box > img.page-base,
  .living-page-box > img.page-bubbles {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: fill;
    pointer-events: none;
  }}
  .living-page-box > img.page-bubbles {{ z-index: 10; }}
  .living-slot {{
    position: absolute;
    overflow: hidden;
    z-index: 3;
    pointer-events: none;
  }}
  .living-slot.frame-break {{
    overflow: visible;
    z-index: 8;
  }}
  .living-slot .lp-clip {{
    position: absolute;
    inset: 0;
    overflow: hidden;
  }}
  .living-slot img.lp-bg,
  .living-slot img.lp-art,
  .living-slot video.lp-video {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
    transform-origin: center center;
  }}
  .living-slot img.lp-bg {{
    z-index: 0;
    transform: scale(1.06);
    transition: transform 2.8s cubic-bezier(0.22, 1, 0.36, 1);
  }}
  .living-slot.entered img.lp-bg.dolly-active {{
    transform: scale(1.088) translate3d(-1.3%, 0.4%, 0);
  }}
  .living-slot canvas.lp-fx-canvas {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    z-index: 1;
    pointer-events: none;
  }}
  .living-slot img.lp-fg {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
    z-index: 2;
    transform-origin: center center;
    transform: scale(1.0);
    transition: transform 2.8s cubic-bezier(0.22, 1, 0.36, 1), filter 0.6s ease;
  }}
  .living-slot.entered img.lp-fg.dolly-active {{
    transform: scale(1.058) translate3d(1.7%, -0.8%, 0);
  }}
  .living-slot.frame-break img.lp-fg {{
    z-index: 9;
    filter: drop-shadow(4px 9px 14px rgba(0, 0, 0, 0.44));
  }}
  .living-slot.frame-break.entered img.lp-fg {{
    transform: scale(1.085) translate3d(1.0%, -4.5%, 0);
  }}
  .living-slot img.lp-glow {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
    z-index: 3;
    mix-blend-mode: screen;
    opacity: 0.25;
    animation: lpGlowPulse 3.2s ease-in-out infinite;
    pointer-events: none;
  }}
  @keyframes lpGlowPulse {{
    0%, 100% {{ opacity: 0.16; }}
    50% {{ opacity: 0.62; }}
  }}
  @keyframes impactOnce {{
    0% {{ transform: translate3d(0, 0, 0); }}
    22% {{ transform: translate3d(-5px, 2.5px, 0); }}
    52% {{ transform: translate3d(3px, -1.5px, 0); }}
    78% {{ transform: translate3d(-1px, 0.5px, 0); }}
    100% {{ transform: translate3d(0, 0, 0); }}
  }}
  .living-slot.impact-once {{
    animation: impactOnce 0.16s cubic-bezier(0.22, 1, 0.36, 1) 1 forwards;
  }}
  .living-tag {{
    position: absolute;
    top: 4px; right: 4px;
    z-index: 11;
    font-size: 9px; font-weight: 700;
    padding: 1px 6px; border-radius: 999px;
    background: rgba(15, 23, 42, 0.72);
    color: #fbbf24;
    border: 1px solid rgba(251, 191, 36, 0.45);
  }}
  .active-beat-rim {{
    position: absolute;
    z-index: 7;
    pointer-events: none;
    border: 3px solid rgba(245, 158, 11, 0.88);
    box-shadow: 0 0 18px rgba(245, 158, 11, 0.40);
    border-radius: 3px;
    transition: left 0.25s ease, top 0.25s ease, width 0.25s ease, height 0.25s ease;
  }}
  .camera-layer {{
    position: absolute;
    left: 0; top: 0;
    transform-origin: 0 0;
    will-change: transform;
  }}
  .camera-layer img {{
    display: block;
    width: 100%;
    height: 100%;
    pointer-events: none;
  }}
  .vignette {{
    position: absolute;
    inset: 0;
    pointer-events: none;
    background: radial-gradient(circle at center, rgba(0,0,0,0) 62%, rgba(0,0,0,0.42) 100%);
    z-index: 9;
  }}
  .sfx-banner {{
    position: absolute;
    top: 18px;
    right: 20px;
    z-index: 12;
    padding: 6px 14px;
    border-radius: 10px;
    font-size: 22px;
    font-weight: 900;
    letter-spacing: 0.04em;
    color: #fef08a;
    background: rgba(185, 28, 28, 0.92);
    border: 2px solid #ffffff;
    box-shadow: 0 8px 24px rgba(0,0,0,0.55);
    transform: rotate(-4deg);
    display: none;
  }}
  .sfx-banner.show {{ display: block; animation: sfxPop 0.35s ease-out; }}
  @keyframes sfxPop {{
    0% {{ transform: scale(0.6) rotate(-10deg); opacity: 0; }}
    70% {{ transform: scale(1.1) rotate(-3deg); opacity: 1; }}
    100% {{ transform: scale(1) rotate(-4deg); opacity: 1; }}
  }}
  @keyframes impactShake {{
    0% {{ transform: translate3d(0, 0, 0); }}
    25% {{ transform: translate3d(-4px, 2px, 0); }}
    55% {{ transform: translate3d(2.5px, -1px, 0); }}
    100% {{ transform: translate3d(0, 0, 0); }}
  }}
  .stage.shake {{ animation: impactShake 0.16s cubic-bezier(0.22, 1, 0.36, 1) 1; }}
  .caption-bar {{
    position: absolute;
    left: 14px; right: 14px; bottom: 10px;
    z-index: 12;
    padding: 9px 14px;
    border-radius: 12px;
    background: rgba(10, 13, 22, 0.9);
    border: 1px solid rgba(148, 163, 184, 0.28);
    backdrop-filter: blur(8px);
    display: flex;
    flex-direction: column;
    gap: 4px;
    min-height: 52px;
  }}
  .caption-top {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; }}
  .speaker-pill {{
    font-size: 11px; font-weight: 700; padding: 2px 9px; border-radius: 999px;
    background: #6366f1; color: #ffffff;
  }}
  .speaker-pill.narration {{ background: #475569; }}
  .speaker-pill.silent {{ background: #334155; color: #cbd5e1; }}
  .page-tag {{ font-size: 11px; color: #94a3b8; }}
  .caption-text {{ font-size: 15px; line-height: 1.44; color: #f8fafc; font-weight: 500; }}
  .controls {{
    display: flex;
    flex-direction: column;
    gap: 10px;
    padding: 12px 14px;
    border-radius: 12px;
    background: #121622;
    border: 1px solid #262e42;
  }}
  .scrubber {{
    width: 100%;
    height: 8px;
    border-radius: 999px;
    background: #1e293b;
    cursor: pointer;
    overflow: hidden;
    position: relative;
  }}
  .scrubber-fill {{
    height: 100%;
    width: 0%;
    background: linear-gradient(90deg, #f59e0b, #6366f1);
    transition: width 0.25s ease;
  }}
  .btn-row {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }}
  .btn-group {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  button {{
    border: 1px solid #334155;
    background: #1e293b;
    color: #f8fafc;
    font-size: 13px;
    font-weight: 600;
    padding: 7px 13px;
    border-radius: 8px;
    cursor: pointer;
  }}
  button:hover {{ background: #334155; }}
  button.primary {{ background: #6366f1; border-color: #818cf8; color: #ffffff; }}
  button.primary:hover {{ background: #4f46e5; }}
  button.active {{ background: #f59e0b; border-color: #fbbf24; color: #111827; }}
</style>
</head>
<body>
<div class="shell">
  <div class="header">
    <div class="title-wrap">
      <span class="badge" id="modeBadge">✨ 动态漫画</span>
      <h1>{safe_title}</h1>
    </div>
    <div class="header-right">
      <button id="viewModeBtn" data-testid="animatic-view-mode-toggle" class="active">✨ 动态漫画页</button>
      <div class="meta" data-testid="animatic-beat-counter" id="beatCounter">1 / 1</div>
    </div>
  </div>
  <div class="stage-wrap">
    <div class="stage aspect-{'9-16' if eff_aspect == '9:16' else '16-9'}" data-testid="animatic-stage" id="stage">
      <div class="living-page-wrap" id="livingPageWrap">
        <div class="living-page-box" id="livingPageBox">
          <img class="page-base" id="livingPageImg" alt="Living Manga Page">
          <div id="livingSlotsRoot"></div>
          <img class="page-bubbles" id="livingBubblesImg" alt="" style="display:none;">
          <div class="active-beat-rim" id="activeBeatRim"></div>
        </div>
      </div>
      <div class="camera-layer" id="cameraLayer" style="display:none;">
        <img id="pageImg" alt="Manga Frame">
      </div>
      <div class="vignette"></div>
      <div class="sfx-banner" id="sfxBanner"></div>
      <div class="caption-bar" data-testid="animatic-caption" id="captionBar">
        <div class="caption-top">
          <span class="speaker-pill" id="speakerPill">旁白</span>
          <span class="page-tag" id="pageTag">第 1 页</span>
        </div>
        <div class="caption-text" id="captionText"></div>
      </div>
    </div>
  </div>
  <div class="controls">
    <div class="scrubber" id="scrubber"><div class="scrubber-fill" id="scrubberFill"></div></div>
    <div class="btn-row">
      <div class="btn-group">
        <button id="prevBtn" data-testid="animatic-prev-btn">◀ 上一镜</button>
        <button id="playBtn" data-testid="animatic-play-btn" class="primary">▶ 播放</button>
        <button id="nextBtn" data-testid="animatic-next-btn">下一镜 ▶</button>
      </div>
      <div class="btn-group">
        <button id="speedBtn" data-testid="animatic-speed-btn">1.0x</button>
        <button id="aspectBtn" data-testid="animatic-aspect-toggle">{'9:16 竖屏' if eff_aspect == '9:16' else '16:9 横屏'}</button>
        <button id="ttsBtn" data-testid="animatic-tts-btn">语音朗读: 关</button>
        {'<button id="bgmBtn" data-testid="animatic-bgm-btn">🎵 BGM: 关</button>' if bgm_audio_data_url else ''}
      </div>
    </div>
  </div>
</div>
{'<audio id="bgmAudio" loop preload="auto" style="display:none;"></audio>' if bgm_audio_data_url else ''}
<script id="animatic-data" type="application/json">{json_blob}</script>
<script>
(function() {{
  const DATA = JSON.parse(document.getElementById('animatic-data').textContent || '{{}}');
  const beats = Array.isArray(DATA.beats) ? DATA.beats : [];
  const frames = DATA.frames || {{}};
  const livingMap = DATA.living_panels || {{}};
  const autoHeroes = new Set(DATA.auto_hero_panels || []);
  const panelArts = DATA.panel_art_frames || {{}};
  const panelLayers25d = DATA.panel_25d_layers || {{}};
  const panelVideos = DATA.panel_video_clips || {{}};
  const bubbleOverlays = DATA.bubble_overlays || {{}};

  const stage = document.getElementById('stage');
  const livingPageWrap = document.getElementById('livingPageWrap');
  const livingPageBox = document.getElementById('livingPageBox');
  const livingPageImg = document.getElementById('livingPageImg');
  const livingBubblesImg = document.getElementById('livingBubblesImg');
  const livingSlotsRoot = document.getElementById('livingSlotsRoot');
  const activeBeatRim = document.getElementById('activeBeatRim');
  const cam = document.getElementById('cameraLayer');
  const img = document.getElementById('pageImg');
  const sfxBanner = document.getElementById('sfxBanner');
  const speakerPill = document.getElementById('speakerPill');
  const pageTag = document.getElementById('pageTag');
  const captionText = document.getElementById('captionText');
  const beatCounter = document.getElementById('beatCounter');
  const scrubber = document.getElementById('scrubber');
  const scrubberFill = document.getElementById('scrubberFill');
  const playBtn = document.getElementById('playBtn');
  const prevBtn = document.getElementById('prevBtn');
  const nextBtn = document.getElementById('nextBtn');
  const speedBtn = document.getElementById('speedBtn');
  const aspectBtn = document.getElementById('aspectBtn');
  const ttsBtn = document.getElementById('ttsBtn');
  const bgmBtn = document.getElementById('bgmBtn');
  const bgmAudio = document.getElementById('bgmAudio');
  const viewModeBtn = document.getElementById('viewModeBtn');
  const modeBadge = document.getElementById('modeBadge');

  let idx = 0;
  let playing = false;
  let timer = null;
  let speedIdx = 1;
  const speeds = [0.75, 1.0, 1.5];
  let aspect = DATA.default_aspect === '9:16' ? '9:16' : '16:9';
  let viewMode = DATA.default_view_mode === 'panel_cinematic' ? 'panel_cinematic' : 'living_manga';
  let ttsEnabled = false;
  let bgmEnabled = false;
  if (bgmAudio && DATA.bgm_audio) {{
    bgmAudio.src = DATA.bgm_audio;
    bgmAudio.volume = 0.28;
  }}
  let mountedLivingPage = -1;
  let fxRaf = 0;
  let activeFxCanvases = [];

  function stopFxLoop() {{
    if (fxRaf) cancelAnimationFrame(fxRaf);
    fxRaf = 0;
    activeFxCanvases = [];
  }}

  function startFxLoop() {{
    if (!activeFxCanvases.length) return;
    function tick(now) {{
      const t = now * 0.001;
      for (let k = 0; k < activeFxCanvases.length; k++) {{
        const item = activeFxCanvases[k];
        const ctx = item.ctx;
        const w = item.canvas.width, h = item.canvas.height;
        ctx.clearRect(0, 0, w, h);
        const atm = item.atmosphere || 'sunset';
        const inten = item.intensity || 0.65;
        if (atm === 'rain') {{
          ctx.strokeStyle = 'rgba(205, 232, 255, ' + (0.42 + 0.34 * inten).toFixed(2) + ')';
          ctx.lineWidth = 1.3;
          for (let i = 0; i < 32; i++) {{
            const x = ((i * 53 - t * 42) % (w + 30) + w + 30) % (w + 30) - 15;
            const y = ((i * 71 + t * 220) % (h + 40)) - 20;
            ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x - 5, y + 22); ctx.stroke();
          }}
        }} else if (atm === 'embers' || atm === 'sunset') {{
          const isEmber = atm === 'embers';
          for (let i = 0; i < 24; i++) {{
            const x = ((i * 47 + Math.sin(t * 0.9 + i) * 14) % w + w) % w;
            const y = (((i * 61 - t * 28) % h) + h) % h;
            const r = 1.8 + (i % 3) * 1.1;
            ctx.fillStyle = isEmber ? 'rgba(251,146,60,0.68)' : 'rgba(254,243,199,0.66)';
            ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
          }}
        }} else {{
          const isAsh = atm === 'ash';
          for (let i = 0; i < 22; i++) {{
            const x = ((i * 47 + t * 14 + Math.sin(t + i) * 14) % w + w) % w;
            const y = ((i * 61 + t * 32) % h + h) % h;
            const r = 2.0 + (i % 3) * 0.8;
            ctx.fillStyle = isAsh ? 'rgba(203,213,225,0.62)' : 'rgba(255,204,224,0.72)';
            ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
          }}
        }}
      }}
      fxRaf = requestAnimationFrame(tick);
    }}
    fxRaf = requestAnimationFrame(tick);
  }}

  function mountLivingPage(pgNum, cw, ch) {{
    if (mountedLivingPage === pgNum) return;
    mountedLivingPage = pgNum;
    stopFxLoop();
    livingPageBox.style.aspectRatio = (cw || 1240) + ' / ' + (ch || 1754);
    livingPageImg.src = frames[String(pgNum)] || '';
    const bubUrl = bubbleOverlays[String(pgNum)] || '';
    if (bubUrl) {{
      livingBubblesImg.src = bubUrl;
      livingBubblesImg.style.display = 'block';
    }} else {{
      livingBubblesImg.style.display = 'none';
    }}
    livingSlotsRoot.innerHTML = '';

    const pageEntries = Object.values(livingMap).filter(function(p) {{ return Number(p.page) === Number(pgNum); }});
    const hasManual = pageEntries.some(function(p) {{ return p.mode === 'living_fx' || p.mode === 'gflow_video'; }});
    for (let i = 0; i < pageEntries.length; i++) {{
      const p = pageEntries[i];
      let effMode = p.mode || 'static';
      if (effMode === 'static' && !hasManual && autoHeroes.has(p.panel_id)) effMode = 'living_fx';
      if (effMode === 'static') continue;

      const bn = p.bbox_norm || [0, 0, 1, 1];
      const polyNorm = Array.isArray(p.polygon_norm) && p.polygon_norm.length >= 3 ? p.polygon_norm : null;
      let localClipPath = '';
      if (polyNorm && bn[2] > 0.001 && bn[3] > 0.001) {{
        const ptsCss = polyNorm.map(function(pt) {{
          const lx = Math.max(0, Math.min(100, ((Number(pt[0]) - bn[0]) / bn[2]) * 100));
          const ly = Math.max(0, Math.min(100, ((Number(pt[1]) - bn[1]) / bn[3]) * 100));
          return lx.toFixed(2) + '% ' + ly.toFixed(2) + '%';
        }}).join(', ');
        localClipPath = 'polygon(' + ptsCss + ')';
      }}
      const arch = p.archetype || p.preset || 'parallax_dolly';
      const isFrameBreak = arch === 'frame_break_pop';
      const slot = document.createElement('div');
      slot.className = 'living-slot' + (isFrameBreak ? ' frame-break' : '') + (arch === 'kinetic_impact' ? ' impact-once' : '');
      slot.style.left = (bn[0] * 100).toFixed(2) + '%';
      slot.style.top = (bn[1] * 100).toFixed(2) + '%';
      slot.style.width = (bn[2] * 100).toFixed(2) + '%';
      slot.style.height = (bn[3] * 100).toFixed(2) + '%';
      if (localClipPath && !isFrameBreak) {{
        slot.style.clipPath = localClipPath;
      }}

      const vidSrc = panelVideos[p.panel_id];
      const l25 = panelLayers25d[p.panel_id] || null;
      if (effMode === 'gflow_video' && vidSrc) {{
        const v = document.createElement('video');
        v.className = 'lp-video';
        v.src = vidSrc;
        v.autoplay = true;
        v.loop = p.loop !== false;
        v.muted = true;
        v.playsInline = true;
        slot.appendChild(v);
      }} else if (l25 && l25.bg) {{
        const clipWrap = document.createElement('div');
        clipWrap.className = 'lp-clip';
        if (localClipPath) {{
          clipWrap.style.clipPath = localClipPath;
        }}
        const bgEl = document.createElement('img');
        bgEl.className = 'lp-bg' + (arch !== 'energy_pulse_mask' ? ' dolly-active' : '');
        bgEl.src = arch === 'energy_pulse_mask' && panelArts[p.panel_id] ? panelArts[p.panel_id] : l25.bg;
        clipWrap.appendChild(bgEl);
        if (arch === 'atmosphere_depth') {{
          const cv = document.createElement('canvas');
          cv.className = 'lp-fx-canvas';
          cv.width = 240; cv.height = 240;
          clipWrap.appendChild(cv);
          const ctx = cv.getContext('2d');
          if (ctx) activeFxCanvases.push({{ canvas: cv, ctx: ctx, atmosphere: p.atmosphere || 'sunset', intensity: p.intensity || 0.65 }});
        }}
        slot.appendChild(clipWrap);
        if (l25.fg && arch !== 'energy_pulse_mask') {{
          const fgEl = document.createElement('img');
          fgEl.className = 'lp-fg' + (arch !== 'atmosphere_depth' ? ' dolly-active' : '');
          fgEl.src = l25.fg;
          (isFrameBreak ? slot : clipWrap).appendChild(fgEl);
        }}
        if (l25.glow && arch === 'energy_pulse_mask') {{
          const glEl = document.createElement('img');
          glEl.className = 'lp-glow';
          glEl.src = l25.glow;
          clipWrap.appendChild(glEl);
        }}
        requestAnimationFrame(function() {{ slot.classList.add('entered'); }});
      }} else {{
        const artSrc = panelArts[p.panel_id];
        if (artSrc) {{
          const a = document.createElement('img');
          a.className = 'lp-bg' + (arch !== 'energy_pulse_mask' ? ' dolly-active' : '');
          a.src = artSrc;
          slot.appendChild(a);
          requestAnimationFrame(function() {{ slot.classList.add('entered'); }});
        }}
      }}
      const tag = document.createElement('span');
      tag.className = 'living-tag';
      tag.textContent = effMode === 'gflow_video' ? '☁ AI活画格' : (isFrameBreak ? '✦ 破格' : '✦ 2.5D');
      slot.appendChild(tag);
      livingSlotsRoot.appendChild(slot);
    }}
    startFxLoop();
  }}

  function speakText(text) {{
    if (!ttsEnabled || !text || typeof window.speechSynthesis === 'undefined') return;
    try {{
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      const langMap = {{ zh: 'zh-CN', en: 'en-US', ja: 'ja-JP', ko: 'ko-KR' }};
      u.lang = langMap[DATA.language] || 'zh-CN';
      u.rate = speeds[speedIdx];
      window.speechSynthesis.speak(u);
    }} catch (_e) {{}}
  }}

  function computeCamera(beat, isEnd) {{
    const sw = stage.clientWidth || 800;
    const sh = stage.clientHeight || 450;
    const cw = beat.canvas_width || 1240;
    const ch = beat.canvas_height || 1754;
    const nr = beat.norm_rect || {{ x: 0, y: 0, w: 1, h: 1 }};
    const px = nr.x * cw, py = nr.y * ch, pw = Math.max(40, nr.w * cw), ph = Math.max(40, nr.h * ch);

    const padFactor = 0.90;
    let baseScale = Math.min((sw * padFactor) / pw, (sh * padFactor) / ph);
    if (!Number.isFinite(baseScale) || baseScale <= 0) baseScale = 1;

    let zoomMul = 1.0, dx = 0, dy = 0;
    const p = beat.pan_preset || 'slow_drift';
    if (p === 'zoom_in') {{ zoomMul = isEnd ? 1.09 : 1.0; }}
    else if (p === 'pan_lr') {{ zoomMul = 1.06; dx = isEnd ? -pw * 0.035 : pw * 0.035; }}
    else if (p === 'impact_shake') {{ zoomMul = isEnd ? 1.07 : 1.02; }}
    else {{ zoomMul = isEnd ? 1.04 : 1.0; dy = isEnd ? -ph * 0.015 : ph * 0.015; }}

    const sc = baseScale * zoomMul;
    const cx = px + pw * 0.5 + dx;
    const cy = py + ph * 0.5 + dy;
    const tx = sw * 0.5 - cx * sc;
    const ty = (sh * 0.46) - cy * sc;
    cam.style.width = cw + 'px';
    cam.style.height = ch + 'px';
    return 'translate(' + tx.toFixed(1) + 'px, ' + ty.toFixed(1) + 'px) scale(' + sc.toFixed(4) + ')';
  }}

  function renderBeat(newIdx) {{
    if (!beats.length) {{
      beatCounter.textContent = '0 / 0';
      captionText.textContent = '暂无分镜内容';
      return;
    }}
    idx = (newIdx + beats.length) % beats.length;
    const beat = beats[idx];
    const durMs = Math.max(1200, Math.round((beat.duration_ms || 3000) / speeds[speedIdx]));

    if (viewMode === 'living_manga') {{
      livingPageWrap.style.display = 'flex';
      cam.style.display = 'none';
      mountLivingPage(beat.page, beat.canvas_width, beat.canvas_height);
      const nr = beat.norm_rect || {{ x: 0, y: 0, w: 1, h: 1 }};
      activeBeatRim.style.left = (nr.x * 100).toFixed(2) + '%';
      activeBeatRim.style.top = (nr.y * 100).toFixed(2) + '%';
      activeBeatRim.style.width = (nr.w * 100).toFixed(2) + '%';
      activeBeatRim.style.height = (nr.h * 100).toFixed(2) + '%';
    }} else {{
      livingPageWrap.style.display = 'none';
      cam.style.display = 'block';
      const frameSrc = frames[String(beat.page)] || '';
      if (frameSrc && img.src !== frameSrc) img.src = frameSrc;
      cam.style.transition = 'none';
      cam.style.transform = computeCamera(beat, false);
      void cam.offsetWidth;
      cam.style.transition = 'transform ' + durMs + 'ms ease-out';
      cam.style.transform = computeCamera(beat, true);
    }}

    stage.classList.remove('shake');
    if (beat.pan_preset === 'impact_shake') {{
      void stage.offsetWidth;
      stage.classList.add('shake');
    }}

    if (beat.sfx_text) {{
      sfxBanner.textContent = beat.sfx_text;
      sfxBanner.classList.remove('show');
      void sfxBanner.offsetWidth;
      sfxBanner.classList.add('show');
    }} else {{
      sfxBanner.classList.remove('show');
    }}

    speakerPill.className = 'speaker-pill';
    if (beat.speaker) {{ speakerPill.textContent = beat.speaker; }}
    else if (beat.kind === 'narration') {{ speakerPill.textContent = '旁白'; speakerPill.classList.add('narration'); }}
    else if (beat.kind === 'thought') {{ speakerPill.textContent = '内心独白'; speakerPill.classList.add('narration'); }}
    else if (beat.kind === 'silent') {{ speakerPill.textContent = '空镜 / 氛围'; speakerPill.classList.add('silent'); }}
    else {{ speakerPill.textContent = '对白'; }}
    pageTag.textContent = 'P' + beat.page + ' · ' + (beat.panel_id || '');
    captionText.textContent = beat.caption_text || (beat.sfx_text ? ('[' + beat.sfx_text + ']') : '（静默呼吸镜）');
    beatCounter.textContent = (idx + 1) + ' / ' + beats.length;
    scrubberFill.style.width = (((idx + 1) / beats.length) * 100).toFixed(1) + '%';

    speakText(beat.caption_text);

    clearTimeout(timer);
    if (playing) {{
      timer = setTimeout(function() {{
        if (idx + 1 < beats.length) renderBeat(idx + 1);
        else setPlaying(false);
      }}, durMs);
    }}
  }}

  function setPlaying(next) {{
    playing = !!next;
    playBtn.textContent = playing ? '⏸ 暂停' : '▶ 播放';
    clearTimeout(timer);
    if (playing) renderBeat(idx);
    else if (typeof window.speechSynthesis !== 'undefined') {{
      try {{ window.speechSynthesis.cancel(); }} catch (_e) {{}}
    }}
  }}

  viewModeBtn.addEventListener('click', function() {{
    viewMode = viewMode === 'living_manga' ? 'panel_cinematic' : 'living_manga';
    viewModeBtn.textContent = viewMode === 'living_manga' ? '✨ 动态漫画页' : '📖 逐格演播';
    modeBadge.textContent = viewMode === 'living_manga' ? '✨ 动态漫画' : '📖 逐格演播';
    viewModeBtn.classList.toggle('active', viewMode === 'living_manga');
    mountedLivingPage = -1;
    renderBeat(idx);
  }});
  playBtn.addEventListener('click', function() {{ setPlaying(!playing); }});
  prevBtn.addEventListener('click', function() {{ renderBeat(idx - 1); }});
  nextBtn.addEventListener('click', function() {{ renderBeat(idx + 1); }});
  speedBtn.addEventListener('click', function() {{
    speedIdx = (speedIdx + 1) % speeds.length;
    speedBtn.textContent = speeds[speedIdx].toFixed(2).replace(/0$/, '') + 'x';
    renderBeat(idx);
  }});
  aspectBtn.addEventListener('click', function() {{
    aspect = aspect === '16:9' ? '9:16' : '16:9';
    stage.classList.toggle('aspect-16-9', aspect === '16:9');
    stage.classList.toggle('aspect-9-16', aspect === '9:16');
    aspectBtn.textContent = aspect === '9:16' ? '9:16 竖屏' : '16:9 横屏';
    setTimeout(function() {{ renderBeat(idx); }}, 60);
  }});
  ttsBtn.addEventListener('click', function() {{
    ttsEnabled = !ttsEnabled;
    ttsBtn.textContent = ttsEnabled ? '语音朗读: 开' : '语音朗读: 关';
    ttsBtn.classList.toggle('active', ttsEnabled);
    if (ttsEnabled && beats[idx]) speakText(beats[idx].caption_text);
  }});
  if (bgmBtn && bgmAudio) {{
    bgmBtn.addEventListener('click', function() {{
      bgmEnabled = !bgmEnabled;
      bgmBtn.textContent = bgmEnabled ? ('🎵 ' + (DATA.bgm_name || 'BGM') + ': 开') : '🎵 BGM: 关';
      bgmBtn.classList.toggle('active', bgmEnabled);
      try {{
        if (bgmEnabled) bgmAudio.play();
        else bgmAudio.pause();
      }} catch (_e) {{}}
    }});
  }}
  scrubber.addEventListener('click', function(ev) {{
    if (!beats.length) return;
    const rect = scrubber.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(1, rect.width)));
    renderBeat(Math.min(beats.length - 1, Math.floor(frac * beats.length)));
  }});
  window.addEventListener('keydown', function(ev) {{
    if (ev.code === 'Space') {{ ev.preventDefault(); setPlaying(!playing); }}
    else if (ev.key === 'ArrowRight') {{ ev.preventDefault(); renderBeat(idx + 1); }}
    else if (ev.key === 'ArrowLeft') {{ ev.preventDefault(); renderBeat(idx - 1); }}
  }});
  window.addEventListener('resize', function() {{ renderBeat(idx); }});

  renderBeat(0);
}})();
</script>
</body>
</html>
"""


def export_project_animatic_html(
    projects_dir: Path,
    project_id: str,
    out_html: Path,
    *,
    language: str | None = None,
    aspect: str = "16:9",
    bgm_preset: str | None = None,
    page_image_overrides: dict[int, Path] | None = None,
    max_frame_width: int = 1000,
    jpeg_quality: int = 78,
) -> dict[str, Any]:
    """Export a 100% self-contained single-file offline HTML5 Living Motion Manga (动态漫画) player."""
    from .animatic_video import get_animatic_living_panels
    from .lettering_export import render_scene_bubbles_overlay_rgba

    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest = _read_json(pdir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    timeline = build_animatic_timeline(projects_dir, project_id, language=language)
    living_info = get_animatic_living_panels(projects_dir, project_id)
    living_panels = living_info.get("panels") or {}
    auto_hero_panels = list(living_info.get("auto_hero_panels") or [])
    auto_hero_set = set(auto_hero_panels)
    style = manifest.get("style") or {}
    pg_map = {int(pg.get("page") or 0): pg for pg in (manifest.get("pages") or [])}
    overrides = page_image_overrides or {}

    frames_by_page: dict[str, str] = {}
    bubble_overlays: dict[str, str] = {}
    panel_art_frames: dict[str, str] = {}
    panel_25d_layers: dict[str, dict[str, str]] = {}
    panel_video_clips: dict[str, str] = {}

    # Batch-resolve cached 2.5D layers ONCE for all sparse hero panels across the book (0 GPU VRAM!)
    all_hero_pids: list[str] = []
    for pg_info in timeline.get("pages") or []:
        pg_n = int(pg_info["page"])
        pg_lps_pre = [lp for lp in living_panels.values() if int(lp.get("page") or 0) == pg_n]
        has_man_pre = any(lp.get("mode") in ("living_fx", "gflow_video") for lp in pg_lps_pre)
        for lp in pg_lps_pre:
            if lp.get("mode") == "living_fx" or (not has_man_pre and lp.get("panel_id") in auto_hero_set and lp.get("mode") != "gflow_video"):
                all_hero_pids.append(str(lp.get("panel_id") or ""))
    cached_25d_map: dict[str, dict[str, Any]] = {}
    if all_hero_pids:
        try:
            from .living_layers import ensure_panels_25d_layers_batch

            cached_25d_map = ensure_panels_25d_layers_batch(projects_dir, project_id, all_hero_pids)
        except Exception:
            cached_25d_map = {}

    for pg_info in timeline.get("pages") or []:
        pg_num = int(pg_info["page"])
        pg_dict = pg_map.get(pg_num) or {"page": pg_num, "panels": []}
        scene = load_page_scene(projects_dir, project_id, pg_num, refresh_panels=True)
        if language:
            scene = build_localized_scene_view(scene, timeline["language"], style)

        img_path = overrides.get(pg_num)
        if img_path is None or not img_path.is_file():
            img_path = resolve_project_asset(
                pdir,
                pg_dict.get("composed_image_path"),
                [pdir / "pages" / f"page_{pg_num:02d}.png"],
            )
        if img_path is not None and img_path.is_file():
            with Image.open(img_path) as im:
                frames_by_page[str(pg_num)] = _image_to_inline_jpeg_data_url(
                    im, max_width=max_frame_width, quality=jpeg_quality
                )
        else:
            rendered = render_scene_page_image(pdir, pg_dict, scene, style, resolve_project_asset)
            frames_by_page[str(pg_num)] = _image_to_inline_jpeg_data_url(
                rendered, max_width=max_frame_width, quality=jpeg_quality
            )

        # Inline sharp speech-bubble overlay + 2.5D BG/FG/Glow layers or cloud video for Living Panels!
        pg_lps = [lp for lp in living_panels.values() if int(lp.get("page") or 0) == pg_num]
        has_manual = any(lp.get("mode") in ("living_fx", "gflow_video") for lp in pg_lps)
        active_pg_lps = [
            lp
            for lp in pg_lps
            if lp.get("mode") in ("living_fx", "gflow_video") or (not has_manual and lp.get("panel_id") in auto_hero_set)
        ]
        if active_pg_lps:
            has_frame_break = any(str(lp.get("archetype") or lp.get("preset") or "") == "frame_break_pop" for lp in active_pg_lps)
            bub_ov = render_scene_bubbles_overlay_rgba(pg_dict, scene, style, include_borders=not has_frame_break)
            bubble_overlays[str(pg_num)] = _image_to_inline_png_data_url(bub_ov, max_width=min(900, max_frame_width))
            for lp in active_pg_lps:
                pid = str(lp.get("panel_id") or "")
                clip_p = Path(str(lp.get("clip_path") or "")) if lp.get("clip_path") else None
                if lp.get("mode") == "gflow_video" and clip_p is not None and clip_p.is_file() and clip_p.stat().st_size <= 6 * 1024 * 1024:
                    b64_mp4 = base64.b64encode(clip_p.read_bytes()).decode("ascii")
                    panel_video_clips[pid] = f"data:video/mp4;base64,{b64_mp4}"
                else:
                    art_p = resolve_project_asset(pdir, None, [pdir / "panels" / f"{pid}.png"])
                    if art_p is not None and art_p.is_file():
                        with Image.open(art_p) as aim:
                            panel_art_frames[pid] = _image_to_inline_jpeg_data_url(aim, max_width=640, quality=76)
                    linfo = cached_25d_map.get(pid)
                    if linfo:
                        l_entry: dict[str, str] = {}
                        bp, fp, gp = Path(linfo["bg_path"]), Path(linfo["fg_path"]), Path(linfo["glow_mask_path"])
                        if bp.is_file():
                            with Image.open(bp) as bim:
                                l_entry["bg"] = _image_to_inline_jpeg_data_url(bim, max_width=640, quality=76)
                        if fp.is_file():
                            with Image.open(fp) as fim:
                                l_entry["fg"] = _image_to_inline_png_data_url(fim, max_width=560)
                        if gp.is_file():
                            with Image.open(gp) as gim:
                                if gim.mode in ("L", "1") and art_p is not None and art_p.is_file():
                                    import numpy as _np

                                    with Image.open(art_p) as aim_g:
                                        a_rgb = _np.asarray(aim_g.convert("RGB").resize((520, max(1, int(aim_g.height * 520 / max(1, aim_g.width)))), Image.Resampling.BILINEAR), dtype=_np.float32)
                                        m_l = _np.asarray(gim.convert("L").resize((a_rgb.shape[1], a_rgb.shape[0]), Image.Resampling.BILINEAR), dtype=_np.float32) / 255.0
                                        gl_rgb = Image.fromarray(_np.clip((a_rgb * 1.18 + 14.0) * m_l[..., None], 0, 255).astype(_np.uint8), mode="RGB")
                                    l_entry["glow"] = _image_to_inline_jpeg_data_url(gl_rgb, max_width=520, quality=78)
                                else:
                                    l_entry["glow"] = _image_to_inline_jpeg_data_url(gim.convert("RGB"), max_width=520, quality=78)
                        if l_entry:
                            panel_25d_layers[pid] = l_entry

    bgm_data_url = ""
    bgm_name = ""
    if bgm_preset and str(bgm_preset).strip():
        from .bgm_studio import ensure_bgm_preset_mp3, get_bgm_preset_spec

        spec = get_bgm_preset_spec(bgm_preset)
        if spec is not None:
            mp3_p = ensure_bgm_preset_mp3(spec["id"])
            bgm_data_url = "data:audio/mpeg;base64," + base64.b64encode(mp3_p.read_bytes()).decode("ascii")
            bgm_name = str(spec.get("name") or spec["id"])
            try:
                cfg_p = pdir / "animatic_config.json"
                cfg_raw = _read_json(cfg_p)
                cfg_obj = cfg_raw if isinstance(cfg_raw, dict) else {}
                if cfg_obj.get("bgm_preset") != spec["id"]:
                    cfg_obj["bgm_preset"] = spec["id"]
                    cfg_obj["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                    atomic_write_bytes(cfg_p, json.dumps(cfg_obj, ensure_ascii=False, indent=2).encode("utf-8"))
            except Exception:
                pass

    html_str = _build_standalone_animatic_html(
        title=str(timeline.get("title") or project_id),
        timeline_payload=timeline,
        frames_by_page=frames_by_page,
        default_aspect=aspect,
        living_panels=living_panels,
        auto_hero_panels=auto_hero_panels,
        panel_art_frames=panel_art_frames,
        panel_25d_layers=panel_25d_layers,
        panel_video_clips=panel_video_clips,
        bubble_overlays=bubble_overlays,
        bgm_audio_data_url=bgm_data_url,
        bgm_preset_name=bgm_name,
    )
    html_bytes = html_str.encode("utf-8")
    atomic_write_bytes(out_html, html_bytes)

    return {
        "path": str(out_html),
        "total_beats": int(timeline["total_beats"]),
        "total_pages": int(timeline["total_pages"]),
        "total_duration_ms": int(timeline["total_duration_ms"]),
        "language": str(timeline["language"]),
        "aspect": "9:16" if str(aspect).strip() == "9:16" else "16:9",
        "size_bytes": len(html_bytes),
    }
