"""Native Manga Editor Desu (`manga-editor-desu`) Tool Backbone Bridge.

Exports any MangaFlow `ProjectManifest` directly into a compact, 100% native multi-page `.zip`
project readable by `manga-editor-desu` (`processZip()` in `js/core/compression/project-compression.js`):
- Outer `.zip` containing `page_01.zip`, `page_02.zip`, ...
- Each inner page zip contains:
  - `canvas_info.json` (canvas pixel size + physical mm dimensions)
  - `text2img_basePrompt.json` (project basePrompt, negative prompt, and REAL active backend & model name)
  - `fonts.json`
  - `reference_sheets.json` (slimmed WEBP Character & Location Reference Sheets ready for Nano Banana!)
  - `<sha256>.img` (trimmed, calibrated, display-sized WEBP panel artwork dataURLs — <= 15MB per 10-page chapter!)
  - `state_000000.json` (Fabric.js 5.x canvas JSON with real `isPanel: true` Polygon frames,
    clipped Image layers linked via `guid`/`guids`/`clipPath`/`text2img_prompt`/`referenceIds`,
    AND editable speech bubble + textbox layers synchronized with `compositor.py` measurements!)
  - `preview-image.jpeg` (compact rendered page preview thumbnail)
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from ..core.config import MangaFlowConfig
from ..core.models import (
    BubbleKind,
    ColorMode,
    PageSpec,
    PanelRole,
    PanelSpec,
    ProjectManifest,
    StyleSpec,
    TextOrientation,
)
from ..core.styles import COLOR_MODE_DANBOORU_NEGATIVE, COLOR_MODE_DANBOORU_POSITIVE
from .compositor import (
    _bubble_boundary_distance,
    _build_curved_tail_geometry,
    _build_electric_tail_geometry,
    _cloud_points,
    _contains_cjk,
    _measure_bubble_box,
    _resolve_panel_bubble_collisions,
    _starburst_points,
    _superellipse_points,
    compute_smart_cover_crop_box,
    normalize_cjk_punctuation,
)
from .ink_normalize import normalize_monochrome_image, trim_baked_panel_borders


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _encode_pil_webp_data_url(
    img: Image.Image,
    *,
    max_edge: int = 1280,
    quality: int = 88,
) -> tuple[str, str, int, int, int]:
    """Resize preserving aspect ratio to <= max_edge and encode as crisp WEBP data URL."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_edge:
        s = max_edge / max(w, h)
        w = max(1, int(round(w * s)))
        h = max(1, int(round(h * s)))
        rgb = rgb.resize((w, h), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="WEBP", quality=quality, method=4)
    raw_bytes = buf.getvalue()
    data_url = "data:image/webp;base64," + base64.b64encode(raw_bytes).decode("ascii")
    return data_url, "image/webp", w, h, len(raw_bytes)


def _polygon_to_fabric_object(
    panel: PanelSpec,
    canvas_w: int,
    canvas_h: int,
    panel_guid: str,
    child_guids: list[str],
    style: StyleSpec,
) -> dict[str, Any]:
    poly = panel.polygon
    if not poly:
        x, y, w, h = panel.rect
        poly = [(float(x), float(y)), (float(x + w), float(y)), (float(x + w), float(y + h)), (float(x), float(y + h))]
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    w = max(1.0, max_x - min_x)
    h = max(1.0, max_y - min_y)
    rel_points = [{"x": round(x - min_x, 2), "y": round(y - min_y, 2)} for (x, y) in poly]

    return {
        "type": "polygon",
        "version": "5.3.0",
        "originX": "left",
        "originY": "top",
        "left": round(min_x, 2),
        "top": round(min_y, 2),
        "width": round(w, 2),
        "height": round(h, 2),
        "fill": "rgba(255,255,255,0.01)",
        "stroke": "#000000",
        "strokeWidth": 0 if panel.bleed else style.border_width,
        "strokeLineCap": "butt",
        "strokeLineJoin": "miter",
        "strokeMiterLimit": 4,
        "scaleX": 1,
        "scaleY": 1,
        "angle": 0,
        "flipX": False,
        "flipY": False,
        "opacity": 1,
        "visible": True,
        "selectable": False,
        "isPanel": True,
        "name": f"Panel {panel.index_in_page} ({panel.role.value})",
        "guid": panel_guid,
        "guids": child_guids,
        "text2img_prompt": panel.prompt_natural or panel.prompt_danbooru,
        "text2img_negative": panel.negative_prompt,
        "text2img_seed": panel.seed,
        "text2img_width": panel.gen_size[0],
        "text2img_height": panel.gen_size[1],
        "referenceIds": panel.reference_ids,
        "referenceGroups": panel.reference_groups,
        "initial": {
            "left": round(min_x, 2),
            "top": round(min_y, 2),
            "scaleX": 1,
            "scaleY": 1,
            "strokeWidth": 0 if panel.bleed else style.border_width,
            "canvasWidth": canvas_w,
            "canvasHeight": canvas_h,
        },
        "points": rel_points,
    }


def _image_to_fabric_object(
    panel: PanelSpec,
    img_hash: str,
    img_w: int,
    img_h: int,
    canvas_w: int,
    canvas_h: int,
    img_guid: str,
    panel_poly_obj: dict[str, Any],
    *,
    crop_offset_frac: tuple[float, float] | None = None,
) -> dict[str, Any]:
    rx, ry, rw, rh = panel.rect
    scale_x = rw / max(img_w, 1)
    scale_y = rh / max(img_h, 1)
    scale = max(scale_x, scale_y) * 1.01  # Cover fit matching panel-manager.js
    disp_w = img_w * scale
    disp_h = img_h * scale
    if crop_offset_frac is not None:
        left = rx - crop_offset_frac[0] * disp_w
        top = ry - crop_offset_frac[1] * disp_h
    else:
        left = rx + (rw - disp_w) / 2.0
        top = ry + (rh - disp_h) / 2.0

    clip_poly = {
        "type": "polygon",
        "version": "5.3.0",
        "originX": "left",
        "originY": "top",
        "left": panel_poly_obj["left"],
        "top": panel_poly_obj["top"],
        "width": panel_poly_obj["width"],
        "height": panel_poly_obj["height"],
        "scaleX": 1,
        "scaleY": 1,
        "angle": 0,
        "absolutePositioned": True,
        "points": panel_poly_obj["points"],
        "initial": {
            "left": panel_poly_obj["left"],
            "top": panel_poly_obj["top"],
            "scaleX": 1,
            "scaleY": 1,
            "strokeWidth": 0,
            "canvasWidth": canvas_w,
            "canvasHeight": canvas_h,
        },
    }

    return {
        "type": "image",
        "version": "5.3.0",
        "originX": "left",
        "originY": "top",
        "left": round(left, 2),
        "top": round(top, 2),
        "width": img_w,
        "height": img_h,
        "scaleX": round(scale, 6),
        "scaleY": round(scale, 6),
        "angle": 0,
        "opacity": 1,
        "visible": True,
        "selectable": True,
        "src": img_hash,
        "name": f"Panel {panel.index_in_page} Artwork",
        "guid": img_guid,
        "text2img_prompt": panel.prompt_natural or panel.prompt_danbooru,
        "text2img_negative": panel.negative_prompt,
        "text2img_seed": panel.seed,
        "text2img_width": panel.gen_size[0],
        "text2img_height": panel.gen_size[1],
        "clipPath": clip_poly,
        "initial": {
            "left": round(left, 2),
            "top": round(top, 2),
            "scaleX": round(scale, 6),
            "scaleY": round(scale, 6),
            "strokeWidth": 0,
            "canvasWidth": canvas_w,
            "canvasHeight": canvas_h,
        },
    }


def _make_fabric_polygon(
    abs_points: list[tuple[float, float]],
    *,
    fill: str,
    stroke: str,
    stroke_width: float,
    name: str,
    guid: str,
    cw: int,
    ch: int,
    stroke_dash_array: list[int] | None = None,
    bubble_kind: str = "",
) -> dict[str, Any]:
    """Build a valid Fabric.js 5.3.0 editable vector `polygon` object from absolute canvas points."""
    xs = [p[0] for p in abs_points]
    ys = [p[1] for p in abs_points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    w = max(1.0, max_x - min_x)
    h = max(1.0, max_y - min_y)
    rel_points = [{"x": round(x - min_x, 2), "y": round(y - min_y, 2)} for (x, y) in abs_points]
    obj: dict[str, Any] = {
        "type": "polygon",
        "version": "5.3.0",
        "originX": "left",
        "originY": "top",
        "left": round(min_x, 2),
        "top": round(min_y, 2),
        "width": round(w, 2),
        "height": round(h, 2),
        "fill": fill,
        "stroke": stroke,
        "strokeWidth": stroke_width,
        "strokeLineCap": "round",
        "strokeLineJoin": "round",
        "strokeMiterLimit": 4,
        "scaleX": 1,
        "scaleY": 1,
        "angle": 0,
        "flipX": False,
        "flipY": False,
        "opacity": 1,
        "visible": True,
        "selectable": True,
        "name": name,
        "guid": guid,
        "points": rel_points,
        "initial": {
            "left": round(min_x, 2),
            "top": round(min_y, 2),
            "scaleX": 1,
            "scaleY": 1,
            "strokeWidth": stroke_width,
            "canvasWidth": cw,
            "canvasHeight": ch,
        },
    }
    if stroke_dash_array:
        obj["strokeDashArray"] = list(stroke_dash_array)
    if bubble_kind:
        obj["bubbleKind"] = bubble_kind
    return obj


def _text_overlays_to_fabric_objects(
    panel: PanelSpec,
    style: StyleSpec,
    measure_draw: ImageDraw.ImageDraw,
) -> list[dict[str, Any]]:
    """Convert panel bubbles & dialogues into native Fabric.js 5.3.0 vector polygon bubbles, tails, and textboxes."""
    objs: list[dict[str, Any]] = []
    rx, ry, rw, rh = panel.rect
    cw, ch = style.page_width, style.page_height
    ordered_texts = sorted(panel.texts, key=lambda t: t.reading_order)

    # Reuse exact compositor measurement & anti-overlap solver at scale=1
    bubble_boxes = [
        _measure_bubble_box(measure_draw, panel, t, style, scale=1)
        for t in ordered_texts
        if t.kind not in (BubbleKind.SFX, BubbleKind.TITLE)
    ]
    _resolve_panel_bubble_collisions(bubble_boxes, scale=1)
    box_by_id = {id(b["item"]): b for b in bubble_boxes}

    for idx, t in enumerate(ordered_texts, start=1):
        norm_text = normalize_cjk_punctuation(t.text, is_cjk=_contains_cjk(t.text))
        box = box_by_id.get(id(t))
        if box is not None:
            cx = float(box["cx"])
            cy = float(box["cy"])
            half_w = float(box["half_w"])
            half_h = float(box["half_h"])
            est_w = half_w * 2.0
            est_h = half_h * 2.0
            fs = int(box["fs"])
            orient: TextOrientation = box["orient"]
            wrapped_lines = box["cols"] if orient == TextOrientation.VERTICAL else box["lines"]
            display_text = "\n".join(wrapped_lines) if wrapped_lines else norm_text
        else:
            cx = rx + rw * t.pos[0]
            cy = ry + rh * t.pos[1]
            page_scale = style.page_width / 1240.0
            fs = t.font_size or int(round((68 if t.kind == BubbleKind.TITLE else 56) * page_scale))
            orient = t.orientation or (TextOrientation.HORIZONTAL if t.kind == BubbleKind.TITLE else style.text_orientation)
            est_w = max(120.0, min(rw * 0.85, len(norm_text) * fs * 0.95 + 32))
            est_h = max(64.0, min(rh * 0.60, fs * 1.6 + 24))
            half_w, half_h = est_w / 2.0, est_h / 2.0
            display_text = norm_text

        left = cx - half_w
        top = cy - half_h

        # True vector Fabric.js bubble + independent editable tail shapes (except SFX/Title)
        if t.kind not in (BubbleKind.SFX, BubbleKind.TITLE):
            b_guid = str(uuid.uuid4())
            fill = "#111111" if t.inverted else "#ffffff"
            stroke = "#ffffff" if t.inverted else "#111111"
            bw = 2 if t.kind == BubbleKind.WHISPER else 3

            # 1) Optional vector tail polygon emitted UNDERNEATH the bubble body for seamless mouth junction!
            if (
                t.kind in (BubbleKind.SPEECH, BubbleKind.WHISPER, BubbleKind.SHOUT, BubbleKind.SYSTEM_UI)
                and t.tail_target is not None
                and t.tail_style != "none"
            ):
                tx = rx + rw * t.tail_target[0]
                ty = ry + rh * t.tail_target[1]
                use_electric = (t.kind == BubbleKind.SYSTEM_UI) or (t.tail_style == "electric")
                geom = (
                    _build_electric_tail_geometry(cx, cy, half_w, half_h, tx, ty, 1, t.kind, bw)
                    if use_electric
                    else _build_curved_tail_geometry(cx, cy, half_w, half_h, tx, ty, 1, t.kind, bw)
                )
                if geom is not None:
                    fill_poly, _stroke_poly = geom
                    objs.append(
                        _make_fabric_polygon(
                            fill_poly,
                            fill=fill,
                            stroke=stroke,
                            stroke_width=bw,
                            name=f"Tail {panel.index_in_page}-{idx}",
                            guid=str(uuid.uuid4()),
                            cw=cw,
                            ch=ch,
                            stroke_dash_array=[8, 6] if t.kind == BubbleKind.WHISPER else None,
                            bubble_kind=f"{t.kind.value}_tail",
                        )
                    )

            # 2) Bubble body contour matching compositor.py geometry 1:1
            if t.kind == BubbleKind.NARRATION:
                narr_fill = "rgba(14,16,22,0.82)" if (panel.role == PanelRole.COVER and t.inverted) else fill
                objs.append(
                    {
                        "type": "rect",
                        "version": "5.3.0",
                        "originX": "left",
                        "originY": "top",
                        "left": round(left, 2),
                        "top": round(top, 2),
                        "width": round(est_w, 2),
                        "height": round(est_h, 2),
                        "fill": narr_fill,
                        "stroke": stroke,
                        "strokeWidth": 2 if panel.role == PanelRole.COVER else 3,
                        "selectable": True,
                        "bubbleKind": t.kind.value,
                        "name": f"Caption {panel.index_in_page}-{idx}",
                        "guid": b_guid,
                        "initial": {
                            "left": round(left, 2),
                            "top": round(top, 2),
                            "scaleX": 1,
                            "scaleY": 1,
                            "strokeWidth": 2 if panel.role == PanelRole.COVER else 3,
                            "canvasWidth": cw,
                            "canvasHeight": ch,
                        },
                    }
                )
            elif t.kind == BubbleKind.SYSTEM_UI:
                # Double-line electronic voice box (outer rect + inset inner hairline rect)
                objs.append(
                    {
                        "type": "rect",
                        "version": "5.3.0",
                        "originX": "left",
                        "originY": "top",
                        "left": round(left, 2),
                        "top": round(top, 2),
                        "width": round(est_w, 2),
                        "height": round(est_h, 2),
                        "fill": fill,
                        "stroke": stroke,
                        "strokeWidth": 3,
                        "selectable": True,
                        "bubbleKind": t.kind.value,
                        "name": f"System {panel.index_in_page}-{idx}",
                        "guid": b_guid,
                        "initial": {
                            "left": round(left, 2),
                            "top": round(top, 2),
                            "scaleX": 1,
                            "scaleY": 1,
                            "strokeWidth": 3,
                            "canvasWidth": cw,
                            "canvasHeight": ch,
                        },
                    }
                )
                inset = 7.0
                if est_w > inset * 2 + 8 and est_h > inset * 2 + 8:
                    objs.append(
                        {
                            "type": "rect",
                            "version": "5.3.0",
                            "originX": "left",
                            "originY": "top",
                            "left": round(left + inset, 2),
                            "top": round(top + inset, 2),
                            "width": round(est_w - inset * 2, 2),
                            "height": round(est_h - inset * 2, 2),
                            "fill": "rgba(0,0,0,0)",
                            "stroke": stroke,
                            "strokeWidth": 1.5,
                            "selectable": True,
                            "bubbleKind": "system_ui_inner",
                            "name": f"System Inner {panel.index_in_page}-{idx}",
                            "guid": str(uuid.uuid4()),
                            "initial": {
                                "left": round(left + inset, 2),
                                "top": round(top + inset, 2),
                                "scaleX": 1,
                                "scaleY": 1,
                                "strokeWidth": 1.5,
                                "canvasWidth": cw,
                                "canvasHeight": ch,
                            },
                        }
                    )
            elif t.kind == BubbleKind.SHOUT:
                pts = _starburst_points(cx, cy, half_w * 1.07, half_h * 1.07, seed_text=t.text)
                objs.append(
                    _make_fabric_polygon(
                        pts,
                        fill=fill,
                        stroke=stroke,
                        stroke_width=3,
                        name=f"Shout {panel.index_in_page}-{idx}",
                        guid=b_guid,
                        cw=cw,
                        ch=ch,
                        bubble_kind=t.kind.value,
                    )
                )
            elif t.kind == BubbleKind.THOUGHT:
                pts = _cloud_points(cx, cy, half_w * 1.04, half_h * 1.04)
                objs.append(
                    _make_fabric_polygon(
                        pts,
                        fill=fill,
                        stroke=stroke,
                        stroke_width=3,
                        name=f"Thought {panel.index_in_page}-{idx}",
                        guid=b_guid,
                        cw=cw,
                        ch=ch,
                        bubble_kind=t.kind.value,
                    )
                )
                # 3 decreasing trailing thought circles anchored outside cloud edge toward tail_target
                if t.tail_target is not None and t.tail_style != "none":
                    tx = rx + rw * t.tail_target[0]
                    ty = ry + rh * t.tail_target[1]
                    vx, vy = tx - cx, ty - cy
                    dist = math.hypot(vx, vy)
                    if dist > 1e-3:
                        ux, uy = vx / dist, vy / dist
                        edge_dist = _bubble_boundary_distance(ux, uy, half_w, half_h, BubbleKind.THOUGHT)
                        out_dist = dist - edge_dist
                        if out_dist > 10.0:
                            span = min(out_dist * 0.72, 60.0)
                            ex, ey = cx + ux * edge_dist, cy + uy * edge_dist
                            for d_i, (frac, rad) in enumerate(((0.22, 7.2), (0.56, 5.0), (0.86, 3.1)), start=1):
                                dx = ex + ux * (span * frac)
                                dy = ey + uy * (span * frac)
                                objs.append(
                                    {
                                        "type": "circle",
                                        "version": "5.3.0",
                                        "originX": "left",
                                        "originY": "top",
                                        "left": round(dx - rad, 2),
                                        "top": round(dy - rad, 2),
                                        "radius": round(rad, 2),
                                        "width": round(rad * 2, 2),
                                        "height": round(rad * 2, 2),
                                        "fill": fill,
                                        "stroke": stroke,
                                        "strokeWidth": 2.5,
                                        "selectable": True,
                                        "bubbleKind": "thought_dot",
                                        "name": f"Thought Dot {panel.index_in_page}-{idx}.{d_i}",
                                        "guid": str(uuid.uuid4()),
                                        "initial": {
                                            "left": round(dx - rad, 2),
                                            "top": round(dy - rad, 2),
                                            "scaleX": 1,
                                            "scaleY": 1,
                                            "strokeWidth": 2.5,
                                            "canvasWidth": cw,
                                            "canvasHeight": ch,
                                        },
                                    }
                                )
            else:
                # SPEECH or WHISPER: smooth superellipse polygon (dashed for WHISPER)
                is_whisper = t.kind == BubbleKind.WHISPER
                pts = _superellipse_points(cx, cy, half_w, half_h, wobble=0.014 if is_whisper else 0.0)
                objs.append(
                    _make_fabric_polygon(
                        pts,
                        fill=fill,
                        stroke=stroke,
                        stroke_width=bw,
                        name=f"{'Whisper' if is_whisper else 'Bubble'} {panel.index_in_page}-{idx}",
                        guid=b_guid,
                        cw=cw,
                        ch=ch,
                        stroke_dash_array=[8, 6] if is_whisper else None,
                        bubble_kind=t.kind.value,
                    )
                )

        # Editable Textbox layer with matching serif/sans publication stack & orientation metadata
        is_sans = t.kind in (BubbleKind.SHOUT, BubbleKind.SYSTEM_UI, BubbleKind.SFX)
        font_family = (
            "Noto Sans SC, Yu Gothic, SimHei, sans-serif"
            if is_sans
            else "Noto Serif SC, Yu Mincho, Songti SC, serif"
        )
        font_weight = 900 if t.kind == BubbleKind.SFX else (800 if t.kind in (BubbleKind.SHOUT, BubbleKind.TITLE) else 600)
        t_guid = str(uuid.uuid4())
        is_vertical_desu = (orient == TextOrientation.VERTICAL) and (t.kind not in (BubbleKind.TITLE, BubbleKind.SFX))
        if is_vertical_desu:
            # Native manga-editor-desu `fabric.VerticalTextbox` (type: "vertical-textbox", true RTL CJK tategaki!)
            cols_list = wrapped_lines if box is not None else [norm_text]
            tb_w = max(float(fs) * 1.25, min(est_w * 0.86, len(cols_list) * fs * 1.18))
            tb_h = max(float(fs) * 1.4, est_h * 0.86)
            tb_left = cx - tb_w / 2.0
            tb_top = cy - tb_h / 2.0
            objs.append(
                {
                    "type": "vertical-textbox",
                    "typeObject": "vertical-textbox",
                    "version": "5.3.0",
                    "originX": "left",
                    "originY": "top",
                    "left": round(tb_left, 2),
                    "top": round(tb_top, 2),
                    "width": round(tb_w, 2),
                    "height": round(tb_h, 2),
                    "text": display_text,
                    "vertical-textbox": display_text,
                    "fontSize": fs,
                    "fontWeight": font_weight,
                    "fontFamily": font_family,
                    "fontStyle": "normal",
                    "lineHeight": 1.16,
                    "charSpacing": 0,
                    "underline": False,
                    "overline": False,
                    "linethrough": False,
                    "splitByGrapheme": True,
                    "minWidth": 20,
                    "minHeight": 20,
                    "styles": {},
                    "direction": "rtl",
                    "textAlign": "right",
                    "verticalAlign": "middle",
                    "textOrientation": orient.value,
                    "bubbleKind": t.kind.value,
                    "fill": "#ffffff" if t.inverted else "#111111",
                    "stroke": "#ffffff" if (t.kind == BubbleKind.SFX and not t.inverted) else None,
                    "strokeWidth": 8 if t.kind == BubbleKind.SFX else 0,
                    "strokeLineJoin": "round",
                    "paintFirst": "stroke" if t.kind == BubbleKind.SFX else "fill",
                    "angle": t.rotation,
                    "selectable": True,
                    "name": f"Text {panel.index_in_page}-{idx}: {norm_text[:10]}",
                    "nameEdited": True,
                    "guid": t_guid,
                    "initial": {
                        "left": round(tb_left, 2),
                        "top": round(tb_top, 2),
                        "scaleX": 1,
                        "scaleY": 1,
                        "strokeWidth": 0,
                        "canvasWidth": cw,
                        "canvasHeight": ch,
                    },
                }
            )
        else:
            pad_box = min(14.0, est_w * 0.14)
            objs.append(
                {
                    "type": "textbox",
                    "version": "5.3.0",
                    "originX": "left",
                    "originY": "top",
                    "left": round(left + pad_box, 2),
                    "top": round(top + pad_box, 2),
                    "width": round(max(44.0, est_w - pad_box * 2), 2),
                    "height": round(max(32.0, est_h - pad_box * 2), 2),
                    "text": display_text,
                    "fontSize": fs,
                    "fontWeight": font_weight,
                    "fontFamily": font_family,
                    "fontStyle": "normal",
                    "lineHeight": 1.16,
                    "charSpacing": 0,
                    "underline": False,
                    "overline": False,
                    "linethrough": False,
                    "splitByGrapheme": False,
                    "minWidth": 20,
                    "styles": {},
                    "textAlign": "center",
                    "textOrientation": orient.value,
                    "bubbleKind": t.kind.value,
                    "fill": "#ffffff" if t.inverted else "#111111",
                    "stroke": "#ffffff" if (t.kind == BubbleKind.SFX and not t.inverted) else None,
                    "strokeWidth": 8 if t.kind == BubbleKind.SFX else 0,
                    "strokeLineJoin": "round",
                    "paintFirst": "stroke" if t.kind == BubbleKind.SFX else "fill",
                    "angle": t.rotation,
                    "selectable": True,
                    "name": f"Text {panel.index_in_page}-{idx}: {norm_text[:10]}",
                    "nameEdited": True,
                    "guid": t_guid,
                    "initial": {
                        "left": round(left + pad_box, 2),
                        "top": round(top + pad_box, 2),
                        "scaleX": 1,
                        "scaleY": 1,
                        "strokeWidth": 0,
                        "canvasWidth": cw,
                        "canvasHeight": ch,
                    },
                }
            )
    return objs


def _build_reference_sheets_payload(
    manifest: ProjectManifest,
    page: PageSpec,
    ref_cache: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build compact WEBP `reference_sheets.json` entries (cached across pages) in exact `ReferenceSheetStore` schema."""
    needed_ids = {rid for panel in page.panels for rid in panel.reference_ids}
    # If reference_ids wasn't explicitly populated on panels, restrict to characters/locations actually on this page
    if not needed_ids:
        for panel in page.panels:
            for cid in panel.character_ids:
                ch = manifest.get_character(cid)
                if ch:
                    needed_ids.add(ch.reference_sheet_id or f"ref-{ch.id}")
            if panel.location_id:
                loc = manifest.get_location(panel.location_id)
                if loc:
                    needed_ids.add(loc.reference_sheet_id or f"ref-{loc.id}")

    entries: list[dict[str, Any]] = []
    now_ms = int(time.time() * 1000)

    for ch in manifest.characters:
        if ch.reference_sheet_path and Path(ch.reference_sheet_path).is_file():
            rid = ch.reference_sheet_id or f"ref-{ch.id}"
            if needed_ids and rid not in needed_ids:
                continue
            if rid not in ref_cache:
                ref_img = Image.open(ch.reference_sheet_path)
                if manifest.style.color_mode == ColorMode.MONOCHROME:
                    ref_img = normalize_monochrome_image(ref_img)
                data_url, mime, w, h, bsize = _encode_pil_webp_data_url(ref_img, max_edge=768, quality=82)
                ref_cache[rid] = {
                    "id": rid,
                    "name": ch.name,
                    "category": "character",
                    "note": ch.slots.signature_anchor or ch.slots.head[:80],
                    "dataUrl": data_url,
                    "mimeType": mime,
                    "width": w,
                    "height": h,
                    "byteSize": bsize,
                    "createdAt": now_ms,
                }
                now_ms += 1
            entries.append(ref_cache[rid])

    for loc in manifest.locations:
        wide_path = loc.reference_sheet_paths.get("wide")
        if wide_path and Path(wide_path).is_file():
            rid = loc.reference_sheet_id or f"ref-{loc.id}"
            if needed_ids and rid not in needed_ids:
                continue
            if rid not in ref_cache:
                loc_img = Image.open(wide_path)
                if manifest.style.color_mode == ColorMode.MONOCHROME:
                    loc_img = normalize_monochrome_image(loc_img)
                data_url, mime, w, h, bsize = _encode_pil_webp_data_url(loc_img, max_edge=768, quality=82)
                ref_cache[rid] = {
                    "id": rid,
                    "name": loc.name,
                    "category": "background",
                    "note": f"{loc.time_of_day} - {loc.lighting[:60]}",
                    "dataUrl": data_url,
                    "mimeType": mime,
                    "width": w,
                    "height": h,
                    "byteSize": bsize,
                    "createdAt": now_ms,
                }
                now_ms += 1
            entries.append(ref_cache[rid])
    return entries


def _resolve_active_model_info(
    manifest: ProjectManifest,
    config: MangaFlowConfig | None,
) -> dict[str, Any]:
    """Return real active image backend provider, model name, and sampling metadata (never hardcoded Anima!)."""
    if config is not None:
        prov = config.active_image_provider
        if prov == "nano_banana":
            return {
                "provider": "nano_banana",
                "protocol": config.nano_banana.protocol,
                "model": config.nano_banana.model,
                "cfg": 4.5,
                "steps": 24,
                "sampler": "auto",
                "scheduler": "auto",
            }
        if prov == "comfyui":
            return {
                "provider": "comfyui",
                "protocol": config.comfyui.architecture,
                "model": config.comfyui.unet_name or config.comfyui.checkpoint_name or "comfyui-custom",
                "cfg": config.comfyui.cfg,
                "steps": config.comfyui.steps,
                "sampler": config.comfyui.sampler_name,
                "scheduler": config.comfyui.scheduler,
            }
        if prov == "openai_compat":
            return {
                "provider": "openai_compat",
                "protocol": "openai_image",
                "model": config.openai_image.model,
                "cfg": 4.5,
                "steps": 24,
                "sampler": "auto",
                "scheduler": "auto",
            }

    meta = manifest.metadata or {}
    prov = str(meta.get("active_image_provider") or "nano_banana")
    model = str(meta.get("active_image_model") or "gemini-3.1-flash-image")
    return {
        "provider": prov,
        "protocol": str(meta.get("active_image_protocol") or "vertex_ai"),
        "model": model,
        "cfg": 4.5,
        "steps": 24,
        "sampler": "auto",
        "scheduler": "auto",
    }


def export_desu_project(
    manifest: ProjectManifest,
    output_zip_path: str | Path,
    *,
    config: MangaFlowConfig | None = None,
    embed_reference_sheets: bool = True,
) -> str:
    """Export ProjectManifest to a compact, 100% native multi-page `manga-editor-desu` `.zip` project."""
    out = Path(output_zip_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    style = manifest.style
    cw, ch = style.page_width, style.page_height
    model_info = _resolve_active_model_info(manifest, config)

    base_prompt_json = {
        "text2img_prompt": f"{COLOR_MODE_DANBOORU_POSITIVE[style.color_mode]}, {style.extra_positive}".strip(", "),
        "text2img_negative": f"{COLOR_MODE_DANBOORU_NEGATIVE[style.color_mode]}, {style.extra_negative}".strip(", "),
        "text2img_seed": -1,
        "text2img_cfg_scale": model_info["cfg"],
        "text2img_width": 1024,
        "text2img_height": 1024,
        "text2img_samplingMethod": model_info["sampler"],
        "text2img_samplingSteps": model_info["steps"],
        "text2img_scheduler": model_info["scheduler"],
        "text2img_provider": model_info["provider"],
        "text2img_protocol": model_info["protocol"],
        "text2img_model": model_info["model"],
    }

    canvas_info_json = {
        "width": cw,
        "height": ch,
        "pageWidthMm": style.page_width_mm,
        "pageHeightMm": style.page_height_mm,
    }

    scratch_img = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    measure_draw = ImageDraw.Draw(scratch_img)
    ref_cache: dict[str, dict[str, Any]] = {}

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as outer_zf:
        for page in sorted(manifest.pages, key=lambda p: p.page):
            canvas_guid = str(uuid.uuid4())
            objects: list[dict[str, Any]] = []
            image_blobs: dict[str, str] = {}
            eff_cm = page.color_mode_override or style.color_mode

            for panel in page.panels:
                panel_guid = str(uuid.uuid4())
                child_guids: list[str] = []
                img_obj: dict[str, Any] | None = None

                if panel.image_path and Path(panel.image_path).is_file():
                    img_guid = str(uuid.uuid4())
                    child_guids.append(img_guid)
                    raw_art = trim_baked_panel_borders(Image.open(panel.image_path))
                    if eff_cm == ColorMode.MONOCHROME:
                        raw_art = normalize_monochrome_image(raw_art)
                    # Display-appropriate cap <= 1280px & high-quality WEBP (q=88) keeps 10-page zip <= 12-15MB!
                    rx, ry, rw, rh = panel.rect
                    crop_frac: tuple[float, float] | None = None
                    if rw > 0 and rh > 0 and raw_art.width > 0 and raw_art.height > 0:
                        cx0, cy0, _ccw, _cch = compute_smart_cover_crop_box(
                            raw_art,
                            rw,
                            rh,
                            polygon=panel.polygon,
                            rect=panel.rect,
                            has_characters=(panel.role != PanelRole.SCENERY),
                        )
                        crop_frac = (cx0 / float(raw_art.width), cy0 / float(raw_art.height))
                    target_max_edge = min(1280, max(640, int(round(max(rw, rh) * 1.15)))) if (rw > 0 and rh > 0) else 1280
                    data_url, _mime, img_w, img_h, _bsize = _encode_pil_webp_data_url(
                        raw_art, max_edge=target_max_edge, quality=88
                    )
                    img_hash = _sha256_str(data_url)
                    image_blobs[img_hash] = data_url

                    poly_obj = _polygon_to_fabric_object(panel, cw, ch, panel_guid, child_guids, style)
                    img_obj = _image_to_fabric_object(
                        panel, img_hash, img_w, img_h, cw, ch, img_guid, poly_obj, crop_offset_frac=crop_frac
                    )
                else:
                    poly_obj = _polygon_to_fabric_object(panel, cw, ch, panel_guid, [], style)

                objects.append(poly_obj)
                if img_obj is not None:
                    objects.append(img_obj)

            # Add editable speech bubbles & textboxes synchronized with compositor measurements
            for panel in page.panels:
                objects.extend(_text_overlays_to_fabric_objects(panel, style, measure_draw))

            fabric_state = {
                "version": "5.3.0",
                "objects": objects,
                "background": "#ffffff",
                "canvasGuid": canvas_guid,
            }
            state_json_double = json.dumps(json.dumps(fabric_state, ensure_ascii=False), ensure_ascii=False)

            # Build compact JPEG preview thumbnail from composed page (max edge 840px, q=80)
            prev_buf = io.BytesIO()
            if page.composed_image_path and Path(page.composed_image_path).is_file():
                prev_im = Image.open(page.composed_image_path).convert("RGB")
                if max(prev_im.size) > 840:
                    s = 840.0 / max(prev_im.size)
                    prev_im = prev_im.resize(
                        (max(1, int(round(prev_im.width * s))), max(1, int(round(prev_im.height * s)))),
                        Image.Resampling.LANCZOS,
                    )
                prev_im.save(prev_buf, format="JPEG", quality=80)
            else:
                Image.new("RGB", (min(cw, 600), min(ch, 840)), (255, 255, 255)).save(prev_buf, format="JPEG", quality=78)

            ref_sheets = _build_reference_sheets_payload(manifest, page, ref_cache) if embed_reference_sheets else []

            inner_buf = io.BytesIO()
            # ZIP_STORED for inner page zip so upstream manga-editor-desu's zipFileListToLz4Blob reads raw bytes cleanly!
            with zipfile.ZipFile(inner_buf, "w", compression=zipfile.ZIP_STORED) as inner_zf:
                inner_zf.writestr("text2img_basePrompt.json", json.dumps(base_prompt_json, ensure_ascii=False))
                inner_zf.writestr("canvas_info.json", json.dumps(canvas_info_json, ensure_ascii=False))
                inner_zf.writestr("fonts.json", "[]")
                inner_zf.writestr("reference_sheets.json", json.dumps(ref_sheets, ensure_ascii=False))
                inner_zf.writestr("state_000000.json", state_json_double)
                inner_zf.writestr("preview-image.jpeg", prev_buf.getvalue())
                for h_key, d_url in image_blobs.items():
                    inner_zf.writestr(f"{h_key}.img", d_url)

            outer_zf.writestr(f"page_{page.page:02d}.zip", inner_buf.getvalue())

    manifest.desu_project_zip = str(out)
    return str(out)
