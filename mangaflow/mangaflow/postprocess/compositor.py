"""Professional Manga Page Compositor, Publication-Grade CJK Typesetter & R2L PDF Exporter.

Capabilities:
- Antialiased (2x SSAA) arbitrary Polygon panel clipping (slanted cuts, trapezoids, vertical hero columns, full-bleed splashes).
- Crisp hand-inked panel borders & calibrated monochrome paper/ink normalization.
- Variable Font (VF) Weight Axis support (`NotoSerifSC-VF.ttf`, `NotoSansSC-VF.ttf`, `yumindb.ttf`) eliminating flat PPT typography.
- Automatic Chinese publication punctuation normalization (`……` 6-dot ellipsis, seamless continuous vertical `——` em-dash,
  full-width `？！，；：`, rotated `「」『』`, strict Kinsoku避头点).
- 8 authentic manga lettering styles:
  1) `speech`: smooth superellipse with boundary-anchored curved Bezier tapered tail
  2) `shout`: organic hand-drawn asymmetric starburst with optional tapered tail
  3) `thought`: truly outward-convex circular-arc cloud billows with boundary-anchored trailing dots
  4) `whisper`: delicate thin dashed/organic quiet bubble with optional subtle tail
  5) `narration`: literary serif caption box (white or inverted solid black) with subtle editorial shadow
  6) `system_ui`: crisp double-line electronic voice box following page orientation (vertical or horizontal!) with seamless boundary-anchored lightning tail
  7) `sfx`: per-glyph tight-kerned comic onomatopoeia (zero split `！！`), tapered brush speed-line `——`, strictly clamped & clipped inside panel bounds
  8) `title`: magazine-grade serif cover typography with soft atmospheric shadow, delicate fine outline, and staggered editorial composition
- Exports crisp PNG per page + publication-grade PDF with `/ViewerPreferences << /Direction /R2L >>`, `/PageLayout /TwoPageRight`,
  metadata title, and per-page bookmarks (`/Outlines`).
"""

from __future__ import annotations

import gc
import hashlib
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from ..core.models import (
    BubbleKind,
    ColorMode,
    PageSpec,
    PanelRole,
    PanelSpec,
    ProjectManifest,
    ReadingDirection,
    StyleSpec,
    TextOrientation,
    TextOverlay,
)
from .ink_normalize import normalize_monochrome_image, trim_baked_panel_borders


# Characters rotated 90° clockwise in vertical CJK manga typesetting (zero tofu boxes on any font!)
_VERTICAL_ROTATE_90_CHARS = set("「」『』（）()《》【】~～")

# Trailing punctuation that must NEVER start a new column/line (Kinsoku Shori / 避头点禁则)
_KINSOKU_NO_START = set("。！？，、．,.」』）》】…—!?；：;:")

_OFFSET_TOP_RIGHT_PUNCT = {"。", "，", "、", "．", ",", "."}

_CJK_CHAR_RE = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uf900-\ufaff]")
_ELLIPSIS_RUN_RE = re.compile(r"(?:\.{3,}|。{3,}|…+)")
_EMDASH_RUN_RE = re.compile(r"(?:—+|(?<!-)-{2,}(?!-))")

# Universal plain single-character Chinese action verbs that must NEVER appear literally as comic SFX
_CJK_VERB_SFX_MAP: dict[str, str] = {
    "伸": "唰", "举": "唰", "抬": "唰", "挥": "唰", "甩": "唰", "抽": "唰", "拔": "唰", "闪": "唰", "掠": "唰",
    "走": "踏", "迈": "踏", "跨": "踏", "踩": "踏",
    "跑": "哒哒", "冲": "唰", "奔": "哒哒",
    "打": "砰", "砸": "轰", "撞": "砰", "拍": "啪", "敲": "咚",
    "推": "刷", "拉": "哧啦", "拽": "哧啦", "扯": "嘶啦", "拖": "沙沙",
    "抓": "咔", "握": "咔", "捏": "咔", "攥": "咯吱",
    "踢": "嘭", "踹": "嘭",
    "拿": "咔", "放": "嗒", "扔": "嗖", "丢": "嗖",
    "坐": "咚", "站": "唰", "转": "刷", "落": "咚", "飞": "嗖", "跳": "噌",
    "摸": "沙", "碰": "嗒", "抱": "扑", "看": "刷", "听": "沙", "开": "咔哒", "关": "咔嗒",
}
_SFX_TRIM_EDGE_RE = re.compile(r"^([~～\s—\-…\.！!？?]*)(.*?)([~～\s—\-…\.！!？?]*)$")


def sanitize_cjk_sfx(text: str) -> str:
    """Replace literal plain Chinese action-verb SFX (e.g. `伸——`, `抓！`, `走`) with authentic comic onomatopoeia.

    Shared by redraw analysis, `reletter`, and `compose_page()` so even legacy manifests render cleanly
    without disturbing genuine comic onomatopoeia (e.g. `轰隆隆！！`, `咔吧咔吧`, `嗡——`).
    """
    s = (text or "").strip()
    if not s:
        return ""
    m = _SFX_TRIM_EDGE_RE.match(s)
    if not m:
        return s
    prefix, core, suffix = m.group(1), m.group(2).strip(), m.group(3)
    if core in _CJK_VERB_SFX_MAP:
        return f"{prefix}{_CJK_VERB_SFX_MAP[core]}{suffix}"
    if len(core) == 2 and core[0] == core[1] and core[0] in _CJK_VERB_SFX_MAP:
        base = _CJK_VERB_SFX_MAP[core[0]]
        rep = base if len(base) >= 2 else (base * 2)
        return f"{prefix}{rep}{suffix}"
    return s

# Publication-grade CJK font stacks (Variable Font weight-axis aware, static serif/sans fallbacks)
_FONT_CANDIDATES_DIALOGUE = [
    r"C:\Windows\Fonts\NotoSerifSC-VF.ttf",
    r"C:\Windows\Fonts\yumindb.ttf",
    r"C:\Windows\Fonts\NotoSerifJP-VF.ttf",
    r"C:\Windows\Fonts\YuGothM.ttc",
    r"C:\Windows\Fonts\YuGothB.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    "/usr/share/fonts/noto-cjk/NotoSerifCJK-SemiBold.ttc",
    "/usr/share/fonts/noto-cjk/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
]

_FONT_CANDIDATES_SHOUT = [
    r"C:\Windows\Fonts\NotoSansSC-VF.ttf",
    r"C:\Windows\Fonts\YuGothB.ttc",
    r"C:\Windows\Fonts\NotoSansJP-VF.ttf",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\msyhbd.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Black.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
]

_FONT_CANDIDATES_SYSTEM_UI = [
    r"C:\Windows\Fonts\NotoSansSC-VF.ttf",
    r"C:\Windows\Fonts\YuGothM.ttc",
    r"C:\Windows\Fonts\YuGothB.ttc",
    r"C:\Windows\Fonts\NotoSansJP-VF.ttf",
    r"C:\Windows\Fonts\msyhbd.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Medium.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
]

_FONT_CANDIDATES_NARRATION = [
    r"C:\Windows\Fonts\NotoSerifSC-VF.ttf",
    r"C:\Windows\Fonts\yumindb.ttf",
    r"C:\Windows\Fonts\yumin.ttf",
    r"C:\Windows\Fonts\NotoSerifJP-VF.ttf",
    r"C:\Windows\Fonts\simkai.ttf",
    "/usr/share/fonts/noto-cjk/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
]

_FONT_CANDIDATES_TITLE = [
    r"C:\Windows\Fonts\NotoSerifSC-VF.ttf",
    r"C:\Windows\Fonts\yumindb.ttf",
    r"C:\Windows\Fonts\NotoSerifJP-VF.ttf",
    r"C:\Windows\Fonts\NotoSansSC-VF.ttf",
    r"C:\Windows\Fonts\simhei.ttf",
    "/usr/share/fonts/noto-cjk/NotoSerifCJK-Bold.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Black.ttc",
]

_FONT_CANDIDATES_SFX = [
    r"C:\Windows\Fonts\NotoSansSC-VF.ttf",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\YuGothB.ttc",
    r"C:\Windows\Fonts\NotoSansJP-VF.ttf",
    r"C:\Windows\Fonts\msyhbd.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Black.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
]


def _contains_cjk(text: str) -> bool:
    return bool(_CJK_CHAR_RE.search(text or ""))


def normalize_cjk_punctuation(text: str, is_cjk: bool = True) -> str:
    """Normalize punctuation to Chinese/CJK publication standards.

    - Converts ASCII `? ! ;` and CJK-context `, :` to full-width `？！；，：`.
    - Normalizes `...`, `。。。`, single `…`, or overlong runs to standard 6-dot `……`.
    - Normalizes `--` and `—` runs to standard double em-dash `——` (preserving single `-` inside IDs like `PR3-7150`).
    - Strips stray spaces adjacent to full-width punctuation.
    """
    out = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    if not is_cjk:
        return out
    out = _ELLIPSIS_RUN_RE.sub("……", out)
    out = _EMDASH_RUN_RE.sub("——", out)
    out = out.replace("?", "？").replace("!", "！").replace(";", "；")
    out = re.sub(r"？+！{2,}|！{2,}？+", "！？", out)
    out = re.sub(r"！{3,}", "！！", out)
    out = re.sub(r"？{3,}", "？？", out)
    out = re.sub(r"(?<!\d),(?!\d)", "，", out)
    out = re.sub(r"(?<![0-9A-Za-z]):(?![0-9/])", "：", out)
    out = re.sub(r"[ \t]+([？！，；：。、…」』》】）—])", r"\1", out)
    out = re.sub(r"([？！，；：。、「『《【（])[ \t]+", r"\1", out)
    return out


_FONT_CACHE: dict[tuple[str, int, int | None], ImageFont.FreeTypeFont] = {}
_FONT_META_BY_ID: dict[int, tuple[str, int | None]] = {}


def resolve_font(
    custom_path: str,
    candidates: list[str],
    size: int,
    *,
    weight: int | None = None,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a FreeType font and configure its Variable Font Weight axis safely when available.

    Caches loaded instances along with `(font_path, weight)` metadata so scaled derivatives
    (`_scaled_variant_font`) NEVER lose their VF Weight axis!
    """
    sz = max(8, int(size))
    wt = max(100, min(900, int(weight))) if weight is not None else None
    for p in ([custom_path] if custom_path else []) + candidates:
        if p and os.path.isfile(p):
            cache_key = (p, sz, wt)
            cached = _FONT_CACHE.get(cache_key)
            if cached is not None:
                _FONT_META_BY_ID[id(cached)] = (p, wt)
                return cached
            try:
                font = ImageFont.truetype(p, size=sz)
                if wt is not None and hasattr(font, "get_variation_axes") and hasattr(font, "set_variation_by_axes"):
                    try:
                        axes = font.get_variation_axes()
                        if axes:
                            vals: list[float] = []
                            for ax in axes:
                                name = ax.get("name", b"")
                                if isinstance(name, bytes):
                                    name = name.decode("latin1", errors="ignore")
                                lo = float(ax.get("minimum", 100))
                                hi = float(ax.get("maximum", 900))
                                default = float(ax.get("default", 400))
                                if name.lower() in ("weight", "wght") or len(axes) == 1:
                                    vals.append(max(lo, min(hi, float(wt))))
                                else:
                                    vals.append(default)
                            font.set_variation_by_axes(vals)
                    except Exception:
                        # Static font or unsupported axis — silently keep default face
                        pass
                if len(_FONT_CACHE) >= 256:
                    oldest_key = next(iter(_FONT_CACHE))
                    old_font = _FONT_CACHE.pop(oldest_key)
                    _FONT_META_BY_ID.pop(id(old_font), None)
                _FONT_CACHE[cache_key] = font
                _FONT_META_BY_ID[id(font)] = (p, wt)
                return font
            except Exception:
                continue
    return ImageFont.load_default()


def _font_spec_for_kind(kind: BubbleKind, style: StyleSpec) -> tuple[str, list[str], int]:
    """Return `(custom_font_path, candidate_list, vf_weight)` tailored to each lettering role."""
    if kind == BubbleKind.NARRATION:
        return style.font_narration, _FONT_CANDIDATES_NARRATION, 500
    if kind == BubbleKind.SHOUT:
        return style.font_dialogue, _FONT_CANDIDATES_SHOUT, 820
    if kind == BubbleKind.SYSTEM_UI:
        return style.font_dialogue, _FONT_CANDIDATES_SYSTEM_UI, 620
    if kind == BubbleKind.WHISPER:
        return style.font_dialogue, _FONT_CANDIDATES_DIALOGUE, 470
    if kind == BubbleKind.THOUGHT:
        return style.font_dialogue, _FONT_CANDIDATES_DIALOGUE, 540
    if kind == BubbleKind.SFX:
        return style.font_sfx, _FONT_CANDIDATES_SFX, 900
    if kind == BubbleKind.TITLE:
        return style.font_sfx, _FONT_CANDIDATES_TITLE, 860
    # Default SPEECH: warm literary publication serif (Anti-chik / SemiBold Songti)
    return style.font_dialogue, _FONT_CANDIDATES_DIALOGUE, 590


def _polygon_y_span_at_x(
    poly: list[tuple[float, float]],
    x: float,
) -> tuple[float, float] | None:
    """Return `(min_y, max_y)` where vertical line `X = x` intersects polygon edges."""
    if not poly or len(poly) < 3:
        return None
    ys: list[float] = []
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (x1 <= x <= x2) or (x2 <= x <= x1):
            if abs(x2 - x1) > 1e-6:
                t = (x - x1) / (x2 - x1)
                ys.append(y1 + t * (y2 - y1))
            else:
                ys.append(y1)
                ys.append(y2)
    if not ys:
        return None
    return (min(ys), max(ys))


def _polygon_x_span_at_y(
    poly: list[tuple[float, float]],
    y: float,
) -> tuple[float, float] | None:
    """Return `(min_x, max_x)` where horizontal line `Y = y` intersects polygon edges."""
    if not poly or len(poly) < 3:
        return None
    xs: list[float] = []
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 <= y <= y2) or (y2 <= y <= y1):
            if abs(y2 - y1) > 1e-6:
                t = (y - y1) / (y2 - y1)
                xs.append(x1 + t * (x2 - x1))
            else:
                xs.append(x1)
                xs.append(x2)
    if not xs:
        return None
    return (min(xs), max(xs))


def _polygon_inward_halfplanes(
    poly: list[tuple[float, float]],
) -> tuple[list[tuple[float, float, float, float]], bool]:
    """Return `(edges_as_(x1,y1,nx,ny), is_convex)` with unit inward normals pointing into `poly`."""
    if not poly or len(poly) < 3:
        return [], False
    gx = sum(p[0] for p in poly) / len(poly)
    gy = sum(p[1] for p in poly) / len(poly)
    planes: list[tuple[float, float, float, float]] = []
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-5:
            continue
        nx, ny = -dy / seg_len, dx / seg_len
        if nx * (gx - x1) + ny * (gy - y1) < 0.0:
            nx, ny = -nx, -ny
        planes.append((x1, y1, nx, ny))
    if len(planes) < 3:
        return planes, False
    is_convex = all(
        (nx * (vx - x1) + ny * (vy - y1)) >= -1.5
        for (x1, y1, nx, ny) in planes
        for (vx, vy) in poly
    )
    return planes, is_convex


def box_min_polygon_clearance(
    cx: float,
    cy: float,
    half_w: float,
    half_h: float,
    polygon: list[tuple[float, float]],
    inset_px: float = 0.0,
) -> float:
    """Signed clearance of axis-aligned box `[cx±half_w, cy±half_h]` inside `polygon` inset by `inset_px`.

    Returns `>= 0.0` iff all 4 corners of the box sit strictly inside every edge by at least `inset_px`
    perpendicularly (works accurately on slanted/trapezoidal manga panel frames!).
    """
    planes, is_convex = _polygon_inward_halfplanes(polygon)
    if is_convex and planes:
        return min(
            (nx * (cx - x1) + ny * (cy - y1)) - (inset_px + abs(nx) * half_w + abs(ny) * half_h)
            for (x1, y1, nx, ny) in planes
        )
    # Non-convex fallback: scanline clearance across box corners
    y_spans = [s for xp in (cx - half_w, cx, cx + half_w) if (s := _polygon_y_span_at_x(polygon, xp)) is not None]
    x_spans = [s for yp in (cy - half_h, cy, cy + half_h) if (s := _polygon_x_span_at_y(polygon, yp)) is not None]
    if not y_spans or not x_spans:
        return -1e6
    top_b = max(s[0] for s in y_spans)
    bot_b = min(s[1] for s in y_spans)
    left_b = max(s[0] for s in x_spans)
    right_b = min(s[1] for s in x_spans)
    return min(
        (cy - half_h) - (top_b + inset_px),
        (bot_b - inset_px) - (cy + half_h),
        (cx - half_w) - (left_b + inset_px),
        (right_b - inset_px) - (cx + half_w),
    )


def clamp_box_inside_polygon(
    cx: float,
    cy: float,
    half_w: float,
    half_h: float,
    polygon: list[tuple[float, float]],
    inset_px: float = 16.0,
) -> tuple[float, float]:
    """Clamp box center `(cx, cy)` so the full `[cx±half_w, cy±half_h]` lies strictly inside `polygon`
    with at least `inset_px` perpendicular margin from every edge (including steep diagonal borders!).
    """
    if not polygon or len(polygon) < 3:
        return cx, cy

    planes, is_convex = _polygon_inward_halfplanes(polygon)
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    bx0, bx1 = min(xs), max(xs)
    by0, by1 = min(ys), max(ys)

    cur_x = max(bx0, min(bx1, float(cx)))
    cur_y = max(by0, min(by1, float(cy)))

    if is_convex and planes:
        # Iterative alternating projection onto convex inward half-planes -> exact nearest feasible point!
        for _ in range(12):
            moved = False
            for x1, y1, nx, ny in planes:
                req = inset_px + abs(nx) * half_w + abs(ny) * half_h
                dist = nx * (cur_x - x1) + ny * (cur_y - y1)
                if dist < req:
                    push = req - dist
                    cur_x += nx * push
                    cur_y += ny * push
                    moved = True
            if not moved:
                break

        if box_min_polygon_clearance(cur_x, cur_y, half_w, half_h, polygon, inset_px) >= -0.75:
            return cur_x, cur_y

        # Box barely fits or exceeds a narrow corner: maximize minimum clearance over polygon interior samples
        gx = sum(xs) / len(xs)
        gy = sum(ys) / len(ys)
        best_pt = (gx, gy)
        best_clr = box_min_polygon_clearance(gx, gy, half_w, half_h, polygon, inset_px)
        for fx in (0.25, 0.40, 0.50, 0.60, 0.75):
            tx = bx0 + (bx1 - bx0) * fx
            ysp = _polygon_y_span_at_x(polygon, tx)
            if not ysp:
                continue
            for fy in (0.35, 0.50, 0.65):
                ty = ysp[0] + (ysp[1] - ysp[0]) * fy
                clr = box_min_polygon_clearance(tx, ty, half_w, half_h, polygon, inset_px)
                if clr > best_clr:
                    best_clr = clr
                    best_pt = (tx, ty)
        return best_pt

    # Non-convex fallback: iterative horizontal + vertical scanline clamping
    for _ in range(3):
        y_spans = [
            s for xp in (cur_x - half_w * 0.92, cur_x, cur_x + half_w * 0.92)
            if (s := _polygon_y_span_at_x(polygon, xp)) is not None
        ]
        if y_spans:
            min_y = max(s[0] for s in y_spans) + half_h + inset_px
            max_y = min(s[1] for s in y_spans) - half_h - inset_px
            cur_y = max(min_y, min(max_y, cur_y)) if min_y < max_y else (min_y + max_y) * 0.5
        x_spans = [
            s for yp in (cur_y - half_h * 0.92, cur_y, cur_y + half_h * 0.92)
            if (s := _polygon_x_span_at_y(polygon, yp)) is not None
        ]
        if x_spans:
            min_x = max(s[0] for s in x_spans) + half_w + inset_px
            max_x = min(s[1] for s in x_spans) - half_w - inset_px
            cur_x = max(min_x, min(max_x, cur_x)) if min_x < max_x else (min_x + max_x) * 0.5
    return cur_x, cur_y


_clamp_box_inside_polygon = clamp_box_inside_polygon


def compute_smart_cover_crop_box(
    img: Image.Image,
    target_w: int,
    target_h: int,
    *,
    polygon: list[tuple[float, float]] | None = None,
    rect: tuple[int, int, int, int] | None = None,
    has_characters: bool = True,
) -> tuple[int, int, int, int]:
    """Compute subject-top-safe & slanted-polygon-aware cover crop `(x0, y0, crop_w, crop_h)`.

    Shared by `compose_page()`, `lettering_placer._render_grid_overlay()`, and `desu_bridge.py`
    so VLM lettering coordinates, Fabric.js layers, and final composed pages stay 1:1 pixel-aligned.
    """
    sw, sh = img.size
    src_r = sw / max(sh, 1)
    dst_r = target_w / max(target_h, 1)

    if src_r >= dst_r - 1e-4:
        crop_w = max(1, min(sw, int(round(sh * dst_r))))
        crop_h = sh
        x0 = (sw - crop_w) // 2
        return (x0, 0, crop_w, crop_h)

    crop_w = sw
    crop_h = max(1, min(sh, int(round(sw / max(dst_r, 1e-4)))))
    max_y0 = max(0, sh - crop_h)
    if max_y0 == 0 or not has_characters:
        return (0, max_y0 // 2, crop_w, crop_h)

    # Fast pure-NumPy saliency & top-silhouette envelope detection (~1-2ms)
    w_s = min(160, max(32, sw))
    h_s = max(24, int(round(sh * (w_s / max(sw, 1)))))
    arr = np.asarray(img.convert("RGB").resize((w_s, h_s), Image.Resampling.BILINEAR), dtype=np.float32)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad = gx + gy

    top_rows = max(2, int(round(h_s * 0.06)))
    top_band = arr[:top_rows, :, :]
    bg_med = np.median(top_band.reshape(-1, 3), axis=0)
    cdist = np.linalg.norm(arr - bg_med, axis=2)
    top_uniform_ratio = float(np.mean(cdist[:top_rows, :] < 26.0))
    top_mad = float(np.median(cdist[:top_rows, :]))

    subj_top_frac: float | None = None
    subj_cx_frac = 0.50

    if top_uniform_ratio >= 0.42:
        fg = (cdist > max(24.0, top_mad * 2.8 + 14.0)) | ((cdist > 15.0) & (grad > 22.0))
        if w_s > 6:
            fg[:, :2] = False
            fg[:, -2:] = False
        fg_f = fg.astype(np.float32)
        win_w = max(5, int(round(w_s * 0.08)))
        csum = np.cumsum(fg_f, axis=1)
        win_sums = csum[:, win_w:] - csum[:, :-win_w]
        win_dens = win_sums / float(win_w)

        support_h = max(4, int(round(h_s * 0.10)))
        start_y = max(1, int(round(h_s * 0.01)))
        end_y = min(h_s - 2, int(round(h_s * 0.85)))
        for y in range(start_y, end_y):
            row_d = win_dens[y]
            pk_idx = int(np.argmax(row_d))
            if float(row_d[pk_idx]) >= 0.25:
                y_sup_end = min(h_s, y + support_h)
                x_sup_0 = max(0, pk_idx)
                x_sup_1 = min(w_s, pk_idx + win_w + 4)
                if float(np.mean(fg_f[y:y_sup_end, x_sup_0:x_sup_1])) >= 0.20:
                    subj_top_frac = y / float(h_s)
                    # Estimate horizontal centroid of upper subject mass
                    y_c_end = min(h_s, y + max(support_h, int(round(h_s * 0.35))))
                    sub_fg = fg_f[y:y_c_end, :]
                    tot = float(np.sum(sub_fg))
                    if tot > 1.0:
                        xs_idx = np.arange(w_s, dtype=np.float32)[None, :]
                        subj_cx_frac = float(np.sum(sub_fg * xs_idx) / tot) / float(w_s)
                        subj_cx_frac = max(0.12, min(0.88, subj_cx_frac))
                    break
    else:
        # Busy textured full-frame scene: estimate horizontal focal center from upper-middle gradient energy
        y0_g = max(1, int(round(h_s * 0.06)))
        y1_g = min(h_s, int(round(h_s * 0.65)))
        g_band = grad[y0_g:y1_g, :]
        tot_g = float(np.sum(g_band))
        if tot_g > 1.0:
            xs_idx = np.arange(w_s, dtype=np.float32)[None, :]
            subj_cx_frac = float(np.sum(g_band * xs_idx) / tot_g) / float(w_s)
            subj_cx_frac = max(0.15, min(0.85, subj_cx_frac))

    # Measure top-edge downward slope of slanted polygon around `subj_cx_frac`
    slope_drop_frac = 0.0
    if polygon and len(polygon) >= 3:
        if rect is not None and rect[2] > 0 and rect[3] > 0:
            rx, ry, rw, rh = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
        else:
            pxs = [p[0] for p in polygon]
            pys = [p[1] for p in polygon]
            rx, ry = min(pxs), min(pys)
            rw, rh = max(1.0, max(pxs) - rx), max(1.0, max(pys) - ry)
        top_ys: list[float] = []
        for delta in (-0.12, 0.0, 0.12):
            fx = max(0.04, min(0.96, subj_cx_frac + delta))
            ysp = _polygon_y_span_at_x(polygon, rx + rw * fx)
            if ysp is not None:
                top_ys.append(ysp[0])
        if top_ys:
            slope_drop_frac = max(0.0, min(0.38, (max(top_ys) - ry) / rh))

    y0_center = max_y0 * 0.5
    if subj_top_frac is not None:
        subj_top_px = subj_top_frac * sh
        safe_top_frac = slope_drop_frac + 0.06
        y0_ideal = subj_top_px - safe_top_frac * crop_h
        if y0_ideal <= y0_center:
            y0 = int(round(max(0.0, y0_ideal)))
        elif subj_top_px > y0_center + 0.45 * crop_h:
            y0 = int(round(min(float(max_y0), y0_center + (y0_ideal - y0_center) * 0.65)))
        else:
            y0 = int(round(y0_center))
    else:
        # Busy textured character frame: protect upper-third head/crown area & compensate for slanted top frame
        bias = max(0.0, 0.25 - slope_drop_frac * 1.15)
        y0 = int(round(max_y0 * bias))

    y0 = max(0, min(max_y0, y0))
    return (0, y0, crop_w, crop_h)


def smart_cover_crop_resize(
    img: Image.Image,
    target_w: int,
    target_h: int,
    *,
    polygon: list[tuple[float, float]] | None = None,
    rect: tuple[int, int, int, int] | None = None,
    has_characters: bool = True,
) -> Image.Image:
    """Subject-top-safe & polygon-slope-aware cover crop + LANCZOS resize filling `(target_w, target_h)`."""
    x0, y0, cw, ch = compute_smart_cover_crop_box(
        img,
        target_w,
        target_h,
        polygon=polygon,
        rect=rect,
        has_characters=has_characters,
    )
    cropped = img.crop((x0, y0, x0 + cw, y0 + ch))
    return cropped.resize((target_w, target_h), Image.Resampling.LANCZOS)


def _align_fg_mask_to_panel(
    fg_mask_path: str | Path,
    raw_art: Image.Image,
    target_w: int,
    target_h: int,
    *,
    polygon: list[tuple[float, float]] | None = None,
    rect: tuple[int, int, int, int] | None = None,
    has_characters: bool = True,
) -> Image.Image | None:
    """Load foreground mask and apply the EXACT same cover crop & resize as `smart_cover_crop_resize()`."""
    mp = Path(fg_mask_path)
    if not mp.is_file():
        return None
    try:
        with Image.open(mp) as m_im:
            mask_l = m_im.convert("L")
            if mask_l.size != raw_art.size:
                mask_l = mask_l.resize(raw_art.size, Image.Resampling.BILINEAR)
            x0, y0, cw, ch = compute_smart_cover_crop_box(
                raw_art,
                target_w,
                target_h,
                polygon=polygon,
                rect=rect,
                has_characters=has_characters,
            )
            return mask_l.crop((x0, y0, x0 + cw, y0 + ch)).resize((target_w, target_h), Image.Resampling.BILINEAR)
    except Exception:
        return None


def _apply_color_background_focus(
    art_rgba: Image.Image,
    fg_mask_l: Image.Image,
    role: PanelRole,
    strength: float = 0.65,
) -> Image.Image:
    """Apply human-artist-style background DOF blur, saturation simplification & radial visual guidance on color manga panels.

    Keeps the foreground subject razor-sharp and vibrant while gently softening over-detailed AI backgrounds
    so the reader's eye focuses immediately on the character(s).
    """
    s = max(0.0, min(1.0, float(strength)))
    if s <= 0.01:
        return art_rgba
    if role not in (PanelRole.FULL, PanelRole.MEDIUM, PanelRole.CLOSEUP, PanelRole.IMPACT, PanelRole.INSERT):
        return art_rgba

    w, h = art_rgba.size
    mask_resized = fg_mask_l if fg_mask_l.size == (w, h) else fg_mask_l.resize((w, h), Image.Resampling.BILINEAR)
    m_arr = np.asarray(mask_resized, dtype=np.float32) / 255.0
    fg_ratio = float(np.mean(m_arr >= 0.5))
    # Skip if mask is empty or covers nearly the whole frame (pure scenery / full-canvas background)
    if fg_ratio < 0.06 or fg_ratio > 0.84:
        return art_rgba

    # 1) Slight erosion + gentle edge feather so foreground contours never pick up background blur halos
    base_dim = float(min(w, h))
    feather_r = max(1.5, base_dim * 0.0028)
    clean_mask = mask_resized.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(radius=feather_r))
    alpha = np.clip(np.asarray(clean_mask, dtype=np.float32) / 255.0, 0.0, 1.0)[..., None]

    # 2) Depth-of-field blur & background chroma/contrast simplification scaled by shot distance
    role_scale = {
        PanelRole.CLOSEUP: 0.0056,
        PanelRole.INSERT: 0.0056,
        PanelRole.MEDIUM: 0.0044,
        PanelRole.IMPACT: 0.0044,
        PanelRole.FULL: 0.0034,
    }.get(role, 0.0040)
    blur_r = max(2.0, min(14.0, base_dim * role_scale * s))
    rgb_im = art_rgba.convert("RGB")
    bg_blur = np.asarray(rgb_im.filter(ImageFilter.GaussianBlur(radius=blur_r)), dtype=np.float32)

    # Desaturate background mildly & compress high-frequency micro-contrast toward atmospheric midtone
    lum = (0.299 * bg_blur[..., 0] + 0.587 * bg_blur[..., 1] + 0.114 * bg_blur[..., 2])[..., None]
    desat = 0.18 * s
    bg_soft = bg_blur * (1.0 - desat) + lum * desat
    bg_mean = float(np.mean(lum))
    bg_soft = bg_soft * (1.0 - 0.08 * s) + bg_mean * (0.08 * s)

    # 3) Radial visual-guidance vignette centered on the foreground subject's centroid!
    fg_weights = alpha[..., 0]
    w_sum = float(np.sum(fg_weights))
    if w_sum > 10.0:
        xs_g = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        ys_g = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        cx = float(np.sum(fg_weights * xs_g) / w_sum)
        cy = float(np.sum(fg_weights * ys_g) / w_sum)
    else:
        cx, cy = 0.5, 0.5
        xs_g = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        ys_g = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]

    dist = np.sqrt(((xs_g - cx) / 0.68) ** 2 + ((ys_g - cy) / 0.68) ** 2)
    vignette = np.clip(1.0 - (0.14 * s) * np.clip(dist - 0.35, 0.0, 1.25) ** 1.35, 0.78, 1.0)[..., None]
    # Subtle luminous atmospheric lift right behind foreground edges (depth separation!)
    halo_lift = (1.0 + (0.04 * s) * np.exp(-((dist / 0.55) ** 2)))[..., None]
    bg_guided = np.clip(bg_soft * vignette * halo_lift, 0.0, 255.0)

    # 4) Micro-sharpen foreground subject so character lineart pops cleanly forward
    fg_sharp = np.asarray(
        rgb_im.filter(ImageFilter.UnsharpMask(radius=1.2, percent=int(round(45 * s)), threshold=3)),
        dtype=np.float32,
    )
    blended_rgb = np.clip(fg_sharp * alpha + bg_guided * (1.0 - alpha), 0.0, 255.0).astype(np.uint8)
    out = Image.fromarray(blended_rgb, mode="RGB").convert("RGBA")
    out.putalpha(art_rgba.getchannel("A"))
    rgb_im.close()
    return out


def _render_panel_pop_out(
    canvas_hi: Image.Image,
    art_rgba: Image.Image,
    fg_mask_l: Image.Image,
    panel_mask_full: Image.Image,
    rx: int,
    ry: int,
    rw: int,
    rh: int,
    style: StyleSpec,
    scale: int,
) -> bool:
    """Composite a dynamic subject frame-break ("破框") bursting cleanly above a panel's upper border.

    Anchored at bottom-center with seamless interior continuity and a crisp white halo knocking out
    the black panel border where the foreground subject emerges.
    """
    W_hi, H_hi = canvas_hi.size
    pw_hi, ph_hi = rw * scale, rh * scale
    rx_hi, ry_hi = rx * scale, ry * scale

    m_arr = np.asarray(fg_mask_l, dtype=np.uint8)
    fg_bool = m_arr >= 140
    overall_frac = float(np.mean(fg_bool))
    if overall_frac < 0.12 or overall_frac > 0.86:
        return False

    # Verify distinct subject silhouette reaches near the top border (not a flat wall/sky filling entire top edge)
    top_band_h = max(4, int(round(ph_hi * 0.22)))
    top_slice = fg_bool[:top_band_h, :]
    top_frac = float(np.mean(top_slice))
    if top_frac < 0.012 or top_frac > 0.82:
        return False

    # Compute horizontal bounding center of upper foreground mass so zoom radiates naturally from the subject
    ys_t, xs_t = np.nonzero(top_slice)
    if len(xs_t) < 16:
        return False
    subj_cx = float(np.mean(xs_t))

    # Gentle dramatic upward lift + subtle 1.06x scale so crown/horns/weapon break cleanly above the panel border
    pop_scale = 1.065
    max_overhang_hi = int(round(min(ph_hi * 0.13, max(34, style.tier_gutter + 34) * scale)))
    topmost_y = int(ys_t.min())
    # Lift just enough for the subject crown/horns to protrude ~42-62px (1x scale) above top edge without exceeding page bounds
    desired_protrude_hi = max(24 * scale, min(max_overhang_hi, int(round(ph_hi * 0.075))))
    scaled_w = max(1, int(round(pw_hi * pop_scale)))
    scaled_h = max(1, int(round(ph_hi * pop_scale)))
    # Anchor horizontally around subj_cx, vertically at bottom edge minus subtle lift
    anchor_x_frac = max(0.2, min(0.8, subj_cx / max(1.0, float(pw_hi))))
    paste_x = int(round(rx_hi + subj_cx - scaled_w * anchor_x_frac))
    # Place scaled image so its bottom aligns with panel bottom, then lift upward slightly if subject top is recessed
    base_y = (ry_hi + ph_hi) - scaled_h
    extra_lift = max(0, int(round(topmost_y * pop_scale - desired_protrude_hi * 0.35)))
    extra_lift = min(extra_lift, max(0, max_overhang_hi - (ry_hi - base_y)))
    paste_y = max(10 * scale, base_y - extra_lift)
    if ry_hi - paste_y < 10 * scale:
        # Ensure we actually cross above the top border (or slanted border) cleanly
        paste_y = max(10 * scale, ry_hi - desired_protrude_hi)

    art_scaled = art_rgba.resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)
    mask_scaled = fg_mask_l.resize((scaled_w, scaled_h), Image.Resampling.BILINEAR)

    # Full-page positioned foreground & mask
    pop_art_full = Image.new("RGBA", (W_hi, H_hi), (0, 0, 0, 0))
    pop_mask_full = Image.new("L", (W_hi, H_hi), 0)
    pop_art_full.paste(art_scaled, (paste_x, paste_y))
    pop_mask_full.paste(mask_scaled, (paste_x, paste_y))

    pm_arr = np.asarray(pop_mask_full, dtype=np.uint8)
    panel_arr = np.asarray(panel_mask_full, dtype=np.uint8)

    # Restrict pop-out strictly to upper 68% of panel vertically & inside page margins horizontally
    # so the subject bursts ONLY upward out of the top frame (never bleeding over bottom panels or gutters!)
    y_cutoff = min(H_hi, ry_hi + int(round(ph_hi * 0.68)))
    margin_x_lo = max(8 * scale, int(round(style.margin * 0.45 * scale)))
    margin_x_hi = min(W_hi - 8 * scale, W_hi - int(round(style.margin * 0.45 * scale)))

    # Outside protrusion mask (pixels strictly outside panel polygon, above y_cutoff, inside page margins)
    # Harden alpha ramp so bright white-highlighted horns/hair/blades pop out 100% OPAQUE (never ghostly translucent!)
    pm_hard = np.clip((pm_arr.astype(np.float32) - 85.0) * (255.0 / 95.0), 0.0, 255.0).astype(np.uint8)
    protrude_arr = np.where(panel_arr < 128, pm_hard, 0).astype(np.uint8)
    protrude_arr[y_cutoff:, :] = 0
    protrude_arr[: 10 * scale, :] = 0
    protrude_arr[:, :margin_x_lo] = 0
    protrude_arr[:, margin_x_hi:] = 0

    protrude_px = int(np.count_nonzero(protrude_arr >= 128))
    panel_px = max(1, int(np.count_nonzero(panel_arr >= 128)))
    protrude_ratio = protrude_px / float(panel_px)
    if protrude_ratio < 0.0025 or protrude_ratio > 0.22:
        art_scaled.close()
        mask_scaled.close()
        pop_art_full.close()
        pop_mask_full.close()
        return False

    # Build combined seamless composite mask:
    # - Above panel border: full crisp 100%-opaque protruding foreground (`protrude_arr`)
    # - Inside upper panel (down to `y_cutoff` with smooth vertical fade-out): full scaled foreground
    #   so there is ZERO visual seam across the broken black border!
    comp_arr = np.maximum(
        protrude_arr.astype(np.float32),
        np.where(panel_arr >= 128, pm_hard.astype(np.float32), 0.0),
    )
    fade_y0 = ry_hi + int(round(ph_hi * 0.50))
    fade_y1 = min(H_hi, ry_hi + int(round(ph_hi * 0.72)))
    if fade_y1 > fade_y0:
        ramp = np.linspace(1.0, 0.0, fade_y1 - fade_y0, dtype=np.float32)[:, None]
        # Fade ONLY interior pixels smoothly back to panel interior while keeping outside at 0 below y_cutoff
        comp_arr[fade_y0:fade_y1, :] *= ramp
    comp_arr[fade_y1:, :] = 0.0

    # Crisp white halo knockout strictly OUTSIDE the panel polygon & right over the black border band
    # so the black panel frame cleanly breaks open around the emerging silhouette!
    halo_seed = Image.fromarray(protrude_arr, mode="L")
    halo_k = max(5, (style.border_width + 2) * scale * 2 + 1)
    if halo_k % 2 == 0:
        halo_k += 1
    halo_k = min(halo_k, 17)
    halo_mask = halo_seed.filter(ImageFilter.MaxFilter(halo_k)).filter(ImageFilter.GaussianBlur(radius=1.0 * scale))
    # Clip halo strictly outside interior (allow border break by keeping halo outside eroded panel_mask)
    inner_eroded = panel_mask_full.filter(ImageFilter.MinFilter(max(5, style.border_width * scale * 2 + 1)))
    halo_arr = np.where(np.asarray(inner_eroded, dtype=np.uint8) < 128, np.asarray(halo_mask, dtype=np.uint8), 0).astype(np.uint8)
    halo_final = Image.fromarray(halo_arr, mode="L")
    canvas_hi.paste((255, 255, 255, 255), (0, 0), halo_final)

    # Composite crisp foreground pop-out on top of broken border!
    comp_mask_im = Image.fromarray(np.clip(comp_arr, 0, 255).astype(np.uint8), mode="L")
    canvas_hi.paste(pop_art_full, (0, 0), comp_mask_im)

    art_scaled.close()
    mask_scaled.close()
    pop_art_full.close()
    pop_mask_full.close()
    halo_seed.close()
    halo_mask.close()
    inner_eroded.close()
    halo_final.close()
    comp_mask_im.close()
    return True


def _cover_crop_resize(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Backward-compatible centered cover crop helper."""
    return smart_cover_crop_resize(img, target_w, target_h, has_characters=False)


def _superellipse_points(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    n_exp: float = 2.6,
    steps: int = 80,
    wobble: float = 0.0,
) -> list[tuple[float, float]]:
    """Generate smooth manga-style superellipse contour (optionally with subtle organic emotion wobble)."""
    pts: list[tuple[float, float]] = []
    p = 2.0 / n_exp
    for i in range(steps):
        th = 2.0 * math.pi * i / steps
        ct, st = math.cos(th), math.sin(th)
        mul = 1.0 + wobble * (0.65 * math.sin(7 * th) + 0.35 * math.cos(13 * th)) if wobble > 0 else 1.0
        x = cx + rx * mul * math.copysign(abs(ct) ** p, ct)
        y = cy + ry * mul * math.copysign(abs(st) ** p, st)
        pts.append((x, y))
    return pts


def _starburst_points(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    spikes: int = 18,
    seed_text: str = "",
) -> list[tuple[float, float]]:
    """Generate an energetic hand-inked manga shout starburst with balanced isotropic spikes (no stretched spears!)."""
    h_val = int(hashlib.md5(seed_text.encode("utf-8", errors="ignore")).hexdigest()[:8], 16) if seed_text else 137
    pts: list[tuple[float, float]] = []
    total = spikes * 2
    # Use isotropic protrusion proportional to min(rx, ry) so wide horizontal & tall vertical bursts stay crisp
    base_dim = max(16.0, min(rx, ry))
    for i in range(total):
        phase = ((h_val >> (i % 16)) & 0xFF) / 255.0
        ang_shift = (phase - 0.5) * (math.pi / spikes) * 0.26
        th = 2.0 * math.pi * i / total + ang_shift
        ct, st = math.cos(th), math.sin(th)
        if i % 2 == 0:
            delta = base_dim * (0.20 + 0.16 * ((math.sin(i * 1.9 + h_val * 0.01) + 1.0) * 0.5))
        else:
            delta = -base_dim * (0.08 + 0.06 * ((math.cos(i * 2.3 + h_val * 0.02) + 1.0) * 0.5))
        pts.append((cx + (rx + delta) * ct, cy + (ry + delta) * st))
    return pts


def _cloud_points(cx: float, cy: float, rx: float, ry: float, lobes: int | None = None) -> list[tuple[float, float]]:
    """Generate a genuinely smooth outward-convex circular-arc cloud contour (ZERO jagged inward spikes!).

    Places overlapping circular puffs at equal arc-length intervals around the inner ellipse and traces
    the exact union boundary of their outward circular arcs.
    """
    # 1) Dense sample of inner guiding ellipse to measure uniform arc length
    ex_r = max(12.0, rx * 0.88)
    ey_r = max(12.0, ry * 0.88)
    dense_n = 360
    sample_pts = [
        (cx + ex_r * math.cos(2.0 * math.pi * i / dense_n), cy + ey_r * math.sin(2.0 * math.pi * i / dense_n))
        for i in range(dense_n + 1)
    ]
    cum_len = [0.0]
    for i in range(1, dense_n + 1):
        cum_len.append(cum_len[-1] + math.hypot(sample_pts[i][0] - sample_pts[i - 1][0], sample_pts[i][1] - sample_pts[i - 1][1]))
    perim = max(1.0, cum_len[-1])

    if lobes is None:
        target_chord = max(24.0, min(rx, ry) * 0.58)
        lobes = max(10, min(18, int(round(perim / target_chord))))

    # 2) Place `lobes` puff centers uniformly by arc length
    centers: list[tuple[float, float]] = []
    idx = 0
    for k in range(lobes):
        target_s = perim * k / lobes
        while idx < dense_n - 1 and cum_len[idx + 1] < target_s:
            idx += 1
        centers.append(sample_pts[idx])

    chord = perim / lobes
    puff_r = chord * 0.72  # Smooth overlapping convex billows (gentle soft dimples, zero spiky teeth)

    # 3) Compute outer intersection crease points between each consecutive pair of puff circles
    creases: list[tuple[float, float]] = []
    for k in range(lobes):
        c1 = centers[k]
        c2 = centers[(k + 1) % lobes]
        dx, dy = c2[0] - c1[0], c2[1] - c1[1]
        d = max(1e-4, math.hypot(dx, dy))
        mx, my = (c1[0] + c2[0]) * 0.5, (c1[1] + c2[1]) * 0.5
        # Outward unit normal of chord
        nx, ny = dy / d, -dx / d
        if nx * (mx - cx) + ny * (my - cy) < 0:
            nx, ny = -nx, -ny
        h_half = d * 0.5
        rad_eff = max(puff_r, h_half + 1.0)
        offset = math.sqrt(max(0.0, rad_eff * rad_eff - h_half * h_half))
        creases.append((mx + nx * offset, my + ny * offset))

    # 4) Trace smooth outward circular arc on circle k from crease[k-1] -> crease[k]
    pts: list[tuple[float, float]] = []
    arc_steps = 8
    for k in range(lobes):
        ck = centers[k]
        p_start = creases[(k - 1) % lobes]
        p_end = creases[k]
        r_start = math.hypot(p_start[0] - ck[0], p_start[1] - ck[1])
        r_end = math.hypot(p_end[0] - ck[0], p_end[1] - ck[1])
        r_arc = (r_start + r_end) * 0.5
        a0 = math.atan2(p_start[1] - ck[1], p_start[0] - ck[0])
        a1 = math.atan2(p_end[1] - ck[1], p_end[0] - ck[0])
        # Pick the arc direction that passes through the outward side (pointing away from bubble center)
        diff_ccw = (a1 - a0) % (2.0 * math.pi)
        mid_ccw = a0 + diff_ccw * 0.5
        mid_cw = a0 - (2.0 * math.pi - diff_ccw) * 0.5
        out_x, out_y = ck[0] - cx, ck[1] - cy
        dot_ccw = math.cos(mid_ccw) * out_x + math.sin(mid_ccw) * out_y
        dot_cw = math.cos(mid_cw) * out_x + math.sin(mid_cw) * out_y
        delta = diff_ccw if dot_ccw >= dot_cw else -(2.0 * math.pi - diff_ccw)
        for s in range(arc_steps):
            t = s / arc_steps
            ang = a0 + delta * t
            pts.append((ck[0] + r_arc * math.cos(ang), ck[1] + r_arc * math.sin(ang)))
    return pts


def _tokenize_cjk_atomic(line: str) -> list[str]:
    """Split line into atomic typographic units keeping `……`, `——`, double emotional punct (`？！`/`！？`/`！！`/`？？`),
    and contiguous ASCII words/model codes (`v7`, `BOSS`, `8000`, `PR3-7150`) indivisible."""
    tokens: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        if i + 1 < n and line[i : i + 2] in ("……", "——", "？！", "！？", "！！", "？？"):
            tokens.append(line[i : i + 2])
            i += 2
        elif line[i].isascii() and line[i].isalnum():
            # Keep contiguous ASCII words/numbers/model codes (e.g. BOSS, PK, v7, 8000, PR3-7150) together!
            j = i + 1
            while j < n:
                if line[j].isascii() and line[j].isalnum():
                    j += 1
                elif (line[j] in ".-_:," and j + 1 < n
                      and line[j + 1].isascii() and line[j + 1].isalnum()
                      and (line[j] not in ",:" or (line[j - 1].isdigit() and line[j + 1].isdigit()))):
                    j += 1
                else:
                    break
            if j < n and line[j] == "%":
                j += 1
            tokens.append(line[i:j])
            i = j
        else:
            tokens.append(line[i])
            i += 1
    return tokens


def _balance_vertical_tail(cols: list[str], capacity: int) -> None:
    """Move whole atoms across the last break, respecting hanging punctuation and opening quotes."""
    if len(cols) < 2:
        return
    tail = _tokenize_cjk_atomic(cols[-1])
    if sum(t[0].isalnum() for t in tail) != 1 or not any(_contains_cjk(t) and t.isalnum() for t in tail):
        return
    prev = _tokenize_cjk_atomic(cols[-2])
    best = None
    for split in range(len(prev) - 1, 0, -1):
        if prev[split][0] in _KINSOKU_NO_START or prev[split - 1] in "「『（《【〈〔":
            continue
        if sum(t[0].isalnum() for t in prev[:split]) < 2:
            break
        moved = prev[split:]
        if not any(t[0].isalnum() for t in moved):
            continue
        left, right = "".join(prev[:split]), "".join(moved + tail)
        height = _vertical_col_cells(right)
        if height > capacity:
            break
        difference = abs(_vertical_col_cells(left) - height)
        if best is None or difference < best[0]:
            best = difference, left, right
    if best is not None:
        cols[-2:] = best[1:]


def _wrap_text_columns_vertical(text: str, max_chars_per_col: int) -> list[str]:
    """Split text into balanced vertical manga columns (RTL) with Kinsoku Shori & indivisible `……`/`——`."""
    norm = normalize_cjk_punctuation(text, is_cjk=_contains_cjk(text))
    raw_lines = [ln.strip() for ln in norm.split("\n") if ln.strip()]
    cols: list[str] = []
    capacity = max(1, int(max_chars_per_col))
    for line in raw_lines:
        first = len(cols)
        tokens = _tokenize_cjk_atomic(line)
        cells = sum(_vertical_token_cells(t) for t in tokens)
        target = min(capacity, math.ceil(cells / max(1, math.ceil(cells / capacity))) + 1)
        current: list[str] = []
        used = 0.0
        for token in tokens:
            cost = _vertical_token_cells(token)
            hanging = token[0] in _KINSOKU_NO_START and token not in ("……", "——")
            if current and used + cost > target and not hanging:
                # Keep opening brackets with the following atom, closing punctuation
                # with its preceding atom. An overlong code gets its own column.
                split = len(current)
                while split and current[split - 1] in "「『（《【〈〔":
                    split -= 1
                if split:
                    cols.append("".join(current[:split]))
                    current = current[split:]
                    used = sum(_vertical_token_cells(t) for t in current)
            current.append(token)
            used += cost
        if current:
            cols.append("".join(current))
        if len(cols) - first >= 2:
            _balance_vertical_tail(cols, capacity)
    return cols or [""]


def _wrap_text_lines_horizontal(text: str, max_chars_per_line: int) -> list[str]:
    norm = normalize_cjk_punctuation(text, is_cjk=_contains_cjk(text))
    raw_lines = [ln.strip() for ln in norm.split("\n") if ln.strip()]
    lines: list[str] = []
    for line in raw_lines:
        if len(line) <= max_chars_per_line + 1:
            lines.append(line)
            continue
        tokens = _tokenize_cjk_atomic(line)
        n_lines = math.ceil(len(line) / max_chars_per_line)
        target = math.ceil(len(line) / n_lines)
        cur = ""
        sub_lines: list[str] = []
        _PAUSE_ENDS = ("……", "——", "，", "。", "！", "？", "；", "：", "、", "」", "』", "》")
        for idx, tok in enumerate(tokens):
            cur += tok
            rem_tokens = tokens[idx + 1 :]
            if not rem_tokens:
                sub_lines.append(cur.strip())
                cur = ""
            else:
                rem_len = sum(len(t) for t in rem_tokens)
                # Natural clause-pause break slightly before target (e.g. break right after `……` / `，` instead of splitting next word!)
                if (
                    len(cur) >= max(3, target - 2)
                    and any(cur.endswith(p) for p in _PAUSE_ENDS)
                    and rem_len >= 2
                    and (rem_len <= max_chars_per_line + 1 or n_lines > 2)
                ):
                    sub_lines.append(cur.strip())
                    cur = ""
                    continue
                if len(cur) >= target:
                    next_tok = rem_tokens[0]
                    if next_tok[0] in _KINSOKU_NO_START and next_tok not in ("……", "——"):
                        continue
                    if len(rem_tokens) == 1 and rem_tokens[0][0] in _KINSOKU_NO_START:
                        continue
                    # Lookahead 1-2 tokens for an imminent clause pause (prevents breaking `"婚礼，"` into `"婚\n礼，"`)
                    pause_ahead = False
                    acc_len = len(cur)
                    for look_i, lt in enumerate(rem_tokens[:2]):
                        acc_len += len(lt)
                        rem_after = rem_len - (acc_len - len(cur))
                        if acc_len <= max_chars_per_line + 2 and rem_after >= 2 and any(lt.endswith(p) for p in _PAUSE_ENDS):
                            pause_ahead = True
                            break
                    if pause_ahead:
                        continue
                    sub_lines.append(cur.strip())
                    cur = ""
        if cur.strip():
            sub_lines.append(cur.strip())

        # Post-pass 1: Kinsoku leading-punctuation fold
        merged: list[str] = []
        for ln in sub_lines:
            if merged and len(ln) == 1 and ln[0] in _KINSOKU_NO_START:
                merged[-1] += ln
            elif merged and ln and ln[0] in _KINSOKU_NO_START and not ln.startswith(("……", "——")):
                merged[-1] += ln[0]
                if len(ln) > 1:
                    merged.append(ln[1:])
            else:
                merged.append(ln)

        # Post-pass 2: Prevent single-character / punctuation-only trailing orphan line!
        if len(merged) >= 2:
            last = merged[-1]
            prev = merged[-2]
            non_punct_last = [ch for ch in last if ch not in _KINSOKU_NO_START and not ch.isspace()]
            if len(non_punct_last) <= 1 and len(last) <= 2:
                if len(prev) + len(last) <= max_chars_per_line + 2:
                    merged[-2] = prev + last
                    merged.pop()
                elif len(prev) >= 5:
                    prev_toks = _tokenize_cjk_atomic(prev)
                    if len(prev_toks) >= 2 and prev_toks[-1][0] not in _KINSOKU_NO_START:
                        moved = prev_toks.pop()
                        merged[-2] = "".join(prev_toks)
                        merged[-1] = moved + last
        lines.extend(merged)
    return lines or [""]


def _vertical_token_cells(tok: str) -> float:
    """Visual height in vertical character cells for a single atomic token."""
    if tok in ("……", "——"):
        return 2.0
    if tok in ("？！", "！？", "！！", "？？"):
        # Tate-chu-yoko (纵中横): double emotional punctuation sits side-by-side inside 1 vertical cell!
        return 1.0
    if len(tok) == 2 and tok.isascii() and tok.isalnum():
        # Tate-chu-yoko (纵中横): 2-char alphanumeric like v7, PK, 50 fits horizontally in 1 vertical cell!
        return 1.0
    if len(tok) >= 3 and tok.isascii() and tok[0].isalnum():
        # 90° clockwise rotated Latin word/number/code (e.g. BOSS, 8000, PR3-7150)
        return min(10.0, max(1.8, len(tok) * 0.64))
    return float(len(tok))


def _vertical_col_cells(col_str: str) -> float:
    return max(1.0, sum(_vertical_token_cells(t) for t in _tokenize_cjk_atomic(col_str)))


def _scaled_variant_font(
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    new_size: int,
    *,
    weight_delta: int = 0,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Create a resized copy of a FreeType/VF font while PRESERVING (and optionally boosting) its VF Weight axis!

    Avoids Pillow's `font.font_variant(size=...)` pitfall which silently resets Variable Font Weight back to 400.
    """
    target_sz = max(8, int(new_size))
    meta = _FONT_META_BY_ID.get(id(font))
    path = meta[0] if meta else (getattr(font, "path", None) if isinstance(getattr(font, "path", None), str) else None)
    base_weight = meta[1] if meta else None
    if path and os.path.isfile(path):
        if base_weight is not None or weight_delta != 0:
            eff_w = max(100, min(900, int(base_weight if base_weight is not None else 400) + int(weight_delta)))
        else:
            eff_w = None
        return resolve_font(path, [], target_sz, weight=eff_w)
    try:
        if hasattr(font, "font_variant"):
            return font.font_variant(size=target_sz)
    except Exception:
        pass
    return font


def draw_vertical_ascii_run(
    image: Image.Image, token: str, font: ImageFont.ImageFont, fill: Any,
    x: float, y: float, cell_width: float, span: float,
) -> None:
    """Use upright tate-chu-yoko for a pair, or one rotated run for longer codes."""
    # Measure actual glyph bounds, including left bearings. Fit the whole run to
    # exactly the span used by the wrapping and shell-measurement passes.
    left, top, right, bottom = font.getbbox(token)
    glyph = Image.new("RGBA", (max(1, right - left + 4), max(1, bottom - top + 4)))
    ImageDraw.Draw(glyph).text((2 - left, 2 - top), token, font=font, fill=fill)
    if len(token) > 2:
        glyph = glyph.transpose(Image.Transpose.ROTATE_270)
    glyph.thumbnail((max(1, round(cell_width * 0.96)), max(1, round(span * 0.96))), Image.Resampling.LANCZOS)
    origin = (round(x - glyph.width / 2), round(y - glyph.height / 2))
    if image.mode == "RGBA":
        image.alpha_composite(glyph, origin)
    else:
        image.paste(glyph, origin, glyph)


def _draw_vertical_text_block(
    overlay_layer: Image.Image,
    draw: ImageDraw.ImageDraw,
    cols: list[str],
    cx: float,
    cy: float,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    font_size: int,
    fill: tuple[int, int, int, int],
) -> None:
    """Draw authentic publication-grade CJK vertical columns (RTL):
    - `……` rendered as 6 crisp centered vertical dots (GB/T 15834)
    - `——` rendered as a single continuous unbroken vertical stroke
    - 2-char ASCII alphanumeric (`v7`, `PK`, `50`) rendered horizontally side-by-side via Tate-chu-yoko (纵中横)
    - 3+ char ASCII words (`BOSS`, `PR3`, `8000`) rotated 90° clockwise smoothly along the vertical column axis
    - `「」『』（）《》【】` cleanly rotated 90° clockwise centered on the column axis
    """
    col_step = font_size * 1.32
    char_step = font_size * 1.09
    n_cols = len(cols)
    total_w = (n_cols - 1) * col_step + font_size
    max_cells = max(_vertical_col_cells(c) for c in cols)
    total_h = max_cells * char_step

    right_x = cx + total_w / 2.0 - font_size / 2.0
    top_y = cy - total_h / 2.0

    tcy_font = _scaled_variant_font(font, int(round(font_size * 0.72)), weight_delta=40)
    rot_word_font = _scaled_variant_font(font, int(round(font_size * 0.84)), weight_delta=100)

    for col_idx, col_str in enumerate(cols):
        x_center = right_x - col_idx * col_step
        row_pos = 0.0
        for tok in _tokenize_cjk_atomic(col_str):
            # 1) Double ellipsis `……` -> 6 evenly spaced centered vertical dots!
            if tok == "……":
                y0 = top_y + row_pos * char_step + font_size * 0.22
                y1 = top_y + (row_pos + 2.0) * char_step - font_size * 0.16
                r_dot = max(1.4, font_size * 0.068)
                for d_idx in range(6):
                    yd = y0 + (y1 - y0) * (d_idx / 5.0)
                    draw.ellipse([x_center - r_dot, yd - r_dot, x_center + r_dot, yd + r_dot], fill=fill)
                row_pos += 2.0
                continue

            # 2) Single ellipsis `…` -> 3 centered vertical dots
            if tok == "…":
                y0 = top_y + row_pos * char_step + font_size * 0.22
                y1 = top_y + (row_pos + 1.0) * char_step - font_size * 0.16
                r_dot = max(1.4, font_size * 0.068)
                for d_idx in range(3):
                    yd = y0 + (y1 - y0) * (d_idx / 2.0)
                    draw.ellipse([x_center - r_dot, yd - r_dot, x_center + r_dot, yd + r_dot], fill=fill)
                row_pos += 1.0
                continue

            # 3) Double em-dash `——` -> ONE seamless continuous centered vertical line (zero gap!)
            if tok == "——":
                y0 = top_y + row_pos * char_step + font_size * 0.14
                y1 = top_y + (row_pos + 2.0) * char_step - font_size * 0.10
                lw = max(2, int(round(font_size * 0.072)))
                draw.line([(x_center, y0), (x_center, y1)], fill=fill, width=lw)
                row_pos += 2.0
                continue

            # 4) Single em-dash `—` -> centered vertical stroke
            if tok in ("—", "－"):
                y0 = top_y + row_pos * char_step + font_size * 0.14
                y1 = top_y + (row_pos + 1.0) * char_step - font_size * 0.10
                lw = max(2, int(round(font_size * 0.072)))
                draw.line([(x_center, y0), (x_center, y1)], fill=fill, width=lw)
                row_pos += 1.0
                continue

            # 5) 2-char ASCII alphanumeric OR double emotional punct (`？！`/`！？`/`！！`/`？？`) -> Tate-chu-yoko (纵中横)!
            if tok in ("？！", "！？", "！！", "？？"):
                y_center = top_y + row_pos * char_step + font_size * 0.52
                off_x = font_size * 0.23
                draw.text((x_center - off_x, y_center), tok[0], font=tcy_font, fill=fill, anchor="mm")
                draw.text((x_center + off_x, y_center), tok[1], font=tcy_font, fill=fill, anchor="mm")
                row_pos += 1.0
                continue

            if len(tok) >= 2 and tok.isascii() and tok[0].isalnum():
                cells = _vertical_token_cells(tok)
                draw_vertical_ascii_run(
                    overlay_layer, tok, tcy_font if len(tok) == 2 else rot_word_font,
                    fill, x_center, top_y + (row_pos + cells * 0.5) * char_step,
                    font_size, cells * char_step,
                )
                row_pos += cells
                continue

            ch = tok
            y_center = top_y + row_pos * char_step + font_size * 0.52
            if ch in _VERTICAL_ROTATE_90_CHARS:
                tile_sz = int(font_size * 1.6)
                tile = Image.new("RGBA", (tile_sz, tile_sz), (0, 0, 0, 0))
                td = ImageDraw.Draw(tile)
                td.text((tile_sz / 2.0, tile_sz / 2.0), ch, font=font, fill=fill, anchor="mm")
                rot = tile.rotate(-90, resample=Image.Resampling.BICUBIC)
                bbox = rot.getbbox()
                if bbox:
                    crop = rot.crop(bbox)
                    cw_g, ch_g = crop.size
                    dy_b = font_size * 0.10 if ch in "「『（《【(" else (-font_size * 0.10 if ch in "」』）》】)" else 0.0)
                    overlay_layer.alpha_composite(
                        crop,
                        (int(round(x_center - cw_g / 2.0)), int(round(y_center - ch_g / 2.0 + dy_b))),
                    )
                else:
                    overlay_layer.alpha_composite(rot, (int(round(x_center - tile_sz / 2.0)), int(round(y_center - tile_sz / 2.0))))
            else:
                dx = font_size * 0.25 if ch in _OFFSET_TOP_RIGHT_PUNCT else 0.0
                dy = -font_size * 0.22 if ch in _OFFSET_TOP_RIGHT_PUNCT else 0.0
                draw.text((x_center + dx, y_center + dy), ch, font=font, fill=fill, anchor="mm")
            row_pos += 1.0


def _draw_horizontal_text_block(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    cx: float,
    cy: float,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    font_size: int,
    fill: tuple[int, int, int, int],
) -> None:
    line_step = font_size * 1.36
    total_h = len(lines) * line_step
    start_y = cy - total_h / 2.0 + line_step / 2.0
    for i, ln in enumerate(lines):
        draw.text((cx, start_y + i * line_step), ln, font=font, fill=fill, anchor="mm")


def _bubble_boundary_distance(
    ux: float,
    uy: float,
    half_w: float,
    half_h: float,
    kind: BubbleKind,
) -> float:
    """Exact ray distance from bubble center `(0, 0)` along unit vector `(ux, uy)` to the real contour edge."""
    if kind in (BubbleKind.SYSTEM_UI, BubbleKind.NARRATION):
        dx = half_w / max(abs(ux), 1e-6)
        dy = half_h / max(abs(uy), 1e-6)
        return min(dx, dy)
    if kind == BubbleKind.SHOUT:
        # Anchor onto the inner starburst ring (~0.90x) so tail emerges solidly from the burst
        return 0.90 / max(1e-6, math.hypot(ux / max(half_w, 1.0), uy / max(half_h, 1.0)))
    if kind == BubbleKind.THOUGHT:
        return 1.04 / max(1e-6, math.hypot(ux / max(half_w, 1.0), uy / max(half_h, 1.0)))
    # Superellipse `|x/a|^2.6 + |y/b|^2.6 = 1`
    val = (abs(ux) / max(half_w, 1.0)) ** 2.6 + (abs(uy) / max(half_h, 1.0)) ** 2.6
    return val ** (-1.0 / 2.6) if val > 1e-12 else min(half_w, half_h)


def _clamp_rect_tail_anchor(
    cx: float,
    cy: float,
    half_w: float,
    half_h: float,
    ux: float,
    uy: float,
    base_hw: float,
    corner_pad: float,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Compute exact anchor edge point `(ex, ey)`, outward normal `(nx, ny)`, and clamped base `(b1, b2)` on a rectangle."""
    tx = half_w / max(abs(ux), 1e-6)
    ty = half_h / max(abs(uy), 1e-6)
    if tx < ty:
        # Hits vertical side (left or right)
        sx = 1.0 if ux >= 0 else -1.0
        ex = cx + sx * half_w
        ey = cy + uy * tx
        max_y = max(0.0, half_h - corner_pad - base_hw)
        ey = max(cy - max_y, min(cy + max_y, ey))
        nx, ny = sx, 0.0
        b1 = (ex, ey - base_hw)
        b2 = (ex, ey + base_hw)
    else:
        # Hits horizontal side (top or bottom)
        sy = 1.0 if uy >= 0 else -1.0
        ey = cy + sy * half_h
        ex = cx + ux * ty
        max_x = max(0.0, half_w - corner_pad - base_hw)
        ex = max(cx - max_x, min(cx + max_x, ex))
        nx, ny = 0.0, sy
        b1 = (ex - base_hw, ey)
        b2 = (ex + base_hw, ey)
    return (ex, ey), (nx, ny), b1, b2


def _build_curved_tail_geometry(
    cx: float,
    cy: float,
    half_w: float,
    half_h: float,
    tx: float,
    ty: float,
    scale: int,
    kind: BubbleKind,
    border_w: int,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]] | None:
    """Build boundary-anchored curved tapered tail `(fill_polygon, open_stroke_polyline)`."""
    vx, vy = tx - cx, ty - cy
    dist = math.hypot(vx, vy)
    if dist < 1e-3:
        return None
    ux, uy = vx / dist, vy / dist
    edge_dist = _bubble_boundary_distance(ux, uy, half_w, half_h, kind)
    out_dist = dist - edge_dist
    if out_dist <= 8.0 * scale:
        return None

    tip_out = min(out_dist * 0.58, 52.0 * scale)
    tip_out = max(tip_out, min(out_dist * 0.78, 20.0 * scale))
    ex, ey = cx + ux * edge_dist, cy + uy * edge_dist
    px_v, py_v = -uy, ux
    base_hw = min(13.0 * scale, min(half_w, half_h) * 0.21)
    if kind == BubbleKind.WHISPER:
        base_hw *= 0.72
        tip_out *= 0.82

    # Base points sit right on the contour boundary; inner lip overlaps border cleanly to open mouth
    b1 = (ex + px_v * base_hw, ey + py_v * base_hw)
    b2 = (ex - px_v * base_hw, ey - py_v * base_hw)
    in_depth = max(border_w * 1.4, 5.0 * scale)
    b1_in = (b1[0] - ux * in_depth, b1[1] - uy * in_depth)
    b2_in = (b2[0] - ux * in_depth, b2[1] - uy * in_depth)

    tip = (ex + ux * tip_out, ey + uy * tip_out)
    bow = min(15.0 * scale, tip_out * 0.22) * (1.0 if vx >= 0 else -1.0)
    ctrl1 = ((b1[0] + tip[0]) * 0.5 + px_v * bow, (b1[1] + tip[1]) * 0.5 + py_v * bow)
    ctrl2 = ((b2[0] + tip[0]) * 0.5 + px_v * (bow * 0.45), (b2[1] + tip[1]) * 0.5 + py_v * (bow * 0.45))

    def _qbez(p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float], n: int = 10) -> list[tuple[float, float]]:
        return [
            (
                (1 - i / n) ** 2 * p0[0] + 2 * (1 - i / n) * (i / n) * p1[0] + (i / n) ** 2 * p2[0],
                (1 - i / n) ** 2 * p0[1] + 2 * (1 - i / n) * (i / n) * p1[1] + (i / n) ** 2 * p2[1],
            )
            for i in range(n + 1)
        ]

    edge1 = _qbez(b1, ctrl1, tip, 10)
    edge2 = _qbez(tip, ctrl2, b2, 10)[1:]
    stroke_poly = edge1 + edge2
    fill_poly = [b1_in] + stroke_poly + [b2_in]
    return fill_poly, stroke_poly


def _build_electric_tail_geometry(
    cx: float,
    cy: float,
    half_w: float,
    half_h: float,
    tx: float,
    ty: float,
    scale: int,
    kind: BubbleKind,
    border_w: int,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]] | None:
    """Build seamless boundary-anchored lightning-bolt tail `(fill_polygon, open_stroke_polyline)`.

    Anchors strictly on the bubble's real outer contour (so the lightning bolt NEVER detaches into a
    floating `/` or gets swallowed by the rectangular frame!).
    """
    vx, vy = tx - cx, ty - cy
    dist = math.hypot(vx, vy)
    if dist < 1e-3:
        return None
    ux, uy = vx / dist, vy / dist
    edge_dist = _bubble_boundary_distance(ux, uy, half_w, half_h, kind)
    out_dist = dist - edge_dist
    if out_dist <= 8.0 * scale:
        return None

    tip_out = min(out_dist * 0.58, 56.0 * scale)
    tip_out = max(tip_out, min(out_dist * 0.78, 24.0 * scale))
    base_hw = min(10.5 * scale, min(half_w, half_h) * 0.17)

    if kind == BubbleKind.SYSTEM_UI:
        (ex, ey), (nx, ny), b1, b2 = _clamp_rect_tail_anchor(
            cx, cy, half_w, half_h, ux, uy, base_hw, corner_pad=10.0 * scale
        )
        rvx, rvy = tx - ex, ty - ey
        rdist = max(1e-4, math.hypot(rvx, rvy))
        dux, duy = rvx / rdist, rvy / rdist
        px_v, py_v = -duy, dux
        if (b1[0] - ex) * px_v + (b1[1] - ey) * py_v < 0:
            b1, b2 = b2, b1
        in_depth = min(4.2 * scale, max(border_w * 0.95, 2.5 * scale))
        b1_in = (b1[0] - nx * in_depth, b1[1] - ny * in_depth)
        b2_in = (b2[0] - nx * in_depth, b2[1] - ny * in_depth)
    else:
        ex, ey = cx + ux * edge_dist, cy + uy * edge_dist
        dux, duy = ux, uy
        px_v, py_v = -duy, dux
        b1 = (ex + px_v * base_hw, ey + py_v * base_hw)
        b2 = (ex - px_v * base_hw, ey - py_v * base_hw)
        in_depth = max(border_w * 1.4, 5.0 * scale)
        b1_in = (b1[0] - dux * in_depth, b1[1] - duy * in_depth)
        b2_in = (b2[0] - dux * in_depth, b2[1] - duy * in_depth)

    # Strictly monotone-t non-self-intersecting S-bolt lightning polygon (guaranteed clean at every angle!)
    zig = min(9.0 * scale, tip_out * 0.22)
    tip = (ex + dux * tip_out, ey + duy * tip_out)
    # Left wall: t = 0.0 -> 0.36 -> 0.54 -> 1.0 (strictly above centerline)
    k1 = (
        ex + dux * (tip_out * 0.36) + px_v * (zig + base_hw * 0.62),
        ey + duy * (tip_out * 0.36) + py_v * (zig + base_hw * 0.62),
    )
    k2 = (
        ex + dux * (tip_out * 0.54) + px_v * (-zig * 0.45 + base_hw * 0.44),
        ey + duy * (tip_out * 0.54) + py_v * (-zig * 0.45 + base_hw * 0.44),
    )
    # Right wall: t = 1.0 -> 0.60 -> 0.42 -> 0.0 (strictly below centerline)
    k3 = (
        ex + dux * (tip_out * 0.60) + px_v * (-zig * 0.45 - base_hw * 0.38),
        ey + duy * (tip_out * 0.60) + py_v * (-zig * 0.45 - base_hw * 0.38),
    )
    k4 = (
        ex + dux * (tip_out * 0.42) + px_v * (zig - base_hw * 0.56),
        ey + duy * (tip_out * 0.42) + py_v * (zig - base_hw * 0.56),
    )
    stroke_poly = [b1, k1, k2, tip, k3, k4, b2]
    fill_poly = [b1_in] + stroke_poly + [b2_in]
    return fill_poly, stroke_poly


def _measure_bubble_box(
    draw: ImageDraw.ImageDraw,
    panel: PanelSpec,
    item: TextOverlay,
    style: StyleSpec,
    scale: int,
) -> dict[str, Any]:
    """Measure font size, wrapped lines/cols, pixel width/height, and clamped center for a bubble."""
    px, py, pw, ph = panel.rect
    cx = (px + pw * item.pos[0]) * scale
    cy = (py + ph * item.pos[1]) * scale

    # Allow SYSTEM_UI to follow page text_orientation (vertical double-line box in RTL vertical manga!)
    orient = item.orientation or style.text_orientation
    if item.kind == BubbleKind.TITLE and item.orientation is None:
        orient = TextOrientation.HORIZONTAL

    page_scale = style.page_width / 1240.0
    if item.font_size:
        fs = int(round(item.font_size * scale))
    elif item.kind == BubbleKind.TITLE:
        fs = int(round(68 * page_scale * scale))
    elif item.kind == BubbleKind.SFX:
        fs = int(round(56 * page_scale * scale))
    elif item.kind == BubbleKind.NARRATION:
        fs = int(round(23 * page_scale * scale))
    elif item.kind == BubbleKind.SYSTEM_UI:
        fs = int(round(23 * page_scale * scale))
    elif item.kind == BubbleKind.SHOUT:
        fs = int(round(29 * page_scale * scale))
    elif item.kind == BubbleKind.WHISPER:
        fs = int(round(21 * page_scale * scale))
    else:
        fs = int(round(25 * page_scale * scale))

    custom_font, font_list, vf_weight = _font_spec_for_kind(item.kind, style)

    max_bw = min(pw * scale * 0.50, style.page_width * scale * 0.36)
    max_bh = min(ph * scale * 0.64, style.page_height * scale * 0.35)
    is_cover_obi = panel.role == PanelRole.COVER and item.kind == BubbleKind.NARRATION
    if is_cover_obi:
        # Refined magazine cover obi strip: max width <= 74% page width, safe bottom band!
        orient = TextOrientation.HORIZONTAL
        max_bw = min(pw * scale * 0.74, style.page_width * scale * 0.74)
        max_bh = min(ph * scale * 0.14, style.page_height * scale * 0.14)
    elif item.kind in (BubbleKind.NARRATION, BubbleKind.SYSTEM_UI):
        max_bw = min(pw * scale * 0.78, style.page_width * scale * 0.44)
        max_bh = min(ph * scale * 0.72, style.page_height * scale * 0.42)

    cols: list[str] = []
    lines: list[str] = []
    font = resolve_font(custom_font, font_list, fs, weight=vf_weight)
    bw = bh = float(fs * 3)
    while True:
        font = resolve_font(custom_font, font_list, fs, weight=vf_weight)
        if orient == TextOrientation.VERTICAL:
            max_chars_col = max(5, min(12, int(max_bh / (fs * 1.22))))
            cols = _wrap_text_columns_vertical(item.text, max_chars_col)
            text_w = (len(cols) - 1) * (fs * 1.32) + fs
            text_h = max(_vertical_col_cells(c) for c in cols) * (fs * 1.09)
            pad_x = fs * (1.05 if item.kind in (BubbleKind.NARRATION, BubbleKind.SYSTEM_UI) else 1.14)
            pad_y = fs * (0.95 if item.kind in (BubbleKind.NARRATION, BubbleKind.SYSTEM_UI) else 1.14)
        else:
            max_chars_line = max(7, min(18, int(max_bw / (fs * 1.02))))
            lines = _wrap_text_lines_horizontal(item.text, max_chars_line)
            widths = [draw.textbbox((0, 0), ln, font=font)[2] for ln in lines]
            text_w = max(widths) if widths else fs * 3
            text_h = len(lines) * (fs * 1.36)
            pad_x = fs * 1.05
            pad_y = fs * 0.88

        # Give jagged SHOUT starbursts +8% extra internal breathing margin so trailing `！？` stays airy inside spikes!
        if item.kind == BubbleKind.SHOUT:
            pad_x *= 1.08
            pad_y *= 1.08

        bw = text_w + pad_x * 2
        bh = text_h + pad_y * 2
        # Never report a smaller fs than the font and bounds actually measured.
        if (bw <= max_bw * 1.1 and bh <= max_bh * 1.1) or fs <= 7 * scale:
            break
        fs = max(7 * scale, int(fs * 0.9))

    outer_mult = 1.24 if item.kind == BubbleKind.SHOUT else (1.14 if item.kind == BubbleKind.THOUGHT else 1.03)
    margin_in = max(16, style.border_width * 4) * scale
    half_w, half_h = bw / 2.0, bh / 2.0
    clamp_hw, clamp_hh = half_w * outer_mult, half_h * outer_mult

    if panel.polygon and len(panel.polygon) >= 3:
        poly_hi = [(pt[0] * scale, pt[1] * scale) for pt in panel.polygon]
    else:
        poly_hi = [
            (float(px * scale), float(py * scale)),
            (float((px + pw) * scale), float(py * scale)),
            (float((px + pw) * scale), float((py + ph) * scale)),
            (float(px * scale), float((py + ph) * scale)),
        ]

    # Clamp cleanly inside TRUE polygon (handles slanted/trapezoidal borders without clipping top/side edges!)
    cx, cy = clamp_box_inside_polygon(cx, cy, clamp_hw, clamp_hh, poly_hi, margin_in)

    min_cx = float(px * scale) + clamp_hw + margin_in
    max_cx = float((px + pw) * scale) - clamp_hw - margin_in
    min_cy = float(py * scale) + clamp_hh + margin_in
    max_cy = float((py + ph) * scale) - clamp_hh - margin_in

    return {
        "item": item,
        "cx": cx,
        "cy": cy,
        "half_w": half_w,
        "half_h": half_h,
        "clamp_hw": clamp_hw,
        "clamp_hh": clamp_hh,
        "min_cx": min_cx,
        "max_cx": max_cx,
        "min_cy": min_cy,
        "max_cy": max_cy,
        "poly_hi": poly_hi,
        "margin_in": margin_in,
        "fs": fs,
        "font": font,
        "orient": orient,
        "cols": cols,
        "lines": lines,
    }


def _resolve_panel_bubble_collisions(
    boxes: list[dict[str, Any]],
    scale: int,
    reading_direction: ReadingDirection = ReadingDirection.RTL,
) -> None:
    """Deterministically separate overlapping bubbles inside the same panel while staying strictly inside
    the panel polygon AND preserving RTL/LTR `reading_order` when pushing horizontally!"""
    if len(boxes) < 2:
        return
    pad = 12.0 * scale
    for _ in range(8):
        moved = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                dx = float(b["cx"]) - float(a["cx"])
                dy = float(b["cy"]) - float(a["cy"])
                req_x = float(a["clamp_hw"]) + float(b["clamp_hw"]) + pad
                req_y = float(a["clamp_hh"]) + float(b["clamp_hh"]) + pad
                ox = req_x - abs(dx)
                oy = req_y - abs(dy)
                if ox > 0 and oy > 0:
                    moved = True
                    if ox < oy:
                        ord_a = int(getattr(a["item"], "reading_order", 0))
                        ord_b = int(getattr(b["item"], "reading_order", 0))
                        if ord_a != ord_b:
                            # Earlier bubble pushes RIGHT in RTL (+1 for earlier, -1 for later), LEFT in LTR!
                            earlier, later = (a, b) if ord_a < ord_b else (b, a)
                            sign = 1.0 if reading_direction == ReadingDirection.RTL else -1.0
                            # Ensure separation moves them strictly into valid RTL/LTR side ordering
                            cur_sep = sign * (float(earlier["cx"]) - float(later["cx"]))
                            needed = max(ox, req_x - cur_sep)
                            half_shift = needed * 0.52
                            earlier["cx"] = float(earlier["cx"]) + sign * half_shift
                            later["cx"] = float(later["cx"]) - sign * half_shift
                        else:
                            push = ox * 0.52 * (1.0 if dx >= 0 else -1.0)
                            a["cx"] = float(a["cx"]) - push
                            b["cx"] = float(b["cx"]) + push
                    else:
                        push = oy * 0.52 * (1.0 if dy >= 0 else -1.0)
                        a["cy"] = float(a["cy"]) - push
                        b["cy"] = float(b["cy"]) + push
                    for box in (a, b):
                        poly_hi = box.get("poly_hi")
                        if poly_hi:
                            ncx, ncy = clamp_box_inside_polygon(
                                float(box["cx"]),
                                float(box["cy"]),
                                float(box["clamp_hw"]),
                                float(box["clamp_hh"]),
                                poly_hi,
                                float(box.get("margin_in", 16 * scale)),
                            )
                            box["cx"], box["cy"] = ncx, ncy
                        else:
                            if float(box["min_cx"]) < float(box["max_cx"]):
                                box["cx"] = max(float(box["min_cx"]), min(float(box["max_cx"]), float(box["cx"])))
                            if float(box["min_cy"]) < float(box["max_cy"]):
                                box["cy"] = max(float(box["min_cy"]), min(float(box["max_cy"]), float(box["cy"])))
        if not moved:
            break


def _render_sfx_image(
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fs: int,
    inverted: bool,
) -> Image.Image:
    """Render tightly kerned, publication-bold comic SFX onto an RGBA image:
    - Normalizes `!!`/`!?` to bold full-width comic `！！`/`！？` with visual width reinforcement (never skinny half-width!).
    - Replaces horizontal `——` / `—` with a full-bodied calligraphic brush speed-line matching 900-weight CJK strokes.
    """
    is_cjk_sfx = _contains_cjk(text) or bool(re.search(r"[！？—]", text or ""))
    norm = normalize_cjk_punctuation(text, is_cjk=is_cjk_sfx)
    if is_cjk_sfx:
        norm = sanitize_cjk_sfx(norm)
    raw_tokens = _tokenize_cjk_atomic(norm)
    # In SFX, kern every individual exclamation/question mark tightly by its ink bbox (never leave huge full-width gaps!)
    tokens: list[str] = []
    for tk in raw_tokens:
        if tk in ("！！", "？！", "！？", "？？"):
            tokens.extend(list(tk))
        else:
            tokens.append(tk)

    fill_c = (255, 255, 255, 255) if inverted else (14, 14, 14, 255)
    halo_c = (14, 14, 14, 255) if inverted else (255, 255, 255, 255)
    outer_w = max(5, int(fs * 0.16))
    inner_w = max(2, int(fs * 0.06))
    shadow_off = max(2, int(fs * 0.045))
    punct_bold_w = max(1, int(round(fs * 0.032)))

    scratch = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    sd = ImageDraw.Draw(scratch)

    # Measure each token's TRUE PAINTED INK pixel bbox (eliminates excess full-width sidebearing while keeping punchy `！`/`？`!)
    items: list[dict[str, Any]] = []
    cur_x = 0.0
    max_h = float(fs * 1.18)
    tile_sz = max(32, int(fs * 2.4))
    origin_off = int(fs * 0.60)
    for idx, tok in enumerate(tokens):
        if tok in ("——", "—"):
            dash_len = fs * (1.42 if tok == "——" else 0.82)
            gap = fs * 0.08 if idx > 0 else 0.0
            cur_x += gap
            items.append({"kind": "dash", "x": cur_x, "w": dash_len})
            cur_x += dash_len
            continue
        is_emph_punct = tok in ("！", "？")
        probe = Image.new("L", (tile_sz, tile_sz), 0)
        ImageDraw.Draw(probe).text(
            (origin_off, origin_off),
            tok,
            font=font,
            fill=255,
            stroke_width=punct_bold_w if is_emph_punct else 0,
            stroke_fill=255,
        )
        ink_bb = probe.getbbox()
        if ink_bb:
            bb = (ink_bb[0] - origin_off, ink_bb[1] - origin_off, ink_bb[2] - origin_off, ink_bb[3] - origin_off)
        else:
            bb = sd.textbbox((0, 0), tok, font=font)
        gw = max(1, bb[2] - bb[0])
        gh = max(1, bb[3] - bb[1])
        # Visually widen skinny sans-serif `！`/`？` so double `！！`/`！？` look bold and full-bodied!
        width_boost = 1.24 if is_emph_punct else 1.0
        eff_gw = int(round(gw * width_boost))
        max_h = max(max_h, float(gh))
        if idx > 0:
            prev_tok = tokens[idx - 1]
            if is_emph_punct:
                gap = fs * (0.12 if prev_tok in ("！", "？") else 0.11)
            else:
                gap = fs * 0.065
            cur_x += gap
        dy_jitter = (fs * 0.025) * (1 if idx % 2 == 0 else -1) if not is_emph_punct else 0.0
        items.append(
            {
                "kind": "glyph",
                "tok": tok,
                "x": cur_x,
                "bb": bb,
                "w": eff_gw,
                "raw_w": gw,
                "h": gh,
                "dy": dy_jitter,
                "is_punct": is_emph_punct,
            }
        )
        cur_x += eff_gw

    pad = int(fs * 0.46)
    canvas_w = max(16, int(math.ceil(cur_x)) + pad * 2)
    canvas_h = max(16, int(math.ceil(max_h)) + pad * 2)
    tmp = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    td = ImageDraw.Draw(tmp)
    mid_y = canvas_h * 0.50

    def _build_widened_punct_layers(tok_ch: str, raw_w: int, target_w: int, raw_h: int) -> tuple[Image.Image, Image.Image]:
        """Render bold widened `！`/`？` halo + ink tiles so widened punctuation stays razor-sharp."""
        pad_t = outer_w + punct_bold_w + 8
        tw = max(16, raw_w + pad_t * 2)
        th = max(16, raw_h + pad_t * 2)
        halo_tile = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        ink_tile = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        hd = ImageDraw.Draw(halo_tile)
        ikd = ImageDraw.Draw(ink_tile)
        # Re-anchor cleanly using origin_off inside tile
        tmp_p = Image.new("L", (tile_sz, tile_sz), 0)
        ImageDraw.Draw(tmp_p).text(
            (origin_off, origin_off), tok_ch, font=font, fill=255, stroke_width=punct_bold_w, stroke_fill=255
        )
        tbb = tmp_p.getbbox() or (origin_off, origin_off, origin_off + raw_w, origin_off + raw_h)
        ox = pad_t - (tbb[0] - origin_off)
        oy = pad_t - (tbb[1] - origin_off)
        hd.text((ox, oy), tok_ch, font=font, fill=halo_c, stroke_width=outer_w + punct_bold_w, stroke_fill=halo_c)
        ikd.text((ox, oy), tok_ch, font=font, fill=fill_c, stroke_width=punct_bold_w, stroke_fill=fill_c)
        new_tw = max(16, int(round(tw * (target_w / max(1, raw_w)))))
        halo_wide = halo_tile.resize((new_tw, th), Image.Resampling.LANCZOS)
        ink_wide = ink_tile.resize((new_tw, th), Image.Resampling.LANCZOS)
        return halo_wide, ink_wide

    punct_cache: dict[int, tuple[Image.Image, Image.Image]] = {}

    # Pass 1: Crisp outer white halo + slight comic drop silhouette
    for idx_it, it in enumerate(items):
        if it["kind"] == "dash":
            x0 = pad + it["x"]
            xm = x0 + it["w"] * 0.62
            x1 = x0 + it["w"]
            # Full-bodied brush stroke matching 900-weight CJK strokes (zero skinny toothpick dash!)
            h0 = fs * 0.145
            hm = fs * 0.112
            h1 = max(2.2, fs * 0.038)
            lift = -fs * 0.014
            poly_halo = [
                (x0 - outer_w * 0.72, mid_y - h0 - outer_w * 0.85),
                (xm, mid_y - hm - outer_w * 0.82),
                (x1 + outer_w * 0.85, mid_y + lift - h1 - outer_w * 0.65),
                (x1 + outer_w * 0.95, mid_y + lift),
                (x1 + outer_w * 0.85, mid_y + lift + h1 + outer_w * 0.65),
                (xm, mid_y + hm + outer_w * 0.82),
                (x0 - outer_w * 0.72, mid_y + h0 + outer_w * 0.85),
            ]
            td.polygon(poly_halo, fill=halo_c)
        elif it["is_punct"]:
            h_tile, i_tile = _build_widened_punct_layers(it["tok"], it["raw_w"], it["w"], it["h"])
            punct_cache[idx_it] = (h_tile, i_tile)
            px_c = int(round(pad + it["x"] + it["w"] * 0.5 - h_tile.width * 0.5))
            py_c = int(round(mid_y - h_tile.height * 0.5 + it["dy"]))
            tmp.alpha_composite(h_tile, (px_c + shadow_off, py_c + shadow_off))
            tmp.alpha_composite(h_tile, (px_c, py_c))
        else:
            bb = it["bb"]
            gx = pad + it["x"] - bb[0]
            gy = mid_y - it["h"] * 0.5 - bb[1] + it["dy"]
            td.text(
                (gx + shadow_off, gy + shadow_off),
                it["tok"],
                font=font,
                fill=halo_c,
                stroke_width=outer_w,
                stroke_fill=halo_c,
            )
            td.text(
                (gx, gy),
                it["tok"],
                font=font,
                fill=halo_c,
                stroke_width=outer_w,
                stroke_fill=halo_c,
            )

    # Pass 2: Crisp main ink fill + bold tapered brush speed-stroke
    for idx_it, it in enumerate(items):
        if it["kind"] == "dash":
            x0 = pad + it["x"]
            xm = x0 + it["w"] * 0.62
            x1 = x0 + it["w"]
            h0 = fs * 0.135
            hm = fs * 0.105
            h1 = max(2.0, fs * 0.032)
            lift = -fs * 0.014
            poly_ink = [
                (x0, mid_y - h0),
                (xm, mid_y - hm),
                (x1, mid_y + lift - h1),
                (x1 + fs * 0.08, mid_y + lift),
                (x1, mid_y + lift + h1),
                (xm, mid_y + hm),
                (x0, mid_y + h0),
            ]
            td.polygon(poly_ink, fill=fill_c)
        elif it["is_punct"]:
            _h_tile, i_tile = punct_cache[idx_it]
            px_c = int(round(pad + it["x"] + it["w"] * 0.5 - i_tile.width * 0.5))
            py_c = int(round(mid_y - i_tile.height * 0.5 + it["dy"]))
            tmp.alpha_composite(i_tile, (px_c, py_c))
        else:
            bb = it["bb"]
            gx = pad + it["x"] - bb[0]
            gy = mid_y - it["h"] * 0.5 - bb[1] + it["dy"]
            td.text(
                (gx, gy),
                it["tok"],
                font=font,
                fill=fill_c,
                stroke_width=inner_w,
                stroke_fill=halo_c,
            )

    crop_bb = tmp.getbbox()
    return tmp.crop(crop_bb) if crop_bb else tmp


TITLE_BAND = 0.17


def reserve_title_band(art: Image.Image, size: tuple[int, int], *, bottom: bool = False) -> Image.Image:
    """Keep every pixel of the illustration outside the lettering strip, even for a high face."""
    w, h = size
    band = round(h * TITLE_BAND)
    fitted = ImageOps.contain(art, (w, max(1, h - band)), Image.Resampling.LANCZOS)
    page = Image.new(art.mode, size, "white")
    page.paste(fitted, ((w - fitted.width) // 2, (0 if bottom else band) + (h - band - fitted.height) // 2))
    return page


def _render_cover_title(
    overlay_layer: Image.Image,
    panel: PanelSpec,
    item: TextOverlay,
    style: StyleSpec,
    scale: int,
) -> None:
    """Render magazine-grade literary serif cover title (staggered editorial layout + soft atmospheric shadow)."""
    px, py, pw, ph = panel.rect
    cx = (px + pw * item.pos[0]) * scale
    cy = (py + ph * item.pos[1]) * scale
    page_scale = style.page_width / 1240.0
    fs = int(round((item.font_size or (70 * page_scale)) * scale))
    custom_font, font_list, vf_weight = _font_spec_for_kind(BubbleKind.TITLE, style)
    orient = item.orientation or TextOrientation.HORIZONTAL

    norm_text = normalize_cjk_punctuation(item.text, is_cjk=_contains_cjk(item.text))
    tlines = [ln.strip() for ln in norm_text.split("\n") if ln.strip()] or [norm_text]

    # Bottom cover tagline / pull-quote (`pos.y >= 0.65`) -> sleek translucent dark editorial obi ribbon (<= 82% width)!
    if panel.role == PanelRole.COVER:
        bottom = item.pos[1] >= 0.65
        cx = (px + pw * 0.5) * scale
        cy = (py + ph * (1.0 - TITLE_BAND / 2 if bottom else TITLE_BAND / 2)) * scale
        orient = TextOrientation.HORIZONTAL
        fs = max(1, min(fs, int(ph * scale * TITLE_BAND / (1.65 * len(tlines))),
                        int(pw * scale * 0.79 / max(1, max(map(len, tlines))))))
    if item.pos[1] >= 0.65 and orient == TextOrientation.HORIZONTAL:
        sub_fs = min(fs, int(round(30 * page_scale * scale)))
        max_rib_w = pw * scale * 0.80
        scratch = ImageDraw.Draw(overlay_layer)
        sub_font = resolve_font(style.font_narration, _FONT_CANDIDATES_NARRATION, sub_fs, weight=540)
        sub_lines = tlines
        for _ in range(5):
            sub_font = resolve_font(style.font_narration, _FONT_CANDIDATES_NARRATION, sub_fs, weight=540)
            max_chars = max(10, int((max_rib_w - sub_fs * 2.2) / max(sub_fs * 1.04, 1.0)))
            sub_lines = _wrap_text_lines_horizontal(norm_text, max_chars)
            widths = [scratch.textbbox((0, 0), ln, font=sub_font)[2] for ln in sub_lines]
            tw = max(widths) if widths else sub_fs * 4
            if tw + sub_fs * 2.0 <= max_rib_w and len(sub_lines) <= 2:
                break
            sub_fs = max(16 * scale, int(sub_fs * 0.88))

        widths = [scratch.textbbox((0, 0), ln, font=sub_font)[2] for ln in sub_lines]
        tw = max(widths) if widths else sub_fs * 4
        line_h = sub_fs * 1.38
        th = len(sub_lines) * line_h
        pad_x = sub_fs * 1.05
        pad_y = sub_fs * 0.56
        rw_b = min(max_rib_w, tw + pad_x * 2)
        rh_b = th + pad_y * 2
        x0, y0 = cx - rw_b / 2.0, cy - rh_b / 2.0
        x1, y1 = cx + rw_b / 2.0, cy + rh_b / 2.0
        ribbon = Image.new("RGBA", overlay_layer.size, (0, 0, 0, 0))
        rd = ImageDraw.Draw(ribbon)
        rd.rectangle([x0, y0, x1, y1], fill=(16, 18, 26, 210), outline=(245, 242, 235, 175), width=max(2, scale))
        inset = max(4, 3 * scale)
        rd.rectangle([x0 + inset, y0 + inset, x1 - inset, y1 - inset], outline=(245, 242, 235, 95), width=max(1, scale // 2))
        _draw_horizontal_text_block(rd, sub_lines, cx, cy, sub_font, sub_fs, (252, 250, 245, 255))
        overlay_layer.alpha_composite(ribbon)
        return

    # Colors: high-legibility magazine contrast against BOTH light skies and dark focal artwork
    fill_c = (252, 250, 245, 255) if item.inverted else (18, 18, 22, 255)
    hair_c = (18, 18, 24, 225) if item.inverted else (255, 255, 255, 248)
    shadow_c = (10, 12, 18, 165) if item.inverted else (255, 255, 255, 220)
    hair_scale = 0.042 if item.inverted else 0.075

    # Render title onto dedicated layer for ultra-clean Gaussian soft drop shadow
    title_shadow = Image.new("RGBA", overlay_layer.size, (0, 0, 0, 0))
    title_fg = Image.new("RGBA", overlay_layer.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(title_shadow)
    fd = ImageDraw.Draw(title_fg)

    if orient == TextOrientation.VERTICAL:
        font = resolve_font(custom_font, font_list, fs, weight=vf_weight)
        col_step = fs * 1.42
        char_step = fs * 1.14
        n_cols = len(tlines)
        total_w = (n_cols - 1) * col_step + fs
        max_len = max(len(c) for c in tlines)
        total_h = max_len * char_step
        right_x = cx + total_w / 2.0 - fs / 2.0
        top_y = cy - total_h / 2.0
        hair_w = max(2, int(fs * hair_scale))
        sh_off = max(3, int(fs * 0.06))
        for ci, col_str in enumerate(tlines):
            # Subtle editorial vertical stagger on second column
            stagger_y = fs * 0.45 if ci == 1 else 0.0
            xc = right_x - ci * col_step
            for ri, ch in enumerate(col_str):
                yc = top_y + stagger_y + ri * char_step + fs * 0.52
                sd.text((xc + sh_off, yc + sh_off), ch, font=font, fill=shadow_c, anchor="mm", stroke_width=hair_w + 2, stroke_fill=shadow_c)
                fd.text((xc, yc), ch, font=font, fill=fill_c, anchor="mm", stroke_width=hair_w, stroke_fill=hair_c)
    else:
        # Horizontal editorial magazine title with wide literary tracking & artistic stagger
        max_w = pw * scale * 0.86
        # Shrink gracefully if long single line
        font_main = resolve_font(custom_font, font_list, fs, weight=vf_weight)
        while fs > 24 * scale:
            font_main = resolve_font(custom_font, font_list, fs, weight=vf_weight)
            longest = max(tlines, key=len)
            est_w = len(longest) * fs * 1.09
            if est_w <= max_w:
                break
            fs = int(fs * 0.90)

        hair_w = max(2, int(fs * hair_scale))
        sh_off = max(3, int(fs * 0.065))
        line_step = fs * 1.32
        start_y = cy - (len(tlines) - 1) * line_step / 2.0
        tracking = fs * 0.07

        for i, ln in enumerate(tlines):
            # Subtle poised editorial stagger when 2 lines (±0.16*fs, magazine cover balance)
            stagger_x = (-fs * 0.16 if i == 0 else fs * 0.16) if len(tlines) == 2 else 0.0
            # Measure total tracked width
            char_ws = [max(fs * 0.45, fd.textbbox((0, 0), ch, font=font_main)[2] - fd.textbbox((0, 0), ch, font=font_main)[0]) for ch in ln]
            total_w = sum(char_ws) + tracking * max(0, len(ln) - 1)
            cur_x = cx + stagger_x - total_w / 2.0
            ly = start_y + i * line_step
            for ch, cw in zip(ln, char_ws):
                ch_cx = cur_x + cw / 2.0
                sd.text((ch_cx + sh_off, ly + sh_off), ch, font=font_main, fill=shadow_c, anchor="mm", stroke_width=hair_w + 2, stroke_fill=shadow_c)
                fd.text((ch_cx, ly), ch, font=font_main, fill=fill_c, anchor="mm", stroke_width=hair_w, stroke_fill=hair_c)
                cur_x += cw + tracking

        # Delicate thin magazine editorial accent rule beneath hero main titles (skipped for small subtitles)
        if len(tlines) >= 2 or fs >= int(round(44 * page_scale * scale)):
            rule_w = min(pw * scale * 0.34, fs * 4.2)
            rule_y = start_y + (len(tlines) - 1) * line_step + fs * 0.78
            rule_h = max(2, int(scale * 1.6))
            sd.line([(cx - rule_w / 2 + sh_off * 0.5, rule_y + sh_off * 0.5), (cx + rule_w / 2 + sh_off * 0.5, rule_y + sh_off * 0.5)], fill=shadow_c, width=rule_h + 2)
            fd.line([(cx - rule_w / 2, rule_y), (cx + rule_w / 2, rule_y)], fill=fill_c, width=rule_h)

    blurred_shadow = title_shadow.filter(ImageFilter.GaussianBlur(radius=max(3.0, fs * 0.085)))
    overlay_layer.alpha_composite(blurred_shadow)
    overlay_layer.alpha_composite(title_fg)


def _draw_bubble_and_text(
    overlay_layer: Image.Image,
    panel: PanelSpec,
    item: TextOverlay,
    style: StyleSpec,
    scale: int = 2,
    precomputed: dict[str, Any] | None = None,
    panel_clip_mask: Image.Image | None = None,
) -> None:
    """Render one speech bubble, narration box, SFX, or title onto a supersampled RGBA layer."""
    draw = ImageDraw.Draw(overlay_layer)
    px, py, pw, ph = panel.rect
    cx = float(precomputed["cx"]) if precomputed else (px + pw * item.pos[0]) * scale
    cy = float(precomputed["cy"]) if precomputed else (py + ph * item.pos[1]) * scale

    page_scale = style.page_width / 1240.0

    # --- SFX (Tight-kerned comic onomatopoeia strictly clamped & clipped inside panel bounds!) ---
    if item.kind == BubbleKind.SFX:
        fs = int(round((item.font_size or (56 * page_scale)) * scale))
        custom_font, font_list, vf_weight = _font_spec_for_kind(BubbleKind.SFX, style)
        font = resolve_font(custom_font, font_list, fs, weight=vf_weight)
        sfx_img = _render_sfx_image(item.text, font, fs, item.inverted)
        angle = item.rotation if abs(item.rotation) > 0.5 else -11.0
        rotated = sfx_img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)

        # Ensure SFX never pokes out of TRUE polygon frame (including steep slanted/trapezoidal borders!)
        pad_in = max(16, style.border_width * 4) * scale
        poly_hi = (
            [(pt[0] * scale, pt[1] * scale) for pt in panel.polygon]
            if (panel.polygon and len(panel.polygon) >= 3)
            else [
                (float(px * scale), float(py * scale)),
                (float((px + pw) * scale), float(py * scale)),
                (float((px + pw) * scale), float((py + ph) * scale)),
                (float(px * scale), float((py + ph) * scale)),
            ]
        )
        max_sw = max(24, int(pw * scale - pad_in * 2))
        max_sh = max(24, int(ph * scale - pad_in * 2))
        if rotated.width > max_sw or rotated.height > max_sh:
            shrink = min(max_sw / max(rotated.width, 1), max_sh / max(rotated.height, 1))
            rotated = rotated.resize(
                (max(1, int(round(rotated.width * shrink))), max(1, int(round(rotated.height * shrink)))),
                Image.Resampling.LANCZOS,
            )

        # Clamp strictly inside true inset polygon; gently shrink if slanted polygon is tighter than rotated SFX bbox
        clamped_cx, clamped_cy = clamp_box_inside_polygon(
            cx, cy, rotated.width / 2.0, rotated.height / 2.0, poly_hi, pad_in
        )
        for _shrink_try in range(4):
            clr = box_min_polygon_clearance(
                clamped_cx, clamped_cy, rotated.width / 2.0, rotated.height / 2.0, poly_hi, pad_in
            )
            if clr >= -1.0 or min(rotated.width, rotated.height) <= 28:
                break
            rotated = rotated.resize(
                (max(16, int(round(rotated.width * 0.86))), max(16, int(round(rotated.height * 0.86)))),
                Image.Resampling.LANCZOS,
            )
            clamped_cx, clamped_cy = clamp_box_inside_polygon(
                cx, cy, rotated.width / 2.0, rotated.height / 2.0, poly_hi, pad_in
            )

        paste_x = int(round(clamped_cx - rotated.width / 2.0))
        paste_y = int(round(clamped_cy - rotated.height / 2.0))

        if panel_clip_mask is not None:
            tmp_layer = Image.new("RGBA", overlay_layer.size, (0, 0, 0, 0))
            tmp_layer.alpha_composite(rotated, (paste_x, paste_y))
            clipped = Image.composite(tmp_layer, Image.new("RGBA", overlay_layer.size, (0, 0, 0, 0)), panel_clip_mask)
            overlay_layer.alpha_composite(clipped)
        else:
            overlay_layer.alpha_composite(rotated, (paste_x, paste_y))
        return

    # --- TITLE (Magazine-grade serif cover typography) ---
    if item.kind == BubbleKind.TITLE:
        _render_cover_title(overlay_layer, panel, item, style, scale)
        return

    # --- DIALOGUE / THOUGHT / SHOUT / WHISPER / NARRATION / SYSTEM_UI ---
    box = precomputed or _measure_bubble_box(draw, panel, item, style, scale)
    cx = float(box["cx"])
    cy = float(box["cy"])
    half_w = float(box["half_w"])
    half_h = float(box["half_h"])
    fs = int(box["fs"])
    font = box["font"]
    orient = box["orient"]
    cols = box["cols"]
    lines = box["lines"]

    border_w = max(2 * scale, int(round(2.5 * scale)))
    bg_color = (15, 15, 15, 250) if item.inverted else (255, 255, 255, 253)
    fg_color = (255, 255, 255, 255) if item.inverted else (15, 15, 15, 255)
    stroke_color = (255, 255, 255, 255) if item.inverted else (15, 15, 15, 255)

    if item.kind == BubbleKind.NARRATION:
        rect = [cx - half_w, cy - half_h, cx + half_w, cy + half_h]
        if panel.role == PanelRole.COVER:
            # Translucent dark magazine obi strip with delicate hairline rule (never crushes cover art edges!)
            obi_bg = (14, 16, 22, 206) if item.inverted else (252, 250, 245, 224)
            obi_stroke = (248, 245, 238, 185) if item.inverted else (28, 28, 32, 185)
            sh = 5 * scale
            draw.rounded_rectangle(
                [rect[0] + sh, rect[1] + sh, rect[2] + sh, rect[3] + sh],
                radius=6 * scale,
                fill=(10, 12, 16, 70),
            )
            draw.rounded_rectangle(
                rect,
                radius=6 * scale,
                fill=obi_bg,
                outline=obi_stroke,
                width=max(2, int(round(1.6 * scale))),
            )
        else:
            sh = 4 * scale
            draw.rectangle([rect[0] + sh, rect[1] + sh, rect[2] + sh, rect[3] + sh], fill=(20, 20, 20, 50))
            draw.rectangle(rect, fill=bg_color, outline=stroke_color, width=border_w)

    elif item.kind == BubbleKind.SYSTEM_UI:
        # Crisp double-line electronic voice box + seamless boundary-anchored lightning tail
        rect = [cx - half_w, cy - half_h, cx + half_w, cy + half_h]
        draw.rectangle(rect, fill=bg_color, outline=stroke_color, width=border_w)
        inset = 7 * scale
        draw.rectangle(
            [rect[0] + inset, rect[1] + inset, rect[2] - inset, rect[3] - inset],
            outline=stroke_color,
            width=max(2, border_w // 2),
        )
        if item.tail_target and item.tail_style != "none":
            tx = (px + pw * item.tail_target[0]) * scale
            ty = (py + ph * item.tail_target[1]) * scale
            geom = _build_electric_tail_geometry(cx, cy, half_w, half_h, tx, ty, scale, BubbleKind.SYSTEM_UI, border_w)
            if geom:
                fill_poly, stroke_poly = geom
                draw.polygon(fill_poly, fill=bg_color)
                draw.line(stroke_poly, fill=stroke_color, width=border_w)

    elif item.kind == BubbleKind.SHOUT:
        pts = _starburst_points(cx, cy, half_w * 1.07, half_h * 1.07, seed_text=item.text)
        draw.polygon(pts, fill=bg_color)
        draw.line(pts + [pts[0]], fill=stroke_color, width=border_w, joint="curve")
        if item.tail_target and item.tail_style != "none":
            tx = (px + pw * item.tail_target[0]) * scale
            ty = (py + ph * item.tail_target[1]) * scale
            geom = _build_curved_tail_geometry(cx, cy, half_w, half_h, tx, ty, scale, BubbleKind.SHOUT, border_w)
            if geom:
                fill_poly, stroke_poly = geom
                draw.polygon(fill_poly, fill=bg_color)
                draw.line(stroke_poly, fill=stroke_color, width=border_w, joint="curve")

    elif item.kind == BubbleKind.THOUGHT:
        pts = _cloud_points(cx, cy, half_w * 1.04, half_h * 1.04)
        draw.polygon(pts, fill=bg_color)
        draw.line(pts + [pts[0]], fill=stroke_color, width=border_w, joint="curve")
        if item.tail_target and item.tail_style != "none":
            tx = (px + pw * item.tail_target[0]) * scale
            ty = (py + ph * item.tail_target[1]) * scale
            vx, vy = tx - cx, ty - cy
            dist = math.hypot(vx, vy)
            if dist > 1e-3:
                ux, uy = vx / dist, vy / dist
                edge_dist = _bubble_boundary_distance(ux, uy, half_w, half_h, BubbleKind.THOUGHT)
                out_dist = dist - edge_dist
                if out_dist > 10.0 * scale:
                    span = min(out_dist * 0.72, 60.0 * scale)
                    ex, ey = cx + ux * edge_dist, cy + uy * edge_dist
                    for frac, rad in ((0.22, 7.2 * scale), (0.56, 5.0 * scale), (0.86, 3.1 * scale)):
                        dx = ex + ux * (span * frac)
                        dy = ey + uy * (span * frac)
                        draw.ellipse(
                            [dx - rad, dy - rad, dx + rad, dy + rad],
                            fill=bg_color,
                            outline=stroke_color,
                            width=max(2, int(border_w * 0.85)),
                        )

    else:
        # SPEECH or WHISPER: smooth superellipse + seamless boundary-anchored tail
        is_whisper = item.kind == BubbleKind.WHISPER
        pts = _superellipse_points(cx, cy, half_w, half_h, wobble=0.014 if is_whisper else 0.0)
        draw.polygon(pts, fill=bg_color)
        eff_bw = max(2, int(round(border_w * 0.76))) if is_whisper else border_w
        if is_whisper:
            for i in range(0, len(pts), 4):
                seg = pts[i : i + 3]
                if len(seg) >= 2:
                    draw.line(seg, fill=stroke_color, width=eff_bw)
        else:
            draw.line(pts + [pts[0]], fill=stroke_color, width=eff_bw, joint="curve")

        if item.tail_target and item.tail_style != "none":
            tx = (px + pw * item.tail_target[0]) * scale
            ty = (py + ph * item.tail_target[1]) * scale
            geom = (
                _build_electric_tail_geometry(cx, cy, half_w, half_h, tx, ty, scale, item.kind, eff_bw)
                if item.tail_style == "electric"
                else _build_curved_tail_geometry(cx, cy, half_w, half_h, tx, ty, scale, item.kind, eff_bw)
            )
            if geom:
                fill_poly, stroke_poly = geom
                draw.polygon(fill_poly, fill=bg_color)
                draw.line(stroke_poly, fill=stroke_color, width=eff_bw, joint="curve")

    # Render typography cleanly inside bubble
    if orient == TextOrientation.VERTICAL:
        _draw_vertical_text_block(overlay_layer, draw, cols, cx, cy, font, fs, fg_color)
    else:
        _draw_horizontal_text_block(draw, lines, cx, cy, font, fs, fg_color)


def render_layout_blueprint(page: PageSpec, style: StyleSpec, output_path: str | Path) -> str:
    """Render a crisp structural wireframe layout blueprint for Whole-Page Layout-Guided generation."""
    W, H = style.page_width, style.page_height
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = resolve_font(style.font_dialogue, _FONT_CANDIDATES_DIALOGUE, max(24, int(W * 0.03)), weight=600)

    for panel in sorted(page.panels, key=lambda p: p.index_in_page):
        poly = panel.polygon
        if not poly:
            x, y, w, h = panel.rect
            poly = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        draw.polygon(poly, fill=(246, 246, 246))
        draw.line(poly + [poly[0]], fill=(0, 0, 0), width=max(5, style.border_width + 2))
        rx, ry, rw, rh = panel.rect
        label = f"P{panel.index_in_page}: {panel.role.value}"
        draw.text((rx + rw / 2.0, ry + rh / 2.0), label, font=font, fill=(130, 130, 130), anchor="mm")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, format="PNG")
    return str(out)


def compose_page(page: PageSpec, style: StyleSpec, output_path: str | Path) -> str:
    """Compose a full high-resolution manga page with antialiased polygon borders and pro lettering."""
    W, H = style.page_width, style.page_height
    SS = 2  # 2x supersampling for crisp slanted polygon cuts, curves, and typography
    canvas_hi = Image.new("RGBA", (W * SS, H * SS), (255, 255, 255, 255))

    eff_color_mode = page.color_mode_override or style.color_mode
    is_cover_bleed_page = False
    has_bottom_bleed = False
    panel_masks: dict[str, Image.Image] = {}
    pop_out_candidates: list[tuple[Image.Image, Image.Image, Image.Image, int, int, int, int]] = []

    # 1) Render each panel artwork clipped cleanly to its exact Polygon vertices
    for panel in page.panels:
        poly = panel.polygon
        if not poly:
            x, y, w, h = panel.rect
            poly = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        poly_hi = [(pt[0] * SS, pt[1] * SS) for pt in poly]
        rx, ry, rw, rh = panel.rect
        if rw <= 0 or rh <= 0:
            xs, ys = [p[0] for p in poly], [p[1] for p in poly]
            rx, ry = int(round(min(xs))), int(round(min(ys)))
            rw, rh = max(1, int(round(max(xs) - rx))), max(1, int(round(max(ys) - ry)))

        mask = Image.new("L", (W * SS, H * SS), 0)
        # PIL draws the last point inclusively. Image crops use exclusive right/bottom.
        box_hi = (rx * SS, ry * SS, (rx + rw) * SS - 1, (ry + rh) * SS - 1)
        rectangular = len(poly) == 4 and all(
            min(abs(x - rx), abs(x - rx - rw)) < 1 and min(abs(y - ry), abs(y - ry - rh)) < 1
            for x, y in poly
        )
        if rectangular:
            ImageDraw.Draw(mask).rectangle(box_hi, fill=255)
        else:
            ImageDraw.Draw(mask).polygon(poly_hi, fill=255)
        panel_masks[panel.id] = mask

        is_full_page_bleed = (
            panel.bleed and rx <= 2 and ry <= 2 and rw >= W - 4 and rh >= H - 4
        )

        if panel.image_path and Path(panel.image_path).is_file():
            with Image.open(panel.image_path) as src_im:
                raw_art = trim_baked_panel_borders(src_im)
            if eff_color_mode == ColorMode.MONOCHROME:
                raw_art = normalize_monochrome_image(raw_art, print_grain=True, grain_strength=3.0)
            art = raw_art.convert("RGBA")
            title = next((t for t in panel.texts if t.kind == BubbleKind.TITLE), None)
            if panel.role == PanelRole.COVER and title:
                fitted = reserve_title_band(art, (rw * SS, rh * SS), bottom=title.pos[1] >= 0.65)
            else:
                fitted = smart_cover_crop_resize(
                    art, rw * SS, rh * SS, polygon=poly, rect=(rx, ry, rw, rh),
                    has_characters=(panel.role != PanelRole.SCENERY),
                )
            aligned_fg_mask: Image.Image | None = None
            if panel.fg_mask_path and Path(panel.fg_mask_path).is_file():
                aligned_fg_mask = _align_fg_mask_to_panel(
                    panel.fg_mask_path,
                    raw_art,
                    rw * SS,
                    rh * SS,
                    polygon=poly,
                    rect=(rx, ry, rw, rh),
                    has_characters=(panel.role != PanelRole.SCENERY),
                )

            # Universal Color-Manga Background Simplification & Visual Focus (DOF blur + focal vignette!)
            # Strictly apply ONLY to character-foreground panels (never blur the hero prop/scenery in INSERT/SCENERY/COVER!)
            if (
                aligned_fg_mask is not None
                and bool(panel.character_ids)
                and panel.role not in (PanelRole.SCENERY, PanelRole.INSERT, PanelRole.COVER)
                and eff_color_mode in (ColorMode.FULL_COLOR, ColorMode.WATERCOLOR, ColorMode.INK_WASH)
                and style.bg_focus_strength > 0.01
            ):
                focused = _apply_color_background_focus(
                    fitted,
                    aligned_fg_mask,
                    panel.role,
                    strength=style.bg_focus_strength,
                )
                if focused is not fitted:
                    fitted.close()
                    fitted = focused

            mask_crop = mask.crop((rx * SS, ry * SS, (rx + rw) * SS, (ry + rh) * SS))
            canvas_hi.paste(fitted, (rx * SS, ry * SS), mask_crop)

            # Queue dynamic subject pop-out ("破框") for IMPACT or explicitly opted-in panels!
            wants_pop_out = (
                panel.pop_out is True
                or (panel.pop_out is None and style.enable_pop_out and panel.role == PanelRole.IMPACT)
            )
            if wants_pop_out and not is_full_page_bleed and aligned_fg_mask is not None:
                pop_out_candidates.append((fitted.copy(), aligned_fg_mask, mask, rx, ry, rw, rh))
            elif aligned_fg_mask is not None:
                aligned_fg_mask.close()

            art.close()
            raw_art.close()
            fitted.close()
            mask_crop.close()
        else:
            canvas_hi.paste((242, 242, 242, 255), (0, 0, W * SS, H * SS), mask)

        if ry + rh > H - style.margin + 4:
            has_bottom_bleed = True
        if is_full_page_bleed:
            is_cover_bleed_page = True
        else:
            border_draw = ImageDraw.Draw(canvas_hi)
            bw = max(2, style.border_width * SS)
            if panel.bleed:
                # A bleed panel has no outer ink border on the trimmed page edge; only draw inner divider edges.
                for a, b in zip(poly_hi, poly_hi[1:] + poly_hi[:1]):
                    if (
                        (a[0] == b[0] and a[0] in (0, W * SS))
                        or (a[1] == b[1] and a[1] in (0, H * SS))
                    ):
                        continue
                    border_draw.line([a, b], fill=(15, 15, 15, 255), width=bw)
            elif rectangular:
                border_draw.rectangle(box_hi, outline=(15, 15, 15, 255), width=bw)
            else:
                border_draw.line(poly_hi + [poly_hi[0]], fill=(15, 15, 15, 255), width=bw, joint="curve")

    # 1.5) Render dynamic subject pop-outs ("破框") AFTER panel borders and BEFORE speech bubbles/SFX!
    for pop_art, pop_mask, p_mask_full, rx, ry, rw, rh in pop_out_candidates:
        try:
            _render_panel_pop_out(canvas_hi, pop_art, pop_mask, p_mask_full, rx, ry, rw, rh, style, SS)
        finally:
            pop_art.close()
            pop_mask.close()
    pop_out_candidates.clear()

    # 2) Render all speech bubbles, narration boxes, SFX, and titles on top (with anti-overlap repulsion!)
    overlay_hi = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
    measure_draw = ImageDraw.Draw(overlay_hi)
    for panel in page.panels:
        ordered_texts = sorted(panel.texts, key=lambda t: t.reading_order)
        bubble_boxes = [
            _measure_bubble_box(measure_draw, panel, t, style, SS)
            for t in ordered_texts
            if t.kind not in (BubbleKind.SFX, BubbleKind.TITLE)
        ]
        _resolve_panel_bubble_collisions(bubble_boxes, SS, reading_direction=style.reading_direction)
        box_by_id = {id(b["item"]): b for b in bubble_boxes}
        for t in ordered_texts:
            _draw_bubble_and_text(
                overlay_hi,
                panel,
                t,
                style,
                scale=SS,
                precomputed=box_by_id.get(id(t)),
                panel_clip_mask=panel_masks.get(panel.id),
            )

    # 3) Refined publication serif folio page number in bottom outer margin (skipped on full-bleed covers & bottom-bleed pages!)
    if style.show_page_number and not is_cover_bleed_page and not has_bottom_bleed and page.page >= 1:
        f_draw = ImageDraw.Draw(overlay_hi)
        folio_fs = max(15, int(round(17 * (W / 1240.0)))) * SS
        folio_font = resolve_font(style.font_narration, _FONT_CANDIDATES_NARRATION, folio_fs, weight=460)
        is_left = (page.page % 2 == 1) if style.reading_direction == ReadingDirection.RTL else (page.page % 2 == 0)
        fx = (style.margin + 20) * SS if is_left else (W - style.margin - 20) * SS
        fy = (H - style.margin * 0.46) * SS
        f_draw.text((fx, fy), f"{page.page:02d}", font=folio_font, fill=(75, 75, 75, 230), anchor="mm")

    canvas_hi.alpha_composite(overlay_hi)
    final_rgb = canvas_hi.convert("RGB").resize((W, H), Image.Resampling.LANCZOS)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if eff_color_mode == ColorMode.MONOCHROME:
        final_rgb = final_rgb.convert("L").convert("RGB")
    final_rgb.save(out, format="PNG")
    final_rgb.close()
    overlay_hi.close()
    canvas_hi.close()
    for m_im in panel_masks.values():
        m_im.close()
    panel_masks.clear()
    gc.collect()
    page.composed_image_path = str(out)
    return str(out)


def _pdf_utf16_hex(text: str) -> str:
    """Encode a Unicode string as PDF UTF-16BE hex string `<FEFF...>` (supports CJK titles & bookmarks)."""
    return "<" + (b"\xfe\xff" + text.encode("utf-16-be")).hex().upper() + ">"


def _inject_pdf_manga_metadata(
    pdf_path: Path,
    *,
    title: str,
    page_labels: list[str],
    reading_direction: ReadingDirection,
) -> None:
    """Safely append an ISO 32000 PDF incremental update setting ViewerPreferences, PageLayout, and Outlines.

    - RTL manga: `/ViewerPreferences << /Direction /R2L >>` and `/PageLayout /TwoPageRight`
    - LTR comic: `/ViewerPreferences << /Direction /L2R >>` and `/PageLayout /TwoPageLeft`
    - Adds page bookmarks (`/Outlines`) for every page without touching Pillow's image streams.
    """
    raw = pdf_path.read_bytes()
    m_root = re.search(rb"/Root\s+(\d+)\s+0\s+R", raw)
    m_size = re.search(rb"/Size\s+(\d+)", raw)
    m_info = re.search(rb"/Info\s+(\d+)\s+0\s+R", raw)
    m_sxref = re.search(rb"startxref\s+(\d+)\s+%%EOF", raw)
    m_pages = re.search(rb"/Pages\s+(\d+)\s+0\s+R", raw)
    m_kids = re.search(rb"/Kids\s*\[\s*([^\]]+)\]", raw)
    if not (m_root and m_size and m_sxref and m_pages and m_kids):
        return

    root_id = int(m_root.group(1))
    orig_size = int(m_size.group(1))
    info_id = int(m_info.group(1)) if m_info else None
    prev_xref = int(m_sxref.group(1))
    pages_id = int(m_pages.group(1))
    page_obj_ids = [int(x) for x in re.findall(rb"(\d+)\s+0\s+R", m_kids.group(1))]

    direction_tok = b"/R2L" if reading_direction == ReadingDirection.RTL else b"/L2R"
    layout_tok = b"/TwoPageRight" if reading_direction == ReadingDirection.RTL else b"/TwoPageLeft"

    out_chunks: list[bytes] = [raw]
    if not raw.endswith(b"\n"):
        out_chunks.append(b"\n")
    cursor = sum(len(c) for c in out_chunks)
    offsets: dict[int, int] = {}

    def _emit_obj(obj_id: int, body: bytes) -> None:
        nonlocal cursor
        offsets[obj_id] = cursor
        block = f"{obj_id} 0 obj\n".encode("ascii") + body + b"\nendobj\n"
        out_chunks.append(block)
        cursor += len(block)

    # 1) Build Outline tree (one bookmark per page)
    outlines_id = orig_size
    n_pages = len(page_obj_ids)
    first_item_id = outlines_id + 1
    last_item_id = outlines_id + n_pages

    if n_pages > 0:
        _emit_obj(
            outlines_id,
            f"<<\n/Type /Outlines\n/First {first_item_id} 0 R\n/Last {last_item_id} 0 R\n/Count {n_pages}\n>>".encode("ascii"),
        )
        for idx, p_oid in enumerate(page_obj_ids):
            item_id = first_item_id + idx
            label = page_labels[idx] if idx < len(page_labels) else f"Page {idx + 1:02d}"
            parts = [
                b"<<",
                f"/Title {_pdf_utf16_hex(label)}".encode("ascii"),
                f"/Parent {outlines_id} 0 R".encode("ascii"),
                f"/Dest [{p_oid} 0 R /Fit]".encode("ascii"),
            ]
            if idx > 0:
                parts.append(f"/Prev {item_id - 1} 0 R".encode("ascii"))
            if idx < n_pages - 1:
                parts.append(f"/Next {item_id + 1} 0 R".encode("ascii"))
            parts.append(b">>")
            _emit_obj(item_id, b"\n".join(parts))

    # 2) Updated Catalog object with ViewerPreferences, PageLayout, and Outlines
    cat_lines = [
        b"<<",
        b"/Type /Catalog",
        f"/Pages {pages_id} 0 R".encode("ascii"),
        b"/ViewerPreferences << /Direction " + direction_tok + b" >>",
        b"/PageLayout " + layout_tok,
    ]
    if n_pages > 0:
        cat_lines.append(f"/Outlines {outlines_id} 0 R".encode("ascii"))
    cat_lines.append(b">>")
    _emit_obj(root_id, b"\n".join(cat_lines))

    # 3) Write incremental xref table with exact byte offsets
    new_size = (last_item_id + 1) if n_pages > 0 else orig_size
    xref_offset = cursor
    xref_lines: list[bytes] = [b"xref\n"]
    # Subsection for updated root_id
    xref_lines.append(f"{root_id} 1\n{offsets[root_id]:010d} 00000 n \n".encode("ascii"))
    # Subsection for new outline objects
    if n_pages > 0:
        xref_lines.append(f"{outlines_id} {n_pages + 1}\n".encode("ascii"))
        for oid in range(outlines_id, last_item_id + 1):
            xref_lines.append(f"{offsets[oid]:010d} 00000 n \n".encode("ascii"))

    trailer_parts = [
        b"trailer\n<<\n",
        f"/Size {new_size}\n".encode("ascii"),
        f"/Root {root_id} 0 R\n".encode("ascii"),
        f"/Prev {prev_xref}\n".encode("ascii"),
    ]
    if info_id is not None:
        trailer_parts.append(f"/Info {info_id} 0 R\n".encode("ascii"))
    trailer_parts.append(b">>\n")
    trailer_parts.append(f"startxref\n{xref_offset}\n%%EOF\n".encode("ascii"))

    out_chunks.extend(xref_lines)
    out_chunks.extend(trailer_parts)
    pdf_path.write_bytes(b"".join(out_chunks))


def compose_all_pages(
    manifest: ProjectManifest,
    out_dir: str | Path,
    *,
    export_pdf: bool = True,
) -> tuple[list[str], str | None]:
    """Compose every page in the manifest and optionally bundle a publication-grade R2L/L2R PDF."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    page_paths: list[str] = []
    pil_pages: list[Image.Image] = []
    page_labels: list[str] = []

    sorted_pages = sorted(manifest.pages, key=lambda p: p.page)
    any_rendered_panel = any(
        pnl.image_path and Path(pnl.image_path).is_file()
        for pg in sorted_pages
        for pnl in pg.panels
    )
    for page in sorted_pages:
        has_page_art = any(pnl.image_path and Path(pnl.image_path).is_file() for pnl in page.panels)
        if any_rendered_panel and not has_page_art:
            page.composed_image_path = None
            continue
        dest = out / f"page_{page.page:02d}.png"
        composed = compose_page(page, manifest.style, dest)
        page_paths.append(composed)
        pil_pages.append(Image.open(composed).convert("RGB"))
        is_cover = page.page == 1 and any(p.role.value == "cover" for p in page.panels)
        page_labels.append(f"封面 - {manifest.title}" if is_cover else f"第 {page.page:02d} 页")

    pdf_path: str | None = None
    if export_pdf and pil_pages:
        pdf_dest = out / f"{manifest.project_id}.pdf"
        # Compute accurate physical print DPI from pixel width & physical mm width (e.g. 1240px / 210mm = 150 DPI, 2480px = 300 DPI)
        phys_dpi = max(150.0, round(manifest.style.page_width / max(manifest.style.page_width_mm / 25.4, 1.0), 1))
        try:
            pil_pages[0].save(
                pdf_dest,
                format="PDF",
                resolution=phys_dpi,
                quality=95,
                subsampling=0,
                title=manifest.title or manifest.project_id,
                author="MangaFlow",
                save_all=True,
                append_images=pil_pages[1:],
            )
        finally:
            for im in pil_pages:
                try:
                    im.close()
                except Exception:
                    pass
            pil_pages.clear()
        _inject_pdf_manga_metadata(
            pdf_dest,
            title=manifest.title or manifest.project_id,
            page_labels=page_labels,
            reading_direction=manifest.style.reading_direction,
        )
        pdf_path = str(pdf_dest)
        manifest.output_pdf = pdf_path
    else:
        for im in pil_pages:
            try:
                im.close()
            except Exception:
                pass
        pil_pages.clear()
    return page_paths, pdf_path
