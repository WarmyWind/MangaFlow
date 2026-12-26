"""Manga Visual Juice Engine: Expressive SFX Art Typography, Procedural Vector Panel FX,
and Vector Comic Emotion Stickers — 100% Pure Pillow, Deterministic, WYSIWYG Parity with Fabric.js v6.
"""

from __future__ import annotations

import copy
import math
from typing import Any

from PIL import Image, ImageDraw, ImageFont

# ============================================================================
# 1. Expressive SFX Art Typography Presets & Curated Quick-Insert Bank
# ============================================================================

SFX_STYLE_PRESETS: list[dict[str, Any]] = [
    {
        "id": "impact_red",
        "label": "火焰爆裂",
        "fill": "#ef4444",
        "outline": "#111111",
        "outer_halo": "#fef08a",
        "shadow_color": "#7f1d1d",
        "shadow_dx": 5,
        "shadow_dy": 5,
        "scale_y": 1.16,
        "skew_deg": -8.0,
        "preview_text": "轰隆!!",
    },
    {
        "id": "gold_shock",
        "label": "雷霆黄黑",
        "fill": "#facc15",
        "outline": "#09090b",
        "outer_halo": "#ffffff",
        "shadow_color": "#18181b",
        "shadow_dx": 6,
        "shadow_dy": 6,
        "scale_y": 1.18,
        "skew_deg": -10.0,
        "preview_text": "咚!",
    },
    {
        "id": "ice_tremble",
        "label": "幽蓝颤抖",
        "fill": "#38bdf8",
        "outline": "#0f172a",
        "outer_halo": "#e0f2fe",
        "shadow_color": "#0369a1",
        "shadow_dx": 3,
        "shadow_dy": 4,
        "scale_y": 1.08,
        "skew_deg": 4.0,
        "preview_text": "哗啦",
    },
    {
        "id": "ink_brush",
        "label": "豪放墨韵",
        "fill": "#111111",
        "outline": "#ffffff",
        "outer_halo": "#111111",
        "shadow_color": "#475569",
        "shadow_dx": 4,
        "shadow_dy": 4,
        "scale_y": 1.22,
        "skew_deg": -6.0,
        "preview_text": "唰——",
    },
    {
        "id": "neon_pop",
        "label": "赛博霓虹",
        "fill": "#e879f9",
        "outline": "#1e1b4b",
        "outer_halo": "#22d3ee",
        "shadow_color": "#0891b2",
        "shadow_dx": 4,
        "shadow_dy": 5,
        "scale_y": 1.12,
        "skew_deg": -6.0,
        "preview_text": "BAM!",
    },
    {
        "id": "soft_heart",
        "label": "少女粉晕",
        "fill": "#fb7185",
        "outline": "#ffffff",
        "outer_halo": "#fecdd3",
        "shadow_color": "#f43f5e",
        "shadow_dx": 3,
        "shadow_dy": 4,
        "scale_y": 1.05,
        "skew_deg": -3.0,
        "preview_text": "噗通",
    },
]

SFX_STYLE_MAP: dict[str, dict[str, Any]] = {s["id"]: s for s in SFX_STYLE_PRESETS}

SFX_QUICK_BANK: list[dict[str, str]] = [
    {"text": "轰隆!!", "sfx_style": "impact_red", "label": "爆炸/巨响"},
    {"text": "咔嚓", "sfx_style": "gold_shock", "label": "清脆断裂"},
    {"text": "咚!", "sfx_style": "gold_shock", "label": "心跳/震撼"},
    {"text": "唰——", "sfx_style": "ink_brush", "label": "疾驰/挥砍"},
    {"text": "噗通", "sfx_style": "soft_heart", "label": "心动悸动"},
    {"text": "哗啦", "sfx_style": "ice_tremble", "label": "雨声/水花"},
    {"text": "ゴゴゴ", "sfx_style": "ink_brush", "label": "压迫威压"},
    {"text": "BAM!", "sfx_style": "neon_pop", "label": "美漫撞击"},
]

PANEL_FX_PRESETS: list[dict[str, Any]] = [
    {
        "type": "focus_lines",
        "label": "径向集中线",
        "description": "向中心焦点收束的商业日漫冲击线，瞬间聚焦情绪与台词",
        "default_layer": {
            "type": "focus_lines",
            "intensity": 0.68,
            "density": 0.65,
            "color": "#111111",
            "center_x": 0.5,
            "center_y": 0.5,
            "angle": 0.0,
        },
    },
    {
        "type": "speed_lines",
        "label": "速度冲刺线",
        "description": "沿动作方向铺展的高速动态线，强化奔跑、转身与出招张力",
        "default_layer": {
            "type": "speed_lines",
            "intensity": 0.65,
            "density": 0.65,
            "color": "#111111",
            "center_x": 0.5,
            "center_y": 0.5,
            "angle": -18.0,
        },
    },
    {
        "type": "screentone_vignette",
        "label": "网点暗角",
        "description": "商业印刷感半调网点暗角，营造压抑、回忆或悬疑氛围",
        "default_layer": {
            "type": "screentone_vignette",
            "intensity": 0.62,
            "density": 0.60,
            "color": "#111111",
            "center_x": 0.5,
            "center_y": 0.5,
            "angle": 0.0,
        },
    },
    {
        "type": "flash_burst",
        "label": "闪光高光",
        "description": "明亮高光放射芒星，适合顿悟、回忆闪回与浪漫心动瞬间",
        "default_layer": {
            "type": "flash_burst",
            "intensity": 0.65,
            "density": 0.55,
            "color": "#ffffff",
            "center_x": 0.5,
            "center_y": 0.45,
            "angle": 0.0,
        },
    },
]

VALID_PANEL_FX_TYPES = frozenset({p["type"] for p in PANEL_FX_PRESETS})

STICKER_PRESETS: list[dict[str, Any]] = [
    {"kind": "anger_vein", "label": "怒筋", "default_color": "#ef4444", "default_size": 64},
    {"kind": "sweat_drop", "label": "汗滴", "default_color": "#38bdf8", "default_size": 60},
    {"kind": "sparkle", "label": "闪光星", "default_color": "#facc15", "default_size": 68},
    {"kind": "shock_bolt", "label": "震惊电弧", "default_color": "#f59e0b", "default_size": 68},
    {"kind": "heart_pop", "label": "心动", "default_color": "#fb7185", "default_size": 64},
    {"kind": "gloom_lines", "label": "阴沉黑线", "default_color": "#1e293b", "default_size": 76},
]

VALID_STICKER_KINDS = frozenset({s["kind"] for s in STICKER_PRESETS})
_STICKER_MAP: dict[str, dict[str, Any]] = {s["kind"]: s for s in STICKER_PRESETS}


def list_sfx_and_fx_presets() -> dict[str, Any]:
    """Return all SFX Art Typography presets, curated quick-insert bank, Panel FX, and Emotion Stickers."""
    return {
        "sfx_styles": copy.deepcopy(SFX_STYLE_PRESETS),
        "sfx_quick_bank": copy.deepcopy(SFX_QUICK_BANK),
        "panel_fx_presets": copy.deepcopy(PANEL_FX_PRESETS),
        "sticker_presets": copy.deepcopy(STICKER_PRESETS),
    }


def normalize_panel_fx_layers(raw_layers: Any) -> list[dict[str, Any]]:
    """Sanitize and clamp a panel's `fx_layers` list."""
    if not isinstance(raw_layers, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw_layers:
        if not isinstance(item, dict):
            continue
        ftype = str(item.get("type") or "").strip().lower()
        if ftype not in VALID_PANEL_FX_TYPES:
            continue
        default_col = "#ffffff" if ftype == "flash_burst" else "#111111"
        out.append(
            {
                "type": ftype,
                "intensity": round(max(0.1, min(1.0, float(item.get("intensity", 0.65)))), 3),
                "density": round(max(0.1, min(1.0, float(item.get("density", 0.65)))), 3),
                "color": str(item.get("color") or default_col).strip() or default_col,
                "center_x": round(max(0.0, min(1.0, float(item.get("center_x", 0.5)))), 4),
                "center_y": round(max(0.0, min(1.0, float(item.get("center_y", 0.5)))), 4),
                "angle": round(max(-180.0, min(180.0, float(item.get("angle", -18.0 if ftype == "speed_lines" else 0.0)))), 2),
            }
        )
    return out


def normalize_sticker(raw: dict[str, Any], *, default_panel_id: str = "") -> dict[str, Any]:
    """Validate and normalize a single comic emotion sticker dict."""
    kind = str(raw.get("kind") or "sparkle").strip().lower()
    if kind not in VALID_STICKER_KINDS:
        raise ValueError(f"Unsupported sticker kind '{kind}'. Valid kinds: {', '.join(sorted(VALID_STICKER_KINDS))}")
    spec = _STICKER_MAP[kind]
    return {
        "id": str(raw.get("id") or "").strip(),
        "kind": kind,
        "panel_id": str(raw.get("panel_id") or default_panel_id or "").strip(),
        "x": round(float(raw.get("x") or 200.0), 2),
        "y": round(float(raw.get("y") or 200.0), 2),
        "size": round(max(24.0, min(240.0, float(raw.get("size") or spec["default_size"]))), 2),
        "rotation": round(max(-180.0, min(180.0, float(raw.get("rotation") or 0.0))), 2),
        "color": str(raw.get("color") or spec["default_color"]).strip() or spec["default_color"],
        "opacity": round(max(0.1, min(1.0, float(raw.get("opacity", 1.0)))), 3),
    }


# ============================================================================
# 2. Color Parsing Helpers
# ============================================================================

def _parse_hex_rgba(color_str: str, alpha: int = 255) -> tuple[int, int, int, int]:
    s = str(color_str or "#111111").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) >= 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), max(0, min(255, int(alpha))))
        except ValueError:
            pass
    return (17, 17, 17, max(0, min(255, int(alpha))))


def _det_hash(i: int, salt: int = 0) -> float:
    """Deterministic pseudo-random float in [0, 1) with zero global RNG side effects."""
    n = ((i * 1103515245 + 12345 + salt * 2654435761) & 0x7FFFFFFF)
    return (n % 100003) / 100003.0


# ============================================================================
# 3. Procedural Pillow Panel FX Renderer (Clipped Strictly Inside Panel Mask)
# ============================================================================

def render_panel_fx_overlay(
    panel_w: int,
    panel_h: int,
    fx_layers: list[dict[str, Any]],
) -> Image.Image:
    """Render all procedural manga vector FX layers for one panel onto a transparent RGBA overlay."""
    w = max(1, int(panel_w))
    h = max(1, int(panel_h))
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    if not fx_layers:
        return overlay

    for layer_idx, raw in enumerate(fx_layers):
        ftype = str(raw.get("type") or "").lower()
        intensity = max(0.1, min(1.0, float(raw.get("intensity", 0.65))))
        density = max(0.1, min(1.0, float(raw.get("density", 0.65))))
        cx = w * max(0.0, min(1.0, float(raw.get("center_x", 0.5))))
        cy = h * max(0.0, min(1.0, float(raw.get("center_y", 0.5))))
        angle_deg = float(raw.get("angle", 0.0))
        color_str = str(raw.get("color") or ("#ffffff" if ftype == "flash_burst" else "#111111"))

        layer_img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer_img)

        if ftype == "focus_lines":
            # Classic Japanese manga radial tapered concentration wedges leaving central subject clear
            max_r = math.hypot(max(cx, w - cx), max(cy, h - cy)) + 16.0
            min_dim = float(min(w, h))
            base_inner = min_dim * (0.46 - 0.18 * intensity)
            n_lines = int(round(48 + density * 96))
            alpha_base = int(round(135 + intensity * 105))
            rgba = _parse_hex_rgba(color_str, alpha_base)
            for i in range(n_lines):
                theta = (2.0 * math.pi * i) / max(1, n_lines) + (_det_hash(i, 11 + layer_idx) - 0.5) * 0.03
                r_in = base_inner * (0.82 + 0.34 * _det_hash(i, 29 + layer_idx))
                half_ang = (0.006 + 0.014 * intensity) * (0.6 + 0.8 * _det_hash(i, 47 + layer_idx))
                tip = (cx + math.cos(theta) * r_in, cy + math.sin(theta) * r_in)
                p1 = (cx + math.cos(theta - half_ang) * max_r, cy + math.sin(theta - half_ang) * max_r)
                p2 = (cx + math.cos(theta + half_ang) * max_r, cy + math.sin(theta + half_ang) * max_r)
                draw.polygon([tip, p1, p2], fill=rgba)

        elif ftype == "speed_lines":
            # Parallel high-contrast tapered motion streaks along `angle_deg`
            rad = math.radians(angle_deg)
            dx, dy = math.cos(rad), math.sin(rad)
            px_v, py_v = -dy, dx  # perpendicular unit vector
            diag = math.hypot(w, h)
            n_lines = int(round(36 + density * 84))
            alpha_base = int(round(125 + intensity * 115))
            rgba = _parse_hex_rgba(color_str, alpha_base)
            for i in range(n_lines):
                u = (i / max(1, n_lines - 1)) - 0.5  # -0.5..+0.5 across perpendicular axis
                # Concentrate stronger streaks along outer 30% edges while keeping center lightly accented
                edge_bias = abs(u) * 2.0
                if edge_bias < 0.38 and _det_hash(i, 71 + layer_idx) > intensity * 0.65:
                    continue
                offset = u * diag * 1.1
                bx = w * 0.5 + px_v * offset
                by = h * 0.5 + py_v * offset
                start_t = -diag * 0.62
                end_t = diag * (0.12 + 0.52 * _det_hash(i, 89 + layer_idx))
                if i % 2 == 1:
                    start_t, end_t = -end_t, diag * 0.62
                thick = max(1.2, (1.5 + 4.8 * intensity) * (0.45 + 0.75 * edge_bias) * (0.6 + 0.7 * _det_hash(i, 103 + layer_idx)))
                s0 = (bx + dx * start_t - px_v * thick, by + dy * start_t - py_v * thick)
                s1 = (bx + dx * start_t + px_v * thick, by + dy * start_t + py_v * thick)
                tip = (bx + dx * end_t, by + dy * end_t)
                draw.polygon([s0, s1, tip], fill=rgba)

        elif ftype == "screentone_vignette":
            # Procedural halftone dot vignette concentrated around panel perimeter
            step = max(7, int(round(18 - density * 9)))
            alpha_max = int(round(95 + intensity * 135))
            rgba = _parse_hex_rgba(color_str, alpha_max)
            half_w = max(1.0, w * 0.5)
            half_h = max(1.0, h * 0.5)
            inner_clear = 0.56 - 0.22 * intensity
            for yy in range(step // 2, h, step):
                ny = (yy - cy) / half_h
                row_shift = (step // 2) if ((yy // step) % 2 == 1) else 0
                for xx in range(row_shift + step // 2, w, step):
                    nx = (xx - cx) / half_w
                    dist = math.hypot(nx, ny)
                    if dist <= inner_clear:
                        continue
                    t = min(1.0, (dist - inner_clear) / max(0.25, 1.35 - inner_clear))
                    dot_r = (step * 0.44) * (t ** 1.15) * (0.65 + 0.35 * intensity)
                    if dot_r >= 0.9:
                        draw.ellipse([xx - dot_r, yy - dot_r, xx + dot_r, yy + dot_r], fill=rgba)

        elif ftype == "flash_burst":
            # Soft luminous starburst + radiant glow rays
            max_r = math.hypot(max(cx, w - cx), max(cy, h - cy))
            n_rays = int(round(20 + density * 36))
            for ring_i in range(5):
                frac = (ring_i + 1) / 5.0
                r_ring = max_r * 0.16 * frac * (0.7 + 0.5 * intensity)
                a_ring = int(round((1.0 - frac * 0.72) * 145 * intensity))
                draw.ellipse(
                    [cx - r_ring, cy - r_ring, cx + r_ring, cy + r_ring],
                    fill=_parse_hex_rgba(color_str, a_ring),
                )
            ray_alpha = int(round(125 * intensity + 65))
            ray_rgba = _parse_hex_rgba(color_str, ray_alpha)
            for i in range(n_rays):
                theta = (2.0 * math.pi * i) / max(1, n_rays) + math.radians(angle_deg)
                r_len = max_r * (0.35 + 0.58 * _det_hash(i, 131 + layer_idx)) * (0.7 + 0.35 * intensity)
                half_w_ang = (0.014 + 0.022 * intensity) * (0.5 + 0.7 * _det_hash(i, 151 + layer_idx))
                r_base = max(4.0, max_r * 0.04)
                p_b1 = (cx + math.cos(theta - half_w_ang * 2.0) * r_base, cy + math.sin(theta - half_w_ang * 2.0) * r_base)
                p_b2 = (cx + math.cos(theta + half_w_ang * 2.0) * r_base, cy + math.sin(theta + half_w_ang * 2.0) * r_base)
                tip = (cx + math.cos(theta) * r_len, cy + math.sin(theta) * r_len)
                draw.polygon([p_b1, tip, p_b2], fill=ray_rgba)

        overlay = Image.alpha_composite(overlay, layer_img)

    return overlay


# ============================================================================
# 4. Expressive SFX Art Typography Renderer (Double-Stroke + Shadow + Scale/Tilt)
# ============================================================================

def draw_styled_sfx_on_image(
    img: Image.Image,
    *,
    lines: list[str],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    cx: float,
    cy: float,
    fs: int,
    sfx_style: str,
    sfx_outline_color: str = "",
    sfx_shadow: bool = True,
    sfx_scale_y: float | None = None,
    rotation: float = 0.0,
) -> None:
    """Render styled comic SFX typography with outer halo, crisp ink stroke, drop shadow, and tilt."""
    spec = SFX_STYLE_MAP.get(str(sfx_style or "").strip().lower())
    if spec is None:
        return

    fill_col = spec["fill"]
    outline_col = str(sfx_outline_color or "").strip() or spec["outline"]
    halo_col = spec["outer_halo"]
    shadow_col = spec["shadow_color"]
    sdx = int(spec["shadow_dx"]) if sfx_shadow else 0
    sdy = int(spec["shadow_dy"]) if sfx_shadow else 0
    scale_y = max(0.7, min(1.8, float(sfx_scale_y if sfx_scale_y is not None else spec["scale_y"])))
    eff_rot = float(rotation) if abs(float(rotation)) > 0.1 else float(spec["skew_deg"])

    line_step = int(round(fs * 1.24))
    probe = ImageDraw.Draw(Image.new("RGBA", (8, 8), (0, 0, 0, 0)))
    max_lw = max(fs, max((probe.textbbox((0, 0), ln, font=font)[2] - probe.textbbox((0, 0), ln, font=font)[0]) for ln in lines))
    total_h = max(fs, len(lines) * line_step)

    halo_w = max(6, fs // 6)
    inner_w = max(3, fs // 12)
    pad = halo_w * 2 + abs(sdx) + abs(sdy) + 28
    tile_w = int(math.ceil(max_lw + pad * 2))
    tile_h = int(math.ceil(total_h + pad * 2))
    tile = Image.new("RGBA", (max(32, tile_w), max(32, tile_h)), (0, 0, 0, 0))
    tdraw = ImageDraw.Draw(tile)

    def _draw_pass(ox: float, oy: float, color: str, sw: int, stroke_fill: str) -> None:
        start_y = (tile.height - total_h) / 2.0 + oy
        for l_idx, ln in enumerate(lines):
            bb = tdraw.textbbox((0, 0), ln, font=font)
            lw = bb[2] - bb[0]
            lh = bb[3] - bb[1]
            lx = (tile.width - lw) / 2.0 - bb[0] + ox
            ly = start_y + l_idx * line_step + (line_step - lh) / 2.0 - bb[1]
            tdraw.text((lx, ly), ln, font=font, fill=color, stroke_width=sw, stroke_fill=stroke_fill)

    # Pass 1: Offset drop shadow
    if sfx_shadow and (sdx != 0 or sdy != 0):
        _draw_pass(float(sdx), float(sdy), shadow_col, halo_w, shadow_col)
    # Pass 2: Outer comic glow/halo border
    _draw_pass(0.0, 0.0, halo_col, halo_w, halo_col)
    # Pass 3: Crisp dark/white ink stroke + saturated fill
    _draw_pass(0.0, 0.0, fill_col, inner_w, outline_col)

    # Optional vertical stretch for dramatic Jump-style SFX energy
    if abs(scale_y - 1.0) > 0.02:
        tile = tile.resize((tile.width, max(16, int(round(tile.height * scale_y)))), Image.Resampling.BICUBIC)
    # Optional rotation / dramatic slant
    if abs(eff_rot) > 0.2:
        tile = tile.rotate(-eff_rot, expand=True, resample=Image.Resampling.BICUBIC)

    px = int(round(cx - tile.width / 2.0))
    py = int(round(cy - tile.height / 2.0))
    img.paste(tile, (px, py), tile)


# ============================================================================
# 5. Vector Comic Emotion Sticker Renderer
# ============================================================================

def draw_sticker_on_image(img: Image.Image, sticker: dict[str, Any]) -> None:
    """Render one crisp vector manga emotion sticker onto `img`."""
    kind = str(sticker.get("kind") or "sparkle").strip().lower()
    if kind not in VALID_STICKER_KINDS:
        return
    cx = float(sticker.get("x") or 200.0)
    cy = float(sticker.get("y") or 200.0)
    sz = max(24.0, min(240.0, float(sticker.get("size") or 64.0)))
    rot = float(sticker.get("rotation") or 0.0)
    opacity = max(0.1, min(1.0, float(sticker.get("opacity", 1.0))))
    col_str = str(sticker.get("color") or _STICKER_MAP[kind]["default_color"])
    alpha = int(round(255 * opacity))

    pad = int(math.ceil(sz * 0.35)) + 8
    dim = int(math.ceil(sz + pad * 2))
    tile = Image.new("RGBA", (dim, dim), (0, 0, 0, 0))
    draw = ImageDraw.Draw(tile)
    tc = dim / 2.0
    r = sz * 0.44
    main_rgba = _parse_hex_rgba(col_str, alpha)
    white_rgba = (255, 255, 255, alpha)
    ink_rgba = (17, 17, 17, alpha)
    sw = max(2, int(round(sz * 0.065)))

    if kind == "anger_vein":
        # Classic 4-quadrant curved manga anger pop mark with crisp white outline
        arm = r * 0.72
        gap = r * 0.26
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            pts = [
                (tc + sx * gap, tc + sy * (gap + arm)),
                (tc + sx * gap * 1.15, tc + sy * gap * 1.15),
                (tc + sx * (gap + arm), tc + sy * gap),
            ]
            draw.line(pts, fill=white_rgba, width=sw + 5, joint="curve")
            draw.line(pts, fill=main_rgba, width=sw + 1, joint="curve")

    elif kind == "sweat_drop":
        # Glossy anime sweat drop with dark outline + specular white crescent
        pts: list[tuple[float, float]] = [(tc, tc - r * 1.05)]
        steps = 20
        for i in range(steps + 1):
            ang = math.radians(-10.0 + 200.0 * (i / steps))
            bx = tc + math.cos(ang) * r * 0.64
            by = tc + r * 0.24 + math.sin(ang) * r * 0.68
            pts.append((bx, by))
        draw.polygon(pts, fill=main_rgba, outline=ink_rgba)
        draw.line(pts + [pts[0]], fill=ink_rgba, width=max(2, sw - 1), joint="curve")
        # White shine highlight
        draw.ellipse(
            [tc - r * 0.34, tc + r * 0.02, tc - r * 0.12, tc + r * 0.42],
            fill=white_rgba,
        )

    elif kind == "sparkle":
        # Classic 4-point manga twinkle star + two mini companion stars
        def _star4(sx: float, sy: float, sr: float) -> list[tuple[float, float]]:
            inn = sr * 0.24
            return [
                (sx, sy - sr), (sx + inn, sy - inn),
                (sx + sr, sy), (sx + inn, sy + inn),
                (sx, sy + sr), (sx - inn, sy + inn),
                (sx - sr, sy), (sx - inn, sy - inn),
            ]
        big = _star4(tc, tc, r * 1.02)
        draw.polygon(big, fill=main_rgba, outline=ink_rgba)
        draw.line(big + [big[0]], fill=ink_rgba, width=max(2, sw - 1))
        core = _star4(tc, tc, r * 0.48)
        draw.polygon(core, fill=white_rgba)
        for ox, oy, sr in ((r * 0.72, -r * 0.64, r * 0.36), (-r * 0.70, r * 0.62, r * 0.28)):
            mini = _star4(tc + ox, tc + oy, sr)
            draw.polygon(mini, fill=main_rgba, outline=ink_rgba)

    elif kind == "shock_bolt":
        # Jagged electric comic lightning bolt
        pts = [
            (tc + r * 0.22, tc - r * 1.05),
            (tc - r * 0.56, tc + r * 0.04),
            (tc + r * 0.02, tc + r * 0.04),
            (tc - r * 0.28, tc + r * 1.05),
            (tc + r * 0.58, tc - r * 0.12),
            (tc - r * 0.02, tc - r * 0.12),
        ]
        draw.polygon(pts, fill=main_rgba, outline=ink_rgba)
        draw.line(pts + [pts[0]], fill=ink_rgba, width=max(2, sw - 1), joint="curve")

    elif kind == "heart_pop":
        # Glossy manga pop heart
        pts = []
        for i in range(48):
            t = (2.0 * math.pi * i) / 48.0
            hx = 16.0 * (math.sin(t) ** 3)
            hy = -(13.0 * math.cos(t) - 5.0 * math.cos(2 * t) - 2.0 * math.cos(3 * t) - math.cos(4 * t))
            pts.append((tc + hx * (r / 17.5), tc + hy * (r / 17.5)))
        draw.polygon(pts, fill=main_rgba, outline=white_rgba)
        draw.line(pts + [pts[0]], fill=ink_rgba, width=max(2, sw - 1), joint="curve")
        draw.ellipse([tc - r * 0.46, tc - r * 0.40, tc - r * 0.18, tc - r * 0.14], fill=white_rgba)

    elif kind == "gloom_lines":
        # Brooding vertical manga gloom streaks with staggered heights
        n_bars = 7
        span_w = r * 1.65
        for i in range(n_bars):
            fx = -0.5 + i / max(1, n_bars - 1)
            bx = tc + fx * span_w
            top_y = tc - r * (0.95 - 0.18 * (i % 2))
            bot_y = tc + r * (0.55 + 0.42 * _det_hash(i, 199))
            bw = max(2, int(round(sw * (0.7 + 0.45 * (i % 3 == 0)))))
            draw.line([(bx, top_y), (bx, bot_y)], fill=white_rgba, width=bw + 3)
            draw.line([(bx, top_y), (bx, bot_y)], fill=main_rgba, width=bw)

    if abs(rot) > 0.2:
        tile = tile.rotate(-rot, expand=True, resample=Image.Resampling.BICUBIC)
    px = int(round(cx - tile.width / 2.0))
    py = int(round(cy - tile.height / 2.0))
    img.paste(tile, (px, py), tile)
