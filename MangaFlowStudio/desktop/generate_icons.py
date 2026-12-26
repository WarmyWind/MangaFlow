"""Generate commercial-grade MangaFlowStudio desktop app icons and NSIS installer art.

Produces crisp, supersampled (1024x1024 -> LANCZOS) branded assets in `src-tauri/icons/`:
  - icon.png (512x512 RGBA)
  - 128x128@2x.png (256x256 RGBA)
  - 128x128.png (128x128 RGBA)
  - 32x32.png (32x32 RGBA)
  - icon.ico (multi-frame: 16, 24, 32, 48, 64, 128, 256)
  - Square30x30Logo.png .. StoreLogo.png (Windows MSIX/AppX standard sizes)
  - nsis-sidebar.bmp (164x314 24-bit BMP for NSIS welcome/finish page)
  - nsis-header.bmp (150x57 24-bit BMP for NSIS top header)

Design motif: Electric Indigo (#4f46e5) + Deep Obsidian (#0c0e14) rounded squircle,
dynamic manga panel split frame, glowing Amber Gold (#f59e0b -> #fbbf24) action slash,
and a crisp white-gold G-pen manga nib poised over an ink spark.
"""

from __future__ import annotations

import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont

STUDIO_ROOT = Path(__file__).resolve().parent.parent
ICONS_DIR = STUDIO_ROOT / "src-tauri" / "icons"


def _load_ui_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load crisp Windows UI or bundled font with clean fallback."""
    candidates: list[Path] = []
    win_fonts = Path(r"C:\Windows\Fonts")
    if bold:
        candidates += [
            win_fonts / "segoeuib.ttf",
            win_fonts / "seguisb.ttf",
            win_fonts / "arialbd.ttf",
            STUDIO_ROOT / "assets" / "fonts" / "SmileySans-Oblique.ttf",
            STUDIO_ROOT / "assets" / "fonts" / "ChillRoundM.ttf",
        ]
    else:
        candidates += [
            win_fonts / "seguisb.ttf",
            win_fonts / "segoeui.ttf",
            win_fonts / "arial.ttf",
            STUDIO_ROOT / "assets" / "fonts" / "ChillRoundM.ttf",
        ]
    for fp in candidates:
        if fp.is_file():
            try:
                return ImageFont.truetype(str(fp), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * max(0.0, min(1.0, t))


def _lerp_rgb(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return (
        int(round(_lerp(c1[0], c2[0], t))),
        int(round(_lerp(c1[1], c2[1], t))),
        int(round(_lerp(c1[2], c2[2], t))),
    )


def _rounded_squircle_mask(size: int, margin: int, radius: int) -> Image.Image:
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle(
        [margin, margin, size - margin - 1, size - margin - 1],
        radius=radius,
        fill=255,
    )
    return mask


def render_master_icon(size: int = 1024) -> Image.Image:
    """Render the 1024x1024 master MangaFlowStudio emblem."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    margin = int(size * 0.055)
    radius = int(size * 0.22)

    # 1. Rich electric indigo -> deep midnight diagonal gradient base
    bg = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    px = bg.load()
    c_tl = (79, 70, 229)   # Electric Indigo #4f46e5
    c_mid = (37, 29, 98)   # Deep Royal Indigo #251d62
    c_br = (12, 14, 24)    # Obsidian Studio #0c0e18
    cx_glow, cy_glow = size * 0.72, size * 0.26
    cx_amber, cy_amber = size * 0.24, size * 0.80

    for y in range(size):
        ny = y / (size - 1)
        for x in range(size):
            nx = x / (size - 1)
            diag = 0.55 * nx + 0.45 * ny
            if diag < 0.52:
                r, g, b = _lerp_rgb(c_tl, c_mid, diag / 0.52)
            else:
                r, g, b = _lerp_rgb(c_mid, c_br, (diag - 0.52) / 0.48)

            # Subtle cyan-indigo radial glow near top-right
            d1 = math.hypot(x - cx_glow, y - cy_glow) / (size * 0.52)
            if d1 < 1.0:
                w = (1.0 - d1) ** 2 * 0.45
                r = int(min(255, r + 56 * w))
                g = int(min(255, g + 140 * w))
                b = int(min(255, b + 255 * w))

            # Warm amber rim glow near bottom-left
            d2 = math.hypot(x - cx_amber, y - cy_amber) / (size * 0.55)
            if d2 < 1.0:
                w = (1.0 - d2) ** 2 * 0.38
                r = int(min(255, r + 245 * w))
                g = int(min(255, g + 148 * w))
                b = int(min(255, b + 20 * w))

            px[x, y] = (r, g, b, 255)

    mask = _rounded_squircle_mask(size, margin, radius)

    # Soft outer drop shadow
    shadow_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    shadow_fill = Image.new("RGBA", (size, size), (5, 7, 16, 150))
    shadow_layer.paste(shadow_fill, (0, int(size * 0.018)), mask)
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=int(size * 0.022)))
    img.alpha_composite(shadow_layer)

    # Paste clipped background
    clipped_bg = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    clipped_bg.paste(bg, (0, 0), mask)
    img.alpha_composite(clipped_bg)

    # 2. Subtle manga focus speed-lines emanating from center-right
    rays = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    rdraw = ImageDraw.Draw(rays)
    origin_x, origin_y = size * 0.56, size * 0.46
    for idx in range(28):
        angle = (idx / 28.0) * math.tau + 0.11
        inner_r = size * (0.28 + (idx % 3) * 0.04)
        outer_r = size * 0.72
        x1 = origin_x + math.cos(angle) * inner_r
        y1 = origin_y + math.sin(angle) * inner_r
        x2 = origin_x + math.cos(angle) * outer_r
        y2 = origin_y + math.sin(angle) * outer_r
        alpha = 22 if idx % 2 == 0 else 12
        rdraw.line([(x1, y1), (x2, y2)], fill=(224, 231, 255, alpha), width=max(2, int(size * 0.005)))
    rays_clipped = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    rays_clipped.paste(rays, (0, 0), mask)
    img.alpha_composite(rays_clipped)

    # 3. Crisp Manga Page Panel Split Frame (3-panel layout silhouette)
    frame_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    fdraw = ImageDraw.Draw(frame_layer)

    pad_l = int(size * 0.165)
    pad_t = int(size * 0.165)
    pad_r = int(size * 0.835)
    pad_b = int(size * 0.835)
    stroke_w = int(size * 0.018)

    # Outer glossy glass panel card
    fdraw.rounded_rectangle(
        [pad_l, pad_t, pad_r, pad_b],
        radius=int(size * 0.07),
        fill=(15, 20, 42, 165),
        outline=(165, 180, 252, 195),
        width=stroke_w,
    )

    # Diagonal gutter split creating dynamic manga panels
    gutter_w = int(size * 0.022)
    fdraw.line(
        [(pad_l + int(size * 0.03), int(size * 0.56)), (pad_r - int(size * 0.03), int(size * 0.42))],
        fill=(129, 140, 248, 220),
        width=gutter_w,
    )
    fdraw.line(
        [(int(size * 0.44), int(size * 0.52)), (int(size * 0.39), pad_b - int(size * 0.02))],
        fill=(129, 140, 248, 200),
        width=gutter_w,
    )

    # Glowing top-left manga speech-bubble motif inside upper-left panel
    fdraw.rounded_rectangle(
        [int(size * 0.225), int(size * 0.235), int(size * 0.44), int(size * 0.36)],
        radius=int(size * 0.05),
        fill=(255, 255, 255, 38),
        outline=(224, 231, 255, 165),
        width=max(2, int(size * 0.01)),
    )
    # Bubble tail
    fdraw.polygon(
        [
            (int(size * 0.29), int(size * 0.355)),
            (int(size * 0.255), int(size * 0.42)),
            (int(size * 0.345), int(size * 0.355)),
        ],
        fill=(224, 231, 255, 150),
    )

    img.alpha_composite(frame_layer)

    # 4. Luminous Amber Gold Dynamic Flow Arc (the "Flow" stroke behind the nib)
    arc_glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    adraw = ImageDraw.Draw(arc_glow)
    flow_pts = [
        (size * 0.20, size * 0.77),
        (size * 0.32, size * 0.68),
        (size * 0.46, size * 0.67),
        (size * 0.56, size * 0.75),
        (size * 0.70, size * 0.76),
        (size * 0.80, size * 0.69),
    ]
    adraw.line(flow_pts, fill=(245, 158, 11, 210), width=int(size * 0.055), joint="curve")
    arc_glow_blur = arc_glow.filter(ImageFilter.GaussianBlur(radius=int(size * 0.028)))
    img.alpha_composite(arc_glow_blur)

    arc_sharp = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    asdraw = ImageDraw.Draw(arc_sharp)
    # Tapered ribbon polygon for crisp gold ink swoosh
    ribbon = [
        (size * 0.19, size * 0.78),
        (size * 0.33, size * 0.66),
        (size * 0.49, size * 0.64),
        (size * 0.62, size * 0.72),
        (size * 0.79, size * 0.68),
        (size * 0.64, size * 0.78),
        (size * 0.47, size * 0.71),
        (size * 0.34, size * 0.73),
    ]
    asdraw.polygon(ribbon, fill=(251, 191, 36, 245))
    # Bright specular highlight along swoosh
    asdraw.line(
        [(size * 0.23, size * 0.75), (size * 0.36, size * 0.67), (size * 0.51, size * 0.67), (size * 0.74, size * 0.71)],
        fill=(254, 243, 199, 225),
        width=int(size * 0.014),
        joint="curve",
    )
    img.alpha_composite(arc_sharp)

    # 5. Bold Hero Manga G-Pen Nib (tilted 42 deg pointing toward bottom-left ink spark)
    nib_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ndraw = ImageDraw.Draw(nib_layer)

    # Helper to rotate points around center (0.54, 0.48)
    piv_x, piv_y = size * 0.54, size * 0.48
    theta = math.radians(-42)
    ct, st = math.cos(theta), math.sin(theta)

    def rot(dx: float, dy: float) -> tuple[float, float]:
        rx = dx * ct - dy * st
        ry = dx * st + dy * ct
        return (piv_x + rx * size, piv_y + ry * size)

    # Pen barrel / gold collar at top-right
    collar_pts = [rot(-0.085, -0.34), rot(0.085, -0.34), rot(0.095, -0.22), rot(-0.095, -0.22)]
    ndraw.polygon(collar_pts, fill=(245, 158, 11, 255))
    collar_hi = [rot(-0.06, -0.33), rot(0.015, -0.33), rot(0.02, -0.23), rot(-0.065, -0.23)]
    ndraw.polygon(collar_hi, fill=(253, 224, 71, 240))

    # G-Pen metallic nib outer body (left bright pearl facet, right cool silver-indigo facet)
    left_facet = [
        rot(0.0, 0.27),      # sharp tip
        rot(-0.055, 0.06),
        rot(-0.135, -0.04),  # G-pen wing left
        rot(-0.095, -0.22),  # base left
        rot(0.0, -0.22),     # centerline base
    ]
    right_facet = [
        rot(0.0, 0.27),      # sharp tip
        rot(0.0, -0.22),     # centerline base
        rot(0.095, -0.22),   # base right
        rot(0.135, -0.04),   # G-pen wing right
        rot(0.055, 0.06),
    ]
    ndraw.polygon(left_facet, fill=(248, 250, 252, 255))
    ndraw.polygon(right_facet, fill=(199, 210, 254, 255))

    # Crisp dark metallic outline around nib
    nib_outline = [
        rot(0.0, 0.27),
        rot(-0.055, 0.06),
        rot(-0.135, -0.04),
        rot(-0.095, -0.22),
        rot(0.095, -0.22),
        rot(0.135, -0.04),
        rot(0.055, 0.06),
    ]
    ndraw.polygon(nib_outline, outline=(15, 23, 42, 235), width=int(size * 0.013))

    # Center ink slit & vent hole
    ndraw.line([rot(0.0, 0.265), rot(0.0, 0.01)], fill=(30, 27, 75, 255), width=int(size * 0.015))
    hx, hy = rot(0.0, -0.01)
    hr = size * 0.032
    ndraw.ellipse([hx - hr, hy - hr, hx + hr, hy + hr], fill=(79, 70, 229, 255), outline=(30, 27, 75, 255), width=int(size * 0.009))

    # Drop shadow under nib for depth
    nib_shadow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ns_alpha = nib_layer.split()[3]
    nib_shadow.paste(Image.new("RGBA", (size, size), (6, 8, 20, 175)), (int(size * 0.014), int(size * 0.022)), ns_alpha)
    nib_shadow = nib_shadow.filter(ImageFilter.GaussianBlur(radius=int(size * 0.016)))
    img.alpha_composite(nib_shadow)
    img.alpha_composite(nib_layer)

    # 6. Glowing Amber + White Four-Point Star Spark near nib tip
    sx, sy = rot(0.0, 0.30)
    spark_glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    sgdraw = ImageDraw.Draw(spark_glow)
    sr = size * 0.085
    sgdraw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(251, 191, 36, 215))
    spark_glow = spark_glow.filter(ImageFilter.GaussianBlur(radius=int(size * 0.025)))
    img.alpha_composite(spark_glow)

    spark = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    spdraw = ImageDraw.Draw(spark)
    r_big = size * 0.072
    r_sm = size * 0.021
    star_pts = [
        (sx, sy - r_big),
        (sx + r_sm, sy - r_sm),
        (sx + r_big, sy),
        (sx + r_sm, sy + r_sm),
        (sx, sy + r_big),
        (sx - r_sm, sy + r_sm),
        (sx - r_big, sy),
        (sx - r_sm, sy - r_sm),
    ]
    spdraw.polygon(star_pts, fill=(255, 251, 235, 255))
    img.alpha_composite(spark)

    # 7. Subtle glossy inner border bevel on the squircle
    bevel = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    bdraw = ImageDraw.Draw(bevel)
    bdraw.rounded_rectangle(
        [margin + 3, margin + 3, size - margin - 4, size - margin - 4],
        radius=radius - 2,
        outline=(199, 210, 254, 110),
        width=max(3, int(size * 0.01)),
    )
    img.alpha_composite(bevel)
    return img


def render_nsis_sidebar(master_icon: Image.Image) -> Image.Image:
    """Render 164x314 24-bit RGB BMP sidebar banner (2x supersampled) for the 2100 Edition NSIS wizard."""
    scale = 2
    w, h = 164 * scale, 314 * scale
    bg = Image.new("RGBA", (w, h), (8, 10, 16, 255))
    px = bg.load()

    # Spatial Obsidian (#080a10) with luminous top-right indigo/cyan aura and warm bottom-left amber horizon
    c_top = (14, 18, 38)
    c_mid = (10, 12, 22)
    c_bot = (8, 10, 16)
    for y in range(h):
        ny = y / (h - 1)
        for x in range(w):
            nx = x / (w - 1)
            if ny < 0.5:
                r, g, b = _lerp_rgb(c_top, c_mid, ny / 0.5)
            else:
                r, g, b = _lerp_rgb(c_mid, c_bot, (ny - 0.5) / 0.5)

            # Electric indigo + cyan halo behind emblem
            d1 = math.hypot((nx - 0.52) * 1.15, (ny - 0.30) * 1.8)
            if d1 < 0.72:
                wt = ((0.72 - d1) / 0.72) ** 2
                r = int(min(255, r + 88 * wt))
                g = int(min(255, g + 96 * wt))
                b = int(min(255, b + 235 * wt))

            # Subtle cyan prism glint top-right
            d2 = math.hypot((nx - 0.85) * 1.3, (ny - 0.14) * 2.0)
            if d2 < 0.55:
                wt = ((0.55 - d2) / 0.55) ** 2 * 0.5
                r = int(min(255, r + 56 * wt))
                g = int(min(255, g + 189 * wt))
                b = int(min(255, b + 248 * wt))

            # Warm molten amber accent glow near bottom
            d3 = math.hypot((nx - 0.28) * 1.1, (ny - 0.88) * 2.1)
            if d3 < 0.70:
                wt = ((0.70 - d3) / 0.70) ** 2 * 0.42
                r = int(min(255, r + 245 * wt))
                g = int(min(255, g + 158 * wt))
                b = int(min(255, b + 16 * wt))

            px[x, y] = (r, g, b, 255)

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)

    # Subtle 2100 spatial precision grid
    step = 24 * scale
    for gx in range(0, w, step):
        odraw.line([(gx, 0), (gx, h)], fill=(148, 163, 184, 14), width=1)
    for gy in range(0, h, step):
        odraw.line([(0, gy), (w, gy)], fill=(148, 163, 184, 14), width=1)

    # Luminous prism halo ring framing the emblem
    ring_cx, ring_cy = w // 2, int(h * 0.285)
    ring_r = int(58 * scale)
    odraw.ellipse(
        [ring_cx - ring_r, ring_cy - ring_r, ring_cx + ring_r, ring_cy + ring_r],
        outline=(129, 140, 248, 110),
        width=2,
    )
    odraw.ellipse(
        [ring_cx - ring_r - 12, ring_cy - ring_r - 12, ring_cx + ring_r + 12, ring_cy + ring_r + 12],
        outline=(56, 189, 248, 52),
        width=2,
    )

    # Diagonal metallic indigo/amber luxury laser stripes near bottom
    odraw.polygon([(0, h - 70), (w, h - 104), (w, h - 94), (0, h - 60)], fill=(245, 158, 11, 235))
    odraw.polygon([(0, h - 52), (w, h - 86), (w, h - 81), (0, h - 47)], fill=(99, 102, 241, 195))
    odraw.rectangle([w - 2, 0, w, h], fill=(79, 70, 229, 90))
    bg.alpha_composite(overlay)

    # Paste crisp hero emblem
    icon_dim = 98 * scale
    icon_small = master_icon.resize((icon_dim, icon_dim), Image.Resampling.LANCZOS)
    bg.alpha_composite(icon_small, ((w - icon_dim) // 2, ring_cy - icon_dim // 2))

    # Crisp 2100 Edition Typography Lockup
    tdraw = ImageDraw.Draw(bg)
    font_brand = _load_ui_font(17 * scale, bold=True)
    font_ver = _load_ui_font(10 * scale, bold=True)
    font_sub = _load_ui_font(8 * scale, bold=False)

    # Centered "MangaFlow" + "Studio"
    y_brand = int(h * 0.515)
    brand_text = "MangaFlow"
    bb = tdraw.textbbox((0, 0), brand_text, font=font_brand)
    bw = bb[2] - bb[0]
    tdraw.text(((w - bw) // 2, y_brand), brand_text, font=font_brand, fill=(248, 250, 252, 255))

    studio_text = "STUDIO"
    sb = tdraw.textbbox((0, 0), studio_text, font=font_brand)
    sw = sb[2] - sb[0]
    tdraw.text(((w - sw) // 2, y_brand + 21 * scale), studio_text, font=font_brand, fill=(199, 210, 254, 255))

    # Frosted pill badge: "2.0 · 2100 EDITION"
    pill_text = "2.0 · 2100 EDITION"
    pb = tdraw.textbbox((0, 0), pill_text, font=font_ver)
    pw = (pb[2] - pb[0]) + 20 * scale
    ph = 20 * scale
    px0 = (w - pw) // 2
    py0 = int(h * 0.675)
    tdraw.rounded_rectangle(
        [px0, py0, px0 + pw, py0 + ph],
        radius=ph // 2,
        fill=(49, 46, 129, 175),
        outline=(251, 191, 36, 220),
        width=2,
    )
    tdraw.text(
        (px0 + (pw - (pb[2] - pb[0])) // 2, py0 + (ph - (pb[3] - pb[1])) // 2 - 2),
        pill_text,
        font=font_ver,
        fill=(254, 243, 199, 255),
    )

    # Micro tagline at bottom
    tag = "ZERO-VRAM · AI MANGA"
    tb = tdraw.textbbox((0, 0), tag, font=font_sub)
    tw = tb[2] - tb[0]
    tdraw.text(((w - tw) // 2, h - 24 * scale), tag, font=font_sub, fill=(148, 163, 184, 225))

    return bg.convert("RGB").resize((164, 314), Image.Resampling.LANCZOS)


def render_nsis_header(master_icon: Image.Image) -> Image.Image:
    """Render 150x57 24-bit RGB BMP header image (2x supersampled) for the 2100 Edition NSIS pages."""
    scale = 2
    w, h = 150 * scale, 57 * scale
    bg = Image.new("RGBA", (w, h), (8, 10, 16, 255))
    px = bg.load()
    for y in range(h):
        ny = y / (h - 1)
        for x in range(w):
            nx = x / (w - 1)
            r, g, b = _lerp_rgb((8, 10, 16), (38, 33, 108), nx * 0.85 + ny * 0.15)
            # Subtle cyan sheen near icon
            d = math.hypot((nx - 0.82) * 1.8, (ny - 0.48) * 1.4)
            if d < 0.6:
                wt = ((0.6 - d) / 0.6) ** 2 * 0.45
                r = int(min(255, r + 56 * wt))
                g = int(min(255, g + 189 * wt))
                b = int(min(255, b + 248 * wt))
            px[x, y] = (r, g, b, 255)

    draw = ImageDraw.Draw(bg)
    # Bottom luminous amber-to-indigo accent hairline
    for x in range(w):
        t = x / (w - 1)
        col = _lerp_rgb((245, 158, 11), (99, 102, 241), t)
        draw.line([(x, h - 5), (x, h)], fill=(*col, 255))

    # Crisp left-aligned "MangaFlowStudio" + "2.0 · 2100"
    font_title = _load_ui_font(11 * scale, bold=True)
    font_badge = _load_ui_font(8 * scale, bold=True)
    draw.text((10 * scale, 11 * scale), "MangaFlowStudio", font=font_title, fill=(248, 250, 252, 255))
    draw.text((10 * scale, 28 * scale), "2.0 · 2100 EDITION", font=font_badge, fill=(251, 191, 36, 245))

    icon_mini = master_icon.resize((40 * scale, 40 * scale), Image.Resampling.LANCZOS)
    bg.alpha_composite(icon_mini, (w - 46 * scale, 7 * scale))
    return bg.convert("RGB").resize((150, 57), Image.Resampling.LANCZOS)


def main() -> int:
    ICONS_DIR.mkdir(parents=True, exist_ok=True)
    master = render_master_icon(1024)

    png_targets: list[tuple[str, int]] = [
        ("icon.png", 512),
        ("128x128@2x.png", 256),
        ("128x128.png", 128),
        ("32x32.png", 32),
        ("Square30x30Logo.png", 30),
        ("Square44x44Logo.png", 44),
        ("Square71x71Logo.png", 71),
        ("Square89x89Logo.png", 89),
        ("Square107x107Logo.png", 107),
        ("Square142x142Logo.png", 142),
        ("Square150x150Logo.png", 150),
        ("Square284x284Logo.png", 284),
        ("Square310x310Logo.png", 310),
        ("StoreLogo.png", 50),
    ]
    for fname, dim in png_targets:
        resized = master.resize((dim, dim), Image.Resampling.LANCZOS)
        resized.save(ICONS_DIR / fname, format="PNG")

    # Multi-resolution Windows .ico
    ico_sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    master.save(ICONS_DIR / "icon.ico", format="ICO", sizes=ico_sizes)

    # NSIS BMPs (strictly 24-bit uncompressed RGB BMP as required by NSIS MUI2)
    render_nsis_sidebar(master).save(ICONS_DIR / "nsis-sidebar.bmp", format="BMP")
    render_nsis_header(master).save(ICONS_DIR / "nsis-header.bmp", format="BMP")

    print(f"Generated {len(png_targets) + 3} icon assets in {ICONS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
