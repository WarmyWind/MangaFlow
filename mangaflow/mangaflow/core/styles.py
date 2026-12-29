"""Professional manga style presets and autonomous style customization engine."""

from __future__ import annotations

import re
from typing import Any
from .models import ColorMode, ReadingDirection, RedrawMode, StyleSpec, TextOrientation


STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "monochrome_seinen": {
        "name": "青年黑白网点日漫 (Seinen B&W Screentone)",
        "genre_tone": "seinen",
        "color_mode": ColorMode.MONOCHROME,
        "art_style": (
            "professional Japanese seinen manga page artwork, crisp G-pen ink lineart with dynamic line weight, "
            "authentic halftone dot screentone shading, delicate ink cross-hatching, cinematic high-contrast black and white"
        ),
        "line_style": "confident G-pen black ink lines, tapered shadows, fine architectural detail",
        "color_palette": "strictly pure black ink, crisp white paper, layered neutral grayscale halftone screentones, zero color",
        "reading_direction": ReadingDirection.RTL,
        "text_orientation": TextOrientation.VERTICAL,
        "screentone_preset": "medium",
    },
    "shonen_action_ink": {
        "name": "少年热血强反差日漫 (Shonen High-Impact Ink)",
        "genre_tone": "shonen",
        "color_mode": ColorMode.MONOCHROME,
        "art_style": (
            "professional Japanese shonen action manga artwork, bold dynamic brush-and-G-pen ink linework, "
            "dramatic solid black beta fills, expressive kinetic impact lines, punchy halftone screentones"
        ),
        "line_style": "energetic thick-to-thin brush ink strokes, sharp dramatic angular shadows",
        "color_palette": "strictly high-contrast pure black and white ink with crisp grayscale screentones, zero color",
        "reading_direction": ReadingDirection.RTL,
        "text_orientation": TextOrientation.VERTICAL,
        "screentone_preset": "dark",
    },
    "color_to_screentone": {
        "name": "彩绘转超级网点黑白日漫 (Color-First -> s10/s11 Screentone)",
        "genre_tone": "seinen",
        "color_mode": ColorMode.COLOR_TO_SCREENTONE,
        "art_style": (
            "high-detail Japanese anime manga illustration with clean dark ink outlines, clear cel-shaded lighting planes, "
            "distinct light and shadow separation ready for halftone screentone conversion"
        ),
        "line_style": "crisp dark ink outlines with clear silhouette separation",
        "color_palette": "balanced mid-value anime cel colors with strong value contrast between hair, skin, clothes, and background",
        "reading_direction": ReadingDirection.RTL,
        "text_orientation": TextOrientation.VERTICAL,
        "screentone_preset": "medium",
    },
    "full_color_anime": {
        "name": "日系电影感全彩漫画 (Full-Color Cinematic Anime Manga)",
        "genre_tone": "fantasy",
        "color_mode": ColorMode.FULL_COLOR,
        "art_style": (
            "professional full-color Japanese anime manga artwork, refined crisp ink lineart, rich cinematic cel-and-painterly lighting, "
            "atmospheric depth, luminous rim lighting, filmic color grading"
        ),
        "line_style": "fine colored-ink linework, clean anime draftsmanship",
        "color_palette": "harmonious vibrant cinematic color palette with natural bounce light and atmospheric perspective",
        "reading_direction": ReadingDirection.RTL,
        "text_orientation": TextOrientation.VERTICAL,
    },
    "webtoon_color": {
        "name": "全彩精绘条漫/国漫 (Modern Full-Color Webtoon / Manhua)",
        "genre_tone": "general",
        "color_mode": ColorMode.FULL_COLOR,
        "art_style": (
            "high-end modern full-color digital manhua / webtoon illustration, sleek clean lineart, "
            "polished glossy cel shading, luminous ambient occlusion, refined character beauty"
        ),
        "line_style": "clean sleek digital pen lineart with tinted line highlights",
        "color_palette": "bright modern editorial anime palette, rich saturation and soft gradients",
        "reading_direction": ReadingDirection.LTR,
        "text_orientation": TextOrientation.HORIZONTAL,
    },
    "watercolor_shojo": {
        "name": "水彩淡彩少女漫画 (Watercolor Soft Shojo)",
        "genre_tone": "shojo",
        "color_mode": ColorMode.WATERCOLOR,
        "art_style": (
            "delicate Japanese shojo manga illustration, fine feathery maru-pen ink lineart, "
            "transparent hand-painted watercolor washes, gentle paper grain, luminous airy atmosphere"
        ),
        "line_style": "delicate thin maru-pen lines, expressive eyelashes and flowing hair strands",
        "color_palette": "soft translucent pastel watercolor washes with generous luminous white paper breathing room",
        "reading_direction": ReadingDirection.RTL,
        "text_orientation": TextOrientation.VERTICAL,
    },
    "cyberpunk_duotone": {
        "name": "双色专印赛博青年漫 (Duotone Monochrome + Spot Accent)",
        "genre_tone": "seinen",
        "color_mode": ColorMode.DUOTONE,
        "accent_color": "crimson red",
        "art_style": (
            "avant-garde Japanese cyberpunk seinen manga artwork, razor-sharp black ink linework and heavy neo-noir shadows, "
            "monochrome black-and-white halftone tones with dramatic selective spot-color accents"
        ),
        "line_style": "razor-sharp technical ink linework, stark noir shadows",
        "color_palette": "strictly monochrome black, white, and cool grayscale EXCEPT selective crimson red spot-color highlights",
        "reading_direction": ReadingDirection.RTL,
        "text_orientation": TextOrientation.VERTICAL,
    },
    "guofeng_ink_wash": {
        "name": "古风水墨武侠漫画 (Chinese Ink-Wash / Wuxia Brush)",
        "genre_tone": "seinen",
        "color_mode": ColorMode.INK_WASH,
        "art_style": (
            "masterwork Chinese wuxia guofeng manga illustration, expressive calligraphy ink brushwork, "
            "flowing xuan-paper ink wash gradients, subtle mineral pigment accents, dramatic negative space"
        ),
        "line_style": "calligraphic variable-pressure ink brush strokes with dry-brush flying white",
        "color_palette": "sumi ink blacks and misty grays with restrained muted mineral cinnabar and jade-cyan washes",
        "reading_direction": ReadingDirection.LTR,
        "text_orientation": TextOrientation.VERTICAL,
    },
    "seinen_gritty_realistic": {
        "name": "硬派写实青年漫 (Gritty Realistic Seinen / Heavy Cross-Hatching)",
        "genre_tone": "seinen",
        "color_mode": ColorMode.MONOCHROME,
        "art_style": (
            "ultra-detailed gritty mature Japanese seinen manga artwork (in the editorial tradition of prestige seinen magazines), "
            "realistic anatomical proportions, intricate dense pen cross-hatching, weathered cloth & stone textures, stark chiaroscuro ink shadows"
        ),
        "line_style": "dense textured G-pen & dry-brush ink hatching, realistic facial bone structure and sharp eyes",
        "color_palette": "strictly stark high-contrast pure black ink, deep shadow hatching, crisp white highlights, restrained fine screentone",
        "anatomy_proportion": "realistic 7.5-head mature adult proportions, realistic smaller expressive eyes, defined jaw and nose bridge (avoid large moe/shonen eyes)",
        "reading_direction": ReadingDirection.RTL,
        "text_orientation": TextOrientation.VERTICAL,
        "screentone_preset": "dark",
    },
    "retro_90s_anime": {
        "name": "90年代复古赛璐璐漫改风 (Retro 1990s Cel Anime Manga)",
        "genre_tone": "retro",
        "color_mode": ColorMode.FULL_COLOR,
        "art_style": (
            "authentic 1990s hand-painted Japanese cel anime graphic novel style, crisp hand-inked outlines, "
            "rich hand-painted gouache backgrounds, subtle film grain, nostalgic dramatic twilight highlights"
        ),
        "line_style": "classic 90s hand-drawn dark ink outlines with sharp angular hair shading",
        "color_palette": "rich vintage 1990s cel palette with warm shadow hues, soft halation bloom, and painted gouache skies",
        "anatomy_proportion": "classic 1990s sleek anime proportions with crisp angular features and sharp eyelashes",
        "reading_direction": ReadingDirection.RTL,
        "text_orientation": TextOrientation.VERTICAL,
    },
    "franco_belgian_ligne_claire": {
        "name": "欧漫清晰线彩绘 (Franco-Belgian Ligne Claire Comic)",
        "genre_tone": "general",
        "color_mode": ColorMode.FULL_COLOR,
        "art_style": (
            "classic European Bande Dessinee Ligne Claire graphic novel artwork, uniform crisp black ink contour lines, "
            "clean architectural precision, flat harmonious sunlit color planes with minimal hatching"
        ),
        "line_style": "clean continuous uniform-weight black ink contours, architectural drafting clarity",
        "color_palette": "harmonious editorial European matte color washes with clean shadow planes",
        "is_anime_like": False,
        "reading_direction": ReadingDirection.LTR,
        "text_orientation": TextOrientation.HORIZONTAL,
    },
    "noir_graphic_novel": {
        "name": "硬汉黑白红美漫/新黑色电影 (Hardboiled Noir Graphic Novel)",
        "genre_tone": "noir",
        "color_mode": ColorMode.DUOTONE,
        "accent_color": "crimson red",
        "art_style": (
            "stark hardboiled noir graphic novel artwork, bold expressionist solid black ink silhouettes, "
            "razor-sharp white negative-space rim lighting, rain-slicked shadows with rare piercing crimson spot color"
        ),
        "line_style": "bold brush-inked solid blacks, dramatic chiaroscuro negative-space silhouettes",
        "color_palette": "pure solid black and stark white with minimal halftone and rare selective crimson red accents",
        "anatomy_proportion": "chiseled realistic comic proportions, heavy brow shadows, dramatic angular profiles",
        "is_anime_like": False,
        "reading_direction": ReadingDirection.LTR,
        "text_orientation": TextOrientation.HORIZONTAL,
    },
    "american_superhero_comic": {
        "name": "欧美漫威/DC 超级英雄美漫 (American Superhero Comic)",
        "genre_tone": "shonen",
        "color_mode": ColorMode.FULL_COLOR,
        "art_style": (
            "modern prestige American superhero single full-bleed panel graphic novel artwork, bold dynamic brush-and-quill "
            "black ink spotting, heavy dramatic chiaroscuro shadow blocks, crisp anatomical ink cross-hatching, punchy saturated color grading"
        ),
        "line_style": "bold brush-and-quill black ink contours with decisive solid black ink spotting and anatomical hatching",
        "color_palette": "punchy saturated flagship graphic novel color grading with dramatic rim highlights and subtle print texture",
        "anatomy_proportion": "heroic athletic anatomy with chiseled facial structure and dynamic foreshortening",
        "is_anime_like": False,
        "reading_direction": ReadingDirection.LTR,
        "text_orientation": TextOrientation.HORIZONTAL,
    },
    "painterly_fantasy_impasto": {
        "name": "厚涂奇幻史诗 / 轻小说插画漫 (Painterly Semi-Impasto Fantasy)",
        "genre_tone": "fantasy",
        "color_mode": ColorMode.FULL_COLOR,
        "art_style": (
            "prestige epic fantasy light-novel cover and graphic novel illustration rendered in rich digital semi-impasto "
            "painterly brushwork, luminous volumetric god-rays, dramatic golden-hour rim lighting, ornate textured armor and architecture"
        ),
        "line_style": "expressive painterly brushstrokes balanced with refined crisp facial draftsmanship",
        "color_palette": "rich oil-and-gouache epic fantasy palette with warm golden rim light and atmospheric depth",
        "is_anime_like": False,
        "reading_direction": ReadingDirection.RTL,
        "text_orientation": TextOrientation.VERTICAL,
    },
    "shojo_sparkle_romance": {
        "name": "少女浪漫粉彩花绘 (Shōjo Sparkle Pastel Romance)",
        "genre_tone": "shojo",
        "color_mode": ColorMode.WATERCOLOR,
        "art_style": (
            "delicate romantic Japanese shojo manga full-color illustration, ultra-fine feathery maru-pen tinted ink outlines, "
            "luminous sparkling jewel-like eyes, dreamy pastel rose and lavender watercolor washes, softly drifting flower petals"
        ),
        "line_style": "ultra-fine delicate maru-pen tinted outlines with expressive eyelashes and silky flowing hair",
        "color_palette": "dreamy translucent pastel rose, lavender, and warm peach watercolor washes with dappled light motes",
        "is_anime_like": True,
        "reading_direction": ReadingDirection.RTL,
        "text_orientation": TextOrientation.VERTICAL,
    },
    "chibi_4koma_cozy": {
        "name": "Q版萌系四格 / 治愈日常绘本 (Chibi Cozy Slice-of-Life)",
        "genre_tone": "comedy",
        "color_mode": ColorMode.FULL_COLOR,
        "art_style": (
            "adorable cozy Japanese chibi slice-of-life picture-book illustration, charming super-deformed proportions, "
            "clean warm rounded hand-inked outlines, cheerful pastel gouache flat washes, uncluttered cozy everyday props"
        ),
        "line_style": "clean warm brown rounded hand-inked outlines with expressive bouncy comedic acting",
        "color_palette": "cheerful warm pastel gouache and colored-pencil palette with sunny storybook coziness",
        "anatomy_proportion": "2.5-to-3-head super-deformed cute chibi proportions with rounded expressive faces",
        "is_anime_like": True,
        "reading_direction": ReadingDirection.RTL,
        "text_orientation": TextOrientation.VERTICAL,
    },
    "cinematic_3d_comic": {
        "name": "电影级 3D CG 漫画 (Cinematic 3D CG Comic)",
        "genre_tone": "seinen",
        "color_mode": ColorMode.FULL_COLOR,
        "art_style": (
            "cinematic high-end 3D CGI graphic novel frame rendered in modern volumetric path-traced 3D engine, "
            "sculpted 3D character models with physically-based PBR materials (woven cloth, brushed metal, "
            "subsurface skin scattering, volumetric hair strands), dramatic volumetric cinema lighting and filmic depth of field"
        ),
        "line_style": "zero 2D ink outlines; sculptural 3D rim highlights, crisp ambient occlusion, physically-based edge speculars",
        "color_palette": "filmic HDR cinematic lighting with rich volumetric bounce light, natural skin tones, and deep 3D shadow depth",
        "anatomy_proportion": "sculpted realistic-stylized 3D character proportions with solid volumetric facial structure and expressive eyes",
        "reading_direction": ReadingDirection.LTR,
        "text_orientation": TextOrientation.HORIZONTAL,
    },
    "stylized_3d_anime": {
        "name": "次世代 3D 动漫渲染 (Stylized 3D Anime Cinema)",
        "genre_tone": "shonen",
        "color_mode": ColorMode.FULL_COLOR,
        "art_style": (
            "high-budget theatrical 3D CGI anime film rendering, expressive volumetric 3D sculpted character geometry "
            "with luminous global illumination, clean subsurface skin shading, silky sculpted 3D hair volume, "
            "and richly modeled 3D environments with volumetric atmosphere"
        ),
        "line_style": "zero flat 2D outlines; smooth sculpted 3D bevels, luminous rim highlights, and clean global illumination",
        "color_palette": "vibrant theatrical 3D anime global illumination with luminous rim light, atmospheric haze, and polished material reflections",
        "anatomy_proportion": "expressive stylized 3D theatrical anime proportions with clean sculpted silhouettes",
        "reading_direction": ReadingDirection.RTL,
        "text_orientation": TextOrientation.VERTICAL,
    },
}


_THREE_D_PRESET_IDS: frozenset[str] = frozenset({"cinematic_3d_comic", "stylized_3d_anime"})
_THREE_D_POS_RE = re.compile(r"\b(3d\s*cgi|3d\s*cg|3d\s*anime|3d\s*render|path-traced\s*3d|volumetric\s*3d|unreal\s*engine|octane\s*render|pbr\s*materials?)\b", re.I)
_THREE_D_NEGATED_RE = re.compile(r"\b(?:no|zero|without|not|avoid|discard)\s+(?:all\s+)?(?:3d|cgi|pbr)\b", re.I)


def is_3d_style(style: StyleSpec, redraw_mode: RedrawMode | None = None) -> bool:
    """Return True when the target style or redraw mode intentionally renders volumetric 3D CGI."""
    if redraw_mode == RedrawMode.THREE_D_TO_2D:
        return False
    if redraw_mode == RedrawMode.TWO_D_TO_3D:
        return True
    if style.preset in _THREE_D_PRESET_IDS:
        return True
    cleaned = _THREE_D_NEGATED_RE.sub(" ", style.art_style or "")
    return bool(_THREE_D_POS_RE.search(cleaned))


# Danbooru style tags corresponding to each ColorMode (used for ComfyUI/Anima/SDXL)
COLOR_MODE_DANBOORU_POSITIVE: dict[ColorMode, str] = {
    ColorMode.MONOCHROME: "monochrome, greyscale, manga, ink, screentone, halftone, high contrast",
    ColorMode.COLOR_TO_SCREENTONE: "anime coloring, clean lineart, cel shading, sharp focus, high contrast",
    ColorMode.FULL_COLOR: "full color, anime coloring, cinematic lighting, detailed background, clean lineart",
    ColorMode.WATERCOLOR: "watercolor (medium), traditional media, soft lighting, delicate lineart, pastel colors",
    ColorMode.DUOTONE: "greyscale, monochrome, spot color, limited palette, high contrast, manga, ink",
    ColorMode.INK_WASH: "ink (medium), sumi-e, watercolor (medium), traditional media, brush strokes, muted colors",
}

COLOR_MODE_DANBOORU_NEGATIVE: dict[ColorMode, str] = {
    ColorMode.MONOCHROME: (
        "color, full color, colored, color splash, red tint, blue tint, pink tint, orange tint, yellow tint, sepia, "
        "gradient background, photographic bokeh, gaussian blur, out-of-focus soft digital blur, lens blur, "
        "airbrush gradient, smooth digital airbrush, 3d plastic shine, soft focus background"
    ),
    ColorMode.COLOR_TO_SCREENTONE: "muddy lighting, blurry, painterly mess, low contrast, photo, 3d render",
    ColorMode.FULL_COLOR: "monochrome, greyscale, unfinished sketch, flat dull colors, 3d render",
    ColorMode.WATERCOLOR: "harsh neon colors, heavy black shadow blocks, 3d render, plastic sheen",
    ColorMode.DUOTONE: "rainbow, full color, multicolored, pastel, 3d render",
    ColorMode.INK_WASH: "neon colors, plastic 3d render, western cartoon, flat vector",
}

# Genre guidance passed to LLM Director (adapted from manga-editor-desu panel-composition.js)
GENRE_DIRECTOR_GUIDANCE: dict[str, str] = {
    "general": (
        "平衡节奏作品。依据读者每格新获知的信息（在哪 → 谁在场 → 做什么 → 感受什么）动态切换远中近景；"
        "避免连续 3 格使用相同景别。"
    ),
    "seinen": (
        "青年写实向。环境与人物同等重要，善用广角建立格、背影与静物停顿营造氛围与真实感；"
        "情绪克制，用微动作、视线错开与阴影替代夸张表情。"
    ),
    "shonen": (
        "少年热血向。每页向一个核心爆发点蓄力（前几格紧凑蓄势，关键格用斜切/纵向大格或满页出血配合仰拍与速度线解放）。"
    ),
    "shojo": (
        "少女细腻向。聚焦情感流动与细节特写（睫毛、指尖、衣角、光斑），善用留白与淡化背景突出人物内心。"
    ),
    "fantasy": (
        "史诗奇幻向。强调世界观建筑/地貌尺度对比（渺小人物 vs 宏大场景）与魔法/光影层次。"
    ),
    "comedy": (
        "轻松喜剧向。节奏明快，善用 4 格起承转合、夸张反差反应格与精准吐槽留白。"
    ),
    "adult": (
        "强人物聚焦向。场景只需在切换时以一格远景交代，其余格将重心聚焦在人物神态、肢体互动与局部特写。"
    ),
}


def build_style_spec(preset: str = "monochrome_seinen", overrides: dict[str, Any] | None = None) -> StyleSpec:
    """Create a StyleSpec from a preset name plus arbitrary user overrides (color, style, direction, etc.)."""
    if preset not in STYLE_PRESETS:
        available = ", ".join(sorted(STYLE_PRESETS))
        raise ValueError(f"Unknown style preset '{preset}'. Available presets: {available}")
    data: dict[str, Any] = {"preset": preset, **STYLE_PRESETS[preset]}
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                data[k] = v
    # Synchronize accent_color into color_palette if user customized duotone accent color
    spec = StyleSpec(**data)
    if spec.color_mode == ColorMode.DUOTONE and spec.accent_color:
        if spec.accent_color.lower() not in spec.color_palette.lower():
            spec.color_palette = (
                f"strictly monochrome black, white, and neutral grayscale EXCEPT selective {spec.accent_color} spot-color accents"
            )
    return spec


def list_style_presets() -> list[dict[str, str]]:
    """Return summary metadata of all built-in style presets."""
    return [
        {
            "id": key,
            "name": val["name"],
            "color_mode": val["color_mode"].value,
            "genre_tone": val["genre_tone"],
            "reading_direction": val["reading_direction"].value,
            "text_orientation": val["text_orientation"].value,
        }
        for key, val in STYLE_PRESETS.items()
    ]
