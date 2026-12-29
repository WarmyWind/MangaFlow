"""Professional Dual-Backend Prompt Compiler (Nano Banana Natural Language + ComfyUI Danbooru Tags).

Encodes every validated manga prompt-engineering principle:
1. Frame-Scoped Character Slots: closeup/insert get head+anchor ONLY (never shoes/pants!);
   medium gets head+upper+anchor; full/establishing/impact/cover get full slots.
2. Monochrome Color-Word Transcoding ("去色转译"): strips stray color adjectives in monochrome mode
   and replaces them with tonal/screentone equivalents so ink never bleeds color.
3. Dynamic Headcount & Context-Aware Negatives: `solo` + `multiple people` negative ONLY for single-person panels;
   always injects anti-cropping negative tags unless contradicted by positive tags.
4. Reference-Anchored Anti-Pose-Leakage: instructs Nano Banana explicitly not to copy static turnaround poses.
5. Authentic Speech-Bubble Headroom: uses concrete overhead elements (sky/light shafts/canopy/ceiling)
   instead of ineffective "empty space" buzzwords.
"""

from __future__ import annotations

import json
import re

from ..core.models import (
    BubbleKind,
    CharacterBible,
    ColorMode,
    LocationBible,
    PageSpec,
    PanelRole,
    PanelSpec,
    ProjectManifest,
    RedrawMode,
    SourceDomain,
    StyleSpec,
)
from ..core.styles import COLOR_MODE_DANBOORU_NEGATIVE, COLOR_MODE_DANBOORU_POSITIVE, is_3d_style


# Verified anti-cropping negative tags from manga-editor-desu panel-composition.js
FRAME_CROP_NEGATIVES = (
    "out of frame, cropped, cropped legs, cropped torso, cropped arms, "
    "cropped shoulders, head out of frame, feet out of frame, foot out of frame, knees out of frame"
)

COMMON_ARTIFACT_NEGATIVES = (
    "worst quality, low quality, score_1, score_2, score_3, bad quality, "
    "watermark, signature, text, speech bubble, empty speech bubble, blank text box, caption box, ui overlay, "
    "japanese text, katakana, hiragana, manga sfx, sound effects, comic panel border, logo, "
    "holographic letters, glowing text, rune alphabet, visor text, blade letters, engraved english words, floating UI labels, "
    "deformed, extra limbs, extra arms, extra legs, extra eyes, third eye, bad anatomy, bad hands, extra fingers, fused fingers, "
    "3d render, western cartoon, lowres, blurry, jpeg artifacts"
)

# Style-preset specific Anima / Danbooru opening anchors (zero chromatic words in monochrome presets!)
STYLE_PRESET_DANBOORU_PREFIX: dict[str, str] = {
    "monochrome_seinen": (
        "masterpiece, best quality, newest, highres, seinen manga, g-pen ink lineart, "
        "delicate ink cross-hatching, fine halftone screentone shading, dramatic ink contrast"
    ),
    "shonen_action_ink": (
        "masterpiece, best quality, newest, highres, shonen action manga, bold dynamic brush ink lineart, "
        "dramatic solid black ink shadows, kinetic ink lineweight, halftone screentone"
    ),
    "color_to_screentone": (
        "masterpiece, best quality, newest, highres, anime manga illustration, crisp dark ink outlines, "
        "clean cel shading, clear light and shadow planes"
    ),
    "full_color_anime": (
        "masterpiece, best quality, newest, highres, cinematic anime manga illustration, "
        "crisp ink lineart, rich cel and painterly lighting, atmospheric depth, luminous rim lighting"
    ),
    "webtoon_color": (
        "masterpiece, best quality, newest, highres, modern full-color webtoon manhua illustration, "
        "sleek clean digital lineart, glossy cel shading, luminous ambient occlusion"
    ),
    "watercolor_shojo": (
        "masterpiece, best quality, newest, highres, delicate shojo manga illustration, "
        "fine feathery maru-pen lineart, transparent watercolor washes, soft luminous atmosphere"
    ),
    "cyberpunk_duotone": (
        "masterpiece, best quality, newest, highres, cyberpunk seinen manga, razor-sharp ink lineart, "
        "heavy neo-noir shadows, monochrome halftone with selective spot-color accent"
    ),
    "guofeng_ink_wash": (
        "masterpiece, best quality, newest, highres, chinese wuxia ink-wash manga illustration, "
        "calligraphic ink brushwork, xuan-paper ink wash gradients, dramatic negative space"
    ),
    "seinen_gritty_realistic": (
        "masterpiece, best quality, newest, highres, gritty realistic mature seinen manga, "
        "dense pen cross-hatching, stark chiaroscuro ink shadows, realistic 7.5-head proportions"
    ),
    "retro_90s_anime": (
        "masterpiece, best quality, newest, highres, 1990s retro cel anime graphic novel, "
        "hand-inked outlines, painted gouache background, subtle film grain"
    ),
    "franco_belgian_ligne_claire": (
        "masterpiece, best quality, newest, highres, ligne claire comic illustration, "
        "uniform crisp ink contour lines, clean architectural precision, flat matte color planes"
    ),
    "noir_graphic_novel": (
        "masterpiece, best quality, newest, highres, hardboiled noir graphic novel, "
        "bold solid ink silhouettes, stark negative-space rim lighting, dramatic chiaroscuro"
    ),
    "american_superhero_comic": (
        "masterpiece, best quality, newest, highres, western comic (style), american comic (style), "
        "comic book, bold ink outlines, heavy black shadows, ink spotting, crosshatching, vibrant comic coloring"
    ),
    "painterly_fantasy_impasto": (
        "masterpiece, best quality, newest, highres, painterly, impasto brushwork, epic fantasy illustration, "
        "light novel cover art, volumetric lighting, rich oil-and-gouache texture"
    ),
    "shojo_sparkle_romance": (
        "masterpiece, best quality, newest, highres, shoujo (style), commercial anime art, sparkling eyes, "
        "delicate eyelashes, transparent soft lighting, pastel colors, flower petals"
    ),
    "chibi_4koma_cozy": (
        "masterpiece, best quality, newest, highres, (chibi:1.3), super deformed, kawaii, "
        "cute slice of life, storybook illustration, warm rounded lineart, cheerful pastel colors"
    ),
    "cinematic_3d_comic": (
        "masterpiece, best quality, newest, highres, cinematic 3d cgi graphic novel render, "
        "sculpted 3d character models, pbr materials, volumetric cinema lighting, filmic depth of field"
    ),
    "stylized_3d_anime": (
        "masterpiece, best quality, newest, highres, theatrical 3d cgi anime render, "
        "volumetric sculpted 3d character geometry, luminous global illumination, silky 3d hair"
    ),
}

_HEADROOM_META_RE = re.compile(
    r"\b(?:for\s+(?:later\s+)?(?:the\s+)?(?:jagged\s+|explosive\s+|vertical\s+|large\s+|small\s+)?(?:speech\s+bubbles?|dialogue\s+bubbles?|narration\s+box(?:es)?|caption\s+box(?:es)?|text(?:\s+and\s+sfx)?|sfx|lettering|bubbles?|dialogue|title\s+logo))"
    r"|\b(?:narration\s+box(?:es)?|speech\s+bubbles?|caption\s+box(?:es)?|sound\s+effects?|lettering|sfx|bubbles?)\b",
    re.I,
)

# Inline prohibition / Nano-Banana-only directives that bloat or confuse diffusion positive prompts
_INLINE_PAREN_NEG_RE = re.compile(r"\((?:[^()]*\b(?:strictly|never|zero|no\s+[a-z]+)\b[^()]*)\)", re.I)
_INLINE_WITH_ZERO_RE = re.compile(
    r",?\s*(?:with\s+)?(?:strictly\s+)?(?:zero|no)\s+(?:exposed\s+|facial\s+|metallic\s+|mechanical\s+)?[a-z\s/-]{2,48}?(?=(?:,|;|\.|$))",
    re.I,
)
_INLINE_NEVER_CLAUSE_RE = re.compile(r",?\s*(?:strictly\s+)?never\s+[^,;.]+", re.I)

# Head/face/skin/hair/eye traits inside `monochrome_translation` that MUST survive CLOSEUP/INSERT cropping
_HEAD_TONAL_KEEP_RE = re.compile(
    r"\b(skin|hair|eye|eyes|pupil|pupils|iris|brow|eyebrow|horn|horns|ear|ears|face|facial|jaw|lip|lips|bald|glasses|eyepatch|scar|freckle|blush|head|bangs|bun|ponytail|bob|braid|stubble|beard|mustache|teeth)\b",
    re.I,
)

# Universal emotion & facial-acting extractor (maps action/beat/dialogue cues -> weighted Anima acting tags)
_EMOTION_ACTING_RULES: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"\b(plead\w*|beg\w*|implor\w*|beseech\w*)\b|求求|哀求|恳求|不要扔|别扔|别走", re.I),
        "(desperate pleading expression, tearful glistening eyes, tears, furrowed worried eyebrows, trembling lips:1.25)",
    ),
    (
        re.compile(r"\b(cry(?:ing)?|weep\w*|sob\w*|tears?\s+stream\w*|tearful|wailing|bawling)\b|哭喊|大哭|泪眼|流泪|哭泣", re.I),
        "(crying, tears streaming down cheeks, emotional tearful eyes, expressive trembling mouth:1.22)",
    ),
    (
        re.compile(r"\b(scream\w*|yell\w*|roar\w*|shout\w*|terror|terrified|horrified|panic\w*)\b|尖叫|怒吼|咆哮|惊恐", re.I),
        "(wide open mouth, intense shouting expression, terrified wide eyes, dramatic facial emotion:1.22)",
    ),
    (
        re.compile(r"\b(startl\w*|shock\w*|alarmed|wide[\s-]+eyed|alert\s+expression|gasp\w*)\b|惊醒|震惊|大惊|猛地睁眼", re.I),
        "(startled shocked expression, wide alert eyes, dilated pupils, sharp emotional reaction:1.20)",
    ),
    (
        re.compile(r"\b(menac\w*|glar\w*|deadpan|cold\s+eyes|oppressive|furious|enraged|fierce|intimidat\w*)\b|冷酷|犀利|威压|杀气|怒视", re.I),
        "(intense piercing cold glare, narrowed menacing eyes, furrowed brow, heavy dramatic facial shadows:1.20)",
    ),
    (
        re.compile(r"\b(dazed|confused|groggy|disoriented|weary|exhausted|sorrow\w*|melanchol\w*|conflicted|regret\w*)\b|昏沉|迷茫|疲惫|忧郁|悲伤|纠结", re.I),
        "(weary downcast expression, furrowed brow, heavy emotional fatigue:1.18)",
    ),
    (
        re.compile(r"\b(bright\s+smile|beam\w*|grin\w*|joyful|excited|delighted|laugh\w*|cheerful|sparkl\w*\s+eyes)\b|开心|喜悦|灿烂|久仰|兴奋", re.I),
        "(bright expressive genuine smile, sparkling lively eyes, warm emotional glow:1.18)",
    ),
    (
        re.compile(r"\b(rigid\s+.*smile|vacant|hollow|lifeless|unfocused|emotionless|blank\s+face)\b|僵硬|空洞|机械|面无表情", re.I),
        "(vacant hollow unfocused eyes, eerie rigid expressionless face:1.20)",
    ),
]

_OVERLAPPING_DUO_RE = re.compile(
    r"\b(hugging|embracing|embrace|kissing|kiss|grappling|wrestling|holding\s+each\s+other|clinging\s+closely|cradling\s+her|carrying\s+her|piggyback)\b",
    re.I,
)
_LEFT_SIDE_RE = re.compile(
    r"\b(on\s+the\s+left|left[\s-]+side|left\s+seat|lower[\s-]+left|upper[\s-]+left|left\s+foreground|to\s+the\s+left|from\s+the\s+left)\b|左侧|左边",
    re.I,
)
_RIGHT_SIDE_RE = re.compile(
    r"\b(on\s+the\s+right|right[\s-]+side|right\s+seat|lower[\s-]+right|upper[\s-]+right|right\s+foreground|to\s+the\s+right|from\s+the\s+right)\b|右侧|右边",
    re.I,
)
_CENTER_SIDE_RE = re.compile(r"\b(in\s+the\s+center|center\s+foreground|middle\s+of\s+the\s+frame)\b|中间|中央", re.I)
_QUIET_EMPTY_SCENE_RE = re.compile(r"\b(dispersed|empty|deserted|quiet|alone|solitary|desolate|abandoned)\b|冷清|人群散尽|空无一人", re.I)


def normalize_age_for_diffusion(age_appearance: str, gender_tag: str = "1other") -> str:
    """Translate free-form CN/EN `age_appearance` into concise Anima/Danbooru age anchors for cross-panel consistency."""
    raw = (age_appearance or "").strip()
    if not raw:
        return ""
    low = raw.lower()
    if any(k in low for k in ("elderly", "old ", "senior", "耄耋", "老人", "老年")) or re.search(r"[6-9]\d\s*岁", raw):
        return "elderly"
    if any(k in low for k in ("middle-aged", "middle aged", "中年", "大叔")) or re.search(r"[4-5]\d\s*岁", raw):
        return "middle-aged"
    if any(k in low for k in ("child", "kid", "toddler", "儿童", "小孩", "小女孩", "小男孩", "幼")):
        return "young child"
    if any(k in low for k in ("young adult", "青年", "大学生", "成年", "adult")) or re.search(r"[2-3]\d\s*岁", raw):
        return "young adult"
    if any(k in low for k in ("teen", "youth", "少女", "少年")) or re.search(r"1[5-9]\s*岁", raw):
        return "young woman" if gender_tag == "1girl" else ("young man" if gender_tag == "1boy" else "youthful")
    return ""


def extract_emotion_acting_boost_from_text(blob: str, *, has_shout: bool = False) -> str:
    """Extract concise weighted emotion/acting tags from an arbitrary text snippet."""
    if not blob and not has_shout:
        return ""
    boosts: list[str] = []
    for pat, tag in _EMOTION_ACTING_RULES:
        if pat.search(blob):
            boosts.append(tag)
            if len(boosts) >= 2:
                break
    if not boosts and has_shout:
        boosts.append("(intense shouting expression, wide open mouth, dramatic emotion:1.20)")
    return ", ".join(boosts)


def strip_diffusion_negative_clauses(text: str) -> str:
    """Remove Nano-Banana-only inline prohibition clauses (`strictly NO ...`, `with ZERO ...`) from positive diffusion text."""
    if not text:
        return ""
    out = _INLINE_PAREN_NEG_RE.sub("", text)
    out = _INLINE_WITH_ZERO_RE.sub("", out)
    out = _INLINE_NEVER_CLAUSE_RE.sub("", out)
    out = re.sub(r"\b100%\s+smooth\s+(?:intact\s+)?natural\s+human-like\s+synthetic\b", "smooth natural", out, flags=re.I)
    out = re.sub(r"\bonly\s+on\s+the\s+side\s+of\b", "on the side of", out, flags=re.I)
    out = re.sub(r"\s*,\s*,+", ", ", out)
    out = re.sub(r"\s{2,}", " ", out)
    return out.strip(" ,;.")


def extract_head_tonal_clauses(monochrome_translation: str) -> str:
    """Keep ONLY skin/hair/eye/head/horn tonal clauses from `monochrome_translation` so CLOSEUPs never flip skin or hair color!"""
    if not monochrome_translation:
        return ""
    kept: list[str] = []
    for chunk in re.split(r"[,;]+", monochrome_translation):
        c = chunk.strip()
        if not c:
            continue
        if _HEAD_TONAL_KEEP_RE.search(c) and not _LOWER_BODY_GARMENT_RE.search(c):
            kept.append(c)
    return ", ".join(kept)


def extract_emotion_acting_boost(panel: PanelSpec) -> str:
    """Extract concise weighted emotion/acting cues from action, beat summary, and dialogue kinds."""
    blob_parts = [panel.action_and_expression, panel.beat_summary, panel.gaze_direction]
    for t in panel.texts:
        if t.kind in (BubbleKind.SPEECH, BubbleKind.SHOUT, BubbleKind.THOUGHT, BubbleKind.WHISPER):
            blob_parts.append(t.text)
    blob = " ".join(p for p in blob_parts if p)
    return extract_emotion_acting_boost_from_text(
        blob,
        has_shout=any(t.kind == BubbleKind.SHOUT for t in panel.texts),
    )


def sanitize_headroom_for_diffusion(hint: str) -> str:
    """Keep only concrete visual scenery cues from `bubble_headroom_hint` and strip text/bubble triggers."""
    if not hint:
        return ""
    cleaned = _HEADROOM_META_RE.sub("", hint)
    cleaned = re.sub(r"\b(?:for|and|with|near|area\s+for)\s*[,.;]*\s*$", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,.;:-")
    # If the remaining phrase is purely positional fluff like "upper left corner" with no visual noun, skip it
    if len(cleaned) < 10 or re.fullmatch(r"(?:top|bottom|upper|lower|left|right|center|corner|area|side|space|and|the|of|\s|,)+", cleaned, re.I):
        return ""
    return cleaned

THREE_D_TARGET_NEGATIVES = (
    "flat 2d drawing, flat cel shading, 2d ink outline, 2d lineart, rough sketch, "
    "monochrome halftone dots, screentone, paper grain, comic hatching"
)

_ANTI_3D_NEG_TOKENS: frozenset[str] = frozenset({
    "3d render", "3d", "cgi", "plastic 3d render", "3d plastic shine", "plastic sheen",
    "blender", "unreal engine", "pbr shading", "subsurface scattering",
})


def _strip_3d_negatives(neg_tags: str) -> str:
    """Remove anti-3D negative tokens when intentionally targeting a 3D CG comic style."""
    kept: list[str] = []
    for chunk in neg_tags.split(","):
        t = chunk.strip()
        if not t:
            continue
        low = t.lower().replace("_", " ")
        if low in _ANTI_3D_NEG_TOKENS or "3d render" in low:
            continue
        kept.append(t)
    return ", ".join(kept)


def build_source_ref_note(
    redraw_mode: RedrawMode,
    pose_fidelity: str = "balanced",
    layout_mode: str = "preserve",
) -> str:
    """Return a Nano-Banana-optimized `Image 1:` role instruction tailored to the active redraw mode & layout."""
    lm = (layout_mode or "preserve").lower().strip()
    pf = (pose_fidelity or "balanced").lower().strip()
    if lm == "recompose" or pf == "creative":
        return (
            "story beat, character identity, and prop semantics ONLY — freely re-stage camera angle, "
            "dramatic perspective, framing, and proportions per prompt; completely erase all original bubbles, "
            "SFX, borders, page numbers, and watermarks"
        )
    if redraw_mode == RedrawMode.REMASTER:
        return (
            "rough storyboard draft ONLY — keep the plot beat, character expressions/comedic or action energy, "
            "and basic blocking, but DO NOT trace shaky sketch lines or stick-figure anatomy; completely re-draw "
            "with elite commercial manga draftsmanship and zero legacy text or watermarks"
        )
    if redraw_mode == RedrawMode.COLORIZE:
        return (
            "faithful monochrome master lineart reference — preserve exact ink composition, camera angle, poses, "
            "and expressions 100%, replace all B&W halftone screentones with unified cinematic full color locked "
            "to the attached reference sheets, and completely remove all original bubbles, SFX, and watermarks"
        )
    if redraw_mode == RedrawMode.TWO_D_TO_3D:
        return (
            "2D manga staging & layout blueprint — completely reconstruct as a volumetric 3D CGI rendered frame "
            "with sculpted 3D character models, PBR materials, cinematic lighting, and zero 2D ink outlines, "
            "halftone dots, speech bubbles, or watermarks"
        )
    if redraw_mode == RedrawMode.THREE_D_TO_2D:
        return (
            "3D/photo staging reference — discard all 3D CGI/PBR plastic shine and realistic skin pores; "
            "completely re-draw from scratch as authentic hand-inked 2D manga with expressive 2D facial acting "
            "and zero original bubbles or watermarks"
        )
    if redraw_mode == RedrawMode.MONOCHROME_INK:
        return (
            "source color panel reference — translate faithfully into crisp pure black-and-white G-pen ink "
            "and layered halftone screentones with zero color remnants and zero original bubbles or text"
        )
    if redraw_mode == RedrawMode.GENRE_SHIFT:
        return (
            "narrative & blocking reference for demographic/genre transformation — actively re-draw facial "
            "proportions, anatomy, ink weight, and atmosphere into the target demographic style with zero legacy text"
        )
    if redraw_mode == RedrawMode.ARTIST_STYLE:
        return (
            "composition & action reference — faithfully re-render in the exact brushwork, hatching, eye style, "
            "and rendering finish of the attached style reference image(s) with zero legacy text"
        )
    if pf == "strict":
        return "strict composition, camera angle, silhouette, and pose reference to redraw cleanly in target style with zero legacy text"
    return "preserve core panel composition, camera angle, and character poses while redrawing cleanly in target style with zero baked-in text"

# Color-word to monochrome tonal replacement table (prevents color bleed in strict B&W mode)
_MONOCHROME_COLOR_SUBS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(light golden beige|golden blonde|blonde|light golden|golden|gold)\b", re.I), "light-toned"),
    (re.compile(r"\b(slightly yellowed|yellowed|yellowish|yellow)\b", re.I), "aged light-gray halftone"),
    (re.compile(r"\b(sepia|warm-tinted|color-tinted)\b", re.I), "neutral grayscale halftone"),
    (re.compile(r"\b(cyan blue|bright blue|navy blue|dark blue|sky blue|turquoise|teal|indigo|navy|cyan|blue|bluish)\b", re.I), "dark-shaded"),
    (re.compile(r"\b(crimson red|crimson|scarlet|maroon|burgundy|bright red|dark red|reddish|red)\b", re.I), "dark screentone"),
    (re.compile(r"\b(pink-brown|pinkish|pink|rose)\b", re.I), "mid-gray halftone"),
    (re.compile(r"\b(light gray-purple|purple|purplish|violet|lavender|magenta)\b", re.I), "soft gray screentone"),
    (re.compile(r"\b(emerald green|forest green|dark green|olive|greenish|green)\b", re.I), "rich dark-toned"),
    (re.compile(r"\b(orange|amber|copper|ochre|bronze)\b", re.I), "mid-bright halftone"),
    (re.compile(r"\b(gray-brown|brown|chestnut|brunette|auburn|tan|khaki)\b", re.I), "medium-dark toned"),
    (re.compile(r"\b(silver|platinum)\b", re.I), "bright white"),
    (re.compile(r"\b(beige|cream|ivory)\b", re.I), "clean white-toned"),
]

_PLACEHOLDER_CLAUSE_RE = re.compile(
    r"(?:^|[,;.]\s*)(?:not\s+visible(?:\s+in\s+(?:this\s+)?(?:frame|panel|shot))?|n/?a|none\s+visible|unknown(?:\s+clothing|\s+attire)?|obscured(?:\s+in\s+frame)?|unspecified)\b[^,;.]*",
    re.I,
)
_INTERNAL_ID_TOKEN_RE = re.compile(r"\b((?:char|loc)_[a-z0-9_]+)\b", re.I)


def clean_prompt_placeholders_and_ids(text: str, id_to_name: dict[str, str] | None = None) -> str:
    """Strip VLM empty-slot placeholders (`Not visible`, `N/A`, `unknown`) and replace leaked internal `char_*`/`loc_*` IDs."""
    if not text:
        return ""
    out = _PLACEHOLDER_CLAUSE_RE.sub("", text)
    if id_to_name is not None:
        def _repl(m: re.Match[str]) -> str:
            tok = m.group(1)
            return id_to_name.get(tok, id_to_name.get(tok.lower(), ""))
        out = _INTERNAL_ID_TOKEN_RE.sub(_repl, out)
    out = re.sub(r"\s*,\s*,+", ", ", out)
    out = re.sub(r"\s{2,}", " ", out)
    return out.strip(" ,;")


def sanitize_for_monochrome(text: str) -> str:
    """Transcode explicit chromatic adjectives into clean neutral grayscale/screentone vocabulary."""
    out = text
    for pattern, repl in _MONOCHROME_COLOR_SUBS:
        out = pattern.sub(repl, out)
    # Eliminate mechanical duplicate tonal collocations (e.g. "pale light-toned", "white/bright white")
    out = re.sub(r"\b(?:pale|light)\s+light-toned\b", "light-toned", out, flags=re.I)
    out = re.sub(r"\b(white|black|dark|light|gray)\s*/\s*(?:pure\s+|bright\s+|clean\s+)?\1(?:-toned)?\b", r"\1", out, flags=re.I)
    out = re.sub(r"\b(bright\s+white)\s+white\b", r"\1", out, flags=re.I)
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out


def _dedupe_tags(raw: str) -> str:
    seen: set[str] = set()
    parts: list[str] = []
    for chunk in raw.split(","):
        t = chunk.strip()
        if not t:
            continue
        key = t.lower().replace("_", " ")
        if key not in seen:
            seen.add(key)
            parts.append(t)
    return ", ".join(parts)


_COSTUME_STATE_NAME_RE = re.compile(
    r"(real_world|game_avatar|modern|casual|uniform|jk_|suit|elderly|child|teen|armor|robe|combat|thief|taoist|civilian|formal|school|pajama|swim|winter|summer|wedding|bride|groom)",
    re.I,
)
_COSTUME_STATE_DESC_RE = re.compile(
    r"\b(hoodie|tracksuit|three-piece suit|formal suit|school uniform|sailor|t-shirt|jeans|pajama|modern college|casual clothes|business suit|kimono|armor|robe|no sword|no weapon|unarmed|different outfit|student)\b",
    re.I,
)
_WEAPON_OR_CLOTHING_CHUNK_RE = re.compile(
    r"\b((?:great|broad|long|short)?swords?|blades?|katanas?|sabers?|claymores?|axes?|spears?|halberds?|glaives?|staffs?|staves|wands?|bows?|crossbows?|guns?|rifles?|pistols?|daggers?|knives?|knife|scythes?|hammers?|maces?|weapons?|scabbards?|quivers?|shields?|armors?|armour|pauldrons?|helmets?|gauntlets?|bracers?|cuirass|dresses?|robes?|hanfu|gowns?|kimonos?|tunics?|capes?|cloaks?|jackets?|coats?|hoodies?|sweaters?|tracksuits?|shirts?|blouses?|vests?|suits?|skirts?|pants|slacks|trousers|jeans|shorts|boots?|shoes?|sneakers?|sandals?|uniforms?|neckties?|ties?|aprons?|sashes?|belts?|headbands?|hats?|crowns?|hairpins?|veils?|gloves?)\b",
    re.I,
)
_SCREEN_OR_UI_HINT_RE = re.compile(
    r"\b(screen|monitor|laptop|computer|phone|hud|ui|popup|window|chat|message|notification|system|announcement|cancel|button|interface|menu|status|panel|display)\b",
    re.I,
)
_ASYMMETRIC_TRAIT_RE = re.compile(
    r"\b(?:asymmetric\w*|"
    r"(?:left|right)[\s-]+(?:horn|antenn\w*|ear|earring|eye|eyepatch|scar|arm|hand|wing|sleeve|shoulder|cheek|tattoo|mark|monocle|braid|bangs?|side|pauldron|glove|gauntlet)|"
    r"eyepatch|monocle|heterochromia|"
    r"(?:single|one|broken|missing)[\s-]+(?:horn|ear|eye|wing|arm|antenn\w*|earring|sleeve))\b",
    re.I,
)
_REAR_VIEW_RE = re.compile(
    r"\b(?:from\s+behind|rear[\s-]+view|back[\s-]+view|over[\s-]+the[\s-]+shoulder|seen\s+from\s+behind|"
    r"looking\s+away|back\s+turned|facing\s+away|from\s+the\s+back)\b",
    re.I,
)

# Universal visual-safety sanitizer (prevents webnovel tropes like "16岁少女 + voluptuous chest" or gore
# from triggering Vertex AI / Gemini / OpenAI PROHIBITED_CONTENT blocks across arbitrary novels).
_SAFETY_PHRASE_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:petite\s+but\s+)?voluptuous\s+(?:chest|bust|figure|body|curves?)\b", re.I), "lively athletic manga silhouette"),
    (re.compile(r"\b(?:voluptuous|busty|curvaceous|seductive|sensual|provocative|skimpy|scantily[\s-]clad)\b", re.I), "stylish"),
    (re.compile(r"\b(?:cleavage|bosom|breasts?|lingerie|underwear|panties|bra|nude|naked|topless|nsfw)\b", re.I), "modest manga attire"),
    (re.compile(r"\b(?:loli|shota|underage|preteen)\b", re.I), "youthful stylized anime character"),
    (re.compile(r"\b(?:gore|gory|dismembered|mutilated|eviscerated|bloodbath|severed\s+head)\b", re.I), "dramatic battle action"),
    # Strip explicit minor numeric ages from image prompts while preserving adult ages
    (re.compile(r"(?:约\s*)?1[0-7]\s*岁(?:少女|少年|女孩|男孩|初中生|高中生|学生)?"), "youthful stylized anime adventurer"),
    (re.compile(r"\b1[0-7][\s-]*(?:year[\s-]*old|yo)\b", re.I), "youthful stylized anime character"),
]
_STRICT_SAFETY_STRIP_RE = re.compile(
    r"\b(chest|bust|thigh[\s-]*high|thighs?|hips?|waist|legs?|short\s+legs?|short\s+dress|frills?|curves?|body|figure|blood|bloody|bleeding|kill|killing|murder|corpse|dead\s+body)\b",
    re.I,
)


def sanitize_for_visual_safety(text: str, *, strict: bool = False) -> str:
    """Neutralize suggestive anatomy, minor-age+body pairings, or graphic gore for Responsible AI compliance."""
    if not text:
        return ""
    cleaned = text
    for pat, repl in _SAFETY_PHRASE_REPLACEMENTS:
        cleaned = pat.sub(repl, cleaned)
    if strict:
        cleaned = _STRICT_SAFETY_STRIP_RE.sub("manga costume detail", cleaned)
        # Remove any Chinese parenthetical age hints such as `(约16岁少女)`
        cleaned = re.sub(r"\([^)]*岁[^)]*\)", "(stylized anime character)", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip(" ,;")


def _is_costume_or_world_override(state_name: str, state_desc: str) -> bool:
    """Detect whether a state_variant replaces clothing/weapons/world (vs mere expression/wear)."""
    if not state_name or not state_desc:
        return False
    return bool(_COSTUME_STATE_NAME_RE.search(state_name) or _COSTUME_STATE_DESC_RE.search(state_desc))


def _strip_weapons_and_clothing_from_anchor(anchor: str) -> str:
    """Retain ONLY facial/hair/body identity traits from `signature_anchor` when switching costumes or worlds."""
    if not anchor:
        return ""
    kept: list[str] = []
    for chunk in re.split(r"[,;]+", anchor):
        c = chunk.strip()
        if not c:
            continue
        if _WEAPON_OR_CLOTHING_CHUNK_RE.search(c):
            continue
        kept.append(c)
    return ", ".join(kept)


_LOWER_BODY_GARMENT_RE = re.compile(
    r"\b(boots?|shoes?|sneakers?|sandals?|heels?|footwear|trousers?|pants|slacks|jeans|shorts|skirts?|socks?|stockings?|leggings?|thigh[\s-]*highs?|ankles?|knees?)\b",
    re.I,
)


def _strip_lower_body_from_desc(desc: str) -> str:
    """Drop footwear/legwear chunks from a state_variant description on tight CLOSEUP/INSERT shots."""
    if not desc:
        return ""
    kept = [c.strip() for c in re.split(r"[,;]+", desc) if c.strip() and not _LOWER_BODY_GARMENT_RE.search(c)]
    return ", ".join(kept)


def resolve_character_palette(char: CharacterBible, state_variant: str = "") -> str:
    """Resolve the active full-color canonical palette for a character and optional state_variant."""
    if state_variant:
        sp = (char.state_palettes or {}).get(state_variant, "").strip()
        if sp:
            return sp
        sv_desc = (char.state_variants or {}).get(state_variant, "")
        if _is_costume_or_world_override(state_variant, sv_desc):
            return ""
    return (char.slots.canonical_palette or "").strip()


def character_descriptor_for_role(
    char: CharacterBible,
    role: PanelRole,
    style: StyleSpec,
    state_variant: str = "",
    *,
    for_diffusion: bool = False,
) -> str:
    """Return ONLY the body regions that actually fit inside this panel's framing.

    When `state_variant` represents a costume or cross-world identity switch (e.g., `real_world` vs
    `game_avatar`, `elderly_scientist`, `casual`), cleanly strips old `slots.upper`/`slots.lower`
    and any weapon/clothing clauses from `signature_anchor` so weapons/armor NEVER bleed across worlds!
    When `for_diffusion=True` (ComfyUI Anima / SDXL), strips Nano-Banana meta-directives like
    `ACTIVE COSTUME/WORLD OVERRIDE (strictly replace ...)` that confuse diffusion text encoders.
    """
    sv_desc = char.state_variants.get(state_variant, "") if state_variant else ""
    if sv_desc and role in (PanelRole.CLOSEUP, PanelRole.INSERT):
        sv_desc = _strip_lower_body_from_desc(sv_desc)
    is_override = _is_costume_or_world_override(state_variant, char.state_variants.get(state_variant, "") if state_variant else "")

    parts: list[str] = []
    if for_diffusion and not is_override:
        age_tok = normalize_age_for_diffusion(char.age_appearance, char.gender_tag)
        if age_tok and age_tok.lower() not in (char.slots.head or "").lower():
            parts.append(age_tok)
    if char.slots.head:
        parts.append(char.slots.head)

    if is_override:
        clean_anchor = _strip_weapons_and_clothing_from_anchor(char.slots.signature_anchor)
        if clean_anchor and clean_anchor.lower() not in char.slots.head.lower():
            parts.append(clean_anchor)
        if for_diffusion:
            if sv_desc:
                parts.append(sv_desc)
        else:
            parts.append(
                f"ACTIVE COSTUME/WORLD OVERRIDE (strictly replace ALL default clothing/accessories and REMOVE any weapons/props from other forms): {sv_desc}"
            )
    else:
        if char.slots.signature_anchor and char.slots.signature_anchor.lower() not in char.slots.head.lower():
            parts.append(char.slots.signature_anchor)

        if role in (PanelRole.MEDIUM, PanelRole.FULL, PanelRole.ESTABLISHING, PanelRole.IMPACT, PanelRole.COVER):
            if char.slots.upper:
                parts.append(char.slots.upper)

        if role in (PanelRole.FULL, PanelRole.ESTABLISHING, PanelRole.COVER):
            if char.slots.lower:
                parts.append(char.slots.lower)

        if sv_desc:
            if for_diffusion:
                parts.append(sv_desc)
            else:
                parts.append(f"ACTIVE STATE OVERRIDE: {sv_desc}")

    if style.color_mode == ColorMode.MONOCHROME and char.slots.monochrome_translation and not is_override:
        if role not in (PanelRole.CLOSEUP, PanelRole.INSERT):
            parts.append(char.slots.monochrome_translation)
        else:
            # CRITICAL FOR CONSISTENCY: Keep skin/hair/eye/horn tonal cues on CLOSEUPs so characters never change skin or hair tone!
            head_tonal = extract_head_tonal_clauses(char.slots.monochrome_translation)
            if head_tonal:
                parts.append(head_tonal)

    # Deduplicate overlapping chunks in diffusion mode so Qwen3/CLIP token budget stays compact & focused!
    if for_diffusion:
        cleaned_parts: list[str] = []
        seen_chunks: set[str] = set()
        for raw_p in parts:
            if not raw_p or not raw_p.strip():
                continue
            p_clean = strip_diffusion_negative_clauses(raw_p)
            for chunk in re.split(r"[,;]+", p_clean):
                c = chunk.strip(" .")
                if not c:
                    continue
                key = re.sub(r"\s+", " ", c.lower())
                if key not in seen_chunks and not any(key in existing and len(existing) - len(key) < 40 for existing in seen_chunks):
                    seen_chunks.add(key)
                    cleaned_parts.append(c)
        joined = ", ".join(cleaned_parts)
    else:
        joined = ", ".join(p.strip().strip(",") for p in parts if p and p.strip())
    joined = clean_prompt_placeholders_and_ids(joined)
    if style.color_mode == ColorMode.MONOCHROME:
        joined = sanitize_for_monochrome(joined)
    return joined


def _headcount_tags(chars: list[CharacterBible], role: PanelRole) -> str:
    if not chars or role == PanelRole.SCENERY:
        return "no humans"
    girls = sum(1 for c in chars if c.gender_tag == "1girl")
    boys = sum(1 for c in chars if c.gender_tag == "1boy")
    others = len(chars) - girls - boys
    tags: list[str] = []
    if girls == 1:
        tags.append("1girl")
    elif girls > 1:
        tags.append(f"{girls}girls")
    if boys == 1:
        tags.append("1boy")
    elif boys > 1:
        tags.append(f"{boys}boys")
    if others == 1:
        tags.append("1other")
    elif others > 1:
        tags.append("multiple others")
    if len(chars) == 1:
        tags.append("solo")
    return ", ".join(tags) if tags else "no humans"


def _framing_guidance_natural(role: PanelRole) -> str:
    return {
        PanelRole.ESTABLISHING: "Wide establishing environmental shot emphasizing scale, architecture/landscape, and atmosphere",
        PanelRole.SCENERY: "Quiet atmospheric scenery shot with NO humans, emphasizing environment, light, and passage of time",
        PanelRole.FULL: "Full-body shot from head to footwear including the floor/ground they stand on",
        PanelRole.MEDIUM: "Medium shot from waist/chest up focusing on posture, hands, and interaction; do NOT depict legs or shoes",
        PanelRole.CLOSEUP: "Tight head-and-shoulders or face close-up emphasizing eyes and subtle emotion; do NOT depict lower torso, pants, skirts, or shoes",
        PanelRole.INSERT: "Macro insert detail shot focusing tightly on a single object, hand gesture, or expressive detail",
        PanelRole.IMPACT: "High-impact dramatic manga climax shot with dynamic perspective, intense contrast, and kinetic energy",
        PanelRole.COVER: "Iconic vertical manga chapter cover illustration with commanding character composition and open upper space for the title logo",
    }[role]


# Studio keeps prose, lettering and cast labels in the manifest only. The renderer
# consumes visual descriptions, including on Step 4 recompiles and MOSS JSON layouts.
# Keep positive FRAME_LOCK free of pink-elephant text/letter/bubble nouns (enforced in TEXT_NEGATIVE).
FRAME_LOCK = (
    "one single unified unbroken scene across the entire canvas, "
    "single continuous borderless full-bleed artwork, unified single camera view, "
    "clean unlettered illustration"
)
INK_LOCK = "pure black and white ink, monochrome, neutral grayscale halftone screentones, zero color"
TEXT_NEGATIVE = (
    "4koma, yonkoma, four-panel, comic strip, multi-panel comic page, split screen, "
    "diptych, triptych, collage, vertical divider, white gutter, black divider line, "
    "panel grid, storyboard grid, split frame, inset panel, picture-in-picture, panel borders, "
    "text, Chinese text, Japanese text, English letters, gibberish, garbled text, "
    "book cover typography, subtitles, speech bubbles, legacy speech bubble, balloon outlines, "
    "SFX lettering, katakana sfx, faux caption box, corner text box, watermark, scanlation credit, "
    "signature, logo, UI, duplicate composition, overexposed whiteout, bleached highlights"
)


def visual_english(value: str) -> str:
    """Keep only printable English prompt syntax. Never transliterate prose or names."""
    return " ".join(re.sub(r"[^\x20-\x7e]+", " ", value or "").split()).strip(" ,")


def lock_visual_prompt(prompt: str, negative: str, monochrome: bool) -> tuple[str, str]:
    """Idempotent at the provider boundary. Preserve structured MOSS coordinates."""
    def lock_caption(caption: str) -> str:
        clean = visual_english(caption)
        if FRAME_LOCK not in clean:
            clean = f"{clean}, {FRAME_LOCK}".strip(", ")
        if monochrome and INK_LOCK not in clean:
            clean = f"{INK_LOCK}. {clean}"
        return clean

    layout = None
    if prompt.lstrip().startswith("{"):
        try:
            layout = json.loads(prompt)
        except ValueError:
            pass
    if isinstance(layout, dict) and isinstance(layout.get("summary"), dict):
        summary = layout["summary"]
        summary["caption"] = lock_caption(str(summary.get("caption") or ""))
        for item in layout.get("items") or []:
            if isinstance(item, dict) and "caption" in item:
                item["caption"] = visual_english(str(item["caption"]))
        positive = json.dumps(layout, ensure_ascii=True)
    else:
        positive = lock_caption(prompt)
    ink_negative = "color, full color, chromatic tint, colored ink, saturated, sepia" if monochrome else ""
    return positive, _dedupe_tags(", ".join((TEXT_NEGATIVE, ink_negative, negative)))


def is_avatar_scene(prompt: str) -> bool:
    """Match the visual settings shared by Studio's natural, tag and MOSS prompts."""
    return bool(re.search(r"\b(?:ancient Chinese wuxia|western fantasy|fantasy MMORPG|immersive MMORPG)\b", prompt, re.I))


def _studio_visual_prompts(
    panel: PanelSpec, manifest: ProjectManifest, color_mode: ColorMode, tags: str,
) -> tuple[str, str, str]:
    mono = color_mode == ColorMode.MONOCHROME
    style = manifest.style
    if mono:
        medium = (
            "Japanese manga, crisp variable weight G-pen ink contours, decisive solid ink blacks, "
            "layered halftone screentones and expressive hatching"
        )
    elif color_mode != style.color_mode:
        medium = (
            "luminous full color anime illustration, clean 2D cel shading with grounded shadows, "
            "balanced midtone exposure and atmospheric depth"
        )
    elif style.style_prompt_natural:
        medium = style.style_prompt_natural
    elif not getattr(style, "is_anime_like", True):
        medium = f"{style.art_style}, grounded shadow values, balanced midtone exposure and atmospheric lighting depth"
    else:
        medium = (
            f"{style.art_style}, crisp 2D cel-anime ink discipline, grounded shadow values, "
            "balanced midtone exposure and atmospheric lighting depth"
        )
    action = visual_english(panel.action_and_expression)
    role_val = getattr(panel.role, "value", str(panel.role)).lower()
    is_solo_panel = (
        len(panel.character_ids) == 1
        and role_val not in ("scenery", "establishing", "group", "crowd")
        and not re.search(r"\b(?:crowd|group\s+of|bystanders?|commuters?)\b", action, re.I)
    )
    solo_prefix = (
        "strictly ONE single character only, tight head-and-shoulders close-up centered in frame with softly blurred background, "
        if (is_solo_panel and role_val in ("closeup", "insert"))
        else ("solo single focal character, " if is_solo_panel else "")
    )
    solo_neg = (
        "duplicate character, clone, multiple identical people, twin copy, second copy of same character, "
        "double portrait, foreground face with background body, two identical girls, two identical boys, "
        "inset portrait, split composition"
        if is_solo_panel
        else ""
    )
    loc_obj = manifest.get_location(panel.location_id) if panel.location_id else None
    loc_ctx = f"{loc_obj.name if loc_obj else ''} {loc_obj.architecture_and_props if loc_obj else ''} {action}"
    is_wuxia_game_panel = bool(
        is_avatar_scene(action)
        or re.search(r"忘情岛|梦游江湖|武侠|网游|江湖|wuxia|mmorpg|ancient\s+chinese|martial[\s-]*hero", loc_ctx, re.I)
    )
    is_dorm_panel = bool(
        not is_wuxia_game_panel
        and re.search(r"宿舍|寝室|dormitory|bunk\s+beds?|dorm\s+room", loc_ctx, re.I)
    )
    realm_isolation_neg = (
        "modern dormitory, bunk beds, computer desk, laptop"
        if is_wuxia_game_panel
        else ("ancient wuxia robes, hanfu, sword, curved saber, fantasy armor" if is_dorm_panel else "")
    )
    base_art_neg_sv = (
        re.sub(r",?\s*western cartoon\b", "", COMMON_ARTIFACT_NEGATIVES, flags=re.I)
        if not getattr(style, "is_anime_like", True)
        else COMMON_ARTIFACT_NEGATIVES
    )
    negative = _dedupe_tags(", ".join((
        COLOR_MODE_DANBOORU_NEGATIVE[color_mode], base_art_neg_sv, style.extra_negative or "",
        style.style_negative_prompt or "",
        solo_neg,
        realm_isolation_neg,
        "scanlation watermark, translator credit box, garbled katakana, faux japanese caption box" if panel.redraw_source_path else "",
        "modern streetwear, business shirt, blouse, hoodie, jeans, school uniform" if is_avatar_scene(action) else "",
        "outdoors, rooftop, open sky, horizon" if "enclosed interior" in action else "",
    )))
    dan_style_tail = (
        sanitize_for_monochrome(style.style_tags_danbooru)
        if (mono and style.style_tags_danbooru)
        else (style.style_tags_danbooru or "")
    )
    tags_str = tags.strip() if isinstance(tags, str) else ("" if isinstance(tags, bool) else str(tags or "").strip())
    natural, negative = lock_visual_prompt(f"{solo_prefix}{action}. {medium}. {style.line_style}.", negative, mono)
    dan_raw = ", ".join(p for p in (tags_str, dan_style_tail, medium, "clean lineart") if p)
    dan, _ = lock_visual_prompt(dan_raw, negative, mono)
    return sanitize_for_visual_safety(natural), sanitize_for_visual_safety(dan), negative


def compile_panel_prompts(panel: PanelSpec, manifest: ProjectManifest) -> tuple[str, str, str]:
    """Compile (prompt_natural, prompt_danbooru, negative_prompt) for a single PanelSpec."""
    style = manifest.style
    page_obj = next((pg for pg in manifest.pages if pg.page == panel.page), None)
    eff_color_mode = (page_obj.color_mode_override if page_obj and page_obj.color_mode_override else style.color_mode)
    studio_tags = (manifest.metadata.get("studio_visual_tags") or {}).get(panel.id)
    if studio_tags is not None:
        return _studio_visual_prompts(panel, manifest, eff_color_mode, studio_tags)
    eff_style = style.model_copy(update={"color_mode": eff_color_mode}) if eff_color_mode != style.color_mode else style
    target_is_3d = is_3d_style(eff_style, panel.redraw_mode)
    chars = [c for cid in panel.character_ids if (c := manifest.get_character(cid)) is not None]
    loc: LocationBible | None = manifest.get_location(panel.location_id) if panel.location_id else None
    id_to_name: dict[str, str] = {c.id: c.name for c in manifest.characters}
    id_to_name.update({l.id: l.name for l in manifest.locations})

    # ---- 1) Natural-language prompt (Nano Banana / Gemini / OpenAI / Flux) ----
    nat_sections: list[str] = []
    if eff_color_mode == ColorMode.FULL_COLOR and style.color_mode == ColorMode.MONOCHROME:
        style_clause = (
            f"Cinematic Japanese seinen manga magazine color lead / cover illustration, rich painterly anime watercolor & ink linework, "
            f"evocative atmospheric lighting and poetic color grading. {style.line_style}."
        )
    else:
        style_clause = f"{style.art_style}. {style.line_style}. Palette: {style.color_palette}."
    if eff_color_mode == ColorMode.MONOCHROME:
        style_clause += (
            " STRICTLY pure monochrome black ink, crisp white paper, and traditional grayscale halftone dot screentone ONLY; "
            "ZERO color or color tint. Express background depth strictly via crisp hand-inked lineweight density, clean hatching, "
            "and layered screentones — strictly NO photographic bokeh, NO gaussian blur, NO out-of-focus soft digital blur, "
            "NO airbrush gradients, and NO 3D plastic sheen."
        )
    elif eff_color_mode == ColorMode.DUOTONE and style.accent_color:
        style_clause += f" Monochrome ink and grayscale screentone with ONLY selective {style.accent_color} spot-color accents."
    if style.anatomy_proportion:
        style_clause += f" Character anatomy & proportions: {style.anatomy_proportion}."
    if style.style_prompt_natural:
        nat_tpl = (
            sanitize_for_monochrome(style.style_prompt_natural)
            if eff_color_mode == ColorMode.MONOCHROME
            else style.style_prompt_natural
        )
        style_clause += f" {nat_tpl}."
    if style.extra_positive:
        style_clause += f" {style.extra_positive}."
    nat_sections.append(style_clause)

    # Rich cross-domain & cross-style redraw instructions when in manga2manga mode!
    if panel.redraw_source_path:
        eff_fidelity = panel.pose_fidelity
        if eff_fidelity == "auto":
            if panel.redraw_layout_mode == "recompose":
                eff_fidelity = "creative"
            elif panel.redraw_mode == RedrawMode.COLORIZE:
                eff_fidelity = "strict"
            else:
                eff_fidelity = "balanced"
        fidelity_map = {
            "strict": "Strictly preserve the exact camera angle, silhouette placement, and character poses from Image 1",
            "balanced": "Preserve the core composition, camera perspective, character blocking, and emotional beat from Image 1 while freely adapting facial/anatomical proportions and brushwork to the target style",
            "creative": "Use Image 1 strictly as a story-beat and prop reference while boldly re-staging camera perspective, proportions, brushwork, and dramatic lighting in the target style",
        }
        redraw_lines = [f"UNIVERSAL STYLE REDRAW MODE ({panel.redraw_mode.value}): {fidelity_map[eff_fidelity]}."]
        if panel.redraw_mode == RedrawMode.REMASTER:
            redraw_lines.append(
                "COMMERCIAL MANGA REMASTERING: Treat Image 1 strictly as a rough storyboard draft rather than a tracing template. "
                "Preserve the exact plot beat, comedic/action timing, expressive character attitude, and spatial blocking, "
                "but COMPLETELY elevate the drawing to top-tier serialized commercial manga craft: accurate human & five-finger anatomy, "
                "solid 3D spatial perspective, rich architectural/environmental detail, authoritative G-pen lineweight variation, "
                "decisive solid black shadows, and refined halftone screentones. Strictly NEVER trace wobbly sketch lines or stick-figure forms."
            )
        elif panel.redraw_mode == RedrawMode.COLORIZE:
            redraw_lines.append(
                "FAITHFUL B&W-TO-FULL-COLOR COLORIZATION: Preserve 100% of Image 1's original ink composition, camera framing, "
                "character poses, and facial expressions. Completely strip away monochrome halftone dot grain, screentone noise, "
                "and muddy gray paper smudges, replacing them with a unified cinematic full-color palette, natural bounce lighting, "
                "and clean color-locked hair, skin, and garment hues strictly matching the attached character/location reference sheets."
            )
        elif panel.redraw_mode == RedrawMode.TWO_D_TO_3D or target_is_3d:
            redraw_lines.append(
                "2D-TO-3D CGI RECONSTRUCTION: Completely transform the flat 2D source panel in Image 1 into a volumetric sculpted "
                "3D CGI rendered graphic novel frame. Render solid 3D character geometry consistent with the 3D character reference sheets, "
                "realistic PBR materials (fabric weave, metal, subsurface skin scattering), volumetric cinema lighting, ambient occlusion, "
                "and filmic depth of field. Strictly ELIMINATE all flat 2D ink outlines, pen hatching, and halftone screentone dots."
            )
        elif panel.redraw_mode == RedrawMode.THREE_D_TO_2D or panel.source_domain in (SourceDomain.THREE_D, SourceDomain.PHOTO):
            redraw_lines.append(
                "3D/PHOTO-TO-2D MANGA TRANSLATION: Completely discard all 3D CGI rendering, PBR specular plastic shine, "
                "oily skin texture, photographic depth-of-field noise, stiff 3D studio lighting, and realistic skin pores. "
                "Re-draw every form from scratch as authentic hand-inked 2D manga art with lively lineweight variation, "
                "clean 2D hair clusters, expressive 2D anime/manga eyes and facial acting, and crisp 2D cel/screentone shadow shapes."
            )
        elif panel.redraw_mode == RedrawMode.ARTIST_STYLE or style.style_reference_paths:
            redraw_lines.append(
                "ARTIST STYLE TRANSFER: Faithfully adopt the exact ink lineweight, hatching rhythm, eye rendering, "
                "shadow vocabulary, and rendering texture of the attached style reference image(s) while keeping the source panel's scene and narrative action."
            )
        elif panel.redraw_mode == RedrawMode.GENRE_SHIFT or panel.genre_shift_note:
            shift_txt = panel.genre_shift_note or f"Transform the source aesthetic completely into '{style.name}' ({style.genre_tone}) manga sensibilities."
            redraw_lines.append(
                f"GENRE / DEMOGRAPHIC TRANSFORMATION: {shift_txt} "
                "Actively re-draw facial structure, eye proportions, shading intensity, ink weight, and dramatic atmosphere "
                "so the result reads authentically as the target manga demographic rather than a surface filter."
            )
        elif panel.redraw_mode == RedrawMode.MONOCHROME_INK:
            redraw_lines.append(
                "COLOR-TO-B&W MANGA INKING: Translate all colors from the source panel into crisp black ink fills, "
                "expressive white highlights, and layered neutral grayscale halftone screentones with ZERO color remnants."
            )
        if panel.redraw_layout_mode == "recompose":
            recomp_msg = (
                "CINEMATIC RECOMPOSITION: Inherit ONLY the narrative event, character identities/actions, and essential props from Image 1. "
                "Boldly re-stage the camera angle, dramatic depth perspective, and silhouette choreography to match the upgraded "
                "`Framing & Camera` and `Scene Action & Expression` below with maximum commercial manga impact."
            )
            if panel.role in (PanelRole.CLOSEUP, PanelRole.IMPACT):
                recomp_msg += (
                    " Inherit ONLY lighting mood, palette, and rendering finish from any previous-panel reference — "
                    "strictly DO NOT copy the previous panel's architectural perspective, horizon line, or camera framing; "
                    "push bold low-angle/high-angle depth, foreshortening, and tight close-up focus."
                )
            redraw_lines.append(recomp_msg)
        if panel.source_erase_hints:
            erase_txt = clean_prompt_placeholders_and_ids(panel.source_erase_hints, id_to_name)
            if eff_color_mode == ColorMode.MONOCHROME:
                erase_txt = sanitize_for_monochrome(erase_txt)
            if erase_txt:
                redraw_lines.append(
                    f"EXPLICIT SOURCE ARTIFACT ERASURE: Thoroughly remove and seamlessly repaint the underlying background/body over "
                    f"these legacy overlays present in Image 1: {erase_txt}."
                )
        redraw_lines.append(
            "TEXT & BUBBLE CLEANUP: Completely REMOVE any original speech bubbles, sound effects, subtitles, scanlation stamps, "
            "website watermarks, page numbers, or panel borders present in Image 1, seamlessly painting the underlying artwork."
        )
        nat_sections.append(" ".join(redraw_lines))

    # Avoid fighting Image 1's natural crop on preserve/repanel redraws; keep strict framing guidance for novel2manga & recompose!
    if panel.redraw_source_path and panel.redraw_layout_mode != "recompose":
        nat_sections.append(
            f"Framing & Camera: Faithfully match the natural framing, subject crop, and camera perspective of Image 1 "
            f"({panel.role.value} shot, camera angle: {panel.camera_angle})."
        )
    else:
        nat_sections.append(f"Framing & Camera: {_framing_guidance_natural(panel.role)}. Camera angle: {panel.camera_angle}.")

    # Location block (dropped intentionally for isolated emotional close-ups if no location_id)
    if loc and panel.role not in (PanelRole.INSERT,):
        loc_desc = clean_prompt_placeholders_and_ids(
            f"{loc.name} ({loc.time_of_day}): {loc.architecture_and_props}. Lighting: {loc.lighting}.",
            id_to_name,
        )
        if eff_color_mode == ColorMode.MONOCHROME:
            if loc.monochrome_translation:
                loc_desc = f"{loc_desc} Tonal rendering: {loc.monochrome_translation}."
            loc_desc = sanitize_for_monochrome(loc_desc)
        if panel.role == PanelRole.CLOSEUP:
            if eff_color_mode == ColorMode.MONOCHROME:
                nat_sections.append(
                    f"Background: cleanly simplified hand-inked lines and fine halftone screentone hinting at {loc_desc} "
                    f"(strictly crisp ink/screentone depth, NO photographic bokeh or gaussian blur)"
                )
            else:
                nat_sections.append(f"Background: softly simplified hint of {loc_desc}")
        else:
            nat_sections.append(f"Environment: {loc_desc}")
    elif panel.role in (PanelRole.CLOSEUP, PanelRole.INSERT):
        nat_sections.append("Background: clean simplified manga paper/screentone emotional backdrop.")

    # Characters block (strictly frame-scoped + anti-pose-leakage + full-color palette lock!)
    if chars and panel.role != PanelRole.SCENERY:
        char_lines: list[str] = []
        palette_locks: list[str] = []
        has_char_ref = any(c.reference_sheet_path for c in chars)
        for c in chars:
            sv = panel.character_states.get(c.id, "")
            desc = character_descriptor_for_role(c, panel.role, eff_style, state_variant=sv)
            char_lines.append(f"- {c.name}: {desc}")
            if eff_color_mode != ColorMode.MONOCHROME:
                pal = resolve_character_palette(c, sv)
                if pal:
                    palette_locks.append(f"{c.name} -> {pal}")
        nat_sections.append("Characters in frame:\n" + "\n".join(char_lines))
        if palette_locks:
            nat_sections.append(
                "CANONICAL COLOR LOCK (MUST NOT DRIFT): " + "; ".join(palette_locks) + "."
            )
        if has_char_ref and not panel.redraw_source_path:
            nat_sections.append(
                "CRITICAL CONSISTENCY RULE: Match each character's exact face, hair, signature anchor, and outfit from their "
                "reference sheet, but DO NOT copy the static standing pose or multi-view turnaround layout of the reference sheet — "
                "draw each character EXACTLY ONCE as a single cohesive figure posed naturally in the scene (strictly NO duplicate figures, "
                "NO floating disembodied close-up heads, NO collage insets)."
            )
    else:
        nat_sections.append("No humans present in frame.")

    # Action, gaze, asymmetric 3D left/right rear-view guard, and bubble headroom
    action_text = clean_prompt_placeholders_and_ids(panel.action_and_expression or panel.beat_summary, id_to_name)
    if eff_color_mode == ColorMode.MONOCHROME:
        action_text = sanitize_for_monochrome(action_text)
    nat_sections.append(f"Scene Action & Expression: {action_text}.")
    gaze_text = clean_prompt_placeholders_and_ids(panel.gaze_direction, id_to_name) if panel.gaze_direction else ""
    if gaze_text and chars:
        nat_sections.append(f"Eye-line / Gaze: {gaze_text}.")
    if chars:
        view_blob = f"{panel.camera_angle} {action_text} {panel.beat_summary} {gaze_text}"
        if _REAR_VIEW_RE.search(view_blob):
            asym_chars = [
                c.name
                for c in chars
                if _ASYMMETRIC_TRAIT_RE.search(
                    f"{c.slots.head} {c.slots.signature_anchor} {c.slots.upper} {(c.state_variants or {}).get(panel.character_states.get(c.id, ''), '')}"
                )
            ]
            if asym_chars:
                nat_sections.append(
                    f"3D ANATOMICAL LEFT/RIGHT SPATIAL GUARD (REAR/OVER-THE-SHOULDER VIEW for {', '.join(asym_chars)}): "
                    f"Because the character is viewed from behind or over-the-shoulder, strictly preserve true 3D physical chirality — "
                    f"asymmetric traits on the character's anatomical LEFT side MUST stay on the viewer's LEFT side of the frame, "
                    f"and traits on their anatomical RIGHT side MUST stay on the viewer's RIGHT side (NEVER mirror-flip front-view asymmetric features!)."
                )
    if panel.bubble_headroom_hint:
        hint = sanitize_for_monochrome(panel.bubble_headroom_hint) if eff_color_mode == ColorMode.MONOCHROME else panel.bubble_headroom_hint
        nat_sections.append(f"Composition Headroom (for later lettering): {hint}.")

    has_ui_or_sfx = any(t.kind in (BubbleKind.SYSTEM_UI, BubbleKind.SFX) for t in panel.texts) or bool(
        _SCREEN_OR_UI_HINT_RE.search(f"{panel.action_and_expression} {panel.beat_summary}")
    )
    if has_ui_or_sfx:
        nat_sections.append(
            "CRITICAL POST-PRODUCTION TEXT RULE: All UI popups, system notifications, chat boxes, buttons, and sound effects "
            "are composited later in post-production — render a pure wordless illustration completely free of floating UI boxes, "
            "blank white rectangles, buttons, English/Japanese/Chinese letters, or katakana SFX. Any in-scene screen or monitor "
            "must show only soft abstract luminous light shapes with no readable symbols."
        )

    nat_sections.append(
        "SINGLE UNIFIED PHYSICAL CAMERA SPACE: Depict ONE continuous shot from ONE camera viewpoint — strictly NO "
        "picture-in-picture insets, NO disembodied foreground close-up hands pasted over a medium-shot scene, "
        "NO split-screen dual timelines, NO same character appearing twice in the same panel!"
    )

    nat_sections.append(
        "STRICT OUTPUT CLEANLINESS: Single continuous unified camera shot filling the entire canvas full-bleed edge-to-edge. "
        "Leave the artwork completely free of white margins, black outer panel frames, internal split-screen divider lines, "
        "multiple sub-panels, speech bubbles, blank rectangular UI or caption boxes, Japanese katakana/hiragana/Chinese sound "
        "effects, readable letters, or watermarks."
    )
    prompt_natural = "\n".join(nat_sections)

    # ---- 2) Anima / SDXL Hybrid Danbooru+Natural Prompt (ComfyUI) ----
    dan_parts: list[str] = []
    # Quality + preset style anchor at the very start (critical for Anima DiT quality!)
    if eff_color_mode == ColorMode.FULL_COLOR and style.color_mode == ColorMode.MONOCHROME:
        preset_prefix = STYLE_PRESET_DANBOORU_PREFIX["full_color_anime"]
    elif target_is_3d:
        preset_prefix = STYLE_PRESET_DANBOORU_PREFIX.get(style.preset) or STYLE_PRESET_DANBOORU_PREFIX["cinematic_3d_comic"]
    else:
        preset_prefix = STYLE_PRESET_DANBOORU_PREFIX.get(style.preset, "masterpiece, best quality, newest, highres")
    if eff_color_mode == ColorMode.MONOCHROME:
        preset_prefix = sanitize_for_monochrome(preset_prefix)
    dan_parts.append(preset_prefix)
    if style.artist_tags:
        dan_parts.extend(style.artist_tags)

    dan_parts.append(_headcount_tags(chars, panel.role))

    # Role-appropriate framing tags (complements frame-scoped slots for Anima/Qwen3-0.6B)
    role_framing_tags = {
        PanelRole.ESTABLISHING: "wide shot, establishing shot",
        PanelRole.SCENERY: "scenery, wide shot",
        PanelRole.FULL: "full body",
        PanelRole.MEDIUM: "upper body, medium shot",
        PanelRole.CLOSEUP: "close-up, face focus, portrait",
        PanelRole.INSERT: "close-up, macro detail focus",
        PanelRole.IMPACT: "dynamic angle, dramatic composition, intense contrast",
        PanelRole.COVER: "cover illustration, full composition, dramatic lighting",
    }.get(panel.role, "")
    if role_framing_tags and not (panel.redraw_source_path and panel.redraw_layout_mode != "recompose"):
        dan_parts.append(role_framing_tags)

    # Promote emotion & facial-acting tags right after headcount/framing so Qwen3/Anima prioritizes expressive acting!
    emotion_boost = extract_emotion_acting_boost(panel) if (chars and panel.role != PanelRole.SCENERY) else ""
    if emotion_boost:
        dan_parts.append(emotion_boost)

    # Character descriptors (clean compact diffusion-safe slots; separated clauses for multi-character Qwen3 binding!)
    if len(chars) >= 2 and panel.role != PanelRole.SCENERY:
        char_clauses: list[str] = []
        for idx_c, c in enumerate(chars, start=1):
            sv = panel.character_states.get(c.id, "")
            c_bits = [
                b
                for b in (
                    c.lora_trigger,
                    c.anime_anchor,
                    character_descriptor_for_role(c, panel.role, eff_style, state_variant=sv, for_diffusion=True),
                )
                if b
            ]
            if c_bits:
                subj_lbl = "woman/girl" if c.gender_tag == "1girl" else ("man/boy" if c.gender_tag == "1boy" else "character")
                char_clauses.append(f"Character {idx_c} ({subj_lbl}): {', '.join(c_bits)}.")
        if char_clauses:
            dan_parts.append(" ".join(char_clauses))
    else:
        for c in chars:
            if c.lora_trigger:
                dan_parts.append(c.lora_trigger)
            if c.anime_anchor:
                dan_parts.append(c.anime_anchor)
            sv = panel.character_states.get(c.id, "")
            dan_parts.append(character_descriptor_for_role(c, panel.role, eff_style, state_variant=sv, for_diffusion=True))

    if action_text:
        dan_parts.append(action_text)
    if gaze_text and chars:
        dan_parts.append(gaze_text)
    if panel.camera_angle and panel.camera_angle != "eye-level":
        angle_map = {
            "low-angle": "from below",
            "high-angle": "from above",
            "birds-eye": "from above, bird's-eye view",
            "dutch-angle": "dutch angle",
            "over-the-shoulder": "over the shoulder, from behind",
        }
        dan_parts.append(angle_map.get(panel.camera_angle, panel.camera_angle))
    is_color_bg_focus = (
        not target_is_3d
        and eff_color_mode in (ColorMode.FULL_COLOR, ColorMode.WATERCOLOR, ColorMode.INK_WASH)
    )
    if loc and panel.role != PanelRole.INSERT:
        loc_tags = loc.danbooru_tags or loc.architecture_and_props
        if len(chars) <= 2 and _QUIET_EMPTY_SCENE_RE.search(f"{action_text} {panel.beat_summary}"):
            loc_tags = re.sub(r",?\s*\b(?:crowd|crowded|palanquin)\b", "", loc_tags, flags=re.I).strip(" ,")
        if eff_color_mode == ColorMode.MONOCHROME:
            loc_tags = sanitize_for_monochrome(loc_tags)
        if panel.role == PanelRole.CLOSEUP:
            if eff_color_mode == ColorMode.MONOCHROME:
                dan_parts.append("simple background, screentone background")
            else:
                dan_parts.append("simple softly blurred background, shallow depth of field, bokeh, sharp focus on character")
        elif is_color_bg_focus and (
            panel.role in (PanelRole.MEDIUM, PanelRole.IMPACT)
            or (panel.role == PanelRole.FULL and len(chars) >= 1)
        ):
            dan_parts.append(
                f"{loc_tags}, shallow depth of field, softly simplified atmospheric background, strong figure-ground contrast, sharp focus on subject"
            )
        else:
            dan_parts.append(loc_tags)
    else:
        dan_parts.append("simple background" if eff_color_mode == ColorMode.MONOCHROME else "simple softly blurred background, sharp focus on subject")

    # Sanitize headroom hint so diffusion models NEVER see positive tokens like "speech bubble" or "SFX"!
    if panel.bubble_headroom_hint:
        safe_hr = sanitize_headroom_for_diffusion(panel.bubble_headroom_hint)
        if safe_hr:
            dan_parts.append(
                sanitize_for_monochrome(safe_hr) if eff_color_mode == ColorMode.MONOCHROME else safe_hr
            )

    if eff_color_mode == ColorMode.DUOTONE and style.accent_color:
        dan_parts.append(f"greyscale, monochrome, spot color, {style.accent_color} accent, limited palette, high contrast, manga, ink")
    else:
        cm_pos = (
            "3d, cgi, volumetric lighting, pbr materials, cinematic 3d rendering, detailed background"
            if target_is_3d
            else COLOR_MODE_DANBOORU_POSITIVE[eff_color_mode]
        )
        # Prevent over-detailed distracting backgrounds on character-focused color panels (keep crisp detail on ESTABLISHING/SCENERY)!
        if is_color_bg_focus and (
            panel.role in (PanelRole.MEDIUM, PanelRole.CLOSEUP, PanelRole.IMPACT, PanelRole.INSERT)
            or (panel.role == PanelRole.FULL and len(chars) >= 1)
        ):
            cm_pos = re.sub(r",?\s*detailed background", "", cm_pos, flags=re.I).strip(" ,")
            cm_pos = f"{cm_pos}, atmospheric depth, visual focal guidance"
        dan_parts.append(cm_pos)
    if style.style_tags_danbooru:
        dan_parts.append(
            sanitize_for_monochrome(style.style_tags_danbooru)
            if eff_color_mode == ColorMode.MONOCHROME
            else style.style_tags_danbooru
        )
    if style.extra_positive:
        dan_parts.append(
            sanitize_for_monochrome(style.extra_positive)
            if eff_color_mode == ColorMode.MONOCHROME
            else style.extra_positive
        )
    dan_parts.append("clean full-bleed artwork, no text, no speech bubbles")
    prompt_danbooru = _dedupe_tags(", ".join(p for p in dan_parts if p))

    # ---- 3) Context-aware Negative Prompt ----
    base_cm_neg = COLOR_MODE_DANBOORU_NEGATIVE[eff_color_mode]
    base_art_neg = (
        re.sub(r",?\s*western cartoon\b", "", COMMON_ARTIFACT_NEGATIVES, flags=re.I)
        if not getattr(style, "is_anime_like", True)
        else COMMON_ARTIFACT_NEGATIVES
    )
    if target_is_3d:
        base_cm_neg = _strip_3d_negatives(base_cm_neg)
        base_art_neg = _strip_3d_negatives(base_art_neg)
    neg_parts: list[str] = [base_cm_neg, base_art_neg]
    if target_is_3d:
        neg_parts.append(THREE_D_TARGET_NEGATIVES)
    # Add anti-cropping negatives for full/medium/establishing shots in T2I & recompose (skip on preserve/repanel redraws so
    # Image 1's natural close/partial framing is never contradicted by `cropped legs / head out of frame`!)
    if panel.role in (PanelRole.FULL, PanelRole.MEDIUM, PanelRole.ESTABLISHING) and not (
        panel.redraw_source_path and panel.redraw_layout_mode != "recompose"
    ):
        neg_parts.append(FRAME_CROP_NEGATIVES)
    # ONLY forbid multiple people on single-character or empty panels!
    if len(chars) <= 1:
        neg_parts.append("multiple people, extra person, duplicate, 2girls, 2boys")
    # Strongly suppress 3D/photorealistic bleed during 3D-to-2D redraws (never when target IS 3D!)
    if not target_is_3d and (
        panel.redraw_mode == RedrawMode.THREE_D_TO_2D or panel.source_domain in (SourceDomain.THREE_D, SourceDomain.PHOTO)
    ):
        neg_parts.append("3d, cgi, blender, unreal engine, photorealistic, photo, real life, plastic skin, pbr shading, subsurface scattering")
    if style.style_negative_prompt:
        neg_parts.append(style.style_negative_prompt)
    if style.extra_negative:
        neg_parts.append(style.extra_negative)
    negative_prompt = _dedupe_tags(", ".join(p for p in neg_parts if p))

    prompt_natural = sanitize_for_visual_safety(prompt_natural)
    prompt_danbooru = sanitize_for_visual_safety(prompt_danbooru)
    return prompt_natural, prompt_danbooru, negative_prompt


def _character_match_tokens(char: CharacterBible, *, include_gender_nouns: bool) -> list[str]:
    """Build universal case-insensitive search tokens identifying `char` inside action/beat clauses."""
    toks: list[str] = []
    for raw in [char.name, *char.aliases]:
        for part in re.split(r"[/|()（）\s]+", raw or ""):
            p = part.strip()
            if len(p) >= 2:
                toks.append(p.lower())
    # Non-numeric tokens from character id (e.g. `char_elsa` -> `elsa`, `char_vaccine_man` -> `vaccine`)
    for part in re.split(r"[_-]+", re.sub(r"^char_", "", char.id or "", flags=re.I)):
        p = part.strip().lower()
        if len(p) >= 3 and not p.isdigit() and p not in ("char", "character", "npc", "extra"):
            toks.append(p)
    if include_gender_nouns:
        if char.gender_tag == "1girl":
            toks.extend(["girl", "woman", "lady", "female", "she ", " her ", "女孩", "少女", "女子", "女性", "她"])
        elif char.gender_tag == "1boy":
            toks.extend(["boy", "man", "guy", "male", "monster", "villain", "hero", "he ", " his ", "男孩", "男子", "男人", "男主", "怪物", "巨人", "他"])
    # Deduplicate preserving order
    seen: set[str] = set()
    out: list[str] = []
    for t in toks:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _clause_mentions_char(clause_low: str, tokens: list[str]) -> int:
    """Count weighted mentions of `tokens` inside a lowercased clause."""
    padded = f" {clause_low} "
    hits = 0
    for tok in tokens:
        if any("\u4e00" <= ch <= "\u9fff" for ch in tok):
            if tok in clause_low:
                hits += 2
        elif tok.endswith(" ") or tok.startswith(" "):
            if tok in padded:
                hits += 1
        elif re.search(rf"\b{re.escape(tok)}\b", clause_low):
            hits += 2
    return hits


def compile_panel_regions(panel: PanelSpec, manifest: ProjectManifest) -> dict[str, Any] | None:
    """Compile spatially isolated regional prompts for 2–3 character non-overlapping panels.

    Prevents cross-subject attribute bleed (e.g., monster antennae or hair/outfit traits jumping onto
    a neighboring character) and isolates per-character emotional acting on Anima DiT (`ConditioningSetAreaPercentageVideo`)
    and SDXL (`ConditioningSetAreaPercentage`).
    Returns `None` for single-character, scenery, insert, cover, or physically overlapping panels.
    """
    chars = [c for cid in panel.character_ids if (c := manifest.get_character(cid)) is not None]
    if len(chars) < 2 or len(chars) > 3:
        return None
    if panel.role in (PanelRole.SCENERY, PanelRole.INSERT, PanelRole.COVER):
        return None

    action_raw = panel.action_and_expression or panel.beat_summary or ""
    if _OVERLAPPING_DUO_RE.search(action_raw):
        return None
    # Skip over-the-shoulder / rear-foreground framing (not a clean 50/50 horizontal left-right split!)
    if _REAR_VIEW_RE.search(f"{panel.camera_angle} {action_raw}"):
        return None
    # Skip VAE I2I redraws (3d_to_2d / genre_shift / auto) where source latent pixels ALREADY enforce spatial separation!
    if panel.redraw_source_path and panel.redraw_mode in (
        RedrawMode.THREE_D_TO_2D,
        RedrawMode.GENRE_SHIFT,
        RedrawMode.AUTO,
    ):
        return None

    style = manifest.style
    page_obj = next((pg for pg in manifest.pages if pg.page == panel.page), None)
    eff_color_mode = (page_obj.color_mode_override if page_obj and page_obj.color_mode_override else style.color_mode)
    eff_style = style.model_copy(update={"color_mode": eff_color_mode}) if eff_color_mode != style.color_mode else style
    target_is_3d = is_3d_style(eff_style, panel.redraw_mode)
    loc: LocationBible | None = manifest.get_location(panel.location_id) if panel.location_id else None
    id_to_name: dict[str, str] = {c.id: c.name for c in manifest.characters}
    id_to_name.update({l.id: l.name for l in manifest.locations})

    action_text = clean_prompt_placeholders_and_ids(action_raw, id_to_name)
    if eff_color_mode == ColorMode.MONOCHROME:
        action_text = sanitize_for_monochrome(action_text)
    gaze_text = clean_prompt_placeholders_and_ids(panel.gaze_direction, id_to_name) if panel.gaze_direction else ""
    beat_text = clean_prompt_placeholders_and_ids(panel.beat_summary, id_to_name)

    # Check if gender tags are unique across characters (allows safe gender-pronoun matching)
    gender_counts: dict[str, int] = {}
    for c in chars:
        gender_counts[c.gender_tag] = gender_counts.get(c.gender_tag, 0) + 1
    char_tokens = {
        c.id: _character_match_tokens(c, include_gender_nouns=(gender_counts.get(c.gender_tag, 0) == 1))
        for c in chars
    }

    # Split narrative cleanly at sentence boundaries AND before explicit left/right positional pivots
    # (never chopping mid-clause at ordinary commas, and keeping `action_text` separate from mixed Chinese `beat_text`!)
    _side_pivot_re = re.compile(
        r"(?=(?:positioned\s+(?:clearly\s+)?|standing\s+|kneeling\s+|sitting\s+)?\b(?:on\s+the\s+(?:left|right)(?:[\s-]+center)?(?:\s+side)?|to\s+the\s+(?:left|right)))",
        re.I,
    )
    action_clauses: list[str] = []
    for sent in re.split(r"[.;。；\n]+", action_text):
        s = sent.strip(" ,，")
        if not s:
            continue
        if _LEFT_SIDE_RE.search(s) and _RIGHT_SIDE_RE.search(s):
            parts = [p.strip(" ,，") for p in _side_pivot_re.split(s) if p.strip(" ,，")]
            action_clauses.extend(parts if len(parts) >= 2 else [s])
        else:
            action_clauses.append(s)

    beat_clauses = [s.strip(" ,，") for s in re.split(r"[.;。；，,\n]+", beat_text) if s.strip(" ,，")]

    side_score: dict[str, float] = {c.id: 0.0 for c in chars}
    explicit_side_hits = 0

    # Pass 1: Infer left-vs-right spatial placement from both action & beat clauses
    for cl in action_clauses + beat_clauses:
        cl_low = cl.lower()
        has_l = bool(_LEFT_SIDE_RE.search(cl))
        has_r = bool(_RIGHT_SIDE_RE.search(cl))
        if not (has_l ^ has_r):
            continue
        # Score by FIRST/strongest named character in the positional clause (subject of clause beats incidental object!)
        scores_here = {c.id: _clause_mentions_char(cl_low, char_tokens[c.id]) for c in chars}
        # Give a +2 subject bonus to whichever matched character is mentioned EARLIEST in the clause!
        first_pos: dict[str, int] = {}
        for c in chars:
            if scores_here[c.id] <= 0:
                continue
            best_p = 10**9
            for tok in char_tokens[c.id]:
                t_clean = tok.strip()
                if not t_clean:
                    continue
                if any("\u4e00" <= ch <= "\u9fff" for ch in t_clean):
                    idx_t = cl_low.find(t_clean)
                else:
                    m_tok = re.search(rf"\b{re.escape(t_clean)}\b", cl_low)
                    idx_t = m_tok.start() if m_tok else -1
                if 0 <= idx_t < best_p:
                    best_p = idx_t
            if best_p < 10**9:
                first_pos[c.id] = best_p
        if first_pos:
            subj_cid = min(first_pos, key=first_pos.get)  # type: ignore[arg-type]
            scores_here[subj_cid] += 2
        best_score = max(scores_here.values()) if scores_here else 0
        if best_score > 0:
            winners = [cid for cid, sc in scores_here.items() if sc == best_score]
            if len(winners) == 1:
                if has_l:
                    side_score[winners[0]] -= 2.5
                else:
                    side_score[winners[0]] += 2.5
                explicit_side_hits += 1

    # Mild tiebreaker from speaker tail_target positions when available
    for t in panel.texts:
        if t.speaker and t.tail_target is not None:
            sp_low = t.speaker.lower()
            for c in chars:
                if _clause_mentions_char(sp_low, char_tokens[c.id]) > 0:
                    tx = float(t.tail_target[0])
                    if tx < 0.42:
                        side_score[c.id] -= 0.6
                    elif tx > 0.58:
                        side_score[c.id] += 0.6

    # Safety guard: on manga2manga redraws with an existing source image, NEVER guess left/right blindly!
    distinct_sides = len({round(v, 2) for v in side_score.values()})
    if panel.redraw_source_path and (explicit_side_hits == 0 or distinct_sides < len(chars)):
        return None

    # Sort characters left-to-right
    ordered_chars = sorted(
        chars,
        key=lambda c: (side_score[c.id], panel.character_ids.index(c.id)),
    )
    left_cid = ordered_chars[0].id
    right_cid = ordered_chars[-1].id

    # Pass 2: Strictly isolate per-character action clauses (ZERO cross-character or mismatched-scale leakage!)
    # Camera/environment-only clauses (e.g. "Wide establishing shot at the cliff edge...") belong ONLY in global_prompt,
    # NEVER inside one character's half (otherwise one side renders close-up while the other shrinks into a tiny ant!).
    _env_framing_only_re = re.compile(r"\b(wide\s+establishing\s+shot|establishing\s+shot|wide\s+shot|panoramic|overlooking)\b", re.I)
    char_action_clauses: dict[str, list[str]] = {c.id: [] for c in chars}
    for cl in action_clauses:
        cl_low = cl.lower()
        has_l = bool(_LEFT_SIDE_RE.search(cl))
        has_r = bool(_RIGHT_SIDE_RE.search(cl))
        if has_l and not has_r:
            char_action_clauses[left_cid].append(cl)
            continue
        if has_r and not has_l:
            char_action_clauses[right_cid].append(cl)
            continue
        if _env_framing_only_re.search(cl) and not any(
            _clause_mentions_char(cl_low, char_tokens[c.id]) >= 2 for c in chars
        ):
            continue
        scores_here = {c.id: _clause_mentions_char(cl_low, char_tokens[c.id]) for c in chars}
        ranked = sorted(scores_here.items(), key=lambda kv: kv[1], reverse=True)
        # Only assign non-positional clauses when one character clearly dominates (never leak shared duo sentences!)
        if ranked and ranked[0][1] > 0 and (len(ranked) == 1 or ranked[0][1] > ranked[1][1]):
            char_action_clauses[ranked[0][0]].append(cl)

    # Build shared preset & color/monochrome anchors
    if eff_color_mode == ColorMode.FULL_COLOR and style.color_mode == ColorMode.MONOCHROME:
        preset_prefix = STYLE_PRESET_DANBOORU_PREFIX["full_color_anime"]
    elif target_is_3d:
        preset_prefix = STYLE_PRESET_DANBOORU_PREFIX.get(style.preset) or STYLE_PRESET_DANBOORU_PREFIX["cinematic_3d_comic"]
    else:
        preset_prefix = STYLE_PRESET_DANBOORU_PREFIX.get(style.preset, "masterpiece, best quality, newest, highres")
    if eff_color_mode == ColorMode.MONOCHROME:
        preset_prefix = sanitize_for_monochrome(preset_prefix)

    is_color_bg_focus = (
        not target_is_3d
        and eff_color_mode in (ColorMode.FULL_COLOR, ColorMode.WATERCOLOR, ColorMode.INK_WASH)
    )
    if eff_color_mode == ColorMode.DUOTONE and style.accent_color:
        cm_pos = f"greyscale, monochrome, spot color, {style.accent_color} accent, limited palette, high contrast, manga, ink"
    else:
        cm_pos = (
            "3d, cgi, volumetric lighting, pbr materials, cinematic 3d rendering"
            if target_is_3d
            else COLOR_MODE_DANBOORU_POSITIVE[eff_color_mode]
        )
        if is_color_bg_focus and panel.role in (PanelRole.FULL, PanelRole.MEDIUM, PanelRole.CLOSEUP, PanelRole.IMPACT):
            cm_pos = re.sub(r",?\s*detailed background", "", cm_pos, flags=re.I).strip(" ,")
            cm_pos = f"{cm_pos}, atmospheric depth, visual focal guidance"

    # Global base prompt: shared style + headcount + environment + framing (ZERO character-specific mutations!)
    global_parts: list[str] = [preset_prefix]
    if style.artist_tags:
        global_parts.extend(style.artist_tags)
    global_parts.append(_headcount_tags(ordered_chars, panel.role))
    if panel.camera_angle and panel.camera_angle != "eye-level":
        angle_map = {
            "low-angle": "from below",
            "high-angle": "from above",
            "birds-eye": "from above, bird's-eye view",
            "dutch-angle": "dutch angle",
            "over-the-shoulder": "over the shoulder",
        }
        global_parts.append(angle_map.get(panel.camera_angle, panel.camera_angle))
    if loc:
        loc_tags = loc.danbooru_tags or loc.architecture_and_props
        if _QUIET_EMPTY_SCENE_RE.search(f"{action_text} {beat_text}"):
            loc_tags = re.sub(r",?\s*\b(?:crowd|crowded|palanquin)\b", "", loc_tags, flags=re.I).strip(" ,")
        if eff_color_mode == ColorMode.MONOCHROME:
            loc_tags = sanitize_for_monochrome(loc_tags)
        if is_color_bg_focus and panel.role in (PanelRole.FULL, PanelRole.MEDIUM, PanelRole.IMPACT):
            global_parts.append(f"{loc_tags}, shallow depth of field, softly simplified atmospheric background, sharp focus on subjects")
        else:
            global_parts.append(loc_tags)
    if panel.bubble_headroom_hint:
        safe_hr = sanitize_headroom_for_diffusion(panel.bubble_headroom_hint)
        if safe_hr:
            global_parts.append(sanitize_for_monochrome(safe_hr) if eff_color_mode == ColorMode.MONOCHROME else safe_hr)
    global_parts.append(cm_pos)
    if style.style_tags_danbooru:
        global_parts.append(
            sanitize_for_monochrome(style.style_tags_danbooru)
            if eff_color_mode == ColorMode.MONOCHROME
            else style.style_tags_danbooru
        )
    if style.extra_positive:
        global_parts.append(
            sanitize_for_monochrome(style.extra_positive) if eff_color_mode == ColorMode.MONOCHROME else style.extra_positive
        )
    global_parts.append("clean full-bleed artwork, no text, no speech bubbles")
    global_prompt = sanitize_for_visual_safety(_dedupe_tags(", ".join(p for p in global_parts if p)))

    # Horizontal overlapping region spans (8% smooth center overlap prevents seams!)
    spans = [(0.0, 0.54), (0.46, 0.54)] if len(ordered_chars) == 2 else [(0.0, 0.38), (0.31, 0.38), (0.62, 0.38)]
    regions: list[dict[str, Any]] = []
    for (rx, rw), c in zip(spans, ordered_chars):
        sv = panel.character_states.get(c.id, "")
        c_desc = character_descriptor_for_role(c, panel.role, eff_style, state_variant=sv, for_diffusion=True)
        # Per-character action & dialogue emotion boost (isolated so character A's tears don't leak onto character B!)
        c_clauses = char_action_clauses.get(c.id) or []
        c_dial_texts: list[str] = []
        c_has_shout = False
        for t in panel.texts:
            if t.kind in (BubbleKind.SPEECH, BubbleKind.SHOUT, BubbleKind.THOUGHT, BubbleKind.WHISPER) and t.speaker:
                if _clause_mentions_char(t.speaker.lower(), char_tokens[c.id]) > 0:
                    c_dial_texts.append(t.text)
                    if t.kind == BubbleKind.SHOUT:
                        c_has_shout = True
        c_emotion = extract_emotion_acting_boost_from_text(
            " ".join(c_clauses + c_dial_texts),
            has_shout=c_has_shout,
        )
        # Include `solo` inside each isolated character region so neither half spawns a duplicate neighbor!
        r_parts: list[str] = [preset_prefix, c.gender_tag, "solo"]
        if c_emotion:
            r_parts.append(c_emotion)
        if c.lora_trigger:
            r_parts.append(c.lora_trigger)
        if c.anime_anchor:
            r_parts.append(c.anime_anchor)
        if c_desc:
            r_parts.append(c_desc)
        if c_clauses:
            # Strip subordinate clauses mentioning another character's clothing/body (e.g. "clutching the protagonist's white shirt")
            # so this isolated region never spawns a disembodied arm/head of the neighboring character!
            other_toks = [
                tok
                for oc in ordered_chars
                if oc.id != c.id
                for tok in char_tokens[oc.id]
                if len(tok.strip()) >= 4 and tok.strip() not in ("girl", "woman", "boy", "man", "lady", "male", "female")
            ]
            cleaned_c_clauses: list[str] = []
            for raw_cl in c_clauses[:3]:
                if other_toks:
                    sub_parts = [
                        sp.strip()
                        for sp in raw_cl.split(",")
                        if sp.strip() and not any(ot in sp.lower() for ot in other_toks)
                    ]
                    cleaned_c_clauses.append(", ".join(sub_parts) if sub_parts else raw_cl)
                else:
                    cleaned_c_clauses.append(raw_cl)
            r_parts.append(". ".join(cl for cl in cleaned_c_clauses if cl))
        r_parts.append(cm_pos)
        r_parts.append("no text, no speech bubbles")
        r_prompt = sanitize_for_visual_safety(_dedupe_tags(", ".join(p for p in r_parts if p)))
        regions.append(
            {
                "character_id": c.id,
                "character_name": c.name,
                "x": rx,
                "y": 0.0,
                "width": rw,
                "height": 1.0,
                "prompt": r_prompt,
                "lora_name": c.lora_name,
                "lora_strength": float(c.lora_strength),
                "lora_trigger": c.lora_trigger,
            }
        )

    return {"global_prompt": global_prompt, "regions": regions}


def compile_panel_lora_hooks(panel: PanelSpec, manifest: ProjectManifest) -> list[dict[str, Any]] | None:
    """Compile lightweight spatial Character LoRA Hook regions for multi-character panels where full regional
    prompt splitting is intentionally skipped (e.g., `3d_to_2d` VAE I2I or `over-the-shoulder` framing).

    Keeps the full global prompt intact (never fighting source image layout) while binding each character's
    Micro-LoRA strictly to their inferred horizontal side via `CreateHookLoraModelOnly` + `ConditioningSetProperties`!
    Returns `None` when fewer than 2 characters exist, no character has a trained `lora_name`, or left/right
    placement cannot be determined reliably.
    """
    chars = [c for cid in panel.character_ids if (c := manifest.get_character(cid)) is not None]
    if len(chars) < 2 or len(chars) > 3:
        return None
    if not any(c.lora_name for c in chars):
        return None
    if panel.role in (PanelRole.SCENERY, PanelRole.INSERT, PanelRole.COVER):
        return None

    action_raw = panel.action_and_expression or panel.beat_summary or ""
    if _OVERLAPPING_DUO_RE.search(action_raw):
        return None

    style = manifest.style
    page_obj = next((pg for pg in manifest.pages if pg.page == panel.page), None)
    eff_color_mode = (page_obj.color_mode_override if page_obj and page_obj.color_mode_override else style.color_mode)
    eff_style = style.model_copy(update={"color_mode": eff_color_mode}) if eff_color_mode != style.color_mode else style
    id_to_name: dict[str, str] = {c.id: c.name for c in manifest.characters}
    id_to_name.update({l.id: l.name for l in manifest.locations})
    action_text = clean_prompt_placeholders_and_ids(action_raw, id_to_name)
    beat_text = clean_prompt_placeholders_and_ids(panel.beat_summary, id_to_name)

    gender_counts: dict[str, int] = {}
    for c in chars:
        gender_counts[c.gender_tag] = gender_counts.get(c.gender_tag, 0) + 1
    char_tokens = {
        c.id: _character_match_tokens(c, include_gender_nouns=(gender_counts.get(c.gender_tag, 0) == 1))
        for c in chars
    }

    _side_pivot_re = re.compile(
        r"(?=(?:positioned\s+(?:clearly\s+)?|standing\s+|kneeling\s+|sitting\s+)?\b(?:on\s+the\s+(?:left|right)(?:[\s-]+center)?(?:\s+side)?|to\s+the\s+(?:left|right)))",
        re.I,
    )
    clauses: list[str] = []
    for sent in re.split(r"[.;。；\n]+", f"{action_text}\n{beat_text}"):
        s = sent.strip(" ,，")
        if not s:
            continue
        if _LEFT_SIDE_RE.search(s) and _RIGHT_SIDE_RE.search(s):
            parts = [p.strip(" ,，") for p in _side_pivot_re.split(s) if p.strip(" ,，")]
            clauses.extend(parts if len(parts) >= 2 else [s])
        else:
            clauses.append(s)
    side_score: dict[str, float] = {c.id: 0.0 for c in chars}
    explicit_hits = 0
    for cl in clauses:
        cl_low = cl.lower()
        has_l = bool(_LEFT_SIDE_RE.search(cl))
        has_r = bool(_RIGHT_SIDE_RE.search(cl))
        if not (has_l ^ has_r):
            continue
        scores_here = {c.id: _clause_mentions_char(cl_low, char_tokens[c.id]) for c in chars}
        first_pos: dict[str, int] = {}
        for c in chars:
            if scores_here[c.id] <= 0:
                continue
            best_p = 10**9
            for tok in char_tokens[c.id]:
                t_clean = tok.strip()
                if not t_clean:
                    continue
                if any("\u4e00" <= ch <= "\u9fff" for ch in t_clean):
                    idx_t = cl_low.find(t_clean)
                else:
                    m_tok = re.search(rf"\b{re.escape(t_clean)}\b", cl_low)
                    idx_t = m_tok.start() if m_tok else -1
                if 0 <= idx_t < best_p:
                    best_p = idx_t
            if best_p < 10**9:
                first_pos[c.id] = best_p
        if first_pos:
            subj_cid = min(first_pos, key=first_pos.get)  # type: ignore[arg-type]
            scores_here[subj_cid] += 2
        best_s = max(scores_here.values()) if scores_here else 0
        if best_s > 0:
            winners = [cid for cid, sc in scores_here.items() if sc == best_s]
            if len(winners) == 1:
                side_score[winners[0]] += -2.5 if has_l else 2.5
                explicit_hits += 1

    # Also leverage speaker tail_target x coordinates as mild positional evidence
    for t in panel.texts:
        if t.speaker and t.tail_target is not None:
            sp_low = t.speaker.lower()
            for c in chars:
                if _clause_mentions_char(sp_low, char_tokens[c.id]) > 0:
                    tx = float(t.tail_target[0])
                    if tx < 0.42:
                        side_score[c.id] -= 0.6
                    elif tx > 0.58:
                        side_score[c.id] += 0.6

    distinct_sides = len({round(v, 2) for v in side_score.values()})
    if explicit_hits == 0 or distinct_sides < len(chars):
        return None

    ordered = sorted(chars, key=lambda c: (side_score[c.id], panel.character_ids.index(c.id)))
    spans = [(0.0, 0.54), (0.46, 0.54)] if len(ordered) == 2 else [(0.0, 0.38), (0.31, 0.38), (0.62, 0.38)]
    preset_prefix = STYLE_PRESET_DANBOORU_PREFIX.get(style.preset, "masterpiece, best quality, newest, highres")
    if eff_color_mode == ColorMode.MONOCHROME:
        preset_prefix = sanitize_for_monochrome(preset_prefix)
    cm_pos = COLOR_MODE_DANBOORU_POSITIVE[eff_color_mode]

    hooks_out: list[dict[str, Any]] = []
    for (rx, rw), c in zip(spans, ordered):
        if not c.lora_name:
            continue
        sv = panel.character_states.get(c.id, "")
        c_desc = character_descriptor_for_role(c, panel.role, eff_style, state_variant=sv, for_diffusion=True)
        h_prompt = sanitize_for_visual_safety(
            _dedupe_tags(
                ", ".join(
                    p
                    for p in (preset_prefix, c.gender_tag, "solo", c.lora_trigger, c.anime_anchor, c_desc, cm_pos)
                    if p
                )
            )
        )
        hooks_out.append(
            {
                "character_id": c.id,
                "character_name": c.name,
                "x": rx,
                "y": 0.0,
                "width": rw,
                "height": 1.0,
                "prompt": h_prompt,
                "lora_name": c.lora_name,
                "lora_strength": float(c.lora_strength),
                "lora_trigger": c.lora_trigger,
            }
        )
    return hooks_out or None


def compile_character_sheet_prompt(
    char: CharacterBible,
    style: StyleSpec,
    *,
    is_redraw: bool = False,
    state_variant: str = "",
    redraw_mode: RedrawMode | None = None,
) -> tuple[str, str, str]:
    """Build a crisp multi-view character reference sheet prompt locked to the project's StyleSpec.

    When `state_variant` is provided, cleanly strips base `char.slots.upper` and `char.slots.lower`
    (plus any weapons/clothing in `signature_anchor`) and retains ONLY facial/hair identity (`head`)
    plus the new `state_variants[state_variant]` description so default outfits/weapons never bleed!
    """
    target_is_3d = is_3d_style(style, redraw_mode)
    if state_variant and state_variant in char.state_variants:
        sv_desc = char.state_variants[state_variant]
        is_override = _is_costume_or_world_override(state_variant, sv_desc)
        sv_parts: list[str] = []
        if char.slots.head:
            sv_parts.append(char.slots.head)
        if is_override:
            clean_anchor = _strip_weapons_and_clothing_from_anchor(char.slots.signature_anchor)
            if clean_anchor and clean_anchor.lower() not in char.slots.head.lower():
                sv_parts.append(clean_anchor)
            sv_parts.append(
                f"COMPLETE NEW STATE/COSTUME (do NOT inherit any weapons, swords, armor, or clothing from the base outfit): "
                f"{sv_desc}"
            )
        else:
            # Non-costume local variation (e.g., battle damage, partial transformation, accessory):
            # KEEP base upper/lower attire so characters NEVER lose their clothes!
            if char.slots.signature_anchor and char.slots.signature_anchor.lower() not in char.slots.head.lower():
                sv_parts.append(char.slots.signature_anchor)
            if char.slots.upper:
                sv_parts.append(char.slots.upper)
            if char.slots.lower:
                sv_parts.append(char.slots.lower)
            sv_parts.append(f"ACTIVE STATE VARIATION (keep base outfit intact except where explicitly modified): {sv_desc}")
        desc = clean_prompt_placeholders_and_ids(", ".join(p.strip().strip(",") for p in sv_parts if p and p.strip()))
        if style.color_mode == ColorMode.MONOCHROME:
            desc = sanitize_for_monochrome(desc)
    else:
        desc = character_descriptor_for_role(char, PanelRole.FULL, style, state_variant="")
    style_note = f"{style.art_style}. {style.line_style}. Palette: {style.color_palette}."
    if style.style_prompt_natural:
        sn_tpl = (
            sanitize_for_monochrome(style.style_prompt_natural)
            if style.color_mode == ColorMode.MONOCHROME
            else style.style_prompt_natural
        )
        style_note = f"{style_note} {sn_tpl}."
    if style.color_mode == ColorMode.MONOCHROME:
        style_note += (
            " Strictly pure black ink, white paper, and neutral grayscale halftone screentones only; "
            "zero color, zero sepia or yellow tint, no airbrush gradients, no gaussian blur."
        )
    redraw_clause = ""
    if is_redraw:
        if redraw_mode == RedrawMode.REMASTER:
            redraw_clause = (
                "Elevate the rough sketch/webcomic character in the attached source crop into an elite commercial manga "
                "standard 3-view character sheet — keep their recognizable iconic traits, hair/silhouette, and persona, "
                "but completely upgrade anatomy, proportions, facial structure, and costume tailoring (never copy crude sketch lines). "
            )
        elif redraw_mode == RedrawMode.COLORIZE:
            redraw_clause = (
                "Re-interpret the B&W manga character from the attached source crop into a full-color locked-palette 3-view "
                "character sheet — keep exact face, hair, and outfit design while locking consistent vibrant hair, eye, skin, and garment hues. "
            )
        elif redraw_mode == RedrawMode.TWO_D_TO_3D or target_is_3d:
            redraw_clause = (
                "Reconstruct the 2D character from the attached source crop as a sculpted volumetric 3D CGI character turnaround model "
                "with realistic PBR materials, subsurface skin scattering, volumetric hair geometry, and zero 2D ink outlines. "
            )
        elif redraw_mode == RedrawMode.THREE_D_TO_2D:
            redraw_clause = (
                "Completely translate the 3D/photo character from the attached source crop into an authentic hand-inked 2D manga "
                "3-view character sheet — discard all 3D CGI/PBR plastic sheen and skin pores, keeping recognizable hairstyle, face, and outfit in crisp 2D manga linework. "
            )
        else:
            redraw_clause = (
                "Re-interpret the character from the attached source manga crop(s) into the target style while keeping their recognizable identity and silhouette. "
            )
    is_rear_view = bool(
        state_variant
        and state_variant in char.state_variants
        and any(k in char.state_variants[state_variant].lower() for k in ("rear back view", "back view", "rear view", "back hatch", "rear service hatch"))
    )
    safe_age = sanitize_for_visual_safety(char.age_appearance or "character")
    views_clause = (
        f"Show {char.name} ({safe_age}) strictly from REAR / BACK views side by side: "
        f"left = full-body rear back standing view; center = detailed upper-back rear view; right = rear 3/4 back view. "
        if is_rear_view
        else f"Show {char.name} ({safe_age}) in 3 consistent views side by side: "
        f"left = front full-body standing neutral view; center = 3/4 upper-body view; right = side profile head & shoulders. "
    )
    sheet_lead = (
        "Professional 3D CGI character turnaround model sheet on a clean neutral studio backdrop with soft 3-point volumetric lighting."
        if target_is_3d
        else "Professional manga character design reference sheet (model sheet) on a clean plain white studio background."
    )
    desc = sanitize_for_visual_safety(desc)
    pal_clause = ""
    if style.color_mode != ColorMode.MONOCHROME:
        sheet_pal = resolve_character_palette(char, state_variant)
        if sheet_pal:
            pal_clause = f"CANONICAL COLOR LOCK (MUST NOT DRIFT): {sheet_pal}. "
    natural = sanitize_for_visual_safety(
        f"{sheet_lead} "
        f"{style_note} {redraw_clause}"
        f"{views_clause}"
        f"Exact anchored character features across all 3 views: {desc}. "
        f"{pal_clause}"
        f"Clean crisp editorial model sheet, consistent proportions and exact clothing/hair details across every angle. "
        f"Leave the background completely free of text, labels, color swatches, speech bubbles, or watermarks."
    )
    dan_desc_parts: list[str] = []
    if state_variant and state_variant in char.state_variants:
        sv_desc = char.state_variants[state_variant]
        is_override = _is_costume_or_world_override(state_variant, sv_desc)
        if char.slots.head:
            dan_desc_parts.append(char.slots.head)
        if is_override:
            clean_anchor = _strip_weapons_and_clothing_from_anchor(char.slots.signature_anchor)
            if clean_anchor and clean_anchor.lower() not in char.slots.head.lower():
                dan_desc_parts.append(clean_anchor)
            dan_desc_parts.append(sv_desc)
        else:
            if char.slots.signature_anchor and char.slots.signature_anchor.lower() not in char.slots.head.lower():
                dan_desc_parts.append(char.slots.signature_anchor)
            if char.slots.upper:
                dan_desc_parts.append(char.slots.upper)
            if char.slots.lower:
                dan_desc_parts.append(char.slots.lower)
            dan_desc_parts.append(sv_desc)
        dan_desc = clean_prompt_placeholders_and_ids(", ".join(p.strip().strip(",") for p in dan_desc_parts if p and p.strip()))
        if style.color_mode == ColorMode.MONOCHROME:
            dan_desc = sanitize_for_monochrome(dan_desc)
        dan_desc = sanitize_for_visual_safety(dan_desc)
    else:
        dan_desc = sanitize_for_visual_safety(
            character_descriptor_for_role(char, PanelRole.FULL, style, state_variant="", for_diffusion=True)
        )
    sheet_prefix = (
        STYLE_PRESET_DANBOORU_PREFIX.get(style.preset)
        or (STYLE_PRESET_DANBOORU_PREFIX["cinematic_3d_comic"] if target_is_3d else "masterpiece, best quality, newest, highres")
    )
    if style.color_mode == ColorMode.MONOCHROME:
        sheet_prefix = sanitize_for_monochrome(sheet_prefix)
    sheet_view_tags = (
        "character sheet, rear view, back view, multiple views, three views, white background, simple background"
        if is_rear_view
        else "character sheet, three views, upper body, front view portrait, three-quarter view, side profile, detailed face, same character, consistent design, white background, simple background"
    )
    # Only inject lora_trigger into state_variant sheets (never into the base training sheet itself!)
    sheet_trigger = char.lora_trigger if state_variant else ""
    danbooru = _dedupe_tags(
        ", ".join(
            p
            for p in [
                sheet_prefix,
                *style.artist_tags,
                char.gender_tag,
                sheet_view_tags,
                sheet_trigger,
                char.anime_anchor,
                dan_desc,
                "3d, cgi, volumetric lighting, pbr materials" if target_is_3d else COLOR_MODE_DANBOORU_POSITIVE[style.color_mode],
                (
                    sanitize_for_monochrome(style.style_tags_danbooru)
                    if style.color_mode == ColorMode.MONOCHROME
                    else style.style_tags_danbooru
                )
                if style.style_tags_danbooru
                else "",
                "no text, no labels, no watermark",
            ]
            if p
        )
    )
    sheet_art_neg = (
        re.sub(r",?\s*western cartoon\b", "", COMMON_ARTIFACT_NEGATIVES, flags=re.I)
        if not getattr(style, "is_anime_like", True)
        else COMMON_ARTIFACT_NEGATIVES
    )
    neg_raw = f"{COLOR_MODE_DANBOORU_NEGATIVE[style.color_mode]}, {sheet_art_neg}, inconsistent outfit, different face, busy background"
    if style.style_negative_prompt:
        neg_raw = f"{neg_raw}, {style.style_negative_prompt}"
    if not is_rear_view:
        neg_raw = f"{neg_raw}, back view, from behind"
    if target_is_3d:
        neg_raw = f"{_strip_3d_negatives(neg_raw)}, {THREE_D_TARGET_NEGATIVES}"
    elif redraw_mode == RedrawMode.THREE_D_TO_2D:
        neg_raw = f"{neg_raw}, 3d, cgi, blender, unreal engine, plastic skin, pbr shading"
    neg = _dedupe_tags(neg_raw)
    return natural, danbooru, neg


# ---------------- MOSS-Image Native JSON/BBox & CharRef Prompt Compiler ----------------

def compile_location_sheet_prompt(
    loc: LocationBible,
    style: StyleSpec,
    view: str = "wide",
    *,
    is_redraw: bool = False,
    redraw_mode: RedrawMode | None = None,
) -> tuple[str, str, str]:
    """Build a clean human-free location/environment reference sheet prompt."""
    target_is_3d = is_3d_style(style, redraw_mode)
    desc = f"{loc.name} ({loc.time_of_day}): {loc.architecture_and_props}. Lighting: {loc.lighting}."
    if style.color_mode == ColorMode.MONOCHROME:
        if loc.monochrome_translation:
            desc = f"{desc} Tonal rendering: {loc.monochrome_translation}."
        desc = sanitize_for_monochrome(desc)
    view_clause = (
        "Wide establishing 16:9 environmental background art showing main landmarks and spatial layout"
        if view == "wide"
        else f"{view} camera angle of the exact same environment, preserving landmarks, architecture, and lighting"
    )
    mono_clause = (
        " Strictly pure black ink, crisp white paper, and traditional halftone screentone ONLY; "
        "zero color, no photographic bokeh, no gaussian blur, no soft digital airbrush gradients."
        if style.color_mode == ColorMode.MONOCHROME
        else ""
    )
    redraw_clause = ""
    if is_redraw:
        if target_is_3d:
            redraw_clause = " Reconstruct the attached 2D source environment into a rich volumetric 3D CGI rendered set with PBR materials, cinematic lighting, and zero 2D ink outlines."
        elif redraw_mode == RedrawMode.REMASTER:
            redraw_clause = " Elevate the rough environment in the attached source crop into richly detailed commercial manga architectural/environmental background art with solid 3D perspective."
        elif redraw_mode == RedrawMode.COLORIZE:
            redraw_clause = " Colorize the attached B&W source environment with a unified cinematic full-color palette and atmospheric lighting, stripping all screentone dots."
        elif redraw_mode == RedrawMode.THREE_D_TO_2D:
            redraw_clause = " Translate the attached 3D/photo environment into authentic hand-inked 2D manga background artwork with zero 3D/PBR rendering."
        else:
            redraw_clause = " Re-interpret the environment from the attached source crop strictly into the target art style while preserving landmarks."
    lead = (
        "Professional volumetric 3D CGI environment concept & lighting reference sheet."
        if target_is_3d
        else "Professional manga background art reference sheet."
    )
    loc_nat_tpl = ""
    if style.style_prompt_natural:
        loc_nat_tpl = (
            " "
            + (
                sanitize_for_monochrome(style.style_prompt_natural)
                if style.color_mode == ColorMode.MONOCHROME
                else style.style_prompt_natural
            )
            + "."
        )
    loc_medium_tail = (
        "Match the same 2D comic illustration medium and brushwork as the character reference sheets, with grounded shadow values and restrained architectural clutter."
        if not getattr(style, "is_anime_like", True)
        else (
            "Match the same 2D manga/anime drawing dimension as the character reference sheets, with crisp uniform 2D G-pen ink lineart, "
            "clean flat-to-soft anime cel shading planes, grounded shadow values, and restrained architectural clutter."
        )
    )
    natural = (
        f"{lead} {style.art_style}. {style.line_style}. "
        f"Palette: {style.color_palette}.{loc_nat_tpl}{mono_clause}{redraw_clause} {view_clause}. {desc} "
        f"FULL-BLEED edge-to-edge artwork with ZERO white margin and ZERO black outer border. "
        f"Strictly NO humans, NO characters, NO text, NO speech bubbles, NO panel frames. "
        f"{loc_medium_tail}"
    )
    loc_prefix = (
        STYLE_PRESET_DANBOORU_PREFIX.get(style.preset)
        or (STYLE_PRESET_DANBOORU_PREFIX["cinematic_3d_comic"] if target_is_3d else "masterpiece, best quality, newest, highres")
    )
    if style.color_mode == ColorMode.MONOCHROME:
        loc_prefix = sanitize_for_monochrome(loc_prefix)
    danbooru = _dedupe_tags(
        ", ".join(
            p
            for p in [
                loc_prefix,
                *style.artist_tags,
                "no humans, scenery, wide shot, detailed background, architecture",
                sanitize_for_monochrome(loc.danbooru_tags or desc)
                if style.color_mode == ColorMode.MONOCHROME
                else (loc.danbooru_tags or desc),
                "3d, cgi, volumetric lighting, pbr materials" if target_is_3d else COLOR_MODE_DANBOORU_POSITIVE[style.color_mode],
                (
                    sanitize_for_monochrome(style.style_tags_danbooru)
                    if style.color_mode == ColorMode.MONOCHROME
                    else style.style_tags_danbooru
                )
                if style.style_tags_danbooru
                else "",
                "clean full-bleed artwork, no text, no speech bubbles",
            ]
            if p
        )
    )
    loc_art_neg = (
        re.sub(r",?\s*western cartoon\b", "", COMMON_ARTIFACT_NEGATIVES, flags=re.I)
        if not getattr(style, "is_anime_like", True)
        else COMMON_ARTIFACT_NEGATIVES
    )
    neg_raw = f"{COLOR_MODE_DANBOORU_NEGATIVE[style.color_mode]}, {loc_art_neg}, 1girl, 1boy, people, crowd"
    if target_is_3d:
        neg_raw = f"{_strip_3d_negatives(neg_raw)}, {THREE_D_TARGET_NEGATIVES}"
    elif redraw_mode == RedrawMode.THREE_D_TO_2D:
        neg_raw = f"{neg_raw}, 3d, cgi, blender, unreal engine, photorealistic, pbr shading"
    elif not getattr(style, "is_anime_like", True):
        neg_raw = f"{neg_raw}, photorealistic, architectural photo, 3d render, CGI, PBR, realistic camera lens, overexposed whiteout"
    else:
        neg_raw = (
            f"{neg_raw}, photorealistic, architectural photo, 3d render, CGI, PBR, realistic camera lens, "
            "airbrush painting, heavy airbrush gradients, painterly concept art, oil painting, overexposed whiteout"
        )
    if style.style_negative_prompt:
        neg_raw = f"{neg_raw}, {style.style_negative_prompt}"
    neg = _dedupe_tags(neg_raw)
    return natural, danbooru, neg


# ---------------- MOSS-Image Native JSON/BBox & CharRef Prompt Compiler ----------------

def _align16(v: int) -> int:
    return max(64, int(round(v / 16.0)) * 16)


def _norm_rect_to_moss_yxyx(
    x0_frac: float,
    y0_frac: float,
    x1_frac: float,
    y1_frac: float,
    width: int,
    height: int,
) -> list[int]:
    """Convert normalized [0..1] box to MOSS-Image `abs_centralized` `yxyx` `[ymin, xmin, ymax, xmax]`.

    MOSS-Image centers `(0, 0)` at the canvas center so coordinates span `[-H/2, +H/2]` and `[-W/2, +W/2]`.
    """
    half_w = width / 2.0
    half_h = height / 2.0
    ymin = int(round(max(0.0, min(1.0, y0_frac)) * height - half_h))
    xmin = int(round(max(0.0, min(1.0, x0_frac)) * width - half_w))
    ymax = int(round(max(0.0, min(1.0, y1_frac)) * height - half_h))
    xmax = int(round(max(0.0, min(1.0, x1_frac)) * width - half_w))
    if ymax <= ymin:
        ymax = min(int(round(half_h)), ymin + 16)
    if xmax <= xmin:
        xmax = min(int(round(half_w)), xmin + 16)
    return [ymin, xmin, ymax, xmax]


def compile_moss_json_layout(
    panel: PanelSpec,
    manifest: ProjectManifest,
    *,
    width: int | None = None,
    height: int | None = None,
    ref_anchors: list[str] | None = None,
) -> dict[str, Any] | None:
    """Compile a multi-character OR wide single-character PanelSpec into MOSS-Image's official JSON/BBox layout schema.

    Uses `summary.caption`, `items[{label, caption, bbox}]`, `bbox_format="yxyx"`,
    `bbox_coord_space="abs_centralized"` so MOSS-Image isolates multiple characters cleanly without attribute bleed,
    and anchors wide (`aspect >= 1.35`) solo panels into one continuous scene without multi-panel splitting or cloning.
    """
    w = _align16(int(width or panel.gen_size[0]))
    h = _align16(int(height or panel.gen_size[1]))
    regions_pack = compile_panel_regions(panel, manifest)
    has_multi_regions = bool(regions_pack and len(regions_pack.get("regions") or []) >= 2)
    # Tight multi-char close-ups/inserts and ultra-wide strips (`ar >= 2.10`) render far cleaner
    # as one unified continuous natural-language scene; partitioning them into side-by-side boxes
    # biases MOSS-Image toward drawing internal vertical comic split lines or 4-koma gutters!
    if has_multi_regions and (
        panel.role in (PanelRole.CLOSEUP, PanelRole.INSERT)
        or (w / max(1, h)) >= 2.10
    ):
        return None
    is_wide_solo = bool(
        not has_multi_regions
        and len(panel.character_ids) == 1
        and panel.role not in (PanelRole.SCENERY, PanelRole.COVER)
        and (w / max(1, h)) >= 0.90
    )
    if not has_multi_regions and not is_wide_solo:
        return None

    style = manifest.style
    page_obj = next((pg for pg in manifest.pages if pg.page == panel.page), None)
    eff_cm = page_obj.color_mode_override if (page_obj and page_obj.color_mode_override) else style.color_mode
    eff_style = style.model_copy(update={"color_mode": eff_cm}) if eff_cm != style.color_mode else style
    loc = manifest.get_location(panel.location_id) if panel.location_id else None
    id_to_name: dict[str, str] = {c.id: c.name for c in manifest.characters}
    id_to_name.update({l.id: l.name for l in manifest.locations})

    action_txt = clean_prompt_placeholders_and_ids(panel.action_and_expression or panel.beat_summary, id_to_name)
    if eff_cm == ColorMode.MONOCHROME:
        action_txt = sanitize_for_monochrome(action_txt)

    summary_bits = [
        f"{style.art_style}. {style.line_style}.",
        f"Camera: {_framing_guidance_natural(panel.role)} ({panel.camera_angle}).",
    ]
    if style.style_prompt_natural:
        sn_moss = (
            sanitize_for_monochrome(style.style_prompt_natural)
            if eff_cm == ColorMode.MONOCHROME
            else style.style_prompt_natural
        )
        summary_bits.insert(1, f"{sn_moss}.")
    if style.extra_positive:
        ep_moss = (
            sanitize_for_monochrome(style.extra_positive)
            if eff_cm == ColorMode.MONOCHROME
            else style.extra_positive
        )
        summary_bits.insert(1, f"{ep_moss}.")
    if loc and panel.role != PanelRole.INSERT:
        loc_s = clean_prompt_placeholders_and_ids(
            f"{loc.name} ({loc.time_of_day}): {loc.architecture_and_props}. Lighting: {loc.lighting}.",
            id_to_name,
        )
        summary_bits.append(sanitize_for_monochrome(loc_s) if eff_cm == ColorMode.MONOCHROME else loc_s)
    if action_txt:
        summary_bits.append(f"Scene action: {action_txt}")
    if ref_anchors:
        summary_bits.insert(0, " ".join(ref_anchors))
    if eff_cm == ColorMode.MONOCHROME:
        summary_bits.append("Strictly pure monochrome black ink, white paper, and crisp halftone screentones, zero color.")
    summary_bits.append(
        "One single unified continuous borderless illustration filling 100% of the canvas edge-to-edge "
        "with all subjects sharing one unbroken background, zero panel borders, zero split lines, and zero printed text."
    )

    items: list[dict[str, Any]] = []
    item_chars: list[CharacterBible] = []
    if has_multi_regions:
        regions = regions_pack["regions"]  # type: ignore[index]
        # Place multi-character boxes contiguously in mid-stage with breathing outer margins and ZERO
        # vertical center gutter gap (eliminating MOSS diptych/vertical-divider priors while keeping
        # left-to-right monotonic ordering `x1_left <= x0_right`).
        n = len(regions)
        span_x0, span_x1 = (0.10, 0.90) if n == 2 else (0.06, 0.94)
        step = (span_x1 - span_x0) / float(n)
        for idx, reg in enumerate(regions):
            cid = str(reg.get("character_id", ""))
            ch = manifest.get_character(cid)
            if ch is None:
                continue
            sv = (panel.character_states or {}).get(cid, "")
            c_desc = character_descriptor_for_role(ch, panel.role, eff_style, state_variant=sv)
            x0 = span_x0 + idx * step
            x1 = min(span_x1, x0 + step)
            y0 = 0.12 if panel.role != PanelRole.FULL else 0.07
            y1 = 0.93
            items.append(
                {
                    "label": "character",
                    "caption": sanitize_for_visual_safety(f"{ch.name}: {c_desc}"),
                    "bbox": _norm_rect_to_moss_yxyx(x0, y0, x1, y1, w, h),
                }
            )
            item_chars.append(ch)
    else:
        cid = panel.character_ids[0]
        ch = manifest.get_character(cid)
        if ch is not None:
            sv = (panel.character_states or {}).get(cid, "")
            c_desc = character_descriptor_for_role(ch, panel.role, eff_style, state_variant=sv)
            items.append(
                {
                    "label": "character",
                    "caption": sanitize_for_visual_safety(f"{ch.name} (solo single character in frame): {c_desc}"),
                    "bbox": _norm_rect_to_moss_yxyx(0.16, 0.05, 0.84, 0.97, w, h),
                }
            )
            item_chars.append(ch)

    if not items:
        return None
    if panel.id in (manifest.metadata.get("studio_visual_tags") or {}):
        # The generic layout includes location names and default outfits. Keep only
        # the visual plan, explicit gender identity, and stable facial traits when crossing worlds.
        summary_bits = [visual_english(a) for a in ref_anchors or []]
        summary_bits.append(compile_panel_prompts(panel, manifest)[0])
        avatar_mode = is_avatar_scene(panel.action_and_expression)
        for idx, item in enumerate(items):
            char = item_chars[idx] if idx < len(item_chars) else (
                manifest.get_character(panel.character_ids[idx]) if idx < len(panel.character_ids) else None
            )
            gender_word = (
                "female"
                if (char and char.gender_tag == "1girl")
                else ("male" if (char and char.gender_tag == "1boy") else "character")
            )
            head = visual_english(char.slots.head) if char and char.slots else ""
            if avatar_mode:
                head = _strip_weapons_and_clothing_from_anchor(head)
            item["caption"] = f"Subject {idx + 1} ({gender_word}), {head}".rstrip(", ")
    return {
        "summary": {"caption": sanitize_for_visual_safety(" ".join(summary_bits))},
        "items": items,
        "bbox_format": "yxyx",
        "bbox_coord_space": "abs_centralized",
    }


def compile_moss_whole_page_json_layout(
    page: PageSpec,
    manifest: ProjectManifest,
    *,
    width: int | None = None,
    height: int | None = None,
    include_text_items: bool = False,
) -> dict[str, Any]:
    """Compile an entire multi-panel `PageSpec` into MOSS-Image native JSON/BBox layout for `whole_page` rendering."""
    style = manifest.style
    pw = max(1, int(style.page_width))
    ph = max(1, int(style.page_height))
    out_w = _align16(int(width or pw))
    out_h = _align16(int(height or ph))
    eff_cm = page.color_mode_override or style.color_mode
    eff_style = style.model_copy(update={"color_mode": eff_cm}) if eff_cm != style.color_mode else style
    id_to_name: dict[str, str] = {c.id: c.name for c in manifest.characters}
    id_to_name.update({l.id: l.name for l in manifest.locations})

    summary_caption = (
        f"Full-page multi-panel manga page ({len(page.panels)} panels, {style.reading_direction.value.upper()} reading order). "
        f"{style.art_style}. {style.line_style}. Palette: {style.color_palette}. "
        f"Clean white gutters and crisp black panel borders between panels; strictly NO baked-in speech bubbles or text unless explicitly specified."
    )
    items: list[dict[str, Any]] = []
    for p in page.panels:
        rx, ry, rw, rh = p.rect
        x0_f, y0_f = rx / pw, ry / ph
        x1_f, y1_f = (rx + rw) / pw, (ry + rh) / ph
        char_bits = []
        for cid in p.character_ids:
            ch = manifest.get_character(cid)
            if ch is not None:
                sv = (p.character_states or {}).get(cid, "")
                if is_avatar_scene(p.action_and_expression):
                    identity = _strip_weapons_and_clothing_from_anchor(ch.slots.head) if ch.slots else ""
                    char_bits.append(visual_english(identity))
                else:
                    char_bits.append(f"{ch.name} ({character_descriptor_for_role(ch, p.role, eff_style, state_variant=sv)})")
        act = clean_prompt_placeholders_and_ids(p.action_and_expression or p.beat_summary, id_to_name)
        if eff_cm == ColorMode.MONOCHROME:
            act = sanitize_for_monochrome(act)
        cap_parts = [f"Panel P{p.index_in_page} ({p.role.value}, {p.camera_angle}): {act}"]
        if char_bits:
            cap_parts.append("Characters: " + "; ".join(char_bits))
        items.append(
            {
                "label": "panel",
                "caption": sanitize_for_visual_safety(" ".join(cap_parts)),
                "bbox": _norm_rect_to_moss_yxyx(x0_f, y0_f, x1_f, y1_f, out_w, out_h),
            }
        )
        if include_text_items:
            for t in p.texts:
                if not t.text.strip():
                    continue
                tx = x0_f + float(t.pos[0]) * (rw / pw)
                ty = y0_f + float(t.pos[1]) * (rh / ph)
                bw_f = min(0.18, max(0.06, (rw / pw) * 0.28))
                bh_f = min(0.16, max(0.05, (rh / ph) * 0.26))
                items.append(
                    {
                        "label": "text",
                        "caption": f"{t.kind.value} text inside Panel P{p.index_in_page}",
                        "text": t.text,
                        "bbox": _norm_rect_to_moss_yxyx(
                            max(x0_f, tx - bw_f / 2),
                            max(y0_f, ty - bh_f / 2),
                            min(x1_f, tx + bw_f / 2),
                            min(y1_f, ty + bh_f / 2),
                            out_w,
                            out_h,
                        ),
                    }
                )
    return {
        "summary": {"caption": sanitize_for_visual_safety(summary_caption)},
        "items": items,
        "bbox_format": "yxyx",
        "bbox_coord_space": "abs_centralized",
    }


def build_moss_reference_prefix(ref_roles: list[tuple[str, str]], *, identity_only: bool = False) -> str:
    """Build MOSS-Image Edit / CharRef natural reference preamble (`Picture 1`, `Picture 2`, ...).

    `ref_roles` is a list of `(role, label)` tuples ordered identically to `image_0`, `image_1`, `image_2`.
    """
    if not ref_roles:
        return ""
    clauses: list[str] = []
    for idx, (role, label) in enumerate(ref_roles, start=1):
        lbl = (label or "subject").strip()
        if role == "source":
            clauses.append(
                f"Follow the core layout, camera framing, and subject silhouettes of Picture {idx} ({lbl}) while cleanly re-rendering in target style without legacy text or bubbles."
            )
        elif role == "character" and identity_only:
            clauses.append(
                f"Use Picture {idx} ({lbl}) for face and hairstyle only. Use the scene costume and weapons exclusively."
            )
        elif role == "character":
            clauses.append(
                f"Strictly preserve Picture {idx} ({lbl})'s exact facial features, hairstyle, bangs, clothing details, and visual identity; do NOT invent extra hairpins, hair ornaments, or unrelated accessories."
            )
        elif role == "style":
            clauses.append(f"Match the exact ink linework, shading, and art style of Picture {idx} ({lbl}).")
        else:
            clauses.append(f"Maintain visual continuity with Picture {idx} ({lbl}).")
    return " ".join(clauses)


def bind_moss_json_picture_refs(
    base_prompt: str,
    moss_refs: list[tuple[str, str, str]],
) -> str:
    """Bind `Picture 1..N` reference anchors into BOTH `summary.caption` and each matching JSON BBox character item.

    On multi-character panels (e.g. 2-3 characters with separate BBoxes), anchoring each `items[i].caption`
    directly to its exact `Picture N` prevents identity swap and attribute bleed across bounding boxes.
    """
    if not moss_refs:
        return base_prompt
    identity_only = is_avatar_scene(base_prompt)
    ref_prefix = build_moss_reference_prefix([(role, lbl) for _, role, lbl in moss_refs], identity_only=identity_only)
    if not ref_prefix:
        return base_prompt

    if base_prompt.lstrip().startswith("{"):
        try:
            parsed = json.loads(base_prompt)
            if isinstance(parsed, dict) and isinstance(parsed.get("summary"), dict):
                cur_cap = str(parsed["summary"].get("caption", "")).strip()
                if "Picture 1" not in cur_cap:
                    parsed["summary"]["caption"] = f"{ref_prefix} {cur_cap}".strip()

                # Match each character BBox item to its exact Picture N index by normalized character name
                char_pic_pairs: list[tuple[int, str, str]] = []
                for idx, (_up, role, lbl) in enumerate(moss_refs, start=1):
                    if role == "character":
                        raw_lbl = (lbl or "").strip()
                        base_name = re.sub(r"\s*\([^)]*\)\s*$", "", raw_lbl).strip()
                        if base_name:
                            char_pic_pairs.append((idx, base_name, raw_lbl))

                items = parsed.get("items")
                if isinstance(items, list) and char_pic_pairs:
                    traits = "face and hairstyle only" if identity_only else "face, hairstyle, and outfit"
                    used_pic_idxs: set[int] = set()
                    unmatched_items: list[dict[str, Any]] = []
                    for item in items:
                        if not isinstance(item, dict) or item.get("label") != "character":
                            continue
                        cap = str(item.get("caption", "")).strip()
                        if not cap or "Picture " in cap:
                            continue
                        cap_low = cap.lower()
                        matched_pair = None
                        for pic_idx, base_name, raw_lbl in char_pic_pairs:
                            bn_low = base_name.lower()
                            if cap_low.startswith(bn_low) or f"{bn_low}:" in cap_low or f"{bn_low}：" in cap_low:
                                matched_pair = (pic_idx, base_name, raw_lbl)
                                break
                        if matched_pair is not None:
                            pic_idx, _bn, raw_lbl = matched_pair
                            used_pic_idxs.add(pic_idx)
                            item["caption"] = (
                                f"Exact character from Picture {pic_idx} ({raw_lbl}), strictly matching Picture {pic_idx}'s {traits} — {cap}"
                            )
                        else:
                            unmatched_items.append(item)

                    # Positional fallback for Studio ASCII labels (`Subject 1 (female), ...`) where character names
                    # were intentionally kept out of the textless prompt: match in order to remaining char Pictures!
                    remaining_pairs = [p for p in char_pic_pairs if p[0] not in used_pic_idxs]
                    for item, (pic_idx, _bn, raw_lbl) in zip(unmatched_items, remaining_pairs):
                        cap = str(item.get("caption", "")).strip()
                        item["caption"] = (
                            f"Exact character from Picture {pic_idx} ({raw_lbl}), strictly matching Picture {pic_idx}'s {traits} — {cap}"
                        )
                return json.dumps(parsed, ensure_ascii=False)
        except Exception:
            pass

    if "Picture 1" in base_prompt:
        return base_prompt
    return f"{ref_prefix}\n\n{base_prompt}"


def compile_moss_panel_prompt(
    panel: PanelSpec,
    manifest: ProjectManifest,
    *,
    width: int | None = None,
    height: int | None = None,
    use_json_layout: bool = True,
    ref_roles: list[tuple[str, str]] | None = None,
) -> str:
    """Compile the optimal prompt string for MOSS-Image (Qwen3.5-9B 4K-context encoder).

    - Uses MOSS native structured JSON/BBox layout for multi-character panels when `use_json_layout=True`.
    - Otherwise emits rich natural-language prompt (keeping full Qwen3.5-9B semantic expressiveness rather
      than compressing to Danbooru tags), prepended with `Picture 1..N` CharRef/Control anchors when present.
    """
    ref_prefix = build_moss_reference_prefix(ref_roles or [], identity_only=is_avatar_scene(panel.action_and_expression))
    if use_json_layout:
        layout = compile_moss_json_layout(
            panel,
            manifest,
            width=width,
            height=height,
            ref_anchors=[ref_prefix] if ref_prefix else None,
        )
        if layout is not None:
            return json.dumps(layout, ensure_ascii=False)
    base_nat = (panel.prompt_natural or "").strip()
    if not base_nat:
        base_nat, _, _ = compile_panel_prompts(panel, manifest)
    role = getattr(panel.role, "value", str(panel.role)).lower()
    action_low = str(panel.action_and_expression or "").lower()
    group_scene = role in {"group", "crowd"} or any(token in action_low for token in ("crowd", "group of", "multiple identical"))
    if len(panel.character_ids) == 1 and not group_scene:
        solo_guard = "solo, single main character focus, render exactly one instance of the protagonist"
        if solo_guard not in base_nat.lower():
            base_nat = f"{solo_guard}. {base_nat}".strip()
    return f"{ref_prefix}\n\n{base_nat}".strip() if ref_prefix else base_nat
