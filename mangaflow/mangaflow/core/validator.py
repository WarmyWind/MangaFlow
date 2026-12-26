"""Static Pre-Flight Validator (inspired by moss-manga-studio/core/validate.mjs).

Catches geometry, reading-order, aspect-ratio, prompt-hygiene, monochrome color-leak,
and bubble-overflow bugs BEFORE spending any image-generation API credits or GPU time.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from ..director.prompt_compiler import resolve_character_palette
from ..postprocess.ink_normalize import detect_color_cast
from ..providers.base import NANO_BANANA_ASPECT_RATIOS
from .models import BubbleKind, ColorMode, PanelRole, ProjectManifest, ReadingDirection


_COLOR_FAMILY_MAP: dict[str, str] = {
    "red": "red", "reddish": "red", "crimson": "red", "scarlet": "red", "maroon": "red", "burgundy": "red", "vermilion": "red",
    "green": "green", "greenish": "green", "emerald": "green", "teal": "green", "cyan": "green", "turquoise": "green", "jade": "green", "olive": "green",
    "blue": "blue", "bluish": "blue", "navy": "blue", "indigo": "blue", "cobalt": "blue", "azure": "blue",
    "yellow": "yellow", "yellowish": "yellow", "gold": "yellow", "golden": "yellow", "amber": "yellow",
    "purple": "purple", "purplish": "purple", "violet": "purple", "lavender": "purple", "magenta": "purple",
    "pink": "pink", "pinkish": "pink", "rose": "pink",
    "orange": "orange",
    "white": "white", "ivory": "white", "cream": "white", "silver": "white",
    "black": "black", "obsidian": "black", "charcoal": "black",
    "brown": "brown", "khaki": "brown", "tan": "brown", "beige": "brown",
}
_GARMENT_COLOR_PAIR_RE = re.compile(
    r"\b(" + "|".join(sorted(_COLOR_FAMILY_MAP.keys(), key=len, reverse=True)) + r")\b"
    r"(?:[\s,-]+(?:and|with|trimmed|embroidered|silk|cotton|leather|wuxia|martial|modern|casual|formal|dark|light|bright|deep|pale|oversized|long|short|sleeveless|pleated|school|tactical|[a-z]+)){0,3}"
    r"[\s,-]+(robes?|dresses?|tunics?|outfits?|jackets?|coats?|hoodies?|tracksuits?|shirts?|suits?|armors?|armour|cloaks?|capes?|skirts?|gowns?|hanfu|uniforms?|vests?|sweaters?|blouses?|attire|garments?)\b",
    re.I,
)


def _extract_garment_color_families(text: str) -> set[str]:
    if not text:
        return set()
    fams: set[str] = set()
    for m in _GARMENT_COLOR_PAIR_RE.finditer(text):
        fam = _COLOR_FAMILY_MAP.get(m.group(1).lower())
        if fam:
            fams.add(fam)
    return fams


_CHROMATIC_WORD_RE = re.compile(
    r"\b(red|reddish|crimson|scarlet|blue|bluish|cyan|turquoise|teal|pink|pinkish|rose|"
    r"golden|gold|yellow|yellowed|yellowish|green|greenish|emerald|purple|purplish|violet|magenta|"
    r"orange|amber|copper|brown|brunette|auburn|blonde|beige|sepia)\b",
    re.I,
)
_NEGATED_COLOR_PHRASE_RE = re.compile(
    r"\b(?:no|zero|without|never|avoid|free\s+of)\s+"
    r"(?:(?:strict|any|or|and|color\w*|tint\w*|cast|sepia|yellow\w*|red\w*|blue\w*|green\w*|pink\w*|purple\w*|orange|golden|gold|warm|cool)\s*){1,5}",
    re.I,
)
_LOWER_CLOTHING_RE = re.compile(r"\b(sneakers|boots|shoes|sandals|jeans|trousers|skirt|stockings|socks)\b", re.I)
_CJK_CHAR_RE = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uf900-\ufaff]")
_HALFWIDTH_PUNCT_RE = re.compile(r"[?!;]|(?<!\d),(?!\d)|(?<![0-9a-zA-Z]):(?![0-9/])")
_SINGLE_ELLIPSIS_RE = re.compile(r"(?<!…)…(?!…)|\.{3,}|。{3,}")
_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
_PLAIN_CJK_ACTION_VERBS: frozenset[str] = frozenset({
    "伸", "举", "抬", "挥", "甩", "抽", "拔", "闪", "掠",
    "走", "迈", "跨", "踩", "跑", "冲", "奔",
    "打", "砸", "撞", "拍", "敲", "推", "拉", "拽", "扯", "拖",
    "抓", "握", "捏", "攥", "踢", "踹", "拿", "放", "扔", "丢",
    "坐", "站", "转", "落", "飞", "跳", "摸", "碰", "抱", "看", "听", "开", "关",
})
_SFX_PUNCT_STRIP_RE = re.compile(r"[~～\s—\-…\.！!？?]+")
_AR_MAP: dict[str, float] = dict(NANO_BANANA_ASPECT_RATIOS)


def _aspect_ratio_value(label: str) -> float | None:
    if not label:
        return None
    if label in _AR_MAP:
        return _AR_MAP[label]
    if ":" in label:
        parts = label.split(":", 1)
        try:
            a, b = float(parts[0]), float(parts[1])
            if a > 0 and b > 0:
                return a / b
        except ValueError:
            return None
    return None


def _cover_crop_loss(src_ratio: float, dst_ratio: float) -> float:
    if src_ratio <= 0 or dst_ratio <= 0:
        return 0.0
    return max(0.0, 1.0 - min(src_ratio / dst_ratio, dst_ratio / src_ratio))


def _find_chromatic_leaks(text: str) -> list[str]:
    if not text:
        return []
    cleaned = _NEGATED_COLOR_PHRASE_RE.sub(" ", text)
    return sorted({m.group(1).lower() for m in _CHROMATIC_WORD_RE.finditer(cleaned)})


@dataclass
class ValidationIssue:
    severity: str  # "error" (blocks generation) | "warning" (advisory)
    scope: str     # e.g. "p1_2", "page_1", "manifest"
    code: str
    message: str


@dataclass
class ValidationReport:
    ok: bool
    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "errors": [vars(e) for e in self.errors],
            "warnings": [vars(w) for w in self.warnings],
        }


def _poly_area(poly: list[tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        acc += x1 * y2 - x2 * y1
    return abs(acc) * 0.5


def validate_manifest(manifest: ProjectManifest) -> ValidationReport:
    """Run exhaustive static pre-flight checks on geometry, prompts, reading order, and lettering."""
    errors: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []
    style = manifest.style
    W, H, M = style.page_width, style.page_height, style.margin

    if not manifest.pages:
        errors.append(ValidationIssue("error", "manifest", "NO_PAGES", "ProjectManifest contains zero pages."))
        return ValidationReport(ok=False, errors=errors, warnings=warnings)

    if style.tier_gutter <= style.col_gutter:
        warnings.append(
            ValidationIssue(
                "warning",
                "style",
                "GUTTER_HIERARCHY",
                f"tier_gutter ({style.tier_gutter}) <= col_gutter ({style.col_gutter}); Japanese manga reading flow requires tier_gutter > col_gutter.",
            )
        )

    valid_chars = {c.id for c in manifest.characters}
    valid_locs = {l.id for l in manifest.locations}
    prev_template: str | None = None

    # Monochrome character state_variants color-word scan + reference sheet RGB color-cast detection
    if style.color_mode == ColorMode.MONOCHROME:
        for ch in manifest.characters:
            for sv_name, sv_desc in (ch.state_variants or {}).items():
                leaks = _find_chromatic_leaks(sv_desc)
                if leaks:
                    warnings.append(
                        ValidationIssue(
                            "warning",
                            f"char:{ch.id}.{sv_name}",
                            "MONOCHROME_STATE_VARIANT_COLOR_LEAK",
                            f"Monochrome character state_variant '{sv_name}' contains chromatic word(s) {leaks}: '{sv_desc[:80]}'.",
                        )
                    )
            ref_checks: list[tuple[str, str | None]] = [(f"ref:{ch.id}", ch.reference_sheet_path)]
            for sv_name, spath in (ch.state_reference_paths or {}).items():
                ref_checks.append((f"ref:{ch.id}.{sv_name}", spath))
            for rscope, rpath in ref_checks:
                if rpath and Path(rpath).is_file():
                    cast = detect_color_cast(rpath)
                    if cast["has_color_cast"]:
                        errors.append(
                            ValidationIssue(
                                "error",
                                rscope,
                                "MONOCHROME_REF_COLOR_CAST",
                                (
                                    f"Monochrome reference image '{Path(rpath).name}' has RGB color cast "
                                    f"(colored_ratio={cast['colored_pixel_ratio']*100:.2f}%, p99_chroma={cast['p99_chroma']})."
                                ),
                            )
                        )
        for loc in manifest.locations:
            for view_name, lpath in (loc.reference_sheet_paths or {}).items():
                if lpath and Path(lpath).is_file():
                    cast = detect_color_cast(lpath)
                    if cast["has_color_cast"]:
                        errors.append(
                            ValidationIssue(
                                "error",
                                f"ref:{loc.id}.{view_name}",
                                "MONOCHROME_REF_COLOR_CAST",
                                (
                                    f"Monochrome location reference '{Path(lpath).name}' has RGB color cast "
                                    f"(colored_ratio={cast['colored_pixel_ratio']*100:.2f}%, p99_chroma={cast['p99_chroma']})."
                                ),
                            )
                        )

    for page in sorted(manifest.pages, key=lambda p: p.page):
        pscope = f"page_{page.page}"
        if not page.panels:
            errors.append(ValidationIssue("error", pscope, "EMPTY_PAGE", f"Page {page.page} has no panels."))
            continue

        if prev_template and page.template_id and page.template_id == prev_template and page.template_id != "detected_redraw":
            warnings.append(
                ValidationIssue(
                    "warning",
                    pscope,
                    "REPEATED_TEMPLATE",
                    f"Page {page.page} reuses template '{page.template_id}' consecutively with Page {page.page - 1}.",
                )
            )
        prev_template = page.template_id

        # Page coverage check (catches accidental 25-33% blank voids!)
        usable_area = max(1.0, float((W - 2 * M) * (H - 2 * M)))
        covered = 0.0
        max_y = 0.0

        # Same-tier reading order verification
        sorted_by_index = sorted(page.panels, key=lambda x: x.index_in_page)
        for i in range(len(sorted_by_index) - 1):
            a, b = sorted_by_index[i], sorted_by_index[i + 1]
            ay_c = a.rect[1] + a.rect[3] / 2.0
            by_c = b.rect[1] + b.rect[3] / 2.0
            # Same horizontal tier if vertical centers are close
            if abs(ay_c - by_c) < min(a.rect[3], b.rect[3]) * 0.35:
                if style.reading_direction == ReadingDirection.RTL and a.rect[0] < b.rect[0]:
                    errors.append(
                        ValidationIssue(
                            "error",
                            pscope,
                            "RTL_ORDER_INVERTED",
                            f"Panels {a.id} (x={a.rect[0]}) and {b.id} (x={b.rect[0]}) violate RTL right-to-left reading order.",
                        )
                    )
                elif style.reading_direction == ReadingDirection.LTR and a.rect[0] > b.rect[0]:
                    errors.append(
                        ValidationIssue(
                            "error",
                            pscope,
                            "LTR_ORDER_INVERTED",
                            f"Panels {a.id} (x={a.rect[0]}) and {b.id} (x={b.rect[0]}) violate LTR left-to-right reading order.",
                        )
                    )

        for panel in sorted_by_index:
            rx, ry, rw, rh = panel.rect
            if rw <= 0 or rh <= 0:
                errors.append(ValidationIssue("error", panel.id, "INVALID_RECT", f"Non-positive rect {panel.rect}."))
                continue

            poly = panel.polygon or [(rx, ry), (rx + rw, ry), (rx + rw, ry + rh), (rx, ry + rh)]
            covered += _poly_area(poly)
            max_y = max(max_y, max(pt[1] for pt in poly))

            # Out-of-bounds polygon check
            for px, py in poly:
                if px < -2 or py < -2 or px > W + 2 or py > H + 2:
                    errors.append(
                        ValidationIssue(
                            "error",
                            panel.id,
                            "POLYGON_OUT_OF_BOUNDS",
                            f"Vertex ({px:.1f}, {py:.1f}) exceeds page bounds {W}x{H}.",
                        )
                    )
                    break

            # Aspect ratio distortion check between panel box and generation size
            gw, gh = panel.gen_size
            dst_r = rw / rh
            is_passthrough_redraw = page.template_id == "detected_redraw" and bool(panel.redraw_source_path)
            if gw > 0 and gh > 0:
                log_diff = abs(math.log(dst_r / (gw / gh)))
                if log_diff > 0.45:
                    errors_or_warns = warnings if is_passthrough_redraw else errors
                    errors_or_warns.append(
                        ValidationIssue(
                            "warning" if is_passthrough_redraw else "error",
                            panel.id,
                            "ASPECT_RATIO_MISMATCH",
                            f"Rect {rw}x{rh} vs gen_size {gw}x{gh} has severe distortion (logdiff={log_diff:.2f}).",
                        )
                    )
                elif log_diff > 0.28:
                    warnings.append(
                        ValidationIssue(
                            "warning",
                            panel.id,
                            "ASPECT_RATIO_DRIFT",
                            f"Rect {rw}x{rh} vs gen_size {gw}x{gh} differs noticeably (logdiff={log_diff:.2f}).",
                        )
                    )

            # Real / estimated cover-crop pixel loss check
            if panel.image_path and Path(panel.image_path).is_file():
                try:
                    with Image.open(panel.image_path) as im_hdr:
                        iw, ih = im_hdr.size
                    if iw > 0 and ih > 0:
                        loss = _cover_crop_loss(iw / ih, dst_r)
                        if loss > 0.45:
                            errors.append(
                                ValidationIssue(
                                    "error",
                                    panel.id,
                                    "ACTUAL_CROP_LOSS",
                                    f"Generated image {iw}x{ih} cover-cropped to {rw}x{rh} discards {loss*100:.1f}% of pixels (>45%).",
                                )
                            )
                        elif loss > 0.30:
                            warnings.append(
                                ValidationIssue(
                                    "warning",
                                    panel.id,
                                    "ACTUAL_CROP_LOSS",
                                    f"Generated image {iw}x{ih} cover-cropped to {rw}x{rh} discards {loss*100:.1f}% of pixels (>30%).",
                                )
                            )
                except Exception:
                    pass
            else:
                ar_val = _aspect_ratio_value(panel.aspect_ratio)
                if ar_val is not None:
                    est_loss = _cover_crop_loss(ar_val, dst_r)
                    if est_loss > 0.45:
                        target_list = warnings if is_passthrough_redraw else errors
                        target_list.append(
                            ValidationIssue(
                                "warning" if is_passthrough_redraw else "error",
                                panel.id,
                                "ESTIMATED_CROP_LOSS",
                                f"Panel rect {rw}x{rh} (ar={dst_r:.2f}) vs provider aspect_ratio {panel.aspect_ratio} will crop {est_loss*100:.1f}% (>45%).",
                            )
                        )
                    elif est_loss > 0.30:
                        warnings.append(
                            ValidationIssue(
                                "warning",
                                panel.id,
                                "ESTIMATED_CROP_LOSS",
                                f"Panel rect {rw}x{rh} (ar={dst_r:.2f}) vs provider aspect_ratio {panel.aspect_ratio} will crop {est_loss*100:.1f}% (>30%).",
                            )
                        )

            # Repanel source-to-slot aspect ratio distortion guard (prevents stuffing portrait stills into 21:9 strips!)
            if (
                panel.redraw_source_path
                and panel.redraw_layout_mode == "repanel"
                and Path(panel.redraw_source_path).is_file()
            ):
                try:
                    with Image.open(panel.redraw_source_path) as src_hdr:
                        sw, sh = src_hdr.size
                    if sw > 0 and sh > 0:
                        src_ar = sw / sh
                        ar_ratio = max(src_ar / dst_r, dst_r / src_ar)
                        if ar_ratio > 2.35:
                            errors.append(
                                ValidationIssue(
                                    "error",
                                    panel.id,
                                    "SOURCE_SLOT_AR_MISMATCH",
                                    f"Repanel source crop {sw}x{sh} (ar={src_ar:.2f}) vs slot {rw}x{rh} (ar={dst_r:.2f}) ratio={ar_ratio:.2f}x (>2.35x).",
                                )
                            )
                        elif ar_ratio > 1.80:
                            warnings.append(
                                ValidationIssue(
                                    "warning",
                                    panel.id,
                                    "SOURCE_SLOT_AR_MISMATCH",
                                    f"Repanel source crop {sw}x{sh} (ar={src_ar:.2f}) vs slot {rw}x{rh} (ar={dst_r:.2f}) ratio={ar_ratio:.2f}x (>1.80x).",
                                )
                            )
                except Exception:
                    pass

            # Character & location ID existence
            for cid in panel.character_ids:
                if cid not in valid_chars:
                    errors.append(ValidationIssue("error", panel.id, "UNKNOWN_CHARACTER", f"Unknown character_id '{cid}'."))
            if panel.location_id and panel.location_id not in valid_locs:
                errors.append(ValidationIssue("error", panel.id, "UNKNOWN_LOCATION", f"Unknown location_id '{panel.location_id}'."))

            # Prompt hygiene checks
            prompt_combined = f"{panel.prompt_natural} {panel.prompt_danbooru}".strip()
            if not prompt_combined:
                errors.append(ValidationIssue("error", panel.id, "EMPTY_PROMPT", "Panel has empty prompt."))
            else:
                # Close-up lower-body leakage check
                if panel.role == PanelRole.CLOSEUP and _LOWER_CLOTHING_RE.search(panel.prompt_danbooru):
                    warnings.append(
                        ValidationIssue(
                            "warning",
                            panel.id,
                            "CLOSEUP_CLOTHING_LEAK",
                            "Close-up Danbooru prompt mentions lower-body garments/footwear, risking unwanted framing pullback.",
                        )
                    )
                # Monochrome color-word leak check (respecting per-page color_mode_override, e.g. color cover)
                eff_cm = page.color_mode_override or style.color_mode
                if eff_cm == ColorMode.MONOCHROME:
                    dan_leaks = _find_chromatic_leaks(panel.prompt_danbooru)
                    if dan_leaks:
                        warnings.append(
                            ValidationIssue(
                                "warning",
                                panel.id,
                                "MONOCHROME_COLOR_LEAK",
                                f"Strict monochrome panel contains chromatic word(s) {dan_leaks} in Danbooru tags.",
                            )
                        )
                    nat_leaks = _find_chromatic_leaks(panel.prompt_natural)
                    if nat_leaks:
                        warnings.append(
                            ValidationIssue(
                                "warning",
                                panel.id,
                                "MONOCHROME_NATURAL_COLOR_LEAK",
                                f"Strict monochrome panel contains chromatic word(s) {nat_leaks} in prompt_natural.",
                            )
                        )
                # Full-color canonical garment palette conflict check
                if eff_cm not in (ColorMode.MONOCHROME, ColorMode.COLOR_TO_SCREENTONE) and panel.character_ids and panel.action_and_expression:
                    panel_chars = [c for cid in panel.character_ids if (c := manifest.get_character(cid)) is not None]
                    all_allowed_garment_fams: set[str] = set()
                    char_pal_fams: list[tuple[str, str, set[str]]] = []
                    for c in panel_chars:
                        sv = (panel.character_states or {}).get(c.id, "")
                        pal = resolve_character_palette(c, sv)
                        fams = _extract_garment_color_families(pal)
                        if fams:
                            all_allowed_garment_fams |= fams
                            char_pal_fams.append((c.id, pal, fams))
                        # Also allow colors explicitly mentioned in the character's active state_variant or slots.upper
                        extra_src = (c.state_variants or {}).get(sv, "") if sv else f"{c.slots.upper} {c.slots.lower}"
                        all_allowed_garment_fams |= _extract_garment_color_families(extra_src)
                    if char_pal_fams:
                        action_fams = _extract_garment_color_families(panel.action_and_expression)
                        unexpected = sorted(action_fams - all_allowed_garment_fams)
                        if unexpected:
                            locked_summary = "; ".join(f"{cid}='{pal}'" for cid, pal, _ in char_pal_fams)
                            warnings.append(
                                ValidationIssue(
                                    "warning",
                                    panel.id,
                                    "FULL_COLOR_PALETTE_CONFLICT",
                                    f"Action description uses garment color family {unexpected} conflicting with locked palette(s) [{locked_summary}].",
                                )
                            )
                # Multi-person negative prompt contradiction
                if len(panel.character_ids) >= 2 and "multiple people" in panel.negative_prompt.lower():
                    errors.append(
                        ValidationIssue(
                            "error",
                            panel.id,
                            "NEG_MULTI_PERSON_CONFLICT",
                            "Multi-character panel has 'multiple people' in negative_prompt.",
                        )
                    )

            # Dialogue + narration bubble sanity check + intra-panel RTL/LTR reading order check
            ordered_text_boxes = sorted(
                [t for t in panel.texts if t.kind.value in ("speech", "shout", "thought", "whisper", "system_ui", "narration")],
                key=lambda x: x.reading_order,
            )
            dialogue_bubbles = [t for t in ordered_text_boxes if t.kind.value != "narration"]
            speech_count = len(dialogue_bubbles)
            if speech_count > 3:
                warnings.append(
                    ValidationIssue(
                        "warning",
                        panel.id,
                        "TOO_MANY_BUBBLES",
                        f"Panel has {speech_count} dialogue bubbles (pro manga recommends <= 2-3 per panel).",
                    )
                )
            for idx_b in range(len(ordered_text_boxes) - 1):
                ba, bb = ordered_text_boxes[idx_b], ordered_text_boxes[idx_b + 1]
                dx = bb.pos[0] - ba.pos[0]
                dy = bb.pos[1] - ba.pos[1]
                if style.reading_direction == ReadingDirection.RTL:
                    if dx > 0.18 and dy < 0.16:
                        errors.append(
                            ValidationIssue(
                                "error",
                                panel.id,
                                "BUBBLE_READING_ORDER_INVERTED",
                                f"RTL bubble order inverted: order {ba.reading_order} at x={ba.pos[0]:.2f},y={ba.pos[1]:.2f} precedes order {bb.reading_order} at x={bb.pos[0]:.2f},y={bb.pos[1]:.2f}.",
                            )
                        )
                    elif dx > 0.12 and dy < 0.16:
                        warnings.append(
                            ValidationIssue(
                                "warning",
                                panel.id,
                                "BUBBLE_READING_ORDER_INVERTED",
                                f"RTL bubble order mildly inverted: order {ba.reading_order} (x={ba.pos[0]:.2f}) precedes order {bb.reading_order} (x={bb.pos[0]:.2f}).",
                            )
                        )
                else:
                    if dx < -0.18 and dy < 0.16:
                        errors.append(
                            ValidationIssue(
                                "error",
                                panel.id,
                                "BUBBLE_READING_ORDER_INVERTED",
                                f"LTR bubble order inverted: order {ba.reading_order} at x={ba.pos[0]:.2f},y={ba.pos[1]:.2f} precedes order {bb.reading_order} at x={bb.pos[0]:.2f},y={bb.pos[1]:.2f}.",
                            )
                        )
                    elif dx < -0.12 and dy < 0.16:
                        warnings.append(
                            ValidationIssue(
                                "warning",
                                panel.id,
                                "BUBBLE_READING_ORDER_INVERTED",
                                f"LTR bubble order mildly inverted: order {ba.reading_order} (x={ba.pos[0]:.2f}) precedes order {bb.reading_order} (x={bb.pos[0]:.2f}).",
                            )
                        )

            # QA score & needs_fix status visibility check
            if panel.qa_score is not None and panel.qa_score < 7.5:
                warnings.append(
                    ValidationIssue(
                        "warning",
                        panel.id,
                        "LOW_QA_SCORE",
                        f"Panel {panel.id} has low QA score {panel.qa_score:.2f} (< 7.50); review or refine before release.",
                    )
                )
            if panel.status == "needs_fix":
                warnings.append(
                    ValidationIssue(
                        "warning",
                        panel.id,
                        "PANEL_NEEDS_FIX",
                        f"Panel {panel.id} is still marked 'needs_fix' and has not been repaired.",
                    )
                )
            is_zh = manifest.language.lower().startswith("zh")
            for t in panel.texts:
                if t.kind.value in ("speech", "shout", "thought") and len(t.text) > 48:
                    warnings.append(
                        ValidationIssue(
                            "warning",
                            panel.id,
                            "BUBBLE_TEXT_LONG",
                            f"Bubble text is {len(t.text)} chars ('{t.text[:16]}...'), consider splitting or trimming.",
                        )
                    )
                if not (0.0 <= t.pos[0] <= 1.0 and 0.0 <= t.pos[1] <= 1.0):
                    errors.append(
                        ValidationIssue("error", panel.id, "BUBBLE_POS_OUT_OF_RANGE", f"Bubble pos {t.pos} outside [0,1].")
                    )
                if is_zh and t.text:
                    has_cjk = bool(_CJK_CHAR_RE.search(t.text))
                    if has_cjk and _HALFWIDTH_PUNCT_RE.search(t.text):
                        warnings.append(
                            ValidationIssue(
                                "warning",
                                panel.id,
                                "CJK_HALFWIDTH_PUNCT",
                                f"Chinese overlay contains half-width punctuation: '{t.text[:28]}'.",
                            )
                        )
                    if has_cjk and _SINGLE_ELLIPSIS_RE.search(t.text):
                        warnings.append(
                            ValidationIssue(
                                "warning",
                                panel.id,
                                "CJK_SINGLE_ELLIPSIS",
                                f"Chinese overlay uses single/ASCII ellipsis instead of standard '……': '{t.text[:28]}'.",
                            )
                        )
                    if t.kind == BubbleKind.SFX and _ASCII_LETTER_RE.search(t.text) and not has_cjk:
                        warnings.append(
                            ValidationIssue(
                                "warning",
                                panel.id,
                                "CJK_ENGLISH_SFX",
                                f"Chinese manga SFX uses English letters instead of Chinese onomatopoeia: '{t.text}'.",
                            )
                        )
                    if t.kind == BubbleKind.SFX and has_cjk:
                        core_sfx = _SFX_PUNCT_STRIP_RE.sub("", t.text)
                        if core_sfx in _PLAIN_CJK_ACTION_VERBS or (
                            len(core_sfx) == 2 and core_sfx[0] == core_sfx[1] and core_sfx[0] in _PLAIN_CJK_ACTION_VERBS
                        ):
                            warnings.append(
                                ValidationIssue(
                                    "warning",
                                    panel.id,
                                    "CJK_VERB_SFX",
                                    f"Chinese manga SFX '{t.text}' uses literal action verb '{core_sfx}' instead of comic onomatopoeia.",
                                )
                            )

        if page.template_id != "detected_redraw":
            cov_ratio = covered / usable_area
            if cov_ratio < 0.78:
                errors.append(
                    ValidationIssue(
                        "error",
                        pscope,
                        "LOW_PAGE_COVERAGE",
                        f"Page {page.page} panels cover only {cov_ratio*100:.1f}% of usable area (blank void detected).",
                    )
                )
            if max_y < H - M - H * 0.12:
                errors.append(
                    ValidationIssue(
                        "error",
                        pscope,
                        "BOTTOM_VOID",
                        f"Page {page.page} ends at y={max_y:.0f} of {H-M}, leaving >12% empty bottom void.",
                    )
                )

    return ValidationReport(ok=len(errors) == 0, errors=errors, warnings=warnings)
