"""Professional 12-template Japanese Manga Polygon Layout Engine.

Design principles from professional editorial manga craft:
1. 100% page coverage — zero accidental bottom/side blank voids.
2. Strict reading-order geometry: canonical RTL (right-to-left, top-to-bottom), automatically mirrored for LTR.
3. Tier gutter (vertical gap between rows) is ALWAYS wider than column gutter (horizontal gap inside a row),
   creating unmistakable eye-flow guidance.
4. True Polygon panels: supports vertical hero columns, diagonal/slanted action cuts, full-bleed splashes,
   and asymmetric multi-beat layouts — eliminating monotonous stacked rectangles.
5. Every panel's generation size & aspect ratio is mathematically derived from its real bounding box.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from ..core.models import PanelRole, ReadingDirection, StyleSpec
from ..providers.base import pick_aspect_ratio, pick_sdxl_bucket


@dataclass
class TemplateSlot:
    """One panel slot in reading order (1-based) with polygon vertices and directorial metadata."""

    index_in_page: int
    polygon: list[tuple[float, float]]
    rect: tuple[int, int, int, int]
    bleed: bool
    suggested_role: PanelRole
    gen_size: tuple[int, int]
    aspect_ratio: str
    area_share_pct: int


@dataclass
class PageTemplateInfo:
    id: str
    name: str
    panel_count: int
    moods: tuple[str, ...]
    description: str
    builder: Callable[[int, int, int, int, int], list[tuple[list[tuple[float, float]], bool, PanelRole]]]


def _rect_poly(x: float, y: float, w: float, h: float) -> list[tuple[float, float]]:
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def _bbox(poly: list[tuple[float, float]]) -> tuple[int, int, int, int]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    x0, x1 = int(round(min(xs))), int(round(max(xs)))
    y0, y1 = int(round(min(ys))), int(round(max(ys)))
    return (x0, y0, max(1, x1 - x0), max(1, y1 - y0))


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


def _mirror_poly_x(poly: list[tuple[float, float]], page_w: int) -> list[tuple[float, float]]:
    """Mirror polygon horizontally for LTR layouts (keeping clockwise winding)."""
    mirrored = [(page_w - x, y) for (x, y) in poly]
    return list(reversed(mirrored))


# ---------------- 12 Professional Manga Layout Builders (canonical RTL reading order) ----------------

def _tpl_full_bleed(W: int, H: int, M: int, TG: int, CG: int):
    # 1-panel full-page bleed splash / cover
    return [(_rect_poly(0, 0, W, H), True, PanelRole.IMPACT)]


def _tpl_2_weighted_top(W: int, H: int, M: int, TG: int, CG: int):
    uw, uh = W - 2 * M, H - 2 * M
    h1 = int((uh - TG) * 0.60)
    h2 = uh - TG - h1
    return [
        (_rect_poly(M, M, uw, h1), False, PanelRole.ESTABLISHING),
        (_rect_poly(M, M + h1 + TG, uw, h2), False, PanelRole.CLOSEUP),
    ]


def _tpl_2_weighted_bot(W: int, H: int, M: int, TG: int, CG: int):
    uw, uh = W - 2 * M, H - 2 * M
    h1 = int((uh - TG) * 0.36)
    h2 = uh - TG - h1
    return [
        (_rect_poly(M, M, uw, h1), False, PanelRole.MEDIUM),
        (_rect_poly(M, M + h1 + TG, uw, h2), False, PanelRole.IMPACT),
    ]


def _tpl_3_top_wide_rtl(W: int, H: int, M: int, TG: int, CG: int):
    # Top establishing wide (42%), bottom split RTL: right (56%) first, left (44%) second
    uw, uh = W - 2 * M, H - 2 * M
    h1 = int((uh - TG) * 0.42)
    h2 = uh - TG - h1
    w_right = int((uw - CG) * 0.54)
    w_left = uw - CG - w_right
    y2 = M + h1 + TG
    return [
        (_rect_poly(M, M, uw, h1), False, PanelRole.ESTABLISHING),
        (_rect_poly(M + w_left + CG, y2, w_right, h2), False, PanelRole.MEDIUM),
        (_rect_poly(M, y2, w_left, h2), False, PanelRole.CLOSEUP),
    ]


def _tpl_3_bot_wide_rtl(W: int, H: int, M: int, TG: int, CG: int):
    # Top split RTL: right first (44%), left second (56%); bottom wide climax (56%)
    uw, uh = W - 2 * M, H - 2 * M
    h1 = int((uh - TG) * 0.44)
    h2 = uh - TG - h1
    w_right = int((uw - CG) * 0.45)
    w_left = uw - CG - w_right
    y2 = M + h1 + TG
    return [
        (_rect_poly(M + w_left + CG, M, w_right, h1), False, PanelRole.CLOSEUP),
        (_rect_poly(M, M, w_left, h1), False, PanelRole.MEDIUM),
        (_rect_poly(M, y2, uw, h2), False, PanelRole.IMPACT),
    ]


def _tpl_3_tall_right_vertical(W: int, H: int, M: int, TG: int, CG: int):
    # Classic Japanese vertical hero panel on RIGHT (full height, safe aspect >= 0.42) + 2 stacked panels on LEFT
    uw, uh = W - 2 * M, H - 2 * M
    w_right = int((uw - CG) * 0.63)
    w_left = uw - CG - w_right
    h_lt = int((uh - TG) * 0.49)
    h_lb = uh - TG - h_lt
    return [
        (_rect_poly(M + w_left + CG, M, w_right, uh), False, PanelRole.FULL),
        (_rect_poly(M, M, w_left, h_lt), False, PanelRole.MEDIUM),
        (_rect_poly(M, M + h_lt + TG, w_left, h_lb), False, PanelRole.CLOSEUP),
    ]


def _tpl_3_slanted_action(W: int, H: int, M: int, TG: int, CG: int):
    # Dynamic diagonal cut separating 3 dramatic tiers (authentic shonen/seinen action page!)
    uw, uh = W - 2 * M, H - 2 * M
    x0, x1 = float(M), float(M + uw)
    y_top = float(M)
    y_bot = float(M + uh)
    slope = int(uh * 0.045)
    y1_l = y_top + uh * 0.30 + slope
    y1_r = y_top + uh * 0.30 - slope
    y2_l = y_top + uh * 0.67 - slope
    y2_r = y_top + uh * 0.67 + slope
    p1 = [(x0, y_top), (x1, y_top), (x1, y1_r), (x0, y1_l)]
    p2 = [(x0, y1_l + TG), (x1, y1_r + TG), (x1, y2_r), (x0, y2_l)]
    p3 = [(x0, y2_l + TG), (x1, y2_r + TG), (x1, y_bot), (x0, y_bot)]
    return [
        (p1, False, PanelRole.ESTABLISHING),
        (p2, False, PanelRole.IMPACT),
        (p3, False, PanelRole.CLOSEUP),
    ]


def _tpl_4_hero_top_tall_right(W: int, H: int, M: int, TG: int, CG: int):
    # Top full-width establishing (30%) + bottom region: tall vertical RIGHT panel (46% w) + 2 stacked LEFT panels!
    uw, uh = W - 2 * M, H - 2 * M
    h_top = int((uh - TG) * 0.30)
    y_mid = M + h_top + TG
    h_rem = uh - TG - h_top
    w_right = int((uw - CG) * 0.46)
    w_left = uw - CG - w_right
    h_lt = int((h_rem - TG) * 0.50)
    h_lb = h_rem - TG - h_lt
    return [
        (_rect_poly(M, M, uw, h_top), False, PanelRole.ESTABLISHING),
        (_rect_poly(M + w_left + CG, y_mid, w_right, h_rem), False, PanelRole.FULL),
        (_rect_poly(M, y_mid, w_left, h_lt), False, PanelRole.MEDIUM),
        (_rect_poly(M, y_mid + h_lt + TG, w_left, h_lb), False, PanelRole.CLOSEUP),
    ]


def _tpl_4_dialogue_rhythm(W: int, H: int, M: int, TG: int, CG: int):
    # 3 tiers: top wide (30%), middle asymmetric RTL pair (35%), bottom wide hook (35%)
    uw, uh = W - 2 * M, H - 2 * M
    h1 = int((uh - 2 * TG) * 0.30)
    h2 = int((uh - 2 * TG) * 0.35)
    h3 = uh - 2 * TG - h1 - h2
    w_right = int((uw - CG) * 0.52)
    w_left = uw - CG - w_right
    y2 = M + h1 + TG
    y3 = y2 + h2 + TG
    return [
        (_rect_poly(M, M, uw, h1), False, PanelRole.ESTABLISHING),
        (_rect_poly(M + w_left + CG, y2, w_right, h2), False, PanelRole.MEDIUM),
        (_rect_poly(M, y2, w_left, h2), False, PanelRole.CLOSEUP),
        (_rect_poly(M, y3, uw, h3), False, PanelRole.IMPACT),
    ]


def _tpl_4_slanted_split_mid(W: int, H: int, M: int, TG: int, CG: int):
    # Top wide (30%), middle 2 panels divided by a dramatic DIAGONAL slash (36%), bottom wide bleed (34%)
    uw, uh = W - 2 * M, H - 2 * M
    h1 = int((uh - 2 * TG) * 0.30)
    h2 = int((uh - 2 * TG) * 0.36)
    h3 = uh - 2 * TG - h1 - h2
    y2 = float(M + h1 + TG)
    y2b = y2 + h2
    y3 = y2b + TG
    cx = float(M) + uw * 0.50
    tilt = uw * 0.065
    # Right slanted panel (read 1st in RTL)
    p_right = [(cx + tilt + CG / 2, y2), (float(M + uw), y2), (float(M + uw), y2b), (cx - tilt + CG / 2, y2b)]
    # Left slanted panel (read 2nd in RTL)
    p_left = [(float(M), y2), (cx + tilt - CG / 2, y2), (cx - tilt - CG / 2, y2b), (float(M), y2b)]
    return [
        (_rect_poly(M, M, uw, h1), False, PanelRole.MEDIUM),
        (p_right, False, PanelRole.IMPACT),
        (p_left, False, PanelRole.CLOSEUP),
        (_rect_poly(0, y3, W, H - y3), True, PanelRole.FULL),
    ]


def _tpl_4_vertical_beats(W: int, H: int, M: int, TG: int, CG: int):
    # 2 widescreen cinematic strips + bottom RTL rhythmic split (aspect-safe <= 2.40, zero extreme crop!)
    uw, uh = W - 2 * M, H - 2 * M
    avail = uh - 2 * TG
    h1 = int(avail * 0.30)
    h2 = int(avail * 0.31)
    h3 = avail - h1 - h2
    y2 = M + h1 + TG
    y3 = y2 + h2 + TG
    bw_r = int((uw - CG) * 0.42)
    bw_l = uw - CG - bw_r
    return [
        (_rect_poly(M, M, uw, h1), False, PanelRole.SCENERY),
        (_rect_poly(M, y2, uw, h2), False, PanelRole.MEDIUM),
        (_rect_poly(M + bw_l + CG, y3, bw_r, h3), False, PanelRole.INSERT),
        (_rect_poly(M, y3, bw_l, h3), False, PanelRole.CLOSEUP),
    ]


def _tpl_5_tall_right_and_split(W: int, H: int, M: int, TG: int, CG: int):
    # 5-panel alternative layout: top asymmetric split 2 (30%) + bottom tall right hero (70% height) & 2 stacked left panels!
    uw, uh = W - 2 * M, H - 2 * M
    h1 = int((uh - TG) * 0.30)
    h2 = uh - TG - h1
    y2 = M + h1 + TG
    tw_r = int((uw - CG) * 0.56)
    tw_l = uw - CG - tw_r
    mw_r = int((uw - CG) * 0.46)
    mw_l = uw - CG - mw_r
    mh_lt = int((h2 - TG) * 0.48)
    mh_lb = h2 - TG - mh_lt
    return [
        (_rect_poly(M + tw_l + CG, M, tw_r, h1), False, PanelRole.ESTABLISHING),
        (_rect_poly(M, M, tw_l, h1), False, PanelRole.MEDIUM),
        (_rect_poly(M + mw_l + CG, y2, mw_r, h2), False, PanelRole.FULL),
        (_rect_poly(M, y2, mw_l, mh_lt), False, PanelRole.INSERT),
        (_rect_poly(M, y2 + mh_lt + TG, mw_l, mh_lb), False, PanelRole.CLOSEUP),
    ]


def _tpl_5_dramatic_escalation(W: int, H: int, M: int, TG: int, CG: int):
    # 5-panel professional pacing: top wide (29.5%), middle RTL 2 (31.5%), bottom RTL 2 with wider left climax (39%)
    uw, uh = W - 2 * M, H - 2 * M
    h1 = int((uh - 2 * TG) * 0.295)
    h2 = int((uh - 2 * TG) * 0.315)
    h3 = uh - 2 * TG - h1 - h2
    y2 = M + h1 + TG
    y3 = y2 + h2 + TG
    mw_r = int((uw - CG) * 0.42)
    mw_l = uw - CG - mw_r
    bw_r = int((uw - CG) * 0.38)
    bw_l = uw - CG - bw_r
    return [
        (_rect_poly(M, M, uw, h1), False, PanelRole.ESTABLISHING),
        (_rect_poly(M + mw_l + CG, y2, mw_r, h2), False, PanelRole.MEDIUM),
        (_rect_poly(M, y2, mw_l, h2), False, PanelRole.INSERT),
        (_rect_poly(M + bw_l + CG, y3, bw_r, h3), False, PanelRole.CLOSEUP),
        (_rect_poly(M, y3, bw_l, h3), False, PanelRole.IMPACT),
    ]


def _tpl_3_balanced_portrait(W: int, H: int, M: int, TG: int, CG: int):
    # Portrait-friendly 3-panel layout: top asymmetric portrait pair (48% h) + bottom balanced hero panel (52% h)
    # All slot ARs strictly inside [0.65, 1.35] so 4:5 / 3:4 portrait source frames never suffer 21:9 crop tearing!
    uw, uh = W - 2 * M, H - 2 * M
    h1 = int((uh - TG) * 0.48)
    h2 = uh - TG - h1
    w_right = int((uw - CG) * 0.55)
    w_left = uw - CG - w_right
    y2 = M + h1 + TG
    return [
        (_rect_poly(M + w_left + CG, M, w_right, h1), False, PanelRole.MEDIUM),
        (_rect_poly(M, M, w_left, h1), False, PanelRole.CLOSEUP),
        (_rect_poly(M, y2, uw, h2), False, PanelRole.FULL),
    ]


def _tpl_4_balanced_portrait_grid(W: int, H: int, M: int, TG: int, CG: int):
    # Portrait-friendly 4-panel staggered asymmetric layout: 2 rows x 2 staggered columns (54/46 top vs 44/56 bottom)
    # Every slot AR lies in [0.58, 0.80] — ideal for repaneling 4:5 / 3:4 / 2:3 vertical comic/3D frames!
    uw, uh = W - 2 * M, H - 2 * M
    h1 = int((uh - TG) * 0.47)
    h2 = uh - TG - h1
    y2 = M + h1 + TG
    tw_r = int((uw - CG) * 0.54)
    tw_l = uw - CG - tw_r
    bw_r = int((uw - CG) * 0.44)
    bw_l = uw - CG - bw_r
    return [
        (_rect_poly(M + tw_l + CG, M, tw_r, h1), False, PanelRole.ESTABLISHING),
        (_rect_poly(M, M, tw_l, h1), False, PanelRole.MEDIUM),
        (_rect_poly(M + bw_l + CG, y2, bw_r, h2), False, PanelRole.CLOSEUP),
        (_rect_poly(M, y2, bw_l, h2), False, PanelRole.IMPACT),
    ]


def _tpl_4_balanced_portrait_stagger(W: int, H: int, M: int, TG: int, CG: int):
    # Counter-balanced portrait 4-panel variant: top 53% (43/57 RTL) + bottom 47% (57/43 RTL)
    # Every slot AR sits in [0.56, 0.85] (<5% crop loss) so consecutive portrait pages NEVER repeat templates!
    uw, uh = W - 2 * M, H - 2 * M
    h1 = int((uh - TG) * 0.53)
    h2 = uh - TG - h1
    y2 = M + h1 + TG
    tw_r = int((uw - CG) * 0.43)
    tw_l = uw - CG - tw_r
    bw_r = int((uw - CG) * 0.57)
    bw_l = uw - CG - bw_r
    return [
        (_rect_poly(M + tw_l + CG, M, tw_r, h1), False, PanelRole.MEDIUM),
        (_rect_poly(M, M, tw_l, h1), False, PanelRole.ESTABLISHING),
        (_rect_poly(M + bw_l + CG, y2, bw_r, h2), False, PanelRole.IMPACT),
        (_rect_poly(M, y2, bw_l, h2), False, PanelRole.CLOSEUP),
    ]


PAGE_TEMPLATES: dict[str, PageTemplateInfo] = {
    "full_bleed_splash": PageTemplateInfo(
        "full_bleed_splash", "满页出血大跨格", 1, ("cover", "climax", "reveal"),
        "整页无边框出血大格，用于封面或全章最高视觉冲击点", _tpl_full_bleed,
    ),
    "classic_2_weighted_top": PageTemplateInfo(
        "classic_2_weighted_top", "上大下小二格", 2, ("establishing", "atmosphere", "reveal"),
        "上方 60% 宏大建立格 + 下方 40% 情绪收束特写格", _tpl_2_weighted_top,
    ),
    "classic_2_weighted_bot": PageTemplateInfo(
        "classic_2_weighted_bot", "上蓄下爆二格", 2, ("climax", "turn", "action"),
        "上方 36% 蓄势铺垫 + 下方 64% 爆发冲击大格", _tpl_2_weighted_bot,
    ),
    "asymmetric_3_top_wide": PageTemplateInfo(
        "asymmetric_3_top_wide", "顶横+下不对称双格", 3, ("establishing", "dialogue", "general"),
        "顶部通栏交代场景 + 下排右先左后不对称对话/反应双格", _tpl_3_top_wide_rtl,
    ),
    "asymmetric_3_bot_wide": PageTemplateInfo(
        "asymmetric_3_bot_wide", "上不对称双格+底大格", 3, ("climax", "turn", "dialogue"),
        "上排紧凑切镜蓄势 + 底部 56% 宽幅冲击收尾", _tpl_3_bot_wide_rtl,
    ),
    "tall_vertical_right_3": PageTemplateInfo(
        "tall_vertical_right_3", "右侧纵向大格+左叠双格", 3, ("reveal", "character", "seinen"),
        "经典日漫右侧通天纵向全身立绘大格 + 左侧上下切镜", _tpl_3_tall_right_vertical,
    ),
    "slanted_action_3": PageTemplateInfo(
        "slanted_action_3", "斜切动感三格", 3, ("action", "climax", "shonen"),
        "斜切梯形动感中格，强烈打破静态水平线", _tpl_3_slanted_action,
    ),
    "hero_top_tall_right_4": PageTemplateInfo(
        "hero_top_tall_right_4", "顶横+右纵大格+左双格", 4, ("reveal", "seinen", "dialogue", "general"),
        "顶部环境格 + 右侧纵向人物大格 + 左侧紧凑反应双格", _tpl_4_hero_top_tall_right,
    ),
    "dynamic_4_dialogue": PageTemplateInfo(
        "dynamic_4_dialogue", "起承转合四格", 4, ("dialogue", "general", "establishing"),
        "顶横建立 + 中排不对称对话双格 + 底横翻页钩子", _tpl_4_dialogue_rhythm,
    ),
    "dynamic_4_slanted_bleed": PageTemplateInfo(
        "dynamic_4_slanted_bleed", "斜劈中双格+底出血四格", 4, ("action", "climax", "shonen", "turn"),
        "中排对角斜劈制造冲突张力 + 底部整宽出血大格翻页钩子", _tpl_4_slanted_split_mid,
    ),
    "cinematic_4_strips": PageTemplateInfo(
        "cinematic_4_strips", "双宽幕+底双格电影节奏四格", 4, ("suspense", "comedy", "shojo", "atmosphere"),
        "上中双宽画幅电影条 + 底部右细节左特写双格，极适合静默停顿、微动作递进与情绪落点", _tpl_4_vertical_beats,
    ),
    "escalation_5_dramatic": PageTemplateInfo(
        "escalation_5_dramatic", "五格递进爆发页", 5, ("action", "dialogue", "turn", "general"),
        "高密度 5 格情绪递进：建立 → 对话 → 道具细节 → 反应 → 页尾放大冲击", _tpl_5_dramatic_escalation,
    ),
    "tall_right_5_cinematic": PageTemplateInfo(
        "tall_right_5_cinematic", "上双格+右纵大格五格页", 5, ("dialogue", "seinen", "suspense", "reveal"),
        "上排双格切入 + 右侧纵向人物主格 + 左侧双层情绪特写", _tpl_5_tall_right_and_split,
    ),
    "balanced_3_portrait_flow": PageTemplateInfo(
        "balanced_3_portrait_flow", "竖向均衡动感三格", 3, ("dialogue", "character", "general", "seinen"),
        "上排不对称竖幅双格 + 下排方正大格，全槽位宽高比 [0.65, 1.35]，专为竖幅源格重排优化", _tpl_3_balanced_portrait,
    ),
    "balanced_4_portrait_grid": PageTemplateInfo(
        "balanced_4_portrait_grid", "竖向错落不对称四格", 4, ("dialogue", "character", "general", "seinen"),
        "上下两排错位比例竖幅四格（54/46 vs 44/56），全槽位宽高比 [0.58, 0.80]，彻底消除竖图裁切撕裂", _tpl_4_balanced_portrait_grid,
    ),
    "balanced_4_portrait_stagger": PageTemplateInfo(
        "balanced_4_portrait_stagger", "竖向反向交错四格", 4, ("dialogue", "character", "general", "seinen", "action"),
        "上高下稳反向交错竖幅四格（上53% 43/57 vs 下47% 57/43），全槽位宽高比 [0.56, 0.85]，与竖向网格交替防重复", _tpl_4_balanced_portrait_stagger,
    ),
}


def materialize_template(template_id: str, style: StyleSpec) -> list[TemplateSlot]:
    """Instantiate a template into exact pixel polygons, bounding boxes, and matched generation sizes."""
    if template_id not in PAGE_TEMPLATES:
        raise ValueError(f"Unknown template '{template_id}'. Available: {', '.join(PAGE_TEMPLATES)}")
    tpl = PAGE_TEMPLATES[template_id]
    # Enforce professional gutter invariant: tier gutter strictly wider than col gutter
    tier_g = max(style.tier_gutter, style.col_gutter + 6)
    col_g = style.col_gutter
    raw_slots = tpl.builder(style.page_width, style.page_height, style.margin, tier_g, col_g)

    polygons_and_meta = []
    total_area = 0.0
    for poly, bleed, role in raw_slots:
        final_poly = _mirror_poly_x(poly, style.page_width) if style.reading_direction == ReadingDirection.LTR else poly
        area = _poly_area(final_poly)
        total_area += area
        polygons_and_meta.append((final_poly, bleed, role, area))

    slots: list[TemplateSlot] = []
    for idx, (poly, bleed, role, area) in enumerate(polygons_and_meta, start=1):
        rx, ry, rw, rh = _bbox(poly)
        gen_w, gen_h = pick_sdxl_bucket(rw, rh)
        ar = pick_aspect_ratio(rw, rh)
        share = int(round(area / total_area * 100)) if total_area > 0 else 0
        slots.append(
            TemplateSlot(
                index_in_page=idx,
                polygon=poly,
                rect=(rx, ry, rw, rh),
                bleed=bleed,
                suggested_role=role,
                gen_size=(gen_w, gen_h),
                aspect_ratio=ar,
                area_share_pct=share,
            )
        )
    return slots


def choose_template(
    panel_count: int,
    mood: str = "general",
    *,
    last_template_id: str | None = None,
    recent_templates: list[str] | None = None,
) -> str:
    """Pick the best template matching desired panel count & dramatic mood while preventing consecutive duplicates."""
    exact = [t for t in PAGE_TEMPLATES.values() if t.panel_count == panel_count]
    if not exact:
        # Clamp panel_count into [1, 5]
        clamped = max(1, min(5, panel_count))
        exact = [t for t in PAGE_TEMPLATES.values() if t.panel_count == clamped]

    recent_all = set(recent_templates or [])
    recent_2 = set((recent_templates or [])[-2:])
    mood_l = mood.lower().strip()

    def score(t: PageTemplateInfo) -> tuple[int, int, int, int]:
        not_last = 1 if t.id != last_template_id else 0
        not_used_before = 1 if t.id not in recent_all else 0
        not_recent = 1 if t.id not in recent_2 else 0
        mood_match = 1 if mood_l in t.moods else 0
        return (not_last, not_used_before, mood_match, not_recent)

    best = max(exact, key=score)
    return best.id


def list_templates_summary() -> list[dict[str, object]]:
    return [
        {
            "id": t.id,
            "name": t.name,
            "panel_count": t.panel_count,
            "moods": list(t.moods),
            "description": t.description,
        }
        for t in PAGE_TEMPLATES.values()
    ]
