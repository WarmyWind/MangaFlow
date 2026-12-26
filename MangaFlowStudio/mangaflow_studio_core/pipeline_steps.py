"""Decomposed 7-Step Manga Pipeline Engine for MangaFlowStudio v2.0.

Allows users & AI agents to execute, inspect, edit, and re-run EVERY stage of
the MangaFlow pipeline independently (zero LLM key required; full LLM support
when configured; 100% compatible with relocated/copied projects):

  1. source      - 素材导入与设定 (Script / Comic Source, Style, Default Engine)
  2. bible       - 角色与场景设定集 (Character & Location Extraction + Reference Sheets)
  3. storyboard  - 分镜脚本与版面 (Plan-Only Multi-Page Storyboard & SVG Layout Templates)
  4. prompts     - 双语提示词编译 (Natural + Danbooru + MOSS JSON Prompt Compilation)
  5. panels      - 逐格绘制与精修 (Per-Page / Per-Panel Rendering + Masked Inpaint)
  6. postprocess - 嵌字排版与网点 (Offline Smart Re-letter, Screentone, Ink Normalize)
  7. qa_export   - 质检校验与出版导出 (Manifest QA Validator + PDF / Desu ZIP / Render Queue)
"""

from __future__ import annotations

import asyncio
import io
import re
import time
import uuid
from pathlib import Path
from typing import Any

import aiohttp
from PIL import Image, ImageEnhance

from .continuity_engine import (
    ContinuityTracker,
    audit_manifest_continuity,
    audit_style_consistency,
    build_character_lexicon,
    get_continuity_llm_directive,
)
from .lettering_export import (
    atomic_save_image,
    normalize_bubble_text,
    render_scene_page_image,
    sanitize_bubble_text,
    smart_face_avoiding_pos,
)
from .offline_planner import (
    DIAGONAL_TEMPLATE_IDS,
    EMOTIONAL_BREATH_CUES_RE,
    SHOCK_CUT_CUES_RE,
    _clean_sentence_fragment,
    _extract_character_names,
    _extract_dialogues,
    _guess_shot_role,
    _pick_template_for_count,
    _split_chunk_by_sentences,
    _translate_scene_to_visual_prompt,
    append_offline_novel_pages,
    build_adaptation_outline,
    build_offline_comic_manifest,
    estimate_adaptation_pacing,
    infer_character_gender_tag,
    infer_locations_from_story,
    materialize_studio_template,
    pick_cast_aware_template,
)
from .panel_ops import (
    _ensure_baseline_v1_archived,
    apply_panel_bg_dedetail,
    record_panel_render,
    run_comfyui_generation,
    run_external_api_generation,
)
from .project_service import (
    DEFAULT_ANIMA_MODEL,
    LEGACY_AGY_PROVIDERS,
    _file_url_for,
    _read_json,
    _resolve_project_dir,
    _write_json,
    coerce_provider_id,
    compose_project_artifacts,
    export_project_publishing_suite,
    extract_panel_generation_params,
    get_project_config,
    get_project_io_lock,
    load_normalized_manifest,
    load_workbench_meta,
    normalize_legacy_manifest_dict,
    reletter_project_offline,
    resolve_project_asset,
    save_workbench_panel_params,
)
from .scene_store import load_page_scene, rebuild_scene_from_manifest


STUDIO_EXTRA_TEMPLATES: list[dict[str, Any]] = [
    {
        "id": "trapezoid_shock_5p",
        "name": "梯形突袭五格 (突发张力切格)",
        "description": "顶行稳定远景 + 中行平行微斜导入 + 底角锐角梯形/近三角突袭格（适合短路、惊变、突发危机等戏剧转折）。",
        "panel_count": 5,
        "category": "koma_diagonal",
        "has_diagonal": True,
    },
    {
        "id": "diagonal_action_4p",
        "name": "斜切疾走四格 (12°–14.5° 动势)",
        "description": "反向倾斜 12°–14.5° 平行斜格，高速引导视线倾泻而下，专为冲突、追逐与情绪爆发戏打造。",
        "panel_count": 4,
        "category": "koma_diagonal",
        "has_diagonal": True,
    },
    {
        "id": "wedge_reveal_4p",
        "name": "楔形聚光揭示四格 (蓄力揭示)",
        "description": "双格平稳铺垫后以收窄楔形格加速视线，瞬间倾泻进底部大型揭示格，适合反转或震撼登场。",
        "panel_count": 4,
        "category": "koma_diagonal",
        "has_diagonal": True,
    },
    {
        "id": "diagonal_slash_3p",
        "name": "一刀斜断三格 (15° 斜裂冲击)",
        "description": "三格 15° 平行斜刀切分，中层窄带聚焦眼神或动作瞬间，极具日漫连载对峙张力。",
        "panel_count": 3,
        "category": "koma_diagonal",
        "has_diagonal": True,
    },
    {
        "id": "lyrical_wide_opener_4p",
        "name": "抒情留白开篇四格 (34% 无字远景)",
        "description": "顶部 34% 超宽无字大远景 + 46px 呼吸格距（間 / Ma），先让读者沉入世界观与人物剪影再展开轻柔对白。",
        "panel_count": 4,
        "category": "lyrical",
        "has_diagonal": False,
    },
    {
        "id": "full_page_finale_splash_1p",
        "name": "全页留白终幕彩插 (单页大场景)",
        "description": "整页大场景情绪定格，底部预留 14% 洁净留白旁白区，适合婚礼、重逢或全篇收束名场面。",
        "panel_count": 1,
        "category": "lyrical",
        "has_diagonal": False,
    },
    {
        "id": "wide_crowd_4_asymmetric",
        "name": "多人宽格非对称四格 (63%/37%)",
        "description": "顶底通栏宽格 + 中行 63%/37% 非对称分栏，为 3+ 人同框场景预留充裕横宽与半身/短裙构图空间，同时单人情绪特写更紧凑。",
        "panel_count": 4,
    },
    {
        "id": "wide_group_3_cinematic",
        "name": "三行电影宽横格 (群像推荐)",
        "description": "三行全宽电影横格（无窄列），适合同页存在多场 3 人以上群像对峙或展示完整服饰廓形的场景。",
        "panel_count": 3,
    },
    {
        "id": "psych_5_montage",
        "name": "五格心理与记忆蒙太奇 (58%/42% 错落)",
        "description": "首行 58%/42%、中行 42%/58% 错落分栏 + 底行通栏情绪定格，每格宽 ≥478px，专为心理描写、物象呼吸特写与回忆蒙太奇设计。",
        "panel_count": 5,
    },
    {
        "id": "bridge_3_passage",
        "name": "三行岁月转场宽幅桥 (跨时代过渡专用)",
        "description": "三行渐进电影宽画幅（离别誓言 → 时光流逝蒙太奇 → 新时代建立），用于跨越数年或数十年的丝滑转场，消除结局硬切感。",
        "panel_count": 3,
    },
    {
        "id": "finale_2_spread_impact",
        "name": "双行大留白终幕跨页感 (40%/60%)",
        "description": "40% 情绪蓄力宽格 + 60% 震撼高光主格，适合全篇高潮告白、重逢拥抱或终幕收束。",
        "panel_count": 2,
    },
    {
        "id": "dialogue_6_beat",
        "name": "六格细腻对白与微表情切镜",
        "description": "三行错落双列共 6 格（每格均 ≥478px 宽），适合密集情感拉扯、往复对话与微表情反应戏。",
        "panel_count": 6,
    },
]
STUDIO_EXTRA_TEMPLATE_IDS = {t["id"] for t in STUDIO_EXTRA_TEMPLATES}


def list_page_templates() -> list[dict[str, Any]]:
    """Return all registered MangaFlow + MangaFlowStudio multi-panel page templates with counts & descriptions."""
    from mangaflow.director.templates import PAGE_TEMPLATES

    out: list[dict[str, Any]] = list(STUDIO_EXTRA_TEMPLATES)
    seen = {t["id"] for t in out}
    for tid, tpl in PAGE_TEMPLATES.items():
        if tid in seen:
            continue
        out.append(
            {
                "id": tid,
                "name": getattr(tpl, "name", tid),
                "description": getattr(tpl, "description", ""),
                "panel_count": int(getattr(tpl, "panel_count", 1)),
            }
        )
    return out


_PAGE_TEMPLATES_WITH_SLOTS_CACHE: list[dict[str, Any]] | None = None


def list_page_templates_with_slots() -> list[dict[str, Any]]:
    """Return all page templates enriched with normalized 0..1 `{x, y, w, h}` slot boxes for live SVG previews."""
    global _PAGE_TEMPLATES_WITH_SLOTS_CACHE
    if _PAGE_TEMPLATES_WITH_SLOTS_CACHE is not None:
        return [
            {
                **t,
                "slots": [dict(s) for s in (t.get("slots") or [])],
            }
            for t in _PAGE_TEMPLATES_WITH_SLOTS_CACHE
        ]

    from mangaflow.core.styles import build_style_spec

    from .lettering_export import is_non_rectangular_polygon

    default_style = build_style_spec("watercolor_shojo", {})
    cw = float(getattr(default_style, "page_width", 1240) or 1240)
    ch = float(getattr(default_style, "page_height", 1754) or 1754)
    enriched: list[dict[str, Any]] = []
    for item in list_page_templates():
        tid = str(item["id"])
        slots_out: list[dict[str, Any]] = []
        has_diag = bool(item.get("has_diagonal", False))
        try:
            mat = materialize_studio_template(tid, default_style)
            for sl in mat:
                rx, ry, rw, rh = [float(v) for v in sl.rect]
                poly_px = [(float(pt[0]), float(pt[1])) for pt in (getattr(sl, "polygon", None) or [])]
                if not poly_px:
                    poly_px = [(rx, ry), (rx + rw, ry), (rx + rw, ry + rh), (rx, ry + rh)]
                poly_norm = [
                    [round(max(0.0, min(1.0, px / cw)), 4), round(max(0.0, min(1.0, py / ch)), 4)]
                    for px, py in poly_px
                ]
                is_poly = is_non_rectangular_polygon(poly_px, [rx, ry, rw, rh])
                if is_poly:
                    has_diag = True
                slots_out.append(
                    {
                        "x": round(max(0.0, min(1.0, rx / cw)), 4),
                        "y": round(max(0.0, min(1.0, ry / ch)), 4),
                        "w": round(max(0.02, min(1.0, rw / cw)), 4),
                        "h": round(max(0.02, min(1.0, rh / ch)), 4),
                        "polygon_norm": poly_norm,
                        "is_polygon": is_poly,
                    }
                )
        except Exception:
            slots_out = []
        enriched.append(
            {
                "id": tid,
                "name": str(item.get("name") or tid),
                "description": str(item.get("description") or ""),
                "panel_count": len(slots_out) if slots_out else int(item.get("panel_count") or 1),
                "category": str(item.get("category") or ("koma_diagonal" if has_diag else "standard")),
                "has_diagonal": has_diag,
                "slots": slots_out,
            }
        )
    _PAGE_TEMPLATES_WITH_SLOTS_CACHE = enriched
    return [
        {
            **t,
            "slots": [dict(s) for s in (t.get("slots") or [])],
        }
        for t in enriched
    ]


def _location_ref_asset(pdir: Path, loc_dict: dict[str, Any]) -> Path | None:
    lid = str(loc_dict.get("id") or "")
    ref_map = loc_dict.get("reference_sheet_paths") or {}
    raw = ref_map.get("wide") or ref_map.get("establishing")
    safe_lid = re.sub(r"[^0-9A-Za-z_-]+", "_", lid).strip("_") or "loc"
    return resolve_project_asset(
        pdir,
        raw,
        [
            pdir / "references" / f"ref_{safe_lid}_establishing.png",
            pdir / "references" / f"ref_{safe_lid}_wide.png",
            pdir / "references" / f"ref_{lid}_establishing.png",
            pdir / "references" / f"ref_{lid}_wide.png",
        ],
    )


def _guess_locations_from_story(story_text: str, title: str, is_mono: bool) -> list[dict[str, Any]]:
    """Deterministically infer 1-2 genre-appropriate LocationBible dicts from story cues."""
    return infer_locations_from_story(story_text, title, is_mono)


_VALIDATOR_CODE_ZH: dict[str, tuple[str, str]] = {
    "BUBBLE_READING_ORDER_INVERTED": ("气泡阅读顺序建议", "部分气泡的顺序与漫画阅读方向略有偏差，建议在步骤 6 执行「智能重排嵌字」或在画布中调整位置。"),
    "TOO_MANY_BUBBLES": ("单格气泡数量较多", "该分格内对话气泡数量超过 3 个，建议精简或合并台词以保留更多画面呼吸感。"),
    "CJK_HALFWIDTH_PUNCT": ("中文半角标点规范", "检测到中文台词中混用了半角标点（如 ? ! , ;），建议统一改为全角中文标点（保存或导出时将自动规范化）。"),
    "CJK_SINGLE_ELLIPSIS": ("中文省略号建议规范", "检测到单字符省略号或英文省略号，建议统一使用标准双省略号「……」（导出时将自动规范化）。"),
    "CJK_ENGLISH_SFX": ("拟声词建议使用中文", "中文漫画中的拟声词建议使用中文拟声词（如「轰隆」「咔嚓」）以保持整体观感统一。"),
    "CJK_VERB_SFX": ("拟声词表现力建议", "当前拟声词偏动作动词直述，建议替换为更具张力的漫画拟声词。"),
    "BUBBLE_TEXT_LONG": ("单条气泡字数偏长", "单条台词字数超过 48 字，建议拆分为两个气泡或在画布中适当调小字号。"),
    "BUBBLE_POS_OUT_OF_RANGE": ("气泡位置越界建议", "检测到气泡坐标超出分格有效范围，请执行步骤 6 智能重排或在画布中拖回分格内。"),
    "BUBBLE_OVERFLOW": ("气泡文字偏长", "部分台词字数较多，建议拆分为两个气泡或在画布中适当调小字号。"),
    "BUBBLE_DENSITY": ("单格气泡密度偏高", "该分格内气泡数量偏多，建议精简台词以保留更多画面留白。"),
    "LOW_QA_SCORE": ("分格质检评分偏低", "该分格的画面评估分偏低，建议在步骤 5 重新生成或涂抹局部重绘。"),
    "PANEL_NEEDS_FIX": ("分格存在待修复标记", "该分格仍处于待修复状态，建议前往步骤 5 精修或重绘。"),
    "PROMPT_TOO_SHORT": ("提示词描述偏短", "建议在步骤 4 重新编译或补充镜头、光影与人物特征描述。"),
    "PROMPT_TEXT_LEAK": ("提示词包含文字/气泡关键词", "生图提示词中疑似出现对话或文字关键词，可能导致画面产生乱码文字，建议清理。"),
    "NEG_MULTI_PERSON_CONFLICT": ("多人分格负向词冲突", "多人分格的负向提示词中含 'multiple people'，建议在步骤 4 清理以免漏画角色。"),
    "FULL_COLOR_PALETTE_CONFLICT": ("服装配色一致性建议", "分格画面描述中的服装色系与角色锁定配色存在差异，建议在步骤 4 复核提示词。"),
    "MONOCHROME_REF_COLOR_CAST": ("黑白工程参考图含彩色", "当前项目为纯黑白漫画，但设定参考图含彩色像素，建议在步骤 6 执行黑白墨线校准。"),
    "CHAR_SLOTS_SPARSE": ("角色外貌槽位不完整", "建议在步骤 2 补充发型、上装与视觉锚点，提高多页角色脸型与服装一致性。"),
    "MISSING_CHAR_REF": ("角色缺少设定参考图", "建议在步骤 2 绘制或上传角色设定参考图以锁定画风与脸型。"),
    "MISSING_LOCATION_REF": ("场景缺少设定参考图", "建议在步骤 2 绘制或上传场景设定参考图以提升跨页背景连贯性。"),
    "MISSING_PANEL_IMAGE": ("存在未绘制的分格画面", "仍有分格尚未渲染原画，请前往步骤 5 完成逐格绘制。"),
    "NO_PAGES": ("尚未规划分镜页面", "请前往步骤 3 规划分镜脚本与版面。"),
    "EMPTY_PAGES": ("尚未规划分镜页面", "请前往步骤 3 规划分镜脚本与版面。"),
    "EMPTY_PAGE": ("存在空白分镜页", "该页尚未配置任何分格，请前往步骤 3 套用分镜模板。"),
    "INVALID_RECT": ("分格版面坐标异常", "检测到无效的分格矩形尺寸，请前往步骤 3 重新应用标准分镜模板。"),
    "PANEL_RECT_INVALID": ("分格版面坐标异常", "检测到无效的分格矩形尺寸，请前往步骤 3 重新应用标准分镜模板。"),
    "PANEL_OVERLAP": ("分格几何区域重叠", "检测到相邻分格边界存在异常重叠，请前往步骤 3 重新套用分镜模板。"),
    "GUTTER_HIERARCHY": ("格间留白层级建议", "行间留白应大于列间留白以保证清晰阅读流，建议在画风设置中保持默认商业格距。"),
    "MONOCHROME_STATE_VARIANT_COLOR_LEAK": ("黑白角色状态描述含色彩词", "纯黑白项目角色变体描述中混入了彩色词汇，建议改用网点/明暗灰阶描述。"),
    "MONOCHROME_COLOR_LEAK": ("黑白分格标签含色彩词", "纯黑白分格 Danbooru 标签含色彩词汇，建议在步骤 4 重新编译以保持纯黑白墨线。"),
    "MONOCHROME_NATURAL_COLOR_LEAK": ("黑白分格提示词含色彩词", "纯黑白分格自然语言提示词含色彩词汇，建议在步骤 4 清理彩色词以免画面偏色。"),
    "REPEATED_TEMPLATE": ("相邻页版面模板重复", "连续两页使用了相同分格模板，建议在步骤 3 切换一款不同节奏的版面模板提升观感。"),
    "RTL_ORDER_INVERTED": ("日漫右翻分格顺序异常", "同排分格未按从右到左顺序编号，建议在步骤 3 重新套用标准日漫分镜模板。"),
    "LTR_ORDER_INVERTED": ("国漫左翻分格顺序异常", "同排分格未按从左到右顺序编号，建议在步骤 3 重新套用标准分镜模板。"),
    "POLYGON_OUT_OF_BOUNDS": ("分格顶点超出画布边界", "检测到分格多边形超出页面裁切范围，请在步骤 3 重新应用标准版面模板。"),
    "ASPECT_RATIO_MISMATCH": ("生图画幅与分格比例偏差较大", "生图分辨率与分格框宽高比差距过大，容易裁切主体，建议在步骤 3/5 调整画幅尺寸与格框匹配。"),
    "ASPECT_RATIO_DRIFT": ("生图画幅与分格比例略有偏差", "生图尺寸与分格框比例存在轻微差异，建议在重绘时选择更贴近格框比例的分辨率桶。"),
    "ACTUAL_CROP_LOSS": ("成图裁切损失偏高", "已生成原画与分格框长宽比差异较大，合页时会裁去较多画面边缘，建议按格框比例重新绘制。"),
    "ESTIMATED_CROP_LOSS": ("预计成图裁切损失偏高", "当前设定的生图宽高比与分格框不一致，建议在绘制前调整为匹配比例以免裁切人物。"),
    "SOURCE_SLOT_AR_MISMATCH": ("参考源图与重排格框比例不匹配", "重绘源图与目标分格长宽比差异过大，建议切换更契合原图构图的版面模板。"),
    "UNKNOWN_CHARACTER": ("分格引用了未定义角色", "该分格绑定的角色 ID 不在设定集中，请在步骤 2 补建角色或在步骤 3 重新指定出场角色。"),
    "UNKNOWN_LOCATION": ("分格引用了未定义场景", "该分格绑定的场景 ID 不在设定集中，请在步骤 2 补建场景或在步骤 3 重新指定场景。"),
    "EMPTY_PROMPT": ("分格提示词为空", "该分格尚未编译生图提示词，请先前往步骤 4 一键编译双语提示词。"),
    "CLOSEUP_CLOTHING_LEAK": ("特写镜头含下装服装描述", "面部特写提示词中提及了下装/鞋袜，可能导致镜头意外拉远，建议精简为头肩特写描述。"),
    "LOW_PAGE_COVERAGE": ("页面有效画面占比偏低", "页面留白过大（分格覆盖率低于 78%），建议在步骤 3 套用标准商业分镜模板。"),
    "BOTTOM_VOID": ("页面底部存在大面积空白", "页面下方留白超过 12%，建议在步骤 3 切换满版标准分镜模板。"),
}


def _is_hard_validator_blocker(code: str) -> bool:
    """Reserve hard `error` (阻塞) strictly for true structural/asset blockers (BB-QA-R3-03)."""
    c = str(code or "").upper()
    if c in ("NO_PAGES", "EMPTY_PAGES", "MISSING_PANEL_IMAGE", "PANEL_RECT_INVALID", "PANEL_OVERLAP", "NO_PANELS"):
        return True
    if c.startswith(("INVALID_", "MISSING_PANEL", "EMPTY_PAGE")):
        return True
    return False


def _localize_validator_issue(code: str, scope: str, raw_msg: str) -> tuple[str, str]:
    c_up = str(code or "").upper()
    scope_zh = f"（定位：{scope}）" if scope and scope != "manifest" else ""
    if c_up in _VALIDATOR_CODE_ZH:
        title, hint = _VALIDATOR_CODE_ZH[c_up]
        return title, f"{hint}{scope_zh}"
    c_lo = c_up.lower()
    if "reading_order" in c_lo:
        return "气泡阅读顺序建议", f"建议检查该分格内气泡的阅读先后顺序{scope_zh}"
    if "too_many" in c_lo or "density" in c_lo:
        return "单格气泡数量较多", f"建议精简该分格的气泡数量以保留更多画面留白{scope_zh}"
    if "halfwidth" in c_lo or "punct" in c_lo:
        return "中文半角标点规范", f"建议将中文台词中的半角标点统一为全角标点{scope_zh}"
    if "ellipsis" in c_lo:
        return "中文省略号建议规范", f"建议使用标准中文双省略号「……」{scope_zh}"
    if "sfx" in c_lo:
        return "拟声词排版建议", f"建议复核拟声词用词与字号表现力{scope_zh}"
    if "bubble" in c_lo or "text" in c_lo:
        return "气泡文本长度与位置建议", f"建议检查该分格的气泡文本长度与边界位置{scope_zh}"
    if "prompt" in c_lo:
        return "提示词优化建议", f"建议检查并补充提示词细节{scope_zh}"
    if "mono" in c_lo or "color" in c_lo or "palette" in c_lo:
        return "黑白/配色一致性建议", f"建议核对画面色彩风格与参考图设定的一致性{scope_zh}"
    if "aspect" in c_lo or "crop" in c_lo:
        return "生图比例与分格匹配建议", f"该分格的生图宽高比与版面格框存在差异，建议按分格比例重新绘制以免裁切主体{scope_zh}"
    if "char" in c_lo or "ref" in c_lo:
        return "角色一致性建议", f"建议补充角色设定与参考图信息{scope_zh}"
    msg_snippet = str(raw_msg or "").strip()[:90]
    if msg_snippet:
        return f"排版与配置建议（{c_up}）", f"{msg_snippet}{scope_zh}"
    return "作品排版检查项", f"建议复核该项配置{scope_zh}"


def run_step_continuity_audit(projects_dir: Path, project_id: str) -> dict[str, Any]:
    """Run deep cross-panel novel-semantic, carried-character, prop & style-drift continuity audit on a project."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    mdata = _read_json(pdir / "manifest.json")
    if not isinstance(mdata, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")
    wb_meta = load_workbench_meta(pdir)
    report = audit_manifest_continuity(mdata)
    style_rep = audit_style_consistency(mdata, wb_meta)
    merged_issues = [*(report.get("issues") or []), *(style_rep.get("issues") or [])]
    high_n = sum(1 for i in merged_issues if i.get("severity") == "high")
    med_n = sum(1 for i in merged_issues if i.get("severity") == "medium")
    score = max(0, 100 - high_n * 22 - med_n * 10)
    return {
        "project_id": project_id,
        "ok": len(merged_issues) == 0,
        "score": score,
        "high_count": high_n,
        "medium_count": med_n,
        "issues_count": len(merged_issues),
        "issues": merged_issues,
        "style_consistency": style_rep,
        "summary": (
            "剧情语义与画风连贯性校验通过（0 处异常）"
            if not merged_issues
            else f"检测到 {len(merged_issues)} 处剧情/画风连贯性隐患（高优先 {high_n} 处 · 中优先 {med_n} 处）"
        ),
    }


def run_step_qa_validate(projects_dir: Path, project_id: str) -> dict[str, Any]:
    """Run Step 7 validation: honest blocker gating + artist-friendly Chinese QA report."""
    from mangaflow.core.models import ProjectManifest
    from mangaflow.core.validator import validate_manifest

    pdir = _resolve_project_dir(projects_dir, project_id)
    mdata = _read_json(pdir / "manifest.json")
    if not isinstance(mdata, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")
    manifest = ProjectManifest.model_validate(normalize_legacy_manifest_dict(mdata))
    # Heal panel image paths in memory for accurate validation on copied/relocated projects
    for pg in manifest.pages:
        for pnl in pg.panels:
            rp = resolve_project_asset(pdir, pnl.image_path, [pdir / "panels" / f"{pnl.id}.png"])
            if rp is not None:
                pnl.image_path = str(rp)

    report = validate_manifest(manifest)
    checks: list[dict[str, Any]] = []
    mode_zh = "小说漫改" if manifest.mode == "novel2manga" else "漫画重绘"

    # 1. Source check
    has_source = bool((manifest.source_story or "").strip() or manifest.source_pages or (manifest.metadata or {}).get("source_path"))
    checks.append(
        {
            "id": "source_ready",
            "category": "source",
            "status": "pass" if has_source else "warn",
            "title": "素材来源已配置" if has_source else "尚未填写剧本或素材源",
            "detail": f"创作模式：{mode_zh} · 剧本 {len(manifest.source_story or '')} 字" if has_source else "建议在步骤 1 导入小说、漫画或输入故事文本",
            "target_step": "source",
            "target_id": "",
        }
    )

    # 2. Bible check
    n_chars = len(manifest.characters)
    n_locs = len(manifest.locations)
    char_refs_ready = sum(
        1
        for c in manifest.characters
        if resolve_project_asset(pdir, c.reference_sheet_path, [pdir / "references" / f"ref_{c.id}.png"]) is not None
    )
    if n_chars == 0 and manifest.mode == "novel2manga":
        checks.append(
            {
                "id": "bible_empty",
                "category": "bible",
                "status": "warn",
                "title": "角色设定集为空",
                "detail": "建议在步骤 2 提取角色与场景以保证多页人物一致性",
                "target_step": "bible",
                "target_id": "",
            }
        )
    else:
        checks.append(
            {
                "id": "bible_chars",
                "category": "bible",
                "status": "pass" if (n_chars == 0 or char_refs_ready == n_chars) else "warn",
                "title": f"角色与场景设定集 ({n_chars} 角色 / {n_locs} 场景)",
                "detail": f"已完成 {char_refs_ready}/{n_chars} 张角色设定参考图" if n_chars else "已配置场景设定",
                "target_step": "bible",
                "target_id": "",
            }
        )

    # 3. Storyboard check
    all_panels = manifest.all_panels()
    if not manifest.pages:
        checks.append(
            {
                "id": "storyboard_empty",
                "category": "storyboard",
                "status": "error",
                "title": "尚未规划分镜页面",
                "detail": "请前往步骤 3 规划分镜脚本与版面",
                "target_step": "storyboard",
                "target_id": "",
            }
        )
    else:
        checks.append(
            {
                "id": "storyboard_ready",
                "category": "storyboard",
                "status": "pass",
                "title": f"分镜脚本就绪 ({len(manifest.pages)} 页 / {len(all_panels)} 格)",
                "detail": "所有页面版面与几何坐标已校验",
                "target_step": "storyboard",
                "target_id": "",
            }
        )

    # 4. Prompts check
    compiled_n = sum(1 for p in all_panels if (p.prompt_natural or "").strip() or (p.prompt_danbooru or "").strip())
    if all_panels:
        checks.append(
            {
                "id": "prompts_compiled",
                "category": "prompts",
                "status": "pass" if compiled_n == len(all_panels) else "warn",
                "title": f"双语提示词编译 ({compiled_n}/{len(all_panels)} 格)",
                "detail": "所有分格均具备完整提示词" if compiled_n == len(all_panels) else f"仍有 {len(all_panels) - compiled_n} 格缺少提示词，请前往步骤 4 编译",
                "target_step": "prompts",
                "target_id": "",
            }
        )

    # 5. Panels artwork readiness — ANY missing/unrendered panel is a REAL BLOCKER (`error`)! (BB-UX-R1-09 / BB-QA-R1-07)
    rendered_n = sum(
        1
        for p in all_panels
        if resolve_project_asset(pdir, p.image_path, [pdir / "panels" / f"{p.id}.png"]) is not None
    )
    missing_panels_count = len(all_panels) - rendered_n
    if all_panels:
        missing_panel = next(
            (p.id for p in all_panels if resolve_project_asset(pdir, p.image_path, [pdir / "panels" / f"{p.id}.png"]) is None),
            "",
        )
        checks.append(
            {
                "id": "panels_rendered",
                "category": "panels",
                "status": "pass" if missing_panels_count == 0 else "error",
                "title": f"分格画面绘制 ({rendered_n}/{len(all_panels)} 格)",
                "detail": (
                    "全部分格原画已落盘就绪，可导出出版级成品"
                    if missing_panels_count == 0
                    else f"尚有 {missing_panels_count} 个分格未绘制（导出将包含空白格），请先前往步骤 5 完成绘制"
                ),
                "target_step": "panels",
                "target_id": missing_panel,
            }
        )

    # 6. Composed pages & PDF export check
    composed_n = sum(
        1
        for pg in manifest.pages
        if resolve_project_asset(pdir, pg.composed_image_path, [pdir / "pages" / f"page_{pg.page:02d}.png"]) is not None
    )
    pdf_files = list((pdir / "pages").glob("*.pdf")) if (pdir / "pages").is_dir() else []
    pdf_files += list((pdir / "export").glob("*.pdf")) if (pdir / "export").is_dir() else []
    if manifest.pages:
        checks.append(
            {
                "id": "export_artifacts",
                "category": "qa_export",
                "status": "pass" if (composed_n == len(manifest.pages) and bool(pdf_files) and missing_panels_count == 0) else "warn",
                "title": f"合页与 PDF 导出 ({composed_n}/{len(manifest.pages)} 页)",
                "detail": (
                    f"已导出出版级 PDF ({pdf_files[0].name})"
                    if (pdf_files and missing_panels_count == 0)
                    else ("已生成草稿 PDF，补全剩余分格后请重新导出" if pdf_files else "尚未执行最终合页与 PDF 导出")
                ),
                "target_step": "qa_export",
                "target_id": "",
            }
        )

    # 7. Append core mangaflow validator issues (localized in crisp distinct Chinese;
    # only structural/asset blockers stay `error`, layout/punctuation heuristics are `warn`! BB-QA-R3-03)
    minor_punct_deduct = 0
    seen_validator_keys: set[tuple[str, str]] = set()
    seen_punct = False

    for issue in report.errors:
        code_up = str(issue.code or "").upper()
        key = (code_up, str(issue.scope or ""))
        if key in seen_validator_keys:
            continue
        seen_validator_keys.add(key)
        code_l = code_up.lower()
        is_blocker = _is_hard_validator_blocker(code_up)
        step_map = (
            "prompts"
            if "prompt" in code_l
            else ("postprocess" if ("bubble" in code_l or "text" in code_l or "punct" in code_l) else ("storyboard" if "panel" in issue.scope.lower() else "qa_export"))
        )
        title_zh, detail_zh = _localize_validator_issue(code_up, issue.scope, issue.message)
        checks.append(
            {
                "id": f"val_{'err' if is_blocker else 'warn'}_{code_up}_{issue.scope}",
                "category": "validator",
                "status": "error" if is_blocker else "warn",
                "title": title_zh,
                "detail": detail_zh,
                "target_step": step_map,
                "target_id": issue.scope,
            }
        )

    for issue in report.warnings[:10]:
        code_up = str(issue.code or "").upper()
        key = (code_up, str(issue.scope or ""))
        if key in seen_validator_keys:
            continue
        seen_validator_keys.add(key)
        code_l = code_up.lower()
        is_minor_punct = "ellipsis" in code_l or "punct" in code_l
        if is_minor_punct:
            if seen_punct:
                minor_punct_deduct = min(12, minor_punct_deduct + 2)
                continue
            seen_punct = True
            minor_punct_deduct = min(12, minor_punct_deduct + 2)
        step_map = "prompts" if "prompt" in code_l else ("postprocess" if "bubble" in code_l or "text" in code_l or is_minor_punct else "bible")
        title_zh, detail_zh = _localize_validator_issue(code_up, issue.scope, issue.message)
        checks.append(
            {
                "id": f"val_warn_{code_up}_{issue.scope}",
                "category": "validator",
                "status": "warn",
                "title": title_zh,
                "detail": detail_zh,
                "target_step": step_map,
                "target_id": issue.scope,
            }
        )

    # 8. Cross-panel novel-semantic, prop & style-drift continuity audit
    wb_meta = load_workbench_meta(pdir)
    continuity_report = audit_manifest_continuity(manifest)
    style_rep = audit_style_consistency(manifest, wb_meta)
    for c_issue in [*(continuity_report.get("issues") or []), *(style_rep.get("issues") or [])]:
        checks.append(
            {
                "id": c_issue["id"],
                "category": "continuity",
                "status": "warn",
                "title": c_issue["title"],
                "detail": f"{c_issue['detail']} 建议：{c_issue['suggestion']}",
                "target_step": c_issue.get("target_step") or "storyboard",
                "target_id": c_issue.get("target_id") or "",
            }
        )

    err_count = sum(1 for c in checks if c["status"] == "error")
    warn_count = sum(1 for c in checks if c["status"] == "warn")
    pass_count = sum(1 for c in checks if c["status"] == "pass")
    non_punct_warns = max(0, warn_count - (1 if seen_punct else 0))
    score = max(0, min(100, 100 - err_count * 26 - non_punct_warns * 6 - minor_punct_deduct))
    passed = err_count == 0 and score >= 70
    if err_count > 0:
        qa_summary = (
            f"质检未通过（存在 {err_count} 项阻塞"
            + (f" / {warn_count} 项建议" if warn_count else "")
            + f" · 当前 {score} 分）"
        )
    elif score < 70:
        qa_summary = (
            f"需完善优化（当前 {score} 分 · 存在 {warn_count} 项可修复建议，建议优化至 75 分以上）"
        )
    elif score < 85:
        qa_summary = (
            f"基本通过·有优化建议（{score} 分 · {pass_count} 项达标"
            + (f" / {warn_count} 项建议）" if warn_count else "）")
        )
    else:
        qa_summary = (
            f"质检通过（{score} 分 · {pass_count} 项达标"
            + (f" / {warn_count} 项建议）" if warn_count else "）")
        )

    return {
        "project_id": project_id,
        "score": score,
        "passed": passed,
        "errors_count": err_count,
        "warnings_count": warn_count,
        "passes_count": pass_count,
        "missing_panels_count": missing_panels_count,
        "continuity_report": continuity_report,
        "checks": checks,
        "summary": qa_summary,
    }


def get_pipeline_status(projects_dir: Path, project_id: str) -> dict[str, Any]:
    """Assemble the complete 7-step pipeline state, progress metrics, editable snapshots & artifacts."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    manifest = _read_json(pdir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")
    wb_meta = load_workbench_meta(pdir)
    cfg = get_project_config(projects_dir, project_id)
    pp_meta = dict(wb_meta.get("postprocess")) if isinstance(wb_meta.get("postprocess"), dict) else {}
    if isinstance(wb_meta.get("lettering_fonts"), dict):
        pp_meta["lettering_fonts"] = dict(wb_meta["lettering_fonts"])

    # Re-resolve location refs including `_establishing.png`
    locations_out = []
    for loc in cfg["locations"]:
        loc_raw = next((l for l in (manifest.get("locations") or []) if isinstance(l, dict) and l.get("id") == loc["id"]), loc)
        rp = _location_ref_asset(pdir, loc_raw)
        locations_out.append(
            {
                **loc,
                "ref_url": f"{_file_url_for(pdir, rp)}?t={int(rp.stat().st_mtime * 1000)}" if rp is not None else "",
            }
        )

    characters_out = []
    for ch in cfg["characters"]:
        rp = resolve_project_asset(pdir, ch.get("reference_sheet_path"), [pdir / "references" / f"ref_{ch['id']}.png"])
        characters_out.append(
            {
                **ch,
                "ref_url": f"{_file_url_for(pdir, rp)}?t={int(rp.stat().st_mtime * 1000)}" if rp is not None else "",
            }
        )

    pages_out: list[dict[str, Any]] = []
    total_panels = 0
    compiled_panels = 0
    completed_panels = 0
    total_bubbles = 0
    composed_pages_list: list[dict[str, Any]] = []

    for pg in sorted(manifest.get("pages") or [], key=lambda x: int(x.get("page") or 0)):
        pg_num = int(pg.get("page") or 1)
        panels_out = []
        pg_done = 0
        for pnl in sorted(pg.get("panels") or [], key=lambda x: int(x.get("index_in_page") or 0)):
            total_panels += 1
            gp = extract_panel_generation_params(pdir, manifest, pnl, wb_meta)
            has_prompt = bool((gp.get("prompt_natural") or "").strip() or (gp.get("prompt_danbooru") or "").strip())
            if has_prompt:
                compiled_panels += 1
            img_resolved = resolve_project_asset(pdir, pnl.get("image_path"), [pdir / "panels" / f"{pnl.get('id')}.png"])
            is_done = img_resolved is not None
            if is_done:
                completed_panels += 1
                pg_done += 1
            texts_list = pnl.get("texts") or []
            total_bubbles += len(texts_list)
            panels_out.append(
                {
                    "id": str(pnl.get("id") or ""),
                    "page": pg_num,
                    "index_in_page": int(pnl.get("index_in_page") or 1),
                    "role": str(pnl.get("role") or "medium"),
                    "rect": list(pnl.get("rect") or [44, 44, 1152, 1666]),
                    "polygon": list(pnl.get("polygon") or []),
                    "bleed": bool(pnl.get("bleed", False)),
                    "gen_size": list(pnl.get("gen_size") or [gp.get("width", 1024), gp.get("height", 1024)]),
                    "aspect_ratio": str(pnl.get("aspect_ratio") or gp.get("aspect_ratio") or "1:1"),
                    "beat_summary": str(pnl.get("beat_summary") or ""),
                    "character_ids": list(pnl.get("character_ids") or []),
                    "location_id": pnl.get("location_id"),
                    "redraw_mode": str(pnl.get("redraw_mode") or "auto"),
                    "texts": texts_list,
                    "prompt_natural": str(gp.get("prompt_natural") or ""),
                    "prompt_danbooru": str(gp.get("prompt_danbooru") or ""),
                    "negative_prompt": str(gp.get("negative_prompt") or ""),
                    "status": "generated" if is_done else "pending",
                    "image_url": gp.get("image_url") or "",
                    "versions_count": len(gp.get("versions") or []),
                    "active_version": gp.get("active_version"),
                    "generation_params": gp,
                }
            )
        comp_path = resolve_project_asset(
            pdir,
            pg.get("composed_image_path"),
            [pdir / "pages" / f"page_{pg_num:02d}.png"],
        )
        comp_url = f"{_file_url_for(pdir, comp_path)}?t={int(comp_path.stat().st_mtime * 1000)}" if comp_path is not None else ""
        if comp_url:
            composed_pages_list.append({"page": pg_num, "url": comp_url})
        src_pg_asset = resolve_project_asset(
            pdir,
            pg.get("source_manga_page_path"),
            [pdir / "source_pages" / f"page_{pg_num:03d}.png", pdir / "source_pages" / f"page_{pg_num:02d}.png"],
        )
        source_page_url = (
            f"{_file_url_for(pdir, src_pg_asset)}?t={int(src_pg_asset.stat().st_mtime * 1000)}"
            if src_pg_asset is not None
            else ""
        )
        pages_out.append(
            {
                "page": pg_num,
                "template_id": str(pg.get("template_id") or "custom"),
                "summary": str(pg.get("summary") or ""),
                "total_panels": len(panels_out),
                "completed_panels": pg_done,
                "progress_pct": int(round(100 * pg_done / max(1, len(panels_out)))) if panels_out else 0,
                "composed_url": comp_url,
                "source_page_url": source_page_url,
                "preview_url": f"/api/workbench/projects/{project_id}/pages/{pg_num}/preview?t={int(time.time() * 1000)}",
                "panels": panels_out,
            }
        )

    # Artifacts discovery
    pdf_files = list((pdir / "pages").glob("*.pdf")) if (pdir / "pages").is_dir() else []
    if not pdf_files and (pdir / "export").is_dir():
        pdf_files = list((pdir / "export").glob("*.pdf"))
    pdf_url = _file_url_for(pdir, pdf_files[0]) if pdf_files else None
    zips = list(pdir.rglob("*_desu.zip"))
    desu_url = _file_url_for(pdir, zips[0]) if zips else None
    export_dir = pdir / "export"
    webtoon_files = sorted(export_dir.glob("*_webtoon*.png")) if export_dir.is_dir() else []
    webtoon_urls = [_file_url_for(pdir, wf) for wf in webtoon_files if _file_url_for(pdir, wf)]
    cbz_files = sorted(export_dir.glob("*.cbz")) if export_dir.is_dir() else []
    cbz_url = _file_url_for(pdir, cbz_files[0]) if cbz_files else None
    rq_path = pdir / "render_queue.json"
    rq_url = _file_url_for(pdir, rq_path) if rq_path.is_file() else None

    # Compute 7 step statuses
    has_story = bool((cfg["script"].get("source_story") or "").strip() or cfg["script"].get("source_path") or manifest.get("source_pages"))
    src_status = "done" if has_story else "partial"

    n_chars = len(characters_out)
    n_locs = len(locations_out)
    n_char_refs = sum(1 for c in characters_out if c.get("ref_url"))
    n_loc_refs = sum(1 for l in locations_out if l.get("ref_url"))
    if n_chars + n_locs == 0:
        bible_status = "pending"
    elif (n_chars == 0 or n_char_refs >= n_chars) and (n_locs == 0 or n_loc_refs > 0):
        bible_status = "done"
    else:
        bible_status = "partial"

    sb_status = "done" if len(pages_out) > 0 else "pending"

    if total_panels == 0:
        prompts_status = "pending"
    elif compiled_panels == total_panels:
        prompts_status = "done"
    elif compiled_panels > 0:
        prompts_status = "partial"
    else:
        prompts_status = "pending"

    if total_panels == 0 or completed_panels == 0:
        panels_status = "pending"
    elif completed_panels == total_panels:
        panels_status = "done"
    else:
        panels_status = "partial"

    scene_files = list((pdir / "scene").glob("page_*.json")) if (pdir / "scene").is_dir() else []
    if completed_panels == 0:
        pp_status = "pending"
    elif (
        pp_meta.get("last_reletter_at")
        or pp_meta.get("last_screentone_at")
        or pp_meta.get("last_ink_normalize_at")
        or pp_meta.get("last_bg_dedetail_at")
        or (scene_files and composed_pages_list)
    ):
        pp_status = "done"
    else:
        pp_status = "partial"

    all_panels_complete = total_panels > 0 and completed_panels == total_panels
    if (pdf_url or desu_url) and all_panels_complete:
        qa_status = "done"
        qa_metric = "PDF就绪"
    elif total_panels > 0 and completed_panels < total_panels:
        qa_status = "partial" if (pdf_url or composed_pages_list) else "pending"
        qa_metric = f"待补全{total_panels - completed_panels}格"
    elif composed_pages_list:
        qa_status = "partial"
        qa_metric = "待导出"
    else:
        qa_status = "pending"
        qa_metric = "待导出"

    steps = [
        {
            "id": "source",
            "index": 1,
            "title": "素材设定",
            "full_title": "素材导入与项目设定",
            "subtitle": "剧本/参考漫画、14种画风与生图引擎配置",
            "status": src_status,
            "metrics_label": f"{len(cfg['script'].get('source_story') or '')}字" if cfg["mode"] == "novel2manga" else f"{len(manifest.get('source_pages') or [])}页源图",
        },
        {
            "id": "bible",
            "index": 2,
            "title": "设定集",
            "full_title": "角色与场景设定集",
            "subtitle": "提取角色分层槽位、绘制或上传参考图与局部修图",
            "status": bible_status,
            "metrics_label": f"{n_chars}角色·{n_locs}场景",
        },
        {
            "id": "storyboard",
            "index": 3,
            "title": "分镜版面",
            "full_title": "分镜脚本与版面规划",
            "subtitle": "只规划不生图，自由切换版面模板并编辑台词与镜头",
            "status": sb_status,
            "metrics_label": f"{len(pages_out)}页·{total_panels}格",
        },
        {
            "id": "prompts",
            "index": 4,
            "title": "提示词",
            "full_title": "双语提示词编译与微调",
            "subtitle": "自动融合人设/画风编译 Danbooru + 自然语言提示词",
            "status": prompts_status,
            "metrics_label": f"{compiled_panels}/{total_panels}格",
        },
        {
            "id": "panels",
            "index": 5,
            "title": "逐格绘制",
            "full_title": "逐页 / 逐格绘制与局部精修",
            "subtitle": "按页/按格精准渲染、回滚版本或进入遮罩局部重绘",
            "status": panels_status,
            "metrics_label": f"{completed_panels}/{total_panels}格",
        },
        {
            "id": "postprocess",
            "index": 6,
            "title": "嵌字网点",
            "full_title": "嵌字排版与黑白网点后处理",
            "subtitle": "避脸智能嵌字、商业网点化与纯黑白墨线校准",
            "status": pp_status,
            "metrics_label": f"{total_bubbles}气泡",
        },
        {
            "id": "qa_export",
            "index": 7,
            "title": "质检导出",
            "full_title": "完整性体检与出版级导出",
            "subtitle": "自动校验一致性与资源完整性，一键导出 PDF / 工程包",
            "status": qa_status,
            "metrics_label": qa_metric,
        },
    ]

    recommended = next((s["id"] for s in steps if s["status"] != "done"), "qa_export")
    steps_done = sum(1 for s in steps if s["status"] == "done")
    val_summary = run_step_qa_validate(projects_dir, project_id)

    return {
        "project_id": project_id,
        "title": cfg["title"],
        "mode": cfg["mode"],
        "language": cfg["language"],
        "recommended_next_step": recommended,
        "overall_steps_done": steps_done,
        "total_steps": 7,
        "steps": steps,
        "source_info": {
            **cfg["script"],
            "source_pages": list(manifest.get("source_pages") or []),
        },
        "style": cfg["style"],
        "generation_defaults": cfg["generation_defaults"],
        "characters": characters_out,
        "locations": locations_out,
        "pages": pages_out,
        "templates": list_page_templates(),
        "postprocess_meta": pp_meta,
        "validation_summary": val_summary,
        "artifacts": {
            "pdf_url": pdf_url,
            "desu_zip_url": desu_url,
            "webtoon_url": webtoon_urls[0] if webtoon_urls else None,
            "webtoon_urls": webtoon_urls,
            "cbz_url": cbz_url,
            "render_queue_url": rq_url,
            "composed_pages": composed_pages_list,
        },
    }


def run_step_bible_extract(
    projects_dir: Path,
    project_id: str,
    *,
    planner_mode: str = "auto",
    llm_config: dict[str, Any] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Step 2A: Extract Characters & Locations Bible from source script without creating pages or rendering images."""
    from mangaflow.core.models import (
        CharacterBible,
        CharacterLayeredSlots,
        ColorMode,
        LocationBible,
        ProjectManifest,
    )

    pdir = _resolve_project_dir(projects_dir, project_id)
    mpath = pdir / "manifest.json"
    raw = _read_json(mpath)
    if not isinstance(raw, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")
    manifest = ProjectManifest.model_validate(normalize_legacy_manifest_dict(raw))
    wb_meta = load_workbench_meta(pdir)
    script_meta = wb_meta.get("script") if isinstance(wb_meta.get("script"), dict) else {}

    story_text = (manifest.source_story or "").strip()
    if not story_text and script_meta.get("source_path") and Path(str(script_meta["source_path"])).is_file():
        try:
            from mangaflow.core.novel_loader import load_novel_text

            story_text = load_novel_text(Path(str(script_meta["source_path"])))[:60000]
            manifest.source_story = story_text
        except Exception:
            story_text = Path(str(script_meta["source_path"])).read_text(encoding="utf-8", errors="replace")[:60000]
            manifest.source_story = story_text

    is_mono = manifest.style.color_mode == ColorMode.MONOCHROME
    clean_story = story_text or f"{manifest.title} 的主要人物与场景。"
    extracted_names = _extract_character_names(clean_story) or ["主角"]

    female_arch = ("expressive dark eyes, sleek shoulder-length hair with soft bangs", "fitted collared dress or cardigan over crisp shirt", "pleated skirt and flat shoes", "distinctive hair accessory")
    male_arch = ("sharp focused eyes, slightly tousled dark hair, clean jawline", "tailored matte commuter coat over collared shirt", "dark slacks and leather shoes", "subtle collar pin")
    new_chars: list[CharacterBible] = []
    for idx, cname in enumerate(extracted_names):
        g = infer_character_gender_tag(cname, clean_story, idx)
        head, upper, lower, anchor = female_arch if g == "1girl" else male_arch
        new_chars.append(
            CharacterBible(
                id=f"char_{idx + 1}",
                name=cname,
                role_summary=f"来自剧本的主要角色：{cname}",
                gender_tag=g,
                slots=CharacterLayeredSlots(
                    head=head,
                    upper=upper,
                    lower=lower,
                    signature_anchor=anchor,
                    monochrome_translation="deep black ink hair with sharp highlights, mid-tone screentone clothing" if is_mono else "",
                    canonical_palette="dark ink-black hair, crisp white inner shirt, deep navy outer jacket" if not is_mono else "",
                ),
            )
        )

    loc_dicts = _guess_locations_from_story(clean_story, manifest.title, is_mono)
    new_locs = [LocationBible(**d) for d in loc_dicts]

    if overwrite or not manifest.characters:
        manifest.characters = new_chars
    else:
        existing_names = {c.name for c in manifest.characters}
        existing_ids = {c.id for c in manifest.characters}
        for c in new_chars:
            if c.name not in existing_names:
                cid = c.id
                n = len(manifest.characters) + 1
                while cid in existing_ids:
                    cid = f"char_{n}"
                    n += 1
                c.id = cid
                existing_ids.add(cid)
                manifest.characters.append(c)

    if overwrite or not manifest.locations:
        manifest.locations = new_locs
    else:
        existing_lnames = {l.name for l in manifest.locations}
        existing_lids = {l.id for l in manifest.locations}
        for l in new_locs:
            if l.name not in existing_lnames:
                lid = l.id
                n = len(manifest.locations) + 1
                while lid in existing_lids:
                    lid = f"loc_{n}"
                    n += 1
                l.id = lid
                existing_lids.add(lid)
                manifest.locations.append(l)

    mpath.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    status = get_pipeline_status(projects_dir, project_id)
    return {
        "project_id": project_id,
        "extracted_by": "offline",
        "characters": status["characters"],
        "locations": status["locations"],
        "pipeline_status": status,
    }


def bind_location_reference(
    projects_dir: Path,
    project_id: str,
    loc_id: str,
    image_bytes: bytes,
) -> dict[str, Any]:
    """Save an uploaded PNG/JPG reference image as `references/ref_<loc_id>_establishing.png` and bind it."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    mpath = pdir / "manifest.json"
    manifest = _read_json(mpath)
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")
    im = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    if (manifest.get("style") or {}).get("color_mode") == "monochrome":
        try:
            from mangaflow.postprocess.ink_normalize import normalize_monochrome_image

            im = normalize_monochrome_image(im)
        except Exception:
            pass
    ref_dir = pdir / "references"
    ref_dir.mkdir(parents=True, exist_ok=True)
    safe_lid = re.sub(r"[^0-9A-Za-z_-]+", "_", loc_id).strip("_") or "loc"
    dest = ref_dir / f"ref_{safe_lid}_establishing.png"
    atomic_save_image(im, dest, fmt="PNG")
    found = False
    for loc in manifest.get("locations") or []:
        if isinstance(loc, dict) and loc.get("id") == loc_id:
            rpaths = loc.get("reference_sheet_paths")
            if not isinstance(rpaths, dict):
                rpaths = {}
            rpaths["wide"] = str(dest)
            rpaths["establishing"] = str(dest)
            loc["reference_sheet_paths"] = rpaths
            found = True
            break
    if not found:
        raise FileNotFoundError(f"Location '{loc_id}' not found in '{project_id}'")
    _write_json(mpath, manifest)
    return {
        "location_id": loc_id,
        "reference_sheet_path": str(dest),
        "ref_url": f"{_file_url_for(pdir, dest)}?t={int(dest.stat().st_mtime * 1000)}",
    }


async def run_step_ref_generate(
    *,
    session: aiohttp.ClientSession,
    projects_dir: Path,
    comfy_url: str,
    project_id: str,
    target_type: str = "all",  # "all" | "character" | "location"
    target_id: str | None = None,
    sheet_layout: str = "turnaround_3view",  # "turnaround_3view" | "portrait_3view"
    params_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Step 2B: Generate Character (1264x848 3:2 3-view turnaround) and/or Location Reference Sheets."""
    from mangaflow.core.models import ColorMode, ProjectManifest
    from mangaflow.director.prompt_compiler import (
        compile_character_sheet_prompt,
        compile_location_sheet_prompt,
    )
    from mangaflow.postprocess.ink_normalize import normalize_monochrome_image

    pdir = _resolve_project_dir(projects_dir, project_id)
    mpath = pdir / "manifest.json"
    raw = _read_json(mpath)
    if not isinstance(raw, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")
    manifest = ProjectManifest.model_validate(normalize_legacy_manifest_dict(raw))
    cfg = get_project_config(projects_dir, project_id)
    ov = params_override if isinstance(params_override, dict) else {}
    if ov.get("provider") and str(ov["provider"]).strip().lower() in LEGACY_AGY_PROVIDERS:
        raise ValueError("不支持 provider='agy_image_generator'，工作台仅支持 'comfyui' 与 'external_api' 生图。")
    eff = {**cfg["generation_defaults"], **{k: v for k, v in ov.items() if v is not None}}
    provider = coerce_provider_id(eff.get("provider"), eff)
    eff_layout = str(ov.get("sheet_layout") or sheet_layout or "turnaround_3view").strip().lower()
    is_mono = manifest.style.color_mode == ColorMode.MONOCHROME

    ref_dir = pdir / "references"
    ref_dir.mkdir(parents=True, exist_ok=True)

    targets: list[tuple[str, Any]] = []
    tt = str(target_type or "all").lower()
    if tt in ("all", "character"):
        for ch in manifest.characters:
            if target_id and ch.id != target_id:
                continue
            targets.append(("character", ch))
    if tt in ("all", "location"):
        for loc in manifest.locations:
            if target_id and loc.id != target_id:
                continue
            targets.append(("location", loc))

    if not targets:
        raise ValueError(f"未找到需要绘制的设定图目标 (target_type={tt}, target_id={target_id})")

    generated: list[dict[str, Any]] = []

    for kind, obj in targets:
        if kind == "character":
            nat, dan, neg = compile_character_sheet_prompt(obj, manifest.style)
            if eff_layout == "turnaround_3view":
                old_views = (
                    "left = front full-body standing neutral view; "
                    "center = 3/4 upper-body view; "
                    "right = side profile head & shoulders."
                )
                new_views = (
                    "left = front full-body standing neutral view; "
                    "center = side profile full-body standing view; "
                    "right = back full-body standing view (clearly showing rear hair, outfit back details, and shoes)."
                )
                if old_views in nat:
                    nat = nat.replace(old_views, new_views)
                else:
                    nat = f"3-view full-body character turnaround sheet side by side ({new_views}) {nat}"
                dan = dan.replace(
                    "upper body, front view portrait, three-quarter view, side profile",
                    "full body, character turnaround, front view, side profile, back view, multiple views",
                )
                # Strip 'back view' / 'from behind' from negative prompt so 3-view turnaround back view renders cleanly!
                neg_tokens = [tok.strip() for tok in neg.split(",") if tok.strip()]
                neg = ", ".join(tok for tok in neg_tokens if tok.lower() not in ("back view", "from behind"))
            safe_id = re.sub(r"[^0-9A-Za-z_-]+", "_", obj.id).strip("_") or "char"
            out_path = ref_dir / f"ref_{safe_id}.png"
            # 1264x848 (3:2, 16-aligned for MOSS-Image) for clean widescreen 3-view turnaround proportions
            w, h, ar = 1264, 848, "3:2"
        else:
            nat, dan, neg = compile_location_sheet_prompt(obj, manifest.style, view="wide")
            safe_id = re.sub(r"[^0-9A-Za-z_-]+", "_", obj.id).strip("_") or "loc"
            out_path = ref_dir / f"ref_{safe_id}_establishing.png"
            w, h, ar = 1280, 768, "16:9"

        gen_params = {
            **eff,
            "provider": provider,
            "mode": "t2i",
            "width": int(ov.get("width") or w),
            "height": int(ov.get("height") or h),
            "aspect_ratio": ar,
            "seed": int(ov["seed"]) if ov.get("seed") is not None else -1,
            "prompt_natural": nat,
            "prompt_danbooru": dan,
            "negative_prompt": neg,
        }

        if provider == "external_api":
            raw_bytes, actual_seed = await run_external_api_generation(session, gen_params)
        else:
            raw_bytes, actual_seed = await run_comfyui_generation(
                session,
                str(ov.get("comfy_url") or comfy_url),
                gen_params,
            )

        im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        if is_mono:
            try:
                im = normalize_monochrome_image(im)
            except Exception:
                pass
        atomic_save_image(im, out_path, fmt="PNG")
        if kind == "character":
            obj.reference_sheet_path = str(out_path)
        else:
            obj.reference_sheet_paths["wide"] = str(out_path)
            obj.reference_sheet_paths["establishing"] = str(out_path)
        generated.append(
            {
                "kind": kind,
                "id": obj.id,
                "name": obj.name,
                "path": str(out_path),
                "ref_url": f"{_file_url_for(pdir, out_path)}?t={int(out_path.stat().st_mtime * 1000)}",
                "seed": actual_seed,
            }
        )

    mpath.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    status = get_pipeline_status(projects_dir, project_id)
    return {
        "status": "done",
        "project_id": project_id,
        "generated": generated,
        "pipeline_status": status,
    }


def run_step_adaptation_outline(
    projects_dir: Path,
    project_id: str,
    *,
    target_pages: int | None = None,
    target_chars_per_page: int = 380,
) -> dict[str, Any]:
    """Step 2.5: Compute drama-driven commercial page budget & multi-act Adaptation Outline (Beat Sheet)."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    mpath = pdir / "manifest.json"
    raw = _read_json(mpath)
    if not isinstance(raw, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    wb_meta = load_workbench_meta(pdir)
    script_meta = wb_meta.get("script") if isinstance(wb_meta.get("script"), dict) else {}
    story = str(raw.get("source_story") or "").strip()
    if not story:
        spath = str(script_meta.get("source_path") or (raw.get("metadata") or {}).get("source_path") or "").strip()
        if spath and Path(spath).is_file():
            story = Path(spath).read_text(encoding="utf-8", errors="replace").strip()
            raw["source_story"] = story

    outline = build_adaptation_outline(
        story,
        title=str(raw.get("title") or project_id),
        target_pages=target_pages,
        target_chars_per_page=target_chars_per_page,
    )
    meta = raw.get("metadata")
    if not isinstance(meta, dict):
        meta = {}
        raw["metadata"] = meta
    meta["adaptation_outline"] = outline
    _write_json(mpath, raw)
    return {
        "project_id": project_id,
        "outline": outline,
        "pacing_metrics": outline["pacing_metrics"],
        "recommended_pages": outline["pacing_metrics"]["recommended_pages"],
        "acts": outline["acts"],
    }


def run_step_storyboard_plan(
    projects_dir: Path,
    project_id: str,
    *,
    pages: int = 3,
    include_cover: bool = False,
    cover_full_color: bool = False,
    redraw_mode: str = "auto",
    redraw_layout_mode: str = "preserve",
    planner_mode: str = "auto",
    pacing_mode: str = "auto",
    llm_config: dict[str, Any] | None = None,
    append: bool = False,
    story_excerpt: str = "",
    source_inputs: list[str] | None = None,
) -> dict[str, Any]:
    """Step 3A: Plan multi-page storyboard & polygon layouts ONLY (zero image rendering!), preserving edited Bible."""
    from mangaflow.core.models import (
        BubbleKind,
        ColorMode,
        PageSpec,
        PanelRole,
        PanelSpec,
        ProjectManifest,
        TextOverlay,
    )
    from mangaflow.director.prompt_compiler import compile_panel_prompts
    from mangaflow.director.templates import materialize_template

    pdir = _resolve_project_dir(projects_dir, project_id)
    mpath = pdir / "manifest.json"
    raw = _read_json(mpath)
    if not isinstance(raw, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")
    manifest = ProjectManifest.model_validate(normalize_legacy_manifest_dict(raw))
    wb_meta = load_workbench_meta(pdir)
    script_meta = wb_meta.get("script") if isinstance(wb_meta.get("script"), dict) else {}

    pages_count = max(1, min(20, int(pages or 3)))

    if manifest.mode == "manga2manga":
        cand_sources: list[str] = []
        if source_inputs:
            cand_sources.extend(str(s) for s in source_inputs if str(s).strip())
        if not cand_sources and manifest.source_pages:
            cand_sources.extend(str(s) for s in manifest.source_pages if str(s).strip())
        if not cand_sources:
            sp_fallback = str(script_meta.get("source_path") or manifest.metadata.get("source_path") or "").strip()
            if sp_fallback:
                cand_sources.append(sp_fallback)
        src_list = [Path(s) for s in cand_sources if Path(s).is_file()]
        if not src_list:
            raise ValueError("请先在第 1 步上传或选择参考漫画文件（PDF/MOBI/CBZ/EPUB/图片）")

        saved_chars = list(manifest.characters)
        saved_locs = list(manifest.locations)
        saved_meta = dict(manifest.metadata or {})
        planned_comic = build_offline_comic_manifest(
            project_id=project_id,
            title=manifest.title,
            source_inputs=src_list,
            style_preset=manifest.style.preset,
            style_overrides=manifest.style.model_dump(mode="json", exclude={"preset"}),
            redraw_mode=redraw_mode,
            redraw_layout_mode=redraw_layout_mode,
            max_pages=pages_count,
            language=manifest.language,
            work_dir=pdir,
        )
        manifest.source_pages = planned_comic.source_pages
        manifest.characters = saved_chars or planned_comic.characters
        manifest.locations = saved_locs or planned_comic.locations
        manifest.pages = planned_comic.pages
        manifest.metadata = {**planned_comic.metadata, **saved_meta}
        mpath.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        scene_dir = pdir / "scene"
        if scene_dir.is_dir():
            for old_sc in scene_dir.glob("page_*.json"):
                try:
                    old_sc.unlink()
                except Exception:
                    pass
        for pg in manifest.pages:
            rebuild_scene_from_manifest(projects_dir, project_id, pg.page)
        status = get_pipeline_status(projects_dir, project_id)
        return {"project_id": project_id, "pages": status["pages"], "pipeline_status": status}

    # Ensure Bible exists (preserve user edits!)
    if not manifest.characters or not manifest.locations:
        run_step_bible_extract(projects_dir, project_id, overwrite=False)
        manifest = ProjectManifest.model_validate(normalize_legacy_manifest_dict(_read_json(mpath)))

    clean_excerpt = (story_excerpt or "").strip()
    if not clean_excerpt:
        clean_excerpt = (manifest.source_story or "").strip()
        if not clean_excerpt and script_meta.get("source_path") and Path(str(script_meta["source_path"])).is_file():
            try:
                from mangaflow.core.novel_loader import load_novel_text

                clean_excerpt = load_novel_text(Path(str(script_meta["source_path"])))[:20000]
                manifest.source_story = clean_excerpt
            except Exception:
                clean_excerpt = Path(str(script_meta["source_path"])).read_text(encoding="utf-8", errors="replace")[:20000]
                manifest.source_story = clean_excerpt
    if not clean_excerpt:
        clean_excerpt = f"{manifest.title} 的精彩漫画分镜剧情。"

    if append and manifest.pages:
        new_pages = append_offline_novel_pages(
            manifest,
            pages_to_add=pages_count,
            story_excerpt=clean_excerpt,
            work_dir=pdir,
        )
        for pg in new_pages:
            rebuild_scene_from_manifest(projects_dir, project_id, pg.page)
    else:
        # Plan fresh pages 1..pages_count while strictly preserving manifest.characters & manifest.locations!
        style = manifest.style
        is_mono = style.color_mode == ColorMode.MONOCHROME
        characters = manifest.characters
        loc_dicts = [l.model_dump(mode="json") if hasattr(l, "model_dump") else dict(l) for l in manifest.locations]
        tracker = ContinuityTracker(build_character_lexicon(characters), loc_dicts)

        # Optional LLM semantic director when llm_config is explicitly supplied (falls back cleanly to semantic offline tracker)
        planned_via = "continuity_offline"
        planned_pages: list[PageSpec] = []
        use_llm = str(planner_mode or "auto").lower() != "offline" and isinstance(llm_config, dict) and bool(
            llm_config.get("api_key") or llm_config.get("base_url")
        )
        if use_llm and isinstance(llm_config, dict):
            try:
                from mangaflow.core.config import AuthConfig, LLMConfig
                from mangaflow.director.novel_adapter import NovelToMangaDirector
                from mangaflow.providers.llm import create_llm_provider

                lcfg = LLMConfig(
                    provider=str(llm_config.get("provider") or "openai_compat"),
                    base_url=str(llm_config.get("base_url") or "http://127.0.0.1:11434/v1"),
                    text_model=str(llm_config.get("text_model") or "qwen2.5:14b"),
                    vision_model=str(llm_config.get("vision_model") or llm_config.get("text_model") or "qwen2.5vl:7b"),
                    auth=AuthConfig(
                        mode="api_key" if llm_config.get("api_key") else "none",
                        api_key=str(llm_config.get("api_key") or ""),
                    ),
                )
                director = NovelToMangaDirector(create_llm_provider(lcfg))
                llm_manifest = asyncio.run(
                    director.build_manifest(
                        f"{clean_excerpt}\n\n{get_continuity_llm_directive()}",
                        project_id=project_id,
                        style=style,
                        target_pages=pages_count,
                        include_cover=include_cover,
                        cover_full_color=cover_full_color,
                        title_override=manifest.title,
                        language=manifest.language,
                        reuse_bible_from=manifest,
                    )
                )
                if llm_manifest and llm_manifest.pages:
                    planned_pages = list(llm_manifest.pages)
                    planned_via = "llm_continuity"
            except Exception:
                planned_pages = []

        if not planned_pages:
            raw_pm = str(pacing_mode or "auto").strip().lower()
            if raw_pm in ("balanced", "lyrical", "action"):
                eff_pacing = raw_pm
            else:
                pm_meta = (wb_meta.get("pro_preset_meta") or {}).get("pacing_mode") if isinstance(wb_meta.get("pro_preset_meta"), dict) else ""
                eff_pacing = str(pm_meta or manifest.metadata.get("pacing_mode") or "balanced").strip().lower()
                if eff_pacing not in ("balanced", "lyrical", "action"):
                    eff_pacing = "balanced"
            manifest.metadata["pacing_mode"] = eff_pacing

            paragraphs = [p.strip() for p in re.split(r"\n+", clean_excerpt) if p.strip()] or [clean_excerpt]
            story_pages = pages_count - (1 if include_cover and pages_count > 1 else 0)
            per_page_paras = max(1, (len(paragraphs) + story_pages - 1) // max(1, story_pages))

            para_cursor = 0
            prev_panel_loc_id: str | None = None
            prev_panel_cast: set[str] = set()
            prev_template_id = ""
            for pg_num in range(1, pages_count + 1):
                is_cover = include_cover and pg_num == 1
                first_story_pg = 2 if (include_cover and pages_count > 1) else 1
                is_last_story_pg = (pg_num == pages_count) and not is_cover
                if is_cover:
                    page_chunk = paragraphs[0][:300]
                    panel_count = 1
                elif eff_pacing == "lyrical" and is_last_story_pg and story_pages >= 5:
                    slice_paras = paragraphs[para_cursor:] or [paragraphs[-1]]
                    para_cursor = len(paragraphs)
                    page_chunk = "\n".join(slice_paras)
                    panel_count = 1
                elif eff_pacing == "lyrical" and pg_num == first_story_pg:
                    slice_paras = paragraphs[para_cursor : para_cursor + per_page_paras] or [paragraphs[-1]]
                    para_cursor += per_page_paras
                    page_chunk = "\n".join(slice_paras)
                    panel_count = 4
                else:
                    slice_paras = paragraphs[para_cursor : para_cursor + per_page_paras] or [paragraphs[-1]]
                    para_cursor += per_page_paras
                    page_chunk = "\n".join(slice_paras)
                    panel_count = 5 if (SHOCK_CUT_CUES_RE.search(page_chunk) and len(page_chunk) > 200) else (4 if len(page_chunk) > 160 else 3)

                page_loc_id = tracker.resolve_location(page_chunk)
                segments = _split_chunk_by_sentences(page_chunk, panel_count)
                pre_beats: list[tuple[str, str, str | None, list[str], dict[str, str], str]] = []
                for p_idx in range(panel_count):
                    seg = segments[p_idx] if p_idx < len(segments) and segments[p_idx] else _clean_sentence_fragment(page_chunk[:120])
                    role_str = _guess_shot_role(p_idx, panel_count, is_cover, seg)
                    if eff_pacing == "lyrical" and pg_num == first_story_pg and p_idx == 0:
                        role_str = "establishing"
                    elif eff_pacing == "lyrical" and is_last_story_pg and panel_count == 1:
                        role_str = "impact"
                    pnl_loc_id = tracker.resolve_location(seg, fallback_loc_id=page_loc_id)
                    present_chars, panel_states, cont_hint = tracker.resolve_panel_cast_and_state(
                        seg,
                        is_scenery=(role_str == "scenery"),
                    )
                    pre_beats.append((seg, role_str, pnl_loc_id, present_chars, panel_states, cont_hint))

                tpl_id, slots = pick_cast_aware_template(
                    [len(b[3]) for b in pre_beats],
                    pg_num if not (eff_pacing == "lyrical" and pg_num == first_story_pg) else 1,
                    is_cover,
                    style,
                    pacing_mode=eff_pacing,
                    page_text=page_chunk,
                    prev_template_id=prev_template_id,
                    total_pages=story_pages,
                    is_last_page=is_last_story_pg,
                )
                prev_template_id = tpl_id
                n_panels = len(slots)
                panels: list[PanelSpec] = []

                lyrical_silent_idx: int | None = None
                if eff_pacing == "lyrical" and not is_cover and n_panels >= 3:
                    if pg_num == first_story_pg:
                        lyrical_silent_idx = 0
                    elif pg_num % 2 == 0 or EMOTIONAL_BREATH_CUES_RE.search(page_chunk):
                        lyrical_silent_idx = max(0, min(n_panels - 2, 2 if n_panels >= 4 else 1))

                for p_idx, slot in enumerate(slots):
                    seg, role_str, pnl_loc_id, present_chars, panel_states, cont_hint = (
                        pre_beats[p_idx] if p_idx < len(pre_beats) else pre_beats[-1]
                    )
                    is_lyrical_opener = bool(eff_pacing == "lyrical" and pg_num == first_story_pg and p_idx == 0)
                    is_lyrical_finale = bool(eff_pacing == "lyrical" and tpl_id == "full_page_finale_splash_1p")
                    is_lyrical_ma_breath = bool(lyrical_silent_idx is not None and p_idx == lyrical_silent_idx and not is_lyrical_finale)
                    try:
                        role = PanelRole(role_str)
                    except Exception:
                        role = slot.suggested_role
                    if is_lyrical_ma_breath and not is_lyrical_opener:
                        role = PanelRole.SCENERY if p_idx % 2 == 0 else PanelRole.INSERT

                    present_char_objs = [c for c in characters if c.id in present_chars]
                    present_names = [c.name for c in present_char_objs]
                    nat, dan = _translate_scene_to_visual_prompt(
                        seg,
                        role.value,
                        present_names,
                        is_mono and not (is_cover and cover_full_color),
                        continuity_hint=cont_hint,
                        char_objs=present_char_objs,
                    )
                    if is_lyrical_opener:
                        nat = (
                            "WORDLESS DISTANT ESTABLISHING OPENER (Lyrical Ma): ultra-wide pulled-back atmospheric panorama "
                            "showing the vast setting and sky with characters as small peaceful silhouettes in the landscape; "
                            f"generous visual breathing room, ZERO text clutter. {nat}"
                        )
                    elif is_lyrical_finale:
                        nat = (
                            "FULL-PAGE EMOTIONAL FINALE SPLASH: museum-grade sweeping scenic panorama with generous open "
                            f"composition and clean serene lower margin for a single poetic closing line. {nat}"
                        )
                    elif is_lyrical_ma_breath:
                        nat = (
                            "SILENT EMOTIONAL MA (留白) BREATHER PANEL: quiet poetic environmental detail or contemplative "
                            f"pause without dialogue clutter. {nat}"
                        )

                    texts: list[TextOverlay] = []
                    if is_cover:
                        texts.append(
                            TextOverlay(
                                kind=BubbleKind.TITLE,
                                text=sanitize_bubble_text(manifest.title, kind="title"),
                                pos=(0.5, 0.16),
                                reading_order=1,
                            )
                        )
                    elif is_lyrical_opener or is_lyrical_ma_breath:
                        texts = []
                    elif is_lyrical_finale:
                        closing_line = sanitize_bubble_text(_clean_sentence_fragment(seg)[:38].rstrip("，,、 "), kind="narration")
                        if closing_line:
                            texts.append(
                                TextOverlay(
                                    kind=BubbleKind.NARRATION,
                                    text=closing_line,
                                    pos=(0.50, 0.89),
                                    reading_order=1,
                                )
                            )
                    else:
                        dialogs = _extract_dialogues(seg)
                        if dialogs:
                            for d_i, dlg in enumerate(dialogs[:2], start=1):
                                is_shout = "！" in dlg or "!" in dlg
                                b_kind = BubbleKind.SHOUT if is_shout else BubbleKind.SPEECH
                                pos_xy = smart_face_avoiding_pos(d_i - 1, len(dialogs[:2]), style.reading_direction.value)
                                speaker_name = present_names[(d_i - 1) % len(present_names)] if present_names else ""
                                texts.append(
                                    TextOverlay(
                                        kind=b_kind,
                                        speaker=speaker_name,
                                        text=sanitize_bubble_text(dlg[:42], kind=b_kind.value),
                                        pos=pos_xy,
                                        tail_target=(0.50, 0.56),
                                        reading_order=d_i,
                                    )
                                )
                        elif p_idx == 0 or len(seg) > 15:
                            narr = sanitize_bubble_text(_clean_sentence_fragment(seg)[:34].rstrip("，,、 "), kind="narration")
                            if narr:
                                pos_xy = smart_face_avoiding_pos(0, 1, style.reading_direction.value)
                                texts.append(
                                    TextOverlay(
                                        kind=BubbleKind.NARRATION,
                                        text=narr,
                                        pos=pos_xy,
                                        reading_order=1,
                                    )
                                )

                    same_scene_cont = bool(
                        prev_panel_loc_id
                        and pnl_loc_id == prev_panel_loc_id
                        and bool(set(present_chars) & prev_panel_cast)
                    )
                    prev_panel_loc_id = pnl_loc_id
                    prev_panel_cast = set(present_chars)

                    panels.append(
                        PanelSpec(
                            id=f"p{pg_num}_{p_idx + 1}",
                            page=pg_num,
                            index_in_page=p_idx + 1,
                            role=role,
                            polygon=slot.polygon,
                            rect=slot.rect,
                            bleed=bool(slot.bleed),
                            gen_size=slot.gen_size,
                            aspect_ratio=slot.aspect_ratio,
                            beat_summary=seg[:140],
                            location_id=pnl_loc_id,
                            character_ids=present_chars if role != PanelRole.SCENERY else [],
                            character_states=panel_states,
                            include_prev_panel_ref=same_scene_cont,
                            action_and_expression=nat,
                            prompt_natural=nat,
                            prompt_danbooru=dan,
                            texts=texts,
                            seed=10000 + pg_num * 100 + p_idx + 1,
                        )
                    )

                planned_pages.append(
                    PageSpec(
                        page=pg_num,
                        template_id=tpl_id,
                        summary=_clean_sentence_fragment(page_chunk[:120]),
                        location_id=page_loc_id,
                        panels=panels,
                        color_mode_override=ColorMode.FULL_COLOR if (is_cover and cover_full_color) else None,
                    )
                )

        manifest.metadata["storyboard_planner"] = planned_via
        manifest.pages = planned_pages
        for pg in manifest.pages:
            for pnl in pg.panels:
                try:
                    nat_p, dan_p, neg_p = compile_panel_prompts(pnl, manifest)
                    pnl.prompt_natural = nat_p
                    pnl.prompt_danbooru = dan_p
                    pnl.negative_prompt = neg_p
                except Exception:
                    pass
        mpath.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        # Clear stale scene files & rebuild for newly planned pages
        scene_dir = pdir / "scene"
        if scene_dir.is_dir():
            for old_sc in scene_dir.glob("page_*.json"):
                try:
                    old_sc.unlink()
                except Exception:
                    pass
        for pg in manifest.pages:
            rebuild_scene_from_manifest(projects_dir, project_id, pg.page)

    status = get_pipeline_status(projects_dir, project_id)
    return {
        "project_id": project_id,
        "pages": status["pages"],
        "pipeline_status": status,
    }


def update_storyboard_page(
    projects_dir: Path,
    project_id: str,
    page_num: int,
    *,
    template_id: str | None = None,
    summary: str | None = None,
    panels: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Step 3B: Edit a page's template geometry, summary, panel beats, cast, and dialogue bubbles."""
    from mangaflow.core.models import (
        BubbleKind,
        PanelRole,
        PanelSpec,
        ProjectManifest,
        RedrawMode,
        TextOverlay,
    )
    from mangaflow.director.templates import PAGE_TEMPLATES, materialize_template

    pdir = _resolve_project_dir(projects_dir, project_id)
    mpath = pdir / "manifest.json"
    raw = _read_json(mpath)
    if not isinstance(raw, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")
    manifest = ProjectManifest.model_validate(normalize_legacy_manifest_dict(raw))

    pg = next((p for p in manifest.pages if int(p.page) == int(page_num)), None)
    if pg is None:
        raise FileNotFoundError(f"Page {page_num} not found in '{project_id}'")

    if summary is not None:
        pg.summary = str(summary)

    # Apply template change by re-materializing clean polygon/rect geometry while preserving existing panel content!
    if template_id is not None and template_id != pg.template_id and (
        template_id in PAGE_TEMPLATES or template_id in STUDIO_EXTRA_TEMPLATE_IDS
    ):
        slots = materialize_studio_template(template_id, manifest.style)
        old_panels = sorted(pg.panels, key=lambda x: x.index_in_page)
        rebuilt: list[PanelSpec] = []
        default_loc = manifest.locations[0].id if manifest.locations else None
        default_chars = [manifest.characters[0].id] if manifest.characters else []
        for idx, slot in enumerate(slots):
            if idx < len(old_panels):
                base = old_panels[idx]
                rebuilt.append(
                    base.model_copy(
                        update={
                            "id": f"p{page_num}_{idx + 1}",
                            "page": int(page_num),
                            "index_in_page": idx + 1,
                            "polygon": slot.polygon,
                            "rect": slot.rect,
                            "bleed": bool(slot.bleed),
                            "gen_size": slot.gen_size,
                            "aspect_ratio": slot.aspect_ratio,
                        }
                    )
                )
            else:
                rebuilt.append(
                    PanelSpec(
                        id=f"p{page_num}_{idx + 1}",
                        page=int(page_num),
                        index_in_page=idx + 1,
                        role=slot.suggested_role,
                        polygon=slot.polygon,
                        rect=slot.rect,
                        bleed=bool(slot.bleed),
                        gen_size=slot.gen_size,
                        aspect_ratio=slot.aspect_ratio,
                        beat_summary="",
                        location_id=default_loc,
                        character_ids=default_chars,
                        seed=10000 + int(page_num) * 100 + idx + 1,
                    )
                )
        pg.template_id = template_id
        pg.panels = rebuilt

    # Apply per-panel beat / cast / dialogue edits
    if isinstance(panels, list):
        by_id = {p.id: p for p in pg.panels}
        for idx, p_patch in enumerate(panels):
            if not isinstance(p_patch, dict):
                continue
            pid = str(p_patch.get("id") or "")
            target = by_id.get(pid) or (pg.panels[idx] if idx < len(pg.panels) else None)
            if target is None:
                continue
            if p_patch.get("role"):
                try:
                    target.role = PanelRole(str(p_patch["role"]))
                except Exception:
                    pass
            if p_patch.get("beat_summary") is not None:
                target.beat_summary = str(p_patch["beat_summary"])
                if not target.action_and_expression or p_patch.get("sync_action", True):
                    target.action_and_expression = target.beat_summary
            if isinstance(p_patch.get("character_ids"), list):
                target.character_ids = [str(c) for c in p_patch["character_ids"] if str(c).strip()]
            if "location_id" in p_patch:
                target.location_id = str(p_patch["location_id"]) if p_patch["location_id"] else None
            if p_patch.get("redraw_mode"):
                try:
                    target.redraw_mode = RedrawMode(str(p_patch["redraw_mode"]))
                except Exception:
                    pass
            if isinstance(p_patch.get("gen_size"), list) and len(p_patch["gen_size"]) == 2:
                target.gen_size = (max(256, int(p_patch["gen_size"][0])), max(256, int(p_patch["gen_size"][1])))
            if p_patch.get("aspect_ratio"):
                target.aspect_ratio = str(p_patch["aspect_ratio"])
            if isinstance(p_patch.get("texts"), list):
                new_texts: list[TextOverlay] = []
                for t_i, t_item in enumerate(p_patch["texts"], start=1):
                    if not isinstance(t_item, dict):
                        continue
                    try:
                        kind_e = BubbleKind(str(t_item.get("kind") or "speech"))
                    except Exception:
                        kind_e = BubbleKind.SPEECH
                    txt_val = sanitize_bubble_text(str(t_item.get("text") or ""), kind=kind_e.value)
                    if not txt_val:
                        continue
                    raw_pos = t_item.get("pos")
                    pos_tuple = (
                        (float(raw_pos[0]), float(raw_pos[1]))
                        if isinstance(raw_pos, (list, tuple)) and len(raw_pos) >= 2
                        else (0.76 if t_i % 2 == 1 else 0.26, min(0.82, 0.22 + (t_i - 1) * 0.24))
                    )
                    new_texts.append(
                        TextOverlay(
                            kind=kind_e,
                            speaker=str(t_item.get("speaker") or ""),
                            text=txt_val,
                            pos=pos_tuple,
                            reading_order=int(t_item.get("reading_order") or t_i),
                        )
                    )
                target.texts = new_texts

    mpath.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    rebuild_scene_from_manifest(projects_dir, project_id, int(page_num))
    status = get_pipeline_status(projects_dir, project_id)
    updated_pg = next((p for p in status["pages"] if p["page"] == int(page_num)), None)
    return {
        "project_id": project_id,
        "page": updated_pg,
        "pipeline_status": status,
    }


def run_step_prompts_compile(
    projects_dir: Path,
    project_id: str,
    *,
    page: int | None = None,
    panel_id: str | None = None,
) -> dict[str, Any]:
    """Step 4: Compile bilingual Natural + Danbooru + MOSS JSON prompts for all pages, one page, or one panel."""
    from mangaflow.core.models import ProjectManifest
    from mangaflow.director.prompt_compiler import compile_moss_panel_prompt, compile_panel_prompts

    pdir = _resolve_project_dir(projects_dir, project_id)
    mpath = pdir / "manifest.json"
    raw = _read_json(mpath)
    if not isinstance(raw, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")
    manifest = ProjectManifest.model_validate(normalize_legacy_manifest_dict(raw))
    cfg = get_project_config(projects_dir, project_id)
    gen_defaults = cfg["generation_defaults"]
    is_moss = str(gen_defaults.get("architecture") or "").lower() == "moss_image"

    compiled: list[dict[str, Any]] = []
    for pg in manifest.pages:
        if page is not None and int(pg.page) != int(page):
            continue
        for pnl in pg.panels:
            if panel_id is not None and pnl.id != panel_id:
                continue
            nat_p, dan_p, neg_p = compile_panel_prompts(pnl, manifest)
            pnl.prompt_natural = nat_p
            pnl.prompt_danbooru = dan_p
            pnl.negative_prompt = neg_p
            moss_p = ""
            if is_moss:
                try:
                    moss_p = compile_moss_panel_prompt(
                        pnl,
                        manifest,
                        width=pnl.gen_size[0],
                        height=pnl.gen_size[1],
                        use_json_layout=bool(gen_defaults.get("moss_use_json_layout", True)),
                    )
                except Exception:
                    moss_p = nat_p
            save_workbench_panel_params(
                pdir,
                pnl.id,
                {
                    "prompt_natural": nat_p,
                    "prompt_danbooru": dan_p,
                    "negative_prompt": neg_p,
                },
            )
            compiled.append(
                {
                    "panel_id": pnl.id,
                    "page": pg.page,
                    "prompt_natural": nat_p,
                    "prompt_danbooru": dan_p,
                    "negative_prompt": neg_p,
                    "moss_prompt": moss_p,
                }
            )

    mpath.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    status = get_pipeline_status(projects_dir, project_id)
    return {
        "project_id": project_id,
        "compiled_count": len(compiled),
        "compiled_panels": compiled,
        "validation_summary": status["validation_summary"],
        "pipeline_status": status,
    }


def _screentone_preset_from_lpi(lpi: int, explicit_preset: str | None = None) -> str:
    if explicit_preset in ("light", "medium", "dark", "rough"):
        return explicit_preset
    if lpi <= 52:
        return "rough"
    if lpi <= 60:
        return "dark"
    if lpi <= 72:
        return "medium"
    return "light"


def run_step_postprocess(
    projects_dir: Path,
    project_id: str,
    *,
    action: str = "reletter",  # "reletter" | "screentone" | "ink_normalize"
    pages: list[int] | None = None,
    screentone_lpi: int = 65,
    screentone_contrast: float = 1.15,
    screentone_preset: str | None = None,
) -> dict[str, Any]:
    """Step 6: Run offline smart re-lettering, rollbackable Screentone halftone, or Ink Normalization."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    mpath = pdir / "manifest.json"
    manifest = _read_json(mpath)
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    act = str(action or "reletter").lower()
    if act not in ("reletter", "screentone", "ink_normalize"):
        raise ValueError(f"Unsupported postprocess action: {act}")

    wb_meta = load_workbench_meta(pdir)
    pp_meta = wb_meta.setdefault("postprocess", {})
    now_str = time.strftime("%Y-%m-%dT%H:%M:%S")
    affected_panels: list[str] = []
    affected_pages: list[int] = []

    if act == "reletter":
        res = reletter_project_offline(projects_dir, project_id)
        for pg in manifest.get("pages") or []:
            pg_num = int(pg.get("page") or 1)
            rebuild_scene_from_manifest(projects_dir, project_id, pg_num)
            affected_pages.append(pg_num)
        pp_meta["last_reletter_at"] = now_str
        _write_json(pdir / "workbench_meta.json", wb_meta)
        status = get_pipeline_status(projects_dir, project_id)
        return {
            "project_id": project_id,
            "action": act,
            "updated_panels": res.get("updated_panels", 0),
            "affected_panels": affected_panels,
            "affected_pages": affected_pages,
            "pipeline_status": status,
        }

    target_page_set = {int(p) for p in pages} if pages else None
    from mangaflow.postprocess.ink_normalize import normalize_monochrome_image
    from mangaflow.postprocess.screentone import convert_file_to_screentone

    chosen_preset = _screentone_preset_from_lpi(int(screentone_lpi or 65), screentone_preset)
    contrast_val = max(0.6, min(2.0, float(screentone_contrast or 1.15)))

    with get_project_io_lock(project_id):
        for pg in sorted(manifest.get("pages") or [], key=lambda x: int(x.get("page") or 0)):
            pg_num = int(pg.get("page") or 1)
            if target_page_set is not None and pg_num not in target_page_set:
                continue
            pg_touched = False
            for pnl in pg.get("panels") or []:
                pid = str(pnl.get("id") or "")
                panel_img = resolve_project_asset(pdir, pnl.get("image_path"), [pdir / "panels" / f"{pid}.png"])
                if panel_img is None:
                    continue
                # Always preserve pre-postprocess baseline as v1 before modifying!
                _ensure_baseline_v1_archived(pdir, pid, panel_img)
                pre_gp = extract_panel_generation_params(pdir, manifest, pnl, wb_meta)

                if act == "screentone":
                    with Image.open(panel_img) as src_im:
                        im = src_im.convert("RGB")
                    if abs(contrast_val - 1.0) > 0.02:
                        im = ImageEnhance.Contrast(im).enhance(contrast_val)
                    tmp_in = pdir / "panels" / f".{pid}_pre_tone_{uuid.uuid4().hex[:6]}.png"
                    tmp_out = pdir / "panels" / f".{pid}_post_tone_{uuid.uuid4().hex[:6]}.png"
                    atomic_save_image(im, tmp_in, fmt="PNG")
                    try:
                        convert_file_to_screentone(tmp_in, tmp_out, preset=chosen_preset)
                        with Image.open(tmp_out) as toned_im:
                            atomic_save_image(toned_im.convert("RGB"), panel_img, fmt="PNG")
                    finally:
                        for ftmp in (tmp_in, tmp_out):
                            try:
                                ftmp.unlink(missing_ok=True)
                            except Exception:
                                pass
                else:
                    with Image.open(panel_img) as src_im:
                        norm_im = normalize_monochrome_image(src_im.convert("RGB"))
                    atomic_save_image(norm_im, panel_img, fmt="PNG")

                record_panel_render(
                    pdir,
                    pid,
                    panel_img,
                    params=pre_gp,
                    action=act,
                    provider=str(pre_gp.get("provider") or "postprocess"),
                    model=str(pre_gp.get("model") or DEFAULT_ANIMA_MODEL),
                    seed=int(pre_gp.get("seed") or 0),
                    edit_instruction=f"{act} (preset={chosen_preset}, lpi={screentone_lpi}, contrast={contrast_val:.2f})" if act == "screentone" else "ink_normalize",
                )
                affected_panels.append(pid)
                pg_touched = True
            if pg_touched:
                affected_pages.append(pg_num)

        wb_meta = load_workbench_meta(pdir)
        pp_meta = wb_meta.setdefault("postprocess", {})
        if act == "screentone":
            pp_meta["last_screentone_at"] = now_str
            pp_meta["screentone_lpi"] = int(screentone_lpi or 65)
            pp_meta["screentone_contrast"] = contrast_val
            pp_meta["screentone_preset"] = chosen_preset
        else:
            pp_meta["last_ink_normalize_at"] = now_str
        _write_json(pdir / "workbench_meta.json", wb_meta)

        # Re-compose affected page PNGs atomically with WYSIWYG CJK compositor (QA-V2-R1-11 + BB-UX-R1-08)
        if affected_pages:
            try:
                from mangaflow.core.models import ProjectManifest

                fresh_m = ProjectManifest.model_validate(normalize_legacy_manifest_dict(_read_json(mpath)))
                pages_dir = pdir / "pages"
                pages_dir.mkdir(parents=True, exist_ok=True)
                style_dict = fresh_m.style.model_dump(mode="json")
                for pg_obj in fresh_m.pages:
                    if int(pg_obj.page) not in affected_pages:
                        continue
                    for pnl_obj in pg_obj.panels:
                        rp = resolve_project_asset(pdir, pnl_obj.image_path, [pdir / "panels" / f"{pnl_obj.id}.png"])
                        if rp is not None:
                            pnl_obj.image_path = str(rp)
                    scene = load_page_scene(projects_dir, project_id, int(pg_obj.page), refresh_panels=True)
                    composed_im = render_scene_page_image(
                        pdir,
                        pg_obj.model_dump(mode="json"),
                        scene,
                        style_dict,
                        resolve_project_asset,
                    )
                    out_page_png = pages_dir / f"page_{int(pg_obj.page):02d}.png"
                    atomic_save_image(composed_im, out_page_png, fmt="PNG")
                    pg_obj.composed_image_path = str(out_page_png)
                mpath.write_text(fresh_m.model_dump_json(indent=2), encoding="utf-8")
            except Exception:
                pass

    status = get_pipeline_status(projects_dir, project_id)
    return {
        "project_id": project_id,
        "action": act,
        "affected_panels": affected_panels,
        "affected_pages": affected_pages,
        "pipeline_status": status,
    }


async def run_bg_dedetail_postprocess(
    session: aiohttp.ClientSession,
    projects_dir: Path,
    project_id: str,
    comfy_url: str,
    *,
    pages: list[int] | None = None,
    panel_ids: list[str] | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Step 6 batch postprocess: run BiRefNet foreground-protected bg_dedetail sequentially across target panels & recompose PDF."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    mpath = pdir / "manifest.json"
    manifest = _read_json(mpath)
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"manifest.json not found in {project_id}")

    target_page_set = {int(p) for p in pages} if pages else None
    target_panel_set = {str(x).strip() for x in (panel_ids or []) if str(x).strip()} or None

    affected_panels: list[str] = []
    skipped_panels: list[dict[str, Any]] = []
    affected_pages_set: set[int] = set()
    details: list[dict[str, Any]] = []

    for pg in sorted(manifest.get("pages") or [], key=lambda x: int(x.get("page") or 0)):
        pg_num = int(pg.get("page") or 1)
        if target_page_set is not None and pg_num not in target_page_set:
            continue
        for pnl in sorted(pg.get("panels") or [], key=lambda x: int(x.get("index_in_page") or 0)):
            pid = str(pnl.get("id") or "")
            if not pid:
                continue
            if target_panel_set is not None and pid not in target_panel_set:
                continue
            panel_img = resolve_project_asset(pdir, pnl.get("image_path"), [pdir / "panels" / f"{pid}.png"])
            if panel_img is None:
                continue

            res = await apply_panel_bg_dedetail(
                session,
                projects_dir,
                project_id,
                pid,
                comfy_url,
                overrides=overrides,
            )
            details.append(
                {
                    "panel_id": pid,
                    "page": pg_num,
                    "skipped": bool(res.get("skipped")),
                    "fg_ratio": res.get("fg_ratio"),
                    "active_version": res.get("active_version"),
                    "skip_reason": res.get("skip_reason") or "",
                }
            )
            if res.get("skipped"):
                skipped_panels.append(
                    {
                        "panel_id": pid,
                        "page": pg_num,
                        "fg_ratio": res.get("fg_ratio"),
                        "skip_reason": res.get("skip_reason") or "",
                        "message": res.get("message") or "",
                    }
                )
            else:
                affected_panels.append(pid)
                affected_pages_set.add(pg_num)

    wb_meta = load_workbench_meta(pdir)
    pp_meta = wb_meta.setdefault("postprocess", {})
    pp_meta["last_bg_dedetail_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    if isinstance(overrides, dict):
        for k in ("bg_dedetail_denoise", "bg_dedetail_tweaker_strength", "bg_dedetail_style_strength"):
            if overrides.get(k) is not None:
                pp_meta[k] = overrides[k]
    _write_json(pdir / "workbench_meta.json", wb_meta)

    compose_result: dict[str, Any] | None = None
    if affected_panels:
        compose_result = await asyncio.to_thread(compose_project_artifacts, projects_dir, project_id)

    status = await asyncio.to_thread(get_pipeline_status, projects_dir, project_id)
    return {
        "project_id": project_id,
        "action": "bg_dedetail",
        "affected_panels": affected_panels,
        "skipped_panels": skipped_panels,
        "affected_pages": sorted(affected_pages_set),
        "details": details,
        "pdf_url": (compose_result or {}).get("pdf_url") or status["artifacts"]["pdf_url"],
        "pipeline_status": status,
    }


def run_step_export(
    projects_dir: Path,
    project_id: str,
    *,
    export_render_queue: bool = True,
    formats: list[str] | None = None,
    webtoon_width: int = 800,
    webtoon_gutter: int = 36,
    webtoon_max_height: int = 16000,
) -> dict[str, Any]:
    """Step 7B: Compose high-res pages, publication R2L PDF, optional Webtoon/CBZ, desu ZIP, and `render_queue.json`."""
    pdir = _resolve_project_dir(projects_dir, project_id)
    if formats:
        res = export_project_publishing_suite(
            projects_dir,
            project_id,
            formats=formats,
            webtoon_width=webtoon_width,
            webtoon_gutter=webtoon_gutter,
            webtoon_max_height=webtoon_max_height,
            recompose=True,
        )
    else:
        res = compose_project_artifacts(projects_dir, project_id)

    rq_url: str | None = None
    if export_render_queue:
        try:
            from mangaflow.core.config import MangaFlowConfig
            from mangaflow.pipeline.runner import MangaPipelineRunner

            runner = MangaPipelineRunner(MangaFlowConfig(), pdir, create_dirs=False)
            manifest = load_normalized_manifest(pdir)
            runner.export_render_queue(manifest, stage="all")
            rq_path = pdir / "render_queue.json"
            if rq_path.is_file():
                rq_url = _file_url_for(pdir, rq_path)
        except Exception:
            pass

    status = get_pipeline_status(projects_dir, project_id)
    return {
        "project_id": project_id,
        "pdf_url": res.get("pdf_url") or status["artifacts"]["pdf_url"],
        "webtoon_url": res.get("webtoon_url") or status["artifacts"].get("webtoon_url"),
        "webtoon_urls": res.get("webtoon_urls") or status["artifacts"].get("webtoon_urls") or [],
        "cbz_url": res.get("cbz_url") or status["artifacts"].get("cbz_url"),
        "desu_zip": res.get("desu_zip"),
        "desu_zip_url": status["artifacts"]["desu_zip_url"],
        "render_queue_url": rq_url or status["artifacts"]["render_queue_url"],
        "pages": res.get("pages", 0),
        "pipeline_status": status,
    }
