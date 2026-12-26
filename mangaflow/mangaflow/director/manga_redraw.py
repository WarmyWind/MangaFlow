"""Manga-to-Manga (Redraw / Style Transfer / Remaster & Re-lettering) Engine.

Complete pipeline for converting existing manga pages into a new target style:
1. Pure-NumPy/Pillow Automatic Panel Segmentation (`detect_panels_from_page`):
   - Detects both bright white gutters and dark black gutters across B&W or full-color manga scans.
   - Extracts clean bounding boxes & polygons, filters noise, and sorts in strict RTL or LTR reading order
     using the exact row-band ordering invariant from `manga-editor-desu/js/ai/prompt/llm/llm-storyboard-service.js`.
2. Multimodal VLM Page & Panel Analysis (`analyze_manga_pages`):
   - Inspects full page + numbered panel crops to identify recurring characters, locations, poses, camera angles,
     speech bubbles, narration boxes, and SFX (with optional language translation / script polishing).
3. Target-Style Bible Re-Anchoring:
   - Builds CharacterBible & LocationBible adapted to the target `StyleSpec` and attaches original character crops
     so target-style reference sheets keep the source characters' iconic identities!
4. Structure-Preserving Redraw Wiring:
   - Links each panel's cropped source image (`redraw_source_path`) + target-style Character/Location Reference Sheets
     so Nano Banana (multi-ref) or ComfyUI (ControlNet + I2I) redraws cleanly with zero baked-in legacy text!
"""

from __future__ import annotations

import json
import math
import re
import tempfile
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..core.models import (
    BubbleKind,
    CharacterBible,
    CharacterLayeredSlots,
    ColorMode,
    LocationBible,
    PageSpec,
    PanelRole,
    PanelSpec,
    ProjectManifest,
    ReadingDirection,
    RedrawLayoutMode,
    RedrawMode,
    SourceDomain,
    StyleSpec,
    TextOverlay,
)
from ..core.styles import is_3d_style
from ..postprocess.compositor import normalize_cjk_punctuation, sanitize_cjk_sfx
from ..providers.base import LLMProvider, pick_aspect_ratio, pick_sdxl_bucket
from ..providers.llm import extract_json_object
from .novel_adapter import NovelToMangaDirector
from .prompt_compiler import _is_costume_or_world_override, clean_prompt_placeholders_and_ids, sanitize_for_monochrome
from .templates import PAGE_TEMPLATES, choose_template, materialize_template


REDRAW_ANALYZE_SYSTEM_PROMPT = """你是顶级商业漫画重绘总监、视觉圣经架构师与多模态本地化翻译专家。
用户会提供一张**完整原漫画页面**以及按阅读顺序编号裁剪出来的**各分格图像**（图 1 = 整页原图，图 2..N+1 = 第 1..N 格裁剪图）。

请精准解析该页内容，用于将其彻底重绘为目标画风/维度/色彩，并彻底清除原图文字、水印后重新嵌字：
1. **跨页一致的角色聚类与严格 `state_variants` 纪律**：
   - 识别本页每个**可复用角色**（尽量复用已有角色 ID），按 `head`/`upper`/`lower`/`signature_anchor` 拆分英文外观；
   - **严禁输出 `"Not visible"` / `"N/A"` / `"unknown"` 占位词**（本页未露出下装则留空 `""`，由后续全景页或全局融合补全）；
   - 若目标为全彩/水彩/3D 模式，**必须在 `slots` 中明确锁定发色、瞳色、肤色与主副服色**；若目标为严格黑白模式（`monochrome`），直接用纯黑白明度与网点词汇描述，绝不夹杂彩色词！
   - **`state_variants` 硬性铁律**：仅当角色出现**真正的全套换装、全身形态变身或重大装甲/战损穿脱**时，才允许建立 `state_variants`！**绝对禁止**为哭泣、睁眼、惊讶、犯迷糊、昏迷、睡眠、剪影、背影、光照变化或伸手/攻击姿态建立 `state_variants`（这些只写进单格 `action_and_expression`！）。
   - 为每位角色评估本页最清晰分格 `best_panel_index` 的可见度 `visibility_quality`（`medium_front` / `full_front` / `closeup_front` / `profile` / `back` / `silhouette` / `partial_limb`），并标记该格原图是否含画中画分屏 `has_inset_split`（`true`/`false`）。
2. **场景地点与道具分离**：
   - 尽量复用已有场景 ID，指定最能展现环境结构的 `best_location_panel_index`（1..N）；
   - `architecture_and_props` 仅记录固定环境建筑与陈设，**切勿把人物随身手持的临时道具写进地点描述**！
3. **术语表一致性（`glossary_updates`）**：
   - 记录本页新出现的人物译名、地点译名、招式/专有名词，供后续页面严格保持译名统一。
4. **严格过滤水印/汉化组印章/页码 & 纯净 `source_erase_hints`**：
   - **绝对禁止**将汉化组印章/方框 Logo、网站域名水印、作者/平台角标或页码数字放入 `texts`！
   - `source_erase_hints` 仅用简洁英文列出原图里待抹除的**文字、旧气泡、旧拟声词、汉化印章、角标水印或页码**（黑白模式下禁止在擦除提示里写颜色词）；**严禁把画面动势速度线、能量放射线或角色衣服固有图案印花写进待擦除项**！
5. **单镜头纯视觉构图（禁止画中画）与地道本地化台词/拟声词**：
   - `action_and_expression`: 英文精准构图、人物站位、姿态与表情（**纯视觉画面，绝不提及气泡、台词、水印、内部角色 ID `char_xxx`**）；若原格含画中画分屏小框（inset），**绝不可要求绘制分屏边框或画中画框**，请自然改写为单一连贯电影化镜头（如过肩视角、镜面反光或前景人物+背景交代）！
   - `bubble_headroom_hint`: 英文提示本格顶部/侧方可用于后期嵌字的留白视觉元素（如天空、墙面阴影、烟尘空隙）。
   - `texts`:
     - 准确区分气泡类型：锯齿爆破泡用 `shout`，云朵心理泡用 `thought`，轻声/耳语用 `whisper`，普通椭圆对白用 `speech`，方框旁白用 `narration`，拟声词用 `sfx`；
     - `speaker`: 统一填写角色显示名，旁白/拟声词/画外音统一填 `""`（严禁填 `"None"`/`"null"`/`"旁白"`/`char_xxx`）；
     - 若启用翻译，将对白自然译为地道目标语言漫画口语；**拟声词（`sfx`）必须本地化为地道漫画象声词，严禁把日文/英文拟声词直译为动作动词（如绝不可把轻动作拟声词直译成“伸”“走”“打”）**，且 `rotation` 限制在 `-24` 到 `+24` 度之间（绝不横躺 90 度）！

【严格 JSON 输出格式】
{
  "page_summary": "本页剧情一句话概括",
  "glossary_updates": {"源词/角色原名": "统一目标译名"},
  "location": {
    "id": "loc_xxx",
    "name": "场景名",
    "time_of_day": "day/dusk/night",
    "lighting": "英文光影与色温描述",
    "architecture_and_props": "英文固定环境建筑与陈设描述",
    "danbooru_tags": "场景标签",
    "monochrome_translation": "黑白明度描述",
    "best_location_panel_index": 1
  },
  "characters": [
    {
      "id": "char_xxx",
      "name": "角色名或代称",
      "gender_tag": "1girl / 1boy / 1other",
      "age_appearance": "年龄外貌",
      "best_panel_index": 1,
      "visibility_quality": "medium_front",
      "has_inset_split": false,
      "active_state": "",
      "state_variants": {},
      "slots": {
        "head": "英文头部特征",
        "upper": "英文上装特征（未见则留空字符串）",
        "lower": "英文下装鞋履特征（未见则留空字符串）",
        "signature_anchor": "唯一视觉锚点",
        "monochrome_translation": "黑白明度转译"
      }
    }
  ],
  "panels": [
    {
      "index_in_page": 1,
      "role": "medium",
      "beat_summary": "本格内容概括",
      "character_ids": ["char_xxx"],
      "character_states": {},
      "has_inset_split": false,
      "camera_angle": "eye-level",
      "gaze_direction": "looking at another",
      "action_and_expression": "英文纯视觉单镜头构图、姿态与表情描述",
      "bubble_headroom_hint": "upper left open sky/shadow area for lettering",
      "source_erase_hints": "top-left speech bubble, bold katakana SFX on right edge, corner scanlation stamp",
      "texts": [
        {
          "kind": "speech",
          "speaker": "角色名",
          "text": "提取或本地化后的精炼漫画台词",
          "pos": [0.25, 0.20],
          "tail_target": [0.55, 0.45],
          "inverted": false,
          "rotation": 0
        }
      ]
    }
  ]
}"""


BIBLE_RECONCILE_SYSTEM_PROMPT = """你是顶级商业漫画视觉圣经总监（全话全局回溯融合专家）。
用户会提供整话所有页面初步解析出的摘要、台词、角色列表、状态差分、场景列表与各格出场表。

由于逐页解析存在视野局限（如首页特写看不到衣服下装、局部露手/露腿被误建为临时角色、同一机舱/室内按特写与全景裂成多个假地点、瞬时哭泣/睡眠/惊讶被误建成 `state_variants`、变身服特征分散在两页），请你站在**全话上帝视角**一次性完成全局融合与校准：
1. **合并跨页碎片/局部角色（`character_merges`）**：若某个临时角色其实只是已有角色的局部肢体（仅露腿/露手）、背影、剪影或变身后的同一人，填入 `{"临时id": {"into": "主角色id", "state": "可选形态名或空串"}}`。
2. **跨页回填完整全身装束（`characters`）**：用全话全景/中景页揭示的真实服装覆盖早期特写留下的 `"Bare shoulders"` / `"Not visible"` / 臆测服装，确保每个主角色拥有完整一致的 `head`/`upper`/`lower`/`signature_anchor`。
3. **合并完整变身/换装形态 & 清除假状态（`dropped_states`）**：
   - 将分散在多页的同一变身/换装形态特征合并为一个完整 `state_variants[state_key]`，**务必完整保留该形态在任一特写或中景格中出现的头饰、护目镜、面具、发饰或发型变更（如护目镜、高马尾、头冠等），绝不可在合并时遗漏头部配饰或发型特征**，同时补齐上衣、下装与鞋靴；
   - 将所有瞬时表情/动作/睡眠/昏迷/哭泣/剪影/光照假状态列入 `dropped_states: {"char_id": ["fake_state_1"]}`，只保留真正换装或全身形态变身！
4. **基于跨页剧情与台词统一场景地点（`location_merges` & `locations`）**：将同一物理空间的分裂地点合并到最准确的真实场景 ID（如将特写误判的卧室/轿车合并回真实机舱/房间），并把人物手持临时道具移出 `architecture_and_props`！
5. **统一色板/纯黑白表述**：若目标为全彩/3D/上色模式，确保所有角色（含形态）与地点都有清晰锁定色彩；若目标为严格 `monochrome`，所有英文描述直接使用纯黑白灰度与网点词汇，绝不残留任何彩色形容词或 `"Not visible"`！

【严格 JSON 输出格式】
{
  "character_merges": {"char_fragment_id": {"into": "char_main_id", "state": ""}},
  "location_merges": {"loc_wrong_id": "loc_true_id"},
  "dropped_states": {"char_main_id": ["crying", "sleeping"]},
  "characters": [
    {
      "id": "char_main_id",
      "name": "统一角色名",
      "gender_tag": "1girl / 1boy / 1other",
      "age_appearance": "年龄外貌",
      "slots": {
        "head": "完整头部特征",
        "upper": "跨页回填后的完整上装",
        "lower": "跨页回填后的完整下装",
        "signature_anchor": "唯一视觉锚点",
        "monochrome_translation": "黑白明度转译"
      },
      "state_variants": {"valid_costume_or_transform": "跨页汇总后的完整形态外观"}
    }
  ],
  "locations": [
    {
      "id": "loc_true_id",
      "name": "统一场景名",
      "time_of_day": "day/dusk/night",
      "lighting": "统一光影色温",
      "architecture_and_props": "不含临时手持道具的固定环境建筑陈设",
      "danbooru_tags": "场景标签",
      "monochrome_translation": "黑白明度描述"
    }
  ]
}"""


RECOMPOSE_DIRECTOR_SYSTEM_PROMPT = """你是日本一流商业漫画连载的分镜导演（重构分镜专家）。
用户正在将一部既有漫画重新编排到更具张力的职业多边形版面模板上（`recompose` 模式）。
用户会提供本页选定的模板各槽位信息（`slot_index`、面积占比 `area_share_pct`、建议景别 `suggested_role`、宽高比 `aspect_ratio`），以及每个槽位对应的原始剧情节拍、出场角色与对白。

你的任务：在**100% 忠实原剧情事件、人物身份与对白内容**的前提下，将原本可能扁平单调的机位重构为顶级商业连载漫画的电影级镜头语言：
1. 依据槽位大小与建议景别动态拉大景别反差（大面积/宽幅/出血格用震撼低角度仰拍、高空俯瞰或强烈纵深透视；窄格/小格用精准眼神/手部特写或过肩反打，避免连续 3 格相同平视中景！）。
2. 为每格升级 `role`、`camera_angle`、`gaze_direction`、`action_and_expression`（纯英文视觉画面，绝不提气泡和文字）与 `bubble_headroom_hint`。
3. 严禁篡改原剧情走向或删减核心对白人物。

【严格 JSON 输出格式】
{
  "panels": [
    {
      "index_in_page": 1,
      "role": "impact",
      "camera_angle": "low-angle",
      "gaze_direction": "looking off-panel",
      "action_and_expression": "upgraded cinematic English visual staging preserving original beat",
      "bubble_headroom_hint": "open sky on upper right"
    }
  ]
}"""


PANEL_SEGMENT_VLM_SYSTEM_PROMPT = """你是专业漫画分格几何分析专家。
用户会提供一张带有淡红色 0.1 步长归一化坐标网格的完整漫画页面（X 轴左 0.0 → 右 1.0，Y 轴上 0.0 → 下 1.0），并可能附带纯 CV 算法的初步候选框作为参考。

你的任务：精确标出页面中每一个真实的**叙事画格矩形边界框** `box: [x0, y0, x1, y1]`！

【严格准则】
1. **单帧全出血画面 / 封面 / 跨页大图 / 3D 单帧场景**：若整页是一张连续完整画面（即使上面叠加了多个白色对白气泡或旁白框），请将 `is_single_frame` 设为 `true`，且只输出 1 个整页框 `[0.0, 0.0, 1.0, 1.0]`！绝不可把气泡当成画格切碎！
2. **封闭白底画格**：若画格内部有大面积纯白天空、留白或气泡，只要被画格边框包围或属于同一镜头，就是一个整体画格，绝不可劈开！
3. **跨沟槽拟声词 / 突出的气泡 / 斜切画格**：按画格主体真实范围框选（斜切画格取紧贴外接矩形），不要因拟声词跨过沟槽而把两个独立画格误合并。
4. **忽略噪声**：彻底忽略页角页码数字、书眉页脚、极小角标或汉化组水印框。
5. **坐标规范**：每个 `box` 为 `[x0, y0, x1, y1]`（`0.0 <= x0 < x1 <= 1.0`，`0.0 <= y0 < y1 <= 1.0`）。

【严格 JSON 输出格式】
{
  "is_single_frame": false,
  "panels": [
    {"box": [0.04, 0.03, 0.96, 0.34], "note": "top wide establishing panel"}
  ]
}"""


@dataclass
class PanelSegmentationAssessment:
    """Diagnostic result from CV panel segmentation with confidence & VLM escalation flags."""

    page_size: tuple[int, int]
    rects: list[tuple[int, int, int, int]]
    confidence: float
    is_full_bleed: bool = False
    needs_vlm: bool = False
    method: str = "cv"
    reasons: list[str] = field(default_factory=list)


def _row_band_sort_fallback(
    rects: list[tuple[int, int, int, int]],
    reading_direction: ReadingDirection,
) -> list[tuple[int, int, int, int]]:
    """Fallback row-band ordering used only when panels interlock in a pinwheel with no XY-Cut."""
    ordered_by_top = sorted(rects, key=lambda r: (r[1], -r[0] if reading_direction == ReadingDirection.RTL else r[0]))
    rows: list[dict[str, Any]] = []
    for r in ordered_by_top:
        x, y, w, h = r
        cy = y + h / 2.0
        placed = False
        for row in rows:
            if row["top"] <= cy <= row["bottom"]:
                row["items"].append(r)
                placed = True
                break
        if not placed:
            rows.append({"top": y, "bottom": y + h, "items": [r]})
    result: list[tuple[int, int, int, int]] = []
    for row in rows:
        row["items"].sort(key=lambda r: -r[0] if reading_direction == ReadingDirection.RTL else r[0])
        result.extend(row["items"])
    return result


def sort_rects_in_reading_order(
    rects: list[tuple[int, int, int, int]],
    reading_direction: ReadingDirection = ReadingDirection.RTL,
) -> list[tuple[int, int, int, int]]:
    """Sort panel bounding boxes (x, y, w, h) in authentic manga reading order using recursive XY-Cut.

    Correctly handles nested L-shaped multi-column manga grids (e.g. RTL right-column 2 stacked panels
    read BEFORE a full-height left-column panel, or LTR left-column 2 stacked panels read BEFORE a
    full-height right-column panel), falling back to row-band sort only for cyclic pinwheel layouts.
    """
    if len(rects) <= 1:
        return list(rects)

    def _best_cut(items: list[tuple[int, int, int, int]], *, axis: int) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]] | None:
        # axis=0 -> horizontal cut along Y; axis=1 -> vertical cut along X
        coords: set[float] = set()
        for rx, ry, rw, rh in items:
            if axis == 0:
                coords.add(float(ry))
                coords.add(float(ry + rh))
            else:
                coords.add(float(rx))
                coords.add(float(rx + rw))

        best_split: tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]] | None = None
        best_key: tuple[float, float] | None = None

        for cut in sorted(coords):
            group_a: list[tuple[int, int, int, int]] = []
            group_b: list[tuple[int, int, int, int]] = []
            max_straddle = 0.0
            valid = True
            for r in items:
                rx, ry, rw, rh = r
                lo = float(ry if axis == 0 else rx)
                span = float(max(1, rh if axis == 0 else rw))
                hi = lo + span
                mid = lo + span * 0.5
                if lo < cut < hi:
                    straddle = min(hi - cut, cut - lo)
                    if straddle > max(4.0, span * 0.14):
                        valid = False
                        break
                    max_straddle = max(max_straddle, straddle / span)
                if mid < cut:
                    group_a.append(r)
                else:
                    group_b.append(r)
            if valid and group_a and group_b:
                # Prefer cleaner (lower straddle) cuts, breaking ties by earliest coordinate
                key = (round(max_straddle, 4), cut)
                if best_key is None or key < best_key:
                    best_key = key
                    best_split = (group_a, group_b)
        return best_split

    # 1) Prefer horizontal tier cut (top -> bottom)
    h_split = _best_cut(rects, axis=0)
    if h_split is not None:
        above, below = h_split
        return sort_rects_in_reading_order(above, reading_direction) + sort_rects_in_reading_order(below, reading_direction)

    # 2) Otherwise vertical column cut (RTL: right -> left; LTR: left -> right)
    v_split = _best_cut(rects, axis=1)
    if v_split is not None:
        left, right = v_split
        if reading_direction == ReadingDirection.RTL:
            return sort_rects_in_reading_order(right, reading_direction) + sort_rects_in_reading_order(left, reading_direction)
        return sort_rects_in_reading_order(left, reading_direction) + sort_rects_in_reading_order(right, reading_direction)

    # 3) Rare cyclic pinwheel fallback
    return _row_band_sort_fallback(rects, reading_direction)


def _rect_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax0 + aw, bx0 + bw), min(ay0 + ah, by0 + bh)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = float((ix1 - ix0) * (iy1 - iy0))
    union = float(aw * ah + bw * bh) - inter
    return inter / max(union, 1.0)


def _scanline_border_flood(walkable: np.ndarray) -> np.ndarray:
    """Exact 4-connected border flood-fill via horizontal run-length scanline BFS (~3-8ms at 720px)."""
    h, w = walkable.shape
    exterior = np.zeros((h, w), dtype=np.bool_)
    if h == 0 or w == 0:
        return exterior

    row_runs: list[list[tuple[int, int]]] = []
    visited_runs: list[list[bool]] = []
    q: deque[tuple[int, int]] = deque()

    # Extract horizontal True runs per row in C/NumPy
    padded = np.zeros((h, w + 2), dtype=np.int8)
    padded[:, 1:-1] = walkable.view(np.int8)
    diffs = np.diff(padded, axis=1)

    for y in range(h):
        d = diffs[y]
        starts = np.flatnonzero(d == 1)
        ends = np.flatnonzero(d == -1)
        runs = [(int(s), int(e)) for s, e in zip(starts.tolist(), ends.tolist())]
        vis = [False] * len(runs)
        row_runs.append(runs)
        visited_runs.append(vis)
        for ri, (x0, x1) in enumerate(runs):
            if y == 0 or y == h - 1 or x0 == 0 or x1 == w:
                vis[ri] = True
                q.append((y, ri))

    while q:
        y, ri = q.popleft()
        x0, x1 = row_runs[y][ri]
        exterior[y, x0:x1] = True
        for ny in (y - 1, y + 1):
            if 0 <= ny < h:
                n_runs = row_runs[ny]
                n_vis = visited_runs[ny]
                for nri, (nx0, nx1) in enumerate(n_runs):
                    if nx0 >= x1:
                        break
                    if not n_vis[nri] and nx1 > x0:
                        n_vis[nri] = True
                        q.append((ny, nri))

    return exterior


def _connected_components_with_stats(
    mask: np.ndarray,
    min_pixel_area: int,
    min_bbox_area: int = 0,
) -> list[tuple[int, int, int, int, int]]:
    """Fast 4-connected component extractor returning `(x, y, w, h, pixel_count)` via scanline BFS."""
    h, w = mask.shape
    if h == 0 or w == 0:
        return []

    padded = np.zeros((h, w + 2), dtype=np.int8)
    padded[:, 1:-1] = mask.view(np.int8)
    diffs = np.diff(padded, axis=1)

    row_runs: list[list[tuple[int, int]]] = []
    visited_runs: list[list[bool]] = []
    for y in range(h):
        d = diffs[y]
        starts = np.flatnonzero(d == 1)
        ends = np.flatnonzero(d == -1)
        runs = [(int(s), int(e)) for s, e in zip(starts.tolist(), ends.tolist())]
        row_runs.append(runs)
        visited_runs.append([False] * len(runs))

    boxes: list[tuple[int, int, int, int, int]] = []
    for sy in range(h):
        for sri in range(len(row_runs[sy])):
            if visited_runs[sy][sri]:
                continue
            visited_runs[sy][sri] = True
            q: deque[tuple[int, int]] = deque([(sy, sri)])
            min_x, max_x = w, 0
            min_y, max_y = h, 0
            pix_count = 0
            while q:
                y, ri = q.popleft()
                x0, x1 = row_runs[y][ri]
                pix_count += x1 - x0
                if x0 < min_x:
                    min_x = x0
                if x1 > max_x:
                    max_x = x1
                if y < min_y:
                    min_y = y
                if y > max_y:
                    max_y = y
                for ny in (y - 1, y + 1):
                    if 0 <= ny < h:
                        n_runs = row_runs[ny]
                        n_vis = visited_runs[ny]
                        for nri, (nx0, nx1) in enumerate(n_runs):
                            if nx0 >= x1:
                                break
                            if not n_vis[nri] and nx1 > x0:
                                n_vis[nri] = True
                                q.append((ny, nri))
            bw = max_x - min_x
            bh = max_y - min_y
            if pix_count >= min_pixel_area and (bw * bh) >= min_bbox_area:
                boxes.append((min_x, min_y, bw, bh, pix_count))
    return boxes


def _connected_components_bboxes(
    mask: np.ndarray,
    min_pixel_area: int,
    min_bbox_area: int = 0,
) -> list[tuple[int, int, int, int]]:
    """Fast 4-connected component bounding-box extractor using run-length scanline union (pure NumPy)."""
    return [
        (x, y, bw, bh)
        for x, y, bw, bh, _cnt in _connected_components_with_stats(mask, min_pixel_area, min_bbox_area)
    ]


def _detect_full_bleed_and_bg(
    small: np.ndarray,
    gray: np.ndarray,
    chroma: np.ndarray,
) -> tuple[bool, np.ndarray, float]:
    """Classify page margin/background color vs continuous full-bleed single-frame artwork.

    Returns `(is_full_bleed_single_frame, bg_color_rgb, bg_luma)`.
    """
    sh, sw, _ = small.shape
    top_e = small[:2, :, :].reshape(-1, 3)
    bot_e = small[-2:, :, :].reshape(-1, 3)
    left_e = small[:, :2, :].reshape(-1, 3)
    right_e = small[:, -2:, :].reshape(-1, 3)
    edges = [top_e, bot_e, left_e, right_e]
    all_border = np.concatenate(edges, axis=0)

    # Check standard paper/gutter colors (near-white or near-black) across the 4 page margins
    white_ref = np.array([255.0, 255.0, 255.0], dtype=np.float32)
    black_ref = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    edge_white_fracs = [float(np.mean(np.linalg.norm(e - white_ref, axis=1) < 34.0)) for e in edges]
    edge_black_fracs = [float(np.mean(np.linalg.norm(e - black_ref, axis=1) < 34.0)) for e in edges]

    white_uniform_edges = sum(1 for f in edge_white_fracs if f >= 0.72)
    black_uniform_edges = sum(1 for f in edge_black_fracs if f >= 0.72)

    if white_uniform_edges >= 2 or (white_uniform_edges >= 1 and float(np.mean(edge_white_fracs)) >= 0.36):
        white_pix = all_border[np.linalg.norm(all_border - white_ref, axis=1) < 42.0]
        bg = np.median(white_pix, axis=0) if len(white_pix) > 0 else white_ref
        luma = float(0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2])
        return False, bg.astype(np.float32), luma

    if black_uniform_edges >= 2 or (black_uniform_edges >= 1 and float(np.mean(edge_black_fracs)) >= 0.36):
        black_pix = all_border[np.linalg.norm(all_border - black_ref, axis=1) < 42.0]
        bg = np.median(black_pix, axis=0) if len(black_pix) > 0 else black_ref
        luma = float(0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2])
        return False, bg.astype(np.float32), luma

    # Generic uniform margin check (handles cream/sepia/toned paper borders!)
    med_bg = np.median(all_border, axis=0)
    border_match = float(np.mean(np.linalg.norm(all_border - med_bg[None, :], axis=1) < 26.0))
    med_chroma = float(np.max(med_bg) - np.min(med_bg))
    med_luma = float(0.299 * med_bg[0] + 0.587 * med_bg[1] + 0.114 * med_bg[2])
    if border_match >= 0.52 and med_chroma < 42.0:
        return False, med_bg.astype(np.float32), med_luma

    # Outer edges are colorful/high-entropy (full-bleed!).
    # Before declaring single-frame, check if a crisp full-span straight white or black gutter cuts across the page
    # (as in full-bleed multi-panel western comics / webtoons!).
    def _has_full_span_gutter(mask: np.ndarray) -> bool:
        min_run_h = max(3, int(sh * 0.005))
        max_run_h = max(12, int(sh * 0.10))
        row_f = np.mean(mask, axis=1)
        in_r, s = False, 0
        for i, v in enumerate(row_f >= 0.90):
            if v and not in_r:
                s, in_r = i, True
            elif not v and in_r:
                if min_run_h <= (i - s) <= max_run_h and s > int(sh * 0.10) and i < int(sh * 0.90):
                    # Both sides must have substantial non-gutter artwork
                    if float(np.mean(~mask[:s, :])) > 0.25 and float(np.mean(~mask[i:, :])) > 0.25:
                        return True
                in_r = False

        min_run_w = max(3, int(sw * 0.005))
        max_run_w = max(12, int(sw * 0.10))
        col_f = np.mean(mask, axis=0)
        in_r, s = False, 0
        for i, v in enumerate(col_f >= 0.90):
            if v and not in_r:
                s, in_r = i, True
            elif not v and in_r:
                if min_run_w <= (i - s) <= max_run_w and s > int(sw * 0.10) and i < int(sw * 0.90):
                    if float(np.mean(~mask[:, :s])) > 0.25 and float(np.mean(~mask[:, i:])) > 0.25:
                        return True
                in_r = False
        return False

    pure_white = (gray > 238.0) & (chroma < 20.0)
    if _has_full_span_gutter(pure_white):
        return False, white_ref, 255.0

    pure_black = (gray < 20.0) & (chroma < 20.0)
    if _has_full_span_gutter(pure_black):
        return False, black_ref, 0.0

    # Confirmed continuous full-bleed single-frame page (e.g. 3D CG comic frame, splash cover, photo still)
    return True, med_bg.astype(np.float32), med_luma


def _compute_line_maps(
    is_ink: np.ndarray,
    is_bg: np.ndarray,
    gray: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 5-pixel straight horizontal/vertical panel-border edge detectors.

    Requires sharp orthogonal contrast or gutter adjacency so solid colored/shaded panel interiors
    are NEVER mistaken for panel borders!
    """
    h, w = is_ink.shape
    v_grad = np.zeros_like(gray)
    if h >= 3:
        v_grad[1:-1, :] = np.abs(gray[2:, :] - gray[:-2, :])
    near_bg_v = np.zeros_like(is_bg)
    if h >= 2:
        near_bg_v[1:, :] |= is_bg[:-1, :]
        near_bg_v[:-1, :] |= is_bg[1:, :]
    h_edge_pix = is_ink & ((v_grad > 28.0) | near_bg_v)

    h_grad = np.zeros_like(gray)
    if w >= 3:
        h_grad[:, 1:-1] = np.abs(gray[:, 2:] - gray[:, :-2])
    near_bg_h = np.zeros_like(is_bg)
    if w >= 2:
        near_bg_h[:, 1:] |= is_bg[:, :-1]
        near_bg_h[:, :-1] |= is_bg[:, 1:]
    v_edge_pix = is_ink & ((h_grad > 28.0) | near_bg_h)

    h_line = np.zeros((h, w), dtype=np.bool_)
    v_line = np.zeros((h, w), dtype=np.bool_)
    if w >= 5:
        cs_h = np.cumsum(h_edge_pix.astype(np.int16), axis=1)
        win_h = cs_h[:, 4:].copy()
        win_h[:, 1:] -= cs_h[:, :-5]
        h_line[:, 2 : w - 2] = win_h >= 4
    if h >= 5:
        cs_v = np.cumsum(v_edge_pix.astype(np.int16), axis=0)
        win_v = cs_v[4:, :].copy()
        win_v[1:, :] -= cs_v[:-5, :]
        v_line[2 : h - 2, :] = win_v >= 4
    return h_line, v_line


def _trim_folio_margin_band(
    row_content: np.ndarray,
    full_dim: int,
    offset: int,
    *,
    content_thresh: float,
) -> tuple[int, int] | None:
    """Trim outer empty margins AND strip detached tiny page-number/folio bands in outer 6% top/bottom strips."""
    active = np.where(row_content > content_thresh)[0]
    if len(active) == 0:
        return None
    a0, a1 = int(active[0]), int(active[-1]) + 1
    folio_band = max(6, int(full_dim * 0.06))
    max_folio_h = max(4, int(full_dim * 0.045))

    # Strip bottom detached page-number/folio (e.g. "13" in bottom 5% margin)
    if (offset + a1) >= full_dim - folio_band and (a1 - a0) > max_folio_h * 3:
        # Walk upward from bottom active edge to see if there's a thin sparse cluster separated by a pure-gutter gap
        tail_start = max(a0, a1 - max_folio_h)
        gap_rows = np.where(row_content[tail_start:a1] <= 0.008)[0]
        if len(gap_rows) > 0:
            last_gap = tail_start + int(gap_rows[-1])
            folio_slice = row_content[last_gap + 1 : a1]
            if len(folio_slice) > 0 and len(folio_slice) <= max_folio_h and float(np.max(folio_slice)) < 0.16:
                above = np.where(row_content[a0:last_gap] > content_thresh)[0]
                if len(above) > 0:
                    a1 = a0 + int(above[-1]) + 1

    # Strip top detached header/folio in top 6% margin
    if (offset + a0) <= folio_band and (a1 - a0) > max_folio_h * 3:
        head_end = min(a1, a0 + max_folio_h)
        gap_rows = np.where(row_content[a0:head_end] <= 0.008)[0]
        if len(gap_rows) > 0:
            first_gap = a0 + int(gap_rows[0])
            folio_slice = row_content[a0:first_gap]
            if len(folio_slice) > 0 and len(folio_slice) <= max_folio_h and float(np.max(folio_slice)) < 0.16:
                below = np.where(row_content[first_gap + 1 : a1] > content_thresh)[0]
                if len(below) > 0:
                    a0 = first_gap + 1 + int(below[0])

    return (a0, a1) if a1 > a0 else None


def _find_axis_gutter_runs(
    ext_sub: np.ndarray,
    bg_sub: np.ndarray,
    line_sub: np.ndarray,
    *,
    axis: int,  # 0 = horizontal split (scan rows), 1 = vertical split (scan cols)
    full_page_dim: int,
    min_child_span: int,
    require_double_frame: bool = False,
) -> list[tuple[int, int, float]]:
    """Find validated gutter intervals `(start, end, quality_score)` resilient to white interiors & cross-gutter SFX."""
    if axis == 0:
        span, cross = ext_sub.shape
        ext_f = np.mean(ext_sub, axis=1)
        bg_f = np.mean(bg_sub, axis=1)
        line_f = np.mean(line_sub, axis=1)
        ext_2d, bg_2d, line_2d = ext_sub, bg_sub, line_sub
    else:
        cross, span = ext_sub.shape
        ext_f = np.mean(ext_sub, axis=0)
        bg_f = np.mean(bg_sub, axis=0)
        line_f = np.mean(line_sub, axis=0)
        ext_2d, bg_2d, line_2d = ext_sub.T, bg_sub.T, line_sub.T

    min_run = max(2, int(full_page_dim * 0.0035))
    max_frame_gap = max(14, int(full_page_dim * 0.10))
    borderless_min_run = max(4, int(full_page_dim * 0.011))

    def _extract_runs(cond: np.ndarray) -> list[tuple[int, int]]:
        runs: list[tuple[int, int]] = []
        in_r, s = False, 0
        for i, val in enumerate(cond):
            if val and not in_r:
                s, in_r = i, True
            elif not val and in_r:
                if (i - s) >= min_run and s >= max(4, min_child_span // 2) and (span - i) >= max(4, min_child_span // 2):
                    runs.append((s, i))
                in_r = False
        return runs

    def _border_strengths(s: int, e: int) -> tuple[float, float, float, float, float, float]:
        a0, a1 = max(0, s - 6), min(span, s + 2)
        b0, b1 = max(0, e - 2), min(span, e + 6)
        top_b = float(np.max(line_f[a0:a1])) if a1 > a0 else 0.0
        bot_b = float(np.max(line_f[b0:b1])) if b1 > b0 else 0.0
        # Aligned parallel-frame columns: columns having ink border above AND below AND bg inside the gap
        top_cols = np.any(line_2d[a0:a1, :], axis=0) if a1 > a0 else np.zeros(cross, dtype=np.bool_)
        bot_cols = np.any(line_2d[b0:b1, :], axis=0) if b1 > b0 else np.zeros(cross, dtype=np.bool_)
        mid_bg_cols = np.any(bg_2d[s:e, :], axis=0) if e > s else np.zeros(cross, dtype=np.bool_)
        par_mask = top_cols & bot_cols & mid_bg_cols
        parallel = float(np.mean(par_mask))
        # T-junction guard: verify BOTH halves have gutter, parallel-frame, OR continuous border-line support
        # (so a full-width breakout panel with 95% straight border across both halves PASSES, while a half-width
        # T-junction next to an unbroken tall panel is BLOCKED!)
        half = max(1, cross // 2)
        left_ext = float(np.max(np.mean(ext_2d[s:e, :half], axis=1))) if e > s else 0.0
        right_ext = float(np.max(np.mean(ext_2d[s:e, half:], axis=1))) if e > s else 0.0
        left_par = float(np.mean(par_mask[:half]))
        right_par = float(np.mean(par_mask[half:]))
        left_top_b = float(np.mean(top_cols[:half]))
        right_top_b = float(np.mean(top_cols[half:]))
        left_bot_b = float(np.mean(bot_cols[:half]))
        right_bot_b = float(np.mean(bot_cols[half:]))
        # Strongest single continuous border line spanning BOTH halves simultaneously
        full_span_border = max(min(left_top_b, right_top_b), min(left_bot_b, right_bot_b))
        min_half_ext = min(left_ext, right_ext)
        min_half_par = min(left_par, right_par)
        return top_b, bot_b, parallel, min_half_ext, min_half_par, full_span_border

    def _evaluate_run(s: int, e: int, *, allow_rule_c: bool) -> float | None:
        g = e - s
        if s < min_child_span or (span - e) < min_child_span:
            return None
        peak_ext = float(np.max(ext_f[s:e]))
        mean_ext = float(np.mean(ext_f[s:e]))
        peak_bg = float(np.max(bg_f[s:e]))
        top_b, bot_b, parallel, min_half_ext, min_half_par, full_span_border = _border_strengths(s, e)

        # Rule A: Clean exterior gutter
        if peak_ext >= 0.88:
            # Framed clean gutter
            if require_double_frame:
                if top_b >= 0.42 and bot_b >= 0.42 and parallel >= 0.35:
                    return 2.0 + peak_ext + 0.5 * (top_b + bot_b)
                return None
            if max(top_b, bot_b) >= 0.30 or (top_b >= 0.22 and bot_b >= 0.22):
                return 2.0 + peak_ext + 0.5 * (top_b + bot_b)
            # Borderless clean gutter (e.g. borderless colored/watercolor panels): require strict evidence so
            # open-bleed white sky inside a single panel is NEVER falsely split!
            if peak_ext >= 0.96 and mean_ext >= 0.92 and g >= borderless_min_run:
                d_before = float(np.mean(~bg_2d[:s, :]))
                d_after = float(np.mean(~bg_2d[e:, :]))
                if d_before >= 0.14 and d_after >= 0.14:
                    return 1.2 + peak_ext
            return None

        # Rule B: Cross-SFX / protruding speech-bubble / character-breakout frame-flanked gutter (with T-junction guard!)
        if peak_ext >= 0.50 and g <= max_frame_gap:
            if min_half_ext >= 0.22 or min_half_par >= 0.22 or full_span_border >= 0.65:
                if require_double_frame:
                    if top_b >= 0.45 and bot_b >= 0.45 and parallel >= 0.35:
                        return 1.6 + peak_ext + 0.6 * parallel
                    return None
                if (top_b >= 0.40 and bot_b >= 0.40) or (max(top_b, bot_b) >= 0.55 and min(top_b, bot_b) >= 0.26):
                    if parallel >= 0.30 or (top_b >= 0.48 and bot_b >= 0.48) or full_span_border >= 0.65:
                        return 1.6 + peak_ext + 0.6 * max(parallel, full_span_border * 0.7)

        # Rule C: Double-plugged internal parallel-frame gutter (bubbles/SFX blocking both margins, with T-junction guard!)
        if allow_rule_c and peak_bg >= 0.56 and g <= max(10, int(full_page_dim * 0.08)):
            if (min_half_par >= 0.28 or full_span_border >= 0.72) and top_b >= 0.54 and bot_b >= 0.54 and parallel >= 0.46:
                return 1.4 + parallel

        return None

    # Stage 1: Exterior-connected gutter candidates (Rules A & B)
    validated: list[tuple[int, int, float]] = []
    for s, e in _extract_runs(ext_f >= 0.50):
        # If a wide open-bleed white band merged with a real narrow gutter, refine to the cleanest core band
        score = _evaluate_run(s, e, allow_rule_c=False)
        if score is not None:
            validated.append((s, e, score))
        elif (e - s) > max_frame_gap:
            # Check if a strict >=0.88 sub-run exists inside a broader 0.50 run
            sub_cond = ext_f[s:e] >= 0.88
            for ss, se in _extract_runs(sub_cond):
                sc2 = _evaluate_run(s + ss, s + se, allow_rule_c=False)
                if sc2 is not None:
                    validated.append((s + ss, s + se, sc2))

    # Stage 2: Double-plugged internal parallel-frame gutter fallback (Rule C)
    if not validated:
        for s, e in _extract_runs(bg_f >= 0.55):
            sc = _evaluate_run(s, e, allow_rule_c=True)
            if sc is not None:
                validated.append((s, e, sc))

    # Keep non-overlapping validated runs sorted by coordinate
    validated.sort(key=lambda t: t[0])
    return validated


def _shear_2d_bool(arr: np.ndarray, *, axis: int, slope: float) -> np.ndarray:
    """Shear a 2D boolean mask by small tilt `slope` along `axis` (0=horizontal rows tilted, 1=vertical cols tilted)."""
    h, w = arr.shape
    if axis == 0:
        # Tilt horizontal lines: for column c, shift row index by round(slope * (c - w/2))
        cols = np.arange(w)
        shifts = np.rint(slope * (cols - w * 0.5)).astype(np.int32)
        rows = np.arange(h)[:, None] + shifts[None, :]
        valid = (rows >= 0) & (rows < h)
        rows_c = np.clip(rows, 0, h - 1)
        out = arr[rows_c, cols[None, :]]
        return out & valid
    # Tilt vertical lines: for row r, shift column index by round(slope * (r - h/2))
    rows = np.arange(h)
    shifts = np.rint(slope * (rows - h * 0.5)).astype(np.int32)
    cols = np.arange(w)[None, :] + shifts[:, None]
    valid = (cols >= 0) & (cols < w)
    cols_c = np.clip(cols, 0, w - 1)
    out = arr[rows[:, None], cols_c]
    return out & valid


def _find_sheared_best_gutter(
    sub_ext: np.ndarray,
    sub_bg: np.ndarray,
    sub_line: np.ndarray,
    *,
    axis: int,
    full_page_dim: int,
    min_child_span: int,
) -> tuple[int, int, float, float] | None:
    """Search small tilt slopes (±1..3.5 deg) for genuinely framed, slightly skewed hand-drawn/scanned gutters."""
    h, w = sub_ext.shape
    cross = w if axis == 0 else h
    best: tuple[int, int, float, float] | None = None
    for slope in (-0.055, -0.032, -0.016, 0.016, 0.032, 0.055):
        if abs(slope * cross) < 2.5:
            continue
        s_ext = _shear_2d_bool(sub_ext, axis=axis, slope=slope)
        s_bg = _shear_2d_bool(sub_bg, axis=axis, slope=slope)
        s_ln = _shear_2d_bool(sub_line, axis=axis, slope=slope)
        runs = _find_axis_gutter_runs(
            s_ext,
            s_bg,
            s_ln,
            axis=axis,
            full_page_dim=full_page_dim,
            min_child_span=min_child_span,
            require_double_frame=True,
        )
        for s, e, sc in runs:
            if sc >= 2.8 and (best is None or sc > best[2]):
                best = (s, e, sc, slope)
    return best


def _recursive_panel_split(
    exterior_gutter: np.ndarray,
    is_bg: np.ndarray,
    h_line: np.ndarray,
    v_line: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    min_w: int,
    min_h: int,
    full_w: int,
    full_h: int,
    depth: int = 0,
) -> list[tuple[int, int, int, int]]:
    """Recursively segment a manga region using exterior-gutter flood mask, tilt-aware gutters, and frame geometry."""
    sh = y1 - y0
    sw = x1 - x0
    if sh < min_h or sw < min_w or depth > 6:
        return [(x0, y0, sw, sh)]

    sub_ext = exterior_gutter[y0:y1, x0:x1]
    row_content = np.mean(~sub_ext, axis=1)
    col_content = np.mean(~sub_ext, axis=0)

    # Top level trims page margins + floating folios; nested levels trim only pure empty exterior slivers
    c_thresh = 0.042 if depth == 0 else 0.014
    r_bounds = _trim_folio_margin_band(row_content, full_h, y0, content_thresh=c_thresh)
    c_bounds = _trim_folio_margin_band(col_content, full_w, x0, content_thresh=c_thresh)
    if r_bounds is None or c_bounds is None:
        return []

    ny0, ny1 = y0 + r_bounds[0], y0 + r_bounds[1]
    nx0, nx1 = x0 + c_bounds[0], x0 + c_bounds[1]
    if (ny1 - ny0) < min_h or (nx1 - nx0) < min_w:
        return []

    sub_ext = exterior_gutter[ny0:ny1, nx0:nx1]
    sub_bg = is_bg[ny0:ny1, nx0:nx1]
    sub_hl = h_line[ny0:ny1, nx0:nx1]
    sub_vl = v_line[ny0:ny1, nx0:nx1]

    # Stage 1: Axis-aligned (0 deg) exterior + frame-flanked gutter detection
    h_runs = _find_axis_gutter_runs(sub_ext, sub_bg, sub_hl, axis=0, full_page_dim=full_h, min_child_span=min_h)
    v_runs = _find_axis_gutter_runs(sub_ext, sub_bg, sub_vl, axis=1, full_page_dim=full_w, min_child_span=min_w)

    h_best = max((r[2] for r in h_runs), default=-1.0)
    v_best = max((r[2] for r in v_runs), default=-1.0)

    # Stage 2: If no strong 0-deg split exists, test small-tilt (±1..3.5 deg) framed sheared gutters
    # (cleanly handles hand-drawn slightly angled gutters & skewed paper scans even with cross-gutter SFX!)
    if depth <= 2 and max(h_best, v_best) < 2.6:
        sh_h = _find_sheared_best_gutter(sub_ext, sub_bg, sub_hl, axis=0, full_page_dim=full_h, min_child_span=min_h)
        sh_v = _find_sheared_best_gutter(sub_ext, sub_bg, sub_vl, axis=1, full_page_dim=full_w, min_child_span=min_w)
        best_sh_axis = -1
        best_sh: tuple[int, int, float, float] | None = None
        if sh_h and (best_sh is None or sh_h[2] > best_sh[2]):
            best_sh_axis, best_sh = 0, sh_h
        if sh_v and (best_sh is None or sh_v[2] > best_sh[2] + 0.10):
            best_sh_axis, best_sh = 1, sh_v
        if best_sh is not None and best_sh[2] > max(h_best, v_best) + 0.15:
            s_c, e_c, _sc, slope = best_sh
            sub_h_loc, sub_w_loc = sub_ext.shape
            if best_sh_axis == 1:
                # Split along tilted vertical line x_cut(r) = nx0 + c + round(slope * (r - h/2))
                rows = np.arange(sub_h_loc)
                shifts = np.rint(slope * (rows - sub_h_loc * 0.5)).astype(np.int32)
                s_cols = np.clip(s_c + shifts, 0, sub_w_loc)
                e_cols = np.clip(e_c + shifts, 0, sub_w_loc)
                col_grid = np.arange(sub_w_loc)[None, :]
                left_ext = exterior_gutter.copy()
                right_ext = exterior_gutter.copy()
                left_ext[ny0:ny1, nx0:nx1] |= col_grid >= s_cols[:, None]
                right_ext[ny0:ny1, nx0:nx1] |= col_grid < e_cols[:, None]
                lx1 = min(nx1, nx0 + int(np.max(s_cols)))
                rx0 = max(nx0, nx0 + int(np.min(e_cols)))
                boxes_sh: list[tuple[int, int, int, int]] = []
                if lx1 - nx0 >= min_w:
                    boxes_sh.extend(
                        _recursive_panel_split(
                            left_ext, is_bg, h_line, v_line, nx0, ny0, lx1, ny1, min_w, min_h, full_w, full_h, depth + 1
                        )
                    )
                if nx1 - rx0 >= min_w:
                    boxes_sh.extend(
                        _recursive_panel_split(
                            right_ext, is_bg, h_line, v_line, rx0, ny0, nx1, ny1, min_w, min_h, full_w, full_h, depth + 1
                        )
                    )
                if boxes_sh:
                    return boxes_sh
            else:
                cols = np.arange(sub_w_loc)
                shifts = np.rint(slope * (cols - sub_w_loc * 0.5)).astype(np.int32)
                s_rows = np.clip(s_c + shifts, 0, sub_h_loc)
                e_rows = np.clip(e_c + shifts, 0, sub_h_loc)
                row_grid = np.arange(sub_h_loc)[:, None]
                top_ext = exterior_gutter.copy()
                bot_ext = exterior_gutter.copy()
                top_ext[ny0:ny1, nx0:nx1] |= row_grid >= s_rows[None, :]
                bot_ext[ny0:ny1, nx0:nx1] |= row_grid < e_rows[None, :]
                ty1 = min(ny1, ny0 + int(np.max(s_rows)))
                by0 = max(ny0, ny0 + int(np.min(e_rows)))
                boxes_sh = []
                if ty1 - ny0 >= min_h:
                    boxes_sh.extend(
                        _recursive_panel_split(
                            top_ext, is_bg, h_line, v_line, nx0, ny0, nx1, ty1, min_w, min_h, full_w, full_h, depth + 1
                        )
                    )
                if ny1 - by0 >= min_h:
                    boxes_sh.extend(
                        _recursive_panel_split(
                            bot_ext, is_bg, h_line, v_line, nx0, by0, nx1, ny1, min_w, min_h, full_w, full_h, depth + 1
                        )
                    )
                if boxes_sh:
                    return boxes_sh

    if not h_runs and not v_runs:
        # Stage 3: Fallback to Exterior-Aware Solid-Component Decomposition for steeply slanted / diagonal
        # trapezoidal panels (only accepts if nearly all foreground is cleanly covered by solid enclosed blobs!)
        if depth <= 2:
            solid_mask = ~sub_ext
            fg_total = int(np.sum(solid_mask))
            if fg_total > 0:
                raw_comps = _connected_components_with_stats(
                    solid_mask,
                    min_pixel_area=max(200, int(full_w * full_h * 0.03)),
                    min_bbox_area=max(250, int(full_w * full_h * 0.035)),
                )
                valid_comps: list[tuple[int, int, int, int, int, float]] = []
                for cx, cy, cw, ch, pcnt in raw_comps:
                    gx, gy = nx0 + cx, ny0 + cy
                    if cw < min_w or ch < min_h:
                        continue
                    if (gy + ch) <= full_h * 0.05 or gy >= full_h * 0.95:
                        continue
                    fill_r = pcnt / float(max(1, cw * ch))
                    if fill_r >= 0.55:
                        valid_comps.append((gx, gy, cw, ch, pcnt, fill_r))
                if 2 <= len(valid_comps) <= 9:
                    avg_fill = sum(c[5] for c in valid_comps) / len(valid_comps)
                    covered_fg = sum(c[4] for c in valid_comps) / float(fg_total)
                    max_pair_iou = 0.0
                    for i in range(len(valid_comps)):
                        for j in range(i + 1, len(valid_comps)):
                            max_pair_iou = max(max_pair_iou, _rect_iou(valid_comps[i][:4], valid_comps[j][:4]))
                    if avg_fill >= 0.68 and covered_fg >= 0.85 and max_pair_iou < 0.25:
                        return [(gx, gy, cw, ch) for gx, gy, cw, ch, _, _ in valid_comps]
        return [(nx0, ny0, nx1 - nx0, ny1 - ny0)]

    # Prefer horizontal tier splits on ties (authentic manga reading tiers), unless vertical split is clearly cleaner
    split_horizontal = bool(h_runs) and (not v_runs or h_best >= v_best - 0.15)

    if split_horizontal:
        # Apply high-confidence clean tier cuts first so weaker cuts only run inside their actual sub-tiers
        strong_h = [r for r in h_runs if r[2] >= 2.8]
        use_h = strong_h if strong_h else h_runs
        cuts = [0]
        for s, e, _ in use_h:
            cuts.append(s)
            cuts.append(e)
        cuts.append(ny1 - ny0)
        boxes: list[tuple[int, int, int, int]] = []
        for i in range(0, len(cuts), 2):
            ry0, ry1 = ny0 + cuts[i], ny0 + cuts[i + 1]
            if ry1 - ry0 >= min_h:
                boxes.extend(
                    _recursive_panel_split(
                        exterior_gutter, is_bg, h_line, v_line, nx0, ry0, nx1, ry1, min_w, min_h, full_w, full_h, depth + 1
                    )
                )
        if boxes:
            return boxes

    if v_runs:
        strong_v = [r for r in v_runs if r[2] >= 2.8]
        use_v = strong_v if strong_v else v_runs
        cuts = [0]
        for s, e, _ in use_v:
            cuts.append(s)
            cuts.append(e)
        cuts.append(nx1 - nx0)
        boxes = []
        for i in range(0, len(cuts), 2):
            rx0, rx1 = nx0 + cuts[i], nx0 + cuts[i + 1]
            if rx1 - rx0 >= min_w:
                boxes.extend(
                    _recursive_panel_split(
                        exterior_gutter, is_bg, h_line, v_line, rx0, ny0, rx1, ny1, min_w, min_h, full_w, full_h, depth + 1
                    )
                )
        if boxes:
            return boxes

    return [(nx0, ny0, nx1 - nx0, ny1 - ny0)]


def _filter_noise_and_nested_rects(
    rects: list[tuple[int, int, int, int]],
    orig_w: int,
    orig_h: int,
) -> list[tuple[int, int, int, int]]:
    """Filter tiny fragments (<2.5% area), outer-4% folio slivers, and strictly nested duplicate boxes."""
    page_area = float(max(1, orig_w * orig_h))
    min_area = page_area * 0.025
    top_folio_y = orig_h * 0.045
    bot_folio_y = orig_h * 0.955
    left_folio_x = orig_w * 0.04
    right_folio_x = orig_w * 0.96

    kept: list[tuple[int, int, int, int]] = []
    for ox, oy, ow, oh in rects:
        if ow <= 0 or oh <= 0:
            continue
        if (ow * oh) < min_area:
            continue
        # Reject narrow margin strips lying completely inside the outer 4.5% top/bottom or 4% left/right edge
        if (oy + oh) <= top_folio_y or oy >= bot_folio_y:
            continue
        if (ox + ow) <= left_folio_x or ox >= right_folio_x:
            continue
        if oh < orig_h * 0.05 or ow < orig_w * 0.05:
            continue
        kept.append((ox, oy, ow, oh))

    # Drop boxes strictly contained inside a significantly larger box
    deduped: list[tuple[int, int, int, int]] = []
    for i, a in enumerate(kept):
        ax0, ay0, aw, ah = a
        ax1, ay1 = ax0 + aw, ay0 + ah
        contained = False
        for j, b in enumerate(kept):
            if i == j:
                continue
            bx0, by0, bw, bh = b
            bx1, by1 = bx0 + bw, by0 + bh
            if bw * bh > aw * ah * 1.15:
                ix0, iy0 = max(ax0, bx0), max(ay0, by0)
                ix1, iy1 = min(ax1, bx1), min(ay1, by1)
                if ix1 > ix0 and iy1 > iy0:
                    if ((ix1 - ix0) * (iy1 - iy0)) / float(aw * ah) > 0.88:
                        contained = True
                        break
        if not contained:
            deduped.append(a)

    return deduped


def _prepare_cv_maps(img: Image.Image) -> dict[str, Any]:
    """Compute downsampled RGB, luma, chroma, full-bleed status, exterior gutter mask, and straight border maps."""
    orig_w, orig_h = img.size
    scale = min(1.0, 720.0 / max(orig_w, 1))
    sw = max(64, int(round(orig_w * scale)))
    sh = max(64, int(round(orig_h * scale)))
    # BILINEAR preserves thin 1-2px hand-drawn black frame lines cleanly (unlike NEAREST which can drop them)
    small = np.asarray(img.resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32)
    gray = 0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2]
    chroma = np.max(small, axis=2) - np.min(small, axis=2)

    is_full_bleed, bg_color, bg_luma = _detect_full_bleed_and_bg(small, gray, chroma)
    color_dist = np.linalg.norm(small - bg_color[None, None, :], axis=2)
    if bg_luma >= 128.0:
        is_bg = (color_dist < 28.0) & (gray > bg_luma - 38.0)
        is_ink = (gray < bg_luma - 45.0) | (color_dist > 42.0)
    else:
        is_bg = (color_dist < 28.0) & (gray < bg_luma + 38.0)
        is_ink = (gray > bg_luma + 45.0) | (color_dist > 42.0)

    # Seal 1-pixel hairline gaps in panel borders WITHOUT shrinking open gutters!
    ink_sealed = is_ink.copy()
    if sh >= 3 and sw >= 3:
        ink_sealed[1:-1, 1:-1] |= (
            (is_ink[1:-1, :-2] & is_ink[1:-1, 2:])
            | (is_ink[:-2, 1:-1] & is_ink[2:, 1:-1])
            | (is_ink[:-2, :-2] & is_ink[2:, 2:])
            | (is_ink[:-2, 2:] & is_ink[2:, :-2])
        )

    walkable = is_bg & (~ink_sealed)
    exterior_gutter = _scanline_border_flood(walkable)
    h_line, v_line = _compute_line_maps(is_ink, is_bg, gray)

    return {
        "orig_w": orig_w,
        "orig_h": orig_h,
        "scale": scale,
        "sw": sw,
        "sh": sh,
        "is_full_bleed": is_full_bleed,
        "bg_color": bg_color,
        "bg_luma": bg_luma,
        "is_bg": is_bg,
        "is_ink": is_ink,
        "exterior_gutter": exterior_gutter,
        "h_line": h_line,
        "v_line": v_line,
    }


def assess_cv_segmentation(
    image_path: str | Path,
    *,
    reading_direction: ReadingDirection = ReadingDirection.RTL,
) -> PanelSegmentationAssessment:
    """Run universal CV panel segmentation and return boxes along with confidence & VLM escalation flags."""
    img = Image.open(image_path).convert("RGB")
    maps = _prepare_cv_maps(img)
    orig_w, orig_h = maps["orig_w"], maps["orig_h"]
    sw, sh, scale = maps["sw"], maps["sh"], maps["scale"]

    # High-confidence single full-bleed scene (e.g. 3D CG frame, full-bleed illustration/cover)
    if maps["is_full_bleed"]:
        return PanelSegmentationAssessment(
            page_size=(orig_w, orig_h),
            rects=[(0, 0, orig_w, orig_h)],
            confidence=0.95,
            is_full_bleed=True,
            needs_vlm=False,
            method="cv_full_bleed",
            reasons=["continuous full-bleed canvas without full-span gutters"],
        )

    exterior_gutter = maps["exterior_gutter"]
    is_bg = maps["is_bg"]
    h_line = maps["h_line"]
    v_line = maps["v_line"]

    min_w = max(24, int(sw * 0.13))
    min_h = max(24, int(sh * 0.085))
    raw_boxes = _recursive_panel_split(
        exterior_gutter, is_bg, h_line, v_line, 0, 0, sw, sh, min_w, min_h, sw, sh, depth=0
    )

    # Exterior-aware Connected Components fallback (cleanly handles slanted/diagonal/irregular framed panels
    # WITHOUT chopping enclosed white-sky panels because `~exterior_gutter` keeps interiors solid!)
    if len(raw_boxes) <= 1:
        solid_panels = ~exterior_gutter
        cc_boxes = _connected_components_bboxes(
            solid_panels,
            min_pixel_area=int(sw * sh * 0.03),
            min_bbox_area=int(sw * sh * 0.04),
        )
        # Filter out folio specks and tiny blobs before accepting CC fallback
        cc_valid = [
            b
            for b in cc_boxes
            if b[2] >= min_w and b[3] >= min_h and not (b[1] + b[3] <= sh * 0.05 or b[1] >= sh * 0.95)
        ]
        if 2 <= len(cc_valid) <= 9:
            raw_boxes = cc_valid

    if not raw_boxes:
        raw_boxes = [(0, 0, sw, sh)]

    inv = 1.0 / scale
    scaled: list[tuple[int, int, int, int]] = []
    for bx, by, bw, bh in raw_boxes:
        ox = max(0, int(round(bx * inv)))
        oy = max(0, int(round(by * inv)))
        ow = min(orig_w - ox, max(1, int(round(bw * inv))))
        oh = min(orig_h - oy, max(1, int(round(bh * inv))))
        scaled.append((ox, oy, ow, oh))

    filtered = _filter_noise_and_nested_rects(scaled, orig_w, orig_h)
    if not filtered:
        filtered = [(0, 0, orig_w, orig_h)]

    ordered = sort_rects_in_reading_order(filtered, reading_direction=reading_direction)

    # Compute universal CV confidence & determine whether hybrid mode should escalate to VLM
    reasons: list[str] = []
    confidence = 0.90
    page_area = float(max(1, orig_w * orig_h))

    if len(ordered) > 7:
        confidence -= 0.35
        reasons.append(f"high panel count ({len(ordered)} > 7), possible over-segmentation")

    for rx, ry, rw, rh in ordered:
        ar = rw / float(max(1, rh))
        if ar > 6.5 or ar < (1.0 / 6.5):
            confidence -= 0.30
            reasons.append(f"extreme panel aspect ratio ({ar:.2f})")
            break

    # If only 1 panel was detected on a non-full-bleed page, check if significant interior white bands
    # or multiple strong straight border lines suggest missed diagonal/complex gutters!
    if len(ordered) == 1:
        ext_interior = exterior_gutter[int(sh * 0.08) : int(sh * 0.92), int(sw * 0.08) : int(sw * 0.92)]
        ext_interior_frac = float(np.mean(ext_interior)) if ext_interior.size else 0.0
        strong_h_lines = int(np.sum(np.mean(h_line, axis=1) > 0.45))
        strong_v_lines = int(np.sum(np.mean(v_line, axis=0) > 0.45))
        if ext_interior_frac > 0.12 and (strong_h_lines >= 4 or strong_v_lines >= 4):
            confidence -= 0.35
            reasons.append(
                f"single panel detected despite interior exterior-gutter ({ext_interior_frac:.2f}) and multiple frame lines"
            )

    # Check suspiciously low coverage or heavy mutual overlap
    total_box_area = sum(rw * rh for _, _, rw, rh in ordered)
    non_margin_area = float(np.sum(~exterior_gutter)) * (inv * inv)
    if non_margin_area > page_area * 0.25 and total_box_area < non_margin_area * 0.55:
        confidence -= 0.25
        reasons.append("detected panels cover less than 55% of foreground content")

    for i in range(len(ordered)):
        for j in range(i + 1, len(ordered)):
            if _rect_iou(ordered[i], ordered[j]) > 0.35:
                confidence -= 0.30
                reasons.append("significant mutual panel overlap")
                break

    confidence = max(0.05, min(0.99, confidence))
    return PanelSegmentationAssessment(
        page_size=(orig_w, orig_h),
        rects=ordered,
        confidence=round(confidence, 3),
        is_full_bleed=False,
        needs_vlm=(confidence < 0.72),
        method="cv",
        reasons=reasons,
    )


def detect_panels_from_page(
    image_path: str | Path,
    *,
    reading_direction: ReadingDirection = ReadingDirection.RTL,
) -> tuple[tuple[int, int], list[tuple[int, int, int, int]]]:
    """Automatically segment a manga page image into ordered panel bounding boxes (x, y, w, h).

    Works cleanly across white-gutter, dark-gutter, enclosed white-sky frames, cross-gutter SFX,
    page-number margins, and continuous full-bleed 3D/color single-frame comics.
    """
    assessment = assess_cv_segmentation(image_path, reading_direction=reading_direction)
    return assessment.page_size, assessment.rects


def _render_page_grid_overlay(image_path: str | Path, dest_path: Path) -> None:
    """Render a 0.1-step semi-transparent red coordinate grid overlay onto a manga page for VLM panel detection."""
    img = Image.open(image_path).convert("RGBA")
    w, h = img.size
    max_edge = 1200
    if max(w, h) > max_edge:
        s = max_edge / float(max(w, h))
        img = img.resize((max(1, int(round(w * s))), max(1, int(round(h * s)))), Image.Resampling.LANCZOS)
        w, h = img.size

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", size=max(13, int(min(w, h) * 0.022)))
    except Exception:
        font = ImageFont.load_default()

    line_col = (220, 38, 38, 130)
    label_bg = (220, 38, 38, 200)
    for i in range(1, 10):
        frac = i / 10.0
        x = int(round(w * frac))
        y = int(round(h * frac))
        draw.line([(x, 0), (x, h)], fill=line_col, width=1)
        draw.line([(0, y), (w, y)], fill=line_col, width=1)
        lbl = f".{i}"
        draw.rectangle([x - 11, 2, x + 12, 19], fill=label_bg)
        draw.text((x + 1, 10), lbl, fill=(255, 255, 255, 255), font=font, anchor="mm")
        draw.rectangle([2, y - 9, 25, y + 9], fill=label_bg)
        draw.text((13, y), lbl, fill=(255, 255, 255, 255), font=font, anchor="mm")

    merged = Image.alpha_composite(img, overlay).convert("RGB")
    merged.save(dest_path, format="JPEG", quality=90)


def _snap_rect_to_pixel_edges(
    rect: tuple[int, int, int, int],
    maps: dict[str, Any],
) -> tuple[int, int, int, int]:
    """Refine VLM-predicted panel box edges by snapping onto nearby crisp ink borders / gutter transitions."""
    orig_w, orig_h = maps["orig_w"], maps["orig_h"]
    scale = maps["scale"]
    sw, sh = maps["sw"], maps["sh"]
    if maps["is_full_bleed"]:
        return rect

    h_line: np.ndarray = maps["h_line"]
    v_line: np.ndarray = maps["v_line"]
    ext: np.ndarray = maps["exterior_gutter"]

    x0, y0, rw, rh = rect
    x1, y1 = x0 + rw, y0 + rh
    sx0 = max(0, min(sw - 1, int(round(x0 * scale))))
    sy0 = max(0, min(sh - 1, int(round(y0 * scale))))
    sx1 = max(sx0 + 1, min(sw, int(round(x1 * scale))))
    sy1 = max(sy0 + 1, min(sh, int(round(y1 * scale))))

    win_y = max(4, int(sh * 0.032))
    win_x = max(4, int(sw * 0.032))

    # Snap top edge if not already at page boundary
    if sy0 > int(sh * 0.015):
        lo, hi = max(0, sy0 - win_y), min(sh - 1, sy0 + win_y)
        scores = np.mean(h_line[lo : hi + 1, sx0:sx1], axis=1)
        best_rel = int(np.argmax(scores))
        if float(scores[best_rel]) >= 0.40:
            sy0 = lo + best_rel

    # Snap bottom edge
    if sy1 < int(sh * 0.985):
        lo, hi = max(0, sy1 - win_y), min(sh - 1, sy1 + win_y)
        scores = np.mean(h_line[lo : hi + 1, sx0:sx1], axis=1)
        best_rel = int(np.argmax(scores))
        if float(scores[best_rel]) >= 0.40:
            sy1 = min(sh, lo + best_rel + 1)

    # Snap left edge
    if sx0 > int(sw * 0.015):
        lo, hi = max(0, sx0 - win_x), min(sw - 1, sx0 + win_x)
        scores = np.mean(v_line[sy0:sy1, lo : hi + 1], axis=0)
        best_rel = int(np.argmax(scores))
        if float(scores[best_rel]) >= 0.40:
            sx0 = lo + best_rel

    # Snap right edge
    if sx1 < int(sw * 0.985):
        lo, hi = max(0, sx1 - win_x), min(sw - 1, sx1 + win_x)
        scores = np.mean(v_line[sy0:sy1, lo : hi + 1], axis=0)
        best_rel = int(np.argmax(scores))
        if float(scores[best_rel]) >= 0.40:
            sx1 = min(sw, lo + best_rel + 1)

    # Guard against snapping collapsing a box or losing exterior alignment
    if sx1 <= sx0 + 16 or sy1 <= sy0 + 16:
        return rect
    # If snapped box is empty exterior gutter, keep original VLM box
    if float(np.mean(ext[sy0:sy1, sx0:sx1])) > 0.92:
        return rect

    inv = 1.0 / scale
    nx0 = max(0, int(round(sx0 * inv)))
    ny0 = max(0, int(round(sy0 * inv)))
    nx1 = min(orig_w, int(round(sx1 * inv)))
    ny1 = min(orig_h, int(round(sy1 * inv)))
    if (nx1 - nx0) < 16 or (ny1 - ny0) < 16:
        return rect
    return (nx0, ny0, nx1 - nx0, ny1 - ny0)


async def detect_panels_with_vlm(
    image_path: str | Path,
    llm: LLMProvider,
    *,
    reading_direction: ReadingDirection = ReadingDirection.RTL,
    cv_hint_rects: list[tuple[int, int, int, int]] | None = None,
) -> tuple[tuple[int, int], list[tuple[int, int, int, int]]]:
    """Use a Vision LLM with a 0.1-step red coordinate grid overlay to detect panels, then snap & validate edges."""
    img = Image.open(image_path).convert("RGB")
    maps = _prepare_cv_maps(img)
    orig_w, orig_h = maps["orig_w"], maps["orig_h"]

    hint_txt = ""
    if cv_hint_rects:
        norm_hints = [
            [
                round(rx / orig_w, 3),
                round(ry / orig_h, 3),
                round((rx + rw) / orig_w, 3),
                round((ry + rh) / orig_h, 3),
            ]
            for rx, ry, rw, rh in cv_hint_rects
        ]
        hint_txt = f"\n纯 CV 初步候选框（仅供参考，若有漏切、误切或包含页码请直接修正）：{json.dumps(norm_hints)}"

    user_prompt = (
        f"请检测这张漫画页面（原始尺寸 {orig_w}x{orig_h}，阅读方向：{reading_direction.value.upper()}）中的所有真实画格矩形框。"
        f"{hint_txt}\n严格按 JSON 格式返回 `is_single_frame` 与 `panels`。"
    )

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
        grid_path = Path(tf.name)
    try:
        _render_page_grid_overlay(image_path, grid_path)
        raw = await llm.chat_vision(
            PANEL_SEGMENT_VLM_SYSTEM_PROMPT, user_prompt, [grid_path], json_mode=True, temperature=0.1
        )
        data = extract_json_object(raw)
    except Exception:
        fallback = cv_hint_rects if cv_hint_rects else [(0, 0, orig_w, orig_h)]
        return (orig_w, orig_h), sort_rects_in_reading_order(fallback, reading_direction=reading_direction)
    finally:
        grid_path.unlink(missing_ok=True)

    if bool(data.get("is_single_frame", False)):
        return (orig_w, orig_h), [(0, 0, orig_w, orig_h)]

    parsed: list[tuple[int, int, int, int]] = []
    for item in data.get("panels") or []:
        box = item.get("box") if isinstance(item, dict) else item
        if not isinstance(box, list) or len(box) != 4:
            continue
        try:
            fx0, fy0, fx1, fy1 = (max(0.0, min(1.0, float(v))) for v in box)
        except (TypeError, ValueError):
            continue
        if fx1 <= fx0 + 0.04 or fy1 <= fy0 + 0.04:
            continue
        px0 = int(round(fx0 * orig_w))
        py0 = int(round(fy0 * orig_h))
        px1 = int(round(fx1 * orig_w))
        py1 = int(round(fy1 * orig_h))
        snapped = _snap_rect_to_pixel_edges((px0, py0, max(1, px1 - px0), max(1, py1 - py0)), maps)
        # Skip heavy duplicates (IoU > 0.72)
        if any(_rect_iou(snapped, existing) > 0.72 for existing in parsed):
            continue
        parsed.append(snapped)

    validated = _filter_noise_and_nested_rects(parsed, orig_w, orig_h)
    if not validated:
        fallback = cv_hint_rects if cv_hint_rects else [(0, 0, orig_w, orig_h)]
        return (orig_w, orig_h), sort_rects_in_reading_order(fallback, reading_direction=reading_direction)

    ordered = sort_rects_in_reading_order(validated, reading_direction=reading_direction)
    return (orig_w, orig_h), ordered


async def segment_page_hybrid(
    image_path: str | Path,
    llm: LLMProvider | None = None,
    *,
    mode: str = "hybrid",
    reading_direction: ReadingDirection = ReadingDirection.RTL,
) -> tuple[tuple[int, int], list[tuple[int, int, int, int]]]:
    """Hybrid CV + VLM comic panel segmentation.

    - `mode="cv"`: Pure CV fast segmentation (zero LLM calls).
    - `mode="vlm"`: Always refine with Vision LLM + 0.1-step red coordinate grid (falls back to CV if `llm is None`).
    - `mode="hybrid"`: Uses CV first; escalates to VLM grid verification only when CV confidence is low.
    """
    mode_norm = (mode or "hybrid").strip().lower()
    if mode_norm not in {"cv", "vlm", "hybrid"}:
        raise ValueError(f"Unsupported segmentation mode '{mode}'. Expected 'cv', 'vlm', or 'hybrid'.")

    cv_res = assess_cv_segmentation(image_path, reading_direction=reading_direction)
    if mode_norm == "cv" or llm is None:
        return cv_res.page_size, cv_res.rects

    if mode_norm == "hybrid" and not cv_res.needs_vlm:
        return cv_res.page_size, cv_res.rects

    return await detect_panels_with_vlm(
        image_path,
        llm,
        reading_direction=reading_direction,
        cv_hint_rects=cv_res.rects,
    )


_VISIBILITY_RANK: dict[str, int] = {
    "medium_front": 7,
    "full_front": 6,
    "closeup_front": 5,
    "profile": 3,
    "back": 2,
    "silhouette": 1,
    "partial_limb": 0,
}

# Generic transient emotion/pose/sleep/silhouette state names that MUST NOT spawn separate Wave-2 character sheets!
_FAKE_EMOTION_STATE_RE = re.compile(
    r"(?:^|[_\-\s])(cry(?:ing)?|weep(?:ing)?|tear(?:ful|s)?|sob(?:bing)?|"
    r"sleep(?:ing)?|asleep|wak(?:e|ing)|groggy|drowsy|tired|unconscious|faint(?:ed|ing)?|passed[_\-\s]?out|"
    r"shock(?:ed)?|surpris(?:ed)?|anger|angry|furious|smil(?:e|ing)|laugh(?:ing)?|blush(?:ing)?|"
    r"scared|frightened|panick(?:ed|ing)?|nervous|confused|flustered|sweat(?:ing)?|serious|calm|staring|"
    r"silhouette|shadow(?:ed)?|back[_\-\s]?view|profile|close[_\-\s]?up|"
    r"hand[_\-\s]?only|partial[_\-\s]?limb|reaching|pointing|attack(?:ing)?|punch(?:ing)?|running|sitting|standing)(?:$|[_\-\s])",
    re.I,
)
_REAL_TRANSFORM_DESC_RE = re.compile(
    r"\b(armor|armour|costume|outfit|uniform|suit|bodysuit|jumpsuit|dress|robe|kimono|hoodie|jacket|cloak|cape|"
    r"goggles|helmet|mask|visor|wings|horns|monster|demon|giant|transformed|transformation|mecha|cyborg|"
    r"battle[\s-]?damaged|torn\s+(?:cape|clothes|suit|shirt|coat|jacket|armor)|scorched|shattered\s+armor)\b",
    re.I,
)
_INSET_PHRASE_RE = re.compile(
    r"\b(?:(?:split[\s-]?screen(?:\s+composition|\s+layout)?|split\s+composition)"
    r"(?:\s*(?:with|and|,)\s*(?:an?\s+)?(?:picture[\s-]?in[\s-]?picture|inset\s+(?:panel|frame|box|window|cutaway|vignette)))?"
    r"|picture[\s-]?in[\s-]?picture"
    r"|inset\s+(?:panel|frame|box|window|cutaway|vignette))\b",
    re.I,
)
_INVALID_SPEAKER_VALUES: frozenset[str] = frozenset({"none", "null", "n/a", "unknown", "旁白", "narration", "sfx", "拟声词", "音效"})

# Generic watermark / scanlation credit / website / bare-folio filters (strictly universal, zero work-specific strings)
_WATERMARK_TEXT_RE = re.compile(
    r"(?:https?://|www\.|\b[a-z0-9-]+\.(?:com|net|org|moe|cn|jp|cc|tv|me)\b|"
    r"\bpixiv\b|\bfanbox\b|\bpatreon\b|\btwitter\b|\bweibo\b|"
    r"汉化|漢化|嵌字|修图|修圖|扫图|掃圖|图源|圖源|校对|校對|仅供试看|僅供試看|交流学习|交流學習|"
    r"scanlation|translated\s+by|typeset\s+by|redraw\s+by|cleaned\s+by|raw\s+provider)",
    re.I,
)
_BARE_PAGE_NUM_RE = re.compile(r"^[\s\-—~·\[\]()pP\.#第页頁]*\d{1,4}[\s\-—~·\[\]()页頁]*$")
_sanitize_cjk_sfx = sanitize_cjk_sfx


def _is_watermark_or_noise_text(text: str, kind: BubbleKind) -> bool:
    s = text.strip()
    if not s:
        return True
    if _WATERMARK_TEXT_RE.search(s):
        return True
    if kind in (BubbleKind.NARRATION, BubbleKind.SFX, BubbleKind.TITLE) and _BARE_PAGE_NUM_RE.fullmatch(s):
        return True
    return False


def _clean_overlay_text(text: str, kind: BubbleKind, target_language: str) -> str:
    s = text.strip()
    if _is_watermark_or_noise_text(s, kind):
        return ""
    is_cjk = target_language.lower().startswith(("zh", "ja"))
    out = normalize_cjk_punctuation(s, is_cjk=is_cjk)
    if kind == BubbleKind.SFX and target_language.lower().startswith("zh"):
        out = _sanitize_cjk_sfx(out)
    return out


def _is_fake_transient_state(state_name: str, state_desc: str) -> bool:
    """Return True when a VLM-proposed `state_variant` is only a transient emotion/pose/sleep/silhouette state."""
    if not state_name:
        return True
    if _is_costume_or_world_override(state_name, state_desc):
        return False
    if _REAL_TRANSFORM_DESC_RE.search(state_name):
        return False
    if _FAKE_EMOTION_STATE_RE.search(state_name):
        if _REAL_TRANSFORM_DESC_RE.search(state_desc or ""):
            return False
        return True
    return False


def _clean_action_inset_phrases(action: str) -> str:
    """Rewrite accidental picture-in-picture / split-screen wording into cohesive single-camera phrasing."""
    if not action:
        return ""
    out = _INSET_PHRASE_RE.sub("cohesive single-camera cinematic framing", action)
    out = re.sub(
        r"(cohesive single-camera cinematic framing)(?:\s*(?:,|with|and)\s*(?:an?\s+)?\1)+",
        r"\1",
        out,
        flags=re.I,
    )
    return clean_prompt_placeholders_and_ids(out)


def _resolve_pose_fidelity(
    pose_fidelity: str,
    redraw_mode: RedrawMode,
    layout_mode: RedrawLayoutMode,
    source_domain: SourceDomain,
) -> Literal["strict", "balanced", "creative"]:
    pf = (pose_fidelity or "auto").lower().strip()
    if pf in ("strict", "balanced", "creative"):
        return pf  # type: ignore[return-value]
    if layout_mode == RedrawLayoutMode.RECOMPOSE:
        return "creative"
    if redraw_mode == RedrawMode.COLORIZE:
        return "strict"
    if redraw_mode == RedrawMode.REMASTER and source_domain == SourceDomain.SKETCH:
        return "balanced"
    return "balanced"


def _choose_best_template_for_units(
    units: list[dict[str, Any]],
    style: StyleSpec,
    *,
    last_template_id: str | None,
    recent_templates: list[str],
) -> str:
    """Pick a non-repeating professional polygon template whose slot aspect ratios best fit the source panels.

    Strongly penalizes any slot exceeding 1.65x aspect-ratio mismatch against its source crop so portrait
    source frames naturally choose portrait-balanced templates instead of extreme 21:9 horizontal strips!
    """
    n = len(units)
    cands = [t for t in PAGE_TEMPLATES.values() if t.panel_count == n]
    if not cands:
        return choose_template(n, style.genre_tone, last_template_id=last_template_id, recent_templates=recent_templates)

    def _template_cost(tpl_id: str) -> tuple[float, float]:
        slots = materialize_template(tpl_id, style)
        cost = 0.0
        worst_ratio = 1.0
        for u, slot in zip(units, slots):
            src_ar = max(0.2, min(5.0, float(u["src_w"]) / float(max(1, u["src_h"]))))
            slot_ar = max(0.2, min(5.0, float(slot.rect[2]) / float(max(1, slot.rect[3]))))
            ratio = max(src_ar / slot_ar, slot_ar / src_ar)
            worst_ratio = max(worst_ratio, ratio)
            cost += abs(math.log(src_ar / slot_ar))
            if ratio > 1.65:
                cost += (ratio - 1.65) * 4.5
            if u.get("role") == slot.suggested_role:
                cost -= 0.10
        if style.genre_tone in PAGE_TEMPLATES[tpl_id].moods:
            cost -= 0.06
        return cost, worst_ratio

    # Evaluate ALL candidates of panel_count == n; allow repeat ONLY if every non-repeating template causes severe >1.85x tearing!
    non_last = [t for t in cands if t.id != last_template_id] or cands
    recent_set = set(recent_templates[-2:])
    fresh = [t for t in non_last if t.id not in recent_set] or non_last

    scored_fresh = sorted(((t.id, *_template_cost(t.id)) for t in fresh), key=lambda x: x[1])
    best_fresh_id, best_fresh_cost, best_fresh_worst = scored_fresh[0]
    if best_fresh_worst <= 1.80:
        return best_fresh_id

    # If every fresh template has severe AR tearing (>1.80x), check full candidate list for a safe AR fit!
    scored_all = sorted(((t.id, *_template_cost(t.id)) for t in cands), key=lambda x: x[1])
    best_all_id, best_all_cost, best_all_worst = scored_all[0]
    if best_all_worst < best_fresh_worst - 0.25:
        return best_all_id
    return best_fresh_id


def _group_units_for_repanel(units: list[dict[str, Any]], panels_per_page: int = 0) -> list[list[dict[str, Any]]]:
    """Group extracted source panel units into well-paced comic pages (explicit count or rhythm/scene-aware 2-4)."""
    if not units:
        return []
    if panels_per_page > 0:
        n = max(1, min(5, panels_per_page))
        return [units[i : i + n] for i in range(0, len(units), n)]

    groups: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for u in units:
        if u.get("role") in (PanelRole.COVER,) and not cur:
            groups.append([u])
            continue
        loc_changed = bool(cur and u.get("location_id") and cur[-1].get("location_id") and u["location_id"] != cur[-1]["location_id"])
        if (loc_changed and len(cur) >= 2) or len(cur) >= 4:
            groups.append(cur)
            cur = [u]
        else:
            cur.append(u)
    if cur:
        if len(cur) == 1 and groups and len(groups[-1]) == 4 and cur[0].get("role") not in (PanelRole.IMPACT, PanelRole.COVER):
            moved = groups[-1].pop()
            cur.insert(0, moved)
        groups.append(cur)
    return groups


def _normalize_speaker_name(raw_speaker: Any, kind: BubbleKind, char_map: dict[str, CharacterBible] | None = None) -> str:
    if kind in (BubbleKind.NARRATION, BubbleKind.SFX, BubbleKind.TITLE):
        return ""
    s = str(raw_speaker or "").strip()
    if not s or s.lower() in _INVALID_SPEAKER_VALUES:
        return ""
    if char_map and s in char_map:
        return char_map[s].name
    return s


def _adapt_overlays_for_reading_direction(
    texts: list[TextOverlay],
    *,
    source_direction: ReadingDirection,
    target_direction: ReadingDirection,
) -> None:
    """Enforce intra-panel reading-order monotonicity when target reading direction differs from source (e.g. LTR->RTL)."""
    ordered = sorted(
        [t for t in texts if t.kind not in (BubbleKind.SFX, BubbleKind.TITLE)],
        key=lambda x: x.reading_order,
    )
    if len(ordered) < 2:
        return

    # If source & target reading directions are opposite, first check & fix any horizontal/vertical reading inversion
    for i in range(len(ordered) - 1):
        a, b = ordered[i], ordered[i + 1]
        dx = b.pos[0] - a.pos[0]
        dy = b.pos[1] - a.pos[1]
        inverted = (
            (target_direction == ReadingDirection.RTL and dx > 0.08 and dy < 0.20)
            or (target_direction == ReadingDirection.LTR and dx < -0.08 and dy < 0.20)
        )
        if inverted:
            if source_direction != target_direction and abs(dx) > 0.14:
                # Mirror horizontal anchor positions smoothly into target reading flow while keeping clear vertical progression
                ax, ay = a.pos
                bx, by = b.pos
                new_ax = max(0.14, min(0.86, 1.0 - ax))
                new_bx = max(0.14, min(0.86, 1.0 - bx))
                # Guarantee strict monotonicity after flip
                if target_direction == ReadingDirection.RTL and new_ax < new_bx + 0.10:
                    new_ax, new_bx = max(new_ax, 0.76), min(new_bx, 0.24)
                elif target_direction == ReadingDirection.LTR and new_ax > new_bx - 0.10:
                    new_ax, new_bx = min(new_ax, 0.24), max(new_bx, 0.76)
                a.pos = (round(new_ax, 3), round(ay, 3))
                b.pos = (round(new_bx, 3), round(max(by, ay + 0.06), 3))
            else:
                # Resolve via clear top-then-bottom vertical separation
                new_ay = max(0.14, min(a.pos[1], 0.24))
                new_by = min(0.84, max(b.pos[1], new_ay + 0.26))
                a.pos = (a.pos[0], round(new_ay, 3))
                b.pos = (b.pos[0], round(new_by, 3))


def _parse_texts_from_pinfo(
    pinfo: dict[str, Any],
    target_language: str,
    *,
    source_direction: ReadingDirection = ReadingDirection.RTL,
    target_direction: ReadingDirection = ReadingDirection.RTL,
    char_map: dict[str, CharacterBible] | None = None,
) -> list[TextOverlay]:
    texts: list[TextOverlay] = []
    for t in pinfo.get("texts") or []:
        raw_txt = str(t.get("text", "")).strip()
        if not raw_txt:
            continue
        try:
            kind = BubbleKind(str(t.get("kind", "speech")).lower().strip())
        except ValueError:
            kind = BubbleKind.SPEECH
        cleaned = _clean_overlay_text(raw_txt, kind, target_language)
        if not cleaned:
            continue
        pos = t.get("pos") or [0.25, 0.20]
        tail = t.get("tail_target")
        try:
            px = max(0.08, min(0.92, float(pos[0])))
            py = max(0.08, min(0.92, float(pos[1])))
        except Exception:
            px, py = 0.25, 0.20
        tail_pt = None
        if isinstance(tail, list) and len(tail) == 2 and kind not in (BubbleKind.NARRATION, BubbleKind.SFX, BubbleKind.TITLE):
            try:
                tail_pt = (max(0.04, min(0.96, float(tail[0]))), max(0.04, min(0.96, float(tail[1]))))
            except Exception:
                tail_pt = None
        rot = 0.0
        try:
            raw_rot = float(t.get("rotation", 0.0))
            rot = max(-24.0, min(24.0, raw_rot)) if kind == BubbleKind.SFX else 0.0
        except Exception:
            rot = 0.0
        texts.append(
            TextOverlay(
                kind=kind,
                speaker=_normalize_speaker_name(t.get("speaker", ""), kind, char_map),
                text=cleaned,
                pos=(px, py),
                tail_target=tail_pt,
                inverted=bool(t.get("inverted", False)),
                rotation=rot,
                reading_order=len(texts) + 1,
            )
        )
    _adapt_overlays_for_reading_direction(
        texts, source_direction=source_direction, target_direction=target_direction
    )
    return texts


def _lock_consecutive_prev_panel_refs(pages: list[PageSpec]) -> None:
    """Auto-enable `include_prev_panel_ref` across consecutive same-location, same-state panels within each page."""
    for page in pages:
        prev: PanelSpec | None = None
        for p in page.panels:
            if prev is not None and p.location_id and p.location_id == prev.location_id:
                shared_chars = set(p.character_ids) & set(prev.character_ids)
                state_switched = any(
                    (p.character_states or {}).get(cid, "") != (prev.character_states or {}).get(cid, "")
                    for cid in shared_chars
                )
                if not state_switched:
                    p.include_prev_panel_ref = True
            prev = p


def _fold_fake_character_states(
    char_map: dict[str, CharacterBible],
    all_units: list[dict[str, Any]],
    char_state_crop_candidates: dict[str, list[tuple[int, int, str]]],
    extra_dropped: dict[str, list[str]] | None = None,
    prior_state_descs: dict[tuple[str, str], str] | None = None,
) -> None:
    """Fold transient emotion/sleep/pose/silhouette & reconciled-out states into panel actions."""
    drop_map: dict[str, set[str]] = {cid: set(st_list) for cid, st_list in (extra_dropped or {}).items()}
    for cid, ch in char_map.items():
        for sk, sv_desc in list(ch.state_variants.items()):
            if _is_fake_transient_state(sk, sv_desc):
                drop_map.setdefault(cid, set()).add(sk)
    # Also catch any orphaned panel `character_states` removed during LLM reconciliation even if omitted from `dropped_states`!
    for u in all_units:
        for cid, sk in list((u.get("character_states") or {}).items()):
            ch = char_map.get(cid)
            if ch is None or (sk and sk not in ch.state_variants):
                drop_map.setdefault(cid, set()).add(sk)

    for cid, states_to_drop in drop_map.items():
        ch = char_map.get(cid)
        for sk in states_to_drop:
            sv_desc = (ch.state_variants.pop(sk, "") if ch else "") or (prior_state_descs or {}).get((cid, sk), "")
            char_state_crop_candidates.pop(f"{cid}:{sk}", None)
            for u in all_units:
                if u["character_states"].get(cid) == sk:
                    u["character_states"].pop(cid, None)
                    if sv_desc and sv_desc.lower() not in (u["action_and_expression"] or "").lower():
                        prefix = u["action_and_expression"].rstrip(". ")
                        u["action_and_expression"] = f"{prefix}; {sv_desc}" if prefix else sv_desc


class MangaRedrawDirector:
    """Universal Manga-to-Manga (Redraw / Remaster / Colorize / 3D<->2D / Repanel / Recompose) director."""

    def __init__(self, llm: LLMProvider) -> None:
        self.llm = llm

    async def _reconcile_global_bible(
        self,
        *,
        title: str,
        target_style: StyleSpec,
        redraw_mode: RedrawMode,
        char_map: dict[str, CharacterBible],
        loc_map: dict[str, LocationBible],
        analyzed_pages_meta: list[dict[str, Any]],
        all_source_units: list[dict[str, Any]],
        char_crop_candidates: dict[str, list[tuple[int, int, str]]],
        char_state_crop_candidates: dict[str, list[tuple[int, int, str]]],
        loc_crop_candidates: dict[str, list[tuple[int, int, str]]],
    ) -> None:
        """Full-episode retrospective bible reconciliation pass.

        Merges fragmented limb/silhouette characters & split close-up locations, backfills full-body outfits
        discovered on later pages, merges split transformation outfits, drops transient emotion states, and
        enforces unified color-lock or strict monochrome vocabulary across the entire episode!
        """
        if not char_map and not loc_map:
            return

        pages_digest = [
            {
                "page": pm["page_idx"],
                "summary": pm["summary"],
                "location_id": pm["location_id"],
                "panels": [
                    {
                        "src": f"p{u['src_page']}_{u['src_index']}",
                        "role": u["role"].value,
                        "characters": u["character_ids"],
                        "states": u["character_states"],
                        "beat": u["beat_summary"],
                        "texts": [t.text for t in u["texts"]],
                    }
                    for u in pm["units"]
                ],
            }
            for pm in analyzed_pages_meta
        ]
        chars_payload = [
            {
                "id": c.id,
                "name": c.name,
                "gender_tag": c.gender_tag,
                "age_appearance": c.age_appearance,
                "slots": c.slots.model_dump(),
                "state_variants": c.state_variants,
            }
            for c in char_map.values()
        ]
        locs_payload = [
            {
                "id": l.id,
                "name": l.name,
                "time_of_day": l.time_of_day,
                "lighting": l.lighting,
                "architecture_and_props": l.architecture_and_props,
                "danbooru_tags": l.danbooru_tags,
                "monochrome_translation": l.monochrome_translation,
            }
            for l in loc_map.values()
        ]
        user_prompt = (
            f"作品：《{title}》（共 {len(analyzed_pages_meta)} 页，重绘模式：{redraw_mode.value}，"
            f"目标风格：{target_style.name}，色彩模式：{target_style.color_mode.value}）。\n"
            f"各页剧情与出场总览：\n{json.dumps(pages_digest, ensure_ascii=False, indent=2)}\n\n"
            f"初步角色库：\n{json.dumps(chars_payload, ensure_ascii=False, indent=2)}\n\n"
            f"初步场景库：\n{json.dumps(locs_payload, ensure_ascii=False, indent=2)}\n\n"
            f"请输出全话融合校准后的严格 JSON。"
        )
        extra_dropped: dict[str, list[str]] = {}
        prior_state_descs: dict[tuple[str, str], str] = {
            (cid, sk): sv for cid, ch in char_map.items() for sk, sv in ch.state_variants.items()
        }
        try:
            raw = await self.llm.chat_text(BIBLE_RECONCILE_SYSTEM_PROMPT, user_prompt, json_mode=True, temperature=0.15)
            data = extract_json_object(raw)
        except Exception:
            data = {}

        if isinstance(data, dict) and any(
            k in data for k in ("character_merges", "location_merges", "dropped_states", "characters", "locations")
        ):
            # 1) Apply character merges (fragmented limb/silhouette -> canonical character + optional state)
            raw_cmerges = data.get("character_merges") or {}
            char_merge_map: dict[str, tuple[str, str]] = {}
            for src_cid, spec in raw_cmerges.items():
                if isinstance(spec, str):
                    tgt_cid, tgt_st = spec.strip(), ""
                elif isinstance(spec, dict):
                    tgt_cid = str(spec.get("into") or "").strip()
                    tgt_st = str(spec.get("state") or "").strip()
                else:
                    continue
                if src_cid in char_map and tgt_cid and tgt_cid != src_cid and tgt_cid in char_map:
                    char_merge_map[src_cid] = (tgt_cid, tgt_st)

            for src_cid, (tgt_cid, tgt_st) in char_merge_map.items():
                src_ch = char_map.pop(src_cid)
                tgt_ch = char_map[tgt_cid]
                for sk, sv in src_ch.state_variants.items():
                    tgt_ch.state_variants.setdefault(sk, sv)
                if tgt_st and tgt_st not in tgt_ch.state_variants:
                    merged_desc = ", ".join(p for p in (src_ch.slots.upper, src_ch.slots.lower) if p)
                    if merged_desc:
                        tgt_ch.state_variants[tgt_st] = merged_desc
                # Transfer crop candidates
                if tgt_st:
                    char_state_crop_candidates.setdefault(f"{tgt_cid}:{tgt_st}", []).extend(
                        char_crop_candidates.pop(src_cid, [])
                    )
                else:
                    char_crop_candidates.setdefault(tgt_cid, []).extend(
                        [(max(0, r - 1), area, p) for r, area, p in char_crop_candidates.pop(src_cid, [])]
                    )
                for key in list(char_state_crop_candidates):
                    if key.startswith(f"{src_cid}:"):
                        st_suffix = key.split(":", 1)[1]
                        char_state_crop_candidates.setdefault(f"{tgt_cid}:{st_suffix}", []).extend(
                            char_state_crop_candidates.pop(key)
                        )
                # Rewrite panel unit references
                for u in all_source_units:
                    had_src = src_cid in u["character_ids"]
                    if had_src:
                        new_ids = []
                        for cid_item in u["character_ids"]:
                            mapped = tgt_cid if cid_item == src_cid else cid_item
                            if mapped not in new_ids:
                                new_ids.append(mapped)
                        u["character_ids"] = new_ids
                    if src_cid in u["character_states"]:
                        old_st = u["character_states"].pop(src_cid)
                        u["character_states"].setdefault(tgt_cid, tgt_st or old_st)
                    elif had_src and tgt_st:
                        u["character_states"].setdefault(tgt_cid, tgt_st)

            # 2) Apply location merges (split close-up locations -> true unified setting)
            raw_lmerges = data.get("location_merges") or {}
            loc_merge_map: dict[str, str] = {}
            for src_lid, tgt_lid in raw_lmerges.items():
                tgt_s = str(tgt_lid or "").strip()
                if src_lid in loc_map and tgt_s and tgt_s != src_lid and tgt_s in loc_map:
                    loc_merge_map[src_lid] = tgt_s
            for src_lid, tgt_lid in loc_merge_map.items():
                loc_map.pop(src_lid, None)
                loc_crop_candidates.setdefault(tgt_lid, []).extend(loc_crop_candidates.pop(src_lid, []))
                for u in all_source_units:
                    if u["location_id"] == src_lid:
                        u["location_id"] = tgt_lid
                for pm in analyzed_pages_meta:
                    if pm["location_id"] == src_lid:
                        pm["location_id"] = tgt_lid

            # Refresh prior_state_descs after character merges, BEFORE step 3 overwrites `ch.state_variants`
            for cid, ch in char_map.items():
                for sk, sv in ch.state_variants.items():
                    prior_state_descs.setdefault((cid, sk), sv)

            # 3) Apply updated canonical CharacterBible slots & merged state_variants
            for cdata in data.get("characters") or []:
                cid = str(cdata.get("id") or "").strip()
                if cid not in char_map:
                    continue
                ch = char_map[cid]
                if cdata.get("name"):
                    ch.name = str(cdata["name"]).strip()
                if cdata.get("gender_tag"):
                    ch.gender_tag = str(cdata["gender_tag"]).strip()
                if cdata.get("age_appearance"):
                    ch.age_appearance = str(cdata["age_appearance"]).strip()
                sd = cdata.get("slots") or {}
                if sd.get("head"):
                    ch.slots.head = clean_prompt_placeholders_and_ids(str(sd["head"]))
                if "upper" in sd:
                    ch.slots.upper = clean_prompt_placeholders_and_ids(str(sd.get("upper") or ""))
                if "lower" in sd:
                    ch.slots.lower = clean_prompt_placeholders_and_ids(str(sd.get("lower") or ""))
                if "signature_anchor" in sd:
                    ch.slots.signature_anchor = clean_prompt_placeholders_and_ids(str(sd.get("signature_anchor") or ""))
                if "monochrome_translation" in sd:
                    ch.slots.monochrome_translation = clean_prompt_placeholders_and_ids(str(sd.get("monochrome_translation") or ""))
                if isinstance(cdata.get("state_variants"), dict):
                    ch.state_variants = {
                        str(sk).strip(): clean_prompt_placeholders_and_ids(str(sv))
                        for sk, sv in cdata["state_variants"].items()
                        if str(sk).strip() and clean_prompt_placeholders_and_ids(str(sv))
                    }

            # 4) Apply updated canonical LocationBibles
            for ldata in data.get("locations") or []:
                lid = str(ldata.get("id") or "").strip()
                if lid not in loc_map:
                    continue
                loc = loc_map[lid]
                if ldata.get("name"):
                    loc.name = str(ldata["name"]).strip()
                if ldata.get("time_of_day"):
                    loc.time_of_day = str(ldata["time_of_day"]).strip()
                if ldata.get("lighting"):
                    loc.lighting = clean_prompt_placeholders_and_ids(str(ldata["lighting"]))
                if ldata.get("architecture_and_props"):
                    loc.architecture_and_props = clean_prompt_placeholders_and_ids(str(ldata["architecture_and_props"]))
                if ldata.get("danbooru_tags"):
                    loc.danbooru_tags = clean_prompt_placeholders_and_ids(str(ldata["danbooru_tags"]))
                if ldata.get("monochrome_translation"):
                    loc.monochrome_translation = clean_prompt_placeholders_and_ids(str(ldata["monochrome_translation"]))

            # 5) Collect LLM-flagged dropped states
            for cid, st_list in (data.get("dropped_states") or {}).items():
                if isinstance(st_list, list):
                    extra_dropped[str(cid)] = [str(x).strip() for x in st_list if str(x).strip()]

        # Deterministic post-cleanup (always runs even if LLM returned `{}`!):
        # - Fold transient emotion/sleep/pose/silhouette fake states into panel actions
        # - Strip "Not visible"/"N/A" placeholders & monochrome-sanitize slots/state_variants in B&W mode
        _fold_fake_character_states(
            char_map,
            all_source_units,
            char_state_crop_candidates,
            extra_dropped=extra_dropped,
            prior_state_descs=prior_state_descs,
        )
        for ch in char_map.values():
            ch.slots.head = clean_prompt_placeholders_and_ids(ch.slots.head) or "manga character"
            ch.slots.upper = clean_prompt_placeholders_and_ids(ch.slots.upper)
            ch.slots.lower = clean_prompt_placeholders_and_ids(ch.slots.lower)
            ch.slots.signature_anchor = clean_prompt_placeholders_and_ids(ch.slots.signature_anchor)
            if target_style.color_mode == ColorMode.MONOCHROME:
                ch.slots.head = sanitize_for_monochrome(ch.slots.head)
                ch.slots.upper = sanitize_for_monochrome(ch.slots.upper)
                ch.slots.lower = sanitize_for_monochrome(ch.slots.lower)
                ch.slots.signature_anchor = sanitize_for_monochrome(ch.slots.signature_anchor)
                ch.state_variants = {sk: sanitize_for_monochrome(sv) for sk, sv in ch.state_variants.items()}
        for loc in loc_map.values():
            loc.lighting = clean_prompt_placeholders_and_ids(loc.lighting)
            loc.architecture_and_props = clean_prompt_placeholders_and_ids(loc.architecture_and_props)
            if target_style.color_mode == ColorMode.MONOCHROME:
                loc.lighting = sanitize_for_monochrome(loc.lighting)
                loc.architecture_and_props = sanitize_for_monochrome(loc.architecture_and_props)
        # Re-normalize text speakers & scrub any leaked internal `char_*`/`loc_*` IDs in gaze/action/headroom after merges!
        id_to_name: dict[str, str] = {cid: ch.name for cid, ch in char_map.items()}
        id_to_name.update({lid: loc.name for lid, loc in loc_map.items()})
        for u in all_source_units:
            u["gaze_direction"] = clean_prompt_placeholders_and_ids(u.get("gaze_direction", ""), id_to_name)
            u["action_and_expression"] = clean_prompt_placeholders_and_ids(u.get("action_and_expression", ""), id_to_name)
            u["bubble_headroom_hint"] = clean_prompt_placeholders_and_ids(u.get("bubble_headroom_hint", ""), id_to_name)
            for t in u["texts"]:
                t.speaker = _normalize_speaker_name(t.speaker, t.kind, char_map)

    @staticmethod
    def _consolidate_redraw_bible(
        manifest: ProjectManifest,
        *,
        char_crop_candidates: dict[str, list[tuple[int, int, str]]],
        char_state_crop_candidates: dict[str, list[tuple[int, int, str]]],
        loc_crop_candidates: dict[str, list[tuple[int, int, str]]],
        redraw_mode: RedrawMode,
    ) -> None:
        """Select highest-clarity single-shot source crops globally across all pages & lock color/3D palette descriptors."""
        def _pick_best_crop(cands: list[tuple[int, int, str]]) -> str | None:
            if not cands:
                return None
            # Strongly prefer clean non-limb crops (rank >= 1) over partial_limb (rank == 0)
            non_limb = [c for c in cands if c[0] > 0]
            pool = non_limb if non_limb else cands
            return sorted(pool, key=lambda x: (x[0], x[1]), reverse=True)[0][2]

        best_char_crops: dict[str, str] = {}
        for cid, cands in char_crop_candidates.items():
            picked = _pick_best_crop(cands)
            if picked:
                best_char_crops[cid] = picked

        best_state_crops: dict[str, str] = {}
        for key, cands in char_state_crop_candidates.items():
            picked = _pick_best_crop(cands)
            if picked:
                best_state_crops[key] = picked

        best_loc_crops: dict[str, str] = {}
        for lid, cands in loc_crop_candidates.items():
            picked = _pick_best_crop(cands)
            if picked:
                best_loc_crops[lid] = picked

        # Ensure color/3D modes always carry explicit palette locks so cross-page colors never drift
        needs_color_lock = (
            manifest.style.color_mode in (ColorMode.FULL_COLOR, ColorMode.WATERCOLOR)
            or redraw_mode in (RedrawMode.COLORIZE, RedrawMode.TWO_D_TO_3D)
            or is_3d_style(manifest.style, redraw_mode)
        )
        if needs_color_lock:
            for ch in manifest.characters:
                if ch.slots.head and not any(
                    tok in ch.slots.head.lower()
                    for tok in ("black", "brown", "blonde", "red", "white", "silver", "blue", "green", "pink", "purple", "gray", "grey", "skin", "tone", "bald", "dark", "pale")
                ):
                    ch.slots.head = f"{ch.slots.head}, natural warm skin tone, consistent locked hair and eye colors"
            for loc in manifest.locations:
                if not loc.lighting:
                    loc.lighting = "consistent natural cinematic daylight and atmospheric color grading"

        manifest.metadata["redraw_char_source_crops"] = best_char_crops
        manifest.metadata["redraw_char_state_source_crops"] = best_state_crops
        manifest.metadata["redraw_loc_source_crops"] = best_loc_crops

    async def _run_recompose_director_pass(
        self,
        manifest: ProjectManifest,
        page_slot_meta: list[tuple[PageSpec, list[Any]]],
    ) -> None:
        """Upgrade panel framing, camera angles, and cinematic staging on repaneled pages (`recompose` mode)."""
        for page, slots in page_slot_meta:
            slot_payload = []
            for p, s in zip(page.panels, slots):
                slot_payload.append(
                    {
                        "index_in_page": p.index_in_page,
                        "area_share_pct": s.area_share_pct,
                        "suggested_role": s.suggested_role.value,
                        "aspect_ratio": s.aspect_ratio,
                        "bleed": s.bleed,
                        "original_role": p.role.value,
                        "beat_summary": p.beat_summary,
                        "characters": p.character_ids,
                        "original_action": p.action_and_expression,
                        "dialogues": [t.text for t in p.texts],
                    }
                )
            user_prompt = (
                f"作品《{manifest.title}》第 {page.page} 页（模板 `{page.template_id}`，共 {len(page.panels)} 格，"
                f"目标画风：{manifest.style.name}，阅读方向：{manifest.style.reading_direction.value.upper()}）。\n"
                f"请为以下各槽位升级电影级镜头构图（保持剧情与人物 100% 忠实）：\n"
                f"{json.dumps(slot_payload, ensure_ascii=False, indent=2)}"
            )
            try:
                raw = await self.llm.chat_text(RECOMPOSE_DIRECTOR_SYSTEM_PROMPT, user_prompt, json_mode=True, temperature=0.45)
                data = extract_json_object(raw)
                by_idx = {int(item.get("index_in_page", i + 1)): item for i, item in enumerate(data.get("panels") or [])}
                for p in page.panels:
                    upd = by_idx.get(p.index_in_page)
                    if not upd:
                        continue
                    try:
                        p.role = PanelRole(str(upd.get("role", p.role.value)).lower().strip())
                    except ValueError:
                        pass
                    if upd.get("camera_angle"):
                        p.camera_angle = str(upd["camera_angle"]).strip()
                    if upd.get("gaze_direction"):
                        id_map = {c.id: c.name for c in manifest.characters}
                        id_map.update({l.id: l.name for l in manifest.locations})
                        p.gaze_direction = clean_prompt_placeholders_and_ids(str(upd["gaze_direction"]).strip(), id_map)
                    if upd.get("action_and_expression"):
                        id_map = {c.id: c.name for c in manifest.characters}
                        id_map.update({l.id: l.name for l in manifest.locations})
                        p.action_and_expression = clean_prompt_placeholders_and_ids(str(upd["action_and_expression"]).strip(), id_map)
                    if upd.get("bubble_headroom_hint"):
                        p.bubble_headroom_hint = clean_prompt_placeholders_and_ids(str(upd["bubble_headroom_hint"]).strip())
            except Exception:
                # Keep original repaneled directives gracefully if LLM recompose fails
                continue

    async def build_redraw_manifest(
        self,
        source_page_paths: list[str | Path],
        *,
        source_page_numbers: list[int] | None = None,
        work_dir: str | Path,
        project_id: str,
        title: str,
        target_style: StyleSpec,
        source_reading_direction: ReadingDirection = ReadingDirection.RTL,
        target_language: str = "zh",
        preserve_original_text: bool = True,
        denoise: float = 0.68,
        redraw_mode: RedrawMode = RedrawMode.AUTO,
        source_domain: SourceDomain = SourceDomain.MANGA,
        pose_fidelity: str = "auto",
        genre_shift_note: str = "",
        repack_stills_per_page: int = 0,
        segment_mode: str = "hybrid",
        layout_mode: RedrawLayoutMode | str = RedrawLayoutMode.PRESERVE,
        panels_per_page: int = 0,
        translate: bool = True,
        glossary: dict[str, str] | None = None,
    ) -> ProjectManifest:
        """Segment existing comic pages (or single-frame stills), analyze via VLM with cross-page glossary & state
        clustering, globally select clearest source crops, and build preserve / repanel / recompose redraw manifest."""
        work = Path(work_dir)
        crops_dir = work / "source_crops"
        crops_dir.mkdir(parents=True, exist_ok=True)

        eff_layout = (
            layout_mode
            if isinstance(layout_mode, RedrawLayoutMode)
            else RedrawLayoutMode(str(layout_mode).lower().strip())
        )
        eff_panels_per_page = int(panels_per_page or 0)

        # Backward compatibility: `repack_stills_per_page > 0` maps cleanly onto universal `repanel`
        if repack_stills_per_page > 0:
            if eff_layout == RedrawLayoutMode.PRESERVE:
                eff_layout = RedrawLayoutMode.REPANEL
            if eff_panels_per_page <= 0:
                eff_panels_per_page = max(1, min(5, int(repack_stills_per_page)))
            if source_domain in (SourceDomain.THREE_D, SourceDomain.PHOTO) and redraw_mode == RedrawMode.AUTO:
                redraw_mode = RedrawMode.THREE_D_TO_2D

        eff_fidelity = _resolve_pose_fidelity(pose_fidelity, redraw_mode, eff_layout, source_domain)

        manifest = ProjectManifest(
            project_id=project_id,
            title=title,
            mode="manga2manga",
            language=target_language,
            style=target_style,
            source_pages=[str(Path(p).resolve()) for p in source_page_paths],
            metadata={
                "redraw_mode": redraw_mode.value,
                "source_domain": source_domain.value,
                "pose_fidelity": eff_fidelity,
                "layout_mode": eff_layout.value,
                "segment_mode": segment_mode,
                "translate": translate,
                "genre_shift_note": genre_shift_note,
            },
        )

        char_map: dict[str, CharacterBible] = {}
        loc_map: dict[str, LocationBible] = {}
        glossary_map: dict[str, str] = {str(k).strip(): str(v).strip() for k, v in (glossary or {}).items() if str(k).strip() and str(v).strip()}
        char_crop_candidates: dict[str, list[tuple[int, int, str]]] = {}
        char_state_crop_candidates: dict[str, list[tuple[int, int, str]]] = {}
        loc_crop_candidates: dict[str, list[tuple[int, int, str]]] = {}

        # Stage 1: Decoupled Segmentation -> Per-Page VLM Analysis & Glossary-Consistent Localization
        analyzed_pages_meta: list[dict[str, Any]] = []
        all_source_units: list[dict[str, Any]] = []
        needs_color_lock = (
            target_style.color_mode in (ColorMode.FULL_COLOR, ColorMode.WATERCOLOR)
            or redraw_mode in (RedrawMode.COLORIZE, RedrawMode.TWO_D_TO_3D)
            or is_3d_style(target_style, redraw_mode)
        )

        original_numbers = source_page_numbers or list(range(1, len(source_page_paths) + 1))
        if len(original_numbers) != len(source_page_paths):
            raise ValueError("Source page numbers must match extracted images")
        manifest.metadata["source_page_numbers"] = original_numbers
        for page_idx, src_path in enumerate(source_page_paths, start=1):
            src = Path(src_path)
            if source_domain in (SourceDomain.THREE_D, SourceDomain.PHOTO):
                with Image.open(src) as im:
                    orig_w, orig_h = im.size
                detected_rects = [(0, 0, orig_w, orig_h)]
            else:
                (orig_w, orig_h), detected_rects = await segment_page_hybrid(
                    src,
                    self.llm,
                    mode=segment_mode,
                    reading_direction=source_reading_direction,
                )
            page_img = Image.open(src).convert("RGB")

            crop_paths: list[Path] = []
            crop_sizes: list[tuple[int, int]] = []
            for p_i, (rx, ry, rw, rh) in enumerate(detected_rects, start=1):
                crop = page_img.crop((rx, ry, rx + rw, ry + rh))
                cp = crops_dir / f"src_p{page_idx}_{p_i}.png"
                crop.save(cp)
                crop_paths.append(cp)
                crop_sizes.append((rw, rh))

            existing_chars_summary = [
                {
                    "id": c.id,
                    "name": c.name,
                    "head": c.slots.head,
                    "anchor": c.slots.signature_anchor,
                    "states": list(c.state_variants.keys()),
                }
                for c in char_map.values()
            ]
            existing_locs_summary = [{"id": l.id, "name": l.name} for l in loc_map.values()]
            color_lock_hint = (
                "【色板强制锁定】目标为全彩/3D风格，所有角色（含 state_variants）与场景必须在英文 slots/lighting 中明确给出固定发色、瞳色、肤色、服色与光影色温！"
                if needs_color_lock
                else ""
            )
            trans_instruction = (
                f"请将所有对白、旁白和拟声词自然本地化翻译为地道 `{target_language}` 漫画口语（拟声词必须本地化，严禁残留日文片假名/英文 SFX；严格过滤汉化组印章/网站水印/页码）"
                if translate
                else f"尽量忠实保留原图台词原文（仅过滤汉化组印章、网站水印与页码，保留 `{target_language}` 规范标点）"
            )
            if not preserve_original_text and translate:
                trans_instruction += "，并可适当精炼润色对白节奏"

            user_prompt = (
                f"正在解析重绘漫画的第 {page_idx}/{len(source_page_paths)} 页（共检测到 {len(detected_rects)} 个分格，"
                f"已按 {source_reading_direction.value.upper()} 顺序编号 1..{len(detected_rects)}）。\n"
                f"重绘模式：{redraw_mode.value}；目标风格：{target_style.name}（色彩模式：{target_style.color_mode.value}）。\n"
                f"{color_lock_hint}\n"
                f"文本与翻译要求：{trans_instruction}。\n"
                f"已建立全话术语表（务必严格沿用统一译名）：{json.dumps(glossary_map, ensure_ascii=False)}\n"
                f"已有角色库（若同一人物再次出现请务必复用相同 id）：{json.dumps(existing_chars_summary, ensure_ascii=False)}\n"
                f"已有场景库（若同一地点再次出现请务必复用相同 id）：{json.dumps(existing_locs_summary, ensure_ascii=False)}\n"
                f"附图说明：第 1 张为完整原漫画页面，其后依次为第 1..{min(len(crop_paths), 6)} 格的裁剪原图。"
            )
            vision_imgs: list[str | Path] = [src] + crop_paths[:6]
            raw = await self.llm.chat_vision(
                REDRAW_ANALYZE_SYSTEM_PROMPT, user_prompt, vision_imgs, json_mode=True, temperature=0.25
            )
            analysis = extract_json_object(raw)

            # Merge Glossary
            for k, v in (analysis.get("glossary_updates") or {}).items():
                ks, vs = str(k).strip(), str(v).strip()
                if ks and vs and ks not in glossary_map:
                    glossary_map[ks] = vs

            # Merge Location & record clearest environment crop candidate
            loc_data = analysis.get("location") or {}
            loc_id = str(loc_data.get("id") or f"loc_p{page_idx}").strip() or f"loc_p{page_idx}"
            if loc_id not in loc_map:
                loc_map[loc_id] = LocationBible(
                    id=loc_id,
                    name=str(loc_data.get("name") or f"场景 {page_idx}"),
                    time_of_day=str(loc_data.get("time_of_day") or "day"),
                    lighting=str(loc_data.get("lighting") or ""),
                    architecture_and_props=str(loc_data.get("architecture_and_props") or ""),
                    danbooru_tags=str(loc_data.get("danbooru_tags") or ""),
                    monochrome_translation=str(loc_data.get("monochrome_translation") or ""),
                )
            else:
                existing_loc = loc_map[loc_id]
                if not existing_loc.lighting and loc_data.get("lighting"):
                    existing_loc.lighting = str(loc_data["lighting"])
                if not existing_loc.architecture_and_props and loc_data.get("architecture_and_props"):
                    existing_loc.architecture_and_props = str(loc_data["architecture_and_props"])

            best_loc_idx = int(loc_data.get("best_location_panel_index") or 1)
            if 1 <= best_loc_idx <= len(crop_paths):
                lw, lh = crop_sizes[best_loc_idx - 1]
                loc_crop_candidates.setdefault(loc_id, []).append((5, lw * lh, str(crop_paths[best_loc_idx - 1])))
            elif crop_paths:
                lw, lh = crop_sizes[0]
                loc_crop_candidates.setdefault(loc_id, []).append((2, lw * lh, str(crop_paths[0])))

            # Merge Characters, state_variants, & rank crop clarity globally
            for cdata in analysis.get("characters") or []:
                cid = str(cdata.get("id") or "").strip()
                if not cid:
                    continue
                slots_d = cdata.get("slots") or {}
                sv_dict = {
                    str(sk).strip(): str(sv).strip()
                    for sk, sv in (cdata.get("state_variants") or {}).items()
                    if str(sk).strip() and str(sv).strip()
                }
                if cid not in char_map:
                    char_map[cid] = CharacterBible(
                        id=cid,
                        name=str(cdata.get("name") or cid),
                        gender_tag=str(cdata.get("gender_tag") or "1girl"),
                        age_appearance=str(cdata.get("age_appearance") or ""),
                        slots=CharacterLayeredSlots(
                            head=str(slots_d.get("head") or "manga character"),
                            upper=str(slots_d.get("upper") or ""),
                            lower=str(slots_d.get("lower") or ""),
                            signature_anchor=str(slots_d.get("signature_anchor") or ""),
                            monochrome_translation=str(slots_d.get("monochrome_translation") or ""),
                        ),
                        state_variants=sv_dict,
                    )
                else:
                    existing_ch = char_map[cid]
                    for sk, sv in sv_dict.items():
                        existing_ch.state_variants.setdefault(sk, sv)
                    if not existing_ch.slots.upper and slots_d.get("upper"):
                        existing_ch.slots.upper = str(slots_d["upper"])
                    if not existing_ch.slots.lower and slots_d.get("lower"):
                        existing_ch.slots.lower = str(slots_d["lower"])
                    if not existing_ch.slots.signature_anchor and slots_d.get("signature_anchor"):
                        existing_ch.slots.signature_anchor = str(slots_d["signature_anchor"])

                best_idx = int(cdata.get("best_panel_index") or 1)
                vis_q = str(cdata.get("visibility_quality") or "medium_front").lower().strip()
                vis_rank = _VISIBILITY_RANK.get(vis_q, 4)
                has_inset = bool(cdata.get("has_inset_split", False))
                if has_inset:
                    vis_rank = max(0, vis_rank - 4)
                active_state = str(cdata.get("active_state") or "").strip()
                if 1 <= best_idx <= len(crop_paths):
                    cw, ch_px = crop_sizes[best_idx - 1]
                    cp_str = str(crop_paths[best_idx - 1])
                    if active_state and active_state in char_map[cid].state_variants:
                        char_state_crop_candidates.setdefault(f"{cid}:{active_state}", []).append((vis_rank, cw * ch_px, cp_str))
                        # Still add as lower-priority base candidate if base hasn't been seen yet
                        char_crop_candidates.setdefault(cid, []).append((max(0, vis_rank - 2), cw * ch_px, cp_str))
                    else:
                        char_crop_candidates.setdefault(cid, []).append((vis_rank, cw * ch_px, cp_str))

            # Extract per-panel units
            analyzed_by_idx = {
                int(p.get("index_in_page", i + 1)): p for i, p in enumerate(analysis.get("panels") or [])
            }
            page_units: list[dict[str, Any]] = []
            for p_i, ((rx, ry, rw, rh), cp) in enumerate(zip(detected_rects, crop_paths), start=1):
                pinfo = analyzed_by_idx.get(p_i, {})
                try:
                    role = PanelRole(str(pinfo.get("role", "medium")).lower().strip())
                except ValueError:
                    role = PanelRole.MEDIUM
                cids = [cid for cid in (pinfo.get("character_ids") or []) if cid in char_map]
                p_has_inset = bool(pinfo.get("has_inset_split", False))
                cstates: dict[str, str] = {}
                for scid, sval in (pinfo.get("character_states") or {}).items():
                    scid_s, sval_s = str(scid).strip(), str(sval).strip()
                    if scid_s in char_map and sval_s and sval_s in char_map[scid_s].state_variants:
                        cstates[scid_s] = sval_s
                        st_rank = 1 if (role == PanelRole.INSERT or p_has_inset) else 4
                        char_state_crop_candidates.setdefault(f"{scid_s}:{sval_s}", []).append((st_rank, rw * rh, str(cp)))
                if role in (PanelRole.ESTABLISHING, PanelRole.SCENERY) and not p_has_inset:
                    loc_crop_candidates.setdefault(loc_id, []).append((6, rw * rh, str(cp)))

                unit = {
                    "src_page": page_idx,
                    "src_index": p_i,
                    "orig_w": orig_w,
                    "orig_h": orig_h,
                    "src_rect": (rx, ry, rw, rh),
                    "src_w": rw,
                    "src_h": rh,
                    "crop_path": str(cp),
                    "role": role,
                    "beat_summary": str(pinfo.get("beat_summary", "")),
                    "location_id": loc_id,
                    "character_ids": cids,
                    "character_states": cstates,
                    "camera_angle": str(pinfo.get("camera_angle", "eye-level")),
                    "gaze_direction": str(pinfo.get("gaze_direction", "looking at another")),
                    "action_and_expression": _clean_action_inset_phrases(str(pinfo.get("action_and_expression", ""))),
                    "bubble_headroom_hint": clean_prompt_placeholders_and_ids(str(pinfo.get("bubble_headroom_hint", ""))),
                    "source_erase_hints": str(pinfo.get("source_erase_hints", "")),
                    "texts": _parse_texts_from_pinfo(
                        pinfo,
                        target_language,
                        source_direction=source_reading_direction,
                        target_direction=target_style.reading_direction,
                        char_map=char_map,
                    ),
                }
                page_units.append(unit)
                all_source_units.append(unit)

            analyzed_pages_meta.append(
                {
                    "page_idx": page_idx,
                    "src_path": str(src.resolve()),
                    "orig_w": orig_w,
                    "orig_h": orig_h,
                    "summary": str(analysis.get("page_summary", "")),
                    "location_id": loc_id,
                    "units": page_units,
                }
            )

        # Stage 1.5: Global Visual Bible Reconciliation (retrospective merge, outfit backfill & fake-state cleanup)
        await self._reconcile_global_bible(
            title=title,
            target_style=target_style,
            redraw_mode=redraw_mode,
            char_map=char_map,
            loc_map=loc_map,
            analyzed_pages_meta=analyzed_pages_meta,
            all_source_units=all_source_units,
            char_crop_candidates=char_crop_candidates,
            char_state_crop_candidates=char_state_crop_candidates,
            loc_crop_candidates=loc_crop_candidates,
        )

        manifest.characters = list(char_map.values())
        manifest.locations = list(loc_map.values())
        manifest.metadata["glossary"] = glossary_map

        # Stage 2: Global Bible Consolidation & Clearest Crop Selection
        self._consolidate_redraw_bible(
            manifest,
            char_crop_candidates=char_crop_candidates,
            char_state_crop_candidates=char_state_crop_candidates,
            loc_crop_candidates=loc_crop_candidates,
            redraw_mode=redraw_mode,
        )

        # Stage 3: Materialize Target Pages (preserve | repanel | recompose)
        seed_base = abs(hash(project_id)) % 100000
        if eff_layout == RedrawLayoutMode.PRESERVE:
            prev_loc: str | None = None
            for pm in analyzed_pages_meta:
                page_idx = pm["page_idx"]
                sx = target_style.page_width / float(max(1, pm["orig_w"]))
                sy = target_style.page_height / float(max(1, pm["orig_h"]))
                page_panels: list[PanelSpec] = []
                for p_i, u in enumerate(pm["units"], start=1):
                    rx, ry, rw, rh = u["src_rect"]
                    tx = int(round(rx * sx))
                    ty = int(round(ry * sy))
                    tw = max(16, int(round(rw * sx)))
                    th = max(16, int(round(rh * sy)))
                    poly = [
                        (float(tx), float(ty)),
                        (float(tx + tw), float(ty)),
                        (float(tx + tw), float(ty + th)),
                        (float(tx), float(ty + th)),
                    ]
                    page_panels.append(
                        PanelSpec(
                            id=f"p{page_idx}_{p_i}",
                            page=page_idx,
                            index_in_page=p_i,
                            role=u["role"],
                            polygon=poly,
                            rect=(tx, ty, tw, th),
                            bleed=(tx <= 8 or ty <= 8 or tx + tw >= target_style.page_width - 8),
                            gen_size=pick_sdxl_bucket(tw, th),
                            aspect_ratio=pick_aspect_ratio(tw, th),
                            beat_summary=u["beat_summary"],
                            location_id=u["location_id"],
                            character_ids=u["character_ids"],
                            character_states=u["character_states"],
                            camera_angle=u["camera_angle"],
                            gaze_direction=u["gaze_direction"],
                            action_and_expression=u["action_and_expression"],
                            bubble_headroom_hint=u["bubble_headroom_hint"],
                            redraw_source_path=u["crop_path"],
                            redraw_denoise=denoise,
                            redraw_mode=redraw_mode,
                            source_domain=source_domain,
                            pose_fidelity=eff_fidelity,
                            genre_shift_note=genre_shift_note,
                            source_erase_hints=u["source_erase_hints"],
                            redraw_layout_mode=eff_layout.value,
                            texts=u["texts"],
                            seed=(seed_base + page_idx * 1009 + p_i * 97) % (2**31 - 1) + 1,
                        )
                    )
                manifest.pages.append(
                    PageSpec(
                        page=page_idx,
                        template_id="detected_redraw",
                        summary=pm["summary"],
                        location_id=pm["location_id"],
                        scene_change=(page_idx == 1 or pm["location_id"] != prev_loc),
                        panels=page_panels,
                        source_manga_page_path=pm["src_path"],
                        source_page_number=original_numbers[page_idx - 1],
                        source_page_numbers=[original_numbers[page_idx - 1]],
                    )
                )
                prev_loc = pm["location_id"]
        else:
            # Universal `repanel` or `recompose` across ANY source format!
            grouped = _group_units_for_repanel(all_source_units, panels_per_page=eff_panels_per_page)
            recent_tpls: list[str] = []
            page_slot_meta: list[tuple[PageSpec, list[Any]]] = []
            prev_loc = None
            for page_idx, chunk in enumerate(grouped, start=1):
                tpl_id = _choose_best_template_for_units(
                    chunk,
                    target_style,
                    last_template_id=recent_tpls[-1] if recent_tpls else None,
                    recent_templates=recent_tpls,
                )
                recent_tpls.append(tpl_id)
                slots = materialize_template(tpl_id, target_style)
                page_loc = chunk[0]["location_id"] if chunk else None
                page_panels = []
                for slot, u in zip(slots, chunk):
                    page_panels.append(
                        PanelSpec(
                            id=f"p{page_idx}_{slot.index_in_page}",
                            page=page_idx,
                            index_in_page=slot.index_in_page,
                            role=u["role"],
                            polygon=slot.polygon,
                            rect=slot.rect,
                            bleed=slot.bleed,
                            gen_size=slot.gen_size,
                            aspect_ratio=slot.aspect_ratio,
                            beat_summary=u["beat_summary"],
                            location_id=u["location_id"],
                            character_ids=u["character_ids"],
                            character_states=u["character_states"],
                            camera_angle=u["camera_angle"],
                            gaze_direction=u["gaze_direction"],
                            action_and_expression=u["action_and_expression"],
                            bubble_headroom_hint=u["bubble_headroom_hint"],
                            redraw_source_path=u["crop_path"],
                            redraw_denoise=denoise,
                            redraw_mode=redraw_mode,
                            source_domain=source_domain,
                            pose_fidelity=eff_fidelity,
                            genre_shift_note=genre_shift_note,
                            source_erase_hints=u["source_erase_hints"],
                            redraw_layout_mode=eff_layout.value,
                            texts=u["texts"],
                            seed=(seed_base + page_idx * 1009 + slot.index_in_page * 97) % (2**31 - 1) + 1,
                        )
                    )
                pg = PageSpec(
                    page=page_idx,
                    template_id=tpl_id,
                    source_manga_page_path=str(source_page_paths[chunk[0]["src_page"] - 1]),
                    source_page_number=original_numbers[chunk[0]["src_page"] - 1],
                    source_page_numbers=list(dict.fromkeys(original_numbers[u["src_page"] - 1] for u in chunk)),
                    summary=" / ".join(u["beat_summary"] for u in chunk if u.get("beat_summary"))[:160],
                    location_id=page_loc,
                    scene_change=(page_idx == 1 or page_loc != prev_loc),
                    panels=page_panels,
                )
                manifest.pages.append(pg)
                page_slot_meta.append((pg, slots))
                prev_loc = page_loc

            if eff_layout == RedrawLayoutMode.RECOMPOSE:
                await self._run_recompose_director_pass(manifest, page_slot_meta)

        _lock_consecutive_prev_panel_refs(manifest.pages)
        NovelToMangaDirector.recompile_all_prompts(manifest)
        return manifest
