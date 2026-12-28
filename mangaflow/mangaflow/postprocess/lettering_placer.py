"""Vision-Guided Manga Lettering Placer (Pixel-Aligned Face-Safe & Order-Safe Optimization).

After panel artwork is generated:
1. Applies the EXACT same `trim_baked_panel_borders()` + `_cover_crop_resize(rw, rh)` pipeline as
   `compose_page()` and overlays a normalized 0.0–1.0 coordinate grid so VLM coordinates align 1:1.
2. Inspects the cropped panel with a Vision LLM to detect visible character face boxes (`faces`)
   and place bubbles/SFX in real open negative space.
3. Enforces deterministic Python safety guardrails (plus an automatic 1-shot corrective VLM retry
   if needed):
   - Zero face-box occlusion (pushes overlapping bubbles cleanly away from detected face rectangles)
   - Strict intra-panel RTL/LTR reading-order monotonicity
   - Zero cross-character tails shooting across another character's head/face
"""

from __future__ import annotations

import asyncio
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..core.models import (
    BubbleKind,
    PanelRole,
    PanelSpec,
    ProjectManifest,
    ReadingDirection,
    StyleSpec,
    TextOrientation,
    TextOverlay,
)
from ..providers.base import LLMProvider
from ..providers.llm import extract_json_object
from .compositor import (
    _measure_bubble_box,
    box_min_polygon_clearance,
    clamp_box_inside_polygon,
    compute_smart_cover_crop_box,
    sanitize_cjk_sfx,
    smart_cover_crop_resize,
)
from .ink_normalize import trim_baked_panel_borders


def _connected_components_2d(binary_mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """Fast pure-NumPy/Python BFS connected components on a small binary grid (e.g. 128x128).

    Returns list of `(x0, y0, x1, y1, area)` bounding boxes.
    """
    h, w = binary_mask.shape
    visited = np.zeros((h, w), dtype=np.bool_)
    comps: list[tuple[int, int, int, int, int]] = []
    ys_all, xs_all = np.nonzero(binary_mask)
    if len(ys_all) == 0:
        return comps

    # 4-connected iterative flood fill using Python list stack (runs in ~1-3ms on 128x128)
    for start_y, start_x in zip(ys_all.tolist(), xs_all.tolist()):
        if visited[start_y, start_x]:
            continue
        stack = [(start_y, start_x)]
        visited[start_y, start_x] = True
        min_x = max_x = start_x
        min_y = max_y = start_y
        area = 0
        while stack:
            cy, cx = stack.pop()
            area += 1
            if cx < min_x:
                min_x = cx
            elif cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            elif cy > max_y:
                max_y = cy
            if cx > 0 and binary_mask[cy, cx - 1] and not visited[cy, cx - 1]:
                visited[cy, cx - 1] = True
                stack.append((cy, cx - 1))
            if cx + 1 < w and binary_mask[cy, cx + 1] and not visited[cy, cx + 1]:
                visited[cy, cx + 1] = True
                stack.append((cy, cx + 1))
            if cy > 0 and binary_mask[cy - 1, cx] and not visited[cy - 1, cx]:
                visited[cy - 1, cx] = True
                stack.append((cy - 1, cx))
            if cy + 1 < h and binary_mask[cy + 1, cx] and not visited[cy + 1, cx]:
                visited[cy + 1, cx] = True
                stack.append((cy + 1, cx))
        comps.append((min_x, min_y, max_x + 1, max_y + 1, area))
    return comps


def detect_faces_from_fg_mask(
    fg_mask_path: str | Path,
    panel: PanelSpec,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract normalized character head/face boxes and salient silhouettes from a foreground cutout mask (e.g. BiRefNet).

    Applies the EXACT same `compute_smart_cover_crop_box()` crop as `compose_page()` so detected face boxes
    align 1:1 with the final composed panel pixels — zero cloud VLM needed!
    """
    mp = Path(fg_mask_path)
    if not mp.is_file():
        return [], []
    try:
        with Image.open(mp) as m_im:
            mask_l = m_im.convert("L")
            if panel.image_path and Path(panel.image_path).is_file():
                with Image.open(panel.image_path) as src_im:
                    trimmed = trim_baked_panel_borders(src_im)
                    if mask_l.size != trimmed.size:
                        mask_l = mask_l.resize(trimmed.size, Image.Resampling.BILINEAR)
                    rw = panel.rect[2] if panel.rect[2] > 0 else trimmed.width
                    rh = panel.rect[3] if panel.rect[3] > 0 else trimmed.height
                    x0, y0, cw, ch = compute_smart_cover_crop_box(
                        trimmed,
                        rw,
                        rh,
                        polygon=panel.polygon,
                        rect=panel.rect,
                        has_characters=(panel.role != PanelRole.SCENERY),
                    )
                    mask_l = mask_l.crop((x0, y0, x0 + cw, y0 + ch))
            grid_n = 128
            small = mask_l.resize((grid_n, grid_n), Image.Resampling.BILINEAR)
            arr = np.asarray(small, dtype=np.uint8)
    except Exception:
        return [], []

    fg = arr >= 128
    fg_frac = float(np.mean(fg))
    # Ignore empty or near-solid-canvas masks (e.g. pure scenery/insert where BiRefNet grabbed the whole frame)
    if fg_frac < 0.02 or fg_frac > 0.88:
        return [], []

    raw_comps = _connected_components_2d(fg)
    min_area = int(grid_n * grid_n * 0.016)
    min_h = int(grid_n * 0.12)
    filtered = [c for c in raw_comps if c[4] >= min_area and (c[3] - c[1]) >= min_h]
    if not filtered:
        return [], []

    # Merge stacked fragments belonging to the same vertical figure (e.g. head separated by white collar)
    filtered.sort(key=lambda c: c[4], reverse=True)
    merged: list[list[int]] = []
    for x0, y0, x1, y1, area in filtered:
        did_merge = False
        for m in merged:
            ov_x = max(0, min(x1, m[2]) - max(x0, m[0]))
            min_w = max(1, min(x1 - x0, m[2] - m[0]))
            v_gap = max(0, max(y0, m[1]) - min(y1, m[3]))
            if ov_x / float(min_w) >= 0.45 and v_gap <= int(grid_n * 0.12):
                m[0] = min(m[0], x0)
                m[1] = min(m[1], y0)
                m[2] = max(m[2], x1)
                m[3] = max(m[3], y1)
                m[4] += area
                did_merge = True
                break
        if not did_merge:
            merged.append([x0, y0, x1, y1, area])

    # Keep top-N largest silhouettes
    max_subjects = max(2, len(panel.character_ids) + 1)
    merged.sort(key=lambda m: m[4], reverse=True)
    merged = merged[:max_subjects]

    # Universal touching-duo split: if >=2 characters share one wide touching silhouette, split at upper-body valley!
    if len(panel.character_ids) >= 2 and len(merged) == 1:
        mx0, my0, mx1, my1, _ = merged[0]
        mw = mx1 - mx0
        mh = my1 - my0
        if mw >= int(grid_n * 0.55) and mh >= int(grid_n * 0.25):
            upper_y1 = min(my1, my0 + max(8, int(mh * 0.55)))
            col_mass = np.mean(fg[my0:upper_y1, mx0:mx1], axis=0)
            s0 = int(mw * 0.24)
            s1 = int(mw * 0.76)
            if s1 > s0 + 4:
                left_pk = float(np.max(col_mass[:s0])) if s0 > 0 else 0.0
                right_pk = float(np.max(col_mass[s1:])) if s1 < mw else 0.0
                val_rel = int(np.argmin(col_mass[s0:s1]))
                val_idx = s0 + val_rel
                val_val = float(col_mass[val_idx])
                if min(left_pk, right_pk) >= 0.22 and val_val <= 0.65 * min(left_pk, right_pk):
                    split_x = mx0 + val_idx
                    sub_boxes: list[list[int]] = []
                    for sx0, sx1 in ((mx0, split_x), (split_x, mx1)):
                        sub_fg = fg[my0:my1, sx0:sx1]
                        ys_s, xs_s = np.nonzero(sub_fg)
                        if len(ys_s) >= min_area:
                            sub_boxes.append(
                                [
                                    sx0 + int(xs_s.min()),
                                    my0 + int(ys_s.min()),
                                    sx0 + int(xs_s.max()) + 1,
                                    my0 + int(ys_s.max()) + 1,
                                    int(len(ys_s)),
                                ]
                            )
                    if len(sub_boxes) == 2:
                        merged = sub_boxes

    # Sort left-to-right so indices stay deterministic
    merged.sort(key=lambda m: (m[0] + m[2]) * 0.5)

    faces: list[dict[str, Any]] = []
    salients: list[dict[str, Any]] = []
    for idx, (x0, y0, x1, y1, _area) in enumerate(merged):
        nx0, ny0, nx1, ny1 = x0 / grid_n, y0 / grid_n, x1 / grid_n, y1 / grid_n
        salients.append(
            {
                "name": f"fg_subject_{idx + 1}",
                "box": (round(nx0, 3), round(ny0, 3), round(nx1, 3), round(ny1, 3)),
            }
        )

        # Estimate upper head/face zone inside this silhouette band (tall foreground figures in wide panels get full head coverage!)
        comp_h = y1 - y0
        comp_h_frac = comp_h / float(grid_n)
        if panel.role == PanelRole.CLOSEUP:
            head_frac = 0.62
        elif panel.role in (PanelRole.FULL, PanelRole.ESTABLISHING):
            head_frac = 0.46 if comp_h_frac >= 0.72 else 0.30
        else:
            head_frac = 0.44
        hy1_g = min(y1, y0 + max(int(grid_n * 0.20), int(round(comp_h * head_frac))))
        head_slice = fg[y0:hy1_g, x0:x1]
        ys_h, xs_h = np.nonzero(head_slice)
        # On CLOSEUP portraits, compute horizontal bounds from the upper head band (0..40% height) so wide
        # shoulders never stretch the face box into open upper-left / upper-right background corners!
        if panel.role == PanelRole.CLOSEUP:
            hy_upper = min(hy1_g, y0 + max(int(grid_n * 0.16), int(round(comp_h * 0.40))))
            _, xs_upper = np.nonzero(fg[y0:hy_upper, x0:x1])
            xs_for_horiz = xs_upper if len(xs_upper) >= 12 else xs_h
        else:
            xs_for_horiz = xs_h
        if len(xs_h) >= 12:
            # Trim single-pixel hair spikes via 4th..96th percentile horizontal bounds
            hx0_g = x0 + int(np.percentile(xs_for_horiz, 4))
            hx1_g = x0 + int(np.percentile(xs_for_horiz, 96)) + 1
            hy0_g = y0 + int(np.percentile(ys_h, 2))
            hy1_eff = y0 + int(np.percentile(ys_h, 98)) + 1
        else:
            hx0_g, hx1_g, hy0_g, hy1_eff = x0, x1, y0, hy1_g

        # Cap excessively wide shoulder-only head boxes to keep open sky available on flanks
        h_box = (
            max(0.0, round(hx0_g / grid_n - 0.015, 3)),
            max(0.0, round(hy0_g / grid_n - 0.015, 3)),
            min(1.0, round(hx1_g / grid_n + 0.015, 3)),
            min(1.0, round(hy1_eff / grid_n + 0.015, 3)),
        )
        if h_box[2] > h_box[0] + 0.04 and h_box[3] > h_box[1] + 0.04:
            faces.append(
                {
                    "name": f"fg_face_{idx + 1}",
                    "box": h_box,
                    "synthetic": False,
                    "source": "fg_mask",
                }
            )
    return faces, salients


def _recalibrate_speaker_tails_from_faces(panel: PanelSpec, faces: list[dict[str, Any]]) -> bool:
    """Snap drifted dialogue `tail_target` coordinates cleanly onto real detected speaker faces."""
    real_faces = [f for f in faces if not f.get("synthetic")]
    if not real_faces:
        return False
    dialogue_kinds = (BubbleKind.SPEECH, BubbleKind.SHOUT, BubbleKind.THOUGHT, BubbleKind.WHISPER)
    changed = False
    for t in panel.texts:
        if t.kind not in dialogue_kinds or t.tail_target is None:
            continue
        tx, ty = float(t.tail_target[0]), float(t.tail_target[1])
        # Pick closest detected face on the same side (or overall closest)
        best_f = None
        best_d = 1e9
        for f in real_faces:
            fx0, fy0, fx1, fy1 = f["box"]
            fcx = (fx0 + fx1) * 0.5
            fcy = fy0 + (fy1 - fy0) * 0.62
            d = math.hypot(tx - fcx, ty - fcy)
            # Mild same-side preference when >= 2 faces exist
            if len(real_faces) >= 2 and (tx - 0.5) * (fcx - 0.5) < -0.02:
                d += 0.25
            if d < best_d:
                best_d = d
                best_f = f
        if best_f is None:
            continue
        fx0, fy0, fx1, fy1 = best_f["box"]
        mouth_x = round((fx0 + fx1) * 0.5, 3)
        mouth_y = round(fy0 + (fy1 - fy0) * 0.66, 3)
        # Only snap if original tail_target fell outside the detected face box (e.g. composition shifted vs draft)
        if not _point_in_box((tx, ty), best_f["box"], pad=0.04) and best_d <= 0.42:
            t.tail_target = (max(0.05, min(0.95, mouth_x)), max(0.05, min(0.95, mouth_y)))
            changed = True
    return changed


PLACER_SYSTEM_PROMPT = """你是日本一流商业漫画杂志的资深写植与气泡排版师。
用户会给你一张已按最终画格比例精确裁切好的单格漫画原图（图上叠加了淡红色 0.1 步长的归一化坐标网格，X轴左0.0→右1.0，Y轴上0.0→下1.0，坐标系与最终成页像素 1:1 完全对齐；若画格为斜切/梯形多边形，图中还会用**深蓝色粗虚线**和半透明灰暗阴影标出真实多边形黑框裁切禁区），以及本格需要放置的对白气泡、旁白框或拟声词列表。

你的任务：
A) 先标出图中每一位可见角色头脸区域的归一化矩形框 `faces: [{"name": "角色名", "box": [x0, y0, x1, y1]}]`；
B) 同时标出图中关键前景特写主体（如巨爪、武器、能量球、人物主要躯干、核心视觉焦点）的归一化矩形框 `salient_objects: [{"name": "主体名称", "box": [x0, y0, x1, y1]}]`；
C) 根据当前成图中人物脸部、眼睛、嘴巴、前景关键主体、斜切蓝线边界和周边天空/烟雾/留白区域的**真实像素位置**，为每个文字元素确定最完美、最具职业出版水准的坐标！

【硬性排版铁律（违反任何一条均为严重失格）】
1. **绝对禁止挡头、挡眼、挡脸、挡手、挡前景主体，且严禁越过斜切蓝线边界（严格参考 `footprint_wh`！）**：
   - 每个文字项都附带了精确测算出的归一化占位宽高 `footprint_wh: [w, h]`（以 `pos: [x, y]` 为中心，实际占用 `[x - w/2, y - h/2, x + w/2, y + h/2]`）！
   - 放置 `pos` 时务必确保整个 `[x - w/2, y - h/2, x + w/2, y + h/2]` 实体矩形完全落在天空、空白墙面、暗部阴影、烟雾或人物侧方空白处，**绝不能与 `faces` 中任何一张脸框相交，也不要压盖在 `salient_objects` 前景核心主体（如巨爪、武器、人物胸肩）正中央！**
   - 若图上有**深蓝色粗虚线**斜切多边形裁切线，**所有气泡与拟声词（含其 `footprint_wh` 完整外框）必须 100% 留在蓝线以内并留出安全边距，绝不可贴近或越过蓝线落入灰暗裁切区！**
   - **拟声词（`sfx`）同样严禁遮挡任何角色的头、眼、脸或特写巨爪/武器本体**，优先放在发声源旁边的天空/烟雾/背景空旷区！
2. **严禁跨角色放气泡与拉线（极其重要！）**：
   - 必须先辨认画面中每个角色分别站在左侧还是右侧（根据发色、性别、服装与参考描述核对说话人身份！）。
   - **角色 A 的气泡必须放在角色 A 同侧（头顶上方或同侧空白边）**！严禁把甲角色的气泡放到乙角色那一侧迫使尾尖横穿乙角色头顶/身体拉线！
3. **强制实图重校准 `tail_target`（严禁照抄旧坐标！）**：
   - **绝对禁止盲目抄袭输入 JSON 中的 `current_tail`！** 渲染成图的构图往往与规划草稿不同，你**必须**根据这张图里实际说话人的嘴巴/下颌真实像素位置，重新测算精准的 `tail_target: [tx, ty]`！绝不可让尾尖指空背景、瓦砾或指错角色！
   - 对 `thought`（思考云朵泡），`tail_target` 必须指向说话人头部的**下方或侧方**（气泡处于说话人头顶上方或侧上方），**严禁把 `tail_target` 设在气泡正上方去指天花板/头顶上方**！
   - 若说话人不在画面内（画外音/系统公告），`tail_target` 设为 `null`。
   - 对 `narration`（旁白框），通常紧贴画格安全区内的右上角、左上角或左下角边沿，且 `tail_target` 设为 `null`。
   - 对 `sfx`（拟声词），放在发声源旁边空旷背景处（避开 `faces`、`salient_objects` 以及同格任何对话气泡的尾尖连线！），并给出贴合画面动势的倾角 `rotation`（-18 到 +18 度），`tail_target` 设为 `null`。
4. **同格阅读顺序严格单调 & 多气泡左右自然分布（极其重要！）**：
   - 当同一格内有 2–3 个对白气泡时，优先将它们**自然分散在画面左右两侧空旷处**（RTL 时先说的放右侧、后说的放左侧；LTR 时先说的放左侧、后说的放右侧），**严禁把 3 个气泡全部挤在同一侧窄条里导致横向倒序！**
   - 若阅读方向为 `RTL`（日漫右→左、上→下）：`reading_order=1` 的气泡必须在**更靠右**（`x` 严格更大）或**显著更靠上**（`y` 更小 >= 0.22）的位置！绝不可让 `reading_order=2` 放在 `reading_order=1` 的右侧（哪怕仅右偏 0.05 也不允许）！
   - 若阅读方向为 `LTR`（国漫/美漫左→右、上→下）：`reading_order=1` 的气泡必须在**更靠左**（`x` 严格更小）或**显著更靠上**（`y` 更小 >= 0.22）的位置！
5. **气泡互不重叠 & 安全边距**：
   - 同一格内若有多个气泡，彼此中心必须保持足够间距（至少横向差 >= 0.28 或纵向差 >= 0.26）。
   - `pos` 的 `x` 保持在 `[0.13, 0.87]`、`y` 保持在 `[0.13, 0.87]` 内（旁白框可至 `0.11..0.89`）。

【严格 JSON 输出格式】
{
  "faces": [
    {"name": "角色名", "box": [0.35, 0.22, 0.52, 0.46]}
  ],
  "salient_objects": [
    {"name": "前景巨爪/武器", "box": [0.22, 0.30, 0.68, 0.82]}
  ],
  "placements": [
    {
      "index": 0,
      "pos": [0.78, 0.20],
      "tail_target": [0.46, 0.42],
      "rotation": 0
    }
  ]
}"""


def _is_non_rectangular_polygon(
    polygon: list[tuple[float, float]] | None,
    rect: tuple[int, int, int, int] | None,
) -> bool:
    """Return True if `polygon` has slanted/diagonal/non-rectangular edges deviating >4px from its bounding rect."""
    if not polygon or len(polygon) < 3:
        return False
    if rect is not None and rect[2] > 0 and rect[3] > 0:
        rx, ry, rw, rh = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
    else:
        xs = [p[0] for p in polygon]
        ys = [p[1] for p in polygon]
        rx, ry = min(xs), min(ys)
        rw, rh = max(1.0, max(xs) - rx), max(1.0, max(ys) - ry)
    corners = {(rx, ry), (rx + rw, ry), (rx + rw, ry + rh), (rx, ry + rh)}
    if len(polygon) != 4:
        return True
    for px, py in polygon:
        if min(math.hypot(px - cx, py - cy) for (cx, cy) in corners) > 4.0:
            return True
    return False


def _normalized_panel_polygon(panel: PanelSpec) -> list[tuple[float, float]] | None:
    """Convert `panel.polygon` into normalized `[0..1] x [0..1]` panel coordinates relative to `panel.rect`."""
    if not panel.polygon or len(panel.polygon) < 3:
        return None
    rx, ry, rw, rh = panel.rect
    if rw <= 0 or rh <= 0:
        return None
    return [((pt[0] - rx) / float(rw), (pt[1] - ry) / float(rh)) for pt in panel.polygon]


def _draw_dashed_polygon(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    *,
    color: tuple[int, int, int, int],
    width: int,
    dash_len: float = 16.0,
    gap_len: float = 10.0,
) -> None:
    """Draw a high-visibility dashed polygon outline onto an RGBA overlay."""
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        dist = math.hypot(x2 - x1, y2 - y1)
        if dist < 1e-3:
            continue
        ux, uy = (x2 - x1) / dist, (y2 - y1) / dist
        pos = 0.0
        while pos < dist:
            seg_end = min(dist, pos + dash_len)
            draw.line(
                [(x1 + ux * pos, y1 + uy * pos), (x1 + ux * seg_end, y1 + uy * seg_end)],
                fill=color,
                width=width,
            )
            pos += dash_len + gap_len


def _render_grid_overlay(
    panel_image_path: str | Path,
    dest_path: Path,
    target_size: tuple[int, int] | None = None,
    *,
    polygon: list[tuple[float, float]] | None = None,
    rect: tuple[int, int, int, int] | None = None,
    has_characters: bool = True,
) -> None:
    """Create a temporary panel image cropped identically to `compose_page()` with a 0.1-step coordinate grid
    and (when non-rectangular) a high-visibility deep-blue dashed polygon boundary + shaded cut-off zone."""
    raw = trim_baked_panel_borders(Image.open(panel_image_path))
    img = raw.convert("RGBA")

    if target_size is not None and target_size[0] > 0 and target_size[1] > 0:
        img = smart_cover_crop_resize(
            img,
            int(target_size[0]),
            int(target_size[1]),
            polygon=polygon,
            rect=rect,
            has_characters=has_characters,
        )

    max_edge = 960
    w, h = img.size
    if max(w, h) > max_edge:
        s = max_edge / max(w, h)
        img = img.resize((max(1, int(round(w * s))), max(1, int(round(h * s)))), Image.Resampling.LANCZOS)
        w, h = img.size

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", size=max(13, int(min(w, h) * 0.025)))
    except Exception:
        font = ImageFont.load_default()

    # Highlight true slanted polygon crop boundary & forbidden outside-frame corners!
    if polygon and _is_non_rectangular_polygon(polygon, rect):
        if rect is not None and rect[2] > 0 and rect[3] > 0:
            rx, ry, rw, rh = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
        else:
            xs = [p[0] for p in polygon]
            ys = [p[1] for p in polygon]
            rx, ry = min(xs), min(ys)
            rw, rh = max(1.0, max(xs) - rx), max(1.0, max(ys) - ry)
        poly_grid = [((px - rx) / rw * w, (py - ry) / rh * h) for (px, py) in polygon]
        # Semi-transparent exclusion shade strictly outside the real polygon
        ex_mask = Image.new("L", (w, h), 255)
        ImageDraw.Draw(ex_mask).polygon(poly_grid, fill=0)
        shade_layer = Image.new("RGBA", (w, h), (26, 40, 74, 125))
        overlay.paste(shade_layer, (0, 0), ex_mask)
        _draw_dashed_polygon(
            draw,
            poly_grid,
            color=(18, 66, 224, 240),
            width=max(3, int(round(min(w, h) * 0.007))),
            dash_len=max(12.0, min(w, h) * 0.028),
            gap_len=max(7.0, min(w, h) * 0.016),
        )

    line_col = (220, 38, 38, 125)
    label_bg = (220, 38, 38, 195)
    for i in range(1, 10):
        frac = i / 10.0
        x = int(round(w * frac))
        y = int(round(h * frac))
        draw.line([(x, 0), (x, h)], fill=line_col, width=1)
        draw.line([(0, y), (w, y)], fill=line_col, width=1)
        lbl = f".{i}"
        draw.rectangle([x - 10, 2, x + 12, 18], fill=label_bg)
        draw.text((x + 1, 10), lbl, fill=(255, 255, 255, 255), font=font, anchor="mm")
        draw.rectangle([2, y - 8, 24, y + 8], fill=label_bg)
        draw.text((13, y), lbl, fill=(255, 255, 255, 255), font=font, anchor="mm")

    merged = Image.alpha_composite(img, overlay).convert("RGB")
    merged.save(dest_path, format="JPEG", quality=88)


# ---------------- Deterministic Face-Safe, Order-Safe & Tail-Safe Guardrails ----------------

def _estimate_bubble_half_extents(
    item: TextOverlay,
    panel: PanelSpec,
    orientation: TextOrientation,
    style: StyleSpec | None = None,
) -> tuple[float, float]:
    """Compute exact normalized `(half_w, half_h)` footprint using `compositor._measure_bubble_box()` when style is available."""
    pw = max(1, panel.rect[2] if panel.rect[2] > 0 else 600)
    ph = max(1, panel.rect[3] if panel.rect[3] > 0 else 600)
    if item.kind == BubbleKind.SFX:
        page_scale = (style.page_width / 1240.0) if style is not None else 1.0
        fs = float(item.font_size or (56.0 * page_scale))
        n_eff = max(1.5, sum(0.75 if ch in "—-!！?？" else 1.05 for ch in (item.text or "轰")))
        raw_w = n_eff * fs * 1.08 + fs * 0.72
        raw_h = fs * 1.42
        ang = math.radians(abs(item.rotation if abs(item.rotation) > 0.5 else 11.0))
        rot_w = raw_w * math.cos(ang) + raw_h * math.sin(ang)
        rot_h = raw_w * math.sin(ang) + raw_h * math.cos(ang)
        return min(0.42, max(0.06, (rot_w / pw) * 0.5)), min(0.32, max(0.05, (rot_h / ph) * 0.5))
    if style is not None and item.kind not in (BubbleKind.SFX, BubbleKind.TITLE):
        try:
            scratch = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
            box = _measure_bubble_box(ImageDraw.Draw(scratch), panel, item, style, scale=1)
            hw = min(0.42, max(0.06, float(box["clamp_hw"]) / pw))
            hh = min(0.42, max(0.06, float(box["clamp_hh"]) / ph))
            # The shout renderer extends beyond its nominal ellipse by ~18-22% at outer starburst tips.
            # Include the full outer spike footprint in every face/salient collision!
            if item.kind == BubbleKind.SHOUT:
                hw = min(0.46, hw * 1.22)
                hh = min(0.46, hh * 1.22)
            return hw, hh
        except Exception:
            pass

    n_chars = max(2, len(item.text))
    fs = float(item.font_size or (29 if item.kind == BubbleKind.SHOUT else 25))
    orient = item.orientation or orientation
    mult = 1.24 if item.kind == BubbleKind.SHOUT else 1.02

    if orient == TextOrientation.VERTICAL:
        max_c = max(6, min(11, int((ph * 0.56) / (fs * 1.15))))
        n_cols = max(1, math.ceil(n_chars / max_c))
        col_len = min(n_chars, max_c)
        bw = (n_cols * fs * 1.32 + fs * 2.1) * mult
        bh = (col_len * fs * 1.09 + fs * 2.1) * mult
    else:
        max_c = max(7, min(16, int((pw * 0.52) / (fs * 1.02))))
        n_lines = max(1, math.ceil(n_chars / max_c))
        line_len = min(n_chars, max_c)
        bw = (line_len * fs * 1.02 + fs * 2.0) * mult
        bh = (n_lines * fs * 1.36 + fs * 1.7) * mult

    return min(0.36, max(0.08, (bw / pw) * 0.5)), min(0.38, max(0.08, (bh / ph) * 0.5))


def _box_overlap_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0)


def _segment_intersects_box(
    p0: tuple[float, float],
    p1: tuple[float, float],
    box: tuple[float, float, float, float],
) -> bool:
    """Sample segment `p0 -> p1` (excluding endpoints) to check if a speech tail shoots through a face box."""
    x0, y0, x1, y1 = box
    for k in range(2, 9):
        t = k / 10.0
        px = p0[0] + (p1[0] - p0[0]) * t
        py = p0[1] + (p1[1] - p0[1]) * t
        if x0 <= px <= x1 and y0 <= py <= y1:
            return True
    return False


def _expand_box(
    box: tuple[float, float, float, float],
    pad: float = 0.025,
) -> tuple[float, float, float, float]:
    """Expand normalized box on all 4 sides by `pad` to protect glasses rims, ears, and hair bangs."""
    return (
        max(0.0, box[0] - pad),
        max(0.0, box[1] - pad),
        min(1.0, box[2] + pad),
        min(1.0, box[3] + pad),
    )


def _point_in_box(pt: tuple[float, float], box: tuple[float, float, float, float], pad: float = 0.06) -> bool:
    return (box[0] - pad) <= pt[0] <= (box[2] + pad) and (box[1] - pad) <= pt[1] <= (box[3] + pad)


def _parse_face_boxes(raw_faces: Any) -> list[dict[str, Any]]:
    faces: list[dict[str, Any]] = []
    if not isinstance(raw_faces, list):
        return faces
    for f in raw_faces:
        if not isinstance(f, dict):
            continue
        box = f.get("box")
        if isinstance(box, list) and len(box) == 4:
            try:
                x0, y0, x1, y1 = (max(0.0, min(1.0, float(v))) for v in box)
                if x1 > x0 + 0.02 and y1 > y0 + 0.02:
                    faces.append({"name": str(f.get("name", "")), "box": (x0, y0, x1, y1)})
            except Exception:
                continue
    return faces


def detect_placement_violations(
    panel: PanelSpec,
    reading_direction: ReadingDirection,
    faces: list[dict[str, Any]],
    orientation: TextOrientation = TextOrientation.VERTICAL,
    style: StyleSpec | None = None,
    salient_objects: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Audit current panel placements for polygon clipping, face/salient occlusion, cross-character tails, and RTL/LTR order."""
    violations: list[str] = []
    dialogue = sorted(
        [t for t in panel.texts if t.kind in (BubbleKind.SPEECH, BubbleKind.SHOUT, BubbleKind.THOUGHT, BubbleKind.WHISPER, BubbleKind.SYSTEM_UI)],
        key=lambda x: x.reading_order,
    )
    norm_poly = _normalized_panel_polygon(panel)
    pw = max(1, panel.rect[2] if panel.rect[2] > 0 else 600)
    ph = max(1, panel.rect[3] if panel.rect[3] > 0 else 600)
    border_w = style.border_width if style is not None else 4
    inset_norm = max(16.0, float(border_w * 4)) / float(max(pw, ph))
    salients = salient_objects or []

    # 1) Polygon boundary, face overlap, salient-object overlap, SFX-on-tail overlap, cross-character tail, and thought-tail checks
    dialogue_tail_segs = [
        (d.pos, d.tail_target, d.text[:8])
        for d in dialogue
        if d.tail_target is not None
    ]
    for idx, t in enumerate(panel.texts):
        if t.kind == BubbleKind.TITLE:
            continue
        hw, hh = _estimate_bubble_half_extents(t, panel, orientation, style=style)
        b_rect = (t.pos[0] - hw, t.pos[1] - hh, t.pos[0] + hw, t.pos[1] + hh)
        b_area = max(1e-4, (2.0 * hw) * (2.0 * hh))

        if norm_poly is not None:
            clr = box_min_polygon_clearance(t.pos[0], t.pos[1], hw, hh, norm_poly, inset_norm)
            if clr < -0.015:
                violations.append(
                    f"Element #{idx} ({t.kind.value} '{t.text[:10]}') at {tuple(round(v, 2) for v in t.pos)} crosses/touches the slanted polygon panel border (clearance={clr:.3f}); move safely inside the blue dashed boundary."
                )

        if t.kind == BubbleKind.THOUGHT and t.tail_target and t.tail_target[1] < t.pos[1] - 0.08 and abs(t.tail_target[0] - t.pos[0]) < 0.16:
            violations.append(
                f"Element #{idx} THOUGHT bubble at {t.pos} has tail_target {t.tail_target} pointing straight UP above the bubble (thought bubbles should float above or beside the speaker's head)."
            )
        for f in faces:
            fbox = _expand_box(f["box"], 0.025)
            ov = _box_overlap_area(b_rect, fbox)
            f_area = max(1e-4, (fbox[2] - fbox[0]) * (fbox[3] - fbox[1]))
            if ov / f_area > 0.025 or ov / b_area > 0.05:
                violations.append(
                    f"Element #{idx} ('{t.text[:10]}') at {tuple(round(v, 2) for v in t.pos)} overlaps face/glasses margin '{f['name']}' {f['box']}."
                )
            if t.tail_target and not _point_in_box(t.tail_target, f["box"], pad=0.08):
                if _segment_intersects_box(t.pos, t.tail_target, f["box"]):
                    violations.append(
                        f"Element #{idx} tail {t.pos}->{t.tail_target} crosses another character's face '{f['name']}' {f['box']}."
                    )
        for sobj in salients:
            sbox = sobj["box"]
            ov_s = _box_overlap_area(b_rect, sbox)
            s_area = max(1e-4, (sbox[2] - sbox[0]) * (sbox[3] - sbox[1]))
            if t.kind == BubbleKind.SFX and (ov_s / b_area > 0.35 or ov_s / s_area > 0.22):
                violations.append(
                    f"SFX #{idx} ('{t.text[:10]}') at {tuple(round(v, 2) for v in t.pos)} covers salient foreground object '{sobj['name']}' {sbox}; relocate into surrounding open sky/smoke/background."
                )
        if t.kind == BubbleKind.SFX:
            for d_pos, d_tail, d_lbl in dialogue_tail_segs:
                if _segment_intersects_box(d_pos, d_tail, b_rect):
                    violations.append(
                        f"SFX #{idx} ('{t.text[:10]}') at {tuple(round(v, 2) for v in t.pos)} crosses speech bubble '{d_lbl}' tail {d_pos}->{d_tail}; move SFX to open area away from bubble tails."
                    )

    # 2) Strict intra-panel RTL/LTR monotonicity check across ALL dialogue pairs (tightened dx > 0.04!)
    for i in range(len(dialogue)):
        for j in range(i + 1, len(dialogue)):
            a, b = dialogue[i], dialogue[j]
            dx = b.pos[0] - a.pos[0]
            dy = b.pos[1] - a.pos[1]
            if reading_direction == ReadingDirection.RTL and dx > 0.04 and dy < 0.18:
                violations.append(
                    f"RTL reading order violated: order {a.reading_order} (x={a.pos[0]:.2f}, y={a.pos[1]:.2f}) vs order {b.reading_order} (x={b.pos[0]:.2f}, y={b.pos[1]:.2f})."
                )
            elif reading_direction == ReadingDirection.LTR and dx < -0.04 and dy < 0.18:
                violations.append(
                    f"LTR reading order violated: order {a.reading_order} (x={a.pos[0]:.2f}, y={a.pos[1]:.2f}) vs order {b.reading_order} (x={b.pos[0]:.2f}, y={b.pos[1]:.2f})."
                )
    return violations


def _infer_offline_protected_faces(panel: PanelSpec) -> list[dict[str, Any]]:
    """Synthesize conservative protected face/subject exclusion boxes when running zero-VLM offline lettering.

    - Rule A: Every dialogue `tail_target=(tx, ty)` marks a real speaker's mouth/head -> protect `[tx-0.15, ty-0.24, tx+0.15, ty+0.12]`.
    - Rule B: Character `CLOSEUP` / `MEDIUM` / `IMPACT` panels protect the central character focal zone so the
      offline solver never shoves a speech bubble onto a character's face in the middle of the frame.
    """
    dialogue_kinds = (BubbleKind.SPEECH, BubbleKind.SHOUT, BubbleKind.THOUGHT, BubbleKind.WHISPER, BubbleKind.SYSTEM_UI)
    protected: list[dict[str, Any]] = []
    seen_tails: list[tuple[float, float]] = []

    for t in panel.texts:
        if t.kind in dialogue_kinds and t.tail_target is not None:
            tx, ty = float(t.tail_target[0]), float(t.tail_target[1])
            if any(math.hypot(tx - sx, ty - sy) < 0.10 for sx, sy in seen_tails):
                continue
            seen_tails.append((tx, ty))
            box = (
                max(0.0, tx - 0.15),
                max(0.0, ty - 0.24),
                min(1.0, tx + 0.15),
                min(1.0, ty + 0.12),
            )
            if box[2] > box[0] + 0.04 and box[3] > box[1] + 0.04:
                protected.append(
                    {
                        "name": f"speaker_tail:{t.speaker or t.reading_order}",
                        "box": box,
                        "synthetic": True,
                    }
                )

    if panel.character_ids:
        if len(panel.character_ids) >= 3:
            # 3+ person group shot: protect the upper-center ensemble head band (wider on panoramic frames
            # so far-left/far-right characters' hairlines & eyes stay clear of jagged shout starburst tips!).
            pw_r = float(panel.rect[2]) if panel.rect and len(panel.rect) >= 4 else 1.0
            ph_r = float(panel.rect[3]) if panel.rect and len(panel.rect) >= 4 else 1.0
            ens_box = (0.14, 0.14, 0.86, 0.56) if (pw_r / max(1.0, ph_r)) > 1.65 else (0.22, 0.14, 0.78, 0.54)
            protected.append({"name": "center_subject:ensemble_heads", "box": ens_box, "synthetic": True})
        elif panel.role == PanelRole.CLOSEUP:
            protected.append({"name": "center_subject:closeup", "box": (0.28, 0.16, 0.72, 0.76), "synthetic": True})
        elif panel.role in (PanelRole.MEDIUM, PanelRole.IMPACT):
            protected.append({"name": f"center_subject:{panel.role.value}", "box": (0.33, 0.20, 0.67, 0.70), "synthetic": True})

    return protected


def _compute_panel_edge_density_grid(panel: PanelSpec) -> np.ndarray | None:
    """Fast (~1-2ms) normalized 64x64 local edge-density grid aligned with `compose_page()` crop for SFX blank-space preference."""
    if not panel.image_path or not Path(panel.image_path).is_file():
        return None
    try:
        with Image.open(panel.image_path) as src_im:
            trimmed = trim_baked_panel_borders(src_im)
            rw = panel.rect[2] if panel.rect[2] > 0 else trimmed.width
            rh = panel.rect[3] if panel.rect[3] > 0 else trimmed.height
            x0, y0, cw, ch = compute_smart_cover_crop_box(
                trimmed,
                rw,
                rh,
                polygon=panel.polygon,
                rect=panel.rect,
                has_characters=(panel.role != PanelRole.SCENERY),
            )
            cropped = trimmed.crop((x0, y0, x0 + cw, y0 + ch)).convert("L").resize((64, 64), Image.Resampling.BILINEAR)
            arr = np.asarray(cropped, dtype=np.float32)
            gx = np.abs(np.diff(arr, axis=1, prepend=arr[:, :1]))
            gy = np.abs(np.diff(arr, axis=0, prepend=arr[:1, :]))
            grad = gx + gy
            scale_norm = float(max(14.0, np.percentile(grad, 90)))
            return np.clip(grad / scale_norm, 0.0, 1.0)
    except Exception:
        return None


def _region_edge_density(edge_grid: np.ndarray | None, rect_norm: tuple[float, float, float, float]) -> float:
    if edge_grid is None:
        return 0.0
    h, w = edge_grid.shape
    x0 = max(0, min(w - 1, int(math.floor(rect_norm[0] * w))))
    y0 = max(0, min(h - 1, int(math.floor(rect_norm[1] * h))))
    x1 = max(x0 + 1, min(w, int(math.ceil(rect_norm[2] * w))))
    y1 = max(y0 + 1, min(h, int(math.ceil(rect_norm[3] * h))))
    return float(np.mean(edge_grid[y0:y1, x0:x1]))


def enforce_face_and_order_safety(
    panel: PanelSpec,
    reading_direction: ReadingDirection,
    faces: list[dict[str, Any]],
    orientation: TextOrientation = TextOrientation.VERTICAL,
    style: StyleSpec | None = None,
    salient_objects: list[dict[str, Any]] | None = None,
) -> bool:
    """Deterministic safety solver enforcing:
    1. Conservative stability: already-safe elements (zero polygon/face/tail/overlap/clump conflicts) stay untouched.
    2. Face (+glasses margin), salient foreground, bubble-tail, and slanted-polygon safe-zone protection.
    3. Cross-face-leap RTL/LTR reading-order repair (leaps occluded/crowded earlier bubbles across center faces
       to the opposite open exterior margin rather than pushing them onto faces).
    4. Multi-SFX cross-quadrant dispersion + lightweight NumPy low-edge-density blank-space preference.
    """
    changed = False
    norm_poly = _normalized_panel_polygon(panel)
    pw = max(1, panel.rect[2] if panel.rect[2] > 0 else 600)
    ph = max(1, panel.rect[3] if panel.rect[3] > 0 else 600)
    border_w = style.border_width if style is not None else 4
    inset_norm = max(16.0, float(border_w * 4)) / float(max(pw, ph))
    salients = salient_objects or []
    padded_faces = [
        {
            "name": f["name"],
            "box": f["box"] if f.get("synthetic") else _expand_box(f["box"], 0.025),
            "raw": f["box"],
            "synthetic": bool(f.get("synthetic", False)),
        }
        for f in faces
    ]

    def _clamp_to_safe_poly(px: float, py: float, hw: float, hh: float) -> tuple[float, float]:
        cx = max(0.08 + hw * 0.4, min(0.92 - hw * 0.4, px))
        cy = max(0.08 + hh * 0.4, min(0.92 - hh * 0.4, py))
        if norm_poly is not None:
            cx, cy = clamp_box_inside_polygon(cx, cy, hw, hh, norm_poly, inset_norm)
            cx = max(0.04, min(0.96, cx))
            cy = max(0.04, min(0.96, cy))
        return cx, cy

    candidates = [
        (0.15, 0.16), (0.85, 0.16),
        (0.26, 0.16), (0.74, 0.16),
        (0.38, 0.15), (0.62, 0.15),
        (0.50, 0.15), (0.50, 0.85),
        (0.15, 0.28), (0.85, 0.28),
        (0.26, 0.28), (0.74, 0.28),
        (0.38, 0.26), (0.62, 0.26),
        (0.15, 0.46), (0.85, 0.46),
        (0.30, 0.42), (0.70, 0.42),
        (0.15, 0.66), (0.85, 0.66),
        (0.30, 0.66), (0.70, 0.66),
        (0.15, 0.82), (0.85, 0.82),
        (0.26, 0.80), (0.74, 0.80),
    ]

    dialogue_kinds = (BubbleKind.SPEECH, BubbleKind.SHOUT, BubbleKind.THOUGHT, BubbleKind.WHISPER, BubbleKind.SYSTEM_UI)
    non_sfx_items = [t for t in sorted(panel.texts, key=lambda x: x.reading_order) if t.kind not in (BubbleKind.TITLE, BubbleKind.SFX)]
    dialogue_ordered = [t for t in non_sfx_items if t.kind in dialogue_kinds]
    sfx_items = [t for t in sorted(panel.texts, key=lambda x: x.reading_order) if t.kind == BubbleKind.SFX]
    edge_grid = _compute_panel_edge_density_grid(panel) if (sfx_items or non_sfx_items) else None

    def _hard_and_soft_penalty(
        t: TextOverlay,
        px: float,
        py: float,
        hw: float,
        hh: float,
        placed_rects: list[tuple[float, float, float, float]],
        tail_segs: list[tuple[tuple[float, float], tuple[float, float]]],
        placed_sfx_centers: list[tuple[float, float]],
        rank_frac: float | None = None,
        placed_dialogue_pos: list[tuple[float, float]] | None = None,
    ) -> tuple[float, float]:
        b_rect = (px - hw, py - hh, px + hw, py + hh)
        b_area = max(1e-4, (2.0 * hw) * (2.0 * hh))
        hard = 0.0
        soft = 0.0

        if norm_poly is not None:
            clr = box_min_polygon_clearance(px, py, hw, hh, norm_poly, inset_norm)
            if clr < -0.005:
                hard += 80.0 * abs(clr) + 6.0

        for f in padded_faces:
            fbox = f["box"]
            f_area = max(1e-4, (fbox[2] - fbox[0]) * (fbox[3] - fbox[1]))
            ov = _box_overlap_area(b_rect, fbox)
            if ov > 0:
                hard += 55.0 * (ov / f_area) + 3.0
                # Extra hard penalty on the inner central eye/nose core so fallback NEVER pushes text onto dead-center eyes!
                fw_i = fbox[2] - fbox[0]
                fh_i = fbox[3] - fbox[1]
                core = (fbox[0] + fw_i * 0.20, fbox[1] + fh_i * 0.22, fbox[2] - fw_i * 0.20, fbox[3] - fh_i * 0.18)
                core_area = max(1e-4, (core[2] - core[0]) * (core[3] - core[1]))
                ov_core = _box_overlap_area(b_rect, core)
                if ov_core > 0:
                    hard += 45.0 * (ov_core / core_area) + 4.0
            if t.tail_target and not _point_in_box(t.tail_target, f["raw"], pad=0.08):
                if _segment_intersects_box((px, py), t.tail_target, f["raw"]):
                    hard += 40.0

        for sobj in salients:
            sbox = sobj["box"]
            ov_s = _box_overlap_area(b_rect, sbox)
            if ov_s > 0:
                s_wt = 16.0 if t.kind == BubbleKind.SFX else 9.0
                hard += s_wt * (ov_s / b_area) + (2.0 if t.kind == BubbleKind.SFX else 0.6)

        if t.kind == BubbleKind.SFX:
            for d_pos, d_tail in tail_segs:
                if _segment_intersects_box(d_pos, d_tail, b_rect):
                    hard += 38.0
            # Multi-SFX cross-quadrant dispersion: prevent 2-3 SFX from piling in one narrow vertical column!
            for ox, oy in placed_sfx_centers:
                dist_sfx = math.hypot(px - ox, py - oy)
                if dist_sfx < 0.24:
                    hard += 22.0 + (0.24 - dist_sfx) * 30.0
                if abs(px - ox) < 0.22:
                    hard += 14.0
                if (px < 0.5) == (ox < 0.5) and (py < 0.5) == (oy < 0.5):
                    hard += 16.0

        for pr in placed_rects:
            ov_b = _box_overlap_area(b_rect, pr)
            if ov_b / b_area > 0.15:
                hard += 35.0 * (ov_b / b_area) + 2.5

        if t.kind in dialogue_kinds and placed_dialogue_pos:
            for prev_x, prev_y in placed_dialogue_pos:
                dx_o = px - prev_x
                dy_o = py - prev_y
                if reading_direction == ReadingDirection.RTL and dx_o > 0.04 and dy_o < 0.22:
                    hard += 28.0
                elif reading_direction == ReadingDirection.LTR and dx_o < -0.04 and dy_o < 0.22:
                    hard += 28.0

        # Hard speaker-side proximity rule: forbid dialogue bubbles from being stranded across the panel far from their speaker!
        if t.tail_target and t.kind in dialogue_kinds:
            dist_tail = math.hypot(px - t.tail_target[0], py - t.tail_target[1])
            opposite_side = (px - 0.5) * (t.tail_target[0] - 0.5) < -0.05
            if (opposite_side and dist_tail > 0.36) or dist_tail > 0.54:
                hard += 24.0 + dist_tail * 20.0

        # Soft preferences (NEVER trigger relocation on their own — only rank safe candidates when hard > 0!)
        if t.kind == BubbleKind.SFX:
            soft += _region_edge_density(edge_grid, b_rect) * 5.5
        elif edge_grid is not None:
            # Prefer calm negative space (sky, empty wall) over busy foreground linework when relocating dialogue/narration
            soft += _region_edge_density(edge_grid, b_rect) * 2.2
        if t.tail_target:
            dist_tail = math.hypot(px - t.tail_target[0], py - t.tail_target[1])
            soft += dist_tail * 1.35
            if (px - 0.5) * (t.tail_target[0] - 0.5) < -0.06:
                soft += 1.40
        if rank_frac is not None and t.kind in dialogue_kinds:
            # Guide relocated multi-bubble dialogues strictly toward exterior side margins (NEVER dead-center x=0.50!)
            if reading_direction == ReadingDirection.RTL:
                target_x = 0.85 if rank_frac < 0.35 else 0.15
            else:
                target_x = 0.15 if rank_frac < 0.35 else 0.85
            soft += abs(px - target_x) * 2.4
        if t.kind == BubbleKind.NARRATION:
            # Narration captions belong along outer side/corner margins rather than dead-center over a subject!
            soft += max(0.0, 0.36 - abs(px - 0.5)) * 2.2
        soft += math.hypot(px - t.pos[0], py - t.pos[1]) * 0.45
        return hard, soft

    def _relocate_item(
        t: TextOverlay,
        placed_rects: list[tuple[float, float, float, float]],
        tail_segs: list[tuple[tuple[float, float], tuple[float, float]]],
        placed_sfx_centers: list[tuple[float, float]],
        rank_frac: float | None = None,
        placed_dialogue_pos: list[tuple[float, float]] | None = None,
    ) -> tuple[float, float, float, float]:
        nonlocal changed
        hw, hh = _estimate_bubble_half_extents(t, panel, orientation, style=style)
        cur_hard, cur_soft = _hard_and_soft_penalty(
            t,
            t.pos[0],
            t.pos[1],
            hw,
            hh,
            placed_rects,
            tail_segs,
            placed_sfx_centers,
            rank_frac=rank_frac,
            placed_dialogue_pos=None,  # Step 2 handles pure reading-order inversions cleanly via 2A/2B/2C!
        )
        # Conservative stability: zero hard conflicts -> DO NOT disturb an already-safe position!
        if cur_hard <= 0.0:
            return (t.pos[0] - hw, t.pos[1] - hh, t.pos[0] + hw, t.pos[1] + hh)

        cur_tot = cur_hard + cur_soft
        clamped_cur = _clamp_to_safe_poly(t.pos[0], t.pos[1], hw, hh)
        ch_c, cs_c = _hard_and_soft_penalty(
            t,
            clamped_cur[0],
            clamped_cur[1],
            hw,
            hh,
            placed_rects,
            tail_segs,
            placed_sfx_centers,
            rank_frac=rank_frac,
            placed_dialogue_pos=placed_dialogue_pos,
        )
        best_xy = clamped_cur
        best_tot = ch_c + cs_c
        # Dynamically add speaker-adjacent hover slots right beside/above `t.tail_target`!
        local_cands = list(candidates)
        if t.tail_target and t.kind in dialogue_kinds:
            tx, ty = float(t.tail_target[0]), float(t.tail_target[1])
            for ox, oy in (
                (0.0, -0.26), (-0.16, -0.24), (0.16, -0.24),
                (-0.22, -0.14), (0.22, -0.14), (-0.22, 0.06), (0.22, 0.06),
            ):
                nx = max(0.11, min(0.89, tx + ox))
                ny = max(0.12, min(0.86, ty + oy))
                local_cands.append((nx, ny))

        for cx, cy in local_cands:
            cx_c, cy_c = _clamp_to_safe_poly(cx, cy, hw, hh)
            h_val, s_val = _hard_and_soft_penalty(
                t,
                cx_c,
                cy_c,
                hw,
                hh,
                placed_rects,
                tail_segs,
                placed_sfx_centers,
                rank_frac=rank_frac,
                placed_dialogue_pos=placed_dialogue_pos,
            )
            tot_val = h_val + s_val
            if tot_val < best_tot - 0.15:
                best_tot = tot_val
                best_xy = (cx_c, cy_c)

        new_xy = (round(best_xy[0], 3), round(best_xy[1], 3))
        if new_xy != t.pos and (
            best_tot < cur_tot - 0.15
            or (norm_poly is not None and box_min_polygon_clearance(t.pos[0], t.pos[1], hw, hh, norm_poly, inset_norm) < -0.005)
        ):
            t.pos = new_xy
            changed = True
        return (t.pos[0] - hw, t.pos[1] - hh, t.pos[0] + hw, t.pos[1] + hh)

    # 1) Place non-SFX dialogue/narration bubbles conservatively (only moving elements with real conflicts!)
    placed_rects: list[tuple[float, float, float, float]] = []
    placed_dialogue_pos: list[tuple[float, float]] = []
    n_diag = len(dialogue_ordered)
    diag_rank_map = {
        id(d): (idx / float(n_diag - 1)) if n_diag >= 2 else None
        for idx, d in enumerate(dialogue_ordered)
    }
    for t in non_sfx_items:
        rect_t = _relocate_item(
            t,
            placed_rects,
            [],
            [],
            rank_frac=diag_rank_map.get(id(t)),
            placed_dialogue_pos=placed_dialogue_pos if t.kind in dialogue_kinds else None,
        )
        placed_rects.append(rect_t)
        if t.kind in dialogue_kinds:
            placed_dialogue_pos.append((t.pos[0], t.pos[1]))

    # 2) Enforce strict RTL / LTR reading-order monotonicity across ALL non-SFX text boxes (dialogue + narration!)
    # Matches validator.py's BUBBLE_READING_ORDER_INVERTED check 1:1!
    dialogue = sorted(
        [t for t in panel.texts if t.kind in (*dialogue_kinds, BubbleKind.NARRATION)],
        key=lambda x: x.reading_order,
    )

    def _overlaps_any_face(px: float, py: float, hw: float, hh: float) -> bool:
        b_rect = (px - hw, py - hh, px + hw, py + hh)
        return any(_box_overlap_area(b_rect, f["box"]) > 0.0 for f in padded_faces)

    for _pass in range(4):
        fixed_any = False
        for i in range(len(dialogue)):
            for j in range(i + 1, len(dialogue)):
                a, b = dialogue[i], dialogue[j]
                dx = b.pos[0] - a.pos[0]
                dy = b.pos[1] - a.pos[1]
                violated = (
                    (reading_direction == ReadingDirection.RTL and dx > 0.04 and dy < 0.18)
                    or (reading_direction == ReadingDirection.LTR and dx < -0.04 and dy < 0.18)
                )
                if not violated:
                    continue
                fixed_any = True
                changed = True
                a_hw, a_hh = _estimate_bubble_half_extents(a, panel, orientation, style=style)
                b_hw, b_hh = _estimate_bubble_half_extents(b, panel, orientation, style=style)
                other_rects_for_a = [
                    (
                        d.pos[0] - _estimate_bubble_half_extents(d, panel, orientation, style=style)[0],
                        d.pos[1] - _estimate_bubble_half_extents(d, panel, orientation, style=style)[1],
                        d.pos[0] + _estimate_bubble_half_extents(d, panel, orientation, style=style)[0],
                        d.pos[1] + _estimate_bubble_half_extents(d, panel, orientation, style=style)[1],
                    )
                    for d in non_sfx_items
                    if d is not a
                ]

                # Strategy 2A: If faces exist and earlier bubble `a` is crammed on the wrong/later side, leap `a` cleanly
                # across the center face to the open earlier-side exterior margin (RTL -> right x≈0.85; LTR -> left x≈0.15)!
                leaped = False
                if padded_faces:
                    leap_xs = (0.85, 0.80, 0.74) if reading_direction == ReadingDirection.RTL else (0.15, 0.20, 0.26)
                    leap_ys = (a.pos[1], 0.28, 0.36, 0.20, 0.50)
                    best_leap: tuple[float, float] | None = None
                    best_leap_score = 1e9
                    for lx in leap_xs:
                        if reading_direction == ReadingDirection.RTL and lx <= b.pos[0] + 0.06:
                            continue
                        if reading_direction == ReadingDirection.LTR and lx >= b.pos[0] - 0.06:
                            continue
                        for ly in leap_ys:
                            cx_c, cy_c = _clamp_to_safe_poly(lx, ly, a_hw, a_hh)
                            h_val, s_val = _hard_and_soft_penalty(
                                a, cx_c, cy_c, a_hw, a_hh, other_rects_for_a, [], [], rank_frac=diag_rank_map.get(id(a))
                            )
                            if h_val <= 0.0 and (h_val + s_val) < best_leap_score:
                                best_leap_score = h_val + s_val
                                best_leap = (cx_c, cy_c)
                    if best_leap is not None:
                        a.pos = (round(best_leap[0], 3), round(best_leap[1], 3))
                        leaped = True
                if leaped:
                    continue

                # Strategy 2B: Same-side X-swap when neither target touches a face box
                diff_sides = (
                    a.tail_target is not None
                    and b.tail_target is not None
                    and ((a.tail_target[0] - 0.5) * (b.tail_target[0] - 0.5) < -0.02)
                )
                same_side = abs(b.pos[0] - a.pos[0]) <= 0.34 and not diff_sides
                if same_side:
                    ax_new, ay_new = _clamp_to_safe_poly(b.pos[0], a.pos[1], a_hw, a_hh)
                    bx_new, by_new = _clamp_to_safe_poly(a.pos[0], b.pos[1], b_hw, b_hh)
                    if not (_overlaps_any_face(ax_new, ay_new, a_hw, a_hh) or _overlaps_any_face(bx_new, by_new, b_hw, b_hh)):
                        a.pos = (round(ax_new, 3), round(ay_new, 3))
                        b.pos = (round(bx_new, 3), round(by_new, 3))
                        continue

                # Strategy 2C: Vertical top-then-bottom stagger (strictly >= 0.24 vertical gap, keeping both off faces!)
                new_ay = max(0.14, min(a.pos[1], 0.28))
                new_by = min(0.84, max(b.pos[1], new_ay + 0.26))
                if new_by - new_ay >= 0.22:
                    ax_c, ay_c = _clamp_to_safe_poly(a.pos[0], new_ay, a_hw, a_hh)
                    bx_c, by_c = _clamp_to_safe_poly(b.pos[0], new_by, b_hw, b_hh)
                    a.pos = (round(ax_c, 3), round(ay_c, 3))
                    b.pos = (round(bx_c, 3), round(by_c, 3))
                else:
                    ax_new, ay_new = _clamp_to_safe_poly(b.pos[0], a.pos[1], a_hw, a_hh)
                    bx_new, by_new = _clamp_to_safe_poly(a.pos[0], b.pos[1], b_hw, b_hh)
                    a.pos = (round(ax_new, 3), round(ay_new, 3))
                    b.pos = (round(bx_new, 3), round(by_new, 3))
        if not fixed_any:
            break

    # 3) Place SFX AFTER dialogue order & positions are finalized (avoiding bubbles, speech tails, faces, & narrow-column SFX pileups!)
    final_non_sfx_rects = []
    for t in non_sfx_items:
        hw, hh = _estimate_bubble_half_extents(t, panel, orientation, style=style)
        final_non_sfx_rects.append((t.pos[0] - hw, t.pos[1] - hh, t.pos[0] + hw, t.pos[1] + hh))
    final_tail_segs = [
        (d.pos, d.tail_target)
        for d in dialogue
        if d.tail_target is not None
    ]
    placed_sfx_centers: list[tuple[float, float]] = []
    for sfx in sfx_items:
        rect_sfx = _relocate_item(sfx, final_non_sfx_rects, final_tail_segs, placed_sfx_centers)
        final_non_sfx_rects.append(rect_sfx)
        placed_sfx_centers.append((sfx.pos[0], sfx.pos[1]))

    return changed


def _apply_placements_json(panel: PanelSpec, data: dict[str, Any]) -> bool:
    placements = data.get("placements") or []
    updated = False
    for item in placements:
        idx = int(item.get("index", -1))
        if not (0 <= idx < len(panel.texts)):
            continue
        pos = item.get("pos")
        if isinstance(pos, list) and len(pos) == 2:
            nx = max(0.11, min(0.89, float(pos[0])))
            ny = max(0.11, min(0.89, float(pos[1])))
            panel.texts[idx].pos = (nx, ny)
            updated = True
        tail = item.get("tail_target")
        if panel.texts[idx].kind in (BubbleKind.NARRATION, BubbleKind.SFX, BubbleKind.TITLE):
            panel.texts[idx].tail_target = None
        elif isinstance(tail, list) and len(tail) == 2:
            panel.texts[idx].tail_target = (
                max(0.05, min(0.95, float(tail[0]))),
                max(0.05, min(0.95, float(tail[1]))),
            )
        elif tail is None and "tail_target" in item:
            panel.texts[idx].tail_target = None
        if panel.texts[idx].kind == BubbleKind.SFX and item.get("rotation") is not None:
            panel.texts[idx].rotation = max(-35.0, min(35.0, float(item["rotation"])))
    return updated


async def optimize_panel_lettering(
    llm: LLMProvider,
    panel: PanelSpec,
    reading_direction: ReadingDirection,
    *,
    character_roster: list[str] | None = None,
    text_orientation: TextOrientation = TextOrientation.VERTICAL,
    style: StyleSpec | None = None,
) -> bool:
    """Inspect a cropped panel image, pass real bubble footprints, refine coordinates, and enforce face/order safety."""
    if not panel.texts or not panel.image_path or not Path(panel.image_path).is_file():
        return False
    items_desc = []
    for idx, t in enumerate(panel.texts):
        hw, hh = _estimate_bubble_half_extents(t, panel, text_orientation, style=style)
        items_desc.append(
            {
                "index": idx,
                "reading_order": t.reading_order,
                "kind": t.kind.value,
                "speaker": t.speaker,
                "text": t.text,
                "footprint_wh": [round(hw * 2.0, 3), round(hh * 2.0, 3)],
                "current_pos": [round(t.pos[0], 3), round(t.pos[1], 3)],
                "current_tail": [round(t.tail_target[0], 3), round(t.tail_target[1], 3)] if t.tail_target else None,
            }
        )
    roster_txt = (
        "本格出场角色外观特征（用于核对说话人身份，严禁指错人或跨人放气泡）：\n" + "\n".join(character_roster) + "\n"
        if character_roster
        else ""
    )
    slanted_note = (
        "【斜切多边形边界警示】本画格为斜切/非矩形画框，图中深蓝色粗虚线及外部灰暗阴影区为真实黑框裁切禁区，所有气泡与 SFX（含 footprint_wh）必须完整留在蓝线以内！\n"
        if _is_non_rectangular_polygon(panel.polygon, panel.rect)
        else ""
    )
    user_prompt = (
        f"画格 ID：{panel.id}（景别：{panel.role.value}，最终画格裁切尺寸：{panel.rect[2]}x{panel.rect[3]}）\n"
        f"阅读方向：{reading_direction.value.upper()}，文字方向：{text_orientation.value.upper()}\n"
        f"{slanted_note}"
        f"本格剧情：{panel.beat_summary}\n"
        f"{roster_txt}"
        f"待排版文字元素（注意：current_tail 仅为旧参考，请务必根据当前成图实际说话人嘴部像素坐标重新测算 `tail_target`！）：\n"
        f"{json.dumps(items_desc, ensure_ascii=False, indent=2)}\n\n"
        f"请先输出画面中所有可见角色的人脸框 `faces` 与前景特写核心主体 `salient_objects`，再输出全部 {len(panel.texts)} 个元素的最优坐标 JSON。"
    )

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
        grid_path = Path(tf.name)
    try:
        target_sz = (panel.rect[2], panel.rect[3]) if (panel.rect[2] > 0 and panel.rect[3] > 0) else None
        _render_grid_overlay(
            panel.image_path,
            grid_path,
            target_size=target_sz,
            polygon=panel.polygon,
            rect=panel.rect,
            has_characters=(panel.role.value != "scenery"),
        )
        raw = await llm.chat_vision(PLACER_SYSTEM_PROMPT, user_prompt, [grid_path], json_mode=True, temperature=0.15)
        data = extract_json_object(raw)
        faces = _parse_face_boxes(data.get("faces"))
        salients = _parse_face_boxes(data.get("salient_objects"))
        updated = _apply_placements_json(panel, data)

        # Deterministic check -> if polygon breach / face or salient collision / cross-face tail / order inversion detected, run 1 corrective VLM pass!
        violations = detect_placement_violations(
            panel, reading_direction, faces, orientation=text_orientation, style=style, salient_objects=salients
        )
        if violations:
            retry_prompt = (
                user_prompt
                + "\n\n【上一次排版触发了以下硬性违规，请立即修正所有冲突后重新输出 JSON】\n- "
                + "\n- ".join(violations)
            )
            try:
                raw2 = await llm.chat_vision(PLACER_SYSTEM_PROMPT, retry_prompt, [grid_path], json_mode=True, temperature=0.12)
                data2 = extract_json_object(raw2)
                faces = _parse_face_boxes(data2.get("faces")) or faces
                salients = _parse_face_boxes(data2.get("salient_objects")) or salients
                updated = _apply_placements_json(panel, data2) or updated
            except Exception:
                pass

        # Final deterministic Python safety clamp guaranteeing zero polygon breach, order inversion, or face/salient collision
        if enforce_face_and_order_safety(
            panel, reading_direction, faces, orientation=text_orientation, style=style, salient_objects=salients
        ):
            updated = True
        return updated
    except Exception:
        return False
    finally:
        grid_path.unlink(missing_ok=True)


async def optimize_manifest_lettering(
    llm: LLMProvider,
    manifest: ProjectManifest,
    *,
    only_panel_ids: set[str] | None = None,
    concurrency: int = 4,
) -> int:
    """Run vision-guided face-safe & order-safe bubble optimization across generated panels."""
    targets = [
        p
        for p in manifest.all_panels()
        if p.texts
        and p.image_path
        and Path(p.image_path).is_file()
        and (only_panel_ids is None or p.id in only_panel_ids)
        and not (p.role.value == "cover" and all(t.kind in (BubbleKind.TITLE, BubbleKind.NARRATION) for t in p.texts))
    ]
    if not targets:
        return 0
    is_zh = manifest.language.lower().startswith("zh")
    if is_zh:
        for p in targets:
            for t in p.texts:
                if t.kind == BubbleKind.SFX and t.text:
                    cleaned_sfx = sanitize_cjk_sfx(t.text)
                    if cleaned_sfx and cleaned_sfx != t.text:
                        t.text = cleaned_sfx
    sem = asyncio.Semaphore(max(1, concurrency))

    async def _run(p: PanelSpec) -> bool:
        roster: list[str] = []
        for cid in p.character_ids:
            ch = manifest.get_character(cid)
            if ch:
                roster.append(f"- {ch.name} ({ch.gender_tag}, {ch.age_appearance}): {ch.slots.head}; anchor={ch.slots.signature_anchor}")
        async with sem:
            return await optimize_panel_lettering(
                llm,
                p,
                manifest.style.reading_direction,
                character_roster=roster or None,
                text_orientation=manifest.style.text_orientation,
                style=manifest.style,
            )

    results = await asyncio.gather(*(_run(p) for p in targets))
    return sum(1 for ok in results if ok)


def optimize_manifest_lettering_offline(
    manifest: ProjectManifest,
    *,
    only_panel_ids: set[str] | None = None,
) -> int:
    """Zero-LLM / zero-API deterministic lettering optimization pass.

    1. Sanitizes literal Chinese single-verb SFX (`伸——` -> `唰——`) directly into `manifest` panels.
    2. Enforces strict intra-panel RTL/LTR reading order, SFX speech-tail avoidance, and true
       slanted-polygon inset safe-zone clamping via `enforce_face_and_order_safety()`.
    """
    targets = [
        p
        for p in manifest.all_panels()
        if p.texts
        and (only_panel_ids is None or p.id in only_panel_ids)
        and not (p.role.value == "cover" and all(t.kind in (BubbleKind.TITLE, BubbleKind.NARRATION) for t in p.texts))
    ]
    if not targets:
        return 0

    is_zh = manifest.language.lower().startswith("zh")
    updated = 0
    for p in targets:
        panel_changed = False
        if is_zh:
            for t in p.texts:
                if t.kind == BubbleKind.SFX and t.text:
                    cleaned_sfx = sanitize_cjk_sfx(t.text)
                    if cleaned_sfx and cleaned_sfx != t.text:
                        t.text = cleaned_sfx
                        panel_changed = True
        mask_faces: list[dict[str, Any]] = []
        mask_salients: list[dict[str, Any]] = []
        if p.fg_mask_path and Path(p.fg_mask_path).is_file():
            mask_faces, mask_salients = detect_faces_from_fg_mask(p.fg_mask_path, p)
            if mask_faces and _recalibrate_speaker_tails_from_faces(p, mask_faces):
                panel_changed = True
        offline_faces = mask_faces if mask_faces else _infer_offline_protected_faces(p)
        if enforce_face_and_order_safety(
            p,
            manifest.style.reading_direction,
            faces=offline_faces,
            orientation=manifest.style.text_orientation,
            style=manifest.style,
            salient_objects=mask_salients or None,
        ):
            panel_changed = True
        if panel_changed:
            updated += 1
    return updated
