"""Editorial Manga QA Reviewer (5-dimension VLM audit + targeted repair routing)."""

from __future__ import annotations

import json
from pathlib import Path

from ..core.models import PageSpec, ProjectManifest, QAIssue, QAReport
from ..providers.base import LLMProvider
from ..providers.llm import extract_json_object


QA_SYSTEM_PROMPT = """你是日本一流商业漫画杂志的资深责任编辑（监修）。
用户会提供：
- 本项目的角色与场景视觉圣经（文字 + 参考设定图）
- 本页已合成的完整漫画成页（以及必要时的单格原图）

请像严格把关连载刊登标准的职业编辑一样，从以下 5 个维度独立打分（0.0–10.0）：
1. `character_consistency`: 人物脸型、发型、唯一视觉锚点（含**单侧眼罩/伤疤/发饰的左右方位严格一致**）、服装（含全彩模式主服色锁定）在同页及与设定表之间是否严格一致？有无**跨世界服饰/武器穿帮**（如古代刀剑出现在现代宿舍）、**单格内同一角色双分身克隆**、或**前景巨手画中画叠加在中景画面上（仿佛长出第三只手）**？手部解剖（五指数量、关节比例、拿道具姿态）和肢体结构是否自然无畸形？
2. `scene_continuity`: 场景建筑、道具（如屏幕数量、时代吻合度、关键道具不能被画成错误物品如戒指变成钥匙）、光影方向与时段是否连贯统一？
3. `composition_storytelling`: 景别交替、视线流向（遵循 RTL 或 LTR）、构图冲击力是否具备职业水准？有无“全员呆板直视镜头”、“姿态照抄设定表”、“同格画中画/双时间线拼贴”或因过度裁切导致的残缺构图？
4. `style_adherence`: 是否严格遵守指定画风与色彩模式（例如黑白模式是否零串色/零发黄、无照片散景高斯模糊、线稿网点质感是否统一）？
5. `lettering_readability`: 气泡与拟声词是否严禁挡脸/挡眼/挡手、是否严禁跨角色放气泡拉线、尾尖是否指向正确说话人、同格多气泡读序是否严格符合页面 RTL/LTR 方向？

【一票否决硬红线（baked_text_or_empty_box 与单侧特征镜像）】
- 请逐格放大审查画面底图本身（而非后期写植的中文气泡）是否残留：**悬浮在画面上的 AI 烤死日文片假名/平假名拟声词（如 ガッ/フッ/バッ/シッ/ドン）、显眼的英文/乱码 UI 弹窗按钮（如 Cancel/Private Message/System Notification）、武器刀刃/头显/全息屏上烤入的英文字母或字母化符文（如 SOUL EATER、ZNZ、RPK）、或 AI 自己画出的悬浮空白方框/空白对话框**！
- **切勿误杀**：远处背景纸箱上的微小装饰标签、书脊纹理或道具盒上的抽象几何花纹不属于“悬浮烤字/空框污染”，不要因此触发一票否决（如确实显眼杂乱最多记为 `nice`）。
- 一旦任意画格命中上述真正的悬浮烤字/刀刃头显字母/空框/显眼 UI 弹窗污染，必须在 JSON 中将 `"baked_text_or_empty_box": true`，并将 `overall_score` 硬性封顶在 `<= 5.5`、`passed` 设为 `false`，同时为对应画格输出 `severity: "must"`, `category: "text_leak"`, `repair_action: "i2i_refine"`（或 `regenerate_t2i`）！
- 若检测到**单侧标志特征左右镜像穿帮**（如眼罩/独眼/伤疤/单片眼镜在不同格中左右眼互换）、**单格同角色双分身/前景巨手三手叠加**或**跨世界武器/古装寄生穿帮**，也必须输出 `severity: "must"`, `passed: false`，并使用 `i2i_refine` 或 `regenerate_t2i` 强制修正！

对任何真正影响职业成片品质的问题，给出精准的 `issues`、`repair_action` 和可选的 `negative_additions`（英文短负向词列表，用于排除误画的错误道具/字母，例如 `["key", "padlock"]` 或 `["blade letters", "visor text"]`）：
- `regenerate_t2i`: 构图、视角、姿态、双分身、画中画多手、跨世界武器穿帮或人物崩坏需要修改提示词重新生成
- `i2i_refine`: 整体构图极佳但局部细节/烤死文字/空白框/眼罩左右/手部需微调
- `adjust_bubble`: 画面本身很好，只需调整气泡位置、尾尖或读序（不要浪费算力重画！）

【严格 JSON 输出格式】
{
  "overall_score": 8.4,
  "baked_text_or_empty_box": false,
  "scores": {
    "character_consistency": 8.5,
    "scene_continuity": 8.5,
    "composition_storytelling": 8.2,
    "style_adherence": 9.0,
    "lettering_readability": 7.8
  },
  "passed": true,
  "issues": [
    {
      "panel_id": "p1_2",
      "severity": "must",
      "category": "character",
      "issue": "一句话明确问题",
      "suggestion": "一句话可执行修正指令（英文补充提示词或气泡坐标建议）",
      "repair_action": "regenerate_t2i",
      "negative_additions": ["optional unwanted prop or text token"]
    }
  ],
  "notes": "总体编辑评语"
}"""


class EditorialQAReviewer:
    """Inspects composed pages + reference sheets and routes targeted repairs."""

    def __init__(self, llm: LLMProvider, pass_threshold: float = 7.8) -> None:
        self.llm = llm
        self.pass_threshold = pass_threshold

    async def review_page(self, manifest: ProjectManifest, page: PageSpec, round_no: int) -> QAReport:
        images: list[str | Path] = []
        img_legend: list[str] = []

        # Attach reference sheets used on this page first
        used_chars = {cid for p in page.panels for cid in p.character_ids}
        for cid in used_chars:
            ch = manifest.get_character(cid)
            if ch and ch.reference_sheet_path and Path(ch.reference_sheet_path).is_file():
                images.append(ch.reference_sheet_path)
                img_legend.append(f"图 {len(images)}: 角色设定参考表 - {ch.name} ({ch.slots.signature_anchor})")

        if page.location_id:
            loc = manifest.get_location(page.location_id)
            if loc:
                wp = loc.reference_sheet_paths.get("wide")
                if wp and Path(wp).is_file():
                    images.append(wp)
                    img_legend.append(f"图 {len(images)}: 场景设定参考表 - {loc.name}")

        if page.composed_image_path and Path(page.composed_image_path).is_file():
            images.append(page.composed_image_path)
            img_legend.append(f"图 {len(images)}: 第 {page.page} 页完整拼合嵌字成片")
        else:
            for p in page.panels:
                if p.image_path and Path(p.image_path).is_file():
                    images.append(p.image_path)
                    img_legend.append(f"图 {len(images)}: 单格原图 {p.id} ({p.role.value})")

        panel_summary = [
            {
                "panel_id": p.id,
                "role": p.role.value,
                "characters": p.character_ids,
                "beat": p.beat_summary,
                "gaze": p.gaze_direction,
            }
            for p in page.panels
        ]
        eff_color = (page.color_mode_override or manifest.style.color_mode).value
        color_note = (
            f"{eff_color}（本页为故意设定的卷头全彩封面/彩页，请按全彩商业漫标准审查，切勿以黑白要求扣分！）"
            if page.color_mode_override is not None
            else eff_color
        )
        redraw_audit_block = ""
        if manifest.mode == "manga2manga":
            rm_val = str((manifest.metadata or {}).get("redraw_mode", "auto"))
            lm_val = str((manifest.metadata or {}).get("layout_mode", "preserve"))
            redraw_audit_block = (
                f"\n\n【重绘（manga2manga）专项审计清单（模式={rm_val}，布局={lm_val}）】\n"
                "1. 原图残影零残留：严查底图是否透出或残留原漫画旧对白气泡、旧日文片假名/平假名/英文拟声词、汉化组印章/小方框、网站水印或旧页码；"
                "若存在任何明显残影，立即触发 `baked_text_or_empty_box: true` 与 `severity: must / category: text_leak`！\n"
                "2. 目标画风与维度纯度：核查目标画风是否彻底落实（2d_to_3d 必须具真实 3D 体积感与 PBR 材质且无 2D 平面墨线网点；"
                "3d_to_2d 必须彻底剔除 3D 塑料反光与写实毛孔呈现灵动 2D 手绘日漫感；colorize 必须零网点灰脏残影且全话色板统一；"
                "remaster 必须达到商业漫画精准人体解剖、五指与立体透视水准而非照抄粗糙草稿线）！\n"
                "3. 角色多形态与跨页色板一致：核查服装/变身/战损状态切换是否准确，发色、瞳色、服色与环境色温是否与参考表及同页其他格严格一致。\n"
                "4. 剧情忠实与译文嵌字自然度：核查本页事件节拍是否忠实原漫画，对白与拟声词是否自然符合目标语言且无挡脸、错指或读序倒置。"
            )

        user_msg = (
            f"审查作品：《{manifest.title}》 第 {page.page} 页（第 {round_no} 轮监修）\n"
            f"目标风格：{manifest.style.name}（本页色彩模式：{color_note}，阅读方向：{manifest.style.reading_direction.value}）\n"
            f"附图顺序说明：\n" + "\n".join(img_legend) + "\n\n"
            f"本页分格规格：\n{json.dumps(panel_summary, ensure_ascii=False, indent=2)}"
            f"{redraw_audit_block}"
        )

        raw = await self.llm.chat_vision(QA_SYSTEM_PROMPT, user_msg, images, json_mode=True, temperature=0.2)
        data = extract_json_object(raw)

        issues: list[QAIssue] = []
        for it in (data.get("issues") or []):
            raw_pid = str(it.get("panel_id", "")).strip()
            pid_list = [p.strip() for p in raw_pid.replace("，", ",").split(",") if p.strip()] or [raw_pid]
            raw_negs = it.get("negative_additions") or []
            if isinstance(raw_negs, str):
                neg_adds = [tok.strip() for tok in raw_negs.split(",") if tok.strip()]
            elif isinstance(raw_negs, list):
                neg_adds = [str(tok).strip() for tok in raw_negs if str(tok).strip()]
            else:
                neg_adds = []
            for single_pid in pid_list:
                issues.append(
                    QAIssue(
                        panel_id=single_pid,
                        severity="must" if it.get("severity") == "must" else "nice",
                        category=it.get("category", "character")
                        if it.get("category") in ("character", "scene", "composition", "style", "anatomy", "text_leak", "bubble")
                        else "composition",
                        issue=str(it.get("issue", "")),
                        suggestion=str(it.get("suggestion", "")),
                        repair_action=it.get("repair_action", "regenerate_t2i")
                        if it.get("repair_action") in ("regenerate_t2i", "i2i_refine", "adjust_bubble", "manual")
                        else "regenerate_t2i",
                        negative_additions=list(neg_adds),
                    )
                )
        overall = float(data.get("overall_score", 7.0))
        scores_dict = {k: float(v) for k, v in (data.get("scores") or {}).items()}
        baked_flag = bool(data.get("baked_text_or_empty_box") or data.get("baked_text_or_empty_box_violation"))
        has_text_leak_must = any(i.category == "text_leak" and i.severity == "must" for i in issues)

        # Hard veto rule: baked AI katakana/garbled UI/empty boxes ALWAYS cap score <= 5.5 and fail QA!
        if baked_flag or has_text_leak_must:
            overall = min(overall, 5.5)
            scores_dict["lettering_readability"] = min(scores_dict.get("lettering_readability", 5.5), 5.5)
            if baked_flag and not has_text_leak_must:
                fallback_pid = page.panels[0].id if page.panels else f"p{page.page}_1"
                issues.append(
                    QAIssue(
                        panel_id=fallback_pid,
                        severity="must",
                        category="text_leak",
                        issue="Detected baked-in AI text, katakana SFX, garbled UI, or empty white frame in artwork.",
                        suggestion="Completely remove all baked katakana/text/UI boxes from the artwork and seamlessly reconstruct background.",
                        repair_action="i2i_refine",
                    )
                )

        must_count = sum(1 for i in issues if i.severity == "must")
        passed = bool(data.get("passed", overall >= self.pass_threshold and must_count == 0))
        if must_count > 0 or overall < self.pass_threshold or baked_flag:
            passed = False

        return QAReport(
            round_no=round_no,
            overall_score=overall,
            scores=scores_dict,
            passed=passed,
            issues=issues,
            notes=str(data.get("notes", "")),
        )


def panel_has_text_leak(report: QAReport, panel_id: str) -> bool:
    """Return True if the QA report flags `panel_id` with a baked-text / empty-box `text_leak` violation."""
    for iss in report.issues:
        pid_tokens = [p.strip() for p in iss.panel_id.replace("，", ",").split(",") if p.strip()]
        if panel_id in pid_tokens and iss.category == "text_leak":
            return True
    return False


def apply_qa_report_to_page(
    page: PageSpec,
    report: QAReport,
    *,
    pass_threshold: float = 7.8,
) -> None:
    """Persist per-panel `qa_score`, `qa_feedback`, and pass status derived from a page `QAReport`."""
    dim_vals = [float(v) for v in (report.scores or {}).values()]
    dim_avg = (sum(dim_vals) / len(dim_vals)) if dim_vals else float(report.overall_score)
    base_score = max(0.0, min(10.0, 0.6 * float(report.overall_score) + 0.4 * dim_avg))

    issues_by_panel: dict[str, list[QAIssue]] = {}
    for iss in report.issues:
        for pid_tok in [p.strip() for p in iss.panel_id.replace("，", ",").split(",") if p.strip()]:
            issues_by_panel.setdefault(pid_tok, []).append(iss)

    any_panel_issues = bool(issues_by_panel)
    has_other_text_leak_veto = any(
        iss.category == "text_leak" and iss.severity == "must" for iss in report.issues
    )
    non_veto_dims = [
        float(v)
        for k, v in (report.scores or {}).items()
        if k != "lettering_readability"
    ]
    clean_dim_avg = (sum(non_veto_dims) / len(non_veto_dims)) if non_veto_dims else dim_avg

    for panel in page.panels:
        p_issues = issues_by_panel.get(panel.id, [])
        if p_issues:
            penalty = 0.0
            fb_parts: list[str] = []
            has_must = False
            has_text_leak_must = False
            for iss in p_issues:
                if iss.severity == "must":
                    has_must = True
                    if iss.category == "text_leak":
                        has_text_leak_must = True
                    cat_pen = 1.8 if iss.category in ("anatomy", "character", "text_leak") else 1.3
                    penalty += cat_pen
                else:
                    penalty += 0.45
                fb_parts.append(f"[{iss.severity}/{iss.category}] {iss.issue} -> {iss.suggestion}")
            sc = max(1.0, min(10.0, base_score - penalty))
            if has_text_leak_must:
                sc = min(sc, 5.5)
            panel.qa_score = round(sc, 2)
            panel.qa_feedback = " | ".join(fb_parts)
            if not has_must and panel.qa_score >= pass_threshold and panel.status == "generated":
                panel.status = "qa_passed"
        else:
            # Clean panel on a page where a sibling triggered a page-wide text_leak veto MUST NOT be dragged down by that sibling!
            if has_other_text_leak_veto and non_veto_dims:
                clean_score = min(10.0, max(base_score + 0.35, clean_dim_avg))
            else:
                clean_score = min(10.0, base_score + (0.35 if any_panel_issues else 0.0))
            panel.qa_score = round(clean_score, 2)
            note_suffix = f" ({report.notes[:80]})" if report.notes else ""
            panel.qa_feedback = f"QA R{report.round_no}: clean ({panel.qa_score:.2f}/10){note_suffix}"
            if panel.qa_score >= pass_threshold and panel.status == "generated":
                panel.status = "qa_passed"
