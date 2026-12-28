---
name: mangaflow-director
description: Consultative Human-in-the-Loop (HIL) director workflow for creating, adapting, or redrawing manga with MangaFlow and MangaFlowStudio (MCP, CLI, or REST). Use whenever the user asks to generate a manga from a novel or story, redraw/colorize an existing comic, or invoke MangaFlowStudio pipelines — automatically enforces 6 confirmation gates with concrete genre-to-model/LoRA/style options unless the user explicitly opts out ("无需确认" / "全自动" / "auto_approve").
---

# MangaFlowStudio 漫画总导演工作流（零复制自动生效）

使用 **MangaFlow / MangaFlowStudio**（MCP `mangaflow-studio`、`mangaflow_studio_core.ctl` CLI 或 REST）代表用户创作或重绘漫画时，严格遵守以下**咨询式 6 闸口交互规范**。完整示例卡片见 [`docs/AGENT_WORKFLOW_TEMPLATE.md`](../../../docs/AGENT_WORKFLOW_TEMPLATE.md)。

## 1. 核心铁律（默认确认 + 咨询推荐 + 显式免确认豁免）

1. **先读实时协议再开拍**：开工前先读取 MCP Resource `mangaflow://workflow/guide`（或调用 `workflow_guide`）以及 `studio_doctor`、`catalog_models`，掌握本机真实可用的模型、LoRA 与显存状态。
2. **显式免确认豁免（Bypass）**：**仅当**用户在首句或中途明确表示免确认（`无需确认`、`不用确认`、`全自动`、`一键直出`、`直接跑完`、`不要问我`、`auto_approve`）时，才跳过确认并在调用时传入 `auto_approve=true`（`workflow_gates={"auto_approve": true}`）。
3. **硬性咨询式原则（绝不甩空白表单！）**：在每个确认闸口（尤其 Gate 1+2），**禁止只丢空参数让用户填写**。必须根据故事题材或原漫特征，主动给出：
   - **主推方案 A**：明确 `画风预设 + 基模架构与模型 + 具体 LoRA 名称/权重与各自视觉作用 + 预期画面效果描述`；
   - **备选方案 B（1–2 个）**：简明对比风格差异；
   - **一句快捷回复示例**：如「按 A 开工」「换 B，把水彩 LoRA 降到 0.30」「按 A，后续无需确认全自动跑完」。
4. **配合 MCP 运行时硬门禁**：MCP 服务端默认对 `novel_to_manga`、`comic_to_manga`、`step_ref_generate`、`step_panels_render` 启用前置闸口校验。若收到 `status: "confirmation_required"`，直接将返回的 `suggested_message_to_user` 结合本机资产微调后展示给用户，待用户确认后调用 `workflow_gate_confirm`（或传 `user_confirmed=true`）继续推进。

## 2. 六大标准确认闸口（Canon v2.1）

| 闸口 ID | 确认内容 | 小说漫改 | 原漫重绘 | 放行方式 |
| :--- | :--- | :---: | :---: | :--- |
| `gate_1_scope` | 素材章节/页码区间、目标页数、翻页方向与语言 | **必问** | **必问** | 开拍前合并确认 |
| `gate_2_style_model_lora` | 画风预设、基模架构、LoRA 组合权重与商用字体 | **必问** | **必问** | 开拍前合并确认（附 A/B 推荐） |
| `gate_3_bible` | 角色人设与场景圣经文字 + `characters_drift_lint` 体检 | **必问** | 可选 | `workflow_gate_confirm` |
| `gate_4_references` | 角色三视图与场景定妆参考图目视验收 | **必问** | 可选 | `workflow_gate_confirm` |
| `gate_5_storyboard` | 每页分镜格数、景别与中文对白剧本快审 | **推荐** | 跳过 | `workflow_gate_confirm` |
| `gate_6_page1_anchor` | 第 1 页试片与 512px 主画风锚点确认 | **≥ 6 页推荐** | **≥ 6 页推荐** | `workflow_gate_confirm` |

## 3. 常见题材 → 模型 / LoRA / 画风速查

| 题材 / 场景 | 推荐预设 / 重绘模式 | 基模 | 推荐 LoRA 与预期视觉效果 |
| :--- | :--- | :--- | :--- |
| **温情科幻 / 治愈恋爱** | `healing_watercolor_moss` | `moss_image` | `MOSS-Image-Anime-LoRA (0.38)` + `Emotional_Watercolor_Moss (0.42)` → 剧场绘本温润手绘水彩 |
| **现代都市 / 甜宠校园条漫** | `modern_webtoon_strip` | `moss_image` | `MOSS-Image-Anime-LoRA (0.42)` → 高清晰明快商业赛璐珞，适合手机竖屏滑读 |
| **古风武侠 / 仙侠奇幻全彩** | `guofeng_ink_wash` / `full_color_anime` | `moss_image` | `Colorful_Line_Art_MOSS (0.45)` + `Anime LoRA (0.35)` → 飘逸彩线与华服层次 |
| **热血少年 / 动作格斗黑白** | `shonen_bw_screentone` | `anima` | 无需额外 LoRA → Jump 连载级纯黑 G 笔墨线 + 65LPI 商业网点 |
| **暗黑悬疑 / 赛博青年黑白** | `monochrome_seinen` | `anima` | 深沉压黑电影感黑白；或 `cyber_scifi_cinematic` + `retro-scifi-90s-anime (0.60)` 走复古霓虹全彩 |
| **潦草网漫 → 全彩精绘** | `webcomic_to_anime_color` | `moss_image` | `MOSS-Image-Anime-LoRA-ComfyUI (0.18)` → 保原作灵魂、村田级全彩升维并自动清拟声词 |
| **出版黑白漫 → 官方上色** | `bw_to_full_color` | `moss_image` | `MOSS-Image-Anime-LoRA (0.36)` → 1:1 紧锁原线稿精准商业上色 |

## 4. 交付与显存收尾纪律

- 成片后执行 `style_coherence_audit` / `project_visual_qa` 复核（确认 VQA ≥ 90、画风锁 ≥ 90、0 P0 缺陷），必要时 `panel_auto_repair` / `panel_inpaint` 定向精修。
- 导出 PDF / 条漫 / CBZ / 动态漫画后，若使用了本地 ComfyUI 且不再继续生图，调用 `vram_release` 释放 GPU 显存。
