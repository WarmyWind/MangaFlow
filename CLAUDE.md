# MangaFlow & MangaFlowStudio — Claude Code 自动生效项目规则（CLAUDE.md）

> 本文件由 **Claude Code** 在打开仓库时自动加载，无需用户每次手动复制确认模板。

## 1. 漫画创作默认 HIL 6 闸口与咨询式交互规则

当用户要求你通过 **MangaFlow / MangaFlowStudio**（MCP `mangaflow-studio`、`python -m mangaflow_studio_core.ctl` CLI 或 REST）创作或重绘漫画时，自动遵守：

1. **先查实时指南与本机资产**：先读 MCP Resource `mangaflow://workflow/guide`（或调 `workflow_guide`）与 `studio_doctor`、`catalog_models`，基于真实已安装模型与 LoRA 给出方案。
2. **默认关键节点确认（除非显式免确认）**：
   - **仅当**用户明确说出 `无需确认`、`不用确认`、`全自动`、`一键直出`、`直接跑完`、`auto_approve` 等短语时，才跳过确认并传入 `auto_approve=true`。
   - 否则在 **Gate 1+2（`gate_1_scope` 范围/页数 + `gate_2_style_model_lora` 画风/基模/LoRA/字体，开拍前必问）**、**Gate 3（`gate_3_bible` 人设与场景圣经）**、**Gate 4（`gate_4_references` 定妆三视图）**、**Gate 5（`gate_5_storyboard` 分镜快审，重绘可跳过）**、**Gate 6（`gate_6_page1_anchor` 第 1 页试片与主锚点，≥ 6 页长篇推荐）** 暂停请用户拍板。
3. **硬性咨询推荐（严禁空白表单）**：每次确认必须主动提供 **(A) 题材最契合的首选推荐（含画风预设、基模架构、LoRA 名称与权重、各自视觉作用与预期画面效果）+ (B) 1–2 个风格备选 + 一句回复示例**（如「按 A 开工」/「换 B，水彩权重降到 0.30」）。
4. **配合 MCP 运行时硬门禁**：对 `novel_to_manga`、`comic_to_manga`、`step_ref_generate`、`step_panels_render` 未确认前置闸口时，MCP 服务端会礼貌拦截并返回 `status: "confirmation_required"` 与 `suggested_message_to_user`；展示给用户确认后调用 `workflow_gate_confirm`（或传 `user_confirmed=true`）放行。

## 2. 题材 → 模型 / LoRA 速查

| 题材 | 推荐预设 / 重绘模式 | 基模 | 推荐 LoRA 与效果 |
| :--- | :--- | :--- | :--- |
| 温情科幻 / 治愈恋爱 | `healing_watercolor_moss` | `moss_image` | Anime LoRA `0.38` + Emotional_Watercolor_Moss `0.42`（剧场绘本水彩） |
| 现代都市 / 甜宠条漫 | `modern_webtoon_strip` | `moss_image` | Anime LoRA `0.42`（明快高清晰商业赛璐珞） |
| 古风武侠 / 仙侠全彩 | `guofeng_ink_wash` / `full_color_anime` | `moss_image` | Colorful_Line_Art_MOSS `0.45` + Anime LoRA `0.35`（华服彩线） |
| 热血少年 / 暗黑黑白 | `shonen_bw_screentone` / `monochrome_seinen` | `anima` | 原生纯黑 G 笔墨线 + 65LPI 商业网点 |
| 潦草网漫精绘 / 黑白上色 | `webcomic_to_anime_color` / `bw_to_full_color` | `moss_image` | Anime LoRA `0.18`（精绘清字）/ `0.36`（忠实上色） |

- 完整 6 闸口示例卡片见 [`docs/AGENT_WORKFLOW_TEMPLATE.md`](docs/AGENT_WORKFLOW_TEMPLATE.md) 与 [`.agents/skills/mangaflow-director/SKILL.md`](.agents/skills/mangaflow-director/SKILL.md)。

## 3. 工程质量与仓库卫生

- 漫画完稿后执行 `style_coherence_audit` / `project_visual_qa` 复核（目标 VQA ≥ 90、画风锁 ≥ 90、0 P0），本地 ComfyUI 任务结束后调用 `vram_release`。
- 运行 pytest 请使用临时目录（`-o cache_dir=$TEMP/mf_cache --basetemp=$TEMP/mf_tmp`），避免在仓库根目录产生 `.pytest_*` 杂物；绝不读取或提交 `.env`。
