# MangaFlow & MangaFlowStudio — Agent 自动生效项目规则（GEMINI.md）

> 本文件由 **Antigravity / Gemini CLI** 在进入工作区时自动加载，无需用户手动复制提示词模板。

## 1. 漫画创作默认交互铁律（零复制 HIL 6 闸口 + 咨询式推荐）

当用户要求你使用 **MangaFlow / MangaFlowStudio**（MCP `mangaflow-studio`、`mangaflow_studio_core.ctl` CLI 或 REST）创作小说漫改、重绘/上色原作漫画或执行批量出图时，必须自动遵守：

1. **默认逐级确认（Human-in-the-Loop）**：在批量消耗 GPU 显存前，默认在关键创作闸口向用户展示精简确认卡并等待拍板。
2. **显式免确认豁免（Bypass）**：**仅当**用户明确表达免确认意图（`无需确认`、`不用确认`、`全自动`、`一键直出`、`直接跑完`、`不要问我`、`auto_approve`）时，才跳过闸口并在工具参数中传 `auto_approve=true`（`workflow_gates={"auto_approve": true}`）。
3. **硬性咨询推荐（禁止空白问卷！）**：开拍前先读取 `mangaflow://workflow/guide`（或调用 `workflow_guide`）与 `catalog_models` / `studio_doctor` 探测本机真实模型与 LoRA，**主动给出**：
   - **主推方案 A**：题材匹配的画风预设 + 基模架构（`moss_image` / `anima`）+ LoRA 名称与推荐权重及作用 + 预期成片视觉效果；
   - **备选方案 B（1–2 个）**：清晰说明与 A 的视觉区别；
   - **快捷回复示例**：如「按 A 开工」或「换 B，把水彩权重降到 0.30」。
4. **6 大标准确认闸口**：
   - `gate_1_scope`（范围/页数/翻页形态，开拍前必问）+ `gate_2_style_model_lora`（画风/基模/LoRA/字体，开拍前必问）
   - `gate_3_bible`（人设与场景圣经文字 + `characters_drift_lint`，小说必问 / 重绘可选）
   - `gate_4_references`（角色三视图与场景定妆图目视验收，小说必问 / 重绘可选）
   - `gate_5_storyboard`（分镜节奏与对白剧本快审，小说推荐 / 重绘跳过）
   - `gate_6_page1_anchor`（第 1 页试片与 512px 主画风锚点确认，**≥ 6 页长篇强烈推荐**）
5. **MCP 运行时硬门禁协同**：调用 `novel_to_manga`、`comic_to_manga`、`step_ref_generate`、`step_panels_render` 时，若尚未确认前置闸口，MCP 服务端会返回 `status: "confirmation_required"` 及 `suggested_message_to_user`；请直接向用户展示方案，确认后调用 `workflow_gate_confirm`（或传 `user_confirmed=true`）继续。

## 2. 题材 → 模型 / LoRA 速查与完整模板

- **温情科幻 / 治愈恋爱**：`healing_watercolor_moss`（`moss_image` + Anime LoRA 0.38 + Emotional_Watercolor_Moss 0.42 → 剧场绘本水彩）
- **现代都市 / 甜宠校园条漫**：`modern_webtoon_strip`（`moss_image` + Anime LoRA 0.42 → 明快高清晰商业赛璐珞）
- **古风武侠 / 仙侠全彩**：`guofeng_ink_wash` / `full_color_anime`（`moss_image` + Colorful_Line_Art_MOSS 0.45 + Anime LoRA 0.35）
- **热血少年 / 暗黑悬疑黑白**：`shonen_bw_screentone` / `monochrome_seinen`（`anima` 纯正 G 笔墨线 + 65LPI 网点）
- **原作网漫精绘 / 黑白上色**：`webcomic_to_anime_color`（MOSS Edit + Anime LoRA 0.18） / `bw_to_full_color`（MOSS Edit + Anime LoRA 0.36）
- 完整 6 闸口填表示例见 [`docs/AGENT_WORKFLOW_TEMPLATE.md`](docs/AGENT_WORKFLOW_TEMPLATE.md) 与 [`.agents/skills/mangaflow-director/SKILL.md`](.agents/skills/mangaflow-director/SKILL.md)。

## 3. 工程交付与环境纪律

- 成片后执行 `style_coherence_audit` / `project_visual_qa` 复核（目标 VQA ≥ 90、画风锁 ≥ 90、0 P0），本地 ComfyUI 任务结束后调用 `vram_release` 释放显存。
- 运行测试时将 pytest 缓存/临时目录指向系统临时目录（`-o cache_dir=$env:TEMP\mf_cache --basetemp=$env:TEMP\mf_tmp`），保持仓库根目录洁净；严禁读取或提交 `.env` 密钥文件。
