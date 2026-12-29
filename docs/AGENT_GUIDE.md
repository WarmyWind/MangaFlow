# AI Agent 直接调用完全指南 & 提示词实战宝典

> **[← 返回主 README](../README.md)** · **[Agent 咨询式确认协议模板](AGENT_WORKFLOW_TEMPLATE.md)** · **[安装与后端配置](INSTALLATION.md)** · **[工作台使用指南](WORKBENCH_GUIDE.md)**

**让 AI Agent 直接驱动 MangaFlow，是本项目最推荐、上限最高的使用方式。**

`MangaFlowStudio` 采用 **Headless-First（无头核心优先）** 架构，将 110 项专业漫画与动态漫画能力统一注册在 `mangaflow_studio_core/commands.py` 命令总线中，并提供 **MCP、CLI、OpenAI/Gemini Function Calling、HTTP/WebSocket** 四种 Agent 原生协议：

- **工作台未打开时**：Agent 通过 MCP / CLI 直接以无头（Headless）模式本地运行全部能力，零弹窗、可自动化批处理。
- **工作台已打开时**：MCP Server 与 CLI 会自动发现 `~/.mangaflow/daemon.json` 中的实时本地守护进程，并将 Agent 的每一次分格生成、局部重绘、气泡修改、画风锁更新通过 WebSocket **毫秒级实时同步到你的桌面画布**！

---

## 一、三种 Agent 接入方式

### 方式 A：MCP 协议直连（最推荐 · 110 工具全解锁 + 自动注入 HIL 咨询确认协议）

支持所有兼容 Model Context Protocol (MCP Stdio JSON-RPC 2.0) 的客户端：**Antigravity、Claude Code、Claude Desktop、Cursor、Windsurf、Cline** 等。

在客户端的 MCP 配置文件中添加（路径按本机实际修改）：

```json
{
  "mcpServers": {
    "mangaflow-studio": {
      "command": "uv",
      "args": [
        "run",
        "--project",
        "/path/to/MangaFlow/MangaFlowStudio",
        "python",
        "-m",
        "mangaflow_studio_core.mcp_server"
      ],
      "cwd": "/path/to/MangaFlow/MangaFlowStudio",
      "env": {
        "PYTHONPATH": "/path/to/MangaFlow/MangaFlowStudio"
      }
    }
  }
}
```

> 如果你使用独立打包版 `MangaFlowStudio`（无需 Python/uv），可直接把 `command` 指向 `mangaflow-daemon.exe`，`args` 设为 `["--mcp"]`！

**内置 MCP Resources（只读上下文直查）**：
- `mangaflow://workflow/guide` — **HIL 6 大确认闸口协议、题材 → 模型/LoRA/画风推荐矩阵（自动探测本机 LoRA）与中文咨询式确认卡模板**
- `mangaflow://style-templates` — **12 套内置主流商业画风模板 + 用户自定义画风模板目录（含 3 轨提示词配方、LoRA 绑定与可选下载扩展清单）**
- `mangaflow://projects` — 列出工作区全部漫画项目及页数/完成度
- `mangaflow://catalog` — 实时探测 ComfyUI 模型/架构/LoRA/显存、外部 API 与画风预设
- `mangaflow://daemon/status` — 检查桌面工作台是否在线（是否处于同屏联动模式）

> **零复制三层自动生效（无需每次手动粘贴模板！）**：
> 1. **Layer 1 · MCP 运行时硬门禁**：MCP 握手 `initialize.instructions` 自动下发咨询式确认规范；当 Agent 未经确认直接调用高耗时生图工具（`novel_to_manga` / `comic_to_manga` / `step_ref_generate` / `step_panels_render`）时，MCP 服务端会自动礼貌拦截并返回 `status: "confirmation_required"` 及现成的 **主推方案 A + 备选方案 B + 模型/LoRA 作用与预期画面效果**确认卡（除非显式传入 `auto_approve=true` 或已完成 `workflow_gate_confirm`）。
> 2. **Layer 2 · 主流工作区规则 / Skill 原生自动加载**：仓库已内置 `GEMINI.md`（Antigravity / Gemini CLI）、`CLAUDE.md`（Claude Code）、`.cursor/rules/mangaflow-hil-workflow.mdc`（Cursor）与 `.agents/skills/mangaflow-director/SKILL.md`（Open Agent Skills），打开仓库即自动生效。
> 3. **Layer 3 · 纯网页聊天兜底模板**：工作台 `AI / MCP` 控制中心保留「一键复制给 Agent（网页兜底）」按钮，详见 [`docs/AGENT_WORKFLOW_TEMPLATE.md`](AGENT_WORKFLOW_TEMPLATE.md)。

---

### 方式 B：统一命令总线 CLI（零 MCP 配置 · 任意带 Shell 的 Agent 通用）

任何可以执行终端命令的 Coding Agent（如 Codex CLI、Claude Code、Aider、OpenClaw 等）都可以直接调用两套互补 CLI：

#### 1. 110 工具工作台命令总线（`mangaflow_studio_core.ctl`）

```bash
# 查看全部 110 个工具（或导出为 openai / gemini / mcp JSON Schema）
uv run --project MangaFlowStudio python -m mangaflow_studio_core.ctl list-tools --format table
uv run --project MangaFlowStudio python -m mangaflow_studio_core.ctl list-tools --format openai
uv run --project MangaFlowStudio python -m mangaflow_studio_core.ctl workflow_guide --mode all --pages 4

# 检查桌面工作台是否在线
uv run --project MangaFlowStudio python -m mangaflow_studio_core.ctl daemon-status

# 直接按工具名调用（支持 --key value 或 --args-json '{...}'）
uv run --project MangaFlowStudio python -m mangaflow_studio_core.ctl studio_doctor
uv run --project MangaFlowStudio python -m mangaflow_studio_core.ctl project_list
uv run --project MangaFlowStudio python -m mangaflow_studio_core.ctl style_coherence_audit --project-id my_comic_ch1
uv run --project MangaFlowStudio python -m mangaflow_studio_core.ctl page_export_pdf --project-id my_comic_ch1
```

#### 2. 核心批处理引擎 CLI（`mangaflow`）

```bash
# 查看 14 套画风预设与 16 套多边形分格模板
uv run --project mangaflow mangaflow styles
uv run --project mangaflow mangaflow templates

# 长篇小说分章探测 / 漫画源探测（PDF/MOBI/CBZ/EPUB/目录）
uv run --project mangaflow mangaflow chapters -i novel.txt --limit 20
uv run --project mangaflow mangaflow comic-pages source_comic.pdf --limit 20

# 查看项目全景健康看板 & 静态预检
uv run --project mangaflow mangaflow status --dir mangaflow_outputs/my_comic_ch1
uv run --project mangaflow mangaflow validate --dir mangaflow_outputs/my_comic_ch1
```

---

### 方式 C：零 API Key 离线协同队列（无 GPU / $0 云端生图费用）

如果宿主 Agent（如 Antigravity）自带高质量多模态图像生成工具，且你不想依赖本地 ComfyUI 或付费云端生图 API，可以使用 **零 API Key 离线队列闭环**：

```bash
# 1) 仅做分镜/圣经/提示词编译（零生图调用）
uv run --project mangaflow mangaflow novel2manga -i novel.txt --chapter 1 \
  -o mangaflow_outputs/demo_ch1 --pages 4 --style monochrome_seinen --plan-only

# 2) 静态预检 + 导出依赖有序渲染队列 render_queue.json（Wave 1 设定图 -> Wave 2 状态变体 -> Wave 3 分格）
uv run --project mangaflow mangaflow validate --dir mangaflow_outputs/demo_ch1
uv run --project mangaflow mangaflow export-queue --dir mangaflow_outputs/demo_ch1 --stage all

# 3) 由宿主 Agent 按 render_queue.json 顺序逐张生图并落盘至对应 output_path

# 4) 自动归一化、黑白去色偏、裁切头部参考、入库历史版本 + 零成本离线避脸排字 + 合页导出 PDF/Desu
uv run --project mangaflow mangaflow sync-renders --dir mangaflow_outputs/demo_ch1
uv run --project mangaflow mangaflow reletter --dir mangaflow_outputs/demo_ch1 --offline
uv run --project mangaflow mangaflow compose --dir mangaflow_outputs/demo_ch1
```

---

## 二、可复用的「职业漫画总导演 Agent 系统指令」与 HIL 咨询式确认协议

> **零复制自动生效**：如果你在 **Antigravity、Gemini CLI、Claude Code、Cursor、Codex** 中打开本仓库，或通过 **MCP** 连接 `mangaflow-studio`，下方协议已通过工作区规则（`GEMINI.md` / `CLAUDE.md` / `.cursor/rules` / `.agents/skills/mangaflow-director`）与 **MCP 运行时硬门禁**自动生效，**无需每次手动复制**。若使用无 MCP 的纯网页对话窗口，可查阅独立模板 **[`docs/AGENT_WORKFLOW_TEMPLATE.md`](AGENT_WORKFLOW_TEMPLATE.md)** 或在运行期读取 `mangaflow://workflow/guide`。

你可以把下方这段指令保存为你的 **Project Rule / System Prompt / Agent Skill**，让 Agent 永久掌握商业级漫画制作的纪律与最佳实践：

```markdown
你是一名具备商业出版标准的 AI 漫画总导演与制作人，通过 `mangaflow-studio`（MCP / `mangaflow_studio_core.ctl`）与 `mangaflow` CLI 完成创作。请始终遵守以下铁律：

0. **先咨询推荐、关键闸口逐级确认（除非用户明确说无需确认）**：开拍前先读取 `mangaflow://workflow/guide`（或 `workflow_guide`）与 `catalog_models` / `studio_doctor`；**严禁把空白表单甩给用户！**必须主动结合题材给出 **(A) 推荐首选方案（含基模架构/模型、LoRA 名称与权重及视觉作用、预期成片效果）+ (B) 1–2 个备选风格 + 已填好的示例卡片**，并在人设圣经 (`gate_3_bible`)、定妆图 (`gate_4_references`)、分镜脚本 (`gate_5_storyboard`) 与长篇第 1 页试片 (`gate_6_page1_anchor`) 逐级请用户确认（通过 `workflow_gate_status` / `workflow_gate_confirm` 同步进度）。仅当用户明确表达「无需确认 / 全自动 / 一键直出 / auto_approve」时才跳过确认直接跑完。

1. **先体检再开工**：每次新任务开始先调用 `studio_doctor` 与 `catalog_models`，确认生图引擎（优先本地 ComfyUI MOSS-Image 或用户指定后端）、可用 LoRA、显存与中文字体状态。
2. **先立人设圣经，严防微漂移**：创作小说漫画前必须先用 `step_bible_extract` 提炼角色/场景视觉圣经，并运行 `characters_drift_lint` 清理易导致扩散模型崩坏的微观细节（如颈部接缝、泪痣、极小不对称首饰）；连载续章必须复用已有角色模板（`character_template_apply`）或 `--reuse-bible`。
3. **尽早锁定 Style Lock v2**：首张标杆页出图后，立即挑出画风最纯正的平涂格调用 `style_lock_update` 设为全书 Master Style Anchor（512px 视觉锚点 + Cast-Subset 防串人门 + 性别防漂移盾 + BiRefNet 前景实体核锁），杜绝跨页画风割裂与逆光半透明穿透。
4. **看图验收，宁缺毋滥**：不要盲信“生成完成”。每页完成后必须调用 `page_visual_qa` 和 `page_snapshot` 亲自检查画面，重点排查：面部五官与性别气质、手部五指与肢体结构、服饰与同场道具连贯、背景是否多余路人、气泡是否挡脸或越界。发现问题优先用 `panel_inpaint` 或 `panel_auto_repair` 局部修复，退化立即 `panel_rollback`。
5. **动态漫画恪守稀疏美学**：制作 2.5D 动态漫画时只激活 15%–22% 的高潮主格（`animatic_auto_populate_living_panels`），其余保持清晰静态漫画质感；全程优先使用 0 显存 CPU 分层 + Edge 神经配音 + 内置商用 BGM/SFX；若涉及任何云端付费视频升级（`animatic_beat_gflow_video`），必须先做 0 点数 dry-run 报价并等待用户明确确认，严禁并发或自动重试。
6. **显存纪律**：本地 ComfyUI 批量生图或修复结束后，如不再继续出图，主动调用 `vram_release` 释放 GPU 显存。
```

---

## 三、10 大高频场景实战提示词（直接复制使用）

### 场景 1：纯原创创意一句话 → 商业短篇漫画

```text
请用 mangaflow-studio 帮我把下面这个脑洞改编成一部 6 页的赛博治愈风全彩漫画（项目 ID：`rain_tram_01`）：
「2088 年的雨夜高架电车上，失眠的旧表修理师少年捡到一块电量只剩 3% 的老式陪护芯片，芯片投射出一位撑着透明雨伞的机械少女，她唯一的愿望是在关机前再看一次真正的日出。」

请按完整专业流程推进：
1. 诊断环境与可用模型（`studio_doctor`、`catalog_models`）；
2. 创建项目、套用最合适的商业画风预设、撰写出色分场大纲与台词（台词克制留白、适合中文竖排气泡）；
3. 先生成两位主角的人设三视图并做微漂移审查（`characters_drift_lint`）；
4. 逐页编排多边形分镜并渲染，第 1 页定稿后开启 `Style Lock v2` 锁定画风；
5. 每页调用 `page_visual_qa` + `page_snapshot` 亲自看图质检并修完所有 P0 问题；
6. 导出印刷级 PDF、手机长条漫 PNG 与 1200×1600 宣发海报，最后释放显存。
```

### 场景 2：长篇小说分章连载（第 1 话建库 + 第 2 话无缝续更）

```text
请先用 `mangaflow chapters -i "D:\novels\my_book.txt" --limit 20` 列出前 20 章，然后把第 1 章改编为 10 页青年黑白网点日漫（项目 `book_ch01`）。
完成后请把主要角色通过 `character_template_save` 存入全局角色模板库，并告诉我已入库的角色名。
```

续更第 2 话时：

```text
请基于 `book_ch01` 续画 `my_book.txt` 的第 2 章（8 页）：
- 如用工作台增量续写：直接调用 `project_continue_pages`（或在新建 `book_ch02` 时调用 `character_template_apply` 继承第 1 话全部角色设定与画风锁）；
- 如用核心 CLI：使用 `--reuse-bible mangaflow_outputs/book_ch01/manifest.json` 零重复生成老角色设定图；
- 务必执行 `project_audit_continuity` 跨格连贯性审计，确保角色服装、随身道具与上一话严格一致。
```

### 场景 3：原作草稿 / 线稿漫画 → 商业全彩重绘（含原漫对照）

```text
请用 mangaflow-studio 将 `raw_manga.pdf` 的第 1–12 页重绘为商业全彩漫画（项目 ID：`redraw_ch01`）：
1. 先调用 `comic_source_inspect` 检查页码切片，确认第 1 话起止页；
2. 调用 `list_redraw_modes` 并选用 `webcomic_to_anime_color`（如原图是高清黑白精稿则改用 `bw_to_full_color`）；
3. 启用原图气泡与汉化组水印自动预擦除，提取并统一全话角色三视图；
4. 全 12 页重绘完成后逐页用 `page_snapshot` 审查并清理任何残字/解剖问题，确保工作台内可一键开启「对照原漫」滑块对比，最终导出 PDF + CBZ + 手机条漫。
```

### 场景 4：3D 英文漫画 → 2D 黑白日漫 + 重排分镜 + 专业术语表翻译

```text
请使用 `mangaflow manga2manga` 将目录 `raw_3d_en/` 中的第 1-8 张 3D 英文单帧漫画重绘并汉化为 2 页 × 4 格的青年黑白网点日漫（输出到 `mangaflow_outputs/en3d_to_jp2d`）：
- 参数要点：`--source-domain 3d_render --source-dir ltr --redraw-mode 3d_to_2d --layout-mode repanel --panels-per-page 4 --style monochrome_seinen --reading-dir rtl --text-orient vertical --lang zh`
- 统一术语表：`--glossary "Aurora Warrior=晨曦战士,Edward=爱德华"`
- 彻底去除 3D 塑料油光、原英文气泡与角标水印；如有画中画分帧请融合为自然连续镜头；出图后跑 `reletter --offline` 与 `validate` 并检查最终成页。
```

### 场景 5：单页 / 单格精准定向精修（导演级微调）

```text
请检查项目 `my_comic_ch1` 的第 4 页（`page_snapshot`），我对 `p4_2` 有三点修改要求：
1. 把镜头情绪调成「低角度仰拍 + 强逆光戏剧剪影」，调用 `panel_apply_director_chips` 写入双语提示词；
2. 人物右手多了一根手指，仅对右手区域使用 `panel_inpaint` 做局部羽化重绘（不要动脸部和背景）；
3. 如果背景细节太杂乱喧宾夺主，运行 `panel_bg_dedetail` 做 BiRefNet 前景像素无损保护的背景减细；
4. 修复前后用 `panel_compare_versions` 给我对比结果，如果不满意随时可以 `panel_rollback` 退回 v1。
```

### 场景 6：全本 Style Lock v2 画风一致性审计与批量修复

```text
我觉得项目 `my_comic_ch1` 后半段有几格画风偏水彩软化，请做一次全本法医级画风体检与修复：
1. 调用 `style_coherence_audit` 找出所有 P0/P1 离群格、参考图画风分裂预警与负向词被截断的分格；
2. 调用 `style_lock_get` 查看系统推荐的最佳平涂主画风锚点，并用 `style_lock_update` 锁定锚点与全部 4 项安全护盾；
3. 对排查出的离群格按严重程度逐格重绘或局部修复（修复后立即 `panel_visual_qa` 复审）；
4. 对同场页间色温轻度跳变的页面执行可撤销护线调色 `style_harmonize_pages`（确认不灰化黑线），最后重出完整 PDF 并汇报修复前后的全本一致性得分变化。
```

### 场景 7：换版式 / 换字体 / 加漫画视觉张力（拟声词 + 速度线 + 贴纸）

```text
请帮我润色项目 `my_comic_ch1` 的第 6 页高潮页：
1. 把全书对话字体统一切换为「寒蝉半圆体」，拟声词切换为「得意黑」（`project_set_lettering_font`）；
2. 调用 `sfx_preset_list` 查看可用特效，给高潮拳击格 `p6_3` 加上 `speed_lines` 速度线特效（`panel_set_fx`）并插入醒目的爆破拟声词「轰——！！」；
3. 给吐槽格 `p6_1` 加上一枚 `sweat_drop` 矢量情绪汗滴贴纸（`page_add_sticker`）；
4. 运行 `page_smart_bubbles` 自动避脸防切边排字，然后 `page_snapshot` 给我看最终效果。
```

### 场景 8：一键多语全球出海（中 → 英 / 日 / 韩）

```text
请把项目 `my_comic_ch1` 无损制作一套英文出海版（保留原始中文音轨不被破坏）：
1. 调用 `project_localize_pages` 将全本气泡翻译为 `en`，自动切换为横排并防重叠重流；
2. 逐页检查长句气泡是否有截断，对个别台词用 `project_update_translation` 润色得更地道自然；
3. 导出英文版 PDF、手机条漫，以及英文配音版动态漫画 MP4（配置英语神经声优）；
4. 完成后可随时用 `project_set_language` 一键切回中文版 `zh`。
```

### 场景 9：零显存真 2.5D 动态漫画（16:9 影院 + 9:16 抖音/Shorts）+ 配音/BGM/音效

```text
请把完结项目 `my_comic_ch1` 制作成带 AI 配音、BGM 与漫画音效的真 2.5D 动态漫画（全程 0 GPU 显存）：
1. 调用 `animatic_auto_populate_living_panels` 为全本智能挑选 15%-22% 高潮主格，其中最炸裂的大特写格用 `animatic_set_living_panel` 设为「破格而出（`frame_break_pop`）」，并调用 `animatic_panel_layers` 预分解 2.5D BG/FG/GLOW 层；
2. 调用 `animatic_voice_cast` 检查各角色声优，按年龄与性格通过 `animatic_set_voice_cast` 精细配角；
3. 调用 `bgm_list_presets` 和 `sfx_list_presets` 选择最契合基调的内置商用 BGM（如 `暮光钢琴` 或 `燃魂决战`）与节拍音效；
4. 调用 `project_export_animatic_mp4` 导出 16:9 影院版与 9:16 竖屏短视频版 MP4 + `.srt`；
5. 再调用 `page_export_animatic_html` 生成单文件零外链离线互动动态漫书，以及 `project_export_collector_bundle` 一键打包典藏合集 `.zip`。
```

### 场景 10：下载并管理本地 ComfyUI 画风 LoRA

```text
我本地 ComfyUI 跑的是 `moss_image` 架构，想做日系电影感全彩漫。请调用 `lora_recommend` 推荐适配的已验证 LoRA 并标注当前已安装状态；等我确认清单后，再调用 `lora_download` 将选中的 LoRA 自动下载到我的 ComfyUI `models/loras` 目录并配置推荐权重。
```

---

## 四、110 工具命令总线分类速查表

所有工具均可通过 **MCP**、`mangaflow_studio_core.ctl <tool_name>` 或 `POST /api/workbench/tools/invoke` 调用：

| 分类 | 核心工具名 | 用途说明 |
|---|---|---|
| **HIL 确认协议 & 题材推荐** | `workflow_guide`、`workflow_gate_status`、`workflow_gate_confirm` | 获取 6 大确认闸口指南、题材→模型/LoRA/画风推荐矩阵与中文 Agent 交互模板；读写与同步项目级闸口确认状态（支持阶段暂停/确认续跑） |
| **画风模板库（12 内置 + 自定义）** | `style_template_list`、`style_template_get`、`style_template_create`、`style_template_update`、`style_template_delete`、`style_template_clone`、`style_template_save_from_project`、`style_template_apply` | 管理 6 大分类 12 套主流画风模板与用户自定义画风，支持克隆、从现有项目提取模板、一键应用到项目并自动注入 3 轨提示词与 LoRA 配方（含可选扩展模型下载清单） |
| **项目管理 & 人设库** | `project_list`、`project_open`、`project_create`、`project_get_config`、`project_update_config`、`pro_preset_list`、`project_apply_pro_preset`、`character_template_list`、`character_template_save`、`character_template_apply` | 项目生命周期管理、商业风格预设一键套用、跨项目全局角色模板库（含三视图与参数绑定） |
| **一键工作流 & 任务控制** | `novel_to_manga`、`comic_to_manga`、`project_continue_pages`、`page_regenerate`、`list_redraw_modes`、`comic_source_inspect`、`project_source_page_info`、`job_status`、`job_cancel` | 一键小说转漫、原作漫画重绘、跨话增量续画、章节页码切片预览、任务进度跟踪与取消 |
| **7 步可拆解管线** | `pipeline_status`、`step_bible_extract`、`step_ref_generate`、`step_adaptation_outline`、`step_storyboard_plan`、`step_storyboard_update`、`step_prompts_compile`、`step_postprocess`、`step_qa_validate`、`project_audit_continuity`、`characters_drift_lint` | 逐步精细掌控圣经提炼、参考图、商业节拍、多边形分镜、双语提示词编译、后处理与连贯性审计 |
| **单格生图 & 精细修图** | `panel_get_params`、`panel_update_params`、`panel_regenerate`、`panel_inpaint`、`panel_rollback`、`panel_bg_dedetail`、`panel_compare_versions`、`director_chips_catalog`、`panel_apply_director_chips` | 完整参数读写、单格重绘、蒙版局部精修、BiRefNet 护人背景减细、版本 A/B 对比与秒级回滚、20 枚导演镜头芯片 |
| **Style Lock v2 & 4 维质检** | `style_lock_get`、`style_lock_update`、`style_coherence_audit`、`style_harmonize_pages`、`panel_visual_qa`、`page_visual_qa`、`project_visual_qa`、`panel_auto_repair`、`page_auto_repair` | 主画风视觉锚点锁、0 显存全本画风体检、可撤销护线调色、4 维 AI 视觉质检（面/身/衣/景）与闭环自愈 |
| **画布版式 & 写植特效** | `canvas_get_state`、`bubble_add`、`bubble_update`、`bubble_move`、`bubble_delete`、`page_reletter`、`page_smart_bubbles`、`project_set_lettering_font`、`sfx_preset_list`、`panel_set_fx`、`page_add_sticker`、`page_delete_sticker`、`page_apply_layout_template`、`page_swap_panels`、`page_update_style` | 结构化场景图读写、气泡增删改移、离线避脸智能排字、批量切换商用字体、速度线/集中线/情绪贴纸、无损切换模板与交换分格 |
| **4 语全球出海** | `project_localization_status`、`project_localize_pages`、`project_set_language`、`project_update_translation` | 中/英/日/韩 4 语无损翻译音轨、自动横竖排切换与气泡重流、单句内联润色 |
| **真 2.5D 动态漫画 & 音频** | `project_animatic_timeline`、`animatic_list_living_panels`、`animatic_set_living_panel`、`animatic_auto_populate_living_panels`、`animatic_panel_layers`、`animatic_voice_cast`、`animatic_set_voice_cast`、`bgm_list_presets`、`sfx_list_presets`、`project_export_animatic_mp4`、`page_export_animatic_html`、`animatic_beat_gflow_video`、`animatic_list_clips`、`gflow_status` | 零显存 2.5D 分层、稀疏主格动效分配、多角色神经配音、6 BGM + 8 SFX、16:9/9:16 MP4+SRT、离线 HTML5 漫书、受控单格云端视频升级 |
| **商业发行 & 遥测观察** | `page_compose`、`page_export_pdf`、`page_export_webtoon`、`page_export_cbz`、`project_export_share_poster`、`project_export_collector_bundle`、`page_snapshot`、`panel_snapshot`、`project_studio_telemetry`、`page_ambient_palette`、`page_audio_waveform` | 印刷级 PDF、手机长条漫、CBZ、1200×1600 宣发海报、全格式典藏包 ZIP、页面/单格高清截图与 2100 遥测 |
| **系统诊断、LoRA & 显存守卫** | `studio_doctor`、`catalog_models`、`lora_recommend`、`lora_download`、`vram_status`、`vram_release`、`vram_set_policy` | 全环境诊断、实时模型/LoRA 探测与一键下载、GPU 显存遥测与空闲自动释放策略 |

