<div align="center">

# MangaFlow & MangaFlowStudio v2.0

**从小说文本或原作草稿，到商业出版级全彩漫画与零显存真 2.5D 动态漫画的一体化 AI 创作引擎与空间级工作台**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![React 19 + Tauri 2](https://img.shields.io/badge/Studio-React%2019%20%2B%20Tauri%202-24C8DB?logo=tauri&logoColor=white)](MangaFlowStudio/)
[![110-Tool Command Bus](https://img.shields.io/badge/Agent%20Bus-110%20Unified%20Tools-7C3AED)](#推荐方式一ai-agent-直接调用强烈首选)
[![MCP Ready](https://img.shields.io/badge/MCP-JSON--RPC%202.0%20Stdio-10B981)](docs/AGENT_GUIDE.md)
[![ComfyUI + Nano Banana](https://img.shields.io/badge/Backends-MOSS--Image%20%7C%20Anima%20%7C%20Nano%20Banana-F59E0B)](docs/INSTALLATION.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E.svg)](LICENSE)

[实拍成品画廊](#-实拍成品画廊showcase) · [核心特点](#-核心特点) · [安装方式](#-安装方式) · [首选：Agent 直接调用](#-推荐方式一ai-agent-直接调用强烈首选) · [次选：工作台内使用](#-推荐方式二在-mangaflowstudio-工作台内使用) · [完整文档](#-文档导航)

</div>

---

<p align="center">
  <img src="docs/showcase/studio_dark_canvas.jpg" alt="MangaFlowStudio 2100 Edition 深色空间曜石主界面" width="49%" />
  <img src="docs/showcase/studio_source_compare.jpg" alt="原作草稿与商业全彩重绘实时滑块对照" width="49%" />
</p>

## 项目简介

**MangaFlow** 是一套面向商业出版标准打造的 **AI 漫画全自动生成、跨画风重绘与动态漫画制作系统**，采用 **Headless-First（无头核心优先）双层架构**：

- **`mangaflow/`（核心自动化引擎 & CLI）**：沉淀全套商业漫改管线——小说智能分章、分层角色/场景视觉圣经、跨话连载继承（`--reuse-bible`）、多格式原作漫画解析（PDF/MOBI/CBZ/EPUB/图像目录）、混合分格与递归 XY-Cut 读序、14 套职业画风预设与 16 套多边形分格模板、双语/JSON-BBox 提示词编译、多后端生图驱动（**本地 ComfyUI MOSS-Image / Anima / SDXL / Flux** + **Google Nano Banana / Vertex AI OAuth** + **OpenAI 兼容 API** + **零 API Key 离线渲染队列**）、静态预检、避脸写植合页、R2L 印刷级 PDF 与原生 `manga-editor-desu` 矢量气泡工程导出。
- **`MangaFlowStudio/`（v2.0.0 "2100 Edition" 空间级工作台 & 110 工具统一命令总线）**：构建于核心引擎之上的现代原生桌面/浏览器工作台（React 19 + Fabric.js v6 + Tauri 2），将所有创作、**12 套主流商业画风模板库（内置 + 自定义 + 可选下载扩展 LoRA）**、**HIL 咨询式 6 闸口交互确认协议**、**Style Lock v2 画风总控**、**4 维闭环视觉质检自愈**、**4 语无损出海**、**零显存真 2.5D 动态漫画（MP4 + 神经配音 + BGM + 音效）**、**自动显存守卫**与**多格式商业出版**统一注册为 **110 个标准工具**——**GUI、WebSocket、MCP、OpenAI/Gemini Function Calling 与 CLI 五端 100% 同源**。

```mermaid
flowchart LR
    subgraph Entry["五端同源入口（首选 AI Agent 直调）"]
        A1["AI Agent（MCP 协议直连）<br/>Antigravity / Claude / Cursor / Codex"]
        A2["CLI 命令总线<br/>mangaflow & mangaflow-studio-ctl"]
        A3["MangaFlowStudio 2100<br/>Tauri 2 桌面端 / 浏览器工作台"]
    end

    subgraph Core["Headless-First 核心层（110 工具总线 + 12 画风模板 + HIL 闸口 + 实时画布同步）"]
        C1["剧本改编 & 原作解析<br/>novel2manga / manga2manga"]
        C2["Style Lock v2 一致性总控<br/>主画风锚点 · Cast-Subset 防串人 · BiRefNet 实体核"]
        C3["4 维视觉质检 & 自动自愈<br/>面部 / 肢体关节 / 服饰 / 场景光影"]
        C4["出版级写植 & 4 语出海<br/>中/英/日/韩 · 3 套商用字体 · 避脸排字"]
        C5["零显存真 2.5D 动态漫画引擎<br/>CPU 分层 · Edge TTS · 6 BGM · 8 SFX"]
    end

    subgraph Backends["多生图后端自由切换"]
        B1["本地 ComfyUI<br/>MOSS-Image / Anima / SDXL / Flux"]
        B2["云端多模态生图<br/>Nano Banana / Vertex OAuth / OpenAI Compat"]
        B3["零 API Key 离线队列<br/>render_queue.json ↔ 宿主 Agent 生图"]
    end

    subgraph Export["一键商业多格式发行"]
        E1["印刷级 R2L PDF / 手机长条漫 PNG / CBZ"]
        E2["16:9 & 9:16 动态漫画 MP4 + SRT + 离线 HTML5"]
        E3["1200×1600 宣发海报 / 典藏包 ZIP / Desu 工程"]
    end

    A1 & A2 & A3 --> Core
    Core <--> Backends
    Core --> Export
```

---

## 🎨 实拍成品画廊（Showcase）

以下全部为本工作流**实际生成**的商业级样张（未经过任何外部 PS 手工修图）。

### 1. 小说 → 25 页全彩商业连载漫画（《她的爱已经烧录进了电路板》）

> 基于纯文本小说全自动改编 25 页（102 分格），启用 **Style Lock v2 主画风锚点 + Cast-Subset 防串人门 + BiRefNet 前景实体核锁 + 4 维视觉质检自愈**。全书跨越 **50 年时间跨度**（男主从黑发青年步入白发老年，陪伴机器人爱尔莎的黄铜耳环、腕/肘机械关节、白裙与神态始终 100% 恒定），全本中文竖排商用字体避脸嵌字。

<table>
  <tr>
    <td align="center" width="25%">
      <img src="docs/showcase/novel_circuit_love_p01.jpg" alt="电路板之爱 第1页" /><br/>
      <sub><b>Page 01 · 开篇悬崖日落建立</b><br/>电影级广角 + 情绪泪眼特写 + 竖排写植</sub>
    </td>
    <td align="center" width="25%">
      <img src="docs/showcase/novel_circuit_love_p02.jpg" alt="电路板之爱 第2页" /><br/>
      <sub><b>Page 02 · 同场连贯与 5 格叙事</b><br/>角色服色、黄铜关节与落日光温零漂移</sub>
    </td>
    <td align="center" width="25%">
      <img src="docs/showcase/novel_circuit_love_p22.jpg" alt="电路板之爱 第22页" /><br/>
      <sub><b>Page 22 · 跨越 50 年时间跨度</b><br/>黑发→白发无缝衰老，逆光礼堂 0 透明穿透</sub>
    </td>
    <td align="center" width="25%">
      <img src="docs/showcase/novel_circuit_love_poster.jpg" alt="电路板之爱 宣发海报" /><br/>
      <sub><b>零显存自动宣发海报</b><br/>1200×1600 曜石暗金版，直发社媒</sub>
    </td>
  </tr>
</table>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/showcase/novel_weiwei_wuxia_p01.jpg" alt="微微一笑很倾城 校园切武侠跨世界分镜" /><br/>
      <sub><b>多世界自动切换（校园寝室 ↔ 古风武侠网游）</b><br/>斜切张力分镜 · 零 AI 烤字 · 竖排英文 <code>YaoYao</code> 原子不拆行</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/showcase/novel_menglong_shonen_ink.jpg" alt="猛龙过江 纯黑白热血少年漫" /><br/>
      <sub><b>纯黑白少年热血网点漫（<code>shonen_action_ink</code>）</b><br/>100% 零串色黑白硬锁 · 斜切爆发分格 · 竖排数字 <code>4000</code> 完整不折断</sub>
    </td>
  </tr>
</table>

### 2. 原作草稿 → 商业全彩重绘与跨次元重构（`manga2manga`）

> 直接读取 PDF / MOBI / CBZ / EPUB / 图像目录，自动混合分格 + 递归 XY-Cut 纠偏读序 + 全自动清除原字/汉化组水印，支持 **黑白草稿→商业全彩**、**黑白草稿→青年黑白网点精绘**、**2D→电影级 3D CG**、**3D 英文漫→2D 日漫并英译中竖排**。

<table>
  <tr>
    <td align="center" width="33%">
      <img src="docs/showcase/redraw_opm_p04_splash.jpg" alt="原作草稿全彩重绘 正义执行" /><br/>
      <sub><b>简笔草稿 → 全彩大跨页（正义执行）</b><br/>本地 ComfyUI MOSS-Image 驱动，线条与光影商业化跃升</sub>
    </td>
    <td align="center" width="33%">
      <img src="docs/showcase/redraw_opm_p12_onepunch.jpg" alt="高潮跨页 一拳必杀" /><br/>
      <sub><b>高潮跨页（一拳必杀！）</b><br/>爆破能量光效 + 粗笔划艺术拟声词 + 锯齿怒吼泡</sub>
    </td>
    <td align="center" width="33%">
      <img src="docs/showcase/redraw_opm_vaccine_color.jpg" alt="黑白精稿官方级全彩上色" /><br/>
      <sub><b>黑白精稿 → 官方级全彩上色（<code>bw_to_full_color</code>）</b><br/>原生 <code>Moss-Image-Edit</code> 像素级锁线稿，零构图偏移</sub>
    </td>
  </tr>
</table>

<table>
  <tr>
    <td align="center" width="33%">
      <img src="docs/showcase/redraw_sketch_to_seinen_ink.jpg" alt="草稿精绘青年黑白网点" /><br/>
      <sub><b>草稿精绘 + 分镜重构（<code>remaster + recompose</code>）</b><br/>纯黑白零色偏，XY-Cut 因果顺序自动校正</sub>
    </td>
    <td align="center" width="33%">
      <img src="docs/showcase/redraw_2d_to_3d_cg.jpg" alt="2D黑白漫转电影级3D CG" /><br/>
      <sub><b>2D 黑白漫画 → 电影级 3D CG 图像小说（<code>2d_to_3d + repanel</code>）</b><br/>全角色 3D 资产统一，离线避脸跨象限分散拟声词</sub>
    </td>
    <td align="center" width="33%">
      <img src="docs/showcase/redraw_3d_to_2d_manga.jpg" alt="3D英文单帧转2D黑白日漫" /><br/>
      <sub><b>3D 英文单帧 → 2D 青年黑白日漫 + 英译中竖排（<code>3d_to_2d + repanel</code>）</b><br/>100% 抹除原英文气泡与站内水印，自动重组 4 格右翻日漫</sub>
    </td>
  </tr>
</table>

### 3. MangaFlowStudio v2.0.0（"2100 Edition"）空间级工作台实机

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/showcase/studio_launchpad.jpg" alt="2100 全景双栏启动台与 3D 精装漫书" /><br/>
      <sub><b>2100 全景双栏启动台</b> · 3D 全息漫书封面 + 3 套精选短篇 10 秒体验</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/showcase/studio_wizard_presets.jpg" alt="一键商业漫画向导与 5 套定制画风预设" /><br/>
      <sub><b>一键商业漫画向导</b> · 5 套手绘封面商业预设 + 工作区素材智能发现</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="docs/showcase/studio_light_porcelain.jpg" alt="浅色瓷釉日光主题" /><br/>
      <sub><b>深色曜石 / 浅色瓷釉双主题</b> · 4 维 AI 视觉质检面板与导演节拍轨</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/showcase/studio_style_lock_v2.jpg" alt="Style Lock v2 全本画风体检" /><br/>
      <sub><b>Style Lock v2 画风总控</b> · 0 显存全本画风体检，离群格一键直达定位</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="docs/showcase/studio_reader_bookspine.jpg" alt="沉浸双页阅读器" /><br/>
      <sub><b>沉浸双页阅读器</b> · 实体书脊阴影 + 电影缩略图时间轴 + 原位动态分格</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/showcase/studio_export_bgm_orb.jpg" alt="商业导出与动态漫画控制台" /><br/>
      <sub><b>多格式商业出版中心</b> · 零显存动态漫画 MP4 + AI 配音 + 6 首商用 BGM</sub>
    </td>
  </tr>
</table>

---

## ✨ 核心特点

| 维度 | 核心能力亮点 |
|---|---|
| **🤖 Agent 原生 110 工具总线 & HIL 咨询确认协议** | `mangaflow_studio_core/commands.py` 单点注册 **110 个强类型 Pydantic 工具**，原生暴露为 **MCP Stdio Server**、**OpenAI/Gemini Function Calling Schema**、**CLI (`mangaflow-studio-ctl`)** 与 **HTTP/WebSocket API**。内置 **6 大 Human-in-the-Loop 确认闸口协议**（`mangaflow://workflow/guide` + `workflow_guide` / `workflow_gate_status` / `workflow_gate_confirm`）与 **画风模板库工具组**（`mangaflow://style-templates` + `style_template_*`），Agent 默认结合题材主动给出 **(A) 推荐模型/LoRA/画风与预期效果 + (B) 备选方案 + 填好示例** 供用户一步确认（除非用户明确声明「无需确认/全自动」），并支持桌面工作台阶段暂停/确认续跑同屏联动。 |
| **🎨 12 套商业画风模板库（内置 + 自定义）** | 覆盖 **日漫黑白 / 全彩条漫 / 国风·水彩 / 美漫·欧漫 / 科幻·暗黑 / 奇幻·萌系** 6 大分类共 **12 套主流画风模板**（少年热血网点、青年写实黑白、商业条漫、90年代赛璐珞、治愈电影水彩、新国风工笔水墨、美式超英重墨、欧漫清晰线 Ligne Claire、赛博霓虹、奇幻厚涂、少女梦幻、Q版四格），每套内置 3 轨提示词配方（MOSS 自然语言 / Anima Danbooru / 负向词）、推荐模型与 LoRA 绑定及 **可选下载扩展模型/LoRA 清单**；支持克隆、新建、**从当前项目一键保存为模板** 与 1 键套用到项目/向导。 |
| **📖 双核心全自动创作管线** | **`novel2manga`**：支持长篇 TXT/MD 自动识别编码与智能分章、商业节奏页数预算、分层角色/场景圣经、`--reuse-bible` 百话连载跨话继承老角色 ID 与参考图。<br/>**`manga2manga`**：纯 Python 解析 PDF/MOBI/CBZ/EPUB/图像目录，内置 8 种重绘模式（`remaster`/`colorize`/`monochrome_ink`/`3d_to_2d`/`2d_to_3d`/`artist_style`/`genre_shift`/`auto`）与 3 种布局策略（`preserve`/`repanel`/`recompose`），工作台内支持 4 大商业重绘快捷模式与实时滑块「对照原漫」。 |
| **🎛️ 多引擎后端 + 零成本协同** | 原生适配 **本地 ComfyUI `MOSS-Image`**（超长自然语言、原生 JSON/BBox 多主体布局、CharRef v2 + KV-Cache、深度结构锁定与自动去旧气泡）、**本地 ComfyUI `Anima`**（LLLite 线稿锁构图、区域隔离条件、自动在线快训角色微 LoRA）、**SDXL / Flux**、**Google Nano Banana（含 Vertex AI 零 API Key OAuth）**、**OpenAI 兼容 API**，以及**零 API Key 离线渲染队列**（`--plan-only` → `render_queue.json` → 宿主 Agent 生图 → `sync-renders`）。 |
| **🔒 Style Lock v2 & 自动质量门禁自愈** | 彻底攻克长篇漫画的画风分裂、格内分屏割裂、黑白串色、AI 烤字/伪气泡、原图构图跑偏、独角特写克隆与逆光半透明穿透：自动锁定 **512px 主画风视觉锚点（自动排除问题格/分屏格）** + **384px 同场景链式锚定** + **Cast-Subset 角色子集防串人安全门**；内置 **0 显存全本画风体检 + 双通道 `internal_panel_split` 格内分屏检测**、**可撤销 0 显存商业精修引擎（`commercial_polish.py`：胶片高光滚降 + 护线 CIELAB 调色 + 边缘门控 G 笔锐化，支持工作台一键精修/还原）**，以及默认开启的 **有界零回退自动质量门禁（自动锚定 → 0 显存润色 → 定向局部/整格自愈 + 战报持久化与 SSE 实时推送）**。 |
| **🎨 商业重绘源图净化管线** | 针对 PDF/MOBI/CBZ 切图内置无损预处理管线（`clean_redraw_source`）：**Step 0 自动裁切外缘白边扫描条**、**无框痕去原画格黑边**、**底色匹配的边角汉化印章无痕清除**、**中性灰黑白气泡擦除（消除棕色/灰雾晕染）**与**白底草稿手绘拟声词（粗笔/空心片假名）零残留清理**，并支持原生 `Moss-Image-Edit` 精绘与本地离线 `WD14Tagger` 可选语义标注。 |
| **🖋️ 出版级写植 & 4 语无损出海** | 内置 **3 套商用免版权 SIL OFL 中文字体**（`寒蝉半圆体` / `霞鹜文楷` / `得意黑`），支持真中文竖排 RTL 与横排、**后端 Pillow 与前端 Fabric.js v6 画布 1:1 WYSIWYG 原子竖排码保护（如 `PR3-7150`/`RX-78-2`/`v2.0`/`YaoYao`/`4000` 永不拆断）**、**多边形斜切画格安全避眼构图（`frame_art_for_polygon_panel`）**、**怒吼气泡外刺膨胀避脸算法**、避头点禁则、无缝双遍矢量气泡尾尖、6 种艺术拟声词与 4 种程序化分格特效，以及 **中 / 英 / 日 / 韩 4 语无损音轨一键翻译与气泡自动重流**。 |
| **🎬 零显存真 2.5D 动态漫画** | 遵循 Jump+ 级稀疏动效节奏（精选 15%–22% 高潮主格原地动起来，其余保持静态漫画质感）：**0 GPU 显存** BiRefNet CPU 分层 + 金字塔背景补全 + 4 层景深三明治（背景→后置特效→实体前景→柔光与清晰气泡），支持「破格而出（`frame_break_pop`）」「景深推镜」等 6 种防抖动效；集成 **多角色 Edge 神经配音（中/英/日/韩）**、**6 套内置免版权商用 BGM** 与 **8 种程序化漫画音效**，纯 CPU 导出 `16:9` / `9:16` MP4 + `.srt` + 单文件离线 HTML5 互动漫书。 |
| **🖥️ 2100 空间工作台 & 显存守卫** | React 19 + Fabric.js v6 + Tauri 2 原生 Windows 11 壳体（深色曜石/浅色瓷釉双主题、`Ctrl+K` 空间指令舱、`Tab` 禅意专注、实体书脊阅读器），内置实时 `nvidia-smi` 显存遥测、空闲自动卸载 ComfyUI 显存与关闭窗口强清显存；支持一键构建**免 Python / 免 Node.js 的独立 Windows `.exe` / `.msi` / 便携版**。 |

---

## 📦 安装方式

> 完整环境配置（含 ComfyUI MOSS-Image / Anima 模型下载清单、Vertex AI 零 Key OAuth、Tauri 独立安装包构建与排错）请参阅 **[`docs/INSTALLATION.md`](docs/INSTALLATION.md)**。

### 前置环境

- **Python 3.11+** 与 **[`uv`](https://docs.astral.sh/uv/)**（推荐，一键锁定依赖）
- **Node.js 20+**（仅启动 `MangaFlowStudio` 可视化前端或二次开发时需要；纯 CLI / Agent 无头调用可跳过）
- **生图后端（三选一，可随时切换）**：
  1. **本地 ComfyUI**（推荐 `RTX 3090 / 4090 24GB` 运行 `MOSS-Image` 或 `Anima`，0 云端费用）
  2. **云端生图 API**（Google Vertex AI 零 Key OAuth / Gemini API / OpenAI 兼容中转）
  3. **宿主 Agent 离线协同模式**（无需配置任何本地显卡或云端生图 API Key，使用 `--plan-only` 导出队列交由 Agent 内置生图器渲染）

### 1. 克隆仓库并安装依赖

```bash
git clone https://github.com/WarmyWind/MangaFlow.git
cd MangaFlow

# 1) 安装核心引擎 mangaflow 依赖
uv sync --project mangaflow

# 2) 安装工作台后端 & 110 工具 MCP/CLI 命令总线依赖
uv sync --project MangaFlowStudio

# 3) （如需使用可视化工作台界面）构建前端静态资源
cd MangaFlowStudio/frontend
npm install
npm run build
cd ../..
```

### 2. 配置生图后端（按需选择其一）

| 使用方案 | 配置模板 | 一行连通性自检 |
|---|---|---|
| **本地 ComfyUI · MOSS-Image（主力推荐）** | [`mangaflow/config.comfyui_moss.yaml`](mangaflow/config.comfyui_moss.yaml) | `uv run --project mangaflow mangaflow doctor -c mangaflow/config.comfyui_moss.yaml` |
| **本地 ComfyUI · Anima（高速/线稿强控）** | [`mangaflow/config.comfyui_anima.yaml`](mangaflow/config.comfyui_anima.yaml) | `uv run --project mangaflow mangaflow doctor -c mangaflow/config.comfyui_anima.yaml` |
| **Google Vertex AI 零 API Key OAuth** | [`mangaflow/config.google_oauth.yaml`](mangaflow/config.google_oauth.yaml) | `gcloud auth application-default login` 后执行 `mangaflow doctor -c mangaflow/config.google_oauth.yaml` |
| **Gemini API / OpenAI 兼容云端网关** | [`mangaflow/config.example.yaml`](mangaflow/config.example.yaml) | 复制为 `config.local.yaml`，填入环境变量 `GEMINI_API_KEY` 或 `OPENAI_API_KEY` |
| **工作台全环境一键体检** | 自动发现 ComfyUI / 字体 / 模板 / 显存 | `uv run --project MangaFlowStudio python -m mangaflow_studio_core.ctl studio_doctor` |

> **Windows 独立桌面安装包（免 Python / Node）**：如需将工作台打包为标准 `.exe`（NSIS）/ `.msi`（WiX）/ 绿色便携版分发，详见 [`docs/INSTALLATION.md#构建独立-windows-桌面安装包`](docs/INSTALLATION.md#构建独立-windows-桌面安装包)。

---

## 🥇 推荐方式一：AI Agent 直接调用（强烈首选）

### 为什么首选 AI Agent 直接调用？

相比传统点击按钮式的线性工作流，让 **AI Agent（如 Antigravity、Claude Code、Cursor、Codex 等）直接调用 MangaFlow 的 MCP 工具总线或 CLI** 拥有三大降维优势：

1. **导演级编剧与审片闭环**：Agent 可以亲自阅读原著小说、把握伏笔与情绪留白、自主规划跨页节奏，并在每页出图后直接调用 `page_snapshot` / `panel_visual_qa` / `style_coherence_audit` **用多模态视觉亲自看图质检**，发现崩坏立即定向 `panel_inpaint` 或 `panel_regenerate`（退化自动回滚）。
2. **全程人机同屏联动**：如果你同时打开 `MangaFlowStudio` 桌面工作台，Agent 通过 **MCP** 或 **`ctl`** 发出的每一条指令（换模板、调气泡、重绘分格、锁画风）都会通过本地 WebSocket **毫秒级实时刷新到你的桌面画布上**！
3. **零复制自动生效的咨询式 6 闸口协作**：通过 **三层自动护航**（① **MCP 运行时硬门禁**：未确认调用 `novel_to_manga` / `comic_to_manga` / `step_ref_generate` / `step_panels_render` 时自动礼貌拦截并生成带主推方案 A/B、模型与 LoRA 权重的确认卡；② **原生自动加载的工作区规则与 Skill**：内置 `GEMINI.md`、`CLAUDE.md`、`.cursor/rules/mangaflow-hil-workflow.mdc`、`.agents/skills/mangaflow-director/SKILL.md`；③ 纯网页聊天一键复制兜底），无需每次手动粘贴模板，Agent 即自发按 6 闸口与你协作拍板，也支持一句话「无需确认，全自动跑完」直出全本（详见 [`docs/AGENT_WORKFLOW_TEMPLATE.md`](docs/AGENT_WORKFLOW_TEMPLATE.md)）。

### 第一步：30 秒接入 MCP（推荐）

将以下配置添加到你的 AI Agent MCP 配置文件中（例如 Antigravity / Claude Desktop / Cursor / Windsurf 的 `mcp_config.json`，把 `/path/to/MangaFlow` 替换为本机实际路径，也可直接参考 [`MangaFlowStudio/mcp_config.example.json`](MangaFlowStudio/mcp_config.example.json)）：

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

> **无 MCP 环境？同样极简！** Agent 可直接通过终端调用：
> - **110 工具命令总线 CLI**：`uv run --project MangaFlowStudio python -m mangaflow_studio_core.ctl list-tools`
> - **核心引擎 CLI**：`uv run --project mangaflow mangaflow --help`

### 第二步：直接复制即可开跑的实战提示词（Prompt Cookbook）

> 更多进阶导演 System Prompt、**HIL 6 闸口咨询式交互模板**（[`docs/AGENT_WORKFLOW_TEMPLATE.md`](docs/AGENT_WORKFLOW_TEMPLATE.md)）、110 工具全表与 10+ 细分场景提示词，请参阅 **[`docs/AGENT_GUIDE.md`](docs/AGENT_GUIDE.md)**。

#### 提示词 1：小说 / 故事 → 全彩商业级连载漫画（推荐主力）

```text
请作为职业商业漫画总导演，调用 mangaflow-studio MCP 工具（或 mangaflow_studio_core.ctl）将小说文件 `my_novel.txt` 第 1 章改编为 8 页商业全彩漫画，项目 ID 设为 `my_comic_ch1`。

请严格按以下专业管线执行：
1. 先调用 `studio_doctor` 和 `catalog_models` 检查当前可用的本地 ComfyUI（优先 MOSS-Image）或外部生图引擎，以及已安装 LoRA；
2. 调用 `project_create` 创建项目并套用商业预设（`project_apply_pro_preset`），然后用 `step_bible_extract` 提炼角色与场景视觉圣经，并执行 `characters_drift_lint` 清除易漂移微细节；
3. 调用 `step_ref_generate` 生成全部核心角色三视图与主场景参考图；
4. 用 `step_adaptation_outline` 规划商业节拍与分页，再用 `step_storyboard_plan` 编排多边形分镜，确认每个跨格连贯性与中文竖排对白节奏；
5. 第 1 页生成后，挑出画风最稳的平涂分格通过 `style_lock_update` 锁定为 Style Lock v2 主画风视觉锚点（开启性别防漂移盾与 BiRefNet 前景实体核锁），再续画剩余页面；
6. 每页完成后调用 `page_visual_qa` 与 `page_snapshot` 亲自看图审查（面部/肢体/服饰/场景光影），对异常格用 `panel_auto_repair` 或 `panel_inpaint` 定向修复；
7. 全书完成后运行 `style_coherence_audit` 全本画风体检 + `page_smart_bubbles` 避脸重排，最后导出印刷级 PDF（`page_export_pdf`）、手机长条漫（`page_export_webtoon`）与 1200×1600 宣发海报（`project_export_share_poster`）；全部完成后如使用了本地 ComfyUI，调用 `vram_release` 释放显存。
```

#### 提示词 2：原作漫画 / 草稿 → 商业全彩重绘或跨画风重构

```text
请调用 mangaflow-studio 工具（或 mangaflow CLI）将漫画文件 `source_comic.pdf`（支持 PDF/MOBI/CBZ/EPUB/图片目录）的第 1-6 页进行商业级重绘，输出为项目 `my_redraw_ch1`：

要求：
1. 先用 `comic_source_inspect` 查看原漫总页数与章节切片预览，确认目标页码区间；
2. 选择重绘模式：
   - 简笔草稿 → 全彩商业漫画：`webcomic_to_anime_color`
   - 黑白日漫 → 官方全彩版：`bw_to_full_color`
   - 粗糙黑白 → 高清青年黑白网点：`bw_remaster_hd`
   - 3D 英文漫 → 2D 黑白日漫 + 英译中竖排：使用 `mangaflow manga2manga --redraw-mode 3d_to_2d --layout-mode repanel --reading-dir rtl --text-orient vertical --lang zh`
3. 务必开启原图旧气泡与水印预擦除，保留原作神韵与角色特征；
4. 每页完成后调用 `page_snapshot` 与原图对照检查，确认 0 原字/水印残留、人物解剖自然、中文对白避脸且不挡关键动作，最后调用 `page_compose` 与 `page_export_pdf` 输出完整成稿。
```

#### 提示词 3：零 API Key / 宿主 Agent 内置生图器离线协同闭环（$0 云端费用）

```text
我当前没有本地 GPU，也不想消耗云端生图 API 费用。请使用 MangaFlow 的「零 API Key 离线渲染队列模式」把 `story.txt` 制作成 4 页青年黑白网点日漫 `mangaflow_outputs/story_bw`：

1. 使用 `uv run --project mangaflow mangaflow novel2manga -i story.txt -o mangaflow_outputs/story_bw --pages 4 --style monochrome_seinen --plan-only`（或手工编排 manifest.json）完成分镜规划，并执行 `mangaflow validate --dir mangaflow_outputs/story_bw` 通过静态预检；
2. 执行 `mangaflow export-queue --dir mangaflow_outputs/story_bw --stage all` 导出依赖有序的 `render_queue.json`（Wave 1 角色/场景参考表 → Wave 2 状态变体 → Wave 3 正片分格）；
3. 严格按 Wave 顺序，使用你内置的生图工具逐张渲染并落盘至队列指定的目标路径（黑白模式确保纯黑白网点零彩偏）；
4. 全部落盘后依次执行：
   - `mangaflow sync-renders --dir mangaflow_outputs/story_bw`（自动入库历史版本 + 裁切头部参考）
   - `mangaflow reletter --dir mangaflow_outputs/story_bw --offline`（零成本避脸智能排字）
   - `mangaflow compose --dir mangaflow_outputs/story_bw`（输出高清成页 PNG、R2L 印刷级 PDF 与矢量气泡 Desu 工程包）
5. 查看最终成页图像，确认排版无遮挡后向我展示成品！
```

#### 提示词 4：全本画风一致性体检 + 精准单格自愈

```text
请对已有漫画项目 `my_comic_ch1` 执行一次完整的商业级终审与精修：
1. 调用 `style_coherence_audit` 扫描全本所有分格与人设参考图，列出一致性得分、离群格排名、画风漂移原因与负向词缺失项；
2. 调用 `project_visual_qa` 检查全书 4 维视觉质量（面部/肢体关节/服饰/同场光影）；
3. 针对所有 P0 级离群或缺陷格，锁定正确的 Style Lock v2 主画风锚点后逐格执行 `panel_auto_repair` 或 `panel_inpaint` 修复，每次修复后用 `panel_compare_versions` 与 `panel_snapshot` 复核（若不如旧版则 `panel_rollback` 回滚）；
4. 对同场景色温略有跳变的页面执行可撤销护线调色 `style_harmonize_pages`，最后重新合页并导出更新后的 PDF。
```

#### 提示词 5：一键 4 语出海 + 零显存真 2.5D 动态漫画（MP4 + AI 配音 + BGM + 音效）

```text
请将已完结的漫画项目 `my_comic_ch1` 升级为「全球多语版 + 真 2.5D 动态漫画」并打包典藏发行：
1. 调用 `animatic_auto_populate_living_panels` 为全本智能挑选 15%-22% 的高潮主格（启用 0 显存 2.5D 分层与「破格而出 / 景深推镜」等防抖动效，非高潮格保持静态漫画节奏）；
2. 调用 `animatic_voice_cast` 检查角色 AI 声优分配，并用 `bgm_list_presets` / `sfx_list_presets` 挑选最贴合剧情的内置商用 BGM 与漫画音效；
3. 调用 `project_export_animatic_mp4` 分别导出 16:9 影院横屏版与 9:16 竖屏短视频版 MP4 + `.srt` 字幕（全程零显存 CPU 渲染），再调用 `page_export_animatic_html` 生成单文件离线动态漫画书；
4. 调用 `project_localize_pages` 无损翻译一套英文（`en`）或日文（`ja`）音轨并自动重流气泡，最后用 `project_export_collector_bundle` 一键打包全格式典藏合集 `.zip`。
```

---

## 🥈 推荐方式二：在 MangaFlowStudio 工作台内使用

如果你更喜欢直观的可视化交互，或在 Agent 生成初稿后想亲手做最后 5% 的艺术审美精修（拖拽气泡、微调字体、滑块对照原漫、试听 BGM 与实时预览动态格），可以直接打开 **MangaFlowStudio v2.0.0** 工作台。

> 完整界面导览与逐功能图文教程请参阅 **[`docs/WORKBENCH_GUIDE.md`](docs/WORKBENCH_GUIDE.md)**。

### 启动工作台

```powershell
# 方式 A（Windows 快捷启动：自动检测桌面壳或打开浏览器 http://127.0.0.1:8765）
.\MangaFlowStudio\launch_studio.bat

# 方式 B（跨平台通用：启动本地 Daemon 并在浏览器访问 http://127.0.0.1:8780）
uv run --project MangaFlowStudio python -m mangaflow_studio_core.daemon --port 8780

# 方式 C（Windows 原生桌面窗口模式）
uv run --project MangaFlowStudio python MangaFlowStudio/desktop/desktop_app.py
```

### 工作台内典型使用流程

1. **全景 2100 启动台**：直接点选「小说一键成漫」「原作草稿全彩重绘」或载入已有项目；支持一键切换 **新手模式**（5 步极简引导）与 **专业模式**（全量参数、7 步可拆管线与 MCP 指令总线）。
2. **画布精修与实时对比**：
   - 点击任意分格即可在右侧检查器调整镜头情绪芯片（20 枚导演芯片）、单句自然语言精修、涂抹局部重绘（Inpaint）、版本历史对比与一键回滚；
   - 重绘项目点击工具栏 **「对照原漫」** 即可开启光子滑块分屏或并排对比原图；
   - 自由拖拽气泡、切换 3 套内置商用中文字体、切换竖排/横排、添加艺术拟声词/情绪贴纸/速度线特效。
3. **Style Lock v2、商业精修与质量门禁战报**：在右侧「画风一致性总控」中锁定主画风锚点、运行 **0 显存全本画风体检** 并一键跳转离群格，支持一键 **商业精修 / 撤销精修**（可逆备份）与持久化 **自动质检自愈战报**（VQA / 画风锁前后对比、锚点与自动修复格清单）。
4. **动态分格与商业发布中心**：点击顶部 **「发布导出」**，试听 6 首内置商用 BGM 与 8 种漫画音效、微调角色声优，一键导出 **16:9 / 9:16 动态漫画 MP4 + SRT**、**印刷级 PDF**、**手机长条漫 PNG**、**CBZ**、**离线 HTML5 动态漫书**、**1200×1600 宣发海报** 或 **全格式典藏包 `.zip`**。

| 常用快捷键 | 功能 |
|---|---|
| `Ctrl + K` | 打开 2100 空间指令舱（全局搜索工具、页码缩略图瞬移） |
| `Tab` | 切换禅意沉浸专注模式（隐藏侧栏，专注画布） |
| `G` | 打开 25 页胶片式全书故事墙（Filmstrip Storyboard Wall） |
| `R` | 打开人设板与全局可复用角色模板库 |
| `?` | 查看全部快捷键指南 |

---

## 📁 项目结构

```text
MangaFlow/
├── mangaflow/                      # 核心自动化漫画生成与重绘 Python 引擎（CLI + 库）
│   ├── mangaflow/
│   │   ├── core/                   # 数据模型、14 套画风预设、小说/漫画多格式加载器、静态预检、版本历史
│   │   ├── director/               # 小说改编导演、漫画重绘引擎、16 套多边形模板、双语/JSON 提示词编译
│   │   ├── providers/              # ComfyUI (MOSS-Image/Anima/SDXL/Flux)、Nano Banana/Vertex OAuth、OpenAI Compat
│   │   ├── pipeline/               # 主流水线编排与零 API Key 离线渲染队列
│   │   ├── postprocess/            # 出版级写植合页、避脸排字、超级网点转换、Desu 矢量工程桥接
│   │   ├── qa/                     # 多模态 VLM 五维编辑监修与原子回滚
│   │   └── training/               # Anima 角色微 LoRA 自动在线快训
│   ├── workflows/                  # ComfyUI API 工作流 JSON 模板（MOSS-Image & Anima）
│   ├── references/                 # 视觉锚点库与工作流编写规范
│   ├── tests/                      # 核心引擎与漫画重绘自动化测试套件
│   └── config.*.yaml               # MOSS-Image / Anima / Vertex OAuth / 通用配置模板
│
├── MangaFlowStudio/                # v2.0.0 ("2100 Edition") 商业级空间工作台 & 110 工具总线
│   ├── mangaflow_studio_core/      # Headless-First Daemon、110 工具总线、12 画风模板库、HIL 咨询确认协议、MCP Server、CLI、Style Lock v2、
│   │                               # commercial_polish 0 显存精修、4 维视觉 QA（含 internal_panel_split）、
│   │                               # 自动质量门禁自愈、重绘源图净化、真 2.5D 动态漫画引擎、BGM/SFX、显存守卫
│   ├── frontend/                   # React 19 + TypeScript + Tailwind + Fabric.js v6（1:1 原子竖排 WYSIWYG）+ spatial2100
│   ├── assets/                     # 3 套商用 SIL OFL 中文字体 + 6 首内置商用 BGM + 8 种漫画音效
│   ├── src-tauri/                  # Tauri 2 原生 Windows 11 桌面壳体（DWM 标题栏、系统托盘、单实例守护）
│   ├── desktop/                    # PyInstaller 独立后端打包配置、2100 启动屏与零 Python 冒烟测试
│   ├── scripts/                    # 一键构建 NSIS .exe / WiX .msi / 便携版与三闸门发布审计脚本
│   └── tests/                      # 后端 E2E、R2–R6 商业质检/自愈/排版回归套件（266+ 用例）与 Playwright UI 冒烟测试
│
└── docs/                           # 详尽文档与实拍画廊
    ├── AGENT_GUIDE.md              # 首选：AI Agent 直接调用完全指南（MCP + CLI + 110 工具表 + 提示词库）
    ├── AGENT_WORKFLOW_TEMPLATE.md  # 可直接复制的 Agent 咨询式交互确认模板（6 大闸口 + 题材模型/LoRA推荐）
    ├── INSTALLATION.md             # 完整安装、ComfyUI/云端后端配置与桌面安装包构建指南
    ├── WORKBENCH_GUIDE.md          # 次选：MangaFlowStudio 可视化工作台使用指南
    └── showcase/                   # 实际生成的商业级漫画与工作台实机精选样张
```

---

## 📚 文档导航

- **[AI Agent 直接调用完全指南 & 提示词库 (`docs/AGENT_GUIDE.md`)](docs/AGENT_GUIDE.md)** — **推荐首选**：MCP 接入、CLI 零配置调用、零 API Key 离线协同、职业导演 System Prompt、110 工具全览与 10+ 实战提示词模板。
- **[AI Agent 咨询式交互确认协议模板 (`docs/AGENT_WORKFLOW_TEMPLATE.md`)](docs/AGENT_WORKFLOW_TEMPLATE.md)** — 直接复制到 Claude / Cursor / Codex / Antigravity 的 System Prompt 模板，内置 6 大确认闸口、题材 → 模型/LoRA/画风推荐矩阵与完整填表示例。
- **[全平台安装与后端配置指南 (`docs/INSTALLATION.md`)](docs/INSTALLATION.md)** — Python/Node 环境搭建、本地 ComfyUI（MOSS-Image & Anima）模型清单、Google Vertex AI 零 Key OAuth、Tauri 独立安装包构建与排错。
- **[MangaFlowStudio 工作台使用指南 (`docs/WORKBENCH_GUIDE.md`)](docs/WORKBENCH_GUIDE.md)** — 可视化画布、原漫对照、Style Lock v2 画风体检、4 语出海与零显存真 2.5D 动态漫画导出操作手册。
- **子模块技术参考**：[`mangaflow/README.md`](mangaflow/README.md) ｜ [`MangaFlowStudio/README.md`](MangaFlowStudio/README.md) ｜ [`mangaflow/references/ANCHOR_LIBRARY.md`](mangaflow/references/ANCHOR_LIBRARY.md)

---

## 🧪 运行自动化测试

```bash
# 1) 核心引擎 + 漫画重绘 + MOSS/Anima 单元测试（推荐将缓存写入临时目录保持仓库整洁）
uv run --project mangaflow --with pytest pytest -q mangaflow/tests -o cache_dir=/tmp/mf_pytest_cache

# 2) MangaFlowStudio 全量后端、R2–R6 商业质检/自愈/排版回归与 Playwright UI 冒烟测试
uv run --project MangaFlowStudio --with pytest pytest -q MangaFlowStudio/tests -o cache_dir=/tmp/mfs_pytest_cache
```

---

## 🤝 生态兼容与致谢

- **内置商用免版权字体（SIL Open Font License 1.1）**：[寒蝉半圆体 (`ChillRoundM`)](MangaFlowStudio/assets/fonts/)、[霞鹜文楷 (`LXGWWenKai`)](MangaFlowStudio/assets/fonts/)、[得意黑 (`SmileySans`)](MangaFlowStudio/assets/fonts/)。
- **外部编辑器兼容**：核心引擎的 `desu_bridge.py` 原生导出高压缩 WEBP + 真矢量 Fabric.js 气泡的 `*_desu.zip` 工程包，可直接导入开源浏览器漫画编辑器 [manga-editor-desu](https://github.com/new-sankaku/manga-editor-desu) 进行外部二次排版（可选，非运行必需）。
- **开源模型与生态**：感谢 ComfyUI、MOSS-Image、Anima、BiRefNet、Tauri、Fabric.js 等开源社区项目。

---

## 📄 开源协议

本项目源代码基于 **[MIT License](LICENSE)** 开源，可自由使用、修改与商业分发。

> 注：`MangaFlowStudio/assets/fonts/` 下内置的第三方商用免版权中文字体（寒蝉半圆体、霞鹜文楷、得意黑）沿用其原有的 **SIL Open Font License 1.1** 许可协议。

