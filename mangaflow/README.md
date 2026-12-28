# MangaFlow — 通用职业级全自动漫画生成与重绘工作流

> **[← 返回项目总览 README](../README.md)** · **[首选：AI Agent 调用指南](../docs/AGENT_GUIDE.md)** · **[安装与后端配置](../docs/INSTALLATION.md)** · **[MangaFlowStudio 工作台](../MangaFlowStudio/README.md)**

`MangaFlow` 是面向商业漫画出版标准的通用自动化引擎，将 **Nano Banana（Google Vertex AI OAuth / Gemini API 优先兼容）**、**本地 / RunPod ComfyUI（MOSS-Image / Anima / SDXL / Flux）**、**OpenAI-Compatible 云端 API / 订阅认证** 以及 **[manga-editor-desu](https://github.com/new-sankaku/manga-editor-desu) 浏览器漫画编辑器工具底座** 完整打通。

## 核心能力

1. **多后端生图与零 API Key Google OAuth 双轨认证（优先兼容 Nano Banana）**
   - **Google Nano Banana**：原生支持 `vertex_ai`（零 API Key，直接使用 `gcloud auth login` / `gcloud_adc` OAuth 订阅凭据调用 `gemini-3.1-flash-image` 等 Vertex AI 模型，并支持 `min_request_interval_seconds` 节流防 429）、`interactions`（`/v1beta/interactions`，最多 14 张参考图与分组关系，与 `manga-editor-desu` 完全对齐）、`generate_content`、`openai_compat`（中转/订阅网关）以及 `external_hook`（自定义本机 CLI / Agent 订阅脚本）。
   - **本地 / RunPod ComfyUI**：主力支持 **MOSS-Image**（自然语言与防分屏 JSON/BBox 多主体布局、CharRef v2 + KV-Cache、原生 `Moss-Image-Edit` / 深度重绘、中性灰黑白气泡擦除与独角特写防克隆护栏）、**Anima**（`LoraLoaderModelOnly` 保护 Qwen CLIP 与 LLLite 线稿锁构图）、SDXL、Flux；支持 T2I、I2I、ControlNet 线稿保持重绘与 `{{var:default}}` 声明式自定义工作流模板；内置 24G 单卡显存自动卸载/重载调度。
   - **多模态 LLM / VLM**：统一支持 `vertex_ai`（`gcloud_adc` 零 API Key OAuth，如 `gemini-3.1-pro-preview` + `gemini-3-flash-preview`）、`gemini`、OpenAI-Compatible（Xinference Qwen3.8 / Ollama / DeepSeek / Grok）以及 `cli_codex` / `cli_gemini` 订阅包装。

2. **双核心创作模式与零 API Key 离线协同队列**
   - **小说转漫画（`novel2manga`）**：小说/大纲 → 节奏分页规划 → 分层角色/场景视觉圣经（`head`/`upper`/`lower`/`signature_anchor`/`canonical_palette` 与 `state_variants`/`state_palettes` 年龄/状态/全彩主服色强锁定，彻底杜绝特写穿帮与跨格服色漂移）→ 支持 `--reuse-bible <prev_manifest.json>` 百话级长篇连载跨话继承老角色/老场景 ID 与参考图 → 自动生成多视图设定参考表（Face-Only 头部裁剪防跨世界武器服饰寄生污染，黑白模式下自动纸黑校准杜绝串色）→ **16 套**职业日漫多边形分格模板（全画格长宽比安全落于 `[0.42, 2.55]`、最大裁切损失 `<= 25%`、严守右→左与行距>列距）→ 单一物理镜头空间防画中画/防内部分屏守卫 → 像素 1:1 裁切对齐的 VLM 与全景群体防挡脸排字（`reletter`）→ VLM 五维编辑监修（单格级原子防退化回滚、自动同步恢复 `panel.texts`、失败 `i2i_refine` 自动升级为 `regenerate_t2i` 并注入 `negative_additions`）→ 出版级写植合页与右翻 R2L PDF 导出。
   - **漫画转漫画 / 跨画风重绘（`manga2manga`）**：支持 PDF/MOBI/CBZ/EPUB/图像目录输入，内置 `auto`、`colorize`、`monochrome_ink`、`artist_style`、`3d_to_2d`、`2d_to_3d`、`genre_shift`、`remaster` 八种重绘模式及 `preserve`/`repanel`/`recompose` 三种重排策略。
   - **零 API Key / 宿主 Agent 离线协同闭环**：通过 `--plan-only` / `mangaflow compile --export-queue` / `mangaflow export-queue` 导出依赖有序的 `render_queue.json`，交由宿主 Agent 内置生图器或本地渲染器落盘后，执行 `mangaflow sync-renders --compose` 自动归一化、入库历史并输出完整成页、PDF 与 Desu 工程包（全程零云端生图费用）。

3. **14 套内置职业风格预设与全自主定制**
   - 内置 **14 套**职业风格预设：
     1. `monochrome_seinen`（青年黑白网点日漫）
     2. `shonen_action_ink`（少年热血强反差日漫）
     3. `color_to_screentone`（彩绘转 `s10/s11` `(4,2)` 超级网点黑白日漫）
     4. `full_color_anime`（日系电影感全彩漫画）
     5. `webtoon_color`（全彩精绘条漫/国漫）
     6. `watercolor_shojo`（水彩淡彩少女漫画）
     7. `cyberpunk_duotone`（双色专印赛博青年漫）
     8. `guofeng_ink_wash`（古风水墨武侠漫画）
     9. `seinen_gritty_realistic`（硬派写实青年漫 / 密集排线）
     10. `retro_90s_anime`（90 年代复古赛璐璐漫改风）
     11. `franco_belgian_ligne_claire`（欧漫清晰线彩绘）
     12. `noir_graphic_novel`（硬汉黑白红新黑色电影美漫）
     13. `cinematic_3d_comic`（电影级 3D CG 漫画）
     14. `stylized_3d_anime`（次世代 3D 动漫渲染）
   - 任意参数支持命令行与 YAML 覆盖：`--color-mode`、`--accent-color`、`--art-style`、`--artist-tags`、`--style-ref`、`--anatomy-proportion`、`--reading-dir`、`--text-orient`、`--extra-positive`、`--extra-negative`。

4. **出版级写植排版、静态预检与版本管理**
   - **出版级可变字重排版**：优先加载 `NotoSerifSC-VF.ttf`（对话/旁白/封面衬线）与 `NotoSansSC-VF.ttf`（呼喊/机械系统音/拟声词）并自动配置 Variable Font Weight 轴；自动规范化中文标点（`……` 六点居中竖排、无缝连通竖排 `——`、全角 `？！，；：`、避头点禁则）；逐字紧排拟声词与收锋速度线延长笔划并严格裁剪于画格安全边界内；平滑外凸云朵思考泡与无缝贴边曲线/闪电尾尖；导出原生 `/ViewerPreferences << /Direction /R2L >>`、`/PageLayout /TwoPageRight` 与逐页书签的出版级 PDF。
   - **出图前与出图后硬性静态校验（`mangaflow validate`）**：检测画框越界、页底留白、RTL 读序、真实/预估裁切损失（>30% 警告 / >45% 报错）、黑白自然语言与 `state_variants` 串色词、黑白设定图 RGB 饱和度色偏、中文半角标点/单省略号/英文拟声词。
   - **单句局部修图（`edit`）、全景状态看板（`status`）与版本历史回滚（`history` / `rollback`）**：所有生成与修图自动归档 `v001/v002/...` 快照，支持全项目汇总查看与一键回滚。

5. **以 `manga-editor-desu` 为工具底座**
   - 自动导出高压缩 WEBP 瘦身版原生多页 `*_desu.zip` 工程包（10 页章节控制在 ~10–15 MB 以内，同步真实当前生图模型名），**真矢量 Fabric.js 5.3.0 `polygon` 气泡轮廓（超椭圆对白框、虚线低语框、外凸云朵思考泡 + 递减尾泡 `circle`、爆裂呼喊框、双线电子音框）与独立可编辑曲线/闪电尾尖 `polygon`**，在浏览器中打开即可自由微调。`compose` 完成后直接打印一键启动命令与 `?load_project=...` 本地直达链接。

## 本地 ComfyUI（MOSS-Image / Anima）一键生图配置

参考仓库内置的 [`config.comfyui_moss.yaml`](config.comfyui_moss.yaml)（主力推荐）、[`config.comfyui_anima.yaml`](config.comfyui_anima.yaml) 与 [`workflows/`](workflows/) API 模板（适配本机 `http://127.0.0.1:8088`）：

- **MOSS-Image 主力方案**（`workflows/moss_*.json`）：支持长自然语言提示词、无缝中台多主体 JSON/BBox 布局（自动在双人特写与超宽格回退统一自然场景杜绝格内分屏）、`CharRef v2` + `KV-Cache` 角色/主画风双锚定、以及原生 `Moss-Image-Edit` / 深度控制漫画重绘与中性灰旧气泡预擦除。
- **Anima 模型方案**（`workflows/anima_*.json`）：默认使用 `oneObsessionBranch_matureAnimaV1.safetensors`（28 steps / CFG 4.5 / `er_sde` / `simple`，成熟 7.5 头身漫画比例与精细墨线）；可在 YAML 中随时切换 `anima_turboV11.safetensors`（10 steps / CFG 1.5 / `euler`，~9s/格极速草稿）或 `anima_aesthetic_v11.safetensors`（`euler_ancestral` / `sgm_uniform`，强排线表现）。
- **智能 `manga2manga` 重绘路由（`redraw_strategy: auto`）**：`colorize` / `remaster` / `monochrome_ink` / `2d_to_3d` 自动走 `AnimaLLLiteApply_sdscripts`（`anima-lllite-any-test-like-v2.safetensors` + 空 Latent，彻底抹除原图旧气泡与汉化印章、杜绝黑白底色串灰）；`3d_to_2d` 与单格局部 `edit` 自动走无拼缝 `VAEEncode` I2I（消除 3D 气泡与塑料高光）。
- **跨格画风锁定与加速**：原生兼容 `Anima-Artist-Mixer`（`artist_mixer_chain`）、`ANIMA_BOOSTER`（`use_anima_booster` / `teacache_threshold`）、`LoraLoaderModelOnly` 与 `RealESRGAN_x4plus_anime_6B.pth`。

```powershell
# 1) 诊断本机 ComfyUI 8088 连通性、显存、Anima 模型与 LLLite 节点是否就绪
uv run --project mangaflow mangaflow doctor -c mangaflow/config.comfyui_anima.yaml

# 2) 将任意已规划（--plan-only）或已有 manifest.json 工程直接交由本地 ComfyUI Anima 渲染并合页
uv run --project mangaflow mangaflow resume -c mangaflow/config.comfyui_anima.yaml `
  --dir mangaflow_outputs/demo_ch1 --recompile --skip-refs --no-qa
```

## 零 API Key Google OAuth（Vertex AI）快速配置

参考仓库内置的 [`config.google_oauth.yaml`](config.google_oauth.yaml)：

```powershell
# 1) 本机完成 Google Cloud OAuth 登录（只需一次）
gcloud auth login
gcloud auth application-default login

# 2) 使用 Vertex AI OAuth 配置诊断连通性（-c 放子命令前后均可！）
uv run --project mangaflow mangaflow doctor -c mangaflow/config.google_oauth.yaml
```

## 常用 CLI 命令一览

所有子命令均支持 `-c/--config` 与 `--provider` 放在主命令前或子命令后；所有查询/诊断类命令默认输出对齐的人类可读表格，追加 `--json` 即可切换结构化 JSON：

```powershell
# 查看全部 14 套风格预设与 16 套多边形分格模板
uv run --project mangaflow mangaflow styles
uv run --project mangaflow mangaflow templates

# 后端连通性与认证诊断（任一活跃后端失败返回非零退出码并附排查建议）
uv run --project mangaflow mangaflow doctor -c mangaflow/config.google_oauth.yaml

# 0) 长篇小说智能分章查看（自动识别 UTF-8/GB18030/GBK、清洗下载站广告）
uv run --project mangaflow mangaflow chapters -i novel.txt --limit 20

# 1) 小说转漫画（支持 --chapter 单章 / --chapter-range 范围 / --max-chars / --reuse-bible 跨话继承 / --plan-only）
uv run --project mangaflow mangaflow novel2manga -c mangaflow/config.google_oauth.yaml `
  -i novel.txt --chapter 1 -o mangaflow_outputs/demo_ch1 --pages 4 --cover --cover-full-color --style shonen_action_ink

# 1b) 百话连载第 2 话：继承第 1 话角色/场景圣经 ID 与已有参考图（零重复生设定图！）
uv run --project mangaflow mangaflow novel2manga -c mangaflow/config.google_oauth.yaml `
  -i novel.txt --chapter 2 --reuse-bible mangaflow_outputs/demo_ch1/manifest.json `
  --plan-only -o mangaflow_outputs/demo_ch2 --pages 4 --style shonen_action_ink

# 1c) 零 API Key 离线协同工作流：离线编译提示词 -> 导出渲染队列 -> 同步外部落盘图像并合页
uv run --project mangaflow mangaflow compile      --dir mangaflow_outputs/demo_ch2 --export-queue
uv run --project mangaflow mangaflow export-queue --dir mangaflow_outputs/demo_ch2 --stage all
uv run --project mangaflow mangaflow sync-renders --dir mangaflow_outputs/demo_ch2 --compose

# 2) 漫画转漫画 / 跨画风重绘（支持 3d_to_2d / genre_shift / artist_style + --style-ref）
uv run --project mangaflow mangaflow manga2manga -c mangaflow/config.google_oauth.yaml `
  -i raw_pages/ -o mangaflow_outputs/demo_redraw --style full_color_anime --redraw-mode colorize --lang zh

# 3) 查看项目全景状态看板（页数/格数/历史版本/QA 均分/PDF 与 Desu 体积/健康度）
uv run --project mangaflow mangaflow status --dir mangaflow_outputs/demo_novel

# 4) 静态预检（裁切损失 / 串色 / 设定图色偏 / 标点卫生 / 读序）
uv run --project mangaflow mangaflow validate --dir mangaflow_outputs/demo_novel

# 5) 断点续跑 / VLM 防挡脸重新排字 / 重新合页导出 PDF 与 Desu
uv run --project mangaflow mangaflow resume   -c mangaflow/config.google_oauth.yaml --dir mangaflow_outputs/demo_novel
uv run --project mangaflow mangaflow reletter -c mangaflow/config.google_oauth.yaml --dir mangaflow_outputs/demo_novel
uv run --project mangaflow mangaflow compose  -c mangaflow/config.google_oauth.yaml --dir mangaflow_outputs/demo_novel

# 6) 单格局部修图、查看渲染历史（不传 --target 汇总全项目）与一键回滚
uv run --project mangaflow mangaflow edit     -c mangaflow/config.google_oauth.yaml --dir mangaflow_outputs/demo_novel -t p2_3 -m "fix right hand to five natural fingers"
uv run --project mangaflow mangaflow history  --dir mangaflow_outputs/demo_novel
uv run --project mangaflow mangaflow history  --dir mangaflow_outputs/demo_novel -t p2_3
uv run --project mangaflow mangaflow rollback --dir mangaflow_outputs/demo_novel -t p2_3 -v 1

# 7) 独立 s10/s11 网点转换工具
uv run --project mangaflow mangaflow screentone input.png output_toned.png --preset medium

# 8) 启动 manga-editor-desu 工具底座（自动发现 mangaflow_outputs 下的工程）
uv run --project mangaflow python manga-editor-desu/serve.py --port 8765
# 浏览器打开: http://127.0.0.1:8765/?load_project=demo_novel/export/demo_novel_desu.zip
```
