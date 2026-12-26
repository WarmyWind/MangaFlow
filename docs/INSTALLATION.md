# 安装与后端配置完全指南

> **[← 返回主 README](../README.md)** · **[首选：AI Agent 调用指南](AGENT_GUIDE.md)** · **[工作台使用指南](WORKBENCH_GUIDE.md)**

本指南涵盖源码开发环境搭建、三大类生图后端配置（本地 ComfyUI `MOSS-Image`/`Anima`、Google Vertex AI 零 API Key OAuth / 云端 API、零费用离线队列），以及 Windows 独立桌面安装包（`.exe` / `.msi` / 绿色便携版）的一键构建。

---

## 一、环境与硬件建议

| 组件 | 最低要求 | 推荐配置 |
|---|---|---|
| **操作系统** | Windows 10/11、macOS、Linux（核心引擎与 Web 端全平台） | Windows 11 x64（支持完整 Tauri 2 原生桌面壳体与 DWM 标题栏） |
| **Python** | Python 3.10+（核心）/ 3.11+（工作台） | Python 3.11 / 3.12 + **[`uv`](https://docs.astral.sh/uv/)** |
| **Node.js** | 仅启动前端工作台时需要 Node.js 18+ | Node.js 20 LTS+ |
| **本地生图 GPU（可选）** | 若走云端 API 或离线队列，**无需独立显卡** | NVIDIA 12GB–24GB VRAM（RTX 3090 / 4090 24GB 可满血运行 MOSS-Image INT8 与 Anima） |
| **音视频工具（可选）** | 导出动态漫画 MP4 需要 `ffmpeg`（PATH 可见或使用打包版内置静态 `ffmpeg`） | FFmpeg 7.x |

---

## 二、源码快速安装

### 1. 安装 `uv`（若尚未安装）

```powershell
# Windows PowerShell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. 克隆项目并同步双工程 Python 环境

```bash
git clone https://github.com/WarmyWind/MangaFlow.git
cd MangaFlow

# 安装核心自动化引擎（mangaflow）
uv sync --project mangaflow

# 安装工作台后端 + 99 工具 MCP/CLI 总线（MangaFlowStudio）
uv sync --project MangaFlowStudio
```

> 说明：`MangaFlowStudio` 内部已自动通过相对路径注册同级 `../mangaflow`，无需手动修改 `PYTHONPATH` 或交叉安装。

### 3. 构建可视化工作台前端（如仅用 Agent/CLI 可跳过）

```bash
cd MangaFlowStudio/frontend
npm install
npm run build
cd ../..
```

### 4. 验证安装

```bash
# 验证核心 CLI
uv run --project mangaflow mangaflow styles

# 验证 99 工具命令总线与 Studio 环境体检
uv run --project MangaFlowStudio python -m mangaflow_studio_core.ctl list-tools --format table
uv run --project MangaFlowStudio python -m mangaflow_studio_core.ctl studio_doctor
```

---

## 三、生图与多模态后端配置（按需任选）

MangaFlow 支持 **随时无痛切换生图后端**，你可以用本地 ComfyUI 免费跑全本，也可以用云端多模态模型（Google Nano Banana / OpenAI 兼容网关）或宿主 Agent 内置生图器。

### 方案 1：本地 ComfyUI — `MOSS-Image` 主力全能引擎（强烈推荐 · 24GB 显存）

配置文件：[`mangaflow/config.comfyui_moss.yaml`](../mangaflow/config.comfyui_moss.yaml)

**特点**：超长中英自然语言精准理解、原生 JSON/BBox 多主体空间控制、**CharRef v2 零样本强锁角色一致性 + KV-Cache 2× 加速**、深度结构锁重绘（`comic2manga` 自动去原图气泡）、原生支持 **Style Lock v2** 4 图分辨率隐式控权。

**准备清单**：
1. **ComfyUI 版本**：升级至 `>= 0.49.0`（原生内置 `CLIPLoader(type=moss_image)`、`EmptyFlux2LatentImage`、`TextEncodeMOSSImageEdit`；旧版 0.42–0.48 可安装 [ComfyUI-MOSS-Image-Ostris-Edit](https://github.com/ostris/ComfyUI-MOSS-Image-Ostris-Edit) 自动回落）。
2. **核心权重放入 `<ComfyUI_DIR>/models/`**：
   - `diffusion_models/moss_image_sft_int8_convrot.safetensors`（24GB 显存推荐 INT8 ConvRot，约占 12–16 GB VRAM；大显存可选 `bf16`）
   - `text_encoders/qwen3.5_9b_int8_convrot.safetensors`
   - `vae/flux2-vae.safetensors`
3. **强烈推荐挂载的 LoRA 放入 `<ComfyUI_DIR>/models/loras/`**（也可在工作台「LoRA 商店」或由 Agent 调用 `lora_recommend` / `lora_download` 一键下载）：
   - `moss_image_charref_v2.safetensors`（跨格角色强一致性）
   - `moss_image_color_depth_control.safetensors`（漫画重绘深度结构锁定）
   - `moss_image_edit_lora_rank_64_bf16.safetensors`（局部精修 / Inpaint）
   - 可选动漫画风 LoRA（如 `MOSS-Image-Anime-LoRA`、`MOSS-Manga-Alpha-LoRA`）
4. **前景扣像模型**（用于避脸排字、背景减细、零显存 2.5D 分层）：`birefnet.safetensors`。
5. 启动 ComfyUI（默认端口 `8088`；如端口不同可修改 YAML 中 `base_url` 或传入 `--comfyui http://127.0.0.1:8188`），运行自检：

```bash
uv run --project mangaflow mangaflow doctor -c mangaflow/config.comfyui_moss.yaml
```

---

### 方案 2：本地 ComfyUI — `Anima` 高速精细日漫引擎（12GB–24GB 显存）

配置文件：[`mangaflow/config.comfyui_anima.yaml`](../mangaflow/config.comfyui_anima.yaml)

**特点**：日漫墨线与 7.5 头身比例极佳、原生支持 **Anima-LLLite 线稿锁构图**、**多角色 5D 区域隔离条件（杜绝双人特征串染）**、**自动在线快训角色微 LoRA**（同项目/续章按内容哈希 0 秒缓存复用）以及 Turbo 10 步极速草稿。

**核心权重放入 `<ComfyUI_DIR>/models/`**：
- `diffusion_models/`：`oneObsessionBranch_matureAnimaV1.safetensors`（主力 28 步）或 `anima_turboV11.safetensors`（极速 10 步）
- `text_encoders/`：`qwen_3_06b_base.safetensors`
- `vae/`：`qwen_image_vae.safetensors`
- 可选 LLLite 重绘模型：`anima-lllite-any-test-like-v2.safetensors`

自检：
```bash
uv run --project mangaflow mangaflow doctor -c mangaflow/config.comfyui_anima.yaml
```

---

### 方案 3：Google Nano Banana（Vertex AI 零 API Key OAuth / Gemini API）

#### A. Vertex AI 零 API Key OAuth（直接使用本机 `gcloud` 凭据）
1. 安装并登录 Google Cloud CLI（只需一次）：
   ```bash
   gcloud auth login
   gcloud auth application-default login
   gcloud config set project <你的-GCP-Project-ID>
   ```
2. 复制 `mangaflow/config.google_oauth.yaml` 为 `mangaflow/config.local.yaml`，将 `vertex_project` 改为你的 GCP Project ID（或留空自动读取 `gcloud config project`）。
3. 诊断连通性：
   ```bash
   uv run --project mangaflow mangaflow doctor -c mangaflow/config.local.yaml
   ```

#### B. Gemini API / OpenAI 兼容网关（API Key）
1. 复制 [`mangaflow/config.example.yaml`](../mangaflow/config.example.yaml) 为 `mangaflow/config.local.yaml`（已被 `.gitignore` 忽略，防止密钥泄漏）。
2. 设置环境变量 `GEMINI_API_KEY` 或 `OPENAI_API_KEY`（或在工作台右上角设置面板中配置外部生图 API）。

---

### 方案 4：零配置离线协同模式（无 GPU、无云端 API Key）

完全不需要安装 ComfyUI，也不需要任何云端生图 API Key！只需配合 `mangaflow --plan-only` + `export-queue` + 宿主 Agent 内置生图器 + `sync-renders` 即可跑通完整闭环，详见 [`docs/AGENT_GUIDE.md#方式-c零-api-key-离线协同队列`](AGENT_GUIDE.md#方式-c零-api-key-离线协同队列)。

---

## 四、构建独立 Windows 桌面安装包（免 Python / 免 Node）

`MangaFlowStudio` 支持一键构建面向终端用户的商业级独立 Windows 发行包（**NSIS `.exe` 安装向导 + WiX `.msi` 企业包 + 绿色便携版 + `SHA256SUMS.txt`**），终端用户电脑**无需安装 Python、Node.js 或任何运行库**。

### 构建前置

- 已完成上方 `uv sync --project MangaFlowStudio` 与前端构建
- 安装 **Rust 工具链**（`rustup`）与 **Tauri CLI v2**
- 支持 **零 Visual Studio 构建**：脚本自动检测 MSVC，无 MSVC 时自动无缝回落至 Rust GNU + `rust-lld` + Windows SDK 零 MinGW DLL 管线

### 一键构建与三闸门验收

```powershell
cd MangaFlowStudio

# 1) 全量构建前端 + PyInstaller 独立后端 Sidecar + Tauri 2 壳体 + NSIS/MSI/便携版
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\build_desktop_installer.ps1

# （可选）仅快速重新打包后端 Sidecar
.\scripts\build_desktop_installer.ps1 -SkipIcons -SkipFrontend -SidecarOnly

# 2) 运行三闸门商业发布审计（PE 导入表零脏依赖检查 + SHA-256 校验 + 裸机零 Python 99 工具冒烟测试）
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\verify_v2_release.ps1
```

产出位于 `MangaFlowStudio/dist_release/` 目录。

---

## 五、常见问题排查

| 症状 | 排查与解决方法 |
|---|---|
| `studio_doctor` 提示 ComfyUI 离线 | 确认 ComfyUI 已启动且端口与配置一致（默认 `http://127.0.0.1:8088`；如你使用默认 `8188`，在 YAML 或 `--comfyui http://127.0.0.1:8188` 中指定即可）。 |
| MOSS-Image 报错缺节点 | 升级 ComfyUI 至 `>= 0.49.0`，或在 ComfyUI 中安装 `ComfyUI-MOSS-Image-Ostris-Edit`；也可在配置中将 `moss_edit_node_mode: auto` 保持默认。 |
| 显存紧张（12GB–16GB 显卡） | 在配置中将 `clip_device: cpu`、`vae_tiled: true`；在工作台顶部显存胶囊中开启「任务完成后自动释放显存（60s）」或随时点击「一键释放显存」。 |
| 动态漫画 MP4 导出提示找不到 `ffmpeg` | 安装 FFmpeg 并将其 `bin` 目录加入系统 `PATH`（Windows 可运行 `winget install Gyan.FFmpeg`），或使用打包版独立桌面端（内置静态 `ffmpeg`）。 |
| 中文气泡缺字或方块 | `MangaFlowStudio/assets/fonts/` 已内置 3 套完整商用 SIL OFL 中文字体（寒蝉半圆体/霞鹜文楷/得意黑），请确保未删除 `assets/` 目录。 |

