# MangaFlowStudio v2.0.0 ("2100 Edition")

> **[← 返回项目总览 README](../README.md)** · **[首选：AI Agent 调用指南](../docs/AGENT_GUIDE.md)** · **[安装与后端配置](../docs/INSTALLATION.md)** · **[工作台图文指南](../docs/WORKBENCH_GUIDE.md)**

> **From Story or Sketch to Commercial Manga & Living Motion Manga, in One Spatial Workstation.**

**MangaFlowStudio v2.0.0** is a commercial-grade, **Headless-First Native Windows 11 Desktop Manga Creation Workstation** built for **Novel → Manga**, **Comic → Full-Color Commercial Redraw**, **Print-Grade CJK & 4-Language Typesetting**, **Closed-Loop 4-Domain Visual QA**, and **True 2.5D Zero-VRAM Dynamic Manga (`动态漫画`) + Neural Voiceover + Built-In BGM & Comic SFX** — backed by a **Unified 99-Tool Command Bus** with 100% parity across **GUI, WebSocket, MCP, OpenAI/Gemini Function Calling, and CLI**.

---

## Flagship Capabilities (v2.0.0)

| Pillar | Commercial Capabilities |
|---|---|
| **Project 2100 Spatial UI** | Adaptive artwork-sampled aurora halo (`--ambient-c1..c3`), 60fps `QuantumCanvasField`, cursor-tracked specular pointer glow, 3D `HolographicBookShowcase` & tilted gallery cards, `LiquidTabs` spring physics, `Ctrl+K` Spatial Command Deck, Zen Focus Mode (`Tab`), procedural WebAudio crystal haptics (`TactileSoundEngine`), and seamless **Spatial Obsidian (Dark) ↔ Porcelain Daylight (Light)** parity. |
| **Native Windows 11 Tauri 2 Shell** | **4.59 MB** LTO-stripped native executable (`src-tauri/`) with zero MinGW runtime deps, synced Windows 11 DWM Obsidian/Porcelain titlebar (`set_window_theme`), animated 2100 Quantum-Prism splash screen with 4-stage live telemetry, single-instance guard, and native System Tray (**Show / 1-Click Release GPU VRAM / Quit & Clean VRAM**). Ships as zero-dependency **NSIS `.exe`**, **WiX `.msi`**, and **Portable Win64**! |
| **Novel→Manga & Comic→Full-Color Redraw** | Local ComfyUI (MOSS-Image / Anima / SDXL / Flux + BiRefNet foreground-protected BG Pass 2) + External Cloud APIs. **4 Commercial Comic-Redraw Modes** (`webcomic_to_anime_color`, `bw_to_full_color`, `bw_remaster_hd`, `style_transfer_2d`), multi-chapter PDF/MOBI/CBZ page-range slicer with cached thumbnails, automated redraw source cleanup (`clean_redraw_source`: Step 0 white scan-margin trim, tone-matched corner-stamp removal, neutral B&W bubble suppression, and zero-halo rough-sketch katakana SFX cleanup), optional offline local `WD14Tagger` tagging, and live on-canvas **Split / Side-by-Side Source Compare (`📖 对照原漫`)**. |
| **Print-Grade CJK Lettering & 4-Lang Tracks** | **3 bundled SIL OFL commercial CJK fonts** (`寒蝉半圆体`, `霞鹜文楷`, `得意黑`), true vertical RTL (`竖排`) & horizontal text, **1:1 Fabric.js v6 ↔ Pillow WYSIWYG atomic vertical code parity** (`PR3-7150`/`RX-78-2`/`v2.0` rotated 90° CW without splits), **polygon-aware headroom framing** (`frame_art_for_polygon_panel` preventing slanted panel border eye-clips), **starburst outer-spike face avoidance**, vector `﹁/﹂/⋮`, Kinsoku rules, seamless 2-pass speech tails, 8-way compass placement, 6 SFX art styles, procedural speed/focus/screentone FX, and non-destructive **4-Language Localization (`zh` / `en` / `ja` / `ko`)**. |
| **Closed-Loop 4-Domain Visual QA, Style Lock v2 & Auto Quality Gate** | Automated inspection across **Face / Body & Arm Anatomy / Costume / Scene Continuity / Artifact Hygiene** plus dual-channel **`internal_panel_split`** P0 detection & anti-split MOSS layout/repair; **Style Lock v2** (automatic Page-1/Panel-1 512px Style Anchor pinning excluding split/defect panels, 0-VRAM Full-Book Coherence Audit, and atomic reversible **0-VRAM Commercial Polish** via `commercial_polish.py` & `POST /api/workbench/projects/{id}/polish`); **Bounded Zero-Regression Auto Quality Gate** (`auto_quality_gate=True`, persisted `workbench_meta.json["last_quality_gate"]` + live SSE banner); Anti-Micro-Drift Character Linter, 1-click targeted self-repair, A/B slider comparison, 25-page Filmstrip Storyboard Wall, and instant version rollback. |
| **True 2.5D Dynamic Manga (`动态漫画`)** | Sparse Jump+/Kuaikan pacing (`15%–22%` hero panels; `78%–85%` rock-steady still manga) with **0-VRAM BiRefNet CPU Matting** + Multi-Scale Pyramid Push-Pull background hole-fill + strict **4-Plane 2.5D Depth Sandwich** (`BG` → `Mid-VFX behind character` → `FG cutout` → `Glow + Crisp Bubbles`). Features **6 purposeful anti-jitter archetypes**: 2.5D `parallax_dolly`, **Frame-Break Pop-Out (`frame_break_pop` 破格而出)** projecting past panel borders with gutter cast shadow, localized `energy_pulse_mask`, `atmosphere_depth`, one-shot 140ms `kinetic_impact`, and guarded single-shot cloud `gflow_ai_living` (sub-pixel float affine rendering — ZERO `zoompan` jitter!). |
| **Zero-VRAM Dynamic Manga MP4 + Neural TTS + BGM & SFX** | Pure CPU multi-core H.264/AAC Dynamic Manga MP4 export (`16:9` widescreen & `9:16` vertical mobile) with bundled static `ffmpeg`, multi-character **Edge Neural TTS** (`zh`/`en`/`ja`/`ko`), **6 built-in commercial BGM tracks** (`暮光钢琴`, `雨夜微光`, `霓虹全息`, `燃魂决战`, `日常吐槽`, `时光八音盒`), **8 procedural comic SFX cues** (`explosion_boom`, `punch_impact`, `electric_crackle`, `whoosh_speed`, `mech_click`, `rain_patter`, `wind_cliff`, `dramatic_hit`) with auto-ducking & `-1.5 dB` limiter, burned dual-line subtitles + `.srt`, and standalone **Zero-External-URL Offline HTML5 Dynamic Manga Book**. |
| **Auto GPU VRAM Guard** | Live TopBar VRAM telemetry pill, 1-click `POST /api/workbench/vram/release` (`ComfyUI /free` unload), configurable post-job idle auto-release timer, and guaranteed **ComfyUI VRAM unload + process-tree cleanup** on desktop exit. |
| **1-Click 5-Format + Poster + Collector's Bundle** | Export **Living MP4 + SRT**, **Print PDF**, **Mobile Webtoon Long-Strip PNG**, **Universal CBZ (`ComicInfo.xml`)**, **Offline HTML5 Living Book**, **`1200×1600` 2100 Share Posters (Obsidian/Porcelain)**, or a unified **Collector's Edition `.zip` Master Bundle**. |

---

## Unified 99-Tool Command Bus (`GUI ↔ WebSocket ↔ MCP ↔ OpenAI/Gemini FC ↔ CLI`)

Every creative, QA, Style Lock v2, Polygon *Koma-wari*, localization, True 2.5D Dynamic Manga, Layer Matting, Comic SFX, BGM, VRAM, Share Poster, and export operation is registered once in `mangaflow_studio_core/commands.py` (`99` tools total) and automatically exposed across all five interfaces with live WebSocket canvas sync:

| Surface | Entrypoint / Endpoint | Notes |
|---|---|---|
| **Desktop / Browser GUI** | `http://127.0.0.1:<port>/` | Same-origin REST + bidirectional WebSocket (`/api/workbench/ws`) + SSE job streams |
| **MCP Stdio Server** | `mangaflow-daemon.exe --mcp` (standalone) or `python -m mangaflow_studio_core.mcp_server` | Plug directly into Claude Desktop, Cursor, or Antigravity (auto-discovers `~/.mangaflow/daemon.json`) |
| **OpenAI / Gemini Tool Schemas** | `GET /api/workbench/tools/schema?format=openai\|gemini\|mcp\|all` | Zero-drift JSON Schema generated from Pydantic v2 models |
| **Unified Command Invoke** | `POST /api/workbench/tools/invoke` | Bearer-authenticated IPC endpoint with live canvas `scene_patch` broadcast |
| **CLI (`ctl`)** | `mangaflow-daemon.exe --ctl <tool>` (standalone) or `python -m mangaflow_studio_core.ctl <tool>` | Auto-forwards to live Desktop Daemon when open, or runs headless |

---

## Zero-VRAM True 2.5D Dynamic Manga & Audio Export Guide

1. **Curate Sparse Hero Panels (`15%–22%`)**: Select a climax panel on the Canvas → Right Inspector **动态格子** (or click **一键全本智能分配动态格** in Export Studio) to split 2.5D `BG / FG / GLOW` layers at **0 GPU VRAM** (BiRefNet CPU matting + Pyramid Push-Pull hole-fill) and assign one of **6 anti-jitter archetypes**: `parallax_dolly` (2.5D 景深推镜), `frame_break_pop` (破格而出), `energy_pulse_mask` (局部能量流光), `atmosphere_depth` (景深氛围穿插), `kinetic_impact` (一击震撼演出), or guarded single-shot `gflow_ai_living`.
2. **Cast Character Voices, BGM & Comic SFX**: Open **导出发布 → 动态漫画视频 (.MP4)** to review auto-cast per-character neural voices (`zh` / `en` / `ja` / `ko`), audition the **6 built-in commercial BGM loops** via `BgmWaveOrb`, and enable the **8 beat-synced procedural Comic SFX cues** (`assets/sfx/*.mp3`).
3. **Optional Single-Shot Cloud Living Panel Upgrade**: Upgrade an individual hero panel via `gflow` using the strict 2-step flow (**0-credit dry-run quote → explicit single-task confirmation → concurrency=1 safety lock**).
4. **Export & Publish**: Render `16:9` or `9:16` True 2.5D Dynamic Manga MP4 + `.srt` + offline HTML5 Dynamic Manga Book using sub-pixel float affine compositing on multi-core CPU (`libx264` + `aac` + voiceover ducking) while GPU VRAM remains untouched.

---

## Automatic GPU VRAM Guard

- **TopBar Pill & Popover**: Real-time `nvidia-smi` telemetry, ComfyUI reachability, **一键释放显存** (`POST /api/workbench/vram/release`), and configurable post-job auto-unload policy (`立即 / 60s / 120s / 300s`, persisted in `~/.mangaflow/studio_settings.json`).
- **Desktop Exit Guarantee**: Closing MangaFlowStudio (or clicking **退出并清理显存** in the Windows System Tray) sends `POST /api/workbench/daemon/shutdown` → triggers ComfyUI `/free` unload → signals clean PyInstaller sidecar exit (`SHUTDOWN` + stdin EOF so `%TEMP%\_MEI*` is removed) → enforces zero orphan processes via a Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`).

---

## Architecture

```text
MangaFlowStudio/
├── mangaflow_studio_core/   # Headless-First Python Core Daemon (AIOHTTP, 99-tool Command Bus,
│                            # Style Lock v2, commercial_polish 0-VRAM polish, 4-Domain Visual QA +
│                            # internal_panel_split, Auto Quality Gate, True 2.5D Dynamic Manga Engine,
│                            # SFX/BGM Studio, VRAM Guard, MCP, CLI)
├── frontend/                # React 19 + TypeScript + Tailwind + Fabric.js v6 (1:1 WYSIWYG vertical text) + spatial2100/
├── assets/
│   ├── fonts/               # 3 bundled commercial SIL OFL CJK fonts (ChillRoundM, LXGWWenKai, SmileySans)
│   ├── bgm/                 # 6 pre-baked 44.1kHz stereo loopable commercial BGM tracks (.mp3)
│   └── sfx/                 # 8 pre-baked 44.1kHz stereo procedural comic SFX cues (.mp3)
├── src-tauri/               # Tauri 2 native Windows 11 shell (DWM optics, System Tray, Single-Instance, sidecar)
├── desktop/                 # PyInstaller sidecar entrypoint, .spec, 2100 Quantum-Prism splash, icon gen & smoke test
├── scripts/                 # One-command commercial Windows release builder (build_desktop_installer.ps1, verify_v2_release.ps1)
├── tests/                   # 266+ backend E2E, R2–R6 quality-gate/polish/typography/framing suites & Playwright ui_smoke.mjs
└── dist_release/            # Output NSIS (.exe), WiX (.msi), Portable Win64 folder & SHA256SUMS.txt
```

---

## One-Command Commercial Windows Installer Build

Produce a true standalone Windows distribution (**NSIS `.exe` installer + WiX `.msi` installer + Portable Win64 folder + `SHA256SUMS.txt`**) requiring **ZERO Python, Node.js, or venv** on end-user machines:

```powershell
cd MangaFlowStudio
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\build_desktop_installer.ps1
```

**Useful Flags:**
```powershell
# Rebuild PyInstaller frozen sidecar only (fast backend-only iteration)
.\scripts\build_desktop_installer.ps1 -SkipIcons -SkipFrontend -SidecarOnly

# Build NSIS installer + Portable folder only
.\scripts\build_desktop_installer.ps1 -Targets nsis

# Run isolated Zero-Python-PATH sidecar smoke test (verifies 99 tools, Style Lock v2, 28 templates, 6 BGM + 8 SFX HTTP 206, 2.5D layers, 1200x1600 Share Poster, 0 banned copy, 3 CJK fonts & static ffmpeg)
.\.venv\Scripts\python.exe .\desktop\smoke_test_sidecar.py --bin .\dist_release\MangaFlowStudio-Portable-win64\mangaflow-daemon.exe

# Run single-command commercial release auditor (PE imports/resources + SHA256 + zero-Python 99-tool smoke test)
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\verify_v2_release.ps1
```

> **Zero-Visual-Studio Build Support**: `build_desktop_installer.ps1` automatically uses native MSVC (`link.exe`) when present, or falls back seamlessly to the self-contained Rust GNU + `rust-lld` + `llvm-dlltool` + Windows SDK `rc.exe`/`cvtres.exe` pipeline (`desktop/windres_shim.rs`) with zero MinGW runtime DLL dependencies.

---

## Development Quick Start

```powershell
# 1. Build Frontend
cd MangaFlowStudio/frontend
npm install
npm run build

# 2. Launch Native Desktop App (dev mode)
cd ..
uv run python desktop/desktop_app.py

# 3. Headless Daemon / CLI / MCP
uv run python -m mangaflow_studio_core.daemon --port 8780
uv run python -m mangaflow_studio_core.ctl list-tools --format table
uv run python -m mangaflow_studio_core.mcp_server
```
