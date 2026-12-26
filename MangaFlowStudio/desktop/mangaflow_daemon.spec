# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for MangaFlowStudio Core Daemon Sidecar.

Builds a single self-contained Windows x86_64 binary:
  src-tauri/binaries/mangaflow-daemon-x86_64-pc-windows-msvc.exe
(via `--distpath src-tauri/binaries`) with ALL dependencies embedded:
  - mangaflow_studio_core (all submodules, including Milestone 5 vram_manager & animatic_video)
  - mangaflow sibling engine (core, director, pipeline, postprocess, providers, qa)
  - frontend/dist static SPA bundle
  - assets/fonts commercial CJK fonts (ChillRoundM, LXGWWenKai, SmileySans)
  - certifi CA bundle
  - imageio_ffmpeg static CPU ffmpeg binary (when installed in .venv)
"""

from __future__ import annotations

import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

SPEC_DIR = Path(SPECPATH).resolve()
STUDIO_ROOT = SPEC_DIR.parent
WORKSPACE_ROOT = STUDIO_ROOT.parent
MANGAFLOW_ROOT = WORKSPACE_ROOT / "mangaflow"

# Ensure both roots are visible during analysis
for _p in (str(STUDIO_ROOT), str(MANGAFLOW_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

datas: list[tuple[str, str]] = []
binaries: list[tuple[str, str]] = []
hiddenimports: list[str] = []

# 1. Static Frontend SPA (`frontend/dist`) -> bundled at `<_MEIPASS>/frontend/dist`
frontend_dist = STUDIO_ROOT / "frontend" / "dist"
if frontend_dist.is_dir():
    datas.append((str(frontend_dist), "frontend/dist"))

# 2. Bundled Studio Assets (`assets/fonts` CJK fonts + `assets/bgm` 6 BGM tracks + `assets/sfx` 8 comic SFX cues) -> `<_MEIPASS>/assets`
assets_dir = STUDIO_ROOT / "assets"
if assets_dir.is_dir():
    datas.append((str(assets_dir), "assets"))

# 3. Optional mangaflow workflow JSON templates (read-only reference)
workflows_dir = MANGAFLOW_ROOT / "workflows"
if workflows_dir.is_dir():
    datas.append((str(workflows_dir), "mangaflow_workflows"))

# 4. Certifi root CA certs
datas += collect_data_files("certifi")

# 5. Collect ALL submodules of mangaflow_studio_core & mangaflow
hiddenimports += collect_submodules("mangaflow_studio_core")
if (MANGAFLOW_ROOT / "mangaflow").is_dir():
    hiddenimports += collect_submodules("mangaflow")

# 6. Core runtime hidden imports (aiohttp, pydantic, PIL, numpy, yaml, ssl, email/http)
for pkg in ("aiohttp", "pydantic", "pydantic_core", "PIL", "yaml"):
    try:
        pkg_datas, pkg_bins, pkg_hidden = collect_all(pkg)
        datas += pkg_datas
        binaries += pkg_bins
        hiddenimports += pkg_hidden
    except Exception:
        hiddenimports.append(pkg)

hiddenimports += [
    "numpy",
    "numpy.core._methods",
    "numpy.lib.format",
    "certifi",
    "multidict",
    "yarl",
    "frozenlist",
    "aiosignal",
    "aiohappyeyeballs",
    "propcache",
    "attrs",
    "idna",
    "typing_extensions",
    "annotated_types",
    "urllib.request",
    "xml.etree.ElementTree",
    "zipfile",
    "sqlite3",
]

# 7. Bundle imageio_ffmpeg static CPU ffmpeg.exe, edge_tts & optional CPU matting libs (Zero-VRAM 2.5D Dynamic Manga!)
for optional_pkg in ("imageio_ffmpeg", "edge_tts", "tabulate", "onnxruntime", "cv2"):
    try:
        __import__(optional_pkg)
        opt_datas, opt_bins, opt_hidden = collect_all(optional_pkg)
        datas += opt_datas
        binaries += opt_bins
        hiddenimports += opt_hidden
    except ImportError:
        pass

# Explicitly guarantee static ffmpeg executable lands inside `<_MEIPASS>/imageio_ffmpeg/binaries/`
try:
    import imageio_ffmpeg as _ff

    _ff_exe = Path(_ff.get_ffmpeg_exe())
    if _ff_exe.is_file():
        binaries.append((str(_ff_exe), "imageio_ffmpeg/binaries"))
except Exception:
    pass

# Exclude heavy dev/GUI-only packages not needed by the headless sidecar
excludes = [
    "pytest",
    "_pytest",
    "pywebview",
    "webview",
    "pythonnet",
    "clr_loader",
    "tkinter",
    "_tkinter",
    "matplotlib",
    "scipy",
    "torch",
    "torchvision",
    "IPython",
    "jupyter",
]

a = Analysis(
    [str(SPEC_DIR / "sidecar_main.py")],
    pathex=[str(STUDIO_ROOT), str(MANGAFLOW_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=sorted(set(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="mangaflow-daemon-x86_64-pc-windows-msvc",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,  # Required so Tauri can read stdout MANGAFLOW_DAEMON_READY JSON; Tauri spawns with CREATE_NO_WINDOW!
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(STUDIO_ROOT / "src-tauri" / "icons" / "icon.ico")
    if (STUDIO_ROOT / "src-tauri" / "icons" / "icon.ico").is_file()
    else None,
)
