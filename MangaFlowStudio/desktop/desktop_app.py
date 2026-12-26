"""MangaFlowStudio — Native Windows Desktop Application (WebView2 via pywebview).

Launches the embedded Headless-First Core Daemon (`mangaflow_studio_core.daemon`) on an
ephemeral loopback port, writes `~/.mangaflow/daemon.json` so AI agents (MCP / CLI /
Function Calling) automatically connect and live-sync with the desktop canvas, exposes
native Windows file dialogs (`window.pywebview.api`), and cleans up cleanly on exit.

Usage:
  uv run --project D:\\Projects\\MangaWorkflow\\MangaFlowStudio python D:\\Projects\\MangaWorkflow\\MangaFlowStudio\\desktop\\desktop_app.py
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

DESKTOP_DIR = Path(__file__).resolve().parent
STUDIO_ROOT = DESKTOP_DIR.parent
WORKSPACE_ROOT = STUDIO_ROOT.parent

if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))
if str(WORKSPACE_ROOT / "mangaflow") not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT / "mangaflow"))

from mangaflow_studio_core.daemon import EmbeddedDaemonServer
from mangaflow_studio_core.upload_service import inspect_comic_source, inspect_novel_source

LOGGER = logging.getLogger("mangaflow_studio.desktop")


class DesktopNativeApi:
    """JS-callable native OS bridge exposed at `window.pywebview.api` inside the Desktop window."""

    def __init__(self, daemon: EmbeddedDaemonServer) -> None:
        self._daemon = daemon
        self._window: Any = None

    def bind_window(self, window: Any) -> None:
        self._window = window

    def get_desktop_info(self) -> dict[str, Any]:
        info = self._daemon.info()
        mcp_cfg = {
            "mcpServers": {
                "mangaflow-studio": {
                    "command": "uv",
                    "args": [
                        "run",
                        "--project",
                        str(STUDIO_ROOT),
                        "python",
                        "-m",
                        "mangaflow_studio_core.mcp_server",
                    ],
                    "cwd": str(STUDIO_ROOT),
                    "env": {"PYTHONPATH": str(STUDIO_ROOT)},
                }
            }
        }
        return {
            "is_desktop": True,
            "runtime": "pywebview-edgechromium",
            "studio": "MangaFlowStudio",
            "daemon_url": info["url"],
            "ws_url": info["ws_url"],
            "daemon_file": info["daemon_file"],
            "pid": info["pid"],
            "projects_dir": info["projects_dir"],
            "mcp_config_json": json.dumps(mcp_cfg, ensure_ascii=False, indent=2),
            "cli_example": f'uv run --project "{STUDIO_ROOT}" python -m mangaflow_studio_core.ctl project_list',
        }

    def pick_novel_file(self) -> dict[str, Any] | None:
        import webview

        if not self._window:
            return None
        res = self._window.create_file_dialog(
            webview.FileDialog.OPEN,
            directory=str(WORKSPACE_ROOT),
            allow_multiple=False,
            file_types=("Novel Files (*.txt;*.md)", "All Files (*.*)"),
        )
        if not res:
            return None
        chosen = Path(res[0])
        return inspect_novel_source(chosen)

    def pick_comic_files(self) -> dict[str, Any] | None:
        import webview

        if not self._window:
            return None
        res = self._window.create_file_dialog(
            webview.FileDialog.OPEN,
            directory=str(WORKSPACE_ROOT),
            allow_multiple=True,
            file_types=(
                "Manga / Comic (*.pdf;*.mobi;*.cbz;*.epub;*.zip;*.png;*.jpg;*.jpeg;*.webp)",
                "All Files (*.*)",
            ),
        )
        if not res:
            return None
        paths = [Path(p) for p in res]
        return inspect_comic_source(paths)

    def pick_style_images(self) -> list[str]:
        import webview

        if not self._window:
            return []
        res = self._window.create_file_dialog(
            webview.FileDialog.OPEN,
            directory=str(WORKSPACE_ROOT),
            allow_multiple=True,
            file_types=("Images (*.png;*.jpg;*.jpeg;*.webp)",),
        )
        return [str(Path(p)) for p in (res or [])][:3]

    def pick_bgm_file(self) -> dict[str, Any] | None:
        import webview

        if not self._window:
            return None
        res = self._window.create_file_dialog(
            webview.FileDialog.OPEN,
            directory=str(WORKSPACE_ROOT),
            allow_multiple=False,
            file_types=(
                "Audio Files (*.mp3;*.wav;*.m4a;*.aac;*.ogg;*.flac)",
                "All Files (*.*)",
            ),
        )
        if not res:
            return None
        chosen = Path(res[0]).resolve()
        return {
            "path": str(chosen),
            "name": chosen.name,
            "size_bytes": chosen.stat().st_size if chosen.is_file() else 0,
        }

    def save_data_url(self, default_name: str, data_url: str) -> dict[str, Any]:
        import webview

        if not self._window:
            return {"saved": False}
        dest = self._window.create_file_dialog(
            webview.FileDialog.SAVE,
            directory=str(self._daemon.projects_dir),
            save_filename=default_name or "manga_page.png",
            file_types=("PNG Image (*.png)", "All Files (*.*)"),
        )
        if not dest:
            return {"saved": False, "cancelled": True}
        out_path = Path(dest[0] if isinstance(dest, (list, tuple)) else dest)
        b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
        out_path.write_bytes(base64.b64decode(b64))
        return {"saved": True, "path": str(out_path)}

    def open_in_explorer(self, target_path: str) -> dict[str, Any]:
        p = Path(target_path).expanduser().resolve()
        if not p.exists():
            return {"ok": False, "error": f"Path not found: {p}"}
        if os.name == "nt":
            if p.is_file():
                subprocess.Popen(["explorer", "/select,", str(p)])
            else:
                subprocess.Popen(["explorer", str(p)])
            return {"ok": True, "path": str(p)}
        return {"ok": False, "error": "Unsupported OS"}

    def set_window_theme(self, dark: bool = True) -> dict[str, Any]:
        return {
            "ok": True,
            "dark": bool(dark),
            "caption_hex": "#080a10" if dark else "#f8fafc",
            "border_hex": "#1e2633" if dark else "#cbd5e1",
        }


def launch_desktop(
    *,
    comfy_url: str = "http://127.0.0.1:8088",
    projects_dir: str | None = None,
    port: int = 0,
    initial_project: str = "",
    debug: bool = False,
    headless_smoke: bool = False,
) -> int:
    daemon = EmbeddedDaemonServer(
        host="127.0.0.1",
        port=port,
        comfy_url=comfy_url,
        projects_dir=projects_dir,
        mode="desktop",
        register_discovery=True,
    )
    info = daemon.start()
    native_api = DesktopNativeApi(daemon)

    if headless_smoke:
        print(json.dumps(native_api.get_desktop_info(), ensure_ascii=False))
        daemon.stop()
        return 0

    import webview

    start_url = f"{info['url']}/?desktop=1"
    if initial_project:
        start_url += f"&project={initial_project}"

    window = webview.create_window(
        title="MangaFlowStudio — 商业级职业漫画创作工作台",
        url=start_url,
        js_api=native_api,
        width=1480,
        height=920,
        min_size=(1120, 720),
        resizable=True,
        background_color="#0c0e14",
        confirm_close=False,
    )
    native_api.bind_window(window)

    def _on_closed() -> None:
        daemon.stop()

    window.events.closed += _on_closed
    try:
        webview.start(gui="edgechromium", debug=debug)
    finally:
        daemon.stop()
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Launch MangaFlowStudio Native Desktop App")
    parser.add_argument("--comfyui", default="http://127.0.0.1:8088", help="Local or RunPod ComfyUI URL")
    parser.add_argument("--projects-dir", default=None, help="Projects directory (default: ../mangaflow_outputs)")
    parser.add_argument("--port", type=int, default=0, help="Local daemon port (0 = ephemeral free port)")
    parser.add_argument("--project", default="", help="Optional project ID to open on startup")
    parser.add_argument("--debug", action="store_true", help="Enable WebView2 DevTools")
    parser.add_argument("--headless-smoke", action="store_true", help="Verify daemon startup & exit without opening window")
    args = parser.parse_args(argv)
    return launch_desktop(
        comfy_url=args.comfyui,
        projects_dir=args.projects_dir,
        port=args.port,
        initial_project=args.project,
        debug=args.debug,
        headless_smoke=args.headless_smoke,
    )


if __name__ == "__main__":
    raise SystemExit(main())
