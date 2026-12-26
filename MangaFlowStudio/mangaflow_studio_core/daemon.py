"""Embedded & Standalone Local Core Daemon Manager for MangaFlowStudio.

Binds strictly to `127.0.0.1` on an OS-assigned free port (`port=0`) or explicit port,
generates a random local Bearer token, registers `~/.mangaflow/daemon.json`, and cleans up on exit.

Can also be invoked directly as a Tauri 2 sidecar or standalone server:
  python -m mangaflow_studio_core.daemon --port 0 --mode desktop
"""

from __future__ import annotations

import argparse
import asyncio
import atexit
import json
import logging
import os
import secrets
import signal
import threading
from pathlib import Path
from typing import Any

from aiohttp import web

from . import FRONTEND_DIST, WORKSPACE_ROOT
from .event_bus import DAEMON_FILE, clear_daemon_info, write_daemon_info
from .routes import create_studio_app
from .vram_manager import get_vram_policy, release_vram, release_vram_sync

LOGGER = logging.getLogger("mangaflow_studio.daemon")


class EmbeddedDaemonServer:
    """Runs the MangaFlowStudio aiohttp Core Daemon inside a dedicated background event loop thread."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        comfy_url: str = "http://127.0.0.1:8088",
        projects_dir: str | Path | None = None,
        frontend_dist: str | Path | None = None,
        mode: str = "desktop",
        register_discovery: bool = True,
        release_vram_on_stop: bool = True,
    ) -> None:
        self.host = host
        self.requested_port = int(port)
        self.comfy_url = comfy_url
        self.projects_dir = Path(projects_dir) if projects_dir else (WORKSPACE_ROOT / "mangaflow_outputs")
        self.frontend_dist = Path(frontend_dist) if frontend_dist else FRONTEND_DIST
        self.mode = mode
        self.register_discovery = register_discovery
        self.release_vram_on_stop = release_vram_on_stop
        self.token = secrets.token_urlsafe(32)
        self.actual_port: int = 0
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ready = threading.Event()
        self._stop_event: asyncio.Event | None = None
        self._stopped_flag = threading.Event()
        self._startup_error: BaseException | None = None
        self._started = False
        self._vram_released_on_stop = False

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.actual_port}"

    @property
    def ws_url(self) -> str:
        return f"ws://{self.host}:{self.actual_port}/api/workbench/ws"

    def start(self, timeout: float = 15.0) -> dict[str, Any]:
        if self._thread and self._thread.is_alive():
            return self.info()
        self._ready.clear()
        self._startup_error = None
        self._thread = threading.Thread(target=self._thread_main, name="MangaFlowStudioDaemon", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=timeout):
            raise TimeoutError("Timed out waiting for MangaFlowStudio Core Daemon to bind.")
        if self._startup_error is not None:
            raise RuntimeError(f"MangaFlowStudio Core Daemon failed to start: {self._startup_error}") from self._startup_error
        self._started = True
        self._vram_released_on_stop = False
        self._stopped_flag.clear()
        atexit.register(self.stop)
        return self.info()

    def info(self) -> dict[str, Any]:
        return {
            "pid": os.getpid(),
            "host": self.host,
            "port": self.actual_port,
            "url": self.url,
            "ws_url": self.ws_url,
            "token": self.token,
            "projects_dir": str(self.projects_dir.resolve()),
            "comfy_url": self.comfy_url,
            "mode": self.mode,
            "daemon_file": str(DAEMON_FILE),
        }

    def _thread_main(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._serve_forever())
        except Exception as exc:
            self._startup_error = exc
            self._ready.set()
        finally:
            try:
                loop.close()
            except Exception:
                pass

    def request_stop(self) -> None:
        """Signal the daemon loop to exit cleanly (safe to invoke from HTTP shutdown handler)."""
        self._stopped_flag.set()
        if self._loop and self._stop_event and not self._loop.is_closed():
            try:
                self._loop.call_soon_threadsafe(self._stop_event.set)
            except Exception:
                pass

    async def _serve_forever(self) -> None:
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        app = create_studio_app(
            comfy_url=self.comfy_url,
            projects_dir=self.projects_dir,
            daemon_token=self.token,
            daemon_mode=self.mode,
            frontend_dist=self.frontend_dist,
            shutdown_callback=self.request_stop,
        )
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, host=self.host, port=self.requested_port)
        await site.start()

        sock = site._server.sockets[0]  # type: ignore[union-attr]
        self.actual_port = int(sock.getsockname()[1])

        if self.register_discovery:
            write_daemon_info(
                host=self.host,
                port=self.actual_port,
                token=self.token,
                projects_dir=self.projects_dir,
                comfy_url=self.comfy_url,
                mode=self.mode,
            )

        self._stop_event = asyncio.Event()
        self._ready.set()
        LOGGER.info("MangaFlowStudio Core Daemon listening on %s (mode=%s)", self.url, self.mode)
        try:
            await self._stop_event.wait()
        finally:
            if self.release_vram_on_stop and self.comfy_url and not self._vram_released_on_stop:
                self._vram_released_on_stop = True
                try:
                    if get_vram_policy().get("auto_release_enabled", True):
                        await asyncio.wait_for(release_vram(self.comfy_url, timeout=1.5), timeout=2.5)
                except Exception:
                    pass
            if self.register_discovery:
                clear_daemon_info(expected_pid=os.getpid())
            await runner.cleanup()

    def stop(self) -> None:
        was_started = self._started
        self._started = False
        self._stopped_flag.set()
        if self._loop and self._stop_event and not self._loop.is_closed():
            try:
                self._loop.call_soon_threadsafe(self._stop_event.set)
            except Exception:
                pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=4.0)
        if was_started and self.release_vram_on_stop and self.comfy_url and not self._vram_released_on_stop:
            self._vram_released_on_stop = True
            try:
                if get_vram_policy().get("auto_release_enabled", True):
                    release_vram_sync(self.comfy_url, timeout=1.5)
            except Exception:
                pass
        if self.register_discovery:
            clear_daemon_info(expected_pid=os.getpid())


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Run MangaFlowStudio Core Daemon")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8780, help="Port to bind (0 = ephemeral free port)")
    parser.add_argument("--comfyui", default="http://127.0.0.1:8088", help="Local or RunPod ComfyUI base URL")
    parser.add_argument("--projects-dir", default=None, help="Projects directory (default: ../mangaflow_outputs)")
    parser.add_argument("--mode", default="server", choices=["server", "desktop"])
    parser.add_argument("--no-discovery", action="store_true", help="Do not write ~/.mangaflow/daemon.json")
    parser.add_argument(
        "--stdout-ready-json",
        action="store_true",
        help="Print one flushed line `MANGAFLOW_DAEMON_READY:{json}` immediately after binding (for Tauri 2 sidecar).",
    )
    args = parser.parse_args(argv)

    daemon = EmbeddedDaemonServer(
        host=args.host,
        port=args.port,
        comfy_url=args.comfyui,
        projects_dir=args.projects_dir,
        mode=args.mode,
        register_discovery=not args.no_discovery,
    )
    info = daemon.start()
    if args.stdout_ready_json:
        ready_payload = {
            "pid": info["pid"],
            "host": info["host"],
            "port": info["port"],
            "url": info["url"],
            "ws_url": info["ws_url"],
            "token": info["token"],
            "mode": info["mode"],
            "projects_dir": info["projects_dir"],
        }
        print(f"MANGAFLOW_DAEMON_READY:{json.dumps(ready_payload, ensure_ascii=False)}", flush=True)
    else:
        print(f"MangaFlowStudio Core Daemon running at {info['url']} (mode={info['mode']})", flush=True)

    stop_flag = threading.Event()

    def _sig_handler(*_a: Any) -> None:
        stop_flag.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _sig_handler)
        except Exception:
            pass

    try:
        while not stop_flag.wait(0.5) and not daemon._stopped_flag.is_set():
            pass
    finally:
        daemon.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
