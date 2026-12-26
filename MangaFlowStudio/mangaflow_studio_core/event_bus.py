"""Local WebSocket Event Hub + Daemon Discovery (`~/.mangaflow/daemon.json`)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web


def _resolve_daemon_dir() -> Path:
    try:
        return Path.home() / ".mangaflow"
    except RuntimeError:
        base = (
            os.environ.get("USERPROFILE")
            or os.environ.get("HOME")
            or os.environ.get("LOCALAPPDATA")
            or os.environ.get("TEMP")
            or "."
        )
        return Path(base) / ".mangaflow"


DAEMON_DIR: Path = _resolve_daemon_dir()
DAEMON_FILE: Path = DAEMON_DIR / "daemon.json"


class WorkbenchEventHub:
    """Broadcasts real-time scene/panel/bubble/job events to all connected Desktop WebSocket clients."""

    def __init__(self) -> None:
        self._clients: set[web.WebSocketResponse] = set()
        self._recent: list[dict[str, Any]] = []

    @property
    def client_count(self) -> int:
        return len(self._clients)

    @property
    def recent_events(self) -> list[dict[str, Any]]:
        return list(self._recent)

    def register(self, ws: web.WebSocketResponse) -> None:
        self._clients.add(ws)

    def unregister(self, ws: web.WebSocketResponse) -> None:
        self._clients.discard(ws)

    async def broadcast(self, event_type: str, data: dict[str, Any], *, origin: str = "daemon") -> dict[str, Any]:
        payload = {
            "type": event_type,
            "origin": origin,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "data": data,
        }
        self._recent.append(payload)
        if len(self._recent) > 100:
            self._recent = self._recent[-100:]

        dead: list[web.WebSocketResponse] = []
        encoded = json.dumps(payload, ensure_ascii=False)
        for ws in list(self._clients):
            if ws.closed:
                dead.append(ws)
                continue
            try:
                await ws.send_str(encoded)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)
        return payload


def write_daemon_info(
    *,
    host: str,
    port: int,
    token: str,
    projects_dir: Path,
    comfy_url: str,
    mode: str = "desktop",
) -> Path:
    DAEMON_FILE.parent.mkdir(parents=True, exist_ok=True)
    info = {
        "pid": os.getpid(),
        "host": host,
        "port": int(port),
        "url": f"http://{host}:{int(port)}",
        "ws_url": f"ws://{host}:{int(port)}/api/workbench/ws",
        "token": token,
        "projects_dir": str(projects_dir.resolve()),
        "comfy_url": comfy_url,
        "mode": mode,
        "studio": "MangaFlowStudio",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    DAEMON_FILE.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return DAEMON_FILE


def read_daemon_info() -> dict[str, Any] | None:
    if not DAEMON_FILE.is_file():
        return None
    try:
        data = json.loads(DAEMON_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def clear_daemon_info(expected_pid: int | None = None) -> None:
    info = read_daemon_info()
    if info is None:
        return
    if expected_pid is not None and int(info.get("pid") or -1) != int(expected_pid):
        return
    try:
        DAEMON_FILE.unlink(missing_ok=True)
    except Exception:
        pass


async def probe_live_daemon(timeout_seconds: float = 1.5) -> dict[str, Any] | None:
    """Return live daemon info from `~/.mangaflow/daemon.json` if reachable, else `None`."""
    info = read_daemon_info()
    if not info or not info.get("url"):
        return None
    headers = {}
    if info.get("token"):
        headers["Authorization"] = f"Bearer {info['token']}"
    try:
        timeout = aiohttp.ClientTimeout(total=timeout_seconds)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(f"{info['url'].rstrip('/')}/api/workbench/daemon/ping", headers=headers) as resp:
                if resp.status == 200:
                    ping = await resp.json()
                    return {**info, "ping": ping}
    except Exception:
        return None
    return None
