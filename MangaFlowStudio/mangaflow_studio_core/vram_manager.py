"""GPU VRAM Guard, ComfyUI Memory Auto-Release & Persistent Policy Manager for MangaFlowStudio.

Provides:
- Non-blocking `nvidia-smi` telemetry + ComfyUI `/system_stats` reachability probe
- Explicit 1-click ComfyUI VRAM release (`POST <comfy_url>/free` with `unload_models` & `free_memory`)
- Persistent idle auto-release policy (`~/.mangaflow/studio_settings.json`, default ON, 120s)
- Post-job idle timer scheduler (`VramIdleScheduler`) & synchronous shutdown cleanup (`release_vram_sync`)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

import aiohttp

from .lettering_export import atomic_write_bytes

LOGGER = logging.getLogger("mangaflow_studio.vram")

STUDIO_SETTINGS_FILE: Path = Path.home() / ".mangaflow" / "studio_settings.json"
DEFAULT_AUTO_RELEASE_ENABLED = True
DEFAULT_IDLE_TIMEOUT_SEC = 120

_LAST_RELEASED_AT: str | None = None


def _creation_flags() -> int:
    return int(getattr(subprocess, "CREATE_NO_WINDOW", 0)) if os.name == "nt" else 0


def _read_settings_dict() -> dict[str, Any]:
    path = STUDIO_SETTINGS_FILE
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _write_settings_dict(data: dict[str, Any]) -> None:
    payload = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    atomic_write_bytes(STUDIO_SETTINGS_FILE, payload)


def get_vram_policy() -> dict[str, Any]:
    """Read persisted GPU VRAM auto-release policy (default ON, 120s)."""
    data = _read_settings_dict()
    vram_cfg = data.get("vram_policy") if isinstance(data.get("vram_policy"), dict) else {}
    enabled = (
        bool(vram_cfg["auto_release_enabled"])
        if "auto_release_enabled" in vram_cfg
        else DEFAULT_AUTO_RELEASE_ENABLED
    )
    raw_timeout = vram_cfg.get("idle_timeout_sec", DEFAULT_IDLE_TIMEOUT_SEC)
    try:
        timeout_sec = max(0, min(3600, int(raw_timeout)))
    except (TypeError, ValueError):
        timeout_sec = DEFAULT_IDLE_TIMEOUT_SEC
    last_rel = vram_cfg.get("last_released_at") or _LAST_RELEASED_AT
    return {
        "auto_release_enabled": enabled,
        "idle_timeout_sec": timeout_sec,
        "last_released_at": str(last_rel) if last_rel else None,
    }


def set_vram_policy(
    *,
    auto_release_enabled: bool | None = None,
    idle_timeout_sec: int | None = None,
    last_released_at: str | None = None,
) -> dict[str, Any]:
    """Update and persist GPU VRAM auto-release policy in `~/.mangaflow/studio_settings.json`."""
    global _LAST_RELEASED_AT
    data = _read_settings_dict()
    cur = get_vram_policy()
    if auto_release_enabled is not None:
        cur["auto_release_enabled"] = bool(auto_release_enabled)
    if idle_timeout_sec is not None:
        val = int(idle_timeout_sec)
        if val < 0 or val > 3600:
            raise ValueError("idle_timeout_sec must be between 0 and 3600 seconds.")
        cur["idle_timeout_sec"] = val
    if last_released_at is not None:
        cur["last_released_at"] = str(last_released_at)
        _LAST_RELEASED_AT = str(last_released_at)

    data["vram_policy"] = {
        "auto_release_enabled": cur["auto_release_enabled"],
        "idle_timeout_sec": cur["idle_timeout_sec"],
        "last_released_at": cur["last_released_at"],
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    try:
        _write_settings_dict(data)
    except Exception as exc:
        LOGGER.warning("Could not persist VRAM policy to %s: %s", STUDIO_SETTINGS_FILE, exc)
    return cur


def query_nvidia_smi() -> dict[str, Any]:
    """Safely query GPU VRAM stats via `nvidia-smi` (non-throwing fallback on non-NVIDIA hosts)."""
    fallback = {
        "gpu_available": False,
        "gpu_name": "",
        "used_mib": 0,
        "total_mib": 0,
        "free_mib": 0,
        "utilization_pct": 0,
    }
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            creationflags=_creation_flags(),
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return fallback
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 5:
            return fallback
        gpu_name = parts[0]
        used_mib = max(0, int(round(float(parts[1]))))
        total_mib = max(0, int(round(float(parts[2]))))
        free_mib = max(0, int(round(float(parts[3]))))
        try:
            util_pct = max(0, min(100, int(round(float(parts[4])))))
        except ValueError:
            util_pct = int(round((100.0 * used_mib) / max(1, total_mib))) if total_mib > 0 else 0
        return {
            "gpu_available": total_mib > 0,
            "gpu_name": gpu_name,
            "used_mib": used_mib,
            "total_mib": total_mib,
            "free_mib": free_mib,
            "utilization_pct": util_pct,
        }
    except Exception:
        return fallback


async def _probe_comfy_system_stats(
    comfy_url: str,
    session: aiohttp.ClientSession | None = None,
    timeout_sec: float = 1.5,
) -> tuple[bool, dict[str, Any] | None]:
    base = str(comfy_url or "").rstrip("/")
    if not base:
        return False, None
    owns_session = session is None or session.closed
    sess = session if not owns_session else aiohttp.ClientSession()
    try:
        async with sess.get(f"{base}/system_stats", timeout=aiohttp.ClientTimeout(total=timeout_sec)) as resp:
            if resp.status == 200:
                data = await resp.json()
                return True, data if isinstance(data, dict) else None
    except Exception:
        pass
    finally:
        if owns_session:
            await sess.close()
    return False, None


async def get_vram_status(
    comfy_url: str,
    *,
    session: aiohttp.ClientSession | None = None,
) -> dict[str, Any]:
    """Return live GPU VRAM telemetry, ComfyUI reachability, and auto-release policy."""
    smi_task = asyncio.to_thread(query_nvidia_smi)
    comfy_task = _probe_comfy_system_stats(comfy_url, session=session, timeout_sec=1.5)
    smi, (comfy_reachable, comfy_stats) = await asyncio.gather(smi_task, comfy_task)

    # Fallback to ComfyUI reported VRAM when nvidia-smi is unavailable (e.g. non-NVIDIA / sandboxed)
    if not smi["gpu_available"] and comfy_reachable and isinstance(comfy_stats, dict):
        devs = comfy_stats.get("devices") or []
        if devs and isinstance(devs[0], dict):
            d0 = devs[0]
            total_b = int(d0.get("vram_total") or 0)
            free_b = int(d0.get("vram_free") or 0)
            if total_b > 0:
                total_mib = int(round(total_b / (1024 * 1024)))
                free_mib = int(round(free_b / (1024 * 1024)))
                used_mib = max(0, total_mib - free_mib)
                smi = {
                    "gpu_available": True,
                    "gpu_name": str(d0.get("name") or "GPU"),
                    "used_mib": used_mib,
                    "total_mib": total_mib,
                    "free_mib": free_mib,
                    "utilization_pct": int(round((100.0 * used_mib) / max(1, total_mib))),
                }

    policy = get_vram_policy()
    return {
        "ok": True,
        "gpu_available": bool(smi["gpu_available"]),
        "gpu_name": str(smi["gpu_name"]),
        "used_mib": int(smi["used_mib"]),
        "total_mib": int(smi["total_mib"]),
        "free_mib": int(smi["free_mib"]),
        "utilization_pct": int(smi["utilization_pct"]),
        "comfyui_reachable": bool(comfy_reachable),
        "auto_release_enabled": bool(policy["auto_release_enabled"]),
        "idle_timeout_sec": int(policy["idle_timeout_sec"]),
        "last_released_at": policy["last_released_at"],
    }


async def release_vram(
    comfy_url: str,
    *,
    session: aiohttp.ClientSession | None = None,
    timeout: float = 4.0,
) -> dict[str, Any]:
    """Unload ComfyUI models & free GPU VRAM cleanly via `POST <comfy_url>/free`."""
    global _LAST_RELEASED_AT
    before = await asyncio.to_thread(query_nvidia_smi)
    before_mib = int(before.get("used_mib") or 0)

    base = str(comfy_url or "").rstrip("/")
    comfy_unloaded = False
    error_detail = ""
    if base:
        owns_session = session is None or session.closed
        sess = session if not owns_session else aiohttp.ClientSession()
        try:
            async with sess.post(
                f"{base}/free",
                json={"unload_models": True, "free_memory": True},
                timeout=aiohttp.ClientTimeout(total=timeout),
            ) as resp:
                if resp.status < 300:
                    comfy_unloaded = True
                else:
                    error_detail = f"HTTP {resp.status}"
            # Best-effort secondary cache flush when supported
            if comfy_unloaded:
                try:
                    async with sess.post(
                        f"{base}/free",
                        json={"clear_cache": True},
                        timeout=aiohttp.ClientTimeout(total=1.2),
                    ) as _resp2:
                        pass
                except Exception:
                    pass
        except Exception as exc:
            error_detail = str(exc)
        finally:
            if owns_session:
                await sess.close()

    if comfy_unloaded:
        await asyncio.sleep(0.2)

    after = await asyncio.to_thread(query_nvidia_smi)
    after_mib = int(after.get("used_mib") or 0)
    freed_mib = max(0, before_mib - after_mib)
    now_str = time.strftime("%Y-%m-%dT%H:%M:%S")

    if comfy_unloaded:
        _LAST_RELEASED_AT = now_str
        set_vram_policy(last_released_at=now_str)
        if freed_mib > 0:
            msg = f"已卸载 ComfyUI 模型并释放约 {freed_mib} MiB 显存（当前占用 {after_mib} MiB）。"
        else:
            msg = f"已向 ComfyUI 发送显存卸载指令（当前显存占用 {after_mib} MiB，处于空闲低占用状态）。"
    else:
        msg = (
            f"未检测到运行中的 ComfyUI 服务（{error_detail or '离线'}），当前本地显存占用 {after_mib} MiB。"
            if before.get("gpu_available")
            else "未检测到运行中的 ComfyUI 服务，当前无需释放显存。"
        )

    status = await get_vram_status(comfy_url, session=session)
    return {
        "ok": True,
        "comfyui_unloaded": comfy_unloaded,
        "before_mib": before_mib,
        "after_mib": after_mib,
        "freed_mib": freed_mib,
        "message": msg,
        "status": status,
    }


def release_vram_sync(comfy_url: str, *, timeout: float = 2.0) -> dict[str, Any]:
    """Synchronous best-effort ComfyUI VRAM release for daemon shutdown / desktop window exit."""
    global _LAST_RELEASED_AT
    base = str(comfy_url or "").rstrip("/")
    if not base:
        return {"ok": True, "comfyui_unloaded": False}
    payload = json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/free",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ok = int(getattr(resp, "status", 200)) < 300
            if ok:
                _LAST_RELEASED_AT = time.strftime("%Y-%m-%dT%H:%M:%S")
            return {"ok": True, "comfyui_unloaded": ok}
    except Exception:
        return {"ok": True, "comfyui_unloaded": False}


class VramIdleScheduler:
    """Schedules automatic post-job ComfyUI VRAM release after configured idle seconds."""

    def __init__(self) -> None:
        self._task: asyncio.Task[Any] | None = None

    def cancel(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
        self._task = None

    def schedule_after_comfy_job(
        self,
        comfy_url: str,
        *,
        has_active_comfy_jobs: Callable[[], bool],
        session_getter: Callable[[], aiohttp.ClientSession | None],
    ) -> None:
        self.cancel()
        policy = get_vram_policy()
        if not policy.get("auto_release_enabled", True):
            return
        delay = max(0, int(policy.get("idle_timeout_sec", DEFAULT_IDLE_TIMEOUT_SEC)))

        async def _worker() -> None:
            try:
                if delay > 0:
                    await asyncio.sleep(delay)
                if has_active_comfy_jobs():
                    return
                latest_policy = get_vram_policy()
                if not latest_policy.get("auto_release_enabled", True):
                    return
                sess = session_getter()
                res = await release_vram(comfy_url, session=sess, timeout=3.0)
                if res.get("comfyui_unloaded"):
                    LOGGER.info("Auto-released idle ComfyUI VRAM: %s", res.get("message"))
            except asyncio.CancelledError:
                return
            except Exception as exc:
                LOGGER.debug("Idle VRAM auto-release skipped: %s", exc)

        try:
            loop = asyncio.get_running_loop()
            self._task = loop.create_task(_worker())
        except RuntimeError:
            pass
