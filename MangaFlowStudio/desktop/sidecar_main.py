r"""PyInstaller Standalone Sidecar Entrypoint for MangaFlowStudio Core Daemon.

Compiled into `src-tauri/binaries/mangaflow-daemon-x86_64-pc-windows-msvc.exe` so the
Tauri 2 Windows Desktop Installer runs with ZERO preinstalled Python / Node / venv.

Key standalone guarantees:
  1. `multiprocessing.freeze_support()` prevents fork-bombs in frozen Windows binaries.
  2. Forces UTF-8 stdout/stderr so `MANGAFLOW_DAEMON_READY:{json}` is always valid UTF-8
     even on Chinese Windows (CP936/GBK) locales.
  3. Points `SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE` to bundled `certifi` certificates.
  4. Resolves bundled `frontend/dist` and `assets/fonts` cleanly from `sys._MEIPASS`,
     while storing user projects persistently under `~/Documents/MangaFlowStudio/Projects`
     (never inside `%TEMP%\_MEIxxxx`!).
  5. Emits single-line `MANGAFLOW_DAEMON_READY:{json}` flushed immediately to stdout.
  6. Runs a parent-stdin watchdog: receiving `"SHUTDOWN"` OR stdin EOF (when Tauri closes
     or crashes) triggers graceful `daemon.stop()` + best-effort ComfyUI VRAM release,
     deletes `~/.mangaflow/daemon.json`, and exits 0 so PyInstaller cleans up `%TEMP%\_MEI*`.
  7. Also supports `--mcp` and `--ctl` passthrough flags so AI agents can connect directly
     to the installed standalone binary without Python installed!
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import os
import signal
import sys
import threading
from pathlib import Path
from typing import Any


def _configure_frozen_environment() -> tuple[Path, bool]:
    """Configure UTF-8 stdio, certifi CA bundle, and sys.path for frozen or dev execution."""
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    is_frozen = bool(getattr(sys, "frozen", False))
    if is_frozen and hasattr(sys, "_MEIPASS"):
        bundle_root = Path(sys._MEIPASS).resolve()  # type: ignore[attr-defined]
    else:
        bundle_root = Path(__file__).resolve().parent.parent

    # Ensure core packages and sibling mangaflow are importable in dev mode
    if not is_frozen:
        studio_root = bundle_root
        mangaflow_root = studio_root.parent / "mangaflow"
        for p in (studio_root, mangaflow_root):
            if p.is_dir() and str(p) not in sys.path:
                sys.path.insert(0, str(p))

    # Ensure HTTPS (Civitai / HuggingFace / External APIs / Edge TTS) works on clean Windows machines
    try:
        import certifi

        ca_path = certifi.where()
        if ca_path and Path(ca_path).is_file():
            os.environ.setdefault("SSL_CERT_FILE", ca_path)
            os.environ.setdefault("REQUESTS_CA_BUNDLE", ca_path)
    except Exception:
        pass

    # Guarantee bundled static CPU ffmpeg binary (from imageio-ffmpeg) is discovered in frozen builds
    if is_frozen and not os.environ.get("IMAGEIO_FFMPEG_EXE"):
        ff_dir = bundle_root / "imageio_ffmpeg" / "binaries"
        if ff_dir.is_dir():
            for cand in sorted(ff_dir.glob("ffmpeg*.exe")):
                if cand.is_file():
                    os.environ["IMAGEIO_FFMPEG_EXE"] = str(cand.resolve())
                    break

    return bundle_root, is_frozen


def _resolve_default_projects_dir(bundle_root: Path, is_frozen: bool) -> Path:
    """Choose a persistent, writable user projects directory."""
    env_dir = os.environ.get("MANGAFLOW_PROJECTS_DIR", "").strip()
    if env_dir:
        p = Path(env_dir).expanduser().resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    if not is_frozen:
        dev_outputs = bundle_root.parent / "mangaflow_outputs"
        if dev_outputs.is_dir():
            return dev_outputs.resolve()

    # Check if a portable `projects` directory exists next to the executable
    exe_dir = Path(sys.executable).resolve().parent if is_frozen else bundle_root
    portable_marker = exe_dir / "PORTABLE_MODE"
    if portable_marker.exists():
        p = exe_dir / "projects"
        p.mkdir(parents=True, exist_ok=True)
        return p

    # Standard Windows per-user Documents location
    docs = Path.home() / "Documents" / "MangaFlowStudio" / "Projects"
    try:
        docs.mkdir(parents=True, exist_ok=True)
        return docs.resolve()
    except Exception:
        fallback = Path.home() / ".mangaflow" / "projects"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback.resolve()


def _best_effort_vram_release(comfy_url: str, logger: logging.Logger) -> None:
    """Best-effort ComfyUI VRAM release during shutdown (works even before Milestone 5 merges)."""
    try:
        from mangaflow_studio_core import vram_manager  # type: ignore[attr-defined]

        fn = getattr(vram_manager, "release_vram", None)
        if callable(fn):
            fn(comfy_url=comfy_url, timeout=2.0)
            return
    except Exception:
        pass

    # Fallback direct lightweight HTTP POST to ComfyUI /free (short timeout, never blocks exit)
    try:
        import urllib.request

        base = comfy_url.rstrip("/")
        req = urllib.request.Request(
            f"{base}/free",
            data=b'{"unload_models": true, "free_memory": true}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=1.5):
            pass
    except Exception as exc:
        logger.debug("Best-effort ComfyUI /free skipped: %s", exc)


def _start_stdin_shutdown_watchdog(stop_event: threading.Event, logger: logging.Logger) -> None:
    """Exit cleanly if parent Tauri process sends SHUTDOWN or closes stdin pipe (EOF)."""
    if sys.stdin is None or sys.stdin.isatty():
        return

    def _watch() -> None:
        try:
            for raw_line in sys.stdin:
                cmd = raw_line.strip().upper()
                if cmd in {"SHUTDOWN", "QUIT", "EXIT"}:
                    logger.info("Received %s command on stdin; initiating graceful shutdown.", cmd)
                    stop_event.set()
                    return
            # EOF reached -> parent Tauri process closed stdin or exited
            logger.info("Parent stdin closed (EOF); initiating graceful shutdown.")
            stop_event.set()
        except Exception:
            stop_event.set()

    t = threading.Thread(target=_watch, name="SidecarStdinWatchdog", daemon=True)
    t.start()


def main(argv: list[str] | None = None) -> int:
    bundle_root, is_frozen = _configure_frozen_environment()
    args_list = list(sys.argv[1:] if argv is None else argv)

    # Optional passthrough modes so standalone installs can serve MCP / CLI with zero Python
    if args_list and args_list[0] == "--mcp":
        from mangaflow_studio_core.mcp_server import main as mcp_main

        return int(mcp_main(args_list[1:]) or 0)
    if args_list and args_list[0] == "--ctl":
        from mangaflow_studio_core.ctl import main as ctl_main

        return int(ctl_main(args_list[1:]) or 0)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )
    logger = logging.getLogger("mangaflow_studio.sidecar")

    parser = argparse.ArgumentParser(description="MangaFlowStudio Standalone Core Daemon Sidecar")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0, help="Port to bind (0 = ephemeral free port)")
    parser.add_argument("--comfyui", default=os.environ.get("MANGAFLOW_COMFY_URL", "http://127.0.0.1:8088"))
    parser.add_argument("--projects-dir", default=None, help="Projects directory")
    parser.add_argument("--frontend-dist", default=None, help="Frontend dist directory override")
    parser.add_argument("--mode", default="desktop", choices=["server", "desktop"])
    parser.add_argument("--no-discovery", action="store_true", help="Do not write ~/.mangaflow/daemon.json")
    parser.add_argument(
        "--stdout-ready-json",
        action="store_true",
        help="Emit single-line MANGAFLOW_DAEMON_READY:{json} on stdout immediately after bind",
    )
    parser.add_argument(
        "--no-stdin-watchdog",
        action="store_true",
        help="Disable exiting when stdin closes (useful for detached CLI testing)",
    )
    args = parser.parse_args(args_list)

    projects_dir = (
        Path(args.projects_dir).expanduser().resolve()
        if args.projects_dir
        else _resolve_default_projects_dir(bundle_root, is_frozen)
    )
    projects_dir.mkdir(parents=True, exist_ok=True)

    if args.frontend_dist:
        frontend_dist = Path(args.frontend_dist).expanduser().resolve()
    else:
        frontend_dist = (bundle_root / "frontend" / "dist").resolve()

    from mangaflow_studio_core.daemon import EmbeddedDaemonServer

    daemon = EmbeddedDaemonServer(
        host=args.host,
        port=args.port,
        comfy_url=args.comfyui,
        projects_dir=projects_dir,
        frontend_dist=frontend_dist,
        mode=args.mode,
        register_discovery=not args.no_discovery,
    )
    info = daemon.start(timeout=20.0)

    ready_payload: dict[str, Any] = {
        "pid": info["pid"],
        "host": info["host"],
        "port": info["port"],
        "url": info["url"],
        "ws_url": info["ws_url"],
        "token": info["token"],
        "projects_dir": info["projects_dir"],
        "comfy_url": info["comfy_url"],
        "mode": info["mode"],
        "daemon_file": info["daemon_file"],
        "frozen": is_frozen,
        "frontend_dist": str(frontend_dist),
        "frontend_ready": (frontend_dist / "index.html").is_file(),
    }

    if args.stdout_ready_json:
        print(f"MANGAFLOW_DAEMON_READY:{json.dumps(ready_payload, ensure_ascii=False)}", flush=True)
    else:
        print(
            f"MangaFlowStudio Sidecar Daemon running at {info['url']} (mode={info['mode']}, frozen={is_frozen})",
            flush=True,
        )

    stop_flag = threading.Event()

    def _sig_handler(*_a: Any) -> None:
        stop_flag.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _sig_handler)
        except Exception:
            pass

    if not args.no_stdin_watchdog:
        _start_stdin_shutdown_watchdog(stop_flag, logger)

    try:
        while not stop_flag.wait(0.25):
            pass
    finally:
        logger.info("Stopping MangaFlowStudio Core Daemon and releasing idle GPU VRAM...")
        try:
            daemon.stop()
        except Exception as exc:
            logger.warning("daemon.stop() error: %s", exc)
        _best_effort_vram_release(args.comfyui, logger)
        logger.info("MangaFlowStudio Core Daemon sidecar exited cleanly.")

    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
