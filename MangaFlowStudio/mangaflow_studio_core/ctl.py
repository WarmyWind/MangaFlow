"""MangaFlowStudio Unified Command Bus CLI (`python -m mangaflow_studio_core.ctl`).

Auto-forwards to a running Desktop Daemon (live canvas sync!) or falls back to Headless mode.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from .commands import (
    COMMAND_SPEC_MAP,
    COMMAND_SPECS,
    DaemonOrHeadlessClient,
    export_gemini_tools,
    export_mcp_tools,
    export_openai_tools,
)
from .event_bus import probe_live_daemon


def _coerce_cli_value(raw: str) -> Any:
    low = raw.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none"):
        return None
    if (raw.startswith("{") and raw.endswith("}")) or (raw.startswith("[") and raw.endswith("]")):
        try:
            return json.loads(raw)
        except Exception:
            return raw
    try:
        if "." in raw:
            return float(raw)
        return int(raw)
    except ValueError:
        return raw


def _parse_kv_unknown(unknown: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    i = 0
    while i < len(unknown):
        tok = unknown[i]
        if tok.startswith("--"):
            key = tok[2:].replace("-", "_")
            if "=" in key:
                k, v = key.split("=", 1)
                out[k] = _coerce_cli_value(v)
            elif i + 1 < len(unknown) and not unknown[i + 1].startswith("--"):
                out[key] = _coerce_cli_value(unknown[i + 1])
                i += 1
            else:
                out[key] = True
        i += 1
    return out


async def _run_async(args: argparse.Namespace, unknown: list[str]) -> int:
    if args.cmd == "daemon-status":
        info = await probe_live_daemon()
        print(json.dumps({"running": bool(info), "daemon": info}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "list-tools":
        fmt = args.format
        if fmt == "openai":
            print(json.dumps(export_openai_tools(), ensure_ascii=False, indent=2))
        elif fmt == "gemini":
            print(json.dumps(export_gemini_tools(), ensure_ascii=False, indent=2))
        elif fmt == "mcp":
            print(json.dumps(export_mcp_tools(), ensure_ascii=False, indent=2))
        else:
            for spec in COMMAND_SPECS:
                print(f"{spec.name:<22} [{spec.category:<8}] {spec.description}")
        return 0

    if args.cmd == "call":
        tool_name = args.tool
        call_args = json.loads(args.args_json) if args.args_json else {}
        call_args.update(_parse_kv_unknown(unknown))
    elif args.cmd in COMMAND_SPEC_MAP:
        tool_name = args.cmd
        call_args = json.loads(args.args_json) if getattr(args, "args_json", None) else {}
        call_args.update(_parse_kv_unknown(unknown))
    else:
        print(json.dumps({"ok": False, "error": f"Unknown command: {args.cmd}"}, ensure_ascii=False))
        return 2

    client = DaemonOrHeadlessClient(
        projects_dir=Path(args.projects_dir) if args.projects_dir else None,
        comfy_url=args.comfyui,
        force_headless=bool(args.headless),
        origin="cli",
    )
    try:
        res = await client.invoke(tool_name, call_args)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "name": tool_name, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    finally:
        await client.close()


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(prog="mangaflow-studio-ctl", description="MangaFlowStudio Unified Command Bus CLI")
    parser.add_argument("--projects-dir", default=None, help="Override mangaflow_outputs directory")
    parser.add_argument("--comfyui", default="http://127.0.0.1:8088", help="ComfyUI base URL")
    parser.add_argument("--headless", action="store_true", help="Force local headless execution")

    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("daemon-status", help="Check whether a live MangaFlowStudio Desktop Daemon is running")

    p_lt = sub.add_parser("list-tools", help="List available commands or export Function Calling / MCP schemas")
    p_lt.add_argument("--format", choices=["table", "openai", "gemini", "mcp"], default="table")

    p_call = sub.add_parser("call", help="Invoke any studio command by name")
    p_call.add_argument("tool", choices=list(COMMAND_SPEC_MAP.keys()))
    p_call.add_argument("--args-json", default="", help="JSON object of arguments")

    for spec in COMMAND_SPECS:
        p = sub.add_parser(spec.name, help=spec.description)
        p.add_argument("--args-json", default="", help="Optional JSON object of arguments")

    args, unknown = parser.parse_known_args(argv)
    return asyncio.run(_run_async(args, unknown))


if __name__ == "__main__":
    raise SystemExit(main())
