"""MangaFlowStudio MCP Server (Pure JSON-RPC 2.0 over stdio).

Auto-forwards to live Desktop Daemon (`~/.mangaflow/daemon.json`) for real-time canvas sync,
or executes seamlessly in Headless mode when the Desktop app is closed.

Run:
  python -m mangaflow_studio_core.mcp_server
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .commands import DaemonOrHeadlessClient, export_mcp_tools
from .event_bus import probe_live_daemon
from .style_template_library import list_style_templates
from .workflow_protocol import build_workflow_guide, check_tool_hil_gate

SERVER_INFO = {
    "name": "mangaflow-studio",
    "version": __version__,
}
PROTOCOL_VERSION = "2024-11-05"

MCP_INSTRUCTIONS = (
    "MangaFlowStudio Human-in-the-Loop (HIL) & Consultative Recommendation Protocol (v2.1):\n"
    "1. Before starting any novel-to-manga or comic-to-manga generation, read resource "
    "`mangaflow://workflow/guide` (or call `workflow_guide`) and `mangaflow://style-templates` "
    "(or `style_template_list`), and inspect local models/LoRAs via `catalog_models` / `studio_doctor`.\n"
    "2. DEFAULT POLICY (confirm_at_gates_unless_user_explicitly_opts_out): Always confirm with the user "
    "at the 6 canonical gates — Gate 1 (scope/pages/reading format), Gate 2 (style preset/model/LoRAs), "
    "Gate 3 (`gate_3_bible`), Gate 4 (`gate_4_references`), Gate 5 (`gate_5_storyboard`), and Gate 6 "
    "(`gate_6_page1_anchor` for >=6 pages) — UNLESS the user explicitly opts out (e.g. '无需确认', "
    "'不用确认', '全自动', '一键直出', 'auto_approve').\n"
    "3. HARD CONSULTATIVE RULE (NEVER hand the user a blank form!): At every gate — especially Gate 1+2 — "
    "proactively propose (A) a genre-matched recommended setup from `genre_recommendations` explaining "
    "architecture/model, exact LoRAs & weights and what visual role each LoRA plays, plus expected visual "
    "effect, (B) 1-2 concrete style alternatives, and (C) a filled-in confirmation card so the user can "
    "approve in one reply (e.g. '按A开工' or '换B把水彩权重降到0.3').\n"
    "4. RUNTIME ENFORCEMENT: Expensive GPU tools (`novel_to_manga`, `comic_to_manga`, `step_ref_generate`, "
    "`project_continue_pages`) are automatically guarded by MCP runtime HIL gates and will return "
    "`status: \"confirmation_required\"` with a ready-to-send `suggested_message_to_user` + live "
    "`genre_recommendations` until prerequisites are confirmed via `workflow_gate_confirm` (or "
    "`user_confirmed=true` / explicit user opt-out `auto_approve=true`). Always persist confirmations "
    "with `workflow_gate_confirm` and release ComfyUI VRAM via `vram_release` after delivery."
)

MCP_RESOURCES = [
    {
        "uri": "mangaflow://workflow/guide",
        "name": "MangaFlow HIL Workflow Guide, Genre Recommendations & Agent Template",
        "description": (
            "Canonical 6-gate Human-in-the-Loop protocol, bypass phrases, genre-to-model/LoRA/style "
            "recommendations (enriched with local LoRAs), and ready-to-use consultative Chinese Agent prompt template."
        ),
        "mimeType": "application/json",
    },
    {
        "uri": "mangaflow://style-templates",
        "name": "MangaFlow 12 Mainstream & Custom Style Templates Catalog",
        "description": (
            "All 12 built-in mainstream comic/manga Style Templates plus user custom templates with 3-track prompts, "
            "live local ComfyUI model/LoRA install readiness, and curated downloadable upgrade recommendations."
        ),
        "mimeType": "application/json",
    },
    {
        "uri": "mangaflow://projects",
        "name": "MangaFlow Projects",
        "description": "List of all MangaFlow projects in the workspace with page/panel completion status.",
        "mimeType": "application/json",
    },
    {
        "uri": "mangaflow://catalog",
        "name": "MangaFlow Models & Styles Catalog",
        "description": "Live ComfyUI models/architectures/LoRAs/VRAM, External Image API models, and style presets.",
        "mimeType": "application/json",
    },
    {
        "uri": "mangaflow://daemon/status",
        "name": "MangaFlowStudio Desktop Daemon Status",
        "description": "Reports whether the native Desktop App Daemon is currently connected for live canvas sync.",
        "mimeType": "application/json",
    },
]


class MangaFlowMCPServer:
    """Line-delimited JSON-RPC 2.0 MCP Server backed by the Unified Command Bus."""

    def __init__(self, client: DaemonOrHeadlessClient, *, enforce_hil_gates: bool = True) -> None:
        self.client = client
        self.enforce_hil_gates = bool(enforce_hil_gates)

    async def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        req_id = msg.get("id")
        method = str(msg.get("method") or "")
        params = msg.get("params") or {}

        if req_id is None and method.startswith("notifications/"):
            return None

        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                    },
                    "serverInfo": SERVER_INFO,
                    "instructions": MCP_INSTRUCTIONS,
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": export_mcp_tools()}
            elif method == "tools/call":
                name = str(params.get("name") or "")
                arguments = params.get("arguments") or {}
                if not isinstance(arguments, dict):
                    raise ValueError("tools/call arguments must be a JSON object")
                if self.enforce_hil_gates:
                    projects_dir = getattr(self.client, "projects_dir", None)
                    gate_block = await asyncio.to_thread(
                        check_tool_hil_gate,
                        name,
                        arguments,
                        projects_dir=projects_dir,
                    )
                    if gate_block is not None:
                        return {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "content": [
                                    {"type": "text", "text": json.dumps(gate_block, ensure_ascii=False, indent=2)}
                                ],
                                "isError": False,
                            },
                        }
                out = await self.client.invoke(name, arguments)
                content: list[dict[str, Any]] = []
                res_obj = out.get("result") if isinstance(out, dict) else out
                b64_img = None
                if isinstance(res_obj, dict) and res_obj.get("image_base64_png"):
                    b64_img = res_obj.pop("image_base64_png")
                content.append({"type": "text", "text": json.dumps(out, ensure_ascii=False, indent=2)})
                if b64_img:
                    content.append({"type": "image", "data": b64_img, "mimeType": "image/png"})
                result = {"content": content, "isError": False}
            elif method == "resources/list":
                result = {"resources": MCP_RESOURCES}
            elif method == "resources/read":
                uri = str(params.get("uri") or "")
                if uri == "mangaflow://workflow/guide":
                    data = build_workflow_guide()
                elif uri == "mangaflow://style-templates":
                    data = await asyncio.to_thread(list_style_templates)
                elif uri == "mangaflow://projects":
                    data = await self.client.invoke("project_list", {})
                elif uri == "mangaflow://catalog":
                    data = await self.client.invoke("catalog_models", {})
                elif uri == "mangaflow://daemon/status":
                    info = await probe_live_daemon()
                    data = {"running": bool(info), "daemon": info}
                else:
                    raise ValueError(f"Unknown resource URI: {uri}")
                result = {
                    "contents": [
                        {
                            "uri": uri,
                            "mimeType": "application/json",
                            "text": json.dumps(data, ensure_ascii=False, indent=2),
                        }
                    ]
                }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }

            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            if method == "tools/call":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"error": str(exc)}, ensure_ascii=False)}],
                        "isError": True,
                    },
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": str(exc)},
            }

    async def run_stdio(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            raw_line = await loop.run_in_executor(None, sys.stdin.buffer.readline)
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                err_resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
                sys.stdout.buffer.write((json.dumps(err_resp) + "\n").encode("utf-8"))
                sys.stdout.buffer.flush()
                continue
            resp = await self.handle_message(msg)
            if resp is not None:
                sys.stdout.buffer.write((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
                sys.stdout.buffer.flush()


async def _main_async(args: argparse.Namespace) -> None:
    client = DaemonOrHeadlessClient(
        projects_dir=Path(args.projects_dir) if args.projects_dir else None,
        comfy_url=args.comfyui,
        force_headless=bool(args.headless),
        origin="ai",
    )
    server = MangaFlowMCPServer(client, enforce_hil_gates=not bool(getattr(args, "no_hil_gates", False)))
    try:
        await server.run_stdio()
    finally:
        await client.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MangaFlowStudio MCP stdio server")
    parser.add_argument("--projects-dir", default=None)
    parser.add_argument("--comfyui", default="http://127.0.0.1:8088")
    parser.add_argument("--headless", action="store_true", help="Always execute headless without forwarding to desktop daemon")
    parser.add_argument("--no-hil-gates", action="store_true", help="Disable automatic MCP runtime HIL confirmation gate enforcement")
    args = parser.parse_args(argv)
    asyncio.run(_main_async(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
