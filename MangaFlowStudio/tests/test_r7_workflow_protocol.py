"""R7 Automated Tests: Human-in-the-Loop (HIL) Confirmation Gates, Consultative Recommendations & Pause/Resume Lifecycle."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp.test_utils import TestServer
from PIL import Image

from mangaflow_studio_core.commands import COMMAND_SPECS, DaemonOrHeadlessClient, WorkbenchCommandBus
from mangaflow_studio_core.event_bus import WorkbenchEventHub
from mangaflow_studio_core.job_manager import WorkbenchJobManager
from mangaflow_studio_core.mcp_server import MangaFlowMCPServer
from mangaflow_studio_core.routes import create_studio_app
from mangaflow_studio_core.workflow_protocol import (
    ALL_GATE_IDS,
    PAUSABLE_GATE_IDS,
    build_genre_recommendations,
    build_workflow_guide,
    load_project_workflow_gates,
    update_project_workflow_gates,
)


def _make_dummy_png_bytes(color: tuple[int, int, int] = (220, 195, 170)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), color).save(buf, format="PNG")
    return buf.getvalue()


def test_workflow_guide_contract_and_consultative_recommendations() -> None:
    """Verify canonical 6-gate guide, page-6 threshold, consultative rules, and genre->model/LoRA matrix."""
    guide_4 = build_workflow_guide(mode="all", pages=4, installed_loras=[])
    assert guide_4["ok"] is True
    assert guide_4["version"] == "2.1"
    assert guide_4["default_policy"] == "confirm_at_gates_unless_user_explicitly_opts_out"
    assert "无需确认" in guide_4["bypass_phrases"]
    assert "全自动" in guide_4["bypass_phrases"]
    assert "auto_approve" in guide_4["bypass_phrases"]
    assert len(guide_4["consultative_rules"]) >= 3
    assert any("空白表单" in r for r in guide_4["consultative_rules"])

    # Both workflows present with all 6 canonical gates
    assert set(guide_4["workflows"].keys()) == {"novel2manga", "manga2manga"}
    for wf_mode in ("novel2manga", "manga2manga"):
        wf = guide_4["workflows"][wf_mode]
        gate_ids = [g["id"] for g in wf["gates"]]
        assert tuple(gate_ids) == ALL_GATE_IDS
        assert "gate_6_page1_anchor" not in wf["default_pause_gates"]

    # pages >= 6 automatically recommends gate_6_page1_anchor
    guide_8 = build_workflow_guide(mode="all", pages=8, installed_loras=[])
    for wf_mode in ("novel2manga", "manga2manga"):
        wf = guide_8["workflows"][wf_mode]
        assert "gate_6_page1_anchor" in wf["default_pause_gates"]
        g6 = next(g for g in wf["gates"] if g["id"] == "gate_6_page1_anchor")
        assert g6["default_enabled"] is True
        assert g6["default_pause"] is True

    # Genre recommendations matrix covers all 7 curated genres + local LoRA enrichment
    fake_local_loras = [
        r"MOSS\Style\MOSS-Image-Anime-LoRA.safetensors",
        r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors",
    ]
    guide_enriched = build_workflow_guide(mode="all", pages=4, installed_loras=fake_local_loras)
    recs = guide_enriched["genre_recommendations"]
    rec_ids = {r["genre_id"] for r in recs}
    expected_genres = {
        "healing_scifi_watercolor",
        "urban_romance_webtoon",
        "wuxia_xianxia_fantasy",
        "shonen_action_bw",
        "cyberpunk_mystery_seinen",
        "redraw_webcomic_to_anime",
        "redraw_bw_to_color",
    }
    assert expected_genres.issubset(rec_ids)
    assert guide_enriched["detected_local_loras_count"] == 2

    for rec in recs:
        for req_field in (
            "genre_id",
            "mode",
            "label",
            "recommended_preset",
            "architecture",
            "model",
            "loras",
            "expected_visual_effect",
            "best_for_examples",
            "alternative_choice",
        ):
            assert req_field in rec, f"Missing {req_field} on {rec.get('genre_id')}"
        for lora in rec["loras"]:
            assert "name" in lora and "weight" in lora and "purpose" in lora

    healing = next(r for r in recs if r["genre_id"] == "healing_scifi_watercolor")
    anime_lora = next(l for l in healing["loras"] if "Anime-LoRA" in l["name"])
    wc_lora = next(l for l in healing["loras"] if "Watercolor" in l["name"])
    assert anime_lora["installed"] is True
    assert wc_lora["installed"] is False

    # Mode filtering narrows workflows & genre_recommendations
    redraw_only = build_workflow_guide(mode="manga2manga", pages=4, installed_loras=[])
    assert list(redraw_only["workflows"].keys()) == ["manga2manga"]
    assert all(r["mode"] == "manga2manga" for r in redraw_only["genre_recommendations"])
    assert len(build_genre_recommendations(mode="novel2manga", installed_loras=[])) == 5

    # Agent prompt template includes concrete filled-in examples & consultative A/B guidance
    md = guide_4["agent_prompt_template_md"]
    assert "方案 A" in md and "方案 B" in md
    assert "healing_watercolor_moss" in md
    assert "Emotional_Watercolor_Moss" in md
    assert "webcomic_to_anime_color" in md
    assert "gate_3_bible" in md and "gate_6_page1_anchor" in md
    assert "无需确认" in md


def test_mcp_server_instructions_resource_and_tools(tmp_path: Path) -> None:
    """Verify MCP initialize.instructions, mangaflow://workflow/guide resource, and 102 tools with HIL hints."""

    async def _run() -> None:
        client = DaemonOrHeadlessClient(projects_dir=tmp_path, force_headless=True, origin="ai")
        server = MangaFlowMCPServer(client)
        try:
            init_resp = await server.handle_message(
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
            )
            assert init_resp is not None and "result" in init_resp
            instructions = init_resp["result"].get("instructions", "")
            assert "mangaflow://workflow/guide" in instructions
            assert "无需确认" in instructions
            assert "genre_recommendations" in instructions
            assert "blank form" in instructions.lower()

            res_list = await server.handle_message(
                {"jsonrpc": "2.0", "id": 2, "method": "resources/list", "params": {}}
            )
            uris = [r["uri"] for r in res_list["result"]["resources"]]
            assert "mangaflow://workflow/guide" in uris
            assert len(uris) == 4

            guide_res = await server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "resources/read",
                    "params": {"uri": "mangaflow://workflow/guide"},
                }
            )
            guide_data = json.loads(guide_res["result"]["contents"][0]["text"])
            assert guide_data["ok"] is True
            assert guide_data["version"] == "2.1"
            assert len(guide_data["genre_recommendations"]) >= 7

            tools_resp = await server.handle_message(
                {"jsonrpc": "2.0", "id": 4, "method": "tools/list", "params": {}}
            )
            tools = tools_resp["result"]["tools"]
            assert len(tools) == 102
            by_name = {t["name"]: t for t in tools}
            for new_tool in ("workflow_guide", "workflow_gate_status", "workflow_gate_confirm"):
                assert new_tool in by_name
            for hil_tool in ("project_create", "step_ref_generate", "novel_to_manga", "comic_to_manga", "project_continue_pages"):
                assert "HIL Protocol" in by_name[hil_tool]["description"]

            call_guide = await server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {"name": "workflow_guide", "arguments": {"mode": "novel2manga", "pages": 6}},
                }
            )
            assert call_guide["result"]["isError"] is False
            payload = json.loads(call_guide["result"]["content"][0]["text"])
            assert payload["result"]["ok"] is True
            assert "gate_6_page1_anchor" in payload["result"]["workflows"]["novel2manga"]["default_pause_gates"]
        finally:
            await client.close()

    asyncio.run(_run())


def test_rest_and_command_bus_workflow_guide_and_gates(tmp_path: Path) -> None:
    """Verify REST endpoints (/api/workbench/workflow/guide, /workflow/gates + aliases) and Command Bus parity."""

    async def _run() -> None:
        app = create_studio_app(projects_dir=tmp_path)
        async with TestServer(app) as server:
            base = str(server.make_url("")).rstrip("/")
            async with aiohttp.ClientSession() as session:
                # 1. GET /api/workbench/workflow/guide & /api/workflow/guide alias
                async with session.get(f"{base}/api/workbench/workflow/guide?mode=novel2manga&pages=8") as r:
                    assert r.status == 200
                    g = await r.json()
                assert g["ok"] is True and g["version"] == "2.1"
                assert "gate_6_page1_anchor" in g["workflows"]["novel2manga"]["default_pause_gates"]
                assert len(g["genre_recommendations"]) == 5

                async with session.get(f"{base}/api/workflow/guide?mode=manga2manga&pages=4") as r:
                    assert r.status == 200
                    g_alias = await r.json()
                assert list(g_alias["workflows"].keys()) == ["manga2manga"]
                assert len(g_alias["genre_recommendations"]) == 2

                # 2. Create project with explicit workflow_gates
                async with session.post(
                    f"{base}/api/workbench/projects",
                    json={
                        "title": "HIL Gate Test",
                        "project_id": "hil_rest_demo",
                        "mode": "novel2manga",
                        "source_story": "雨夜的电车缓缓停靠在旧钟表街。",
                        "workflow_gates": {
                            "auto_approve": False,
                            "pause_at_gates": ["gate_3_bible", "gate_6_page1_anchor"],
                        },
                    },
                ) as r:
                    assert r.status in (200, 201)
                    created = await r.json()
                assert created["project_id"] == "hil_rest_demo"

                # 3. GET /api/workbench/projects/{id}/workflow/gates & alias
                async with session.get(f"{base}/api/workbench/projects/hil_rest_demo/workflow/gates") as r:
                    assert r.status == 200
                    st = await r.json()
                assert st["ok"] is True
                assert st["auto_approve"] is False
                assert st["pause_at_gates"] == ["gate_3_bible", "gate_6_page1_anchor"]
                assert st["pending_gates"] == ["gate_3_bible", "gate_6_page1_anchor"]
                assert st["next_gate"] == "gate_3_bible"

                async with session.get(f"{base}/api/projects/hil_rest_demo/workflow/gates") as r:
                    assert r.status == 200
                    st_alias = await r.json()
                assert st_alias["next_gate"] == "gate_3_bible"

                # 4. POST confirm_gate via REST
                async with session.post(
                    f"{base}/api/workbench/projects/hil_rest_demo/workflow/gates",
                    json={"confirm_gate": "gate_3_bible", "note": "人设与场景确认通过"},
                ) as r:
                    assert r.status == 200
                    st2 = await r.json()
                assert st2["confirmed_gates"] == ["gate_3_bible"]
                assert st2["pending_gates"] == ["gate_6_page1_anchor"]
                assert st2["next_gate"] == "gate_6_page1_anchor"
                assert st2["notes"]["gate_3_bible"] == "人设与场景确认通过"

                # 5. Invalid gate ID returns 400
                async with session.post(
                    f"{base}/api/projects/hil_rest_demo/workflow/gates",
                    json={"confirm_gate": "gate_999_invalid"},
                ) as r:
                    assert r.status == 400

                # 6. Command Bus invoke parity (workflow_gate_status & workflow_gate_confirm)
                async with session.post(
                    f"{base}/api/workbench/tools/invoke",
                    json={"name": "workflow_gate_status", "arguments": {"project_id": "hil_rest_demo"}},
                ) as r:
                    assert r.status == 200
                    bus_st = (await r.json())["result"]
                assert bus_st["next_gate"] == "gate_6_page1_anchor"

                async with session.post(
                    f"{base}/api/workbench/tools/invoke",
                    json={
                        "name": "workflow_gate_confirm",
                        "arguments": {
                            "project_id": "hil_rest_demo",
                            "confirm_gate": "gate_6_page1_anchor",
                            "note": "试片锚点满意",
                        },
                    },
                ) as r:
                    assert r.status == 200
                    bus_done = (await r.json())["result"]
                assert bus_done["pending_gates"] == []
                assert bus_done["next_gate"] is None
                assert set(bus_done["confirmed_gates"]) == {"gate_3_bible", "gate_6_page1_anchor"}

    asyncio.run(_run())


def test_pipeline_pause_confirm_resume_and_backward_compat(tmp_path: Path, monkeypatch: Any) -> None:
    """End-to-end mocked pipeline test for pause -> confirm -> resume + 100% backward compatibility."""

    async def _run() -> None:
        jm = WorkbenchJobManager(tmp_path, "http://127.0.0.1:8088")
        rendered_panels: list[str] = []
        dummy_png = _make_dummy_png_bytes()

        async def _fake_render_comfy(
            self: WorkbenchJobManager,
            job_id: str,
            session: Any,
            comfy_url: str,
            panel_params: dict[str, Any],
            src_bytes: bytes | None,
            redraw_layout_mode: str,
            on_step: Any,
        ) -> tuple[bytes, int]:
            rendered_panels.append(str(panel_params.get("panel_id") or ""))
            return dummy_png, 12345

        async def _fake_quality_gate(self: WorkbenchJobManager, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {"ok": True, "repaired_panels": []}

        async def _fake_finalize(self: WorkbenchJobManager, job_id: str, work_dir: Path) -> None:
            job = self.jobs[job_id]
            job["status"] = "done"
            job["stage"] = "done"
            job["overall_pct"] = 100
            self._emit(job_id, "job_completed", {"status": "done", "overall_pct": 100})

        monkeypatch.setattr(WorkbenchJobManager, "_render_comfy_panel", _fake_render_comfy)
        monkeypatch.setattr(WorkbenchJobManager, "_run_auto_quality_gate", _fake_quality_gate)
        monkeypatch.setattr(WorkbenchJobManager, "_finalize_compose", _fake_finalize)

        story = (
            "雨夜的电车缓缓驶过海风大桥。修表学徒林川靠在窗边，忽然听见金属轻响。\n"
            "一位穿着米白连衣裙的少女机器人正紧紧握着泛黄车票，眼里的淡蓝微光逐渐暗淡。\n"
            "林川立刻跨步扶住她，展开车票背面，看到了祖父留下的熟悉笔迹。\n"
            "「别怕，今晚我就把你的发条修好。」他背起少女走进雨夜，钟表铺暖黄台灯重新亮起。"
        )

        async with aiohttp.ClientSession() as session:
            # --- Case A: Pause at gate_3_bible -> confirm -> draw Page 1 -> pause at gate_6_page1_anchor -> confirm -> finish Page 2 ---
            job1 = jm.start_job(
                session,
                {
                    "mode": "novel2manga",
                    "title": "HIL Pause Resume Demo",
                    "project_id": "hil_pause_resume",
                    "story": story,
                    "pages": 2,
                    "planner_mode": "offline",
                    "auto_visual_qa": False,
                    "auto_quality_gate": False,
                    "workflow_gates": {
                        "auto_approve": False,
                        "pause_at_gates": ["gate_3_bible", "gate_6_page1_anchor"],
                    },
                },
            )
            t1 = jm._tasks.get(job1["id"])
            if t1 is not None:
                await t1

            assert job1["status"] == "paused"
            assert job1["phase"] == "awaiting_confirmation"
            assert job1["awaiting_gate"] == "gate_3_bible"
            assert rendered_panels == []
            assert any(e["event"] == "workflow_gate_paused" and e["data"]["gate_id"] == "gate_3_bible" for e in job1["events"])
            st_after_1 = load_project_workflow_gates(tmp_path, "hil_pause_resume")
            assert st_after_1["awaiting_gate"] == "gate_3_bible"

            # Confirm gate_3_bible and resume -> should render Page 1 ONLY then pause at gate_6_page1_anchor
            update_project_workflow_gates(tmp_path, "hil_pause_resume", {"confirm_gate": "gate_3_bible"})
            job2 = jm.start_continue_job(
                session,
                "hil_pause_resume",
                {"auto_visual_qa": False, "auto_quality_gate": False},
            )
            t2 = jm._tasks.get(job2["id"])
            if t2 is not None:
                await t2

            assert job2["status"] == "paused"
            assert job2["phase"] == "awaiting_confirmation"
            assert job2["awaiting_gate"] == "gate_6_page1_anchor"
            assert len(rendered_panels) > 0
            assert all(pid.startswith("p1_") for pid in rendered_panels), f"Expected only Page 1 panels, got {rendered_panels}"
            assert any(e["event"] == "workflow_gate_paused" and e["data"]["gate_id"] == "gate_6_page1_anchor" for e in job2["events"])

            # Confirm gate_6_page1_anchor and resume -> should render Page 2 panels and finish cleanly!
            update_project_workflow_gates(tmp_path, "hil_pause_resume", {"confirm_gate": "gate_6_page1_anchor"})
            job3 = jm.start_continue_job(
                session,
                "hil_pause_resume",
                {"auto_visual_qa": False, "auto_quality_gate": False},
            )
            t3 = jm._tasks.get(job3["id"])
            if t3 is not None:
                await t3

            assert job3["status"] == "done"
            assert any(pid.startswith("p2_") for pid in rendered_panels), f"Expected Page 2 panels after resume, got {rendered_panels}"

            # --- Case B: 100% Backward Compatibility (omitting workflow_gates -> never pauses!) ---
            rendered_panels.clear()
            job_compat = jm.start_job(
                session,
                {
                    "mode": "novel2manga",
                    "title": "Backward Compat Auto",
                    "project_id": "hil_backward_compat",
                    "story": story,
                    "pages": 2,
                    "planner_mode": "offline",
                    "auto_visual_qa": False,
                    "auto_quality_gate": False,
                },
            )
            tc = jm._tasks.get(job_compat["id"])
            if tc is not None:
                await tc
            assert job_compat["status"] == "done"
            assert job_compat.get("awaiting_gate") is None
            assert any(pid.startswith("p1_") for pid in rendered_panels)
            assert any(pid.startswith("p2_") for pid in rendered_panels)

            # --- Case C: Explicit auto_approve=True opt-out bypasses configured pause_at_gates ---
            rendered_panels.clear()
            job_optout = jm.start_job(
                session,
                {
                    "mode": "novel2manga",
                    "title": "Explicit Opt Out",
                    "project_id": "hil_optout",
                    "story": story,
                    "pages": 2,
                    "planner_mode": "offline",
                    "auto_visual_qa": False,
                    "auto_quality_gate": False,
                    "workflow_gates": {
                        "auto_approve": True,
                        "pause_at_gates": list(PAUSABLE_GATE_IDS),
                    },
                },
            )
            to = jm._tasks.get(job_optout["id"])
            if to is not None:
                await to
            assert job_optout["status"] == "done"
            assert any(pid.startswith("p2_") for pid in rendered_panels)

        jm.shutdown()

    asyncio.run(_run())
