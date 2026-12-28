"""R7 Human-in-the-Loop (HIL) Confirmation Gates — Frontend Wizard, Paused-Gate Banner,
Consultative Genre Recommendations & Copyable Agent Template UI Contract Tests.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from mangaflow_studio_core.routes import create_studio_app

REPO_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_SRC = REPO_ROOT / "MangaFlowStudio" / "frontend" / "src"

CANONICAL_GATES = (
    "gate_1_scope",
    "gate_2_style_model_lora",
    "gate_3_bible",
    "gate_4_references",
    "gate_5_storyboard",
    "gate_6_page1_anchor",
)


def test_r7_frontend_wizard_hil_preflight_and_genre_recommendations_contract() -> None:
    """Verify GenerateWizardModal implements the R7 pre-flight confirmation summary,
    consultative genre->model/LoRA/style recommendation chips & card, execution mode
    toggle (confirm vs auto_approve), and passes `workflow_gates` on launch."""
    wizard_src = (FRONTEND_SRC / "components" / "GenerateWizardModal.tsx").read_text(encoding="utf-8")
    gates_util_src = (FRONTEND_SRC / "utils" / "workflowGates.ts").read_text(encoding="utf-8")

    for testid in (
        "wizard-hil-gates-section",
        "wizard-preflight-summary",
        "wizard-preflight-tweak-btn",
        "wizard-genre-reco-bar",
        "wizard-genre-reco-card",
        "wizard-gate-mode-confirm",
        "wizard-gate-mode-auto",
        "wizard-gate-checkbox-${gateId}",
        "workflow_gates:",
        "auto_approve: hilAutoApprove",
        "pause_at_gates:",
        "confirmed_gates:",
    ):
        assert testid in wizard_src, f"Missing R7 wizard contract marker `{testid}` in GenerateWizardModal.tsx"

    for gid in CANONICAL_GATES:
        assert gid in gates_util_src, f"Missing canonical gate `{gid}` in workflowGates.ts"

    # Verify consultative genre recommendations cover both Novel and Redraw modes with LoRA explanations
    for genre_id in (
        "healing_scifi_watercolor",
        "urban_romance_webtoon",
        "wuxia_xianxia_fantasy",
        "shonen_action_bw",
        "cyberpunk_mystery_seinen",
        "redraw_webcomic_to_anime",
        "redraw_bw_to_color",
    ):
        assert genre_id in gates_util_src, f"Missing consultative genre recommendation `{genre_id}`"


def test_r7_frontend_paused_gate_banner_and_agent_template_modal_contract() -> None:
    """Verify LiveProgressDrawer handles `workflow_gate_paused` SSE + paused-gate banner
    actions and AiBridgeModal exposes the live 1-click copyable Agent Interaction Template."""
    drawer_src = (FRONTEND_SRC / "components" / "LiveProgressDrawer.tsx").read_text(encoding="utf-8")
    bridge_src = (FRONTEND_SRC / "components" / "AiBridgeModal.tsx").read_text(encoding="utf-8")
    client_src = (FRONTEND_SRC / "api" / "client.ts").read_text(encoding="utf-8")
    workbench_src = (FRONTEND_SRC / "api" / "workbench.ts").read_text(encoding="utf-8")

    for token in (
        "workflow_gate_paused",
        "live-paused-gate-banner",
        "gate-jump-review-btn",
        "gate-confirm-continue-btn",
        "gate-auto-approve-rest-btn",
        "updateProjectWorkflowGates",
        "getProjectWorkflowGates",
    ):
        assert token in drawer_src, f"Missing R7 paused-gate contract marker `{token}` in LiveProgressDrawer.tsx"

    for token in (
        "agent-workflow-template-card",
        "agent-zero-copy-banner",
        "copy-agent-template-btn",
        "agent-template-preview",
        "agent-guide-mode-novel",
        "agent-guide-mode-redraw",
        "agent-genre-reco-summary",
        "getWorkflowGuide",
        "mangaflow://workflow/guide",
    ):
        assert token in bridge_src, f"Missing R7/R8 Agent Template contract marker `{token}` in AiBridgeModal.tsx"

    for api_name in ("getWorkflowGuide", "getProjectWorkflowGates", "updateProjectWorkflowGates"):
        assert api_name in client_src, f"Missing `{api_name}` in api/client.ts"
        assert api_name in workbench_src, f"Missing `{api_name}` export in api/workbench.ts"


def test_r8_zero_copy_autoloaded_workspace_rules_and_skill() -> None:
    """Verify Layer 2 native auto-loaded Agent rules & skills exist with valid headers and
    consistent consultative HIL 6-gate directives across Antigravity, Claude, Cursor & Open Agent Skills."""
    skill_md = REPO_ROOT / ".agents" / "skills" / "mangaflow-director" / "SKILL.md"
    gemini_md = REPO_ROOT / "GEMINI.md"
    claude_md = REPO_ROOT / "CLAUDE.md"
    cursor_mdc = REPO_ROOT / ".cursor" / "rules" / "mangaflow-hil-workflow.mdc"

    for p in (skill_md, gemini_md, claude_md, cursor_mdc):
        assert p.is_file(), f"Missing R8 auto-loaded rule/skill file: {p}"
        txt = p.read_text(encoding="utf-8")
        assert "无需确认" in txt and "auto_approve" in txt, f"Bypass rule missing in {p.name}"
        assert "workflow_guide" in txt and "workflow_gate_confirm" in txt, f"MCP/CLI tools missing in {p.name}"
        for gid in ("gate_1_scope", "gate_2_style_model_lora", "gate_3_bible", "gate_4_references", "gate_6_page1_anchor"):
            assert gid in txt, f"Canonical gate {gid} missing in {p.name}"

    skill_txt = skill_md.read_text(encoding="utf-8")
    assert skill_txt.startswith("---\n") and "name: mangaflow-director" in skill_txt and "description:" in skill_txt
    assert "../../../docs/AGENT_WORKFLOW_TEMPLATE.md" in skill_txt

    cursor_txt = cursor_mdc.read_text(encoding="utf-8")
    assert cursor_txt.startswith("---\n") and "alwaysApply: true" in cursor_txt and "description:" in cursor_txt


def test_r7_workflow_guide_and_gates_rest_contract_for_frontend(tmp_path: Path) -> None:
    """Verify the live aiohttp backend routes consumed by GenerateWizardModal, LiveProgressDrawer,
    and AiBridgeModal match the exact R7 JSON contract."""
    proj_dir = tmp_path / "r7_ui_proj"
    (proj_dir / "panels").mkdir(parents=True)
    (proj_dir / "manifest.json").write_text(
        '{"project_id":"r7_ui_proj","title":"R7 UI Test","mode":"novel2manga","pages":[]}',
        encoding="utf-8",
    )

    async def _run() -> None:
        app = create_studio_app(projects_dir=tmp_path, daemon_token="r7-ui-token")
        async with TestServer(app) as server:
            async with TestClient(server) as client:
                headers = {"Authorization": "Bearer r7-ui-token"}

                # 1. GET /api/workbench/workflow/guide
                resp_guide = await client.get("/api/workbench/workflow/guide?mode=all&pages=4")
                if resp_guide.status == 404:
                    pytest.skip("Backend R7 workflow/guide route not mounted yet")
                assert resp_guide.status == 200
                guide = await resp_guide.json()
                assert guide.get("ok") is True
                assert guide.get("version") == "2.1"
                assert guide.get("default_policy") == "confirm_at_gates_unless_user_explicitly_opts_out"
                assert isinstance(guide.get("bypass_phrases"), list) and len(guide["bypass_phrases"]) >= 2
                assert "novel2manga" in guide.get("workflows", {})
                assert "manga2manga" in guide.get("workflows", {})
                novel_gate_ids = [g["id"] for g in guide["workflows"]["novel2manga"]["gates"]]
                for gid in CANONICAL_GATES:
                    assert gid in novel_gate_ids, f"Guide missing canonical gate {gid}"
                tpl_md = str(guide.get("agent_prompt_template_md") or "")
                assert len(tpl_md) > 120 and "无需确认" in tpl_md

                # 2. GET / POST /api/workbench/projects/{id}/workflow/gates
                resp_get = await client.get("/api/workbench/projects/r7_ui_proj/workflow/gates")
                assert resp_get.status == 200
                g0 = await resp_get.json()
                assert g0.get("project_id") == "r7_ui_proj"
                assert "pause_at_gates" in g0 and "confirmed_gates" in g0 and "awaiting_gate" in g0

                resp_post = await client.post(
                    "/api/workbench/projects/r7_ui_proj/workflow/gates",
                    headers=headers,
                    json={
                        "auto_approve": False,
                        "pause_at_gates": ["gate_3_bible", "gate_4_references"],
                        "confirm_gate": "gate_3_bible",
                    },
                )
                assert resp_post.status == 200
                g1 = await resp_post.json()
                assert g1.get("ok") is True
                assert "gate_3_bible" in (g1.get("confirmed_gates") or [])

                # 3. Auto-approve switch clears pauses
                resp_auto = await client.post(
                    "/api/workbench/projects/r7_ui_proj/workflow/gates",
                    headers=headers,
                    json={"auto_approve": True, "pause_at_gates": []},
                )
                assert resp_auto.status == 200
                g2 = await resp_auto.json()
                assert g2.get("auto_approve") is True

    asyncio.run(_run())
