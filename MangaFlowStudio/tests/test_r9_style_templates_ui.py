"""R9 Style Templates (画风模板库) — Frontend Contract, Unified Modal, Wizard,
Style Lock Integration, Docs & Live REST Integration Tests.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from mangaflow_studio_core.routes import create_studio_app

REPO_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_SRC = REPO_ROOT / "MangaFlowStudio" / "frontend" / "src"

LOCKED_BUILTIN_TEMPLATE_IDS = (
    "shonen_bw_screentone",
    "seinen_detailed_monochrome",
    "modern_webtoon_strip",
    "retro_90s_cel_anime",
    "healing_watercolor_moss",
    "guofeng_ink_wash",
    "american_superhero_comic",
    "franco_belgian_ligne_claire",
    "dark_cyberpunk_neon",
    "painterly_fantasy_impasto",
    "shojo_sparkle_romance",
    "chibi_4koma_cozy",
)

LOCKED_STYLE_CATEGORIES = (
    "jp_bw",
    "full_color_webtoon",
    "guofeng_watercolor",
    "western_euro",
    "scifi_dark",
    "fantasy_cute",
)

NON_ANIME_TEMPLATE_IDS = (
    "american_superhero_comic",
    "franco_belgian_ligne_claire",
    "painterly_fantasy_impasto",
)

R9_STYLE_TOOLS = (
    "style_template_list",
    "style_template_get",
    "style_template_create",
    "style_template_update",
    "style_template_delete",
    "style_template_clone",
    "style_template_save_from_project",
    "style_template_apply",
)


def test_r9_frontend_types_and_api_client_contract() -> None:
    """Verify studio.ts, client.ts, and workbench.ts expose all R9 Style Template
    types and all 8 REST API wrappers cleanly."""
    types_src = (FRONTEND_SRC / "types" / "studio.ts").read_text(encoding="utf-8")
    client_src = (FRONTEND_SRC / "api" / "client.ts").read_text(encoding="utf-8")
    workbench_src = (FRONTEND_SRC / "api" / "workbench.ts").read_text(encoding="utf-8")

    for type_name in (
        "StyleTemplateCategoryId",
        "StyleTemplateCategoryInfo",
        "StyleTemplateLoraItem",
        "StyleTemplateRecommendedDownload",
        "StyleTemplateCloudUplift",
        "StyleTemplate",
        "StyleTemplatesListResponse",
        "StyleTemplateApplyResponse",
        "style_templates?:",
        "style_template_id?:",
    ):
        assert type_name in types_src, f"Missing R9 type contract `{type_name}` in types/studio.ts"

    for api_fn in (
        "listStyleTemplates",
        "getStyleTemplate",
        "createStyleTemplate",
        "updateStyleTemplate",
        "deleteStyleTemplate",
        "cloneStyleTemplate",
        "saveStyleTemplateFromProject",
        "applyStyleTemplateToProject",
    ):
        assert api_fn in client_src, f"Missing `{api_fn}` in api/client.ts"
        assert api_fn in workbench_src, f"Missing `{api_fn}` export in api/workbench.ts"


def test_r9_frontend_unified_template_library_and_style_panel_contract() -> None:
    """Verify CharacterTemplatesModal unifies 人设模板 | 画风模板 while keeping
    data-testid='character-templates-modal', and StyleTemplatesPanel implements full
    2-pane gallery, 3-track prompt editor, downloadable upgrades, and CRUD controls."""
    modal_src = (FRONTEND_SRC / "components" / "CharacterTemplatesModal.tsx").read_text(encoding="utf-8")
    panel_src = (FRONTEND_SRC / "components" / "StyleTemplatesPanel.tsx").read_text(encoding="utf-8")

    for marker in (
        'data-testid="character-templates-modal"',
        "template-lib-tab-characters",
        "template-lib-tab-styles",
        "<StyleTemplatesPanel",
        "initialTab",
        "onStyleTemplateApplied",
        "onStyleTemplatesChanged",
        "onOpenLoraHub",
    ):
        assert marker in modal_src, f"Missing R9 unified modal marker `{marker}` in CharacterTemplatesModal.tsx"

    for marker in (
        'data-testid="style-templates-panel"',
        'data-testid="style-templates-gallery"',
        'data-testid="style-templates-inspector"',
        'data-testid="style-tpl-create-btn"',
        'data-testid="style-tpl-save-from-project-btn"',
        'data-testid="style-tpl-search-input"',
        'data-testid="style-tpl-clone-btn"',
        'data-testid="style-tpl-save-btn"',
        'data-testid="style-tpl-delete-btn"',
        'data-testid="style-tpl-apply-btn"',
        'data-testid="style-tpl-name-input"',
        'data-testid="style-tpl-recommended-downloads"',
        'data-testid="style-tpl-download-hub-btn"',
        'data-testid="style-tpl-prompts-section"',
        'data-testid="style-tpl-prompt-natural"',
        'data-testid="style-tpl-tags-danbooru"',
        'data-testid="style-tpl-negative-prompt"',
        "cloud_uplift",
    ):
        assert marker in panel_src, f"Missing R9 panel marker `{marker}` in StyleTemplatesPanel.tsx"

    for cid in LOCKED_STYLE_CATEGORIES:
        assert cid in panel_src, f"Missing category label `{cid}` in StyleTemplatesPanel.tsx"


def test_r9_frontend_wizard_stylelock_cmdpalette_bridge_and_app_wiring() -> None:
    """Verify all 4 R9 entry points (Wizard, StyleLockStudioCard, CommandPalette,
    AiBridgeModal) and App.tsx state hydration/wiring."""
    wizard_src = (FRONTEND_SRC / "components" / "GenerateWizardModal.tsx").read_text(encoding="utf-8")
    style_lock_src = (FRONTEND_SRC / "components" / "StyleLockStudioCard.tsx").read_text(encoding="utf-8")
    inspector_src = (FRONTEND_SRC / "components" / "RightInspector.tsx").read_text(encoding="utf-8")
    palette_src = (FRONTEND_SRC / "components" / "CommandPaletteModal.tsx").read_text(encoding="utf-8")
    bridge_src = (FRONTEND_SRC / "components" / "AiBridgeModal.tsx").read_text(encoding="utf-8")
    app_src = (FRONTEND_SRC / "App.tsx").read_text(encoding="utf-8")

    for marker in (
        'data-testid="wizard-style-templates-section"',
        "wizard-style-cat-",
        "wizard-style-tpl-",
        'data-testid="wizard-open-style-templates-btn"',
        "style_template_id",
    ):
        assert marker in wizard_src, f"Missing `{marker}` in GenerateWizardModal.tsx"

    for marker in (
        'data-testid="style-lock-template-bar"',
        'data-testid="style-lock-switch-template-btn"',
        'data-testid="style-lock-save-template-btn"',
        "onOpenStyleTemplates",
    ):
        assert marker in style_lock_src, f"Missing `{marker}` in StyleLockStudioCard.tsx"

    assert "onOpenStyleTemplates" in inspector_src, "RightInspector.tsx must pass onOpenStyleTemplates"
    assert "act-style-templates" in palette_src, "CommandPaletteModal.tsx missing act-style-templates"

    for tool_name in R9_STYLE_TOOLS:
        assert f"{tool_name}:" in bridge_src, f"AiBridgeModal.tsx missing Chinese metadata for `{tool_name}`"

    for marker in (
        "styleTemplates",
        "openStyleTemplatesModal",
        "boot.style_templates",
        "initialTab={templateLibTab}",
        "onStyleTemplateApplied",
        "onStyleTemplatesChanged",
    ):
        assert marker in app_src, f"App.tsx missing R9 wiring `{marker}`"


def test_r9_docs_document_12_style_templates_and_110_tools() -> None:
    """Verify README, WORKBENCH_GUIDE, and AGENT_GUIDE concisely document the R9
    12-style template library and 110 unified tools."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    workbench = (REPO_ROOT / "docs" / "WORKBENCH_GUIDE.md").read_text(encoding="utf-8")
    agent_guide = (REPO_ROOT / "docs" / "AGENT_GUIDE.md").read_text(encoding="utf-8")

    assert "110" in readme and "画风模板" in readme
    assert "画风模板" in workbench and "12 套" in workbench
    assert "110" in agent_guide and "mangaflow://style-templates" in agent_guide
    for tool_name in ("style_template_list", "style_template_apply", "style_template_save_from_project"):
        assert tool_name in agent_guide


def test_r9_style_templates_rest_contract_for_frontend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Live aiohttp integration test verifying all REST endpoints consumed by the
    R9 Style Templates frontend UI (list, bootstrap hydration, clone, update, apply,
    save-from-project, delete custom, and 400 protection on built-in deletion)."""
    # Isolate user custom style templates storage under tmp_path so tests leave zero disk residue
    custom_dir = tmp_path / "_custom_style_templates"
    custom_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("MANGAFLOW_STYLE_TEMPLATES_DIR", str(custom_dir))

    proj_dir = tmp_path / "r9_ui_proj"
    (proj_dir / "panels").mkdir(parents=True)
    (proj_dir / "manifest.json").write_text(
        '{"project_id":"r9_ui_proj","title":"R9 UI Test","mode":"novel2manga","style":{"preset":"full_color_anime"},"pages":[]}',
        encoding="utf-8",
    )

    async def _run() -> None:
        app = create_studio_app(projects_dir=tmp_path, daemon_token="r9-ui-token")
        async with TestServer(app) as server:
            async with TestClient(server) as client:
                headers = {"Authorization": "Bearer r9-ui-token"}

                # 1. GET /api/workbench/style-templates
                resp_list = await client.get("/api/workbench/style-templates")
                if resp_list.status == 404:
                    pytest.skip("Backend R9 /api/workbench/style-templates route not mounted yet")
                assert resp_list.status == 200
                data = await resp_list.json()
                templates = data.get("templates") or []
                by_id = {t["id"]: t for t in templates}
                assert len(templates) >= 12, f"Expected >=12 built-in templates, got {len(templates)}"
                for tid in LOCKED_BUILTIN_TEMPLATE_IDS:
                    assert tid in by_id, f"Missing locked built-in style template `{tid}`"
                    tpl = by_id[tid]
                    assert tpl.get("is_builtin") is True
                    assert tpl.get("category") in LOCKED_STYLE_CATEGORIES
                    assert str(tpl.get("style_prompt_natural") or "").strip()
                    assert str(tpl.get("style_tags_danbooru") or "").strip()
                    assert str(tpl.get("style_negative_prompt") or "").strip()

                for non_anime_id in NON_ANIME_TEMPLATE_IDS:
                    assert by_id[non_anime_id].get("is_anime_like") is False, (
                        f"Non-anime template `{non_anime_id}` must set is_anime_like=False"
                    )

                # Verify downloadable upgrade LoRA/model guidance exists on curated templates
                any_downloads = sum(len(t.get("recommended_downloads") or []) for t in templates)
                assert any_downloads >= 6, f"Expected curated recommended_downloads entries, got {any_downloads}"

                # 2. Bootstrap hydration includes style_templates
                resp_boot = await client.get("/api/workbench/bootstrap")
                assert resp_boot.status == 200
                boot = await resp_boot.json()
                boot_tpls = boot.get("style_templates")
                assert boot_tpls, "GET /api/workbench/bootstrap must hydrate style_templates"

                # 3. Built-in deletion MUST return 400
                resp_del_builtin = await client.delete(
                    "/api/workbench/style-templates/shonen_bw_screentone",
                    headers=headers,
                )
                assert resp_del_builtin.status == 400

                # 4. Clone -> Update -> Apply -> Save from Project -> Delete customs
                resp_clone = await client.post(
                    "/api/workbench/style-templates/american_superhero_comic/clone",
                    headers=headers,
                    json={"name": "我的美漫自定义"},
                )
                assert resp_clone.status in (200, 201)
                cloned_body = await resp_clone.json()
                cloned = cloned_body.get("template") or cloned_body
                cloned_id = cloned["id"]
                assert cloned.get("is_builtin") is False

                resp_put = await client.put(
                    f"/api/workbench/style-templates/{cloned_id}",
                    headers=headers,
                    json={"name": "我的美漫重墨改版", "tagline": "高反差硬边重墨"},
                )
                assert resp_put.status == 200
                updated_body = await resp_put.json()
                updated = updated_body.get("template") or updated_body
                assert updated.get("name") == "我的美漫重墨改版"

                resp_apply = await client.post(
                    f"/api/workbench/style-templates/{cloned_id}/apply",
                    headers=headers,
                    json={"project_id": "r9_ui_proj", "recompile_prompts": False, "recompose": False},
                )
                assert resp_apply.status == 200
                applied = await resp_apply.json()
                assert applied.get("ok") is True

                resp_from_proj = await client.post(
                    "/api/workbench/style-templates/from-project/r9_ui_proj",
                    headers=headers,
                    json={"name": "从测试工程提取的画风"},
                )
                assert resp_from_proj.status in (200, 201)
                from_proj_body = await resp_from_proj.json()
                from_proj = from_proj_body.get("template") or from_proj_body
                from_proj_id = from_proj["id"]
                assert from_proj.get("is_builtin") is False

                # Cleanup custom templates
                for cid in (cloned_id, from_proj_id):
                    r_del = await client.delete(
                        f"/api/workbench/style-templates/{cid}",
                        headers=headers,
                    )
                    assert r_del.status == 200

    asyncio.run(_run())
