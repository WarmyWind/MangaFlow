"""R9 Automated Tests: 12 Mainstream Style Templates, Custom CRUD, 3-Track Prompt & Multi-Arch LoRA Wiring."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import aiohttp
from aiohttp.test_utils import TestServer
from PIL import Image

from mangaflow.core.models import (
    CharacterBible,
    CharacterLayeredSlots,
    LocationBible,
    PageSpec,
    PanelRole,
    PanelSpec,
    ProjectManifest,
)
from mangaflow.core.styles import STYLE_PRESETS, build_style_spec
from mangaflow.director.prompt_compiler import (
    compile_character_sheet_prompt,
    compile_location_sheet_prompt,
    compile_moss_json_layout,
    compile_panel_prompts,
)
from mangaflow_studio_core import panel_ops, style_template_library as stl
from mangaflow_studio_core.commands import DaemonOrHeadlessClient
from mangaflow_studio_core.mcp_server import MangaFlowMCPServer
from mangaflow_studio_core.project_service import create_project, get_project_config
from mangaflow_studio_core.routes import create_studio_app
from mangaflow_studio_core.style_lock import apply_unified_consistency_guards, get_project_style_lock


def _make_png_bytes(color: tuple[int, int, int] = (180, 140, 210)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (256, 192), color).save(buf, format="PNG")
    return buf.getvalue()


def test_r9_all_12_builtin_style_templates_schema_and_readiness(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify all 12 built-in mainstream templates, 3-track prompts, non-anime locks, and local readiness."""
    monkeypatch.setattr(stl, "STYLE_TEMPLATES_DIR", tmp_path / "style_tpls")

    fake_loras = [
        r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors",
        r"MOSS\Style\Emotional_Watercolor_Moss.safetensors",
        r"MOSS\Style\Colorful_Line_Art_MOSS.safetensors",
        r"MOSS\Style\dayama_MOSS_LoKr_v2.safetensors",
        r"MOSS\Style\moss_context_detaile_tweaker_20261018_rank2.safetensors",
        r"Anima\画风\ClearAnime_softdetails_Anima.safetensors",
        r"Anima\画风\Nika_AnimeKawaii_Anima.safetensors",
    ]
    fake_models = [
        "moss_image_sft_int8_convrot.safetensors",
        "anima_aesthetic_v11.safetensors",
        "waiIllustriousSDXL_v170.safetensors",
    ]

    res = stl.list_style_templates(installed_loras=fake_loras, installed_models=fake_models)
    assert res["ok"] is True
    assert res["builtin_count"] == 12
    assert res["custom_count"] == 0
    assert len(res["categories"]) == 6

    expected_ids = {
        "shonen_bw_screentone",
        "seinen_detailed_monochrome",
        "healing_watercolor_moss",
        "modern_webtoon_strip",
        "guofeng_ink_wash",
        "retro_90s_cel_anime",
        "american_superhero_comic",
        "franco_belgian_ligne_claire",
        "dark_cyberpunk_neon",
        "painterly_fantasy_impasto",
        "shojo_sparkle_romance",
        "chibi_4koma_cozy",
    }
    by_id = {t["id"]: t for t in res["templates"]}
    assert set(by_id.keys()) == expected_ids

    non_anime_expected = {"american_superhero_comic", "franco_belgian_ligne_claire", "painterly_fantasy_impasto"}
    for tid, tpl in by_id.items():
        assert tpl["is_builtin"] is True and tpl["readonly"] is True
        assert tpl["base_style_preset"] in STYLE_PRESETS, f"Unknown base_style_preset on {tid}"
        assert tpl["style_prompt_natural"] and len(tpl["style_prompt_natural"]) >= 60
        assert tpl["style_tags_danbooru"] and len(tpl["style_tags_danbooru"]) >= 40
        assert tpl["style_negative_prompt"] and len(tpl["style_negative_prompt"]) >= 30
        # Zero pink-elephant negations inside Track A positive prose!
        nat_low = tpl["style_prompt_natural"].lower()
        for forbidden in ("no text", "no speech bubbles", "no 3d", "no color"):
            assert forbidden not in nat_low, f"Pink-elephant '{forbidden}' in {tid}.style_prompt_natural"
        assert tpl["is_anime_like"] is (tid not in non_anime_expected)
        assert tpl["model_installed"] is True
        assert tpl["readiness"] == "ready"
        assert all(l["installed"] is True for l in tpl["loras"])
        assert len(tpl["recommended_downloads"]) >= 2
        assert isinstance(tpl["cloud_uplift"], dict) and tpl["cloud_uplift"]["tier"] in ("A", "B", "C")
        assert set(tpl["lettering_fonts"].keys()) == {"speech_font", "narration_font", "sfx_font"}

    # Category & search filters
    west = stl.list_style_templates(category="western_euro", installed_loras=fake_loras, installed_models=fake_models)
    assert {t["id"] for t in west["templates"]} == {"american_superhero_comic", "franco_belgian_ligne_claire"}

    anima_only = stl.list_style_templates(architecture="anima", installed_loras=fake_loras, installed_models=fake_models)
    assert {t["id"] for t in anima_only["templates"]} == {
        "shonen_bw_screentone",
        "shojo_sparkle_romance",
        "chibi_4koma_cozy",
    }

    search_lc = stl.list_style_templates(search="清线", installed_loras=fake_loras, installed_models=fake_models)
    assert [t["id"] for t in search_lc["templates"]] == ["franco_belgian_ligne_claire"]


def test_r9_custom_crud_clone_readonly_and_save_from_project_strips_secrets(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify portable custom CRUD, built-in read-only guard, clone, preview upload, and zero secret leakage."""
    monkeypatch.setattr(stl, "STYLE_TEMPLATES_DIR", tmp_path / "style_tpls")
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()

    # Built-ins are strictly read-only
    for fn in (
        lambda: stl.update_style_template("healing_watercolor_moss", {"name": "hacked"}),
        lambda: stl.delete_style_template("healing_watercolor_moss"),
    ):
        try:
            fn()
            raise AssertionError("Expected ValueError for built-in mutation")
        except ValueError:
            pass

    # Create -> Get -> Update -> Preview -> Delete custom template
    created = stl.create_style_template(
        {
            "name": "复古港漫硬派手绘",
            "category": "western_euro",
            "architecture": "moss_image",
            "color_mode": "full_color",
            "is_anime_like": False,
            "style_prompt_natural": "Hong Kong martial arts hand-painted comic illustration with heroic brushwork",
            "style_tags_danbooru": "hong kong comic, bold ink, painted watercolor martial arts",
            "style_negative_prompt": "chibi, moe, plastic 3d",
            "loras": [{"name": r"MOSS\Style\dayama_MOSS_LoKr_v2.safetensors", "strength": 0.44, "enabled": True}],
        }
    )
    assert created["is_builtin"] is False and created["readonly"] is False
    cid = created["id"]

    updated = stl.update_style_template(cid, {"steps": 30, "tags": ["港漫", "武侠"]})
    assert updated["steps"] == 30
    assert "港漫" in updated["tags"]

    with_prev = stl.save_style_template_preview(cid, _make_png_bytes((200, 80, 60)))
    assert f"/api/workbench/style-templates/{cid}/preview" in with_prev["preview_url"]
    assert stl.get_style_template_preview_path(cid).is_file()

    custom_only = stl.list_style_templates(category="custom")
    assert custom_only["custom_count"] == 1 and custom_only["templates"][0]["id"] == cid

    # Clone a built-in template into an editable custom template
    cloned = stl.clone_style_template(
        "american_superhero_comic",
        new_name="我的美漫暗黑版",
        overrides={"steps": 30, "cfg": 3.6},
    )
    assert cloned["is_builtin"] is False
    assert cloned["name"] == "我的美漫暗黑版"
    assert cloned["is_anime_like"] is False
    assert cloned["steps"] == 30 and cloned["cfg"] == 3.6

    # Save from project MUST strip api_key / base_url secrets & copy anchor preview!
    create_project(
        projects_dir,
        {
            "title": "秘密测试工程",
            "project_id": "secret_proj",
            "style_template_id": "guofeng_ink_wash",
            "provider": "external_api",
            "api_key": "sk-top-secret-key-99999",
            "base_url": "https://private.internal.example/v1",
        },
    )
    # Create a panel artwork so save_from_project snapshots a preview
    panel_dir = projects_dir / "secret_proj" / "panels"
    panel_dir.mkdir(parents=True, exist_ok=True)
    (panel_dir / "p1_1.png").write_bytes(_make_png_bytes((40, 120, 100)))
    manifest_p = projects_dir / "secret_proj" / "manifest.json"
    m_data = json.loads(manifest_p.read_text(encoding="utf-8"))
    m_data["pages"] = [
        {
            "page": 1,
            "panels": [{"id": "p1_1", "index_in_page": 1, "image_path": str(panel_dir / "p1_1.png")}],
        }
    ]
    manifest_p.write_text(json.dumps(m_data, ensure_ascii=False, indent=2), encoding="utf-8")

    snapped = stl.save_style_template_from_project(
        projects_dir,
        "secret_proj",
        {"name": "从项目提炼的国风", "include_preview": True},
    )
    raw_saved = (stl.STYLE_TEMPLATES_DIR / snapped["id"] / "template.json").read_text(encoding="utf-8")
    assert "sk-top-secret-key-99999" not in raw_saved
    assert "private.internal.example" not in raw_saved
    assert snapped["source_project_id"] == "secret_proj"
    assert stl.get_style_template_preview_path(snapped["id"]).is_file()

    # Delete custom templates cleanly
    del_res = stl.delete_style_template(cid)
    assert del_res["ok"] is True and del_res["deleted"] is True


def test_r9_apply_and_real_3track_prompt_and_multiarch_lora_wiring(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify Style Templates ACTUALLY drive 3-track prompt compilation, Style Lock non-anime guards, and multi-arch LoRA dispatch."""
    monkeypatch.setattr(stl, "STYLE_TEMPLATES_DIR", tmp_path / "style_tpls")
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()

    # 1. Create project with existing API key & apply American Superhero Comic (`is_anime_like=False`)
    create_project(
        projects_dir,
        {
            "title": "美漫英雄测试",
            "project_id": "hero_proj",
            "source_story": "雷雨夜的哥谭高楼顶端，披风英雄俯瞰灯火。",
            "api_key": "keep-my-secret-key",
            "base_url": "https://keep.example/v1",
        },
    )
    app_res = stl.apply_style_template_to_project(
        projects_dir,
        "hero_proj",
        "american_superhero_comic",
        recompile_prompts=True,
    )
    assert app_res["ok"] is True
    cfg = get_project_config(projects_dir, "hero_proj")
    assert cfg["style_template_id"] == "american_superhero_comic"
    assert cfg["style"]["style_template_id"] == "american_superhero_comic"
    assert cfg["style"]["is_anime_like"] is False
    assert "Marvel and DC" in cfg["style"]["style_prompt_natural"]
    assert "western comic (style)" in cfg["style"]["style_tags_danbooru"]
    assert "japanese anime" in cfg["style"]["style_negative_prompt"]
    # Preserves user cloud API credentials!
    assert cfg["generation_defaults"]["api_key"] == "keep-my-secret-key"
    assert cfg["generation_defaults"]["base_url"] == "https://keep.example/v1"

    # Style Lock payload exposes active template & respects is_anime_like=False!
    sl = get_project_style_lock(projects_dir, "hero_proj")
    assert sl["style_template_id"] == "american_superhero_comic"
    assert sl["style_bible"]["is_anime_like"] is False
    _pos_g, neg_g, guard_meta = apply_unified_consistency_guards(
        "Hero standing on rooftop",
        "blurry",
        style_bible=sl["style_bible"],
        is_anime_style=True,
    )
    assert "immutable_2d_style_shield" not in guard_meta["guards_applied"]
    assert "western comic shading" not in neg_g.lower()

    # 2. Verify 3-track prompts actually flow into compile_panel_prompts, MOSS JSON, and ref sheets!
    style_obj = build_style_spec(
        "american_superhero_comic",
        {
            "style_template_id": "american_superhero_comic",
            "style_prompt_natural": cfg["style"]["style_prompt_natural"],
            "style_tags_danbooru": cfg["style"]["style_tags_danbooru"],
            "style_negative_prompt": cfg["style"]["style_negative_prompt"],
            "is_anime_like": False,
        },
    )
    ch1 = CharacterBible(
        id="char_hero",
        name="Vanguard",
        gender_tag="1boy",
        slots=CharacterLayeredSlots(head="short black hair, chiseled jaw", upper="crimson cape and armored chestplate"),
    )
    ch2 = CharacterBible(
        id="char_ally",
        name="Nova",
        gender_tag="1girl",
        slots=CharacterLayeredSlots(head="auburn ponytail", upper="navy tactical suit"),
    )
    loc = LocationBible(
        id="loc_roof",
        name="Stormy Rooftop",
        time_of_day="night",
        lighting="lightning rim light",
        architecture_and_props="gargoyles and wet concrete ledge",
    )
    pnl = PanelSpec(
        id="p1_1",
        page=1,
        index_in_page=1,
        role=PanelRole.FULL,
        character_ids=["char_hero", "char_ally"],
        location_id="loc_roof",
        action_and_expression="Vanguard and Nova leap across the stormy rooftop",
    )
    manifest = ProjectManifest(
        project_id="hero_proj",
        title="Hero",
        style=style_obj,
        characters=[ch1, ch2],
        locations=[loc],
        pages=[PageSpec(page=1, panels=[pnl])],
    )

    nat, dan, neg = compile_panel_prompts(pnl, manifest)
    assert "Marvel and DC" in nat
    assert "single full-bleed panel graphic novel artwork" in nat
    assert "comic book" not in nat.lower()
    assert "western comic (style)" in dan
    assert "japanese anime" in neg
    assert "western cartoon" not in neg.lower()

    # Verify ASCII "Bande Dessinee" (no broken accented space) & Node-5 negative token deduplication
    assert "Bande Dessinee" in STYLE_PRESETS["franco_belgian_ligne_claire"]["art_style"]
    assert "Dessinée" not in STYLE_PRESETS["franco_belgian_ligne_claire"]["art_style"]
    dedup_wf = panel_ops._build_comfyui_workflow(
        architecture="moss_image",
        model_name="moss_image_sft_int8_convrot.safetensors",
        clip_name="qwen3.5_9b_int8_convrot.safetensors",
        clip_device="default",
        vae_name="flux2-vae.safetensors",
        prompt="clean single frame",
        negative="4koma, yonkoma, bleached highlights, 4koma, yonkoma, bleached highlights, blurry",
        width=768,
        height=768,
        steps=20,
        cfg=3.0,
        sampler_name="euler",
        scheduler="simple",
        seed=42,
    )
    neg_node_txt = dedup_wf["5"]["inputs"]["text"]
    assert neg_node_txt.lower().count("4koma") == 1
    assert neg_node_txt.lower().count("bleached highlights") == 1

    moss_js = compile_moss_json_layout(pnl, manifest)
    assert moss_js is not None and "Marvel and DC" in moss_js["summary"]["caption"]

    ch_nat, ch_dan, ch_neg = compile_character_sheet_prompt(ch1, style_obj)
    assert "Marvel and DC" in ch_nat
    assert "western comic (style)" in ch_dan
    assert "japanese anime" in ch_neg and "western cartoon" not in ch_neg.lower()

    loc_nat, loc_dan, loc_neg = compile_location_sheet_prompt(loc, style_obj)
    assert "Marvel and DC" in loc_nat
    assert "western comic (style)" in loc_dan
    assert "oil painting" not in loc_neg.lower()

    # 3. Verify multi-arch LoRA reconciliation + trigger word injection on Anima inside panel_ops.run_comfyui_generation!
    captured_workflows: list[dict[str, Any]] = []

    async def _fake_submit(session: Any, base: str, workflow: dict[str, Any], **kwargs: Any) -> bytes:
        captured_workflows.append(workflow)
        return _make_png_bytes((240, 200, 220))

    monkeypatch.setattr(
        panel_ops,
        "_probe_comfy_moss_nodes",
        AsyncMock(
            return_value=(
                set(),
                {r"Anima\画风\ClearAnime_softdetails_Anima.safetensors"},
                True,
            )
        ),
    )
    monkeypatch.setattr(panel_ops, "_submit_comfyui_workflow_and_wait", _fake_submit)

    async def _run_anima() -> None:
        raw_png, _seed = await panel_ops.run_comfyui_generation(
            session=None,  # type: ignore[arg-type]
            comfy_url="http://127.0.0.1:8088",
            params={
                "architecture": "anima",
                "model": "anima_aesthetic_v11.safetensors",
                "prompt_danbooru": "1girl, shoujo, flower petals",
                "negative_prompt": "low quality",
                "style_negative_prompt": "gritty dark noir",
                "loras": [
                    {
                        "name": "Anima/画风/ClearAnime_softdetails_Anima.safetensors",
                        "strength": 0.55,
                        "enabled": True,
                        "trigger": "@soft details",
                    },
                    {
                        "name": "Anima/画风/nonexistent_optional.safetensors",
                        "strength": 0.60,
                        "enabled": True,
                    },
                ],
                "width": 768,
                "height": 768,
                "steps": 20,
                "cfg": 4.5,
            },
        )
        assert len(raw_png) > 100

    asyncio.run(_run_anima())
    assert len(captured_workflows) == 1
    wf = captured_workflows[0]
    lora_nodes = [n for n in wf.values() if isinstance(n, dict) and n.get("class_type") in ("LoraLoaderModelOnly", "LoraLoader")]
    assert len(lora_nodes) == 1, f"Expected missing LoRA skipped and 1 valid LoRA loaded, got {lora_nodes}"
    assert lora_nodes[0]["inputs"]["lora_name"] == r"Anima\画风\ClearAnime_softdetails_Anima.safetensors"
    pos_texts = [
        str(n["inputs"].get("text") or "")
        for n in wf.values()
        if isinstance(n, dict) and n.get("class_type") == "CLIPTextEncode"
    ]
    assert any("@soft details" in t for t in pos_texts), f"Expected trigger auto-injected, got {pos_texts}"
    assert any("gritty dark noir" in t for t in pos_texts), f"Expected style_negative_prompt merged, got {pos_texts}"


def test_r9_rest_bootstrap_mcp_and_project_hydration(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify REST CRUD, bootstrap hydration, MCP resource + 8 tools (110 total), and project_create style_template_id."""
    monkeypatch.setattr(stl, "STYLE_TEMPLATES_DIR", tmp_path / "style_tpls")
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()

    async def _run() -> None:
        app = create_studio_app(projects_dir=projects_dir)
        async with TestServer(app) as server:
            base = str(server.make_url("")).rstrip("/")
            async with aiohttp.ClientSession() as session:
                # 1. Bootstrap includes style_templates & preserves pro_presets=5 + tools_count=110
                async with session.get(f"{base}/api/workbench/bootstrap") as r:
                    assert r.status == 200
                    boot = await r.json()
                assert boot["daemon"]["tools_count"] == 110
                assert boot["pro_presets"]["count"] == 5
                assert boot["style_templates"]["builtin_count"] == 12

                # 2. REST list & get
                async with session.get(f"{base}/api/workbench/style-templates?category=western_euro") as r:
                    assert r.status == 200
                    west = await r.json()
                assert len(west["templates"]) == 2

                async with session.get(f"{base}/api/workbench/style-templates/franco_belgian_ligne_claire") as r:
                    assert r.status == 200
                    lc = (await r.json())["template"]
                assert lc["is_anime_like"] is False

                # 3. REST built-in mutation rejected with 400
                async with session.delete(f"{base}/api/workbench/style-templates/healing_watercolor_moss") as r:
                    assert r.status == 400

                # 4. REST clone -> update -> delete
                async with session.post(
                    f"{base}/api/workbench/style-templates/retro_90s_cel_anime/clone",
                    json={"new_name": "90s 定制副本"},
                ) as r:
                    assert r.status == 201
                    cloned_tpl = (await r.json())["template"]
                cid = cloned_tpl["id"]

                async with session.put(
                    f"{base}/api/workbench/style-templates/{cid}",
                    json={"steps": 30},
                ) as r:
                    assert r.status == 200
                    assert (await r.json())["template"]["steps"] == 30

                # 5. Create project hydrated directly by style_template_id -> check detail + apply + from-project
                async with session.post(
                    f"{base}/api/workbench/projects",
                    json={
                        "title": "清线欧漫试炼",
                        "project_id": "lc_proj",
                        "style_template_id": "franco_belgian_ligne_claire",
                    },
                ) as r:
                    assert r.status == 201
                    p_cfg = await r.json()
                assert p_cfg["style_template_id"] == "franco_belgian_ligne_claire"
                assert p_cfg["style"]["is_anime_like"] is False

                async with session.get(f"{base}/api/workbench/projects/lc_proj") as r:
                    assert r.status == 200
                    p_det = await r.json()
                assert p_det["style_template_id"] == "franco_belgian_ligne_claire"

                async with session.post(
                    f"{base}/api/workbench/style-templates/{cid}/apply",
                    json={"project_id": "lc_proj", "recompile_prompts": True},
                ) as r:
                    assert r.status == 200
                    applied = await r.json()
                assert applied["template_id"] == cid

                async with session.post(
                    f"{base}/api/workbench/style-templates/from-project/lc_proj",
                    json={"name": "反提炼模板"},
                ) as r:
                    assert r.status == 201
                    saved_tpl = (await r.json())["template"]
                assert saved_tpl["name"] == "反提炼模板"

                async with session.delete(f"{base}/api/workbench/style-templates/{cid}") as r:
                    assert r.status == 200

        # 6. MCP Server resource & tools verification
        client = DaemonOrHeadlessClient(projects_dir=projects_dir, force_headless=True, origin="ai")
        mcp = MangaFlowMCPServer(client)
        try:
            res_list = await mcp.handle_message({"jsonrpc": "2.0", "id": 1, "method": "resources/list", "params": {}})
            uris = [x["uri"] for x in res_list["result"]["resources"]]
            assert "mangaflow://style-templates" in uris and len(uris) == 5

            read_st = await mcp.handle_message(
                {"jsonrpc": "2.0", "id": 2, "method": "resources/read", "params": {"uri": "mangaflow://style-templates"}}
            )
            st_data = json.loads(read_st["result"]["contents"][0]["text"])
            assert st_data["ok"] is True and st_data["builtin_count"] == 12

            call_st = await mcp.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "style_template_list", "arguments": {"category": "jp_bw"}},
                }
            )
            call_body = json.loads(call_st["result"]["content"][0]["text"])
            assert call_body["result"]["ok"] is True
            assert len(call_body["result"]["templates"]) == 2
        finally:
            await client.close()

    asyncio.run(_run())
