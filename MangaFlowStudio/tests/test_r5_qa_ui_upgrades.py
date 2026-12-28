"""R5 QA, Typography, Offline Planner, Commercial Polish API & Style-Lock UI Contract Tests."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "mangaflow"))

from mangaflow.core.models import BubbleKind, PanelRole, PanelSpec, TextOverlay
from mangaflow.postprocess.lettering_placer import _infer_offline_protected_faces
from mangaflow_studio_core import (
    lettering_export,
    offline_planner,
    routes,
    style_lock,
    visual_qa_agent,
)

_OUTPUTS = Path(__file__).resolve().parents[2] / "mangaflow_outputs"


def _make_clean_scene(w: int = 768, h: int = 512, bg: tuple[int, int, int] = (72, 112, 168)) -> Image.Image:
    im = Image.new("RGB", (w, h), bg)
    dr = ImageDraw.Draw(im)
    # Continuous sky + ground horizon across entire width (NOT split)
    dr.rectangle([0, int(h * 0.62), w, h], fill=(64, 78, 92))
    # Architectural window frame mullion (continuous sky/ground on both sides)
    dr.rectangle([int(w * 0.49), 20, int(w * 0.51), int(h * 0.62)], fill=(38, 42, 48))
    dr.ellipse([int(w * 0.25), int(h * 0.25), int(w * 0.42), int(h * 0.58)], fill=(232, 198, 178), outline=(14, 14, 18), width=4)
    return im


def _make_white_gutter_split(w: int = 1024, h: int = 768) -> Image.Image:
    im = Image.new("RGB", (w, h), (34, 48, 72))
    dr = ImageDraw.Draw(im)
    # Left shot: dark sunset industrial scene
    dr.rectangle([0, 0, w // 2 - 4, h], fill=(42, 54, 86))
    dr.ellipse([80, 120, 320, 420], fill=(220, 140, 88), outline=(12, 12, 14), width=4)
    # Right shot: bright cyan office interior
    dr.rectangle([w // 2 + 4, 0, w, h], fill=(175, 208, 224))
    dr.rectangle([w // 2 + 60, 140, w - 60, h - 80], fill=(120, 152, 184), outline=(14, 14, 18), width=4)
    # Pure white full-height comic gutter bar down the middle
    dr.rectangle([w // 2 - 3, 0, w // 2 + 3, h], fill=(255, 255, 255))
    return im


def _make_black_border_split(w: int = 1024, h: int = 1024) -> Image.Image:
    im = Image.new("RGB", (w, h), (40, 40, 40))
    dr = ImageDraw.Draw(im)
    # Left: huge warm close-up portrait
    dr.rectangle([0, 0, w // 2 - 3, h], fill=(236, 196, 170))
    dr.rectangle([0, 0, w // 2 - 3, 300], fill=(24, 28, 36))
    dr.ellipse([120, 380, 380, 620], fill=(246, 232, 220), outline=(16, 16, 18), width=5)
    # Right: cool blue laboratory room
    dr.rectangle([w // 2 + 3, 0, w, h], fill=(116, 168, 204))
    dr.rectangle([w // 2 + 40, 620, w - 30, h], fill=(72, 108, 138), outline=(16, 16, 20), width=4)
    # Unbroken black ink split border down x=512
    dr.rectangle([w // 2 - 2, 0, w // 2 + 2, h], fill=(10, 10, 12))
    return im


def test_r5_internal_panel_split_synthetic_and_real_4tp_0fp() -> None:
    # 1. Synthetic TPs: white gutter (square & ultra-wide 4-koma strip) + black border + horizontal split
    for bad_im in (
        _make_white_gutter_split(1024, 768),
        _make_white_gutter_split(1536, 640),
        _make_black_border_split(1024, 1024),
        _make_white_gutter_split(768, 1024).transpose(Image.Transpose.ROTATE_90),
    ):
        q = visual_qa_agent.measure_panel_quality(bad_im)
        sp_defs = [d for d in q["defects"] if d["defect_type"] == "internal_panel_split"]
        assert sp_defs and sp_defs[0]["priority"] == "P0", f"Missed synthetic split: {q['metrics']}"

    # 2. Synthetic FPs: continuous architectural room with window mullion + faithful manga2manga redraw
    clean_im = _make_clean_scene()
    q_clean = visual_qa_agent.measure_panel_quality(clean_im)
    assert not any(d["defect_type"] == "internal_panel_split" for d in q_clean["defects"]), q_clean["metrics"]

    sc_redraw, _, _ = visual_qa_agent._internal_panel_split_score_detailed(
        _make_black_border_split(), monochrome=False, faithful_redraw=True
    )
    assert sc_redraw == 0.0

    # 3. Real R4/P6 benchmark panels (read-only when present): 4/4 TP on circuit splits, 0 FP on clean panels!
    circuit_dir = _OUTPUTS / "r4_p6_circuit" / "panels"
    if circuit_dir.is_dir():
        for tp_name in ("p1_2.png", "p1_3.png", "p2_1.png", "p2_2.png"):
            p = circuit_dir / tp_name
            if p.is_file():
                q = visual_qa_agent.measure_panel_quality(visual_qa_agent.load_qa_image(p))
                assert any(
                    d["defect_type"] == "internal_panel_split" and d["priority"] == "P0"
                    for d in q["defects"]
                ), f"Missed real split TP r4_p6_circuit/{tp_name}: {q['metrics']}"
        # Anti-FP fixture: p2_3 monorail interior with vertical grab poles MUST stay 100% clean!
        p23 = circuit_dir / "p2_3.png"
        if p23.is_file():
            q23 = visual_qa_agent.measure_panel_quality(visual_qa_agent.load_qa_image(p23))
            assert not any(d["defect_type"] == "internal_panel_split" for d in q23["defects"]), q23["metrics"]

    mobi_p12 = _OUTPUTS / "r4_final_opm_mobi" / "panels" / "p1_2.png"
    if mobi_p12.is_file():
        q_m = visual_qa_agent.measure_panel_quality(visual_qa_agent.load_qa_image(mobi_p12))
        assert not any(d["defect_type"] == "internal_panel_split" for d in q_m["defects"]), q_m["metrics"]


def test_r5_internal_panel_split_repair_routing_and_anchor_exclusion(tmp_path: Path) -> None:
    pdir = tmp_path / "split_proj"
    (pdir / "panels").mkdir(parents=True)
    _make_white_gutter_split(1024, 768).save(pdir / "panels" / "p1_1.png")
    _make_clean_scene(1024, 768).save(pdir / "panels" / "p1_2.png")
    manifest = {
        "project_id": "split_proj",
        "mode": "novel2manga",
        "style": {"preset": "webtoon_color", "color_mode": "full_color"},
        "pages": [{
            "page": 1,
            "panels": [
                {"id": "p1_1", "page": 1, "index_in_page": 1, "character_ids": [], "image_path": "panels/p1_1.png"},
                {"id": "p1_2", "page": 1, "index_in_page": 2, "character_ids": [], "image_path": "panels/p1_2.png"},
            ],
        }],
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # 1. Auto-anchor MUST skip split p1_1 and pick clean p1_2!
    sb = style_lock.ensure_project_style_anchor(tmp_path, "split_proj", prefer_low_cast=True)
    assert sb["master_style_anchor_path"] == "panels/p1_2.png", sb

    # 2. Even if split p1_1 was manually pinned, select_cast_compatible_style_anchor rejects it & falls back to p1_2!
    sel = style_lock.select_cast_compatible_style_anchor(
        pdir, manifest, {"master_style_anchor_path": "panels/p1_1.png"}, [], exclude_panel_id=""
    )
    assert sel["rel_path"] == "panels/p1_2.png", sel

    # 3. diagnose_project_for_repair routes p1_1 to full_panel_rerender with moss_use_json_layout=False!
    diag = visual_qa_agent.diagnose_project_for_repair(tmp_path, "split_proj", target_score=90.0)
    assert diag["ready_for_release"] is False
    p11_plan = next(p for p in diag["panel_plans"] if p["panel_id"] == "p1_1")
    assert p11_plan["priority"] == "P0"
    assert p11_plan["repair_route"] == "full_panel_rerender"
    assert p11_plan["polish_only_sufficient"] is False
    assert p11_plan["conditioning_overrides"].get("moss_use_json_layout") is False
    assert "internal_panel_split" in p11_plan["acceptance_criteria"]["forbidden_defects"]


def test_r5_typography_ocr_model_code_tilde_aside_and_panoramic_hair_clearance() -> None:
    # 1. Heal OCR-split model code `PR3-71 50` -> `PR3-7150` & stray CJK space `2070年 夺得` -> `2070年夺得`
    raw = "PR3-71 50家庭型机器人，2070年 夺得电子家电大奖。"
    clean = lettering_export.clean_web_novel_text(raw)
    assert "PR3-7150家庭型机器人" in clean
    assert "2070年夺得" in clean

    # 2. Vertical columns keep PR3-7150, RX-78-2, v2.0 strictly atomic (never split across tokens/columns!)
    for code in ("PR3-7150", "RX-78-2", "v2.0"):
        cols = lettering_export.layout_vertical_columns(f"型号{code}家用机器人", max_chars_per_col=8, kind="narration")
        flat_tokens = [tok for col in cols for tok in col]
        assert code in flat_tokens, f"Code {code} was broken in vertical layout: {cols}"

    # 3. Menglong p1_3 tilde-gap + long parenthetical narrator aside cleanup
    ml_raw = "波~~~ ，好儿子，生日快乐！我和你妈在亚马逊考察不能回去给你过生日了（旅游就旅游好了，说什么考察还抛下孤独得我）。"
    ml_clean = lettering_export.sanitize_bubble_text(ml_raw, kind="speech")
    assert ml_clean.startswith("波～，好儿子"), ml_clean
    assert "旅游就" not in ml_clean, ml_clean
    ex = offline_planner._lettering_excerpt("我和你妈在亚马逊考察不能回去给你过生日了（旅游就旅游好了）", 24)
    assert "旅游就" not in ex and "（" not in ex, ex

    # 4. 3+ char panoramic panel widens ensemble head protection box to cover >= (0.16, 0.14, 0.84, 0.54)
    #    (R6 further widens to (0.14, 0.14, 0.86, 0.56) for outer starburst-spike clearance)
    pano_pnl = PanelSpec(
        id="p2_1", page=2, index_in_page=1, role=PanelRole.ESTABLISHING,
        rect=(43, 43, 1154, 480), character_ids=["c1", "c2", "c3"],
        texts=[TextOverlay(kind=BubbleKind.SHOUT, text="微微，怎么回事！", pos=(0.20, 0.25), reading_order=1)],
    )
    faces = _infer_offline_protected_faces(pano_pnl)
    ens = next(f for f in faces if f["name"] == "center_subject:ensemble_heads")
    ex0, ey0, ex1, ey1 = ens["box"]
    assert ex0 <= 0.16 and ey0 <= 0.14 and ex1 >= 0.84 and ey1 >= 0.54, ens


def test_r5_offline_planner_filters_fake_names_third_person_speech_and_locks_wardrobe(tmp_path: Path) -> None:
    # 1. Conjunction/time stop-phrases `于是我`, `黎明时` must NEVER be extracted as characters
    story_circuit = (
        '于是我决定修好爱尔莎。黎明时分，黎明时天空泛白。\n'
        '不是我想扔你。" 他站在原地，望着远处的大垃圾场点了一根烟。 '
        '呼~可是每个公民只能合法拥有一台机器人，别人都在笑话我。" 爱尔莎泪眼朦胧地说道。\n'
        '“别扔下我，求你了。”爱尔莎低声说道。\n'
    )
    names = offline_planner._extract_character_names(story_circuit)
    assert "于是我" not in names and "黎明时" not in names, names

    # 2. Third-person narration trapped between mismatched ASCII quotes must NOT become a speech bubble!
    recs = offline_planner._extract_dialogue_records(story_circuit, ["爱尔莎"])
    assert not any("他站在原地" in txt for txt, _ in recs), recs
    assert any("别扔下我" in txt for txt, _ in recs), recs

    # 3. Dorm panels use consistent real_world wardrobe across pages without crimson wuxia sash leak!
    ww_story = (
        "“微微，来忘情岛，我们把婚离了。”贝微微一上游戏，就看见真水无香发过来消息。宿舍宽带刚修好。\n"
        "“芦苇微微”是一身劲装的红衣女侠，骑上骏马奔向忘情岛。\n"
        "第二天中午在宿舍，贝微微坐在电脑前说道：“是啊，离了。”\n"
    )
    manifest = offline_planner.build_offline_novel_manifest(
        project_id="ww_wardrobe",
        title="微微一笑很倾城",
        story_text=ww_story,
        style_preset="webtoon_color",
        pages_count=2,
        work_dir=tmp_path / "ww_wardrobe",
    )
    loc_by_id = {l.id: l.name for l in manifest.locations}
    dorm_prompts = [
        p.prompt_natural.lower()
        for pg in manifest.pages
        for p in pg.panels
        if "宿舍" in loc_by_id.get(p.location_id or "", "")
    ]
    assert dorm_prompts, "Expected at least one dorm panel"
    for dp in dorm_prompts:
        assert "crimson martial" not in dp and "hanfu" not in dp, dp


def test_r5_polish_api_and_style_lock_quality_gate_persistence(tmp_path: Path) -> None:
    pdir = tmp_path / "api_polish_proj"
    (pdir / "panels").mkdir(parents=True)
    _make_clean_scene(512, 384).save(pdir / "panels" / "p1_1.png")
    manifest = {
        "project_id": "api_polish_proj",
        "title": "Polish API Test",
        "mode": "novel2manga",
        "style": {"preset": "webtoon_color", "color_mode": "full_color"},
        "pages": [{
            "page": 1,
            "panels": [{
                "id": "p1_1", "page": 1, "index_in_page": 1, "role": "establishing",
                "rect": [40, 40, 560, 420], "image_path": "panels/p1_1.png", "texts": [],
            }],
        }],
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    wb_meta = {
        "last_quality_gate": {
            "updated_at": "2026-12-28T09:30:00",
            "enabled": True,
            "before_vqa": 86,
            "after_vqa": 100,
            "before_sl": 84.2,
            "after_sl": 96.5,
            "anchor_panel_id": "p1_1",
            "repaired_panels": ["p1_2"],
            "polish_applied": True,
            "polish_reverted": False,
            "ready_for_release": True,
        }
    }
    (pdir / "workbench_meta.json").write_text(json.dumps(wb_meta), encoding="utf-8")

    async def _run() -> None:
        app = routes.create_studio_app(projects_dir=tmp_path, daemon_token="test-tok")
        headers = {"Authorization": "Bearer test-tok"}
        async with TestClient(TestServer(app)) as client:
            # 1. GET style-lock exposes polish_has_backup=False & persisted last_quality_gate
            r_sl = await client.get("/api/workbench/projects/api_polish_proj/style-lock")
            assert r_sl.status == 200
            sl_data = await r_sl.json()
            assert sl_data["polish_has_backup"] is False
            assert sl_data["last_quality_gate"]["after_vqa"] == 100
            assert sl_data["last_quality_gate"]["after_sl"] == 96.5

            # 2. POST /api/workbench/projects/{id}/polish applies polish & creates reversible backup
            r_pol = await client.post(
                "/api/workbench/projects/api_polish_proj/polish",
                json={"pages": [1], "harmonize_strength": 0.22, "recompose": True},
                headers=headers,
            )
            assert r_pol.status == 200, await r_pol.text()
            pol_data = await r_pol.json()
            assert pol_data["ok"] is True and pol_data["reverted"] is False
            assert pol_data["panels_processed"] == 1 and pol_data["has_backup"] is True

            # 3. GET style-lock now reflects polish_has_backup=True
            r_sl2 = await client.get("/api/workbench/projects/api_polish_proj/style-lock")
            assert (await r_sl2.json())["polish_has_backup"] is True

            # 4. POST /api/projects/{id}/polish alias with revert=True restores original pixels
            r_rev = await client.post(
                "/api/projects/api_polish_proj/polish",
                json={"pages": [1], "revert": True, "recompose": True},
                headers=headers,
            )
            assert r_rev.status == 200, await r_rev.text()
            rev_data = await r_rev.json()
            assert rev_data["ok"] is True and rev_data["reverted"] is True and rev_data["panels_processed"] == 1

    asyncio.run(_run())
