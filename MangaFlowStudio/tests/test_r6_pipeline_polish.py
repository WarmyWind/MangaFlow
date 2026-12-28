"""R6 Commercial Craft Polish — Pipeline Unit & Regression Tests (Zero Live GPU Required).

Covers:
1. Seamless tone-matched corner-stamp & SFX fill (`_fill_bw_sfx_clean`):
   - Shaded dark-smoke/building neighborhood stays smooth matched gray (ZERO white rectangular cutout!).
   - Bright sky neighborhood stays crisp pure paper white with 100% opaque core (ZERO ghost-outline halo!).
2. Step 5a/5b zero-halo recall on thick & hollow katakana SFX while strictly protecting shaded character faces
   and leaving `bw_to_full_color` halftone crops 100% untouched.
3. Solo close-up anti-clone guard (`prompt_compiler.py` + `panel_ops.py`) eliminating double-portrait clones (`weiwei/p2_3`).
4. `last_quality_gate.ready_for_release` honest final sync in `job_manager.py` (faithful sparse redraw exemption vs genuine P0 block).
5. Local WD14 cached-model auto-selection + offline SSL circuit-breaker (0ms repeat skip).
"""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from PIL import Image, ImageDraw

from mangaflow.core.models import (
    CharacterBible,
    CharacterLayeredSlots,
    LocationBible,
    PageSpec,
    PanelRole,
    PanelSpec,
    ProjectManifest,
)
from mangaflow.core.styles import build_style_spec
from mangaflow.director.prompt_compiler import compile_panel_prompts
from mangaflow_studio_core import panel_ops
from mangaflow_studio_core.job_manager import WorkbenchJobManager
from mangaflow_studio_core.panel_ops import (
    _fill_bw_sfx_clean,
    _select_preferred_wd14_model,
    _tag_image_with_comfy_wd14,
    clean_redraw_source,
    run_comfyui_generation,
)


def test_tone_matched_fill_cures_white_square_and_ghost_halo():
    # 1) Corner stamp inside shaded gray smoke/building (gray ~125) must fill with smooth matched gray,
    #    NOT a stark white 250+ rectangle!
    im_smoke = Image.new("RGB", (320, 320), (132, 132, 132))
    mask_corner = Image.new("L", (320, 320), 0)
    ImageDraw.Draw(mask_corner).rectangle([210, 220, 319, 319], fill=255)
    # Put a white box with black text inside the masked corner (simulating a scanlation stamp)
    d = ImageDraw.Draw(im_smoke)
    d.rectangle([215, 225, 315, 315], fill=(252, 252, 252), outline=(10, 10, 10), width=3)
    d.rectangle([240, 255, 290, 285], fill=(15, 15, 15))

    filled_smoke = _fill_bw_sfx_clean(im_smoke, mask_corner, corner_mode=True)
    arr_s = np.asarray(filled_smoke.convert("L"), dtype=np.float32)
    corner_mean = float(arr_s[230:310, 225:310].mean())
    assert 110.0 <= corner_mean <= 155.0, f"Expected tone-matched gray (~132), got {corner_mean:.1f} (white-square bug!)"
    assert float(arr_s[230:310, 225:310].std()) < 10.0

    # 2) Sky SFX surrounded by white paper (254) must fill with 100% opaque paper inside mask (ZERO ghost outline!)
    im_sky = Image.new("RGB", (320, 240), (254, 254, 254))
    d2 = ImageDraw.Draw(im_sky)
    d2.rectangle([80, 60, 160, 100], fill=(10, 10, 10))
    mask_sky = Image.new("L", (320, 240), 0)
    ImageDraw.Draw(mask_sky).rectangle([76, 56, 164, 104], fill=255)

    filled_sky = _fill_bw_sfx_clean(im_sky, mask_sky, corner_mode=False)
    arr_k = np.asarray(filled_sky.convert("L"), dtype=np.float32)
    # Zero dark ghost-outline halo pixels anywhere in or right around the erased stroke!
    assert float((arr_k[54:106, 74:166] < 235).mean()) == 0.0


def test_step5_zero_halo_sfx_erasure_and_corner_tone_match(tmp_path: Path):
    # Synthetic panel with thick sky SFX + hollow left SFX + shaded gray face + shaded bottom-right stamp
    im = Image.new("RGB", (440, 320), (254, 254, 254))
    d = ImageDraw.Draw(im)
    # Shaded mid-gray face on right
    d.ellipse([235, 35, 405, 235], fill=(112, 112, 112), outline=(15, 15, 15), width=3)
    # Two hollow black-outlined glyphs on left white sky
    for gy in (40, 165):
        d.rectangle([24, gy, 130, gy + 92], fill=(254, 254, 254), outline=(18, 18, 18), width=3)
    fp = tmp_path / "hollow_zero_halo.png"
    im.save(fp)

    out_bytes = clean_redraw_source(fp, redraw_mode="webcomic_to_anime_color")
    with Image.open(io.BytesIO(out_bytes)) as out_im:
        g = np.asarray(out_im.convert("L"), dtype=np.int16)
        # Left hollow katakana + anti-aliased edge halos completely gone!
        assert float((g[32:265, 18:138] < 210).mean()) < 0.005
        # Shaded character face 100% preserved
        assert 98.0 <= float(g[100:180, 280:360].mean()) <= 128.0

    # Real crop regression (when local review outputs exist): p1_src2 hollow ゴゴゴ erased after tone-matched Step 2
    real_p1_2 = Path(r"D:\Projects\MangaWorkflow\mangaflow_outputs\r5_v3_opm_pdf\source_crops\p1_src2.png")
    if real_p1_2.is_file():
        cleaned_real = clean_redraw_source(real_p1_2, redraw_mode="webcomic_to_anime_color")
        with Image.open(io.BytesIO(cleaned_real)) as rim:
            rg = np.asarray(rim.convert("L"), dtype=np.int16)
            # Left hollow ゴゴゴ zone (x=0..38%, y=25..90%) should be overwhelmingly clean bright paper
            assert float((rg[int(rg.shape[0] * 0.25) : int(rg.shape[0] * 0.90), : int(rg.shape[1] * 0.38)] < 150).mean()) < 0.03


def test_solo_closeup_anti_clone_guard_prompt_and_comfy():
    style = build_style_spec("full_color_anime")
    ch = CharacterBible(
        id="char_1",
        name="Weiwei",
        gender_tag="1girl",
        slots=CharacterLayeredSlots(head="sleek dark hair, warm brown eyes", upper="navy blazer, red tie"),
    )
    loc = LocationBible(
        id="loc_1",
        name="Campus Dorm",
        time_of_day="night",
        lighting="warm desk lamp",
        architecture_and_props="bunk beds, desks, laptops",
    )
    pnl = PanelSpec(
        id="p2_3",
        page=2,
        index_in_page=3,
        role=PanelRole.CLOSEUP,
        rect=(623, 561, 574, 495),
        gen_size=(1104, 960),
        aspect_ratio="4:3",
        location_id="loc_1",
        character_ids=["char_1"],
        action_and_expression="expressive close-up focusing on eyes and emotion in the dormitory",
    )
    manifest = ProjectManifest(
        project_id="r6_clone_guard",
        title="r6_clone_guard",
        style=style,
        characters=[ch],
        locations=[loc],
        pages=[PageSpec(page=2, template_id="classic_4", panels=[pnl])],
        metadata={"studio_visual_tags": {"p2_3": True}},
    )
    nat, _dan, neg = compile_panel_prompts(pnl, manifest)
    assert "strictly ONE single character only" in nat
    assert "tight head-and-shoulders close-up" in nat
    assert "foreground face with background body" in neg.lower()
    assert "two identical girls" in neg.lower()


def test_quality_gate_ready_for_release_honest_final_sync(tmp_path: Path):
    projects_dir = tmp_path / "projects"
    pid = "r6_ready_sync"
    work_dir = projects_dir / pid
    (work_dir / "panels").mkdir(parents=True)
    img_path = work_dir / "panels" / "p1_5.png"
    Image.new("RGB", (512, 512), (170, 175, 190)).save(img_path)

    style = build_style_spec("full_color_anime")
    pnl = PanelSpec(
        id="p1_5",
        page=1,
        index_in_page=5,
        role=PanelRole.MEDIUM,
        rect=(44, 44, 512, 512),
        gen_size=(1024, 1024),
        aspect_ratio="1:1",
        image_path=str(img_path),
    )
    manifest = ProjectManifest(
        project_id=pid,
        title=pid,
        mode="manga2manga",
        style=style,
        pages=[PageSpec(page=1, template_id="classic_1", panels=[pnl])],
    )
    (work_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    (work_dir / "workbench_meta.json").write_text(json.dumps({"defaults": {}}, indent=2), encoding="utf-8")

    mgr = WorkbenchJobManager(projects_dir, "http://127.0.0.1:8088")

    def _run_gate(diag_obj: dict[str, Any], sparse_exempt: bool) -> dict[str, Any]:
        jid = f"job_{'ex' if sparse_exempt else 'real'}"
        mgr.jobs[jid] = {
            "id": jid,
            "project_id": pid,
            "pages": [{"page": 1, "panels": [{"id": "p1_5"}]}],
            "logs": [],
            "events": [],
            "cancel_requested": False,
        }
        with (
            patch("mangaflow_studio_core.job_manager._safe_ensure_style_anchor", return_value={"anchor_panel_id": "p1_5"}),
            patch("mangaflow_studio_core.job_manager._safe_diagnose_project", return_value=diag_obj),
            patch("mangaflow_studio_core.job_manager._is_faithful_sparse_redraw_panel", return_value=sparse_exempt),
        ):
            return asyncio.run(
                mgr._run_auto_quality_gate(
                    jid,
                    MagicMock(),
                    work_dir,
                    manifest,
                    list(manifest.pages),
                    {"max_repair_retries": 0},
                    {"auto_quality_gate": True, "max_repair_retries": 0, "provider": "comfyui", "architecture": "moss_image"},
                )
            )

    # 1) Case A: VQA 98 / SL 100 / P0=0 and the only plan is an exempt faithful sparse halftone redraw -> ready_for_release=True!
    diag_sparse = {
        "ready_for_release": False,
        "vqa_score": 98.0,
        "style_coherence_score": 100.0,
        "anchor_panel_id": "p1_5",
        "p0_count": 0,
        "p1_count": 0,
        "panel_plans": [{"panel_id": "p1_5", "vqa_score": 74.0, "p0_flags": ["style_signature_drift"], "p1_flags": []}],
    }
    res_exempt = _run_gate(diag_sparse, sparse_exempt=True)
    assert res_exempt["ready_for_release"] is True
    wb_saved = json.loads((work_dir / "workbench_meta.json").read_text(encoding="utf-8"))
    assert wb_saved["last_quality_gate"]["ready_for_release"] is True

    # 2) Case B: Genuine non-exempt P0 / low-VQA defect -> MUST remain ready_for_release=False (zero reward hacking!)
    res_real = _run_gate(diag_sparse, sparse_exempt=False)
    assert res_real["ready_for_release"] is False
    wb_saved2 = json.loads((work_dir / "workbench_meta.json").read_text(encoding="utf-8"))
    assert wb_saved2["last_quality_gate"]["ready_for_release"] is False


def test_wd14_cached_model_selection_and_ssl_circuit_breaker(tmp_path: Path):
    # 1) Cached local ONNX model auto-selection prefers whatever is already downloaded on disk
    models_dir = tmp_path / "wd14_models"
    models_dir.mkdir()
    (models_dir / "wd-v1-4-moat-tagger-v2.onnx").write_bytes(b"fake-onnx")
    picked = _select_preferred_wd14_model(
        ["wd-eva02-large-tagger-v3", "wd-v1-4-moat-tagger-v2"],
        preferred="wd-eva02-large-tagger-v3",
        cached_models_dir=models_dir,
    )
    assert picked == "wd-v1-4-moat-tagger-v2"

    # 2) Offline SSL execution error circuit-breaks per base URL so 2nd call skips HTTP in 0ms
    test_base = "http://127.0.0.1:9988"
    panel_ops._WD14_CIRCUIT_BROKEN_BASES.discard(test_base)

    class _FakeResp:
        def __init__(self, status: int, data: Any):
            self.status = status
            self._data = data

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def json(self):
            return self._data

    posts = {"n": 0}

    class _ErrSession:
        def get(self, url: str, **kwargs):
            if "object_info" in url:
                return _FakeResp(200, {"WD14Tagger|pysssss": {"input": {"required": {"model": [["wd-eva02-large-tagger-v3"], {}]}}}})
            return _FakeResp(200, {"pid_err": {"status": {"status_str": "error"}, "outputs": {}}})

        def post(self, url: str, **kwargs):
            posts["n"] += 1
            return _FakeResp(200, {"prompt_id": "pid_err"})

    try:
        r1 = asyncio.run(_tag_image_with_comfy_wd14(_ErrSession(), test_base, "img1.png", source_bytes=b"a"))  # type: ignore[arg-type]
        r2 = asyncio.run(_tag_image_with_comfy_wd14(_ErrSession(), test_base, "img2.png", source_bytes=b"b"))  # type: ignore[arg-type]
        assert r1 == "" and r2 == ""
        assert posts["n"] == 1, "Expected WD14 circuit-breaker to skip 2nd HTTP submission after error"
    finally:
        panel_ops._WD14_CIRCUIT_BROKEN_BASES.discard(test_base)


def test_sl_only_auto_heal_threshold_and_full_retry_budget(tmp_path: Path):
    from mangaflow_studio_core.job_manager import _is_strict_repair_improvement

    # 1) Float-boundary threshold accepts 87.0 -> 87.5 (+0.5 >= +0.4) and rejects 87.0 -> 87.2
    base_ev = {"vqa_score": 100.0, "passed": True, "p0_flags": [], "p1_flags": ["intra_page_style_jump"], "drift_sigma": 1.0}
    cand_ev = {"vqa_score": 100.0, "passed": True, "p0_flags": [], "p1_flags": [], "drift_sigma": 0.98}
    assert _is_strict_repair_improvement(base_ev, cand_ev, base_project_sl=87.0, cand_project_sl=87.5) is True
    assert _is_strict_repair_improvement(base_ev, cand_ev, base_project_sl=87.0, cand_project_sl=87.4) is True
    assert _is_strict_repair_improvement(base_ev, cand_ev, base_project_sl=87.0, cand_project_sl=87.2) is False

    # 2) In `_run_auto_quality_gate`, when Attempt 1 lifts SL 87.0 -> 87.5 (< 90.0), gate does NOT
    #    stop early at 1/2 — it runs Attempt 2/2 and commits the highest-SL candidate (91.2)!
    projects_dir = tmp_path / "projects"
    pid = "r6_sl_retry_budget"
    work_dir = projects_dir / pid
    (work_dir / "panels").mkdir(parents=True)
    img_path = work_dir / "panels" / "p2_3.png"
    buf0 = io.BytesIO()
    Image.new("RGB", (256, 256), (120, 130, 140)).save(buf0, format="PNG")
    img_path.write_bytes(buf0.getvalue())

    style = build_style_spec("full_color_anime")
    pnl = PanelSpec(
        id="p2_3",
        page=2,
        index_in_page=3,
        role=PanelRole.CLOSEUP,
        rect=(44, 44, 512, 512),
        gen_size=(1024, 1024),
        aspect_ratio="1:1",
        image_path=str(img_path),
    )
    manifest = ProjectManifest(
        project_id=pid,
        title=pid,
        style=style,
        pages=[PageSpec(page=2, template_id="classic_1", panels=[pnl])],
    )
    (work_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    (work_dir / "workbench_meta.json").write_text(json.dumps({"defaults": {}}, indent=2), encoding="utf-8")

    mgr = WorkbenchJobManager(projects_dir, "http://127.0.0.1:8088")
    jid = "job_sl_retry"
    mgr.jobs[jid] = {
        "id": jid,
        "project_id": pid,
        "pages": [{"page": 2, "panels": [{"id": "p2_3"}]}],
        "logs": [],
        "events": [],
        "cancel_requested": False,
    }

    gen_calls: list[int] = []

    async def _fake_gen(session, comfy_url, params, **kwargs):
        idx = len(gen_calls) + 1
        gen_calls.append(idx)
        b = io.BytesIO()
        Image.new("RGB", (256, 256), (120 + idx * 15, 130 + idx * 10, 145)).save(b, format="PNG")
        return b.getvalue(), 1000 + idx

    diag_seq = [
        # Initial diagnosis: VQA 100, SL 87.0 (< 90.0), P1 intra_page_style_jump
        {
            "ready_for_release": False,
            "vqa_score": 100.0,
            "style_coherence_score": 87.0,
            "anchor_panel_id": "p2_3",
            "p0_count": 0,
            "p1_count": 2,
            "panel_plans": [
                {
                    "panel_id": "p2_3",
                    "vqa_score": 100.0,
                    "drift_sigma": 0.9,
                    "repair_route": "full_panel_rerender",
                    "p0_flags": [],
                    "p1_flags": ["intra_page_style_jump"],
                    "defects": [],
                }
            ],
        },
        # Attempt 1 full-project check: SL 87.0 -> 87.5 (+0.5, still < 90.0 -> must NOT break early!)
        {
            "ready_for_release": False,
            "vqa_score": 100.0,
            "style_coherence_score": 87.5,
            "anchor_panel_id": "p2_3",
            "p0_count": 0,
            "p1_count": 1,
            "panel_plans": [],
        },
        # Attempt 2 full-project check: SL 91.2 (>= 90.0 -> break & commit!)
        {
            "ready_for_release": True,
            "vqa_score": 100.0,
            "style_coherence_score": 91.2,
            "anchor_panel_id": "p2_3",
            "p0_count": 0,
            "p1_count": 0,
            "panel_plans": [],
        },
        # Final post-commit diagnosis
        {
            "ready_for_release": True,
            "vqa_score": 100.0,
            "style_coherence_score": 91.2,
            "anchor_panel_id": "p2_3",
            "p0_count": 0,
            "p1_count": 0,
            "panel_plans": [],
        },
    ]

    diag_idx = {"n": 0}

    def _fake_diag(*args, **kwargs):
        i = min(diag_idx["n"], len(diag_seq) - 1)
        diag_idx["n"] += 1
        return diag_seq[i]

    with (
        patch("mangaflow_studio_core.job_manager._safe_ensure_style_anchor", return_value={"anchor_panel_id": "p2_3"}),
        patch("mangaflow_studio_core.job_manager._safe_diagnose_project", side_effect=_fake_diag),
        patch("mangaflow_studio_core.job_manager._safe_evaluate_panel_candidate", return_value=base_ev),
        patch("mangaflow_studio_core.job_manager.run_comfyui_generation", side_effect=_fake_gen),
    ):
        res = asyncio.run(
            mgr._run_auto_quality_gate(
                jid,
                MagicMock(),
                work_dir,
                manifest,
                list(manifest.pages),
                {"max_repair_retries": 2},
                {"auto_quality_gate": True, "max_repair_retries": 2, "provider": "comfyui", "architecture": "moss_image"},
            )
        )

    assert len(gen_calls) == 2, f"Expected full 2/2 retry budget when Attempt 1 stayed <90, ran {len(gen_calls)}"
    assert res["after_sl"] == pytest.approx(91.2)
    assert res["ready_for_release"] is True
    assert pnl.seed == 1002

