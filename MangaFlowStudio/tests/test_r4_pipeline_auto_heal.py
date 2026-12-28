"""Unit & mocked end-to-end tests for R4 90+ Pipeline Auto-Heal, DepthControl commercial redraw,
Page-1 automatic Style Anchor pinning, Studio MOSS JSON Picture binding, and bounded zero-regression Quality Gate.

100% CPU-only / mocked — never submits real GPU workflows to ComfyUI.
"""

from __future__ import annotations

import asyncio
import io
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import numpy as np
import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mangaflow.core.models import (
    CharacterBible,
    CharacterLayeredSlots,
    LocationBible,
    PageSpec,
    PanelRole,
    PanelSpec,
    ProjectManifest,
    StyleSpec,
)
from mangaflow.director.prompt_compiler import (
    FRAME_LOCK,
    TEXT_NEGATIVE,
    bind_moss_json_picture_refs,
    compile_location_sheet_prompt,
    compile_moss_json_layout,
    compile_panel_prompts,
)
from mangaflow.providers.comfyui import ComfyUIProvider
from mangaflow_studio_core import job_manager, panel_ops, pro_presets, project_service


def _make_textured_png(size: tuple[int, int] = (256, 256), base: tuple[int, int, int] = (110, 140, 185)) -> bytes:
    """Create a synthetic high-entropy panel PNG with clean shapes & ink borders (no baked text, no washout)."""
    w, h = size
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    r = np.clip(base[0] * (0.65 + 0.55 * y) + 28 * np.sin(x * 7.0), 18, 220)
    g = np.clip(base[1] * (0.70 + 0.45 * x) + 24 * np.cos(y * 6.0), 18, 220)
    b = np.clip(base[2] * (0.75 + 0.35 * (1.0 - y)) + 20 * np.sin((x + y) * 5.0), 18, 220)
    arr = np.stack([r, g, b], axis=-1).astype(np.uint8)
    im = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(im)
    draw.ellipse((w // 4, h // 5, 3 * w // 4, 4 * h // 5), fill=(215, 185, 165), outline=(24, 20, 22), width=4)
    draw.rectangle((w // 3, 3 * h // 5, 2 * w // 3, h - 10), fill=(52, 74, 128), outline=(20, 20, 24), width=3)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def test_comfyui_bubble_suppression_preserves_shaded_gray_character(tmp_path: Path) -> None:
    """Tightened bubble suppression clears pure-white speech bubbles (`gray>=225`) without smearing gray characters."""
    im = Image.new("RGB", (512, 512), (242, 242, 242))
    draw = ImageDraw.Draw(im)
    # 1) Pure-white speech bubble with dark outline and text strokes inside
    draw.ellipse((24, 24, 190, 150), fill=(252, 252, 252), outline=(15, 15, 15), width=4)
    for tx in range(55, 155, 18):
        draw.line((tx, 65, tx + 8, 105), fill=(18, 18, 18), width=3)
    # 2) Shaded gray character body (interior mean ~182 < 228) with crisp black contour & inner facial shading
    draw.rectangle((220, 140, 440, 440), fill=(182, 182, 182), outline=(12, 12, 12), width=5)
    draw.line((280, 240, 380, 240), fill=(30, 30, 30), width=4)
    draw.ellipse((295, 290, 365, 345), fill=(150, 150, 150), outline=(25, 25, 25), width=3)

    src = tmp_path / "opm_gray_char.png"
    im.save(src)
    cleaned_bytes = ComfyUIProvider._suppress_source_bubbles_for_depth(str(src))
    assert cleaned_bytes is not None
    with Image.open(io.BytesIO(cleaned_bytes)) as out_im:
        out_arr = np.asarray(out_im.convert("RGB"), dtype=np.int16)
    orig_arr = np.asarray(im, dtype=np.int16)
    # Speech bubble interior strokes were suppressed cleanly
    assert int(out_arr[60:115, 50:160].min()) > 160
    # Shaded gray character interior remains untouched (no gray blur!)
    char_diff = np.abs(out_arr[200:380, 260:400] - orig_arr[200:380, 260:400]).max()
    assert char_diff == 0


def test_clean_redraw_source_smooths_stamp_fill_and_removes_margin_sfx(tmp_path: Path) -> None:
    """`clean_redraw_source` removes corner stamps & white-paper vertical margin SFX without touching center faces."""
    im = Image.new("RGB", (600, 600), (248, 248, 248))
    draw = ImageDraw.Draw(im)
    # Center gray shaded character artwork (must stay 100% untouched!)
    draw.rectangle((160, 140, 420, 460), fill=(115, 118, 122), outline=(25, 25, 25), width=4)
    # Corner scanlation stamp box (bottom-right)
    draw.rectangle((450, 490, 592, 592), fill=(250, 250, 250), outline=(10, 10, 10), width=6)
    draw.line((470, 520, 565, 520), fill=(15, 15, 15), width=4)
    draw.line((470, 550, 565, 550), fill=(15, 15, 15), width=4)
    # Isolated vertical margin katakana-like SFX column on left white margin (x in 18..58)
    for y0 in (80, 130, 180):
        draw.rectangle((22, y0, 54, y0 + 28), outline=(14, 14, 14), width=5)
        draw.line((28, y0 + 14, 48, y0 + 14), fill=(14, 14, 14), width=4)

    src = tmp_path / "webcomic_sfx.png"
    im.save(src)
    cleaned_bytes = panel_ops.clean_redraw_source(src)
    with Image.open(io.BytesIO(cleaned_bytes)) as out_im:
        out_rgb = out_im.convert("RGB")
        # Center character stays pixel-exact
        assert out_rgb.getpixel((290, 300)) == (115, 118, 122)
        # Corner stamp box removed
        assert out_rgb.getpixel((452, 492)) != (10, 10, 10)
        # Left white-paper margin SFX glyphs removed
        sfx_patch = np.asarray(out_rgb.crop((18, 75, 60, 215)).convert("L"))
        assert float((sfx_patch < 100).mean()) < 0.02

    # Full-bleed solid color frame stays byte-identical
    solid = Image.new("RGB", (320, 420), (45, 95, 160))
    solid_p = tmp_path / "solid.png"
    solid.save(solid_p)
    with Image.open(io.BytesIO(panel_ops.clean_redraw_source(solid_p))) as solid_out:
        assert np.array_equal(np.asarray(solid_out.convert("RGB")), np.asarray(solid))


def test_prompt_compiler_no_pink_elephant_location_style_and_studio_json_binding() -> None:
    """Verifies pink-elephant cleanup, 2D location alignment, solo anti-clone guard, and Studio JSON Picture binding."""
    # 1. FRAME_LOCK must not contain pink-elephant text/bubble nouns; TEXT_NEGATIVE carries them
    fl_low = FRAME_LOCK.lower()
    for forbidden in ("speech bubble", "book cover", "no text", "lettering", "katakana"):
        assert forbidden not in fl_low
    assert "katakana sfx" in TEXT_NEGATIVE.lower()
    assert "overexposed whiteout" in TEXT_NEGATIVE.lower()

    # 2. Location sheet prompt enforces 2D G-pen ink + cel shading and rejects airbrush/painterly drift
    loc = LocationBible(
        id="loc_campus",
        name="校园林荫道",
        architecture_and_props="sunlit university walkway lined with maple trees and stone benches",
        lighting="warm afternoon sunlight",
        time_of_day="afternoon",
    )
    style = StyleSpec(preset="full_color_anime", color_mode="full_color")
    loc_nat, _loc_dan, loc_neg = compile_location_sheet_prompt(loc, style)
    assert "same 2D manga/anime drawing dimension" in loc_nat
    assert "cel shading" in loc_nat.lower()
    assert "airbrush" in loc_neg.lower() and "painterly concept art" in loc_neg.lower()

    # 3. Studio 2-char MOSS JSON layout binds Picture 1 & Picture 2 cleanly even with CJK character names!
    ch1 = CharacterBible(
        id="c1",
        name="林晓",
        gender_tag="1girl",
        role_summary="female college student",
        slots=CharacterLayeredSlots(head="long dark hair, warm brown eyes", upper="cream blouse"),
    )
    ch2 = CharacterBible(
        id="c2",
        name="陈默",
        gender_tag="1boy",
        role_summary="tall young man",
        slots=CharacterLayeredSlots(head="short black hair, sharp dark eyes", upper="navy jacket"),
    )
    panel_2c = PanelSpec(
        id="p1_1",
        page=1,
        index_in_page=1,
        role=PanelRole.MEDIUM,
        character_ids=["c1", "c2"],
        location_id="loc_campus",
        beat_summary="林晓和陈默在校园相遇对话",
        action_summary="talking warmly under autumn maple trees",
        rect=(40, 40, 560, 560),
    )
    panel_1c = PanelSpec(
        id="p1_2",
        page=1,
        index_in_page=2,
        role=PanelRole.CLOSEUP,
        character_ids=["c1"],
        location_id="loc_campus",
        beat_summary="林晓微笑抬头",
        action_summary="smiling gently toward the sky",
        rect=(620, 40, 560, 560),
    )
    manifest = ProjectManifest(
        project_id="studio_json_test",
        title="测试漫画",
        mode="novel2manga",
        style=style,
        characters=[ch1, ch2],
        locations=[loc],
        pages=[PageSpec(page=1, panels=[panel_2c, panel_1c])],
        metadata={
            "studio_visual_tags": {
                "p1_1": "campus walkway, autumn maple trees, warm afternoon sunlight",
                "p1_2": "smiling gently, warm sunlit sky",
            }
        },
    )

    json_str = json.dumps(compile_moss_json_layout(panel_2c, manifest, width=1024, height=1024), ensure_ascii=False)
    bound = bind_moss_json_picture_refs(
        json_str,
        [
            ("ref_c1.png", "character", "林晓"),
            ("ref_c2.png", "character", "陈默"),
            ("anchor.png", "style", "Master Style Anchor"),
        ],
    )
    parsed = json.loads(bound)
    caps = [it["caption"] for it in parsed["items"]]
    assert any("Picture 1" in c and "female" in c.lower() for c in caps), caps
    assert any("Picture 2" in c and "male" in c.lower() for c in caps), caps
    # Solo panel carries anti-clone negative guard
    _nat1, _dan1, neg1 = compile_panel_prompts(panel_1c, manifest)
    assert "duplicate character" in neg1.lower()


def test_rough_sketch_redraw_routes_to_moss_edit_with_anime_lora_and_full_text_negative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rough-sketch `webcomic_to_anime_color` feeds `clean_source` visually via Moss-Image-Edit + EmptyFlux2Latent
    + auto-resolved Anime Style LoRA + non-empty text-only CLIPTextEncode negative (zero blind depth hallucinations)."""
    src_p = tmp_path / "opm_sketch.png"
    src_bytes = _make_textured_png((512, 512), (210, 210, 210))
    src_p.write_bytes(src_bytes)
    anchor_p = tmp_path / "p1_1.png"
    anchor_p.write_bytes(_make_textured_png((512, 512), (120, 145, 190)))

    captured_wfs: list[dict[str, Any]] = []

    async def fake_submit(session, base, wf, **kwargs):
        captured_wfs.append(wf)
        return _make_textured_png((1024, 1024))

    monkeypatch.setattr(panel_ops, "_comfy_upload_bytes", AsyncMock(return_value="src_up.png"))
    monkeypatch.setattr(
        panel_ops,
        "_probe_comfy_moss_nodes",
        AsyncMock(
            return_value=(
                {
                    "TextEncodeMOSSImageEdit",
                    "FluxKontextImageScale",
                    "MOSSImageControl",
                    "DepthAnythingV2Preprocessor",
                    "SkipLayerGuidanceDiTSimple",
                    "ModelSamplingAuraFlow",
                },
                {
                    "moss_image_edit_lora_rank_64_bf16.safetensors",
                    "moss_image_color_depth_control.safetensors",
                    "moss_image_charref_v2.safetensors",
                    r"MOSS\Style\MOSS-Image-Anime-LoRA.safetensors",
                    r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors",
                },
                True,
            )
        ),
    )
    monkeypatch.setattr(panel_ops, "_submit_comfyui_workflow_and_wait", fake_submit)

    params = {
        "architecture": "moss_image",
        "mode": "i2i",
        "width": 1024,
        "height": 1024,
        "seed": 42,
        "source_panel_path": str(src_p),
        "redraw_mode": "remaster",
        "redraw_mode_id": "webcomic_to_anime_color",
        "monochrome": False,
        "prompt_natural": "Hero standing in ruined city street (埼玉)",
        "negative_prompt": "low quality",
        "references": [{"name": "Master Style Anchor", "role": "style", "path": str(anchor_p)}],
        "style_bible": {"enable_style_anchor_ref": True, "style_anchor_size": 512},
    }
    _png_out, actual_seed = asyncio.run(
        panel_ops.run_comfyui_generation(None, "http://mock:8088", params, source_image_bytes=src_bytes)
    )
    assert actual_seed == 42
    assert len(captured_wfs) == 1
    wf = captured_wfs[0]

    # 1. Feeds visual `clean_source` 1:1 into TextEncodeMOSSImageEdit(Moss-Image-Edit) + EmptyFlux2LatentImage(denoise=1.0)
    assert wf["4"]["class_type"] == "TextEncodeMOSSImageEdit"
    assert wf["4"]["inputs"]["edit_format"] == "Moss-Image-Edit"
    assert "images.image_0" in wf["4"]["inputs"]
    assert wf["6"]["class_type"] == "EmptyFlux2LatentImage"
    assert wf["7"]["inputs"]["denoise"] == pytest.approx(1.0)
    assert "depth_control" not in wf

    # 2. Non-empty concise text-only CLIPTextEncode negative (preserves ref_kv while blocking sketch/lipstick/katakana/washout!)
    assert wf["5"]["class_type"] == "CLIPTextEncode"
    neg_prompt = wf["5"]["inputs"]["text"].lower()
    assert "rough amateur sketch" in neg_prompt
    assert "lipstick" in neg_prompt and "glossy red lips" in neg_prompt
    assert "katakana" in neg_prompt
    assert "caption box" in neg_prompt
    assert "overexposed whiteout" in neg_prompt

    # 3. Positive prompt has zero pink-elephant words & zero "heroic anatomy" sky-hallucination trigger; CJK stripped
    pos_prompt = wf["4"]["inputs"]["prompt"]
    assert "埼玉" not in pos_prompt
    assert "heroic anatomy" not in pos_prompt.lower()
    assert "lettering" not in pos_prompt.lower() and "watermark" not in pos_prompt.lower()

    # 4. Auto-attached Anime Style LoRA (capped <=0.18 to block 1girl sky phantoms) + Edit LoRA (0.72)
    lora_map = {n["inputs"]["lora_name"]: n["inputs"]["strength_model"] for n in wf.values() if n.get("class_type") == "LoraLoaderModelOnly"}
    assert any(ln.startswith(r"MOSS\Style\MOSS-Image-Anime-LoRA") for ln in lora_map), lora_map
    assert lora_map["moss_image_edit_lora_rank_64_bf16.safetensors"] == pytest.approx(0.72)


def test_published_bw_colorize_keeps_moss_edit_and_protects_minimalist_halftone_crops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Published `bw_to_full_color` keeps visual `Moss-Image-Edit` with text negative, and detects minimalist halftone crops -> VAEEncode + neutral prompt."""
    src_p = tmp_path / "opm_published.png"
    src_bytes = _make_textured_png((512, 512), (180, 180, 180))
    src_p.write_bytes(src_bytes)

    # Synthetic minimalist halftone-sky crop (2 thin antennae on gray dotted halftone sky, mimicking opm_mobi/p1_src5!)
    ht = np.full((320, 400), 175, dtype=np.uint8)
    ht[::2, ::2] = 95
    ht[1::2, 1::2] = 235
    ht_im = Image.fromarray(np.stack([ht, ht, ht], axis=-1), mode="RGB")
    ht_draw = ImageDraw.Draw(ht_im)
    ht_draw.line((120, 310, 100, 190), fill=(25, 25, 25), width=4)
    ht_draw.ellipse((84, 165, 118, 198), fill=(170, 170, 170), outline=(20, 20, 20), width=3)
    ht_p = tmp_path / "halftone_minimal.png"
    ht_im.save(ht_p)
    ht_bytes = ht_p.read_bytes()
    assert panel_ops._sparse_manga_source(ht_bytes) is True

    captured_wfs: list[dict[str, Any]] = []

    async def fake_submit(session, base, wf, **kwargs):
        captured_wfs.append(wf)
        return _make_textured_png((1024, 1024))

    monkeypatch.setattr(panel_ops, "_comfy_upload_bytes", AsyncMock(return_value="src_up.png"))
    monkeypatch.setattr(
        panel_ops,
        "_probe_comfy_moss_nodes",
        AsyncMock(
            return_value=(
                {"TextEncodeMOSSImageEdit", "MOSSImageControl", "DepthAnythingV2Preprocessor", "SkipLayerGuidanceDiTSimple"},
                {
                    "moss_image_edit_lora_rank_64_bf16.safetensors",
                    "moss_image_color_depth_control.safetensors",
                    r"MOSS\Style\MOSS-Image-Anime-LoRA.safetensors",
                    r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors",
                },
                True,
            )
        ),
    )
    monkeypatch.setattr(panel_ops, "_submit_comfyui_workflow_and_wait", fake_submit)

    # 1. Dense published colorize -> Moss-Image-Edit, zero pink-elephant words, non-empty negative, Anime LoRA attached
    p1 = {
        "architecture": "moss_image",
        "mode": "i2i",
        "width": 1024,
        "height": 1024,
        "seed": 11,
        "source_panel_path": str(src_p),
        "redraw_mode": "colorize",
        "redraw_mode_id": "bw_to_full_color",
        "monochrome": False,
        "scene_environment_lock": "warm dusk urban skyline with grounded deep shadows",
        "repair_prompt": "balanced midtone exposure",
    }
    asyncio.run(panel_ops.run_comfyui_generation(None, "http://mock:8088", p1, source_image_bytes=src_bytes))
    wf1 = captured_wfs[-1]
    assert wf1["4"]["inputs"]["edit_format"] == "Moss-Image-Edit"
    pos1 = wf1["4"]["inputs"]["prompt"].lower()
    assert "watermark" not in pos1 and "lettering" not in pos1 and "printed text" not in pos1
    assert "warm dusk urban skyline" in pos1
    assert "balanced midtone exposure" in pos1
    assert "extra added characters" in wf1["5"]["inputs"]["text"].lower()
    lora_names1 = [n["inputs"]["lora_name"] for n in wf1.values() if n.get("class_type") == "LoraLoaderModelOnly"]
    assert any(ln.startswith(r"MOSS\Style\MOSS-Image-Anime-LoRA") for ln in lora_names1), lora_names1

    # 2. Minimalist halftone crop -> automatically locks VAEEncode (denoise=0.78) & omits character/pose buzzwords!
    p2 = {**p1, "source_panel_path": str(ht_p), "scene_environment_lock": "", "repair_prompt": ""}
    asyncio.run(panel_ops.run_comfyui_generation(None, "http://mock:8088", p2, source_image_bytes=ht_bytes))
    wf2 = captured_wfs[-1]
    assert wf2["6"]["class_type"] == "VAEEncode"
    assert wf2["7"]["inputs"]["denoise"] == pytest.approx(0.78)
    pos2 = wf2["4"]["inputs"]["prompt"].lower()
    assert "character poses" not in pos2 and "expression" not in pos2
    assert "without adding any new characters" in pos2
    assert "amber-gold" in pos2 and "twilight-violet" in pos2


def test_build_defect_repair_overrides_maps_all_critical_defects() -> None:
    """Every P0/P1 visual defect maps to deterministic seed shifts and targeted prompt/negative/engine overrides."""
    base = {"seed": 100, "denoise": 0.65, "bg_dedetail_enabled": True}

    ov_text = panel_ops.build_defect_repair_overrides(
        {"p0_flags": ["ai_baked_text_or_bubble"], "defects": [{"defect_type": "ai_baked_text_or_bubble"}]},
        base,
        attempt=1,
        is_redraw=True,
    )
    assert ov_text["seed"] != 100
    assert not ov_text.get("_force_depth_control")
    assert "speech bubble" in ov_text["repair_negative"].lower()

    ov_wash = panel_ops.build_defect_repair_overrides(
        {"p1_flags": ["highlight_washout"], "defects": [{"defect_type": "highlight_washout"}]},
        base,
        attempt=2,
        is_redraw=False,
    )
    assert ov_wash["seed"] != ov_text["seed"]
    assert "balanced rich midtone exposure" in ov_wash["repair_prompt"].lower()
    assert "overexposed whiteout" in ov_wash["repair_negative"].lower()

    ov_ghost = panel_ops.build_defect_repair_overrides(
        {"p0_flags": ["foreground_translucency_bleed"]},
        base,
        attempt=1,
        is_redraw=False,
    )
    assert ov_ghost["bg_dedetail_enabled"] is False
    assert "translucent body" in ov_ghost["repair_negative"].lower()

    ov_struct = panel_ops.build_defect_repair_overrides(
        {"p0_flags": ["source_structure_mismatch"], "p1_flags": ["airbrush_otome_drift"]},
        base,
        attempt=2,
        is_redraw=True,
    )
    assert ov_struct["_force_depth_control"] is False
    assert ov_struct["_moss_structure_retry"] is True
    assert ov_struct["denoise"] == pytest.approx(0.58)


def test_presets_and_defaults_enable_auto_quality_gate() -> None:
    """Pro presets, comic redraw LoRA resolver, and normalized project defaults enable auto QA & quality gate."""
    defs = project_service._normalize_generation_defaults({"architecture": "moss_image"}, {}, "demo")
    assert defs["auto_visual_qa"] is True
    assert defs["auto_quality_gate"] is True
    assert defs["max_repair_retries"] == 2

    for preset in pro_presets.PRO_STYLE_PRESETS:
        gd = preset["generation_defaults"]
        assert gd["auto_visual_qa"] is True
        assert gd["auto_quality_gate"] is True
        assert gd["max_repair_retries"] >= 2

    rd_loras = pro_presets.resolve_comic_redraw_loras("webcomic_to_anime_color", architecture="moss_image")
    assert len(rd_loras) == 1 and "MOSS-Image-Anime-LoRA" in rd_loras[0]["name"]
    assert pro_presets.resolve_comic_redraw_loras("bw_remaster_hd", architecture="moss_image") == []


def test_auto_page1_anchor_pinning_and_propagation_in_job_manager(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Auto-run pins Panel 1 as Master Style Anchor immediately and injects `role='style'` into subsequent panels."""
    manager = job_manager.WorkbenchJobManager(tmp_path, "mock")
    calls: list[dict[str, Any]] = []

    async def fake_gen(session, url, params, **kwargs):
        calls.append(dict(params))
        return _make_textured_png((256, 256)), 100 + len(calls)

    async def fake_finish(job_id, work_dir):
        manager.jobs[job_id]["status"] = "done"

    monkeypatch.setattr(job_manager, "run_comfyui_generation", fake_gen)
    monkeypatch.setattr(manager, "_finalize_compose", fake_finish)
    monkeypatch.setattr(manager, "_schedule_vram_release_if_idle", lambda *a: None)
    # Bypass quality gate GPU calls so we cleanly observe the exact initial render loop's anchor propagation
    monkeypatch.setattr(
        job_manager,
        "_safe_diagnose_project",
        lambda *a, **kw: {
            "vqa_score": 95.0,
            "style_coherence_score": 96.0,
            "ready_for_release": True,
            "anchor_panel_id": "p1_1",
            "p0_count": 0,
            "p1_count": 0,
            "panel_plans": [],
        },
    )

    async def run():
        job = manager.start_job(
            None,
            {
                "mode": "novel2manga",
                "title": "自动锚点传递测试",
                "project_id": "anchor_prop_test",
                "story": "林晓推开工作室的门说道：「今天阳光很好。」陈默笑着递过咖啡。两人一起看向窗外的樱花大道。",
                "pages": 2,
                "style": "full_color_anime",
                "provider": "comfyui",
                "architecture": "moss_image",
                "planner_mode": "offline",
            },
        )
        await manager._tasks[job["id"]]
        assert job["status"] == "done", job["error"]
        return job

    job = asyncio.run(run())
    assert len(calls) >= 2
    # Panel 1 had no anchor yet; after Panel 1 pinned, subsequent panels MUST receive a style anchor OR project style_bible has anchor!
    wb_meta = json.loads((tmp_path / "anchor_prop_test" / "workbench_meta.json").read_text(encoding="utf-8"))
    assert wb_meta["defaults"]["auto_visual_qa"] is True
    assert wb_meta["defaults"]["auto_quality_gate"] is True
    anchor_path = (wb_meta.get("style_bible") or {}).get("master_style_anchor_path") or ""
    assert anchor_path
    resolved_anc = Path(anchor_path) if Path(anchor_path).is_absolute() else (tmp_path / "anchor_prop_test" / anchor_path)
    assert resolved_anc.is_file()
    # At least one subsequent panel (Page 1 later panel or Page 2) received the pinned Master Style Anchor in `references`
    later_has_style_ref = any(
        any(r.get("role") == "style" for r in (c.get("references") or []))
        for c in calls[1:]
    )
    assert later_has_style_ref, f"Expected later panels to inherit style anchor; got refs={[c.get('references') for c in calls[1:]]}"
    assert job["quality_gate"]["ready_for_release"] is True


def test_auto_quality_gate_polish_only_fast_path_zero_gpu_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When diagnosis flags only polishable mild washout/drift, Quality Gate heals via 0-VRAM polish with 0 GPU retries."""
    manager = job_manager.WorkbenchJobManager(tmp_path, "mock")
    gen_calls = 0

    async def fake_gen(session, url, params, **kwargs):
        nonlocal gen_calls
        gen_calls += 1
        return _make_textured_png((256, 256)), 200 + gen_calls

    async def fake_finish(job_id, work_dir):
        manager.jobs[job_id]["status"] = "done"

    polish_calls: list[list[str]] = []

    def fake_polish(projects_dir, project_id, *, pages=None, panel_ids=None, harmonize_strength=None, revert=False, recompose=False):
        polish_calls.append(list(panel_ids or []))
        return {"ok": True, "panels_processed": len(panel_ids or []), "actions": [{"panel_id": p, "action": "tone_match"} for p in (panel_ids or [])], "skipped": []}

    diag_seq = [
        {
            "vqa_score": 87.0,
            "style_coherence_score": 85.0,
            "ready_for_release": False,
            "anchor_panel_id": "p1_1",
            "p0_count": 0,
            "p1_count": 1,
            "panel_plans": [
                {
                    "panel_id": "p1_1",
                    "page": 1,
                    "vqa_score": 87.0,
                    "drift_sigma": 1.9,
                    "p0_flags": [],
                    "p1_flags": ["highlight_washout"],
                    "polish_only_sufficient": True,
                    "repair_route": "polish_only",
                    "defects": [{"defect_type": "highlight_washout", "severity": "medium"}],
                }
            ],
        },
        {
            "vqa_score": 94.0,
            "style_coherence_score": 93.0,
            "ready_for_release": True,
            "anchor_panel_id": "p1_1",
            "p0_count": 0,
            "p1_count": 0,
            "panel_plans": [
                {
                    "panel_id": "p1_1",
                    "page": 1,
                    "vqa_score": 94.0,
                    "drift_sigma": 0.9,
                    "p0_flags": [],
                    "p1_flags": [],
                    "polish_only_sufficient": False,
                    "repair_route": "none",
                    "defects": [],
                }
            ],
        },
    ]
    diag_idx = {"i": 0}

    def fake_diag(projects_dir, project_id, *, target_score=90.0):
        res = diag_seq[min(diag_idx["i"], len(diag_seq) - 1)]
        diag_idx["i"] += 1
        return res

    monkeypatch.setattr(job_manager, "run_comfyui_generation", fake_gen)
    monkeypatch.setattr(job_manager, "_safe_polish_project_panels", fake_polish)
    monkeypatch.setattr(job_manager, "_safe_diagnose_project", fake_diag)
    monkeypatch.setattr(manager, "_finalize_compose", fake_finish)
    monkeypatch.setattr(manager, "_schedule_vram_release_if_idle", lambda *a: None)

    async def run():
        job = manager.start_job(
            None,
            {
                "mode": "novel2manga",
                "title": "润色快速通道测试",
                "project_id": "polish_fast_path",
                "story": "林晓站在海边看着夕阳。",
                "pages": 1,
                "style": "full_color_anime",
                "provider": "comfyui",
                "architecture": "moss_image",
                "planner_mode": "offline",
            },
        )
        await manager._tasks[job["id"]]
        assert job["status"] == "done", job["error"]
        return job

    job = asyncio.run(run())
    assert polish_calls == [["p1_1"]]
    assert job["quality_gate"]["gpu_repairs_run"] == 0
    assert job["quality_gate"]["ready_for_release"] is True
    assert job["quality_gate"]["vqa_after"] == pytest.approx(94.0)
    assert job["quality_gate"]["style_after"] == pytest.approx(93.0)


def test_auto_quality_gate_best_of_attempts_zero_regression_and_inpaint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies: (a) localized inpaint heals P0 defect and commits winner; (b) regressed candidates are rejected (zero regression); (c) zero-defect panels are skipped."""
    manager = job_manager.WorkbenchJobManager(tmp_path, "mock")
    initial_p1_bytes = _make_textured_png((256, 256), (120, 120, 140))
    initial_p2_bytes = _make_textured_png((256, 256), (140, 110, 125))
    better_patch_bytes = _make_textured_png((128, 128), (95, 135, 175))
    worse_cand_bytes = _make_textured_png((256, 256), (250, 250, 250))

    repair_calls: list[dict[str, Any]] = []

    async def fake_gen(session, url, params, **kwargs):
        pid = params["panel_id"]
        if params.get("mode") == "inpaint":
            repair_calls.append({"pid": pid, "mode": "inpaint", "has_mask": kwargs.get("mask_image_bytes") is not None})
            return better_patch_bytes, 777
        if params.get("repair_prompt"):
            repair_calls.append({"pid": pid, "mode": params.get("mode"), "seed": params.get("seed")})
            return worse_cand_bytes, int(params.get("seed") or 888)
        # Initial render pass
        return (initial_p1_bytes if pid == "p1_1" else initial_p2_bytes), 50

    async def fake_finish(job_id, work_dir):
        manager.jobs[job_id]["status"] = "done"

    def fake_diag(projects_dir, project_id, *, target_score=90.0):
        # Inspect disk to see if p1_1 was improved
        p1_file = Path(projects_dir) / project_id / "panels" / "p1_1.png"
        p1_repaired = p1_file.is_file() and p1_file.read_bytes() != initial_p1_bytes
        return {
            "vqa_score": 91.0 if p1_repaired else 76.0,
            "style_coherence_score": 92.0,
            "ready_for_release": False,
            "anchor_panel_id": "p1_3",
            "p0_count": 0 if p1_repaired else 1,
            "p1_count": 1,
            "panel_plans": [
                {
                    "panel_id": "p1_1",
                    "page": 1,
                    "vqa_score": 95.0 if p1_repaired else 64.0,
                    "drift_sigma": 0.8,
                    "p0_flags": [] if p1_repaired else ["ai_baked_text_or_bubble"],
                    "p1_flags": [],
                    "polish_only_sufficient": False,
                    "repair_route": "none" if p1_repaired else "localized_inpaint",
                    "defects": [] if p1_repaired else [
                        {"defect_type": "ai_baked_text_or_bubble", "severity": "high", "bbox_norm": [0.74, 0.76, 0.96, 0.96]}
                    ],
                },
                {
                    "panel_id": "p1_2",
                    "page": 1,
                    "vqa_score": 82.0,
                    "drift_sigma": 2.4,
                    "p0_flags": [],
                    "p1_flags": ["style_drift"],
                    "polish_only_sufficient": False,
                    "repair_route": "full_panel_rerender",
                    "defects": [{"defect_type": "style_drift", "severity": "medium"}],
                },
                {
                    # Zero-defect panel: MUST be skipped even if score < 90!
                    "panel_id": "p1_3",
                    "page": 1,
                    "vqa_score": 88.0,
                    "drift_sigma": 0.5,
                    "p0_flags": [],
                    "p1_flags": [],
                    "polish_only_sufficient": False,
                    "repair_route": "full_panel_rerender",
                    "defects": [],
                },
            ],
        }

    def fake_eval(image, *, pdir, manifest, page, panel, anchor_signature=None, prev_panel_image=None):
        pid = panel.get("id")
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        mean_luma = float(np.asarray(image.convert("L")).mean())
        if pid == "p1_1":
            # Baseline has corner mean matching initial_p1; patched image differs -> jumps to 96!
            if buf.getvalue() == initial_p1_bytes:
                return {"vqa_score": 64.0, "passed": False, "composite_score": 64.0, "drift_sigma": 1.0, "p0_flags": ["ai_baked_text_or_bubble"], "p1_flags": [], "defects": [{"defect_type": "ai_baked_text_or_bubble"}]}
            return {"vqa_score": 96.0, "passed": True, "composite_score": 96.0, "drift_sigma": 0.7, "p0_flags": [], "p1_flags": [], "defects": []}
        # p1_2: baseline scores 82; bright white candidate regresses to 55 + P0!
        if mean_luma > 200.0:
            return {"vqa_score": 55.0, "passed": False, "composite_score": 50.0, "drift_sigma": 3.5, "p0_flags": ["highlight_washout"], "p1_flags": ["style_drift"], "defects": [{"defect_type": "highlight_washout"}]}
        return {"vqa_score": 82.0, "passed": False, "composite_score": 82.0, "drift_sigma": 2.4, "p0_flags": [], "p1_flags": ["style_drift"], "defects": [{"defect_type": "style_drift"}]}

    monkeypatch.setattr(job_manager, "run_comfyui_generation", fake_gen)
    monkeypatch.setattr(job_manager, "_safe_diagnose_project", fake_diag)
    monkeypatch.setattr(job_manager, "_safe_evaluate_panel_candidate", fake_eval)
    monkeypatch.setattr(job_manager, "_safe_polish_project_panels", lambda *a, **kw: {"ok": True, "panels_processed": 0, "actions": [], "skipped": []})
    monkeypatch.setattr(manager, "_finalize_compose", fake_finish)
    monkeypatch.setattr(manager, "_schedule_vram_release_if_idle", lambda *a: None)

    async def run():
        job = manager.start_job(
            None,
            {
                "mode": "novel2manga",
                "title": "零回退与局部自愈测试",
                "project_id": "zero_regress_test",
                "story": "林晓推开大门。陈默转过身说道：「欢迎回来。」窗外夜雨绵绵，灯光温暖明亮。",
                "pages": 1,
                "style": "full_color_anime",
                "provider": "comfyui",
                "architecture": "moss_image",
                "planner_mode": "offline",
                "max_repair_retries": 2,
                "max_total_repairs": 4,
            },
        )
        await manager._tasks[job["id"]]
        assert job["status"] == "done", job["error"]
        return job

    job = asyncio.run(run())
    pdir = tmp_path / "zero_regress_test"

    # (a) p1_1 used localized inpaint with mask on Attempt 1 and committed strictly better winner!
    p1_calls = [c for c in repair_calls if c["pid"] == "p1_1"]
    assert len(p1_calls) == 1 and p1_calls[0]["mode"] == "inpaint" and p1_calls[0]["has_mask"] is True
    assert (pdir / "panels" / "p1_1.png").read_bytes() != initial_p1_bytes
    wb = json.loads((pdir / "workbench_meta.json").read_text(encoding="utf-8"))
    assert len(wb["panels"]["p1_1"]["repair_history"]) == 1
    assert wb["panels"]["p1_1"]["repair_history"][0]["vqa_after"] == pytest.approx(96.0)

    # (b) p1_2 tried 2 bounded attempts, rejected BOTH worse candidates, and kept baseline bytes untouched!
    p2_calls = [c for c in repair_calls if c["pid"] == "p1_2"]
    assert len(p2_calls) == 2
    assert (pdir / "panels" / "p1_2.png").read_bytes() == initial_p2_bytes

    # (c) Zero-defect panel p1_3 was NEVER re-rendered!
    assert all(c["pid"] != "p1_3" for c in repair_calls)
    assert job["quality_gate"]["gpu_repairs_run"] == 3
    # (d) Localized inpaint preserved full panel dimensions in workbench_meta (never shrunk to 512x512 crop!)
    assert wb["panels"]["p1_1"]["width"] >= 704


def test_clean_redraw_source_preserves_shaded_rubble_and_dark_sky_borders(tmp_path: Path) -> None:
    """Phase 4 regression: monochrome hatched corner rubble is NOT erased, and dark-sky top bands are NOT striped."""
    im = Image.new("RGB", (500, 700), (242, 242, 242))
    draw = ImageDraw.Draw(im)
    # Dark dramatic night sky covering top 40px (NOT a thin panel border!)
    draw.rectangle((0, 0, 500, 40), fill=(25, 25, 25))
    # Chaotic hatched rubble/anatomy in bottom-right corner (NOT a clean rectangular stamp box!)
    for off in range(0, 180, 6):
        draw.line((320 + off, 540, 500, 540 + off), fill=(20, 20, 20), width=3)
        draw.line((320, 540 + off, 320 + off, 700), fill=(30, 30, 30), width=2)
    src = tmp_path / "rubble_darksky.png"
    im.save(src)

    with Image.open(io.BytesIO(panel_ops.clean_redraw_source(src))) as out_im:
        out_arr = np.asarray(out_im.convert("RGB"), dtype=np.int16)
    orig_arr = np.asarray(im, dtype=np.int16)
    # Top dark sky untouched
    assert float((np.abs(out_arr[:35, :] - orig_arr[:35, :]).max(axis=2) > 8).mean()) < 0.02
    # Bottom-right hatched rubble untouched (no false barcode box!)
    assert float((np.abs(out_arr[540:, 330:] - orig_arr[540:, 330:]).max(axis=2) > 8).mean()) < 0.02


def test_quality_gate_rejects_tied_74_inpaint_and_full_rerender_ties(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phase 4 regression (menglong p2_3): NEVER commit a 74==74 tied localized inpaint or unresolved defect."""
    base_ev = {
        "vqa_score": 74.0,
        "passed": False,
        "composite_score": 74.0,
        "drift_sigma": 1.20,
        "p0_flags": [],
        "p1_flags": ["ai_baked_text_or_bubble"],
        "defects": [{"defect_type": "ai_baked_text_or_bubble", "severity": "high"}],
    }
    # Tied 74==74 with tiny 0.005 drift jitter & unresolved baked-text defect -> MUST BE REJECTED!
    tied_cand = {**base_ev, "drift_sigma": 1.195}
    assert job_manager._is_strict_repair_improvement(
        base_ev, tied_cand, used_inpaint=True, target_defects={"ai_baked_text_or_bubble"}
    ) is False
    assert job_manager._is_strict_repair_improvement(
        base_ev, tied_cand, used_inpaint=False, target_defects={"ai_baked_text_or_bubble"}
    ) is False
    # Localized inpaint that increases VQA but leaves target defect present -> MUST BE REJECTED!
    unfixed_inpaint = {**base_ev, "vqa_score": 80.0}
    assert job_manager._is_strict_repair_improvement(
        base_ev, unfixed_inpaint, used_inpaint=True, target_defects={"ai_baked_text_or_bubble"}
    ) is False
    # Localized inpaint that clears target defect AND raises VQA 74 -> 100 -> ACCEPTED!
    clean_cand = {
        "vqa_score": 100.0,
        "passed": True,
        "composite_score": 100.0,
        "drift_sigma": 1.25,
        "p0_flags": [],
        "p1_flags": [],
        "defects": [],
    }
    assert job_manager._is_strict_repair_improvement(
        base_ev, clean_cand, used_inpaint=True, target_defects={"ai_baked_text_or_bubble"}
    ) is True

    # End-to-end Quality Gate test verifying a 74->74 tied inpaint leaves disk bytes untouched!
    manager = job_manager.WorkbenchJobManager(tmp_path, "mock")
    orig_bytes = _make_textured_png((256, 256), (110, 125, 145))
    mutated_bytes = _make_textured_png((128, 128), (180, 90, 90))

    async def fake_gen(session, url, params, **kwargs):
        if params.get("mode") == "inpaint":
            return mutated_bytes, 777
        if params.get("repair_prompt"):
            return _make_textured_png((256, 256), (130, 130, 130)), 778
        return orig_bytes, 42

    async def fake_finish(job_id, work_dir):
        manager.jobs[job_id]["status"] = "done"

    monkeypatch.setattr(job_manager, "run_comfyui_generation", fake_gen)
    monkeypatch.setattr(manager, "_finalize_compose", fake_finish)
    monkeypatch.setattr(manager, "_schedule_vram_release_if_idle", lambda *a: None)
    monkeypatch.setattr(job_manager, "_safe_polish_project_panels", lambda *a, **kw: {"ok": True, "panels_processed": 0, "actions": [], "skipped": []})
    monkeypatch.setattr(
        job_manager,
        "_safe_diagnose_project",
        lambda *a, **kw: {
            "vqa_score": 74.0,
            "style_coherence_score": 92.0,
            "ready_for_release": False,
            "anchor_panel_id": "p1_1",
            "p0_count": 0,
            "p1_count": 1,
            "panel_plans": [
                {
                    "panel_id": "p1_1",
                    "page": 1,
                    "vqa_score": 74.0,
                    "drift_sigma": 1.20,
                    "p0_flags": [],
                    "p1_flags": ["ai_baked_text_or_bubble"],
                    "polish_only_sufficient": False,
                    "repair_route": "localized_inpaint",
                    "defects": [{"defect_type": "ai_baked_text_or_bubble", "severity": "high", "bbox_norm": [0.0, 0.68, 0.32, 0.74]}],
                }
            ],
        },
    )
    eval_calls = {"n": 0}

    def fake_eval(image, **kwargs):
        eval_calls["n"] += 1
        # Baseline scores 74.0 (drift 1.20); candidates tie at 74.0 with slightly lower drift 1.19!
        return {**base_ev, "drift_sigma": 1.20 if eval_calls["n"] == 1 else 1.19}

    monkeypatch.setattr(job_manager, "_safe_evaluate_panel_candidate", fake_eval)

    async def run():
        job = manager.start_job(
            None,
            {
                "mode": "novel2manga",
                "title": "防平局提交测试",
                "project_id": "no_tie_commit",
                "story": "他站在月光下拔出长刀。",
                "pages": 1,
                "style": "shonen_action_ink",
                "provider": "comfyui",
                "architecture": "anima",
                "planner_mode": "offline",
                "max_repair_retries": 2,
            },
        )
        await manager._tasks[job["id"]]
        assert job["status"] == "done", job["error"]
        return job

    job = asyncio.run(run())
    pdir = tmp_path / "no_tie_commit"
    expected_norm = panel_ops.normalize_panel_output(orig_bytes, True)
    assert (pdir / "panels" / "p1_1.png").read_bytes() == expected_norm
    assert job["quality_gate"]["repaired_panels"] == []


def test_render_comfy_panel_accepts_major_structure_rescue_on_smoky_low_chroma_panel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phase 4 regression (opm_mobi p1_5): accept VAEEncode structural rescue (-0.05 -> 0.90) even when smoky sky chroma is 7.5."""
    manager = job_manager.WorkbenchJobManager(tmp_path, "mock")
    manager.jobs["j1"] = {"logs": [], "events": [], "cancel_requested": False}

    # Source: 2 crisp diagonal stalks on pale sky
    src_im = Image.new("RGB", (256, 256), (205, 205, 205))
    d = ImageDraw.Draw(src_im)
    d.line((70, 250, 90, 80), fill=(25, 25, 25), width=8)
    d.line((180, 250, 165, 60), fill=(25, 25, 25), width=8)
    sbuf = io.BytesIO()
    src_im.save(sbuf, format="PNG")
    src_bytes = sbuf.getvalue()

    # Pass 1: completely unrelated high-chroma horizontal stripes (hallucinated RPG heroes, corr ~ 0)
    halluc = Image.new("RGB", (256, 256), (220, 60, 180))
    hd = ImageDraw.Draw(halluc)
    for y in range(20, 240, 24):
        hd.rectangle((0, y, 256, y + 10), fill=(40, 210, 90))
    hbuf = io.BytesIO()
    halluc.save(hbuf, format="PNG")
    halluc_bytes = hbuf.getvalue()

    # Retry: faithful structure matching source with subtle smoky-slate & violet tint (chroma ~ 7.5 < 12.0!)
    rescued = Image.new("RGB", (256, 256), (200, 204, 212))
    rd = ImageDraw.Draw(rescued)
    rd.line((70, 250, 90, 80), fill=(36, 28, 42), width=8)
    rd.line((180, 250, 165, 60), fill=(36, 28, 42), width=8)
    rbuf = io.BytesIO()
    rescued.save(rbuf, format="PNG")
    rescued_bytes = rbuf.getvalue()

    calls = {"n": 0}

    async def fake_gen(session, base, options, **kwargs):
        calls["n"] += 1
        options["_moss_source_edit"] = True
        return (halluc_bytes, 11) if calls["n"] == 1 else (rescued_bytes, 11)

    monkeypatch.setattr(job_manager, "run_comfyui_generation", fake_gen)
    params = {"architecture": "moss_image", "panel_id": "p1_5", "monochrome": False, "denoise": 1.0, "redraw_mode": "colorize"}
    out_png, _seed = asyncio.run(manager._render_comfy_panel("j1", None, "mock", params, src_bytes, "preserve", None))
    assert calls["n"] == 2
    assert out_png == rescued_bytes


def test_quality_gate_reverts_polish_when_style_coherence_drops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phase 5 regression: Quality Gate automatically reverts `polish_project_panels` if SL drops instead of rising."""
    manager = job_manager.WorkbenchJobManager(tmp_path, "mock")

    async def fake_gen(session, url, params, **kwargs):
        return _make_textured_png((256, 256)), 301

    async def fake_finish(job_id, work_dir):
        manager.jobs[job_id]["status"] = "done"

    polish_events: list[tuple[bool, list[str]]] = []

    def fake_polish(projects_dir, project_id, *, pages=None, panel_ids=None, harmonize_strength=None, revert=False, recompose=False):
        polish_events.append((bool(revert), list(panel_ids or [])))
        return {"ok": True, "panels_processed": len(panel_ids or []), "actions": [{"panel_id": p, "action": "ink_boost"} for p in (panel_ids or [])], "skipped": []}

    diag_seq = [
        {
            "vqa_score": 100.0,
            "style_coherence_score": 78.3,
            "ready_for_release": False,
            "anchor_panel_id": "p1_1",
            "p0_count": 0,
            "p1_count": 1,
            "panel_plans": [
                {
                    "panel_id": "p1_1",
                    "page": 1,
                    "vqa_score": 100.0,
                    "drift_sigma": 2.0,
                    "p0_flags": [],
                    "p1_flags": ["style_drift"],
                    "polish_only_sufficient": True,
                    "repair_route": "polish_only",
                    "defects": [{"defect_type": "style_drift", "severity": "medium"}],
                }
            ],
        },
        # After polish: Style Lock DROPPED 78.3 -> 77.6 -> must trigger automatic revert=True!
        {
            "vqa_score": 100.0,
            "style_coherence_score": 77.6,
            "ready_for_release": False,
            "anchor_panel_id": "p1_1",
            "p0_count": 0,
            "p1_count": 1,
            "panel_plans": [],
        },
    ]
    idx = {"i": 0}

    def fake_diag(projects_dir, project_id, *, target_score=90.0):
        res = diag_seq[min(idx["i"], len(diag_seq) - 1)]
        idx["i"] += 1
        return res

    monkeypatch.setattr(job_manager, "run_comfyui_generation", fake_gen)
    monkeypatch.setattr(job_manager, "_safe_polish_project_panels", fake_polish)
    monkeypatch.setattr(job_manager, "_safe_diagnose_project", fake_diag)
    monkeypatch.setattr(manager, "_finalize_compose", fake_finish)
    monkeypatch.setattr(manager, "_schedule_vram_release_if_idle", lambda *a: None)

    async def run():
        job = manager.start_job(
            None,
            {
                "mode": "novel2manga",
                "title": "润色零回退测试",
                "project_id": "polish_revert_test",
                "story": "他站在屋顶望向夕阳。",
                "pages": 1,
                "style": "full_color_anime",
                "provider": "comfyui",
                "architecture": "moss_image",
                "planner_mode": "offline",
                "max_repair_retries": 0,
            },
        )
        await manager._tasks[job["id"]]
        assert job["status"] == "done", job["error"]
        return job

    job = asyncio.run(run())
    assert (False, ["p1_1"]) in polish_events
    assert (True, ["p1_1"]) in polish_events
    assert job["quality_gate"]["polish_actions"] == []


def test_bubble_cleaner_preserves_ragged_sketch_face_and_fills_bw_bubble_bright(tmp_path: Path) -> None:
    """Phase 6 regression: ragged white-paper sketch faces (2 eyes) are untouched, and B&W bubbles surrounded by dark roofs fill bright (no dark smudge)."""
    # 1. Ragged white sketch face with 2 eyes (fill_ratio ~ 0.50 < 0.56) -> must NOT be erased!
    face_im = Image.new("RGB", (260, 260), (248, 248, 248))
    fd = ImageDraw.Draw(face_im)
    # Irregular jagged face contour with vertical forehead hatching & 2 eyes
    fd.polygon([(95, 70), (165, 70), (175, 110), (145, 165), (130, 145), (115, 165), (85, 110)], outline=(15, 15, 15), fill=(250, 250, 250))
    fd.ellipse((106, 102, 120, 112), fill=(20, 20, 20))
    fd.ellipse((140, 102, 154, 112), fill=(20, 20, 20))
    face_p = tmp_path / "sketch_face.png"
    face_im.save(face_p)
    assert ComfyUIProvider._suppress_source_bubbles_for_depth(str(face_p)) is None

    # 2. Compact white speech bubble surrounded by pitch-black train roof -> erased AND filled bright (>= 190, no charcoal smudge!)
    bub_im = Image.new("RGB", (512, 300), (240, 240, 240))
    bd = ImageDraw.Draw(bub_im)
    bd.rectangle((0, 0, 260, 150), fill=(22, 22, 22))
    bd.ellipse((45, 18, 175, 132), fill=(252, 252, 252), outline=(10, 10, 10), width=4)
    for gx in (74, 96, 118, 140):
        bd.line((gx, 52, gx + 4, 96), fill=(15, 15, 15), width=4)
    bub_p = tmp_path / "bw_dark_roof_bubble.png"
    bub_im.save(bub_p)
    cleaned = ComfyUIProvider._suppress_source_bubbles_for_depth(str(bub_p))
    assert cleaned is not None
    with Image.open(io.BytesIO(cleaned)) as out_im:
        patch = np.asarray(out_im.crop((68, 45, 152, 105)).convert("L"))
    assert float(patch.mean()) >= 190.0, f"Expected bright non-smudge fill, got mean={patch.mean():.1f}"


def test_quality_gate_style_only_heal_lifts_88_9_to_90plus_and_rolls_back_stalls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phase 6 regression (`menglong` 88.9): style-only P1 rerender commits strictly when SL rises >+0.5 and rolls back otherwise."""
    # Unit-check strict helper: VQA 100==100, P0=0, drift -0.20σ OR SL +1.5 -> accepted; drift -0.05σ & SL +0.2 -> rejected
    base_ev = {"vqa_score": 100.0, "passed": True, "composite_score": 96.0, "drift_sigma": 1.79, "p0_flags": [], "p1_flags": ["intra_page_style_jump"], "defects": []}
    assert job_manager._is_strict_repair_improvement(
        base_ev, {**base_ev, "drift_sigma": 1.55}, base_project_sl=88.9, cand_project_sl=94.0
    ) is True
    assert job_manager._is_strict_repair_improvement(
        base_ev, {**base_ev, "drift_sigma": 1.72}, base_project_sl=88.9, cand_project_sl=89.1
    ) is False

    # End-to-end Case A: style-only P1 outlier lifts project SL 88.9 -> 95.2 and commits cleanly!
    manager = job_manager.WorkbenchJobManager(tmp_path, "mock")
    base_bytes = _make_textured_png((256, 256), (95, 95, 95))
    better_bytes = _make_textured_png((256, 256), (135, 135, 135))

    async def fake_gen(session, url, params, **kwargs):
        if params.get("repair_prompt"):
            return better_bytes, 901
        return base_bytes, 101

    async def fake_finish(job_id, work_dir):
        manager.jobs[job_id]["status"] = "done"

    def fake_diag(projects_dir, project_id, *, target_score=90.0):
        p1_file = Path(projects_dir) / project_id / "panels" / "p1_1.png"
        norm_better = panel_ops.normalize_panel_output(better_bytes, True)
        healed = p1_file.is_file() and p1_file.read_bytes() == norm_better
        return {
            "vqa_score": 100.0,
            "style_coherence_score": 95.2 if healed else 88.9,
            "ready_for_release": healed,
            "anchor_panel_id": "p1_1",
            "p0_count": 0,
            "p1_count": 0 if healed else 1,
            "panel_plans": [] if healed else [
                {
                    "panel_id": "p1_1",
                    "page": 1,
                    "vqa_score": 100.0,
                    "drift_sigma": 1.79,
                    "p0_flags": [],
                    "p1_flags": ["intra_page_style_jump"],
                    "polish_only_sufficient": False,
                    "repair_route": "full_panel_rerender",
                    "defects": [{"defect_type": "intra_page_style_jump", "severity": "medium"}],
                }
            ],
        }

    def fake_eval(image, **kwargs):
        mean_l = float(np.asarray(image.convert("L")).mean())
        if mean_l > 115.0:
            return {"vqa_score": 100.0, "passed": True, "composite_score": 99.0, "drift_sigma": 0.90, "p0_flags": [], "p1_flags": [], "defects": []}
        return dict(base_ev)

    monkeypatch.setattr(job_manager, "run_comfyui_generation", fake_gen)
    monkeypatch.setattr(job_manager, "_safe_diagnose_project", fake_diag)
    monkeypatch.setattr(job_manager, "_safe_evaluate_panel_candidate", fake_eval)
    monkeypatch.setattr(job_manager, "_safe_polish_project_panels", lambda *a, **kw: {"ok": True, "panels_processed": 0, "actions": [], "skipped": []})
    monkeypatch.setattr(manager, "_finalize_compose", fake_finish)
    monkeypatch.setattr(manager, "_schedule_vram_release_if_idle", lambda *a: None)

    async def run():
        job = manager.start_job(
            None,
            {
                "mode": "novel2manga",
                "title": "画风单维自愈测试",
                "project_id": "sl_heal_test",
                "story": "他站在月光下拔出长刀。",
                "pages": 1,
                "style": "shonen_action_ink",
                "provider": "comfyui",
                "architecture": "anima",
                "planner_mode": "offline",
                "max_repair_retries": 2,
            },
        )
        await manager._tasks[job["id"]]
        assert job["status"] == "done", job["error"]
        return job

    job = asyncio.run(run())
    assert job["quality_gate"]["style_before"] == pytest.approx(88.9)
    assert job["quality_gate"]["style_after"] == pytest.approx(95.2)
    assert job["quality_gate"]["ready_for_release"] is True
    assert len(job["quality_gate"]["repaired_panels"]) == 1



