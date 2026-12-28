"""R5 Commercial Pipeline Upgrades Test Suite (Zero Live GPU Required).

Covers:
1. Step 0 universal white scan-margin trimming (`opm_mobi/p1_src2`, `opm_pdf/p2_src1`) + zero-FP white-sky guard.
2. Step 5a/5b rough-sketch katakana SFX cleaning (`ゴゴゴ`, `ズズズ`, hollow `イウウウ`) + halftone/colorize gate.
3. Monochrome B&W neutral luminance bubble fill (`comfyui.py:_suppress_source_bubbles_for_depth`).
4. Internal panel split prevention (`compile_moss_json_layout`, `TEXT_NEGATIVE`, wide-panel `pick_moss_panel_size`).
5. `internal_panel_split` defect-aware repair overrides (`moss_use_json_layout=False`, AR clamp, anti-split cues).
6. Local offline `WD14Tagger|pysssss` semantic tag filtering, disk cache, graceful fallback, and `webcomic_to_anime_color` calibration.
7. `workbench_meta.json["last_quality_gate"]` schema persistence in `_run_auto_quality_gate`.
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
    ColorMode,
    LocationBible,
    PageSpec,
    PanelRole,
    PanelSpec,
    ProjectManifest,
)
from mangaflow.core.styles import build_style_spec
from mangaflow.director.prompt_compiler import (
    FRAME_LOCK,
    TEXT_NEGATIVE,
    compile_moss_json_layout,
)
from mangaflow.providers.comfyui import ComfyUIProvider
from mangaflow_studio_core.job_manager import WorkbenchJobManager
from mangaflow_studio_core.panel_ops import (
    _extract_non_boilerplate_redraw_cues,
    _filter_wd14_tags_for_redraw,
    _tag_image_with_comfy_wd14,
    _trim_white_scan_margins,
    build_defect_repair_overrides,
    clean_redraw_source,
    pick_moss_panel_size,
    run_comfyui_generation,
)
from mangaflow_studio_core.pro_presets import get_comic_redraw_mode


def _make_manifest_for_layout(role: PanelRole, gen_size: tuple[int, int]) -> tuple[ProjectManifest, PanelSpec]:
    style = build_style_spec("full_color_anime")
    c1 = CharacterBible(
        id="c1",
        name="Elsa",
        gender_tag="1girl",
        slots=CharacterLayeredSlots(head="white bob hair, amber eyes", upper="cream pleated dress"),
    )
    c2 = CharacterBible(
        id="c2",
        name="Lin",
        gender_tag="1boy",
        slots=CharacterLayeredSlots(head="messy black hair, weary eyes", upper="brown canvas jacket"),
    )
    loc = LocationBible(
        id="loc1",
        name="Scrap Cliff",
        time_of_day="dusk",
        lighting="warm sunset amber rim light",
        architecture_and_props="overpass above scrap crater",
    )
    panel = PanelSpec(
        id="p1_1",
        page=1,
        index_in_page=1,
        role=role,
        rect=(44, 44, gen_size[0], gen_size[1]),
        gen_size=gen_size,
        aspect_ratio="16:9",
        location_id="loc1",
        character_ids=["c1", "c2"],
        action_and_expression="Elsa stands on the left while Lin looks over from the right in the sunset dusk.",
    )
    manifest = ProjectManifest(
        project_id="r5_layout_test",
        title="r5_layout_test",
        style=style,
        characters=[c1, c2],
        locations=[loc],
        pages=[PageSpec(page=1, template_id="classic_2", panels=[panel])],
    )
    return manifest, panel


def test_step0_white_margin_trim_and_zero_fp(tmp_path: Path):
    # 1) Synthetic crop with 1px outermost gray scan whisker + 36px pure-white right gutter + black panel border
    im = Image.new("RGB", (600, 320), (140, 140, 140))
    draw = ImageDraw.Draw(im)
    # Interior artwork lines
    draw.rectangle([10, 10, 560, 310], fill=(175, 175, 175))
    draw.line([(562, 0), (562, 319)], fill=(15, 15, 15), width=3)
    # 36px pure-white gutter + 1px noisy rightmost whisker at x=599
    draw.rectangle([564, 0, 598, 319], fill=(255, 255, 255))
    draw.line([(599, 0), (599, 319)], fill=(230, 230, 230), width=1)

    trimmed = _trim_white_scan_margins(im)
    assert trimmed.width <= 566, f"Expected right white gutter trimmed, got width={trimmed.width}"
    assert trimmed.width >= 558
    assert trimmed.height == 320

    # 2) Zero-FP guard: open white sky panel with NO dark inner frame at outer 8% must NOT be cropped
    sky = Image.new("RGB", (600, 320), (255, 255, 255))
    sdraw = ImageDraw.Draw(sky)
    sdraw.rectangle([120, 180, 480, 315], fill=(95, 95, 95))
    sky_trimmed = _trim_white_scan_margins(sky)
    assert sky_trimmed.size == (600, 320)

    # 3) Real-crop sanity when local review outputs are present
    mobi_p1_2 = Path(r"D:\Projects\MangaWorkflow\mangaflow_outputs\r4_final_opm_mobi\source_crops\p1_src2.png")
    if mobi_p1_2.is_file():
        cleaned = clean_redraw_source(mobi_p1_2, redraw_mode="bw_to_full_color")
        with Image.open(io.BytesIO(cleaned)) as cim:
            assert cim.width <= 1125, f"Expected 52px white right margin trimmed from 1167px, got {cim.width}"
            arr = np.asarray(cim.convert("RGB"), dtype=np.float32)
            assert float((arr.max(axis=2) - arr.min(axis=2)).max()) <= 2.0


def test_step5_rough_sketch_sfx_cleaner_and_halftone_gate(tmp_path: Path):
    # 1) Thick pure-black brush-marker SFX (`ゴゴゴ`) in white sky + mid-gray character below
    im = Image.new("RGB", (440, 320), (255, 255, 255))
    d = ImageDraw.Draw(im)
    # 3 thick pure-black brush strokes in upper sky (12px thick -> survives MinFilter(5))
    for x0 in (40, 150, 260):
        d.rectangle([x0, 30, x0 + 52, 42], fill=(8, 8, 8))
        d.rectangle([x0 + 40, 30, x0 + 52, 78], fill=(8, 8, 8))
        d.rectangle([x0, 66, x0 + 52, 78], fill=(8, 8, 8))
        # Dakuten dots
        d.rectangle([x0 + 58, 26, x0 + 64, 38], fill=(8, 8, 8))
    # Thin 1px sketchy bridge + mid-gray shaded character face at bottom-center
    d.line([(20, 260), (420, 220)], fill=(30, 30, 30), width=1)
    d.ellipse([175, 165, 265, 255], fill=(112, 112, 112), outline=(20, 20, 20), width=2)
    p_thick = tmp_path / "sketch_thick.png"
    im.save(p_thick)

    cleaned_bytes = clean_redraw_source(p_thick, redraw_mode="webcomic_to_anime_color")
    with Image.open(io.BytesIO(cleaned_bytes)) as out_im:
        g = np.asarray(out_im.convert("L"), dtype=np.int16)
        # Upper sky SFX band should be cleanly erased to bright paper
        sky_dark = float((g[20:88, 30:340] < 80).mean())
        assert sky_dark < 0.015, f"Expected thick sky SFX erased, remaining dark={sky_dark:.4f}"
        # Mid-gray character face must remain 100% intact
        face_gray = float(g[195:230, 200:240].mean())
        assert 95.0 <= face_gray <= 130.0, f"Shaded face corrupted: mean={face_gray:.1f}"

    # 2) Hollow white-filled outlined katakana on left + shaded gray face on right
    im_h = Image.new("RGB", (440, 300), (255, 255, 255))
    dh = ImageDraw.Draw(im_h)
    # Two hollow white-filled black-outlined glyphs on left
    for gy in (35, 155):
        dh.rectangle([28, gy, 130, gy + 88], fill=(255, 255, 255), outline=(18, 18, 18), width=3)
    # Large shaded mid-gray face on right (>15% area)
    dh.ellipse([215, 25, 415, 275], fill=(108, 108, 108), outline=(18, 18, 18), width=3)
    p_hollow = tmp_path / "sketch_hollow.png"
    im_h.save(p_hollow)

    cleaned_h = clean_redraw_source(p_hollow, redraw_mode="webcomic_to_anime_color")
    with Image.open(io.BytesIO(cleaned_h)) as out_h:
        gh = np.asarray(out_h.convert("L"), dtype=np.int16)
        left_dark = float((gh[25:255, 20:145] < 110).mean())
        assert left_dark < 0.01, f"Expected hollow katakana erased, remaining dark={left_dark:.4f}"
        right_face = float(gh[100:200, 260:370].mean())
        assert 95.0 <= right_face <= 125.0

    # 3) Strict colorize gate: `bw_to_full_color` must NEVER erase thick black manga ink via Step 5
    cleaned_colorize = clean_redraw_source(p_thick, redraw_mode="bw_to_full_color")
    with Image.open(io.BytesIO(cleaned_colorize)) as out_c:
        gc = np.asarray(out_c.convert("L"), dtype=np.int16)
        assert float((gc[20:88, 30:340] < 80).mean()) > 0.08


def test_comfyui_monochrome_bubble_neutral_fill(tmp_path: Path):
    # B&W manga crop with dark ceiling + closed white speech bubble containing glyphs
    im = Image.new("RGB", (480, 320), (242, 242, 242))
    d = ImageDraw.Draw(im)
    # Dark crosshatched ceiling around top-left
    d.rectangle([0, 0, 220, 140], fill=(42, 42, 42))
    # Closed white speech bubble with black border + 4 dark glyphs inside
    d.ellipse([36, 22, 168, 118], fill=(252, 252, 252), outline=(10, 10, 10), width=3)
    for gx in (66, 86, 106, 126):
        d.rectangle([gx, 52, gx + 10, 86], fill=(15, 15, 15))
    fp = tmp_path / "bw_bubble.png"
    im.save(fp)

    cleaned = ComfyUIProvider._suppress_source_bubbles_for_depth(str(fp))
    assert cleaned is not None
    with Image.open(io.BytesIO(cleaned)) as cim:
        arr = np.asarray(cim.convert("RGB"), dtype=np.float32)
        # Strictly neutral monochrome fill — zero brown/chromatic tint
        chroma = float((arr.max(axis=2) - arr.min(axis=2)).max())
        assert chroma <= 1.5, f"Expected neutral monochrome fill, got chroma={chroma}"
        # Bubble interior glyphs must be cleared cleanly
        center_luma = float(arr[50:90, 62:142].mean())
        assert center_luma >= 170.0


def test_internal_panel_split_prevention_and_wide_size_clamp():
    # 1) Multi-char CLOSEUP (`p1_3`) and ultra-wide (`p2_1`, ar>=2.10) skip multi-box JSON split
    m_cu, p_cu = _make_manifest_for_layout(PanelRole.CLOSEUP, (1024, 1024))
    assert compile_moss_json_layout(p_cu, m_cu, width=1024, height=1024) is None

    m_uw, p_uw = _make_manifest_for_layout(PanelRole.ESTABLISHING, (1536, 640))
    assert compile_moss_json_layout(p_uw, m_uw, width=1536, height=640) is None

    # 2) Multi-char MEDIUM (`1344x768`) keeps contiguous mid-stage boxes with ZERO center gap
    m_med, p_med = _make_manifest_for_layout(PanelRole.MEDIUM, (1344, 768))
    layout = compile_moss_json_layout(p_med, m_med, width=1344, height=768)
    assert layout is not None and len(layout["items"]) == 2
    y0_l, x0_l, y1_l, x1_l = layout["items"][0]["bbox"]
    y0_r, x0_r, y1_r, x1_r = layout["items"][1]["bbox"]
    assert -672 < x0_l < x1_l == x0_r < x1_r < 672
    assert x1_l == 0 and x0_r == 0

    # 3) Front-loaded anti-split negatives & unified scene lock
    neg_low = TEXT_NEGATIVE.lower()
    for token in ("4koma", "comic strip", "diptych", "vertical divider", "white gutter", "panel grid"):
        assert token in neg_low
    assert "unified unbroken scene" in FRAME_LOCK.lower()

    # 4) Wide panel size clamp prevents 1536x640 4-koma strips while preserving existing canonical sizes
    w_wide, h_wide = pick_moss_panel_size(1152, 483)
    assert h_wide >= 704 and (w_wide / float(h_wide)) <= 2.22
    assert pick_moss_panel_size(1152, 564) == (1472, 720)
    assert pick_moss_panel_size(421, 564) == (1024, 1024)


def test_internal_panel_split_defect_repair_overrides():
    plan = {
        "panel_id": "p2_1",
        "defects": [{"defect_type": "internal_panel_split", "severity": "high"}],
        "p0_flags": ["internal_panel_split"],
    }
    ov = build_defect_repair_overrides(plan, {"seed": 42, "width": 1536, "height": 640}, attempt=1)
    assert ov["moss_use_json_layout"] is False
    assert ov["moss_json_prompt"] == ""
    assert ov["height"] >= 704
    assert ov["width"] / float(ov["height"]) <= 2.16
    assert "4koma" in ov["repair_negative"].lower()
    assert "white gutter" in ov["repair_negative"].lower()
    assert "unbroken continuous" in ov["repair_prompt"].lower()


def test_wd14_tag_filter_cache_fallback_and_webcomic_calibration(tmp_path: Path):
    # 1) Tag filtering strips medium/sketch/meta/text tags while preserving character/setting cues
    raw = "1boy, solo, monochrome, greyscale, comic, sketch, alien, horns, bald, pointy_ears, speech_bubble, japanese_text, white_background, ruins, smoke, energy_ball, 4koma, screentone"
    filtered = _filter_wd14_tags_for_redraw(raw)
    assert "alien" in filtered and "horns" in filtered and "pointy ears" in filtered and "ruins" in filtered
    for banned in ("monochrome", "greyscale", "comic", "sketch", "speech bubble", "japanese text", "white background", "4koma", "screentone"):
        assert banned not in filtered

    # 2) Boilerplate detector treats FULL offline pro_presets + Match-supplied + shojo style strings as boilerplate
    #    so local WD14Tagger|pysssss ALWAYS fires on offline comic redraw manifests!
    full_offline_prompt = (
        "Commercial theatrical full-color Japanese anime manga masterwork redraw elevating rough webcomic linework "
        "into Murata-grade heroic anatomy, crisp thin G-pen ink outlines, grounded deep ink shadows, balanced midtone "
        "exposure without highlight washout, rich cinematic cel-and-painterly lighting, atmospheric smoke and debris, "
        "dynamic kinetic motion, clean borderless full-bleed illustration. Match the supplied image exactly: "
        "wide horizontal staging, high key negative space. Keep the original subject count, facial features, gaze, "
        "clothing, pose, action direction, camera perspective, background landmarks and depth order. Restore the "
        "underlying scenery behind erased marks. Keep every subject inside the frame.. delicate Japanese shojo manga "
        "illustration, fine feathery maru-pen ink lineart, transparent hand-painted watercolor washes."
    )
    assert _extract_non_boilerplate_redraw_cues(full_offline_prompt, "wide horizontal staging, high key negative space") == ""
    assert _extract_non_boilerplate_redraw_cues("Commercial theatrical full-color Japanese anime manga masterwork redraw") == ""
    vlm_desc = _extract_non_boilerplate_redraw_cues(
        "Purple-skinned muscular horned alien villain standing atop ruined highway overpass surrounded by swirling dust clouds"
    )
    assert "horned alien villain" in vlm_desc

    # 3) Preset Anime LoRA strength capped at 0.18 on webcomic_to_anime_color to prevent 1girl sky phantoms
    rm = get_comic_redraw_mode("webcomic_to_anime_color")
    assert rm is not None
    assert rm["recommended_loras"][0]["strength"] == pytest.approx(0.18)

    # 4) Mocked ComfyUI WD14Tagger HTTP flow + disk cache + graceful 404 fallback
    src_crop = tmp_path / "p1_src2_clean.png"
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), (240, 240, 240)).save(buf, format="PNG")
    src_bytes = buf.getvalue()
    src_crop.write_bytes(src_bytes)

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

    call_counts = {"get": 0, "post": 0}

    class _FakeSession:
        def get(self, url: str, **kwargs):
            call_counts["get"] += 1
            if "object_info" in url:
                return _FakeResp(
                    200,
                    {
                        "WD14Tagger|pysssss": {
                            "input": {"required": {"model": [["wd-eva02-large-tagger-v3"], {}]}}
                        }
                    },
                )
            if "/history/" in url:
                return _FakeResp(
                    200,
                    {"pid_wd14": {"outputs": {"2": {"tags": ["1boy, monochrome, alien, horns, bald, ruins, comic"]}}}},
                )
            return _FakeResp(404, {})

        def post(self, url: str, **kwargs):
            call_counts["post"] += 1
            return _FakeResp(200, {"prompt_id": "pid_wd14"})

    tags1 = asyncio.run(
        _tag_image_with_comfy_wd14(
            _FakeSession(),  # type: ignore[arg-type]
            "http://127.0.0.1:8088",
            "mf_src.png",
            source_bytes=src_bytes,
            source_path=str(src_crop),
        )
    )
    assert "alien" in tags1 and "horns" in tags1 and "monochrome" not in tags1
    assert (tmp_path / ".wd14_tags_cache.json").is_file()
    assert call_counts["post"] == 1

    # Second call hits disk cache with 0 additional HTTP requests!
    tags2 = asyncio.run(
        _tag_image_with_comfy_wd14(
            _FakeSession(),  # type: ignore[arg-type]
            "http://127.0.0.1:8088",
            "mf_src.png",
            source_bytes=src_bytes,
            source_path=str(src_crop),
        )
    )
    assert tags2 == tags1
    assert call_counts["post"] == 1

    # Graceful 404 fallback when WD14 node is absent
    class _MissingSession:
        def get(self, url: str, **kwargs):
            return _FakeResp(404, {})

    missing_tags = asyncio.run(
        _tag_image_with_comfy_wd14(
            _MissingSession(),  # type: ignore[arg-type]
            "http://127.0.0.1:8088",
            "mf_src2.png",
            source_bytes=b"other-bytes",
        )
    )
    assert missing_tags == ""

    # 5) run_comfyui_generation wires edit_strength=0.72, moss_image_strength=0.72, Anime LoRA<=0.18,
    #    anti-phantom negatives, WD14 cue on full offline prompt, AND moss_use_json_layout=False
    captured_wf: list[dict[str, Any]] = []

    async def _fake_submit(session, base, wf, **kwargs):
        captured_wf.append(wf)
        return src_bytes

    async def _run_cal_check():
        with (
            patch("mangaflow_studio_core.panel_ops._comfy_upload_bytes", new=AsyncMock(return_value="up_src.png")),
            patch(
                "mangaflow_studio_core.panel_ops._probe_comfy_moss_nodes",
                new=AsyncMock(
                    return_value=(
                        {"ModelSamplingAuraFlow", "TextEncodeMOSSImageEdit", "FluxKontextImageScale"},
                        {
                            "moss_image_edit_lora_rank_64_bf16.safetensors",
                            r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors",
                        },
                        True,
                    )
                ),
            ),
            patch("mangaflow_studio_core.panel_ops._tag_image_with_comfy_wd14", new=AsyncMock(return_value="alien, horns, bald, ruins")),
            patch("mangaflow_studio_core.panel_ops._submit_comfyui_workflow_and_wait", side_effect=_fake_submit),
        ):
            await run_comfyui_generation(
                MagicMock(),
                "http://127.0.0.1:8088",
                {
                    "architecture": "moss_image",
                    "mode": "i2i",
                    "source_panel_path": str(src_crop),
                    "redraw_mode_id": "webcomic_to_anime_color",
                    "prompt_natural": full_offline_prompt,
                    "beat_summary": "wide horizontal staging, high key negative space",
                    "width": 1024,
                    "height": 1024,
                    "seed": 123,
                },
                source_image_bytes=src_bytes,
            )
            # Also verify moss_use_json_layout=False drops moss_json_prompt on split retry!
            await run_comfyui_generation(
                MagicMock(),
                "http://127.0.0.1:8088",
                {
                    "architecture": "moss_image",
                    "mode": "t2i",
                    "moss_use_json_layout": False,
                    "moss_json_prompt": '{"summary":{"caption":"SHOULD_NOT_USE"},"items":[]}',
                    "prompt_natural": "unified single scene of two characters talking in a warm workshop",
                    "width": 1344,
                    "height": 768,
                    "seed": 456,
                },
            )

    asyncio.run(_run_cal_check())
    assert len(captured_wf) == 2
    wf_redraw, wf_split_retry = captured_wf
    assert "Recognized scene subjects and details: alien, horns, bald, ruins" in wf_redraw["4"]["inputs"]["prompt"]
    assert "Completely paint over ALL white paper" in wf_redraw["4"]["inputs"]["prompt"]
    assert "empty dramatic sunset sky and billowing smoke" in wf_redraw["4"]["inputs"]["prompt"]
    assert "uncolored white paper" in wf_redraw["5"]["inputs"]["text"]
    assert "1girl, anime girl" in wf_redraw["5"]["inputs"]["text"]
    assert "ghost face, double exposure" in wf_redraw["5"]["inputs"]["text"]
    assert wf_redraw["4"]["inputs"]["image_strength"] == pytest.approx(0.72)
    lora_strengths = {
        v["inputs"]["lora_name"]: v["inputs"]["strength_model"]
        for v in wf_redraw.values()
        if v.get("class_type") == "LoraLoaderModelOnly"
    }
    assert lora_strengths["moss_image_edit_lora_rank_64_bf16.safetensors"] == pytest.approx(0.72)
    assert lora_strengths[r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors"] == pytest.approx(0.18)

    split_prompt = wf_split_retry["4"]["inputs"]["text"]
    assert "SHOULD_NOT_USE" not in split_prompt
    assert "unified single scene" in split_prompt


def test_quality_gate_persists_last_quality_gate_in_workbench_meta(tmp_path: Path):
    projects_dir = tmp_path / "projects"
    pid = "r5_gate_persist"
    work_dir = projects_dir / pid
    (work_dir / "panels").mkdir(parents=True)
    img_path = work_dir / "panels" / "p1_1.png"
    Image.new("RGB", (512, 512), (180, 175, 170)).save(img_path)

    manifest, pnl = _make_manifest_for_layout(PanelRole.MEDIUM, (1024, 1024))
    manifest.project_id = pid
    pnl.image_path = str(img_path)
    (work_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    (work_dir / "workbench_meta.json").write_text(json.dumps({"defaults": {}}, indent=2), encoding="utf-8")

    mgr = WorkbenchJobManager(projects_dir, "http://127.0.0.1:8088")
    job_id = "job_persist_1"
    mgr.jobs[job_id] = {
        "id": job_id,
        "project_id": pid,
        "pages": [{"page": 1, "panels": [{"id": "p1_1"}]}],
        "logs": [],
        "events": [],
        "cancel_requested": False,
    }

    fake_diag = {
        "ready_for_release": True,
        "vqa_score": 96.0,
        "style_coherence_score": 94.5,
        "anchor_panel_id": "p1_1",
        "p0_count": 0,
        "p1_count": 0,
        "panel_plans": [{"panel_id": "p1_1", "vqa_score": 96.0, "p0_flags": [], "p1_flags": []}],
    }

    with (
        patch("mangaflow_studio_core.job_manager._safe_ensure_style_anchor", return_value={"anchor_panel_id": "p1_1"}),
        patch("mangaflow_studio_core.job_manager._safe_diagnose_project", return_value=fake_diag),
    ):
        summary = asyncio.run(
            mgr._run_auto_quality_gate(
                job_id,
                MagicMock(),
                work_dir,
                manifest,
                list(manifest.pages),
                {},
                {"auto_quality_gate": True, "max_repair_retries": 2, "provider": "comfyui", "architecture": "moss_image"},
            )
        )

    assert summary["ready_for_release"] is True
    assert summary["before_vqa"] == 96.0 and summary["after_vqa"] == 96.0
    assert summary["before_sl"] == 94.5 and summary["after_sl"] == 94.5

    wb_saved = json.loads((work_dir / "workbench_meta.json").read_text(encoding="utf-8"))
    lqg = wb_saved.get("last_quality_gate")
    assert isinstance(lqg, dict)
    for key in (
        "updated_at",
        "enabled",
        "before_vqa",
        "after_vqa",
        "before_sl",
        "after_sl",
        "anchor_panel_id",
        "repaired_panels",
        "polish_applied",
        "polish_reverted",
        "ready_for_release",
    ):
        assert key in lqg, f"Missing locked contract key '{key}' in last_quality_gate"
    assert lqg["enabled"] is True
    assert lqg["anchor_panel_id"] == "p1_1"
    assert lqg["ready_for_release"] is True
    assert lqg["polish_applied"] is False
    assert lqg["polish_reverted"] is False
