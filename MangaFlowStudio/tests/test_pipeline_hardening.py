"""CPU-only pipeline integration tests. All ComfyUI submits are intercepted in memory."""

from __future__ import annotations

import asyncio
import io
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mangaflow_studio_core import job_manager, lettering_export as lettering, offline_planner as planner
from mangaflow_studio_core import panel_ops, pipeline_steps
from mangaflow_studio_core.project_service import resolve_project_asset
from mangaflow.core.models import ProjectManifest
from mangaflow.director.prompt_compiler import FRAME_LOCK, compile_moss_panel_prompt, compile_panel_prompts
from mangaflow.postprocess import compositor


def _png(color=(225, 76, 20)) -> bytes:
    buf = io.BytesIO()
    im = Image.new("RGB", (256, 256), color)
    ImageDraw.Draw(im).rectangle((50, 60, 170, 190), fill=(30, 82, 245))
    im.save(buf, format="PNG")
    return buf.getvalue()


def _frames(root: Path, count: int) -> list[Path]:
    root.mkdir(parents=True, exist_ok=True)
    result = []
    for index in range(count):
        path = root / f"still_{index + 1}.png"
        Image.new("RGB", (276, 356), (20 + index * 16, 60, 130)).save(path)
        result.append(path)
    return result


def _comic(tmp_path: Path, sources, **kwargs):
    return planner.build_offline_comic_manifest(
        project_id="redraw", title="原漫画", work_dir=tmp_path / "redraw",
        style_preset="full_color_anime", source_inputs=sources, **kwargs,
    )


def _novel(tmp_path: Path, story: str, **kwargs):
    return planner.build_offline_novel_manifest(
        project_id="story", title="不应烤进画面的书名", work_dir=tmp_path / "story",
        story_text=story, style_preset="shonen_action_ink", pages_count=kwargs.pop("pages_count", 1), **kwargs,
    )


@pytest.mark.parametrize("mode", ["auto", "bw_to_full_color", "bw_remaster_hd", "webcomic_to_anime_color"])
@pytest.mark.parametrize("direction", ["rtl", "ltr"])
def test_real_gutter_segmentation_and_archival_boxes(tmp_path, mode, direction):
    im = Image.new("RGB", (800, 1000), "white")
    draw = ImageDraw.Draw(im)
    for i, box in enumerate(((35, 35, 380, 466), (415, 35, 765, 466), (35, 525, 765, 965))):
        draw.rectangle(box, fill=(70 + 50 * i,) * 3, outline="black", width=6)
    path = tmp_path / "scan.png"
    im.save(path)
    manifest = _comic(tmp_path, [path], redraw_mode=mode, style_overrides={"reading_direction": direction})
    panels = manifest.pages[0].panels
    assert len(panels) == 3
    assert (panels[0].rect[0] > panels[1].rect[0]) == (direction == "rtl")
    assert panels[2].rect[1] > panels[0].rect[1]
    assert (manifest.style.color_mode.value == "monochrome") == (mode == "bw_remaster_hd")
    assert manifest.pages[0].source_manga_page_path == manifest.source_pages[0]
    for panel in panels:
        info = manifest.metadata["source_panels"][panel.id]
        x, y, w, h = info["source_rect"]
        assert info["source_panel_path"] == panel.redraw_source_path
        with Image.open(info["raw_panel_path"]) as raw:
            assert raw.tobytes() == im.crop((x, y, x + w, y + h)).tobytes()
        assert Path(panel.redraw_source_path).is_file()
        assert panel.prompt_natural.isascii() and "original subject count" in panel.prompt_natural
        assert FRAME_LOCK in panel.prompt_danbooru
        assert "watermark" in panel.negative_prompt and "legacy speech bubble" in panel.negative_prompt


@pytest.mark.parametrize("layout", ["repanel", "recompose"])
def test_full_bleed_frames_are_bound_exactly_once_with_partial_tail(tmp_path, layout):
    paths = _frames(tmp_path / "source", 6)
    manifest = _comic(tmp_path, [paths[0].parent], max_pages=2, page_start=2, page_end=6, redraw_layout_mode=layout)
    assert [len(pg.panels) for pg in manifest.pages] == [4, 1]
    assert len(manifest.source_pages) == 5
    assert len({p.redraw_source_path for p in manifest.all_panels()}) == 5
    for index, panel in enumerate(manifest.all_panels()):
        with Image.open(paths[index + 1]) as original, Image.open(panel.redraw_source_path) as clean:
            assert original.size == clean.size
            assert original.tobytes() == clean.tobytes()
        assert manifest.metadata["source_panels"][panel.id]["source_page_path"] == manifest.source_pages[index]
    assert all(Path(page.source_manga_page_path).is_file() for page in manifest.pages)


def test_one_page_budget_consumes_four_frames_and_never_slices_one(tmp_path):
    paths = _frames(tmp_path / "frames", 6)
    group = _comic(tmp_path, paths, max_pages=1, redraw_layout_mode="repanel")
    assert len(group.pages) == 1 and len(group.pages[0].panels) == 4
    assert len(group.source_pages) == 4
    single = _comic(tmp_path, paths[:1], max_pages=1, redraw_layout_mode="recompose")
    assert len(single.pages[0].panels) == 1
    with Image.open(single.pages[0].panels[0].redraw_source_path) as im:
        assert im.size == (276, 356)


def test_detector_error_is_not_a_fake_full_page(tmp_path, monkeypatch):
    from mangaflow.director import manga_redraw

    def broken(*args, **kwargs):
        raise RuntimeError("segmentation failed")

    monkeypatch.setattr(manga_redraw, "detect_panels_from_page", broken)
    with pytest.raises(RuntimeError, match="segmentation failed"):
        _comic(tmp_path, _frames(tmp_path / "frames", 1))


def test_preclean_preserves_raw_source_and_removes_enclosed_letters(tmp_path):
    src = Image.new("RGB", (480, 480), (96, 106, 128))
    d = ImageDraw.Draw(src)
    d.ellipse((70, 80, 218, 204), fill="white", outline="black", width=3)
    for x in (110, 133, 156, 179):
        d.rectangle((x, 128, x + 7, 155), fill="black")
    for x in (374, 388, 402, 416):
        d.rectangle((x, 452, x + 5, 465), fill=(250, 25, 7))
    path = tmp_path / "balloon.png"
    src.save(path)
    with Image.open(io.BytesIO(panel_ops.clean_redraw_source(path))) as cleaned:
        assert cleaned.getpixel((135, 134)) != (0, 0, 0)
        assert cleaned.getpixel((390, 459)) != (250, 25, 7)
        assert cleaned.getpixel((240, 240)) == src.getpixel((240, 240))
    with Image.open(path) as raw:
        assert raw.tobytes() == src.tobytes()


def _workflow(**kwargs):
    return panel_ops._build_comfyui_workflow(
        prompt="dynamic movement", negative="letters", width=768, height=992,
        seed=11, steps=12, cfg=4.0, sampler_name="euler", scheduler="simple",
        model_name="model.safetensors", source_panel_path="crop.png", **kwargs,
    )


@pytest.mark.parametrize("architecture", ["moss_image", "anima"])
def test_missing_or_unuploaded_source_fails_closed(tmp_path, architecture):
    with pytest.raises(ValueError, match="uploaded image"):
        _workflow(architecture=architecture)
    with pytest.raises(FileNotFoundError):
        asyncio.run(panel_ops.run_comfyui_generation(None, "mock", {"source_panel_path": "absent.png"}))
    with pytest.raises(FileNotFoundError):
        panel_ops.bind_panel_source(tmp_path, {"mode": "manga2manga"}, {}, {"id": "p1_1"}, {})


@pytest.mark.parametrize("architecture", ["anima", "moss_image"])
def test_vae_fallback_never_becomes_empty_latent(architecture):
    wf = _workflow(architecture=architecture, uploaded_image_name="original.png", mode="t2i",
                   available_nodes=set(), denoise=1.0, vae_tiled=True)
    sampler = wf["7"]["inputs"]
    assert sampler["latent_image"] == ["6", 0] and sampler["denoise"] <= 0.68
    assert wf["6"]["class_type"] == "VAEEncodeTiled"
    assert wf["6"]["inputs"]["pixels"] == ["11", 0]
    assert wf["11"]["inputs"]["image"] == ["10", 0]
    assert wf["10"]["inputs"]["image"] == "original.png"
    assert not any(n["class_type"].startswith("Empty") for n in wf.values())


def test_moss_depth_is_connected_to_both_conditioning_and_sampler(monkeypatch):
    raw = _png()
    upload = AsyncMock(return_value="src.png")
    submit = AsyncMock(return_value=raw)
    caps = ({"MOSSImageControl", "DepthAnythingV2Preprocessor"}, {"moss_image_color_depth_control.safetensors"}, True)
    monkeypatch.setattr(panel_ops, "_comfy_upload_bytes", upload)
    monkeypatch.setattr(panel_ops, "_probe_comfy_moss_nodes", AsyncMock(return_value=caps))
    monkeypatch.setattr(panel_ops, "_submit_comfyui_workflow_and_wait", submit)
    params = {"source_panel_path": "source.png", "mode": "t2i", "architecture": "moss_image",
              "prompt_natural": "old 中文文字", "monochrome": True}
    asyncio.run(panel_ops.run_comfyui_generation(None, "mock", params, source_image_bytes=raw))
    assert upload.await_args.args[2] == raw
    wf = submit.await_args.args[2]
    sampler = wf["7"]["inputs"]
    model = wf[sampler["model"][0]]
    assert model["class_type"] == "LoraLoaderModelOnly"
    assert model["inputs"]["lora_name"] in caps[1]
    assert sampler["positive"] == ["depth_control", 0] and sampler["negative"] == ["depth_control", 1]
    assert wf["depth_control"]["class_type"] == "MOSSImageControl"
    assert wf["depth_control"]["inputs"]["depth_map"] == ["depth_scale", 0]
    assert wf["depth_scale"]["inputs"]["image"] == ["depth", 0]
    assert wf["depth"]["inputs"]["image"] == wf["6"]["inputs"]["pixels"] == ["11", 0]
    assert wf["4"]["inputs"]["text"].isascii() and FRAME_LOCK in wf["4"]["inputs"]["text"]
    assert "monochrome" in wf["4"]["inputs"]["text"]
    assert "watermark" in wf["5"]["inputs"]["text"]


@pytest.mark.parametrize("node", ["AnimaLLLiteApply", "AnimaLLLiteApply_sdscripts"])
def test_anima_lllite_is_in_sampler_model_path(node):
    wf = _workflow(architecture="anima", available_nodes={node, "ModelPatchLoader"}, mode="i2i",
                   uploaded_image_name="clean.png", anima_lllite_model="anima-lllite.safetensors")
    assert wf["7"]["inputs"]["model"] == ["lllite", 0]
    assert wf["lllite"]["class_type"] == node
    assert wf["lllite"]["inputs"]["image"] == ["11", 0]
    assert wf["7"]["inputs"]["latent_image"] == ["6", 0]
    if node == "AnimaLLLiteApply":
        assert wf["lllite"]["inputs"]["model_patch"] == ["patch", 0]
        assert wf["patch"]["inputs"]["name"] == "anima-lllite.safetensors"
    else:
        assert wf["lllite"]["inputs"]["lllite_name"] == "anima-lllite.safetensors"


def test_no_prose_chapter_title_or_quoted_dialogue_even_after_recompile(tmp_path):
    story = '第六章 不要写出这行\n大学寝室里，林雨问：“白纸上的Xylophone去哪了？”\n室友笑着回答：“我没看见。”'
    manifest = _novel(tmp_path, story, pages_count=2, include_cover=True)
    assert len(manifest.pages[0].panels) == 1
    assert manifest.pages[0].panels[0].texts[0].text == manifest.title
    assert any("Xylophone" in t.text for p in manifest.all_panels() for t in p.texts)
    manifest = ProjectManifest.model_validate_json((tmp_path / "story" / "manifest.json").read_text(encoding="utf-8"))
    for panel in manifest.all_panels():
        nat, dan, neg = compile_panel_prompts(panel, manifest)
        assert (nat, dan, neg) == (panel.prompt_natural, panel.prompt_danbooru, panel.negative_prompt)
        for positive in (nat, dan, compile_moss_panel_prompt(panel, manifest, width=1344, height=800)):
            assert positive.isascii() and "Xylophone" not in positive
            assert FRAME_LOCK in positive
        assert all(tag in neg for tag in ("watermark", "speech bubble", "garbled text", "inset panel", "full color"))
        assert "monochrome" in nat and "screentone" in dan


def test_moss_json_layout_is_valid_and_wordless(tmp_path):
    manifest = _novel(tmp_path, "宿舍里她抬起了头。")
    panel = manifest.pages[0].panels[0]
    panel.character_ids = [manifest.characters[0].id]
    prompt = compile_moss_panel_prompt(panel, manifest, width=1344, height=800)
    parsed = json.loads(prompt)
    assert FRAME_LOCK in parsed["summary"]["caption"]
    assert parsed["items"] and len(parsed["items"][0]["bbox"]) == 4
    assert all(item["caption"].isascii() for item in parsed["items"])


@pytest.mark.parametrize(("story", "cues"), [
    ("室友回到大学寝室，她在床铺边看电脑。", ("campus", "dormitory", "bunk beds")),
    ("游戏中剑客御剑飞过江湖中的古桥。", ("wuxia", "hanfu", "sword")),
    ("副本里的魔法师挥动魔杖迎战巨龙BOSS！", ("western fantasy", "dungeon", "boss", "armor")),
    ("学生在篮球场运球。", ("sports court", "jersey")),
    ("经理回到了办公室。", ("office", "business shirt")),
    ("义体机器人靠在飞船的舱壁上。", ("cyberpunk", "circuitry")),
    ("侦探在案发现场寻找线索。", ("detective", "evidence")),
])
def test_visual_world_has_local_setting_and_costumes(tmp_path, story, cues):
    p = _novel(tmp_path, story).pages[0].panels[0]
    for field in (p.prompt_natural.lower(), p.prompt_danbooru.lower()):
        assert all(cue in field for cue in cues), field


def test_switch_login_return_and_continuation_do_not_leak_wardrobe(tmp_path):
    manifest = _novel(tmp_path, "她在大学寝室打开电脑。她登录游戏进入江湖。她轻轻地笑了。她下线回到宿舍。")
    panels = manifest.pages[0].panels
    assert "dormitory" in panels[0].prompt_natural
    assert all("hanfu" in p.prompt_natural and "student" not in p.prompt_natural for p in panels[1:3])
    assert "dormitory" in panels[3].prompt_natural and "hanfu" not in panels[3].prompt_natural
    assert not panels[1].include_prev_panel_ref and not panels[3].include_prev_panel_ref
    new = planner.append_offline_novel_pages(manifest, pages_to_add=1,
                                            story_excerpt="她上线了。想起小时候的学校。回过神来。",
                                            work_dir=tmp_path / "story")
    assert new[0].page == 2
    assert "wuxia" in new[0].panels[0].prompt_natural
    assert "flashback" in new[0].panels[1].prompt_natural
    assert "wuxia" in new[0].panels[2].prompt_natural


def test_stat_noise_removed_and_short_speech_is_never_repeated(tmp_path):
    manifest = _novel(tmp_path, '战力排行榜\n1.勇士 4567 7890 9865\n等级：12399\n她说：“BOSS来了！”')
    overlays = [t.text for p in manifest.all_panels() for t in p.texts]
    assert overlays.count("BOSS来了！") == 1
    assert not any("排行榜" in p.beat_summary or "12399" in p.beat_summary for p in manifest.all_panels())


def test_diagonal_pair_uses_different_camera_subject_and_scale(tmp_path):
    manifest = _novel(tmp_path, "战斗突然爆发！冲锋！挥剑！一拳打倒敌人！巨龙反击！")
    page = manifest.pages[0]
    assert page.template_id in planner.DIAGONAL_TEMPLATE_IDS and len(page.panels) == 5
    for a, b in zip(page.panels, page.panels[1:]):
        assert a.role != b.role and a.camera_angle != b.camera_angle
        assert a.camera_angle in a.prompt_natural and b.camera_angle in b.prompt_danbooru
    assert page.panels[-1].role.value == "impact"


def test_cover_reserves_real_pixels_for_title(tmp_path):
    manifest = _novel(tmp_path, "校园里的女孩。", include_cover=True, cover_full_color=True)
    panel = manifest.pages[0].panels[0]
    assert len(panel.texts) == 1 and panel.texts[0].pos[1] < 0.12
    assert "middle third" in panel.prompt_natural and "monochrome" not in panel.prompt_natural
    art = tmp_path / "portrait.png"
    Image.new("RGB", (400, 560), (242, 40, 80)).save(art)
    scene = {
        "canvas_width": 400, "canvas_height": 560,
        "panels": [{"id": panel.id, "rect": [0, 0, 400, 560], "image_path": str(art), "bleed": True}],
        "bubbles": [{"panel_id": panel.id, "kind": "title", "x": 200, "y": 180,
                     "text": manifest.title, "font_size": 40}],
    }
    pixels = np.asarray(lettering.render_scene_page_image(tmp_path, {}, scene, {}, resolve_project_asset))
    assert pixels[:90, :, 0].min() < 80
    assert np.all(pixels[100:450, 180:220] == [242, 40, 80])


@pytest.mark.parametrize("word", ["YAYao", "4000", "BOSS", "HP99", "108", "PR3-7150", "ABCD1234567890XYZ"])
def test_atomic_identifiers_in_both_renderers(word):
    for limit in range(3, 10):
        value = "「现在轮到" + word + "出场了！」"
        cols = lettering.layout_vertical_columns(value, limit)
        assert sum(word in col for col in cols) == 1
        core = compositor._wrap_text_columns_vertical(value, limit)
        assert sum(word in col for col in core) == 1
        assert all(col[0] not in "！。？」" for col in core)


def test_long_dialogue_measured_and_rendered_inside_panel():
    rect = [55, 48, 325, 314]
    value = "YAYao快来，这里还有4000点！BOSS还有HP99！" * 3
    bubble = lettering.solve_panel_bubble_layout(
        [{"kind": "speech", "text": value, "x": 80, "y": 70, "font_size": 38}],
        rect, 450, 420,
    )[0]
    assert 7 <= bubble["font_size"] < 38
    rx, ry, tw, th = lettering.measure_bubble_shell(
        value, kind="speech", orient="vertical", fs=bubble["font_size"], max_col_chars=bubble["_max_col_chars"],
    )
    assert tw < rx * 2 <= rect[2] and th < ry * 2 <= rect[3]
    image = Image.new("RGBA", (450, 420))
    lettering._draw_bubble_on_image(image, bubble, rect)
    x0, y0, x1, y1 = image.getbbox()
    assert 55 <= x0 < x1 <= 380 and 48 <= y0 < y1 <= 362


def test_right_edge_is_a_single_rule_and_matches_overlay(tmp_path):
    source = tmp_path / "panel.png"
    art = Image.new("RGB", (240, 240), (152, 152, 152))
    draw = ImageDraw.Draw(art)
    draw.rectangle((234, 0, 239, 239), fill="white")
    draw.line((233, 0, 233, 239), fill="black", width=2)
    art.save(source)
    scene = {"canvas_width": 280, "canvas_height": 280, "border_width": 3,
             "panels": [{"id": "p1_1", "rect": [20, 20, 240, 240], "image_path": str(source)}]}
    result = lettering.render_scene_page_image(tmp_path, {}, scene, {}, resolve_project_asset)
    overlay = lettering.render_scene_bubbles_overlay_rgba({}, scene, {})
    assert np.flatnonzero(np.asarray(result)[140, :, 0] < 60).tolist() == [20, 21, 22, 257, 258, 259]
    assert np.flatnonzero(np.asarray(overlay)[140, :, 3]).tolist() == [20, 21, 22, 257, 258, 259]


@pytest.mark.parametrize("mode", ["comic_to_manga", "novel_to_manga"])
def test_job_id_reservation_and_full_render_color_lock(tmp_path, monkeypatch, mode):
    manager = job_manager.WorkbenchJobManager(tmp_path, "mock")
    sent = []

    async def generate(session, url, params, **kwargs):
        sent.append((params, kwargs))
        return _png(), 17

    async def finish(job_id, work_dir):
        manager.jobs[job_id]["status"] = "done"

    monkeypatch.setattr(job_manager, "run_comfyui_generation", generate)
    monkeypatch.setattr(manager, "_finalize_compose", finish)
    monkeypatch.setattr(manager, "_schedule_vram_release_if_idle", lambda *a: None)
    payload = {"mode": mode, "project_id": "safe_ID-12", "story": "他在校园。", "pages": 1,
               "planner_mode": "offline", "style": "monochrome_seinen"}
    if mode == "comic_to_manga":
        payload.update(inputs=[str(p) for p in _frames(tmp_path / "src", 4)], redraw_layout_mode="repanel",
                       redraw_mode="bw_remaster_hd", fidelity=1.0)

    async def run():
        job = manager.start_job(None, payload)
        assert job["project_id"] == "safe_ID-12"
        await manager._tasks[job["id"]]
        assert job["status"] == "done", job["error"]

    asyncio.run(run())
    assert sent
    for params, kwargs in sent:
        if mode == "comic_to_manga":
            assert params["mode"] == "i2i" and params["denoise"] == pytest.approx(0.48)
            assert kwargs["source_image_bytes"] == Path(params["source_panel_path"]).read_bytes()
        with Image.open(tmp_path / payload["project_id"] / "panels" / f"{params['panel_id']}.png") as result:
            assert np.ptp(np.asarray(result), axis=-1).max() == 0
            assert np.ptp(np.asarray(result)) > 0
    if mode == "comic_to_manga":
        assert len(sent) == len({p["source_panel_path"] for p, _ in sent}) == 4


def test_atomic_same_second_collision_and_invalid_project_id(tmp_path, monkeypatch):
    monkeypatch.setattr(job_manager.time, "strftime", lambda *a: "20260101_000000")
    first = job_manager._reserve_project_dir(tmp_path, "", "项目_23")
    marker = first / "existing.txt"
    marker.write_text("unchanged")
    second = job_manager._reserve_project_dir(tmp_path, "", "项目_23")
    third = job_manager._reserve_project_dir(tmp_path, "", "项目_23")
    assert first.name == "项目_23" and second.name == "项目_23_20260101_000000"
    assert third not in (first, second) and marker.read_text() == "unchanged"
    for invalid in ("../escape", "D:/outside", "bad\\path", "NUL", "COM1"):
        with pytest.raises(ValueError):
            job_manager._reserve_project_dir(tmp_path, "", invalid)


def test_single_panel_retry_overrides_t2i_and_preserves_grayscale(tmp_path, monkeypatch):
    manifest = _comic(tmp_path, _frames(tmp_path / "source", 1), redraw_mode="bw_remaster_hd")
    panel = manifest.pages[0].panels[0]
    generate = AsyncMock(return_value=(_png(), 37))
    monkeypatch.setattr(panel_ops, "run_comfyui_generation", generate)
    payload = {"mode": "t2i", "project_id": "redraw", "panel_id": panel.id, "denoise": 1.0}
    result = asyncio.run(panel_ops.execute_panel_operation(session=None, projects_dir=tmp_path,
                                                          comfy_url="mock", payload=payload))
    assert generate.await_args.args[2]["mode"] == "i2i"
    assert generate.await_args.kwargs["source_image_bytes"] == Path(panel.redraw_source_path).read_bytes()
    assert generate.await_args.args[2]["denoise"] <= 0.68
    with Image.open(result["output_path"]) as image:
        assert np.ptp(np.asarray(image), axis=2).max() == 0
    Path(panel.redraw_source_path).unlink()
    with pytest.raises(FileNotFoundError):
        asyncio.run(panel_ops.execute_panel_operation(session=None, projects_dir=tmp_path,
                                                      comfy_url="mock", payload=payload))
    assert generate.await_count == 1


def test_full_color_cover_exception_and_normal_color_preservation():
    raw = _png()
    assert panel_ops.normalize_panel_output(raw, False) is raw
    assert not panel_ops.is_monochrome_panel({"color_mode": "monochrome"}, {"color_mode_override": "full_color"}, {})
    assert panel_ops.is_monochrome_panel({"preset": "shonen_action_ink"}, {}, {})
    assert panel_ops.is_monochrome_panel({}, {}, {"redraw_mode": "bw_remaster_hd"})


def test_step3_directory_replan_and_step4_persist_visual_bindings(tmp_path):
    paths = _frames(tmp_path / "source", 4)
    _comic(tmp_path, paths[:1])
    response = pipeline_steps.run_step_storyboard_plan(
        tmp_path, "redraw", pages=1, source_inputs=[str(paths[0].parent)],
        redraw_layout_mode="recompose", redraw_mode="bw_remaster_hd",
    )
    assert len(response["pages"][0]["panels"]) == 4
    compiled = pipeline_steps.run_step_prompts_compile(tmp_path, "redraw")
    assert compiled["compiled_count"] == 4
    data = json.loads((tmp_path / "redraw" / "manifest.json").read_text(encoding="utf-8"))
    assert data["style"]["color_mode"] == "monochrome"
    for p in data["pages"][0]["panels"]:
        assert p["redraw_source_path"] == data["metadata"]["source_panels"][p["id"]]["source_panel_path"]
        assert FRAME_LOCK in p["prompt_natural"] and "monochrome" in p["prompt_natural"]
