"""Offline regressions for the second round of black-box trials."""
import asyncio
import io
import json
from pathlib import Path

import pytest
from PIL import Image, ImageChops, ImageDraw

from mangaflow_studio_core import models_catalog, pipeline_steps, project_service, visual_qa_agent as qa
from mangaflow_studio_core import lettering_export, offline_planner as planner
from mangaflow_studio_core import job_manager, localization as loc, panel_ops as ops
from mangaflow.director.prompt_compiler import bind_moss_json_picture_refs, compile_moss_panel_prompt
from mangaflow.postprocess import compositor


def _book(root, texts):
    directory = root / "demo"
    (directory / "scene").mkdir(parents=True)
    pages = []
    for page, text in enumerate(texts, 1):
        panel = {"id": f"p{page}_1", "rect": [0, 0, 600, 800]}
        pages.append({"page": page, "panels": [panel]})
        scene = {
            "page": page, "panels": [panel], "active_language": "zh",
            "canvas": {"width": 600, "height": 800},
            "bubbles": [{"id": "b", "text": text, "panel_id": panel["id"], "kind": "speech",
                         "x": 100, "y": 100, "orientation": "vertical"}],
        }
        (directory / "scene" / f"page_{page:02d}.json").write_text(json.dumps(scene), encoding="utf-8")
    (directory / "manifest.json").write_text(json.dumps({"pages": pages}), encoding="utf-8")


@pytest.mark.parametrize("lang", ["en", "ko", "ja"])
def test_localization_drafts_round_trip(tmp_path, lang):
    original = ["微微，你要嫁给我吗？", "芦苇微微骑上了马。", "终于到了。"]
    _book(tmp_path, original)
    result = loc.localize_project_pages(tmp_path, "demo", lang, use_llm=False, recompose=False)
    assert result["filled_count"] == result["needs_review_count"] == 3
    assert result["verified_count"] == 0 and result["fallback_used"] and not result["publish_ready"]
    assert "未译中文" in str(result["warnings"]) and "离线" in str(result["warnings"])
    rows = [page["bubbles"][0] for page in result["pages"]]
    assert [row["translations"][lang] for row in rows[:2]] == original[:2]
    assert rows[2]["translations"][lang] != original[2]
    assert all(row["needs_review"] and row["translation_source"] == "offline_fallback" for row in rows)
    loc.set_project_active_language(tmp_path, "demo", "zh", recompose=False)
    status = loc.get_project_localization_status(tmp_path, "demo")
    assert status["publish_ready"] and status["language_quality"][lang]["verified_count"] == 0
    assert [p["bubbles"][0]["text"] for p in status["pages"]] == original


def test_localization_partial_llm_duplicate_and_manual(tmp_path, monkeypatch):
    _book(tmp_path, ["上马。", "回家。", "今天回来吗？"])
    monkeypatch.setattr(loc, "_try_llm_batch_translate", lambda *a: {"p1:b": "Go!", "p2:b": "Go!"})
    result = loc.localize_project_pages(tmp_path, "demo", "en", recompose=False)
    assert result["verified_count"] == 0 and result["fallback_used"]
    assert "不同原文" in str(result["warnings"])
    assert result["pages"][0]["bubbles"][0]["translation_source"] == "llm"
    for page, text in [(1, "Mount up!"), (3, "Back today?")]:
        edited = loc.update_bubble_translation(tmp_path, "demo", page, "b", "en", text, recompose=False)
        assert edited["bubble"]["translation_source"] == "manual"
    status = loc.get_project_localization_status(tmp_path, "demo")
    assert status["verified_count"] == 3 and status["publish_ready"] and not status["warnings"]
    partial = loc.localize_project_pages(tmp_path, "demo", "ja", pages=[1], activate=False,
                                         use_llm=False, recompose=False)
    assert partial["filled_count"] == 1 and partial["needs_review_count"] == 3
    assert loc.get_project_localization_status(tmp_path, "demo")["publish_ready"]


def test_background_localization_preserves_active_flags_and_checks_all_pages(tmp_path, monkeypatch):
    _book(tmp_path, ["甲方发来消息。", "乙方收到通知。"])
    monkeypatch.setattr(loc, "_try_llm_batch_translate", lambda *a: {"p1:b": "Message.", "p2:b": "乙方收到通知。です"})
    result = loc.localize_project_pages(tmp_path, "demo", "ja", activate=False, recompose=False)
    assert result["verified_count"] == 1 and "未译中文" in str(result["warnings"])
    edited = loc.update_bubble_translation(tmp_path, "demo", 2, "b", "ja", "Message.", recompose=False)
    assert edited["needs_review_count"] == 2
    assert not edited["bubble"]["needs_review"]  # Active canvas is still Chinese.
    assert edited["bubble"]["translation_quality"]["ja"]["needs_review"]
    assert not loc.set_project_active_language(tmp_path, "demo", "ja", recompose=False)["publish_ready"]


def _png(image):
    stream = io.BytesIO()
    image.save(stream, "PNG")
    return stream.getvalue()


@pytest.mark.parametrize("crop,feather", [(False, 0), (True, 8), (False, 8)])
def test_inpaint_monochrome_outside_identical(tmp_path, monkeypatch, crop, feather):
    _book(tmp_path, ["画面"])
    directory = tmp_path / "demo"
    manifest_path = directory / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["style"] = {"color_mode": "monochrome"}
    manifest_path.write_text(json.dumps(data), encoding="utf-8")
    (directory / "panels").mkdir()
    source = Image.new("RGB", (320, 240))
    source.putdata([(x % 180 + 30, x % 180 + 32, x % 180 + 31) for x in range(320 * 240)])
    source.save(directory / "panels/p1_1.png")
    mask = Image.new("L", source.size)
    draw = ImageDraw.Draw(mask)
    draw.rectangle((80, 80, 139, 127), fill=255)
    draw.rectangle((90, 90, 99, 99), fill=0)

    async def generate(*args, **kwargs):
        return _png(Image.new("RGB", (512, 512), (224, 45, 61))), 123

    monkeypatch.setattr(ops, "run_comfyui_generation", generate)
    result = asyncio.run(ops.execute_panel_operation(
        session=None, projects_dir=tmp_path, comfy_url="unused",
        payload={"project_id": "demo", "panel_id": "p1_1", "mode": "inpaint",
                 "inpaint_crop_only": crop, "crop_padding": 16, "feather_radius": feather,
                 "mask_image_data_url": ops._pil_to_data_url(mask)},
    ))
    with Image.open(result["output_path"]) as image:
        final = image.convert("RGB")
    assert final.size == source.size
    assert len(set(final.getpixel((120, 106)))) == 1
    diff = ImageChops.difference(source, final)
    assert diff.getbbox()
    diff.paste(0, mask=mask)
    assert diff.getbbox() is None
    assert result["outside_mask_max_diff"] == 0
    assert result["masked_area_ratio"] == pytest.approx((60 * 48 - 100) / (320 * 240))


def _lines(sparse=False, vertical=False):
    image = Image.new("RGB", (384, 384), "white")
    draw = ImageDraw.Draw(image)
    for x in (range(40, 340, 9) if not sparse else (150, 190)):
        draw.line((x, 35, x + 25, 360) if vertical else (35, x, 360, x + 25), fill="black", width=2)
    return image


@pytest.mark.parametrize("sparse,retry,latent,denoise", [
    (True, False, "VAEEncode", 0.78), (False, False, "EmptyFlux2LatentImage", 1.0),
    (False, True, "VAEEncode", 0.72),
])
def test_moss_source_workflow(tmp_path, sparse, retry, latent, denoise):
    path = tmp_path / "source.png"
    _lines(sparse).save(path)
    wf = ops._build_comfyui_workflow(
        prompt="colorize", negative="", width=768, height=992, seed=9, steps=18, cfg=2.5,
        sampler_name="euler", scheduler="simple", model_name="model", architecture="moss_image",
        source_panel_path=str(path), uploaded_image_name="source.png", moss_edit_backend="native",
        uploaded_moss_refs=[("source.png", "source")], moss_structure_retry=retry,
        moss_edit_format="Moss-Image-Edit")
    assert wf["4"]["class_type"] == "TextEncodeMOSSImageEdit"
    ref = wf["4"]["inputs"]["images.image_0"]
    scale = wf[ref[0]]
    assert scale["class_type"] == "ImageScale"
    assert (scale["inputs"]["width"], scale["inputs"]["height"]) == (768, 992)
    assert wf["6"]["class_type"] == latent and wf["7"]["inputs"]["denoise"] == denoise
    if latent == "VAEEncode":
        assert wf["6"]["inputs"]["pixels"] == ref


@pytest.mark.parametrize("outcome", ["improved", "tie", "error", "aligned", "recompose"])
def test_moss_batch_one_retry_and_select(tmp_path, monkeypatch, outcome):
    manager = job_manager.WorkbenchJobManager(tmp_path, "mock")
    manager.jobs["job"] = {}
    logs, calls = [], []
    monkeypatch.setattr(manager, "_log", lambda job, msg: logs.append(msg))
    src, drift = _png(_lines()), _png(_lines(sparse=True, vertical=True))

    async def generate(session, base, params, **kwargs):
        calls.append(dict(params))
        params["_moss_source_edit"] = True
        if len(calls) == 1:
            return (src if outcome == "aligned" else drift), 42
        if outcome == "error":
            raise RuntimeError("mock generation failure")
        return (src if outcome == "improved" else drift), 43

    monkeypatch.setattr(job_manager, "run_comfyui_generation", generate)
    params = dict(architecture="moss_image", panel_id="p1_1", monochrome=False, denoise=1.0)
    result = asyncio.run(manager._render_comfy_panel(
        "job", None, "mock", params, src, "recompose" if outcome == "recompose" else "preserve", None))
    assert result[0] == (src if outcome in ("improved", "aligned") else drift)
    assert result[1] == (43 if outcome == "improved" else 42)
    if outcome in ("aligned", "recompose"):
        assert len(calls) == 1
    else:
        assert len(calls) == 2 and calls[1]["_moss_structure_retry"]
        assert calls[1]["denoise"] == 0.72 and calls[1]["seed"] == 42
        assert "source_structure_mismatch" in str(logs)


def test_moss_batch_native_workflow_integration(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    manager = job_manager.WorkbenchJobManager(tmp_path, "mock")
    manager.jobs["job"] = {}
    monkeypatch.setattr(manager, "_log", lambda *a: None)
    monkeypatch.setattr(ops, "_comfy_upload_bytes", AsyncMock(return_value="src.png"))
    monkeypatch.setattr(ops, "_probe_comfy_moss_nodes", AsyncMock(return_value=(
        {"TextEncodeMOSSImageEdit"}, {"moss_image_edit_lora_rank_64_bf16.safetensors"}, True)))
    source = _png(_lines(sparse=True))
    submit = AsyncMock(side_effect=[_png(_lines(vertical=True)), source])
    monkeypatch.setattr(ops, "_submit_comfyui_workflow_and_wait", submit)
    options = dict(architecture="moss_image", monochrome=False, panel_id="p1_1",
                   source_panel_path="src.png", seed=41, prompt_natural="colorize")
    chosen = asyncio.run(manager._render_comfy_panel(
        "job", None, "mock", options, source, "preserve", None))
    assert chosen == (source, 41)
    workflows = [call.args[2] for call in submit.await_args_list]
    assert [wf["7"]["inputs"]["denoise"] for wf in workflows] == [0.78, 0.72]
    assert all(wf["6"]["class_type"] == "VAEEncode" for wf in workflows)


def _novel(tmp_path, story, pages=1):
    return planner.build_offline_novel_manifest(
        project_id="novel", title="试读", story_text=story, pages_count=pages,
        style_preset="full_color_anime", work_dir=tmp_path / "novel",
    )


def test_novel_indoor_avatar_and_return(tmp_path):
    story = "大学宿舍里她扔出枕头。她上线，红衣女侠骑上马。她持刀转身。她下线回到寝室盯着屏幕。"
    book = _novel(tmp_path, story)
    room, avatar, next_panel, back = book.pages[0].panels
    for field in ("prompt_natural", "prompt_danbooru"):
        assert "interior" in getattr(room, field) and "horizon" not in getattr(room, field)
        assert "throwing a pillow" in getattr(room, field)
        assert "red hanfu" in getattr(avatar, field) and "riding a horse" in getattr(avatar, field)
        assert "red hanfu" in getattr(next_panel, field) and "saber" in getattr(next_panel, field)
        assert "screen" in getattr(back, field) and "hanfu" not in getattr(back, field)
    assert "ceiling" in room.camera_angle and "horizon" not in room.camera_angle
    assert not avatar.include_prev_panel_ref and not back.include_prev_panel_ref
    avatar.character_ids = [book.characters[0].id]
    book.characters[0].slots.head = "dark eyes, pink shirt"
    moss = compile_moss_panel_prompt(avatar, book, ref_roles=[("character", "hero")])
    assert "pink shirt" not in moss and "hairstyle only" in moss and "red hanfu" in moss
    bound = bind_moss_json_picture_refs(avatar.prompt_natural, [("a.png", "character", "hero")])
    assert "clothing details" not in bound and "hairstyle only" in bound


@pytest.mark.parametrize("world,place", [("office", "办公室"), ("home", "客厅"), ("campus", "教室"), ("dorm", "宿舍")])
def test_inside_camera_cannot_escape(world, place):
    natural, tags = planner._translate_scene_to_visual_prompt(
        place, "establishing", [], False, world=world, camera="subjects small against the horizon")
    for text in (natural, tags):
        assert "ceiling" in text and "horizon" not in text and "tree lined paths" not in text


def test_novel_dialogue_variety_and_bubble_kind(tmp_path):
    book = _novel(tmp_path, "她问：“要不要一起走？”她说：“我也不知道……”她问：“你呢？”她喊：“快走！”"
                  "她答：“等一下。”她问：“为什么？”她说：“天晚了。”她问：“那明天呢？”", pages=2)
    rows = list(book.all_panels())
    bubbles = [b for row in rows for b in row.texts]
    assert len(bubbles) == 8
    assert [b.text for b in bubbles if b.kind.value == "shout"] == ["快走！"]
    assert all(b.kind.value == "speech" for b in bubbles if b.text.endswith(("？", "……")))
    poses = [next(pose for pose in planner._DIALOGUE_POSES if pose in row.prompt_natural) for row in rows]
    assert len(set(poses)) == 8
    previous = ""
    for index in range(6):
        pose = planner._gesture("她低头说话。", "medium", index, previous)
        assert pose != previous
        previous = pose


@pytest.mark.parametrize("beat,expected", [
    ("抱着枕头", "pillow"), ("敲击键盘", "keyboard"), ("托腮", "chin"), ("倚栏", "railing"),
    ("骑上马", "horse"), ("挥剑", "sword"), ("持刀", "blade"), ("转身", "turning"),
])
def test_explicit_poses(beat, expected):
    assert expected in planner._gesture(beat, "medium")


def test_fantasy_outfit_blocks_modern_hints():
    natural, tags = planner._translate_scene_to_visual_prompt(
        "西幻骑士穿着黑色铠甲。", "medium", ["hero"], False,
        char_objs=[{"slots": {"upper": "light pink shirt", "head": "brown eyes, pink blouse"}}],
        continuity_hint="casual hoodie and jeans", scene_env_lock="student dorm")
    for text in (natural, tags):
        assert "black battle armor" in text
        assert not any(w in text for w in ("pink", "hoodie", "jeans", "dorm"))


@pytest.mark.parametrize("word", ["YaoYao", "4000", "HP99", "123456"])
def test_vertical_tail_and_atomic_words(word):
    # A full previous column plus a single Han character with a period.
    for limit in range(4, 9):
        value = "春" * (2 * limit) + "了。"
        cols = compositor._wrap_text_columns_vertical(value, limit)
        assert "".join(cols) == value and len(cols[-1]) >= 3
        studio = lettering_export.layout_vertical_columns(value, limit)
        assert len(studio[-1]) >= 3
        mixed = "「轮到" + word + "终于回来了！」"
        cols = compositor._wrap_text_columns_vertical(mixed, limit)
        assert "".join(cols) == mixed and sum(word in c for c in cols) == 1
        assert all(c[0] not in "！」。" and not c.endswith("「") for c in cols)
        assert sum(word in c for c in lettering_export.layout_vertical_columns(mixed, limit)) == 1
    assert compositor._wrap_text_columns_vertical("她回家\n了。", 6) == ["她回家", "了。"]


def test_qa_unverified_dimensions_at_all_levels(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    _book(tmp_path, ["质检"])
    directory = tmp_path / "demo"
    (directory / "panels").mkdir()
    _lines().save(directory / "panels/p1_1.png")
    args = dict(projects_dir=tmp_path, project_id="demo", session=None, persist_qa=False)
    panel = asyncio.run(qa.inspect_panel_visual_consistency(**args, panel_id="p1_1"))
    page = asyncio.run(qa.inspect_page_visual_consistency(**args, page=1))
    project = asyncio.run(qa.inspect_project_visual_consistency(**args))
    for report in (panel, page, project):
        assert {"剧情动作贴合度", "精细手部解剖"} <= set(report["unverified_dimensions"])
        assert "人工抽检" in report["summary"] and "全维度" not in report["summary"]
        assert "可直接" not in report["summary"]
    assert panel["passed"] and "已测基础项通过" in panel["summary"]
    monkeypatch.setattr(qa, "_call_vlm_visual_critic", AsyncMock(return_value={
        "score": 97, "summary": "可直接用于发布排版", "verified_dimensions": ["hand_anatomy", "pose_repetition"],
    }))
    args["session"] = object()
    hybrid = asyncio.run(qa.inspect_panel_visual_consistency(**args, panel_id="p1_1", vlm_config={"provider": "mock"}))
    assert "精细手部解剖" not in hybrid["unverified_dimensions"]
    assert "跨格姿态重复" in hybrid["unverified_dimensions"] and "可直接" not in hybrid["summary"]


def _comic_book(tmp_path, **options):
    files = []
    for i in range(1, 13):
        path = tmp_path / f"img_{i:02d}.png"
        Image.new("RGB", (276, 356), (30 + i * 10, 60, 130)).save(path)
        files.append(path)
    return planner.build_offline_comic_manifest(
        project_id="comic", title="原书", source_inputs=files, style_preset="full_color_anime",
        work_dir=tmp_path / "comic", **options,
    )


def test_original_page_numbers_round_trip_and_replan(tmp_path):
    book = _comic_book(tmp_path, page_start=10, page_end=11)
    assert [(p.page, p.source_page_number) for p in book.pages] == [(1, 10), (2, 11)]
    assert book.metadata["source_panels"]["p2_1"]["source_page_number"] == 11
    for inspect in (pipeline_steps.get_pipeline_status, project_service.get_project_detail,
                    project_service.get_project_source_pages_info):
        pages = inspect(tmp_path, "comic")["pages"]
        assert [p["source_page_number"] for p in pages] == [10, 11]
        assert all(p["source_page_url"] for p in pages)
    assert loc.load_page_scene(tmp_path, "comic", 2)["source_page_number"] == 11
    replanned = pipeline_steps.run_step_storyboard_plan(tmp_path, "comic", pages=2)
    assert [p["source_page_number"] for p in replanned["pages"]] == [10, 11]


def test_original_page_numbers_preserve_noncontiguous_frame_groups(tmp_path):
    book = _comic_book(tmp_path, page_range="10,3,7,11", redraw_layout_mode="repanel", panels_per_page=4)
    assert book.pages[0].source_page_number == 10
    assert book.pages[0].source_page_numbers == [10, 3, 7, 11]
    status = pipeline_steps.get_pipeline_status(tmp_path, "comic")
    assert status["pages"][0]["source_page_numbers"] == [10, 3, 7, 11]


@pytest.mark.parametrize("online,complete", [(False, True), (True, False), (True, True)])
def test_model_recommendation_requires_usable_components(online, complete, monkeypatch):
    from types import SimpleNamespace

    components = {
        "UNETLoader": ("unet_name", "models/MOSS-Image_sft_int8_convrot.safetensors"),
        "CLIPLoader": ("clip_name", "qwen3.5_9b_int8_convrot.safetensors"),
        "VAELoader": ("vae_name", "flux2-vae.safetensors" if complete else "other.safetensors"),
    }

    class MockResponse:
        status = 200

        def __init__(self, url, **kwargs):
            self.node = url.split("/")[-1]

        async def __aenter__(self):
            if not online:
                raise ConnectionError
            return self

        async def __aexit__(self, *args):
            pass

        async def json(self):
            if self.node not in components:
                return {}
            field, value = components[self.node]
            return {self.node: {"input": {"required": {field: [[value]]}}}}

    monkeypatch.setattr(models_catalog, "os", SimpleNamespace(environ={}))
    cat = asyncio.run(models_catalog.fetch_comfyui_catalog(SimpleNamespace(get=MockResponse), "mock"))
    rec = cat["recommended_default"]
    assert rec["architecture"] == ("moss_image" if online and complete else "anima")
    assert rec["reason"] and cat["architectures"][0]["id"] == "anima"
    assert models_catalog.get_backend_capabilities(cat)["comfyui"]["recommended_default"] == rec


def test_ctl_help_includes_localized_schema_and_valid_examples(capsys):
    from mangaflow_studio_core import ctl

    with pytest.raises(SystemExit) as stop:
        ctl.main(["comic_to_manga", "--help"])
    assert stop.value.code == 0
    text = capsys.readouterr().out
    for value in ("重绘", "必填", "可选", "默认值", "redraw_layout_mode", "preserve | repanel | recompose",
                  "范围分页", "10-11", "四帧拼一页", "panels_per_page", "--args-json", "array<string>"):
        assert value in text
    for spec in ctl.COMMAND_SPECS:
        assert spec.name in ctl._TOOL_HELP
        commands = [line for line in ctl._tool_help(spec).splitlines() if line.strip().startswith("mangaflow-studio-ctl ")]
        assert len(commands) == (3 if spec.name == "comic_to_manga" else 1)
        for command in commands:
            arguments = json.loads(command.split("--args-json ", 1)[1].strip("'"))
            validated = spec.schema_model.model_validate(arguments).model_dump(mode="json")
            assert all(key in validated for key in arguments)


def test_moss_full_job_only_archives_winner(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    source_path = tmp_path / "minimal.png"
    _lines(sparse=True).save(source_path)
    manager = job_manager.WorkbenchJobManager(tmp_path, "mock")
    monkeypatch.setattr(manager, "_schedule_vram_release_if_idle", lambda *a: None)
    monkeypatch.setattr(ops, "_comfy_upload_bytes", AsyncMock(return_value="src.png"))
    monkeypatch.setattr(ops, "_probe_comfy_moss_nodes", AsyncMock(return_value=(
        {"TextEncodeMOSSImageEdit"}, {"moss_image_edit_lora_rank_64_bf16.safetensors"}, True)))
    drift = _png(_lines(vertical=True))
    winner = _png(_lines(sparse=True))
    submit = AsyncMock(side_effect=[drift, winner])
    monkeypatch.setattr(ops, "_submit_comfyui_workflow_and_wait", submit)

    async def finish(job_id, work_dir):
        manager.jobs[job_id]["status"] = "done"

    monkeypatch.setattr(manager, "_finalize_compose", finish)

    async def run():
        job = manager.start_job(None, {
            "mode": "comic_to_manga", "title": "两根线", "project_id": "minimal",
            "inputs": [str(source_path)], "pages": 1, "style": "full_color_anime",
            "planner_mode": "offline", "architecture": "moss_image", "redraw_mode": "bw_to_full_color",
        })
        await manager._tasks[job["id"]]
        assert job["status"] == "done", job["error"]
        return job

    job = asyncio.run(run())
    assert submit.await_count == 2
    assert any("保留重试版" in line for line in job["logs"])
    root = Path(job["work_dir"])
    assert (root / "panels/p1_1.png").read_bytes() == winner
    history = json.loads((root / "history/p1_1/versions.json").read_text(encoding="utf-8"))
    assert len(history) == 1
    assert history[0]["generation_params"]["denoise"] == 0.72


def test_localization_survives_manifest_recompile_and_canvas_edits(tmp_path):
    from mangaflow.core.models import ProjectManifest
    from mangaflow_studio_core import scene_store

    _novel(tmp_path, "她问：“还有人记得我吗？”")
    result = loc.localize_project_pages(tmp_path, "novel", "en", use_llm=False, recompose=False)
    bid = result["pages"][0]["bubbles"][0]["id"]
    scene_store.update_bubble(tmp_path, "novel", 1, bid, {"text": "Does anyone remember me?"})
    path = tmp_path / "novel/manifest.json"
    model = ProjectManifest.model_validate_json(path.read_text(encoding="utf-8"))
    path.write_text(model.model_dump_json(), encoding="utf-8")
    rebuilt = scene_store.rebuild_scene_from_manifest(tmp_path, "novel", 1)
    row = rebuilt["bubbles"][0]
    assert row["translation_quality"]["en"]["translation_source"] == "manual"
    assert row["translations"]["zh"] == "还有人记得我吗？"
    assert loc.get_project_localization_status(tmp_path, "novel")["publish_ready"]
    loc.update_bubble_translation(tmp_path, "novel", 1, row["id"], "zh", "你还记得我吗？", recompose=False)
    changed = loc.localize_project_pages(tmp_path, "novel", "en", use_llm=False, recompose=False)
    assert not changed["publish_ready"] and "原文已修改" in str(changed["warnings"])
    assert changed["pages"][0]["bubbles"][0]["text"] == "Does anyone remember me?"
