"""Unit & integration test suite covering all MangaFlow core subsystems."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from mangaflow.core.config import ComfyUIConfig, MangaFlowConfig, NanoBananaConfig
from mangaflow.core.models import (
    BubbleKind,
    CharacterBible,
    CharacterLayeredSlots,
    ColorMode,
    LocationBible,
    PageSpec,
    PanelRole,
    PanelSpec,
    ProjectManifest,
    ReadingDirection,
    TextOrientation,
    TextOverlay,
)
from mangaflow.core.styles import build_style_spec, list_style_presets
from mangaflow.director.manga_redraw import detect_panels_from_page, sort_rects_in_reading_order
from mangaflow.director.novel_adapter import NovelToMangaDirector, find_page_rhythm_problems
from mangaflow.director.prompt_compiler import (
    character_descriptor_for_role,
    compile_panel_prompts,
    sanitize_for_monochrome,
)
from mangaflow.director.templates import PAGE_TEMPLATES, choose_template, materialize_template
from mangaflow.core.history import RenderHistoryStore
from mangaflow.core.validator import validate_manifest
from mangaflow.postprocess.compositor import compose_all_pages, render_layout_blueprint
from mangaflow.postprocess.desu_bridge import export_desu_project
from mangaflow.postprocess.screentone import convert_to_screentone
from mangaflow.providers.base import ImageGenRequest, ReferenceAttachment
from mangaflow.providers.comfyui import ComfyUIProvider
from mangaflow.providers.nano_banana import NanoBananaProvider, build_reference_preamble


def test_all_12_templates_cover_page_and_respect_rtl_and_gutters():
    style_rtl = build_style_spec("monochrome_seinen")
    style_ltr = build_style_spec("webtoon_color")
    for tid in PAGE_TEMPLATES:
        slots_rtl = materialize_template(tid, style_rtl)
        assert len(slots_rtl) == PAGE_TEMPLATES[tid].panel_count
        # Check bottom panel reaches bottom margin (zero accidental bottom void!)
        max_y = max(s.rect[1] + s.rect[3] for s in slots_rtl)
        assert max_y >= style_rtl.page_height - style_rtl.margin - 4, f"{tid} left bottom void: max_y={max_y}"
        # Check aspect ratios match bounding box reasonably
        for s in slots_rtl:
            assert s.gen_size[0] % 64 == 0 and s.gen_size[1] % 64 == 0
            assert s.aspect_ratio in {"21:9", "16:9", "3:2", "4:3", "5:4", "1:1", "4:5", "3:4", "2:3", "9:16"}

        # Check LTR mirroring flips horizontal coordinates cleanly
        slots_ltr = materialize_template(tid, style_ltr)
        assert len(slots_ltr) == len(slots_rtl)

    # Verify RTL order on asymmetric 3-panel page: panel 2 must be to the RIGHT of panel 3
    s3 = materialize_template("asymmetric_3_top_wide", style_rtl)
    assert s3[1].rect[0] > s3[2].rect[0], "RTL order violated: panel 2 must be right of panel 3"
    # And LTR flips it: panel 2 is LEFT of panel 3
    s3_ltr = materialize_template("asymmetric_3_top_wide", style_ltr)
    assert s3_ltr[1].rect[0] < s3_ltr[2].rect[0], "LTR order violated: panel 2 must be left of panel 3"


def test_choose_template_avoids_consecutive_duplicates():
    t1 = choose_template(3, "dialogue", last_template_id=None)
    t2 = choose_template(3, "dialogue", last_template_id=t1, recent_templates=[t1])
    assert t1 != t2


def test_prompt_compiler_frame_scoping_and_monochrome_transcoding():
    style = build_style_spec("monochrome_seinen")
    char = CharacterBible(
        id="char_hero",
        name="林岚",
        gender_tag="1boy",
        slots=CharacterLayeredSlots(
            head="short messy black hair, sharp weary eyes",
            upper="plain white crewneck t-shirt, red scarf",
            lower="blue denim jeans, leather boots",
            signature_anchor="stray cowlick ahoge on top",
            monochrome_translation="black hair, crisp white shirt, dark screentone scarf",
        ),
    )
    loc = LocationBible(
        id="loc_station",
        name="雨夜站台",
        time_of_day="night",
        lighting="overhead fluorescent flicker, rain streaks",
        architecture_and_props="wet concrete platform, rusted steel canopy, golden station clock",
        danbooru_tags="train station, night, rain, wet concrete, fluorescent light",
    )

    # Close-up MUST NOT include lower body / shoes / boots!
    cu_desc = character_descriptor_for_role(char, PanelRole.CLOSEUP, style)
    assert "boots" not in cu_desc and "jeans" not in cu_desc and "t-shirt" not in cu_desc
    assert "ahoge" in cu_desc

    # Monochrome sanitizer strips explicit chromatic words
    assert "blue" not in sanitize_for_monochrome("blue denim jeans, golden clock, crimson scarf").lower()
    assert "golden" not in sanitize_for_monochrome("golden clock").lower()

    # Single-person panel gets `solo` and `multiple people` in negative; two-person panel removes `multiple people`
    p_solo = PanelSpec(
        id="p1_1", page=1, index_in_page=1, role=PanelRole.CLOSEUP,
        location_id="loc_station", character_ids=["char_hero"],
        action_and_expression="furrowed brow, exhaling steam in cold air",
    )
    manifest = ProjectManifest(
        project_id="t", title="t", style=style, characters=[char], locations=[loc],
        pages=[PageSpec(page=1, panels=[p_solo])],
    )
    nat, dan, neg = compile_panel_prompts(p_solo, manifest)
    assert "solo" in dan and "multiple people" in neg
    assert "boots" not in nat.lower() and "boots" not in dan.lower()

    # Two-person panel must NOT put `multiple people` into negative!
    char2 = CharacterBible(
        id="char_girl", name="苏梨", gender_tag="1girl",
        slots=CharacterLayeredSlots(head="long pale hair, blunt bangs", upper="dark trench coat", lower="boots"),
    )
    manifest.characters.append(char2)
    p_duo = PanelSpec(
        id="p1_2", page=1, index_in_page=2, role=PanelRole.FULL,
        location_id="loc_station", character_ids=["char_hero", "char_girl"],
        action_and_expression="standing opposite each other on wet platform",
    )
    nat2, dan2, neg2 = compile_panel_prompts(p_duo, manifest)
    assert "1girl, 1boy" in dan2 and "solo" not in dan2
    assert "multiple people" not in neg2
    assert "boots" in nat2.lower()


def test_rhythm_validator_catches_scene_change_and_all_human_pages():
    panels = [
        PanelSpec(id=f"p1_{i}", page=1, index_in_page=i, role=PanelRole.MEDIUM, character_ids=["c1"])
        for i in range(1, 5)
    ]
    probs = find_page_rhythm_problems(panels, scene_change=True)
    assert any("establishing" in p for p in probs)
    assert any("全部塞满人物" in p for p in probs)
    assert any("连续 3 格" in p for p in probs)


def test_nano_banana_preamble_and_comfyui_workflow_graph():
    refs = [
        ReferenceAttachment(id="r1", path="a.png", role="character", name="林岚", note="ahoge"),
        ReferenceAttachment(id="r2", path="b.png", role="background", name="雨夜站台"),
    ]
    pre = build_reference_preamble(refs, [{"ids": ["r1", "r2"], "prompt": "林岚站在站台柱旁"}])
    assert "Image 1:" in pre and "Image 2:" in pre and "Relationship:" in pre

    comfy = ComfyUIProvider(
        ComfyUIConfig(
            architecture="anima",
            default_loras=[{"name": "Anima/style.safetensors", "strength": 0.5}],
            controlnet_lineart_model="cn_lineart.safetensors",
        )
    )
    req = ImageGenRequest(
        panel_id="p1_1", prompt_natural="test", prompt_danbooru="1boy, solo, rain", negative_prompt="blurry",
        width=600, height=1000, seed=42, denoise=0.65,
    )
    wf_t2i = comfy.build_workflow(req)
    assert wf_t2i["10"]["class_type"] == "LoraLoaderModelOnly"
    assert wf_t2i["7"]["inputs"]["model"] == ["10", 0]
    assert wf_t2i["6"]["inputs"]["width"] < wf_t2i["6"]["inputs"]["height"]  # Portrait bucket chosen!

    wf_redraw = comfy.build_workflow(req, uploaded_source_name="src_p1_1.png")
    assert wf_redraw["20"]["class_type"] == "LoadImage"
    assert wf_redraw["30"]["class_type"] == "ControlNetLoader"
    assert wf_redraw["7"]["inputs"]["denoise"] == 0.65


def test_manga_panel_auto_segmentation_and_rtl_order(tmp_path: Path):
    # Synthesize a crisp 3-panel RTL manga page (top wide + bottom right + bottom left)
    img = Image.new("RGB", (800, 1130), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    rects = [(30, 30, 740, 420), (410, 480, 360, 620), (30, 480, 355, 620)]
    colors = [(180, 180, 180), (140, 160, 200), (200, 150, 150)]
    for (x, y, w, h), col in zip(rects, colors):
        draw.rectangle([x, y, x + w, y + h], fill=col, outline=(0, 0, 0), width=4)
    p = tmp_path / "synthetic_manga.png"
    img.save(p)

    _, detected = detect_panels_from_page(p, reading_direction=ReadingDirection.RTL)
    assert len(detected) == 3
    # Panel 1 is top wide, Panel 2 is bottom-RIGHT, Panel 3 is bottom-LEFT
    assert detected[0][1] < detected[1][1]
    assert detected[1][0] > detected[2][0]


def test_s10_screentone_and_compositor_and_desu_zip_roundtrip(tmp_path: Path):
    # 1) Create a synthetic color gradient + dark ink circle test image and convert via s10/s11 screentone
    arr = np.zeros((320, 320, 3), dtype=np.uint8)
    for y in range(320):
        val = int(40 + 210 * (y / 319.0))
        arr[y, :, :] = (val, int(val * 0.85), int(val * 0.7))
    color_img = Image.fromarray(arr)
    ImageDraw.Draw(color_img).ellipse([80, 80, 240, 240], outline=(10, 10, 10), width=4)
    toned = convert_to_screentone(color_img, preset="medium")
    assert toned.size == (320, 320)
    # Output must be strictly neutral grayscale (R == G == B)
    t_arr = np.asarray(toned)
    assert np.array_equal(t_arr[:, :, 0], t_arr[:, :, 1]) and np.array_equal(t_arr[:, :, 1], t_arr[:, :, 2])

    # 2) Build a 2-page manifest with slanted & vertical polygon templates, compose PNG/PDF, export Desu .zip
    art_path = tmp_path / "panel_art.png"
    toned.save(art_path)
    ref_path = tmp_path / "ref_char.png"
    toned.save(ref_path)

    style = build_style_spec("monochrome_seinen")
    slots_p1 = materialize_template("dynamic_4_slanted_bleed", style)
    slots_p2 = materialize_template("tall_vertical_right_3", style)

    char = CharacterBible(
        id="c1", name="阿岚", gender_tag="1boy",
        slots=CharacterLayeredSlots(head="black hair", upper="coat", lower="boots", signature_anchor="scar"),
        reference_sheet_path=str(ref_path), reference_sheet_id="ref-c1",
    )
    pages = []
    for pg_no, slots in ((1, slots_p1), (2, slots_p2)):
        panels = []
        for s in slots:
            texts = []
            if s.index_in_page == 1:
                texts.append(TextOverlay(kind=BubbleKind.SPEECH, speaker="阿岚", text="雨停了……但钟声还没响。", pos=(0.25, 0.25), tail_target=(0.55, 0.55)))
            elif s.index_in_page == 2:
                texts.append(TextOverlay(kind=BubbleKind.SHOUT, speaker="阿岚", text="小心背后！！", pos=(0.5, 0.22)))
                texts.append(TextOverlay(kind=BubbleKind.SFX, text="轰隆——！！", pos=(0.6, 0.72), rotation=-15))
            elif s.index_in_page == 3:
                texts.append(TextOverlay(kind=BubbleKind.THOUGHT, speaker="阿岚", text="难道那封信是真的？", pos=(0.35, 0.25), tail_target=(0.65, 0.65)))
            else:
                texts.append(TextOverlay(kind=BubbleKind.NARRATION, text="那一夜，旧城区失去了时间。", pos=(0.5, 0.84), inverted=True))
            panels.append(
                PanelSpec(
                    id=f"p{pg_no}_{s.index_in_page}", page=pg_no, index_in_page=s.index_in_page,
                    role=s.suggested_role, polygon=s.polygon, rect=s.rect, bleed=s.bleed,
                    gen_size=s.gen_size, aspect_ratio=s.aspect_ratio,
                    character_ids=["c1"], reference_ids=["ref-c1"], image_path=str(art_path),
                    texts=texts,
                )
            )
        pages.append(PageSpec(page=pg_no, template_id="test", panels=panels))

    manifest = ProjectManifest(project_id="unit_test", title="测试漫画", style=style, characters=[char], pages=pages)
    NovelToMangaDirector.recompile_all_prompts(manifest)

    page_pngs, pdf_path = compose_all_pages(manifest, tmp_path / "pages", export_pdf=True)
    assert len(page_pngs) == 2 and Path(page_pngs[0]).is_file()
    assert pdf_path and Path(pdf_path).is_file()

    # 3) Export native manga-editor-desu multi-page .zip and inspect exact internal format
    desu_zip = export_desu_project(manifest, tmp_path / "unit_test_desu.zip")
    with zipfile.ZipFile(desu_zip, "r") as outer:
        names = sorted(outer.namelist())
        assert names == ["page_01.zip", "page_02.zip"]
        with zipfile.ZipFile(outer.open("page_01.zip"), "r") as inner:
            inames = set(inner.namelist())
            assert {"canvas_info.json", "text2img_basePrompt.json", "fonts.json", "reference_sheets.json", "state_000000.json", "preview-image.jpeg"}.issubset(inames)
            # Verify double-encoded state_000000.json matches manga-editor-desu's processZip & applyHistoryState!
            state_str = json.loads(inner.read("state_000000.json").decode("utf-8"))
            assert isinstance(state_str, str)
            state_obj = json.loads(state_str)
            assert state_obj["canvasGuid"]
            panels_in_canvas = [o for o in state_obj["objects"] if o.get("isPanel")]
            assert len(panels_in_canvas) == 4
            refs_loaded = json.loads(inner.read("reference_sheets.json").decode("utf-8"))
            assert len(refs_loaded) == 1 and refs_loaded[0]["id"] == "ref-c1"
            assert refs_loaded[0]["dataUrl"].startswith("data:image/")


def test_validator_history_blueprint_and_mustache_comfy_placeholders(tmp_path: Path):
    # 1) Static validator catches inverted RTL, blank bottom void, and multi-person neg conflict
    style = build_style_spec("monochrome_seinen")
    c1 = CharacterBible(id="c1", name="A", slots=CharacterLayeredSlots(head="black hair"))
    c2 = CharacterBible(id="c2", name="B", slots=CharacterLayeredSlots(head="white hair"))
    bad_page = PageSpec(
        page=1,
        template_id="bad_manual",
        panels=[
            PanelSpec(
                id="p1_1", page=1, index_in_page=1, role=PanelRole.MEDIUM,
                rect=(44, 44, 500, 400), gen_size=(1024, 1024),
                character_ids=["c1", "c2"], prompt_natural="two people",
                negative_prompt="multiple people, blurry",
            ),
            PanelSpec(
                id="p1_2", page=1, index_in_page=2, role=PanelRole.MEDIUM,
                rect=(600, 44, 500, 400), gen_size=(1024, 1024),
                character_ids=["c1"], prompt_natural="one person",
            ),
        ],
    )
    bad_manifest = ProjectManifest(project_id="bad", title="bad", style=style, characters=[c1, c2], pages=[bad_page])
    vrep = validate_manifest(bad_manifest)
    codes = {e.code for e in vrep.errors}
    assert not vrep.ok
    assert "RTL_ORDER_INVERTED" in codes
    assert "NEG_MULTI_PERSON_CONFLICT" in codes
    assert "BOTTOM_VOID" in codes

    # 2) Valid template passes static validator cleanly + renders whole-page blueprint
    good_slots = materialize_template("hero_top_tall_right_4", style)
    good_panels = [
        PanelSpec(
            id=f"p1_{s.index_in_page}", page=1, index_in_page=s.index_in_page, role=s.suggested_role,
            polygon=s.polygon, rect=s.rect, bleed=s.bleed, gen_size=s.gen_size, aspect_ratio=s.aspect_ratio,
            character_ids=["c1"] if s.index_in_page > 1 else [],
            action_and_expression="standing dramatically",
        )
        for s in good_slots
    ]
    good_manifest = ProjectManifest(
        project_id="good", title="good", style=style, characters=[c1],
        pages=[PageSpec(page=1, template_id="hero_top_tall_right_4", panels=good_panels)],
    )
    NovelToMangaDirector.recompile_all_prompts(good_manifest)
    vrep_ok = validate_manifest(good_manifest)
    assert vrep_ok.ok, vrep_ok.to_dict()
    bp = render_layout_blueprint(good_manifest.pages[0], style, tmp_path / "bp.png")
    assert Path(bp).is_file()

    # 3) Version history archive + rollback
    store = RenderHistoryStore(tmp_path)
    active_p = tmp_path / "p1_1.png"
    Image.new("RGB", (64, 64), (255, 0, 0)).save(active_p)
    v1 = store.record("p1_1", active_p, action="generate", seed=111)
    Image.new("RGB", (64, 64), (0, 255, 0)).save(active_p)
    v2 = store.record("p1_1", active_p, action="edit", seed=222, edit_instruction="turn green")
    assert v1["version"] == 1 and v2["version"] == 2
    store.restore("p1_1", 1, active_p)
    assert Image.open(active_p).getpixel((10, 10)) == (255, 0, 0)

    # 4) ComfyUI {{var:default}} typed placeholder workflow (moss-manga-studio / Qwen-Image-Edit / MOSS-Image compatible)
    custom_wf = {
        "1": {"class_type": "EditNode", "inputs": {"prompt": "{{prompt}}", "image": "{{image}}", "steps": "{{steps:28}}", "cfg": "{{cfg:3.5}}", "custom_num": "{{missing_int:42}}"}}
    }
    wf_file = tmp_path / "edit_wf.json"
    wf_file.write_text(json.dumps(custom_wf), encoding="utf-8")
    comfy = ComfyUIProvider(ComfyUIConfig(steps=20, cfg=4.5, custom_workflow_edit=str(wf_file)))
    req = ImageGenRequest(
        panel_id="p1_1", prompt_natural="fix hand", prompt_danbooru="fix hand",
        metadata={"workflow_mode": "edit"},
    )
    built = comfy.build_workflow(req, uploaded_source_name="p1_1_in.png")
    assert built["1"]["inputs"]["prompt"] == "fix hand"
    assert built["1"]["inputs"]["image"] == "p1_1_in.png"
    assert built["1"]["inputs"]["steps"] == 20
    assert built["1"]["inputs"]["custom_num"] == 42


def test_cross_domain_redraw_3d_to_2d_genre_shift_and_artist_style(tmp_path: Path):
    from mangaflow.core.models import RedrawMode, SourceDomain

    # 1) Verify 12 built-in style presets exist including gritty seinen, retro 90s, ligne claire, noir
    presets = {p["id"] for p in list_style_presets()}
    assert {"seinen_gritty_realistic", "retro_90s_anime", "franco_belgian_ligne_claire", "noir_graphic_novel"}.issubset(presets)

    # 2) Verify 3D-to-2D prompt compilation strongly strips 3D/PBR artifacts
    style_seinen = build_style_spec("seinen_gritty_realistic")
    p3d = PanelSpec(
        id="p1_1", page=1, index_in_page=1, role=PanelRole.MEDIUM,
        redraw_source_path="fake_3d.png", redraw_mode=RedrawMode.THREE_D_TO_2D,
        source_domain=SourceDomain.THREE_D, pose_fidelity="balanced",
        action_and_expression="knight standing in rain holding lantern",
    )
    m = ProjectManifest(project_id="t3d", title="t3d", style=style_seinen, pages=[PageSpec(page=1, panels=[p3d])])
    nat, dan, neg = compile_panel_prompts(p3d, m)
    assert "3D/PHOTO-TO-2D MANGA TRANSLATION" in nat
    assert "unreal engine" in neg.lower() and "plastic skin" in neg.lower()

    # 3) Verify Genre Shift (Shonen -> Gritty Seinen) injects anatomical proportion & demographic shift instructions
    p_shift = PanelSpec(
        id="p1_2", page=1, index_in_page=2, role=PanelRole.CLOSEUP,
        redraw_source_path="fake_shonen.png", redraw_mode=RedrawMode.GENRE_SHIFT,
        pose_fidelity="creative",
        genre_shift_note="Convert stylized bright shonen manga into gritty realistic prestige seinen",
        action_and_expression="intense stare",
    )
    nat_s, _, _ = compile_panel_prompts(p_shift, m)
    assert "GENRE / DEMOGRAPHIC TRANSFORMATION" in nat_s
    assert "7.5-head" in nat_s

    # 4) Verify Artist Style Reference attachment flows into Nano Banana prompt
    style_ref_img = tmp_path / "artist_sample.png"
    Image.new("RGB", (64, 64), (200, 200, 200)).save(style_ref_img)
    style_art = build_style_spec("watercolor_shojo", {"style_reference_paths": [str(style_ref_img)]})
    p_art = PanelSpec(
        id="p1_3", page=1, index_in_page=3, role=PanelRole.MEDIUM,
        redraw_source_path="fake_src.png", redraw_mode=RedrawMode.ARTIST_STYLE,
        action_and_expression="walking under cherry blossoms",
    )
    m_art = ProjectManifest(project_id="tart", title="tart", style=style_art, pages=[PageSpec(page=1, panels=[p_art])])
    nat_a, _, _ = compile_panel_prompts(p_art, m_art)
    assert "ARTIST STYLE TRANSFER" in nat_a


def test_vf_font_punctuation_vertical_rendering_sfx_clamping_and_bubbles(tmp_path: Path):
    from mangaflow.postprocess.compositor import (
        _FONT_CANDIDATES_DIALOGUE,
        _cloud_points,
        _draw_vertical_text_block,
        _render_sfx_image,
        _wrap_text_columns_vertical,
        compose_page,
        normalize_cjk_punctuation,
        resolve_font,
    )

    # 1) VF font loading & safe fallback on non-VF fonts
    f_vf = resolve_font("", _FONT_CANDIDATES_DIALOGUE, 32, weight=600)
    assert f_vf is not None
    # Non-VF fallback must not crash when weight is requested
    static_font_path = Path(r"C:\Windows\Fonts\yumindb.ttf")
    if static_font_path.is_file():
        f_static = resolve_font(str(static_font_path), [], 32, weight=600)
        assert f_static is not None

    # 2) Chinese punctuation normalization & idempotency
    raw = "请问有什么能为您做的? 我会努力... 别走! 价格31,999, 型号PR3-7150, 时间12:30, 遗书--永生。 。。。"
    norm = normalize_cjk_punctuation(raw, is_cjk=True)
    assert "?" not in norm and "!" not in norm
    assert "？" in norm and "！" in norm
    assert "……" in norm and "..." not in norm and "。。。" not in norm
    assert "31,999" in norm and "PR3-7150" in norm and "12:30" in norm
    assert "遗书——永生" in norm
    assert normalize_cjk_punctuation(norm, is_cjk=True) == norm
    assert normalize_cjk_punctuation("Hello? Wait...", is_cjk=False) == "Hello? Wait..."

    # 3) Vertical wrapping keeps `……` and `——` atomic (never split across columns)
    cols = _wrap_text_columns_vertical("这是一封幸福的遗书——我会在你的爱中永生……", max_chars_per_col=9)
    for col in cols:
        assert not col.endswith("—") or col.endswith("——")
        assert not col.startswith("—") or col.startswith("——")
        assert not col.endswith("…") or col.endswith("……")
        assert not col.startswith("…") or col.startswith("……")

    # 4) Vertical `——` renders as ONE seamless unbroken stroke (no internal white gap!)
    layer = Image.new("RGBA", (120, 240), (255, 255, 255, 255))
    d = ImageDraw.Draw(layer)
    _draw_vertical_text_block(layer, d, ["——"], 60.0, 120.0, f_vf, 36, (10, 10, 10, 255))
    col_strip = np.asarray(layer.convert("L"))[:, 56:65]
    dark_rows = np.where(np.min(col_strip, axis=1) < 120)[0]
    assert len(dark_rows) > 40
    # Verify continuity: every row between top and bottom of the stroke is inked (zero break!)
    assert int(dark_rows[-1] - dark_rows[0] + 1) == len(dark_rows)

    # 5) Tight-kerned SFX squeezes `当啷！！` width dramatically vs naive font spacing (eliminating `当啷！  ！` gap)
    sfx_font = resolve_font("", [r"C:\Windows\Fonts\NotoSansSC-VF.ttf", r"C:\Windows\Fonts\simhei.ttf"], 64, weight=900)
    sfx_img = _render_sfx_image("当啷！！", sfx_font, 64, inverted=False)
    naive_bb = ImageDraw.Draw(Image.new("RGBA", (10, 10))).textbbox((0, 0), "当啷！！", font=sfx_font)
    naive_w = naive_bb[2] - naive_bb[0]
    assert sfx_img.width < naive_w * 0.85, f"SFX kerning did not tighten full-width exclamation gap: {sfx_img.width} vs {naive_w}"

    # 6) Smooth outward-convex cloud contour has plenty of smooth points
    cpts = _cloud_points(200.0, 200.0, 100.0, 160.0)
    assert len(cpts) >= 80

    # 7) Full composition: SFX clamped inside panel (zero spill into outer white margin!) + vertical SYSTEM_UI + SHOUT tail
    style = build_style_spec("monochrome_seinen")
    art_p = tmp_path / "blank_gray.png"
    Image.new("RGB", (600, 600), (200, 200, 200)).save(art_p)
    panel = PanelSpec(
        id="p1_1", page=1, index_in_page=1, role=PanelRole.MEDIUM,
        rect=(100, 100, 500, 600),
        polygon=[(100, 100), (600, 100), (600, 700), (100, 700)],
        image_path=str(art_p),
        texts=[
            TextOverlay(kind=BubbleKind.SYSTEM_UI, speaker="爱尔莎", text="请问有什么能为您做的?", pos=(0.75, 0.25), tail_target=(0.35, 0.58)),
            TextOverlay(kind=BubbleKind.SHOUT, speaker="男主", text="爱尔莎!", pos=(0.25, 0.22), tail_target=(0.35, 0.55)),
            TextOverlay(kind=BubbleKind.WHISPER, speaker="爱尔莎", text="不要扔掉我...", pos=(0.25, 0.75), tail_target=(0.45, 0.60)),
            # Place wide SFX right at the right edge — must be clamped cleanly INSIDE panel!
            TextOverlay(kind=BubbleKind.SFX, text="滋滋————！！", pos=(0.98, 0.50), rotation=-5.0),
        ],
    )
    out_png = Path(compose_page(PageSpec(page=1, panels=[panel]), style, tmp_path / "p_check.png"))
    res_arr = np.asarray(Image.open(out_png).convert("RGB"))
    # Right margin outside panel (x > 610, y in [100..700]) MUST remain pure paper white (255)!
    right_margin = res_arr[100:700, 615:720]
    assert int(np.min(right_margin)) == 255, "SFX leaked outside panel border into white page margin!"


def test_lettering_placer_grid_aligns_with_compositor_crop(tmp_path: Path):
    from mangaflow.postprocess.lettering_placer import _render_grid_overlay

    # Create a 16:9 image (1600x900) with baked 20px white frame, red left strip (will be cover-cropped off),
    # and pure blue center (remains visible in a 1:2 portrait panel).
    img = Image.new("RGB", (1600, 900), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([20, 20, 1579, 879], fill=(20, 60, 220))   # center blue
    d.rectangle([20, 20, 350, 879], fill=(230, 30, 30))    # far-left red (outside 1:2 center crop!)
    src = tmp_path / "wide_panel.png"
    img.save(src)

    grid_out = tmp_path / "grid.jpg"
    _render_grid_overlay(src, grid_out, target_size=(480, 960))
    g_im = Image.open(grid_out)
    # Aspect ratio of grid image MUST match target_size (0.50), NOT original 16:9 (1.78)!
    assert abs((g_im.width / g_im.height) - 0.5) < 0.02
    # Center-left interior (away from grid labels) should be blue, NOT the cropped-away red strip
    px = g_im.getpixel((int(g_im.width * 0.25), int(g_im.height * 0.55)))
    assert px[2] > px[0] + 80, f"Expected cropped blue interior, got {px}"


def test_all_templates_satisfy_safe_aspect_ratio_and_crop_loss_under_25pct():
    from mangaflow.providers.base import NANO_BANANA_ASPECT_RATIOS

    ar_map = dict(NANO_BANANA_ASPECT_RATIOS)
    style = build_style_spec("monochrome_seinen")
    for tid in PAGE_TEMPLATES:
        slots = materialize_template(tid, style)
        for s in slots:
            rw, rh = s.rect[2], s.rect[3]
            r = rw / rh
            nb_r = ar_map[s.aspect_ratio]
            crop_loss = 1.0 - min(r / nb_r, nb_r / r)
            assert 0.42 <= r <= 2.55, f"{tid} P{s.index_in_page} extreme aspect ratio {r:.3f}"
            assert crop_loss <= 0.25, f"{tid} P{s.index_in_page} crop loss {crop_loss*100:.1f}% > 25%"


def test_validator_crop_loss_color_cast_state_variant_and_cjk_hygiene(tmp_path: Path):
    from mangaflow.postprocess.ink_normalize import detect_color_cast, normalize_monochrome_image

    style = build_style_spec("monochrome_seinen")

    # Yellowed character reference sheet (simulating color-cast leak!)
    yellow_ref = tmp_path / "ref_yellow.png"
    img_y = Image.new("RGB", (256, 256), (255, 255, 255))
    ImageDraw.Draw(img_y).rectangle([40, 40, 210, 210], fill=(240, 225, 110))
    img_y.save(yellow_ref)
    assert detect_color_cast(yellow_ref)["has_color_cast"] is True

    # Normalized monochrome reference sheet passes cleanly!
    clean_ref = tmp_path / "ref_clean.png"
    normalize_monochrome_image(img_y).save(clean_ref)
    assert detect_color_cast(clean_ref)["has_color_cast"] is False

    # Extreme aspect-mismatched generated panel image (16:9 image shoved into 1:2 portrait rect -> >60% crop loss!)
    wide_art = tmp_path / "wide_art.png"
    Image.new("RGB", (1600, 900), (180, 180, 180)).save(wide_art)

    char = CharacterBible(
        id="c1", name="爱尔莎", gender_tag="1girl",
        slots=CharacterLayeredSlots(head="short bob hair"),
        state_variants={"worn_out": "slightly yellowed hair, scratches"},
        reference_sheet_path=str(yellow_ref),
    )
    panel = PanelSpec(
        id="p1_1", page=1, index_in_page=1, role=PanelRole.FULL,
        rect=(44, 44, 500, 1600),
        polygon=[(44, 44), (544, 44), (544, 1644), (44, 1644)],
        gen_size=(768, 1344), aspect_ratio="9:16",
        character_ids=["c1"],
        prompt_natural="A robot with golden hair standing quietly. ZERO color tint.",
        prompt_danbooru="1girl, solo, monochrome",
        image_path=str(wide_art),
        texts=[
            TextOverlay(kind=BubbleKind.SPEECH, text="你在想什么? 别扔掉我...", pos=(0.5, 0.2)),
            TextOverlay(kind=BubbleKind.SFX, text="CRASH!", pos=(0.5, 0.8)),
        ],
    )
    manifest = ProjectManifest(
        project_id="val_test", title="验证测试", language="zh", style=style,
        characters=[char],
        pages=[PageSpec(page=1, template_id="manual", panels=[panel])],
    )
    rep = validate_manifest(manifest)
    err_codes = {e.code for e in rep.errors}
    warn_codes = {w.code for w in rep.warnings}
    assert not rep.ok
    assert "MONOCHROME_REF_COLOR_CAST" in err_codes
    assert "ACTUAL_CROP_LOSS" in err_codes
    assert "MONOCHROME_STATE_VARIANT_COLOR_LEAK" in warn_codes
    assert "MONOCHROME_NATURAL_COLOR_LEAK" in warn_codes
    assert "CJK_HALFWIDTH_PUNCT" in warn_codes
    assert "CJK_SINGLE_ELLIPSIS" in warn_codes
    assert "CJK_ENGLISH_SFX" in warn_codes

    # Prompt compiler sanitizes yellowed & bans photographic bokeh / gaussian blur in monochrome mode
    assert "yellow" not in sanitize_for_monochrome("slightly yellowed hair").lower()
    p_cu = PanelSpec(
        id="p1_2", page=1, index_in_page=2, role=PanelRole.CLOSEUP,
        character_ids=["c1"], character_states={"c1": "worn_out"},
        action_and_expression="gentle tearful look",
    )
    nat_cu, dan_cu, neg_cu = compile_panel_prompts(p_cu, manifest)
    assert "yellow" not in nat_cu.lower()
    assert "photographic bokeh" in neg_cu.lower() and "gaussian blur" in neg_cu.lower()
    assert "depth of field" not in dan_cu.lower()


def test_desu_webp_slimming_real_model_and_r2l_pdf_metadata(tmp_path: Path):
    style_rtl = build_style_spec("monochrome_seinen")
    slots = materialize_template("asymmetric_3_top_wide", style_rtl)
    art_path = tmp_path / "art.png"
    # High-res 1600x1000 artwork to verify downscale <= 1280 & WEBP encoding
    arr = np.random.default_rng(7).integers(120, 220, size=(1000, 1600, 3), dtype=np.uint8)
    Image.fromarray(arr).save(art_path)
    ref_path = tmp_path / "ref.png"
    Image.fromarray(arr[:600, :900]).save(ref_path)

    char = CharacterBible(
        id="c1", name="阿岚", gender_tag="1boy",
        slots=CharacterLayeredSlots(head="black hair"),
        reference_sheet_path=str(ref_path), reference_sheet_id="ref-c1",
    )
    panels = [
        PanelSpec(
            id=f"p1_{s.index_in_page}", page=1, index_in_page=s.index_in_page,
            role=s.suggested_role, polygon=s.polygon, rect=s.rect, bleed=s.bleed,
            gen_size=s.gen_size, aspect_ratio=s.aspect_ratio,
            character_ids=["c1"], reference_ids=["ref-c1"], image_path=str(art_path),
            texts=[TextOverlay(kind=BubbleKind.SPEECH, text="你在想什么?", pos=(0.75, 0.25))] if s.index_in_page == 1 else [],
        )
        for s in slots
    ]
    manifest = ProjectManifest(
        project_id="pdf_desu_test", title="电路板测试", style=style_rtl,
        characters=[char], pages=[PageSpec(page=1, template_id="asymmetric_3_top_wide", panels=panels)],
    )
    NovelToMangaDirector.recompile_all_prompts(manifest)

    # 1) R2L PDF verification
    _, pdf_path = compose_all_pages(manifest, tmp_path / "pages", export_pdf=True)
    assert pdf_path and Path(pdf_path).is_file()
    pdf_bytes = Path(pdf_path).read_bytes()
    assert b"/ViewerPreferences << /Direction /R2L >>" in pdf_bytes
    assert b"/PageLayout /TwoPageRight" in pdf_bytes
    assert b"/Outlines" in pdf_bytes
    assert pdf_bytes.rstrip().endswith(b"%%EOF")

    # LTR PDF verification
    manifest_ltr = manifest.model_copy(deep=True)
    manifest_ltr.style = build_style_spec("webtoon_color")
    _, pdf_ltr = compose_all_pages(manifest_ltr, tmp_path / "pages_ltr", export_pdf=True)
    assert b"/Direction /L2R" in Path(pdf_ltr).read_bytes()
    assert b"/PageLayout /TwoPageLeft" in Path(pdf_ltr).read_bytes()

    # 2) Desu .zip WEBP slimming, real active model name, and synchronized text layers
    cfg = MangaFlowConfig(
        active_image_provider="nano_banana",
        nano_banana=NanoBananaConfig(protocol="vertex_ai", model="gemini-3.1-flash-image"),
    )
    desu_zip = export_desu_project(manifest, tmp_path / "slim_desu.zip", config=cfg)
    with zipfile.ZipFile(desu_zip, "r") as outer:
        with zipfile.ZipFile(outer.open("page_01.zip"), "r") as inner:
            base_p = json.loads(inner.read("text2img_basePrompt.json").decode("utf-8"))
            assert base_p["text2img_provider"] == "nano_banana"
            assert base_p["text2img_model"] == "gemini-3.1-flash-image"
            assert "oneObsessionBranch" not in base_p["text2img_model"]

            img_files = [n for n in inner.namelist() if n.endswith(".img")]
            assert img_files
            for imf in img_files:
                data_url = inner.read(imf).decode("utf-8")
                assert data_url.startswith("data:image/webp;base64,")

            refs_loaded = json.loads(inner.read("reference_sheets.json").decode("utf-8"))
            assert refs_loaded and refs_loaded[0]["mimeType"] == "image/webp"

            state_obj = json.loads(json.loads(inner.read("state_000000.json").decode("utf-8")))
            textboxes = [o for o in state_obj["objects"] if o.get("type") in ("textbox", "vertical-textbox")]
            assert textboxes
            assert textboxes[0]["textOrientation"] == "vertical"
            assert "？" in textboxes[0]["text"]


def test_qa_persistent_writeback_populates_panel_scores_and_status():
    from mangaflow.core.models import QAIssue, QAReport
    from mangaflow.qa.reviewer import apply_qa_report_to_page

    p1 = PanelSpec(id="p1_1", page=1, index_in_page=1, status="generated")
    p2 = PanelSpec(id="p1_2", page=1, index_in_page=2, status="generated")
    page = PageSpec(page=1, panels=[p1, p2])
    report = QAReport(
        round_no=1,
        overall_score=8.2,
        scores={"character_consistency": 8.5, "scene_continuity": 8.0, "style_adherence": 8.5},
        passed=False,
        issues=[
            QAIssue(
                panel_id="p1_2", severity="must", category="anatomy",
                issue="six fingers on left hand", suggestion="fix left hand to five natural fingers",
                repair_action="i2i_refine",
            )
        ],
        notes="p1_1 looks great, p1_2 hand needs fix",
    )
    apply_qa_report_to_page(page, report, pass_threshold=7.8)
    assert p1.qa_score is not None and p1.qa_score >= 8.2
    assert p1.status == "qa_passed"
    assert "clean" in p1.qa_feedback.lower()
    assert p2.qa_score is not None and p2.qa_score < p1.qa_score
    assert "six fingers" in p2.qa_feedback


def test_cli_ergonomics_config_positions_missing_config_status_history_and_doctor(tmp_path: Path, monkeypatch, capsys):
    import pytest
    from mangaflow import cli

    # 1) Missing explicit config file MUST raise FileNotFoundError (no silent fallback!)
    missing_cfg = tmp_path / "does_not_exist.yaml"
    with pytest.raises(FileNotFoundError):
        MangaFlowConfig.load(missing_cfg)
    rc_missing = cli.main(["styles", "-c", str(missing_cfg)])
    assert rc_missing != 0
    assert "Config file not found" in capsys.readouterr().err

    # 2) `-c/--config` and `--provider` work BOTH before and after subcommand!
    valid_cfg = tmp_path / "cfg.yaml"
    MangaFlowConfig().save_yaml(valid_cfg)
    parser = cli.build_parser()
    a_before = parser.parse_args(["-c", str(valid_cfg), "--provider", "comfyui", "styles", "--json"])
    a_after = parser.parse_args(["styles", "-c", str(valid_cfg), "--provider", "comfyui", "--json"])
    assert a_before.config == str(valid_cfg) and a_after.config == str(valid_cfg)
    assert a_before.provider == "comfyui" and a_after.provider == "comfyui"
    assert a_before.json is True and a_after.json is True

    # 3) `doctor` returns non-zero exit code when any active backend fails
    async def _fake_doctor_fail(_cfg):
        return {
            "active_image_provider": {"ok": False, "provider": "nano_banana", "error": "missing GEMINI_API_KEY"},
            "llm_provider": {"ok": True, "provider": "gemini", "model": "gemini-2.5-flash"},
        }

    monkeypatch.setattr(cli, "run_doctor", _fake_doctor_fail)
    rc_doc = cli.main(["doctor", "-c", str(valid_cfg)])
    out_doc = capsys.readouterr().out
    assert rc_doc == 1
    assert "FAIL" in out_doc and "Remediation" in out_doc

    # 4) Read-only `status` / `validate` on nonexistent directory fails cleanly WITHOUT creating folders!
    ghost_dir = tmp_path / "ghost_project"
    assert cli.main(["status", "--dir", str(ghost_dir)]) == 1
    assert not ghost_dir.exists(), "Read-only CLI command must not create nonexistent project directories!"

    # 5) Full `status`, `history` (all-target summary & invalid target error), and `compose` Desu hint
    proj_dir = tmp_path / "demo_proj"
    proj_dir.mkdir()
    style = build_style_spec("monochrome_seinen")
    slots = materialize_template("classic_2_weighted_top", style)
    art = proj_dir / "panels" / "p1_1.png"
    art.parent.mkdir(parents=True)
    Image.new("RGB", (800, 600), (210, 210, 210)).save(art)
    panels = [
        PanelSpec(
            id=f"p1_{s.index_in_page}", page=1, index_in_page=s.index_in_page, role=s.suggested_role,
            polygon=s.polygon, rect=s.rect, bleed=s.bleed, gen_size=s.gen_size, aspect_ratio=s.aspect_ratio,
            prompt_natural="quiet rooftop scenery", prompt_danbooru="no humans, rooftop, monochrome",
            image_path=str(art), status="qa_passed", qa_score=8.7,
        )
        for s in slots
    ]
    manifest = ProjectManifest(
        project_id="demo_proj", title="测试项目", style=style,
        pages=[PageSpec(page=1, template_id="classic_2_weighted_top", panels=panels)],
    )
    (proj_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    store = RenderHistoryStore(proj_dir)
    store.record("p1_1", art, action="generate", provider="nano_banana", seed=123)

    # Compose prints Desu launch URL
    assert cli.main(["compose", "--dir", str(proj_dir), "-c", str(valid_cfg)]) == 0
    comp_out = capsys.readouterr().out
    assert "?load_project=" in comp_out and "serve.py" in comp_out

    # Status renders table + JSON cleanly
    assert cli.main(["status", "--dir", str(proj_dir)]) == 0
    st_out = capsys.readouterr().out
    assert "demo_proj" in st_out and "8.7" in st_out
    assert cli.main(["status", "--dir", str(proj_dir), "--json"]) == 0
    st_json = json.loads(capsys.readouterr().out)
    assert st_json["pages"] == 1 and st_json["panels"] == 2 and st_json["avg_panel_qa_score"] == 8.7

    # History without --target summarizes all targets; nonexistent --target returns error exit code 1
    assert cli.main(["history", "--dir", str(proj_dir)]) == 0
    hist_out = capsys.readouterr().out
    assert "p1_1" in hist_out
    assert cli.main(["history", "--dir", str(proj_dir), "-t", "nonexistent_panel"]) == 1
    assert "not found" in capsys.readouterr().err.lower()


def test_novel_loader_encodings_ad_cleaning_chapter_strategies_and_cli_chapters(tmp_path: Path, capsys):
    from mangaflow import cli
    from mangaflow.core.novel_loader import load_novel_text, select_novel_excerpt, split_chapters

    # 1) GB18030 novel with site ads + standard Chinese chapters + prose false-positive guards ("第一回合", "第一卷轴")
    gb_raw = (
        "您下载的该电子书来自:TXT书库\r\n"
        "欢迎访问: www.txtsk.com\r\n"
        "---------------------------------------------\r\n"
        "更多TXT小说下载请访问：http://www.txtsk.com\r\n"
        "该章节的地址：http://www.txtsk.com/Html/Book/55/209/31142.htm\r\n\r\n"
        "第一章新人日子\r\n"
        "2138年3月8日，今天是我的生日。第一回合全部结束，大家都惊呆了！第一卷轴爆开，火花四溅。\r\n"
        "足够长的一段第一章正文内容用于章节有效长度判定。\r\n\r\n"
        "第二章没有旧人的新人赛\r\n"
        "进入了第二世界之后，他握紧了手中的长剑准备迎接挑战。\r\n"
        "足够长的一段第二章正文内容用于章节有效长度判定。\r\n\r\n"
        "第十章 打劫？\r\n"
        "山路上突然跳出一群玩家，大喊打劫，他只是微微一笑。\r\n"
        "足够长的一段第十章正文内容用于章节有效长度判定。\r\n"
    )
    gb_file = tmp_path / "menglong_sample.txt"
    gb_file.write_bytes(gb_raw.encode("gb18030"))

    cleaned_gb = load_novel_text(gb_file)
    assert "www.txtsk.com" not in cleaned_gb
    assert "您下载的该电子书来自" not in cleaned_gb
    assert "该章节的地址" not in cleaned_gb
    chaps_gb = split_chapters(cleaned_gb, filename_stem=gb_file.stem)
    assert [c.title for c in chaps_gb] == ["第一章新人日子", "第二章没有旧人的新人赛", "第十章 打劫？"]

    # 2) UTF-8-BOM novel with `<BookTitle> <ChapterTitle>` prefix + prose sentence trap ("第三节比赛结束的时候...")
    weiwei_raw = (
        "微微一笑很倾城 被抛弃了\n"
        "“微微，来忘情岛，我们把婚离了。”贝微微一上游戏就傻眼了。\n"
        "第三节比赛结束的时候，二喜才如梦初醒的喊了一声：“怎么我们系只领先两分了！”\n"
        "飞卢小说网 b.faloo.com 欢迎广大书友光临阅读，最新、最快、最火的连载作品尽在飞卢小说网！\n"
        "________________________________________\n"
        "微微一笑很倾城 微微抢亲\n"
        "晚上八点整。红衣女侠背着大刀威风凛凛的站在长安城朱雀桥上，等待花轿经过。\n"
        "微微一笑很倾城 “圆满”的暑假\n"
        "这个暑假发生了太多故事，两人并肩走在校园林荫道上相视一笑。\n"
    )
    ww_file = tmp_path / "微微一笑很倾城.txt"
    ww_file.write_bytes(weiwei_raw.encode("utf-8-sig"))

    cleaned_ww = load_novel_text(ww_file)
    assert "b.faloo.com" not in cleaned_ww
    chaps_ww = split_chapters(cleaned_ww, filename_stem=ww_file.stem)
    assert [c.title for c in chaps_ww] == ["被抛弃了", "微微抢亲", "“圆满”的暑假"]
    assert not any("第三节比赛" in c.title for c in chaps_ww)

    # 3) select_novel_excerpt with --chapter, --chapter-range, and --max-chars clean truncation
    ex_single, info_s = select_novel_excerpt(gb_file, chapter=1)
    assert "第一章新人日子" in ex_single and "第二章没有旧人的新人赛" not in ex_single
    assert info_s["total_chapters"] == 3

    ex_range, info_r = select_novel_excerpt(ww_file, chapter_range="1-2")
    assert "被抛弃了" in ex_range and "微微抢亲" in ex_range and "圆满" not in ex_range

    ex_cap, info_c = select_novel_excerpt(gb_file, max_chars=80)
    assert len(ex_cap) <= 80 and info_c["truncated"] is True

    # 4) CLI `chapters` command (table + JSON)
    assert cli.main(["chapters", "--input", str(ww_file)]) == 0
    tbl_out = capsys.readouterr().out
    assert "被抛弃了" in tbl_out and "微微抢亲" in tbl_out

    assert cli.main(["chapters", "--input", str(gb_file), "--json"]) == 0
    ch_json = json.loads(capsys.readouterr().out)
    assert ch_json["total_chapters"] == 3 and ch_json["chapters"][0]["title"] == "第一章新人日子"

    # 5) Real workspace novels regression verification if present
    real_ml = Path(r"D:\Projects\MangaWorkflow\猛龙过江.txt")
    real_ww = Path(r"D:\Projects\MangaWorkflow\微微一笑很倾城.txt")
    if real_ml.is_file():
        ml_chaps = split_chapters(load_novel_text(real_ml), filename_stem=real_ml.stem)
        assert len(ml_chaps) >= 170 and ml_chaps[0].title.startswith("第一章")
    if real_ww.is_file():
        ww_chaps = split_chapters(load_novel_text(real_ww), filename_stem=real_ww.stem)
        assert len(ww_chaps) >= 50 and ww_chaps[0].title == "被抛弃了" and ww_chaps[1].title == "微微抢亲"
        assert not any("第三节比赛" in c.title for c in ww_chaps)


def test_cross_genre_universal_engine_fixes_ascii_word_atomic_starburst_and_state_override():
    from mangaflow.postprocess.compositor import _starburst_points, _wrap_text_columns_vertical

    # 1) Vertical wrapping keeps ASCII words like BOSS / 8000 intact (never split into BO / SS)
    cols = _wrap_text_columns_vertical("恭喜玩家噬魂法师。你是第二世界第一个杀死BOSS半兽统领的玩家！", max_chars_per_col=10)
    assert any("BOSS" in col for col in cols), f"BOSS was split across vertical columns: {cols}"

    cols2 = _wrap_text_columns_vertical("那是……BOSS半兽统领？！", max_chars_per_col=7)
    assert any("BOSS" in col for col in cols2), f"BOSS was split across vertical columns: {cols2}"

    # 2) Wide horizontal SHOUT starburst uses balanced isotropic spikes (no stretched horizontal spears!)
    pts = _starburst_points(0.0, 0.0, 260.0, 50.0, seed_text="不带这样的！！")
    max_x_ext = max(abs(x) for x, _ in pts) - 260.0
    max_y_ext = max(abs(y) for _, y in pts) - 50.0
    assert max_x_ext < 30.0 and abs(max_x_ext - max_y_ext) < 12.0

    # 3) Dual-world state_variant explicitly overrides default props + universal anti-katakana ban
    style = build_style_spec("full_color_anime")
    char = CharacterBible(
        id="c_dual", name="芦苇微微", gender_tag="1girl",
        slots=CharacterLayeredSlots(head="long black hair", upper="red wuxia tunic", signature_anchor="giant broadsword on back"),
        state_variants={"real_world": "modern college student wearing casual hoodie in dorm room, NO sword"},
    )
    panel = PanelSpec(
        id="p3_1", page=3, index_in_page=1, role=PanelRole.MEDIUM,
        character_ids=["c_dual"], character_states={"c_dual": "real_world"},
        action_and_expression="typing on laptop in dorm",
    )
    m = ProjectManifest(project_id="dual", title="dual", style=style, characters=[char], pages=[PageSpec(page=3, panels=[panel])])
    nat, _, neg = compile_panel_prompts(panel, m)
    assert "ACTIVE COSTUME/WORLD OVERRIDE" in nat
    assert "broadsword" not in nat.lower() and "wuxia tunic" not in nat.lower()
    assert "katakana" in neg.lower() and "blank text box" in neg.lower()


def test_stage5_universal_engine_qa_veto_order_safety_tatechuyoko_bleed_folio_and_cli(tmp_path: Path, monkeypatch, capsys):
    import asyncio
    from mangaflow import cli
    from mangaflow.postprocess.compositor import (
        _FONT_CANDIDATES_DIALOGUE,
        _draw_vertical_text_block,
        _vertical_col_cells,
        compose_page,
        normalize_cjk_punctuation,
        resolve_font,
    )
    from mangaflow.postprocess.lettering_placer import detect_placement_violations, enforce_face_and_order_safety
    from mangaflow.providers.base import LLMProvider
    from mangaflow.qa.reviewer import EditorialQAReviewer

    # 1) Exclamation/question collapse (`！！！！！` -> `！！`, `？！！` -> `！？`) & vertical Tate-chu-yoko (`v7`, `？！`, `！！`) / 90° rotated (`BOSS`, `PR3-7150`)
    assert normalize_cjk_punctuation("以貌取人啊！！！！！", is_cjk=True) == "以貌取人啊！！"
    assert normalize_cjk_punctuation("真的吗？？？？", is_cjk=True) == "真的吗？？"
    assert normalize_cjk_punctuation("什么？！！", is_cjk=True) == "什么！？"
    # `v7` and `？！` each take 1 vertical cell (Tate-chu-yoko), NOT 2 stacked cells!
    assert _vertical_col_cells("原点v7") == 3.0
    assert _vertical_col_cells("什么？！") == 3.0
    assert _vertical_col_cells("BOSS") >= 2.0
    assert _vertical_col_cells("PR3-7150") >= 4.0
    layer = Image.new("RGBA", (140, 420), (255, 255, 255, 255))
    f_vf = resolve_font("", _FONT_CANDIDATES_DIALOGUE, 32, weight=600)
    _draw_vertical_text_block(layer, ImageDraw.Draw(layer), ["原点v7？！PR3-7150"], 70.0, 210.0, f_vf, 32, (15, 15, 15, 255))
    # Verify inked pixels were rendered cleanly without exception
    assert int(np.min(np.asarray(layer.convert("L")))) < 100

    # 1b) Cover translucent obi strip respects max width <= 74% of page width, AND bottom cover TITLE renders sleek dark obi ribbon
    style_cov = build_style_spec("full_color_anime")
    cov_panel = PanelSpec(
        id="p1_1", page=1, index_in_page=1, role=PanelRole.COVER,
        polygon=[(0, 0), (1240, 0), (1240, 1754), (0, 1754)], rect=(0, 0, 1240, 1754), bleed=True,
        texts=[
            TextOverlay(kind=BubbleKind.TITLE, text="微微一笑很倾城", pos=(0.5, 0.14), inverted=True),
            TextOverlay(kind=BubbleKind.NARRATION, text="【系统私聊】真水无香：“微微，来忘情岛，我们把婚离了。”", pos=(0.5, 0.925), inverted=True),
            TextOverlay(kind=BubbleKind.TITLE, text="跨世恋歌・双界邂逅", pos=(0.5, 0.85), inverted=False),
        ],
    )
    from mangaflow.postprocess.compositor import _measure_bubble_box, _render_cover_title
    obi_box = _measure_bubble_box(ImageDraw.Draw(Image.new("RGBA", (16, 16))), cov_panel, cov_panel.texts[1], style_cov, scale=1)
    assert float(obi_box["half_w"]) * 2.0 <= 1240 * 0.78
    cov_layer = Image.new("RGBA", (1240, 1754), (255, 255, 255, 0))
    _render_cover_title(cov_layer, cov_panel, cov_panel.texts[2], style_cov, scale=1)
    # Bottom TITLE renders a sleek dark translucent obi band centered at y ~ 0.85 * 1754 = 1491, width <= 82% of page!
    rib_bbox = cov_layer.getbbox()
    assert rib_bbox is not None
    assert (rib_bbox[2] - rib_bbox[0]) <= 1240 * 0.82
    rib_corner_in = cov_layer.getpixel((rib_bbox[0] + 10, rib_bbox[1] + 10))
    assert rib_corner_in[3] >= 180 and max(rib_corner_in[:3]) < 60  # dark translucent editorial ribbon fill!

    # 1c) Head-portrait crop helper isolates upper-center 3/4 head region (zero lower-body weapons!),
    #     AND compile_character_sheet_prompt strips upper/lower/weapons for ANY state_variant name
    from mangaflow.director.prompt_compiler import compile_character_sheet_prompt
    from mangaflow.pipeline.runner import MangaPipelineRunner
    fake_sheet = tmp_path / "base_sheet.png"
    Image.new("RGB", (1344, 896), (250, 250, 250)).save(fake_sheet)
    head_out = Path(MangaPipelineRunner._extract_head_portrait_crop(fake_sheet, tmp_path / "head_crop.png"))
    assert head_out.is_file()
    with Image.open(head_out) as him:
        assert 400 <= him.width <= 520 and 320 <= him.height <= 420

    char_dual = CharacterBible(
        id="char_hero", name="红衣女侠", gender_tag="1girl",
        slots=CharacterLayeredSlots(
            head="long wavy black hair, bright dark eyes",
            upper="crimson wuxia martial arts silk robe with gold sash",
            lower="flowing crimson skirt and martial boots",
            signature_anchor="long wavy black hair, giant heavy greatsword strapped across back, crimson silk robe",
        ),
        state_variants={"campus_casual": "oversized pale gray cotton hoodie and casual blue jeans, completely unarmed"},
    )
    sv_nat, _, _ = compile_character_sheet_prompt(char_dual, style_cov, state_variant="campus_casual")
    assert "long wavy black hair" in sv_nat
    assert "pale gray cotton hoodie" in sv_nat
    assert "crimson wuxia" not in sv_nat.lower()
    assert "greatsword" not in sv_nat.lower()
    assert "martial boots" not in sv_nat.lower()

    # 2) Bottom-bleed page automatically suppresses folio page number, whereas a normal non-bleed page SHOWS it!
    style_rtl = build_style_spec("monochrome_seinen")
    bleed_art = tmp_path / "white_bleed.png"
    Image.new("RGB", (1240, 600), (255, 255, 255)).save(bleed_art)
    slots_bleed = materialize_template("dynamic_4_slanted_bleed", style_rtl)
    bleed_panels = [
        PanelSpec(
            id=f"p5_{s.index_in_page}", page=5, index_in_page=s.index_in_page, role=s.suggested_role,
            polygon=s.polygon, rect=s.rect, bleed=s.bleed, image_path=str(bleed_art),
        )
        for s in slots_bleed
    ]
    out_bleed = Path(compose_page(PageSpec(page=5, panels=bleed_panels), style_rtl, tmp_path / "p5_bleed.png"))
    arr_bleed = np.asarray(Image.open(out_bleed).convert("L"))
    # Bottom outer folio zone (left edge x in [45..85], y in [1718..1748]) must stay pure white (no stamped '05'!)
    assert int(np.min(arr_bleed[1718:1748, 45:85])) == 255

    slots_norm = materialize_template("classic_2_weighted_top", style_rtl)
    norm_panels = [
        PanelSpec(
            id=f"p2_{s.index_in_page}", page=2, index_in_page=s.index_in_page, role=s.suggested_role,
            polygon=s.polygon, rect=s.rect, bleed=s.bleed, image_path=str(bleed_art),
        )
        for s in slots_norm
    ]
    out_norm = Path(compose_page(PageSpec(page=2, panels=norm_panels), style_rtl, tmp_path / "p2_norm.png"))
    arr_norm = np.asarray(Image.open(out_norm).convert("L"))
    # Page 2 in RTL is even -> folio '02' on bottom RIGHT margin (x in [1155..1195], y in [1718..1748]) MUST be inked!
    assert int(np.min(arr_norm[1718:1748, 1155:1195])) < 160

    # 3) Anti-baked-text prompt injection on screen/UI panels + VLM QA hard veto cap (<= 5.5)
    p_ui = PanelSpec(
        id="p2_3", page=2, index_in_page=3, role=PanelRole.INSERT,
        action_and_expression="computer monitor screen glowing in dark dorm",
        texts=[TextOverlay(kind=BubbleKind.SYSTEM_UI, text="系统提示", pos=(0.5, 0.2))],
    )
    m_ui = ProjectManifest(project_id="ui_t", title="ui_t", style=style_rtl, pages=[PageSpec(page=2, panels=[p_ui])])
    nat_ui, _, _ = compile_panel_prompts(p_ui, m_ui)
    assert "CRITICAL POST-PRODUCTION TEXT RULE" in nat_ui

    class _FakeBakedLLM(LLMProvider):
        async def chat_text(self, system_prompt, user_prompt, *, json_mode=False, temperature=None):
            return "{}"

        async def chat_vision(self, system_prompt, user_prompt, image_paths, *, json_mode=False, temperature=None):
            return json.dumps({
                "overall_score": 8.9,
                "baked_text_or_empty_box": True,
                "scores": {"character_consistency": 9.0, "lettering_readability": 8.5},
                "passed": True,
                "issues": [],
                "notes": "looks good except katakana",
            })

        async def health_check(self):
            return {"ok": True}

    reviewer = EditorialQAReviewer(_FakeBakedLLM(), pass_threshold=7.8)
    qa_rep = asyncio.run(reviewer.review_page(m_ui, m_ui.pages[0], round_no=1))
    assert qa_rep.overall_score <= 5.5 and qa_rep.passed is False
    assert any(i.category == "text_leak" and i.severity == "must" for i in qa_rep.issues)

    # 4) Validator catches intra-panel RTL/LTR bubble reading-order inversion & LOW_QA_SCORE (< 7.5)
    style_ltr = build_style_spec("full_color_anime", {"reading_direction": ReadingDirection.LTR, "text_orientation": TextOrientation.HORIZONTAL})
    slots_ltr = materialize_template("classic_2_weighted_top", style_ltr)
    p_inv = PanelSpec(
        id="p2_1", page=2, index_in_page=1, role=PanelRole.ESTABLISHING,
        polygon=slots_ltr[0].polygon, rect=slots_ltr[0].rect, gen_size=slots_ltr[0].gen_size, aspect_ratio=slots_ltr[0].aspect_ratio,
        prompt_natural="two characters talking", qa_score=6.8,
        texts=[
            # Order 1 on RIGHT (x=0.80) precedes Order 2 on LEFT (x=0.20) at same y -> LTR inversion ERROR!
            TextOverlay(kind=BubbleKind.SPEECH, speaker="A", text="先说的话", pos=(0.80, 0.22), reading_order=1),
            TextOverlay(kind=BubbleKind.SPEECH, speaker="B", text="后答的话", pos=(0.20, 0.24), reading_order=2),
        ],
    )
    p_ok = PanelSpec(
        id="p2_2", page=2, index_in_page=2, role=PanelRole.CLOSEUP,
        polygon=slots_ltr[1].polygon, rect=slots_ltr[1].rect, gen_size=slots_ltr[1].gen_size, aspect_ratio=slots_ltr[1].aspect_ratio,
        prompt_natural="closeup expression", qa_score=8.5,
    )
    m_ltr = ProjectManifest(project_id="ltr_v", title="ltr_v", style=style_ltr, pages=[PageSpec(page=2, template_id="classic_2_weighted_top", panels=[p_inv, p_ok])])
    vrep = validate_manifest(m_ltr)
    assert any(e.code == "BUBBLE_READING_ORDER_INVERTED" for e in vrep.errors)
    assert any(w.code == "LOW_QA_SCORE" for w in vrep.warnings)

    # 5) Deterministic face-safe & order-safe guardrail in lettering_placer pushes bubble off face & fixes LTR order!
    faces = [{"name": "A", "box": (0.70, 0.16, 0.90, 0.42)}]
    viols = detect_placement_violations(p_inv, ReadingDirection.LTR, faces, orientation=TextOrientation.HORIZONTAL, style=style_ltr)
    assert len(viols) >= 2
    assert enforce_face_and_order_safety(p_inv, ReadingDirection.LTR, faces, orientation=TextOrientation.HORIZONTAL, style=style_ltr)
    # After deterministic guard, LTR order is cleanly satisfied (order 2 is either further right OR clearly lower)
    t1, t2 = p_inv.texts[0], p_inv.texts[1]
    assert not (t2.pos[0] < t1.pos[0] - 0.12 and t2.pos[1] < t1.pos[1] + 0.18)

    # 5b) Upward thought tail violation caught
    p_thought = PanelSpec(
        id="p2_3", page=2, index_in_page=3, role=PanelRole.MEDIUM, rect=(0, 0, 600, 600),
        texts=[TextOverlay(kind=BubbleKind.THOUGHT, speaker="A", text="心里想着", pos=(0.50, 0.65), tail_target=(0.50, 0.30))],
    )
    th_viols = detect_placement_violations(p_thought, ReadingDirection.LTR, [], orientation=TextOrientation.HORIZONTAL, style=style_ltr)
    assert any("THOUGHT" in v for v in th_viols)

    # 6) CLI `doctor` hint routes strictly by structured `auth_mode` (no false gcloud substring match!) + HTTP 429 hint
    hint_api = cli._doctor_remediation_hint(
        "active_image_provider",
        {"provider": "nano_banana", "protocol": "interactions", "auth_mode": "api_key", "detail": "failed to read gcloud_adc fallback? missing key"},
    )
    assert "api_key" in hint_api.lower() and "gcloud auth" not in hint_api.lower()
    hint_429 = cli._doctor_remediation_hint(
        "active_image_provider",
        {"provider": "nano_banana", "protocol": "vertex_ai", "auth_mode": "gcloud_adc", "detail": "HTTP 429 RESOURCE_EXHAUSTED"},
    )
    assert "429" in hint_429 and "gcloud auth" not in hint_429.lower()

    # 6b) Universal visual-safety sanitizer neutralizes webnovel minor+suggestive anatomy tropes
    from mangaflow.director.prompt_compiler import character_descriptor_for_role, sanitize_for_visual_safety
    raw_unsafe = "Show 小雪 (约16岁少女): twin tails, petite but voluptuous chest, short legs"
    safe_out = sanitize_for_visual_safety(raw_unsafe)
    assert "voluptuous" not in safe_out.lower() and "16岁" not in safe_out
    strict_out = sanitize_for_visual_safety(raw_unsafe, strict=True)
    assert "chest" not in strict_out.lower() and "twin tails" in strict_out.lower()

    # 6c) Close-up state_variant strips lower-body boots/pants/skirts so framing never pulls back!
    char_cu = CharacterBible(
        id="c_cu", name="侠客", gender_tag="1boy",
        slots=CharacterLayeredSlots(head="spiky white hair, sharp eyes"),
        state_variants={"game_armor": "dark cursed armor, armored boots, baggy trousers, magic staff"},
    )
    cu_desc = character_descriptor_for_role(char_cu, PanelRole.CLOSEUP, style_rtl, state_variant="game_armor")
    assert "dark cursed armor" in cu_desc.lower()
    assert "boots" not in cu_desc.lower() and "trousers" not in cu_desc.lower()

    # 7) CLI `chapters` defaults to limit 30, flags skipped/disordered chapter numbers, and catches BrokenPipeError cleanly
    many_chaps = "\n\n".join(f"第{i}章 测试标题\n这是第{i}章足够长的正文内容用于测试默认分章截断展示效果。" for i in range(1, 36))
    many_file = tmp_path / "many.txt"
    many_file.write_text(many_chaps, encoding="utf-8")
    assert cli.main(["chapters", "--input", str(many_file)]) == 0
    ch_out = capsys.readouterr().out
    assert "还有 5 章未显示" in ch_out

    jumped_chaps = (
        "第一章 开端\n这是第一章足够长的正文内容用于测试跳章检测功能。\n\n"
        "第三章 跳过了第二章\n这是第三章足够长的正文内容用于测试跳章检测功能。\n"
    )
    jump_file = tmp_path / "jumped.txt"
    jump_file.write_text(jumped_chaps, encoding="utf-8")
    assert cli.main(["chapters", "--input", str(jump_file)]) == 0
    jump_out = capsys.readouterr().out
    assert "检测到源文本章号存在跳变或乱序" in jump_out

    # 8) CLI `status` deduplicates project_id == title and surfaces NEEDS_REVIEW for low-QA panels
    low_dir = tmp_path / "same_name"
    low_dir.mkdir()
    m_low = ProjectManifest(
        project_id="same_name", title="same_name", style=style_ltr,
        pages=[PageSpec(page=2, template_id="classic_2_weighted_top", panels=[p_inv, p_ok])],
    )
    (low_dir / "manifest.json").write_text(m_low.model_dump_json(indent=2), encoding="utf-8")
    assert cli.main(["status", "--dir", str(low_dir)]) == 0
    st_low_out = capsys.readouterr().out
    assert "same_name — same_name" not in st_low_out
    assert "NEEDS_REVIEW" in st_low_out and "p2_1" in st_low_out

    def _raise_pipe(_args):
        raise BrokenPipeError()

    monkeypatch.setattr(cli, "_dispatch", _raise_pipe)
    assert cli.main(["styles"]) == 0


def test_stage5_qa_subthreshold_closure_and_prev_panel_ref_autolock(tmp_path: Path, monkeypatch):
    import asyncio
    from mangaflow.core.config import MangaFlowConfig
    from mangaflow.director.novel_adapter import NovelToMangaDirector
    from mangaflow.pipeline import runner as runner_mod
    from mangaflow.pipeline.runner import MangaPipelineRunner
    from mangaflow.providers.base import ImageGenResult, ImageProvider, LLMProvider

    # 1) _hydrate_panels auto-enables include_prev_panel_ref across consecutive same-location panels,
    #    but keeps it False when character_states switch worlds or location changes.
    style = build_style_spec("full_color_anime")
    c1 = CharacterBible(
        id="c1", name="微微", gender_tag="1girl",
        slots=CharacterLayeredSlots(head="long black hair", upper="red robe"),
        state_variants={"real_world": "modern hoodie"},
    )
    l1 = LocationBible(id="l_game", name="忘情岛")
    l2 = LocationBible(id="l_dorm", name="宿舍")
    m = ProjectManifest(project_id="auto_ref", title="auto_ref", style=style, characters=[c1], locations=[l1, l2])
    slots = materialize_template("asymmetric_3_top_wide", style)
    director = NovelToMangaDirector(llm=None)  # type: ignore[arg-type]
    panels = director._hydrate_panels(
        page_no=2,
        slots=slots,
        raw_panels=[
            {"index_in_page": 1, "role": "establishing", "location_id": "l_game", "character_ids": ["c1"], "include_prev_panel_ref": False},
            {"index_in_page": 2, "role": "medium", "location_id": "l_game", "character_ids": ["c1"], "include_prev_panel_ref": False},
            {"index_in_page": 3, "role": "closeup", "location_id": "l_game", "character_ids": ["c1"], "character_states": {"c1": "real_world"}, "include_prev_panel_ref": False},
        ],
        default_location_id="l_game",
        manifest=m,
    )
    assert panels[0].include_prev_panel_ref is False
    assert panels[1].include_prev_panel_ref is True   # same location + same state -> auto locked!
    assert panels[2].include_prev_panel_ref is False  # state switched to real_world -> isolated!

    # 2) run_qa_and_repair closes low-score panels (< pass_threshold even if issue is 'nice') AND re-scores after final round!
    img_p1 = tmp_path / "p2_1.png"
    img_p2 = tmp_path / "p2_2.png"
    Image.new("RGB", (600, 600), (240, 240, 240)).save(img_p1)
    Image.new("RGB", (600, 600), (240, 240, 240)).save(img_p2)
    s2 = materialize_template("classic_2_weighted_top", style)
    p21 = PanelSpec(
        id="p2_1", page=2, index_in_page=1, role=PanelRole.ESTABLISHING,
        polygon=s2[0].polygon, rect=s2[0].rect, gen_size=s2[0].gen_size, aspect_ratio=s2[0].aspect_ratio,
        image_path=str(img_p1), status="generated", prompt_natural="scene",
    )
    p22 = PanelSpec(
        id="p2_2", page=2, index_in_page=2, role=PanelRole.CLOSEUP,
        polygon=s2[1].polygon, rect=s2[1].rect, gen_size=s2[1].gen_size, aspect_ratio=s2[1].aspect_ratio,
        image_path=str(img_p2), status="generated", prompt_natural="closeup",
    )
    m_qa = ProjectManifest(
        project_id="qa_close", title="qa_close", style=style,
        pages=[PageSpec(page=2, template_id="classic_2_weighted_top", panels=[p21, p22])],
    )

    class _SeqQA_LLM(LLMProvider):
        def __init__(self):
            self.calls = 0

        async def chat_text(self, system_prompt, user_prompt, *, json_mode=False, temperature=None):
            return "{}"

        async def chat_vision(self, system_prompt, user_prompt, image_paths, *, json_mode=False, temperature=None):
            self.calls += 1
            if self.calls == 1:
                # Round 1: page score 7.6 (< 8.3 threshold), only 'nice' issue on p2_1 -> MUST STILL REPAIR!
                return json.dumps({
                    "overall_score": 7.6,
                    "baked_text_or_empty_box_violation": False,
                    "scores": {"character_consistency": 7.6, "scene_continuity": 7.6},
                    "passed": False,
                    "issues": [
                        {
                            "panel_id": "p2_1",
                            "severity": "nice",
                            "category": "character",
                            "issue": "minor costume inconsistency",
                            "suggestion": "fix jacket color to match reference",
                            "repair_action": "i2i_refine",
                        }
                    ],
                    "notes": "needs minor polish",
                })
            # Verification re-score after repair -> passes cleanly!
            return json.dumps({
                "overall_score": 8.9,
                "baked_text_or_empty_box": False,
                "scores": {"character_consistency": 9.0, "scene_continuity": 8.8},
                "passed": True,
                "issues": [],
                "notes": "clean after repair",
            })

        async def health_check(self):
            return {"ok": True}

    class _DummyImageProvider(ImageProvider):
        name = "dummy"

        def __init__(self):
            self.i2i_calls = 0

        async def generate(self, req):
            if req.source_image_path:
                self.i2i_calls += 1
            out_p = Path(req.output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (600, 600), (210, 225, 245)).save(out_p, format="PNG")
            return ImageGenResult(output_path=str(out_p), provider="dummy", model="dummy-1", seed=req.seed or 1, width=600, height=600)

        async def health_check(self):
            return {"ok": True}

    cfg = MangaFlowConfig()
    cfg.max_qa_rounds = 1
    cfg.qa_pass_threshold = 8.3
    cfg.fallback_image_provider = "none"
    dummy_llm = _SeqQA_LLM()
    dummy_img = _DummyImageProvider()
    monkeypatch.setattr(runner_mod, "create_llm_provider", lambda _c: dummy_llm)
    runner = MangaPipelineRunner(cfg, tmp_path / "work", image_provider=dummy_img)
    runner.compose_and_export(m_qa)
    asyncio.run(runner.run_qa_and_repair(m_qa))
    assert dummy_img.i2i_calls == 1, "Sub-threshold panel with 'nice' issue must be repaired!"
    assert dummy_llm.calls == 2, "Final verification re-score must run after repair!"
    assert p21.qa_score is not None and p21.qa_score >= 8.5
    assert p21.status == "qa_passed"

    # 3) Monotonic QA Auto-Rollback: if a surgical retouch REGRESSES the page (e.g., 7.9 -> 4.3 text leak),
    #    runner automatically restores the pre-repair archived image and score!
    img_r1 = tmp_path / "work_rb" / "panels" / "p2_1.png"
    img_r1.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (600, 600), (20, 200, 20)).save(img_r1)  # distinctive green original!
    p_rb = PanelSpec(
        id="p2_1", page=2, index_in_page=1, role=PanelRole.ESTABLISHING,
        polygon=s2[0].polygon, rect=s2[0].rect, gen_size=s2[0].gen_size, aspect_ratio=s2[0].aspect_ratio,
        image_path=str(img_r1), status="generated", prompt_natural="scene",
    )
    m_rb = ProjectManifest(
        project_id="qa_rb", title="qa_rb", style=style,
        pages=[PageSpec(page=2, template_id="classic_2_weighted_top", panels=[p_rb])],
    )

    class _RegressingQA_LLM(LLMProvider):
        def __init__(self):
            self.calls = 0

        async def chat_text(self, system_prompt, user_prompt, *, json_mode=False, temperature=None):
            return "{}"

        async def chat_vision(self, system_prompt, user_prompt, image_paths, *, json_mode=False, temperature=None):
            self.calls += 1
            if self.calls == 1:
                return json.dumps({
                    "overall_score": 7.9,
                    "baked_text_or_empty_box": False,
                    "scores": {"character_consistency": 7.9},
                    "passed": False,
                    "issues": [{"panel_id": "p2_1", "severity": "nice", "category": "character", "issue": "hand", "suggestion": "refine hand", "repair_action": "i2i_refine"}],
                    "notes": "minor hand polish",
                })
            # Simulated regression: retouch introduced baked text -> score drops to 4.3!
            return json.dumps({
                "overall_score": 4.3,
                "baked_text_or_empty_box": True,
                "scores": {"character_consistency": 8.0, "lettering_readability": 4.0},
                "passed": False,
                "issues": [{"panel_id": "p2_1", "severity": "must", "category": "text_leak", "issue": "baked text", "suggestion": "remove text", "repair_action": "i2i_refine"}],
                "notes": "regressed!",
            })

        async def health_check(self):
            return {"ok": True}

    rb_llm = _RegressingQA_LLM()
    monkeypatch.setattr(runner_mod, "create_llm_provider", lambda _c: rb_llm)
    runner_rb = MangaPipelineRunner(cfg, tmp_path / "work_rb", image_provider=_DummyImageProvider())
    runner_rb.history.record("p2_1", str(img_r1), action="generate", provider="dummy", seed=1)
    runner_rb.compose_and_export(m_rb)
    asyncio.run(runner_rb.run_qa_and_repair(m_rb))
    # Must have auto-rolled back from blue (210,225,245) retouch to original green (20,200,20) AND restored pre-repair score (7.45, NOT 4.3)!
    px_restored = Image.open(img_r1).convert("RGB").getpixel((300, 300))
    assert px_restored[1] > 180 and px_restored[0] < 50, f"Expected restored original green image, got {px_restored}"
    assert p_rb.qa_score is not None and p_rb.qa_score >= 7.4


def test_round4_atomic_per_panel_qa_rollback_texts_restore_and_escalation(tmp_path: Path, monkeypatch):
    """Verify per-panel atomic rollback (keeps improved sibling panel, restores regressed panel art + panel.texts),
    and auto-escalates failed i2i_refine -> regenerate_t2i with merged negative_additions!
    """
    import asyncio
    from mangaflow.core.config import MangaFlowConfig
    from mangaflow.pipeline import runner as runner_mod
    from mangaflow.pipeline.runner import MangaPipelineRunner
    from mangaflow.providers.base import ImageGenResult, ImageProvider, LLMProvider

    style = build_style_spec("monochrome_seinen")
    s2 = materialize_template("classic_2_weighted_top", style)
    work = tmp_path / "atomic_qa"
    (work / "panels").mkdir(parents=True, exist_ok=True)
    img1 = work / "panels" / "p2_1.png"
    img2 = work / "panels" / "p2_2.png"
    Image.new("RGB", (600, 600), (200, 30, 30)).save(img1)  # p2_1 original = RED
    Image.new("RGB", (600, 600), (30, 200, 30)).save(img2)  # p2_2 original = GREEN

    p21 = PanelSpec(
        id="p2_1", page=2, index_in_page=1, role=PanelRole.ESTABLISHING,
        polygon=s2[0].polygon, rect=s2[0].rect, gen_size=s2[0].gen_size, aspect_ratio=s2[0].aspect_ratio,
        image_path=str(img1), status="generated", prompt_natural="scene 1", action_and_expression="holding skull ring",
        texts=[TextOverlay(kind=BubbleKind.SPEECH, speaker="A", text="原来如此", pos=(0.20, 0.20), tail_target=(0.5, 0.5))],
    )
    p22 = PanelSpec(
        id="p2_2", page=2, index_in_page=2, role=PanelRole.CLOSEUP,
        polygon=s2[1].polygon, rect=s2[1].rect, gen_size=s2[1].gen_size, aspect_ratio=s2[1].aspect_ratio,
        image_path=str(img2), status="generated", prompt_natural="scene 2", action_and_expression="handing ring",
        texts=[TextOverlay(kind=BubbleKind.SPEECH, speaker="B", text="给你这个", pos=(0.78, 0.22), tail_target=(0.45, 0.55))],
    )
    m = ProjectManifest(
        project_id="atomic_qa", title="atomic_qa", style=style,
        pages=[PageSpec(page=2, template_id="classic_2_weighted_top", panels=[p21, p22])],
    )

    class _AtomicQALLM(LLMProvider):
        def __init__(self) -> None:
            self.qa_calls = 0

        async def chat_text(self, system_prompt, user_prompt, *, json_mode=False, temperature=None):
            return "{}"

        async def chat_vision(self, system_prompt, user_prompt, image_paths, *, json_mode=False, temperature=None):
            # Lettering optimizer call -> shift bubbles so we can verify p2_2's texts are restored on rollback!
            if "overall_score" not in system_prompt:
                return json.dumps({
                    "faces": [],
                    "placements": [{"index": 0, "pos": [0.35, 0.40], "tail_target": [0.55, 0.60]}],
                })
            self.qa_calls += 1
            if self.qa_calls == 1:
                # Round 1: both p2_1 and p2_2 need i2i_refine (no text_leak yet)
                return json.dumps({
                    "overall_score": 7.7,
                    "baked_text_or_empty_box": False,
                    "scores": {"character_consistency": 7.7, "lettering_readability": 8.0},
                    "passed": False,
                    "issues": [
                        {"panel_id": "p2_1", "severity": "nice", "category": "character", "issue": "polish jacket", "suggestion": "sharpen collar", "repair_action": "i2i_refine"},
                        {"panel_id": "p2_2", "severity": "nice", "category": "character", "issue": "polish hand", "suggestion": "fix hand holding ring", "repair_action": "i2i_refine", "negative_additions": ["key", "padlock"]},
                    ],
                    "notes": "round 1",
                })
            if self.qa_calls == 2:
                # Round 2: p2_1 IMPROVED (clean!), while p2_2 REGRESSED with a brand-new text_leak (must rollback ONLY p2_2 & escalate p2_2 to regenerate_t2i!)
                return json.dumps({
                    "overall_score": 8.6,
                    "baked_text_or_empty_box": False,
                    "scores": {"character_consistency": 8.8, "lettering_readability": 8.4},
                    "passed": False,
                    "issues": [
                        {"panel_id": "p2_2", "severity": "must", "category": "text_leak", "issue": "retouch introduced baked text & key", "suggestion": "draw clean skull ring with zero letters", "repair_action": "i2i_refine", "negative_additions": ["key", "engraved letters"]},
                    ],
                    "notes": "round 2: p2_1 clean, p2_2 regressed with text_leak",
                })
            # Final verification after escalated regenerate_t2i on p2_2 -> BOTH clean 9.1!
            return json.dumps({
                "overall_score": 9.1,
                "baked_text_or_empty_box": False,
                "scores": {"character_consistency": 9.2, "lettering_readability": 9.0},
                "passed": True,
                "issues": [],
                "notes": "all clean after escalation",
            })

        async def health_check(self):
            return {"ok": True}

    class _TrackingImageProvider(ImageProvider):
        name = "dummy"

        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        async def generate(self, req):
            is_edit = bool(req.source_image_path)
            self.calls.append({"panel_id": req.panel_id, "is_edit": is_edit, "neg": req.negative_prompt})
            out_p = Path(req.output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            # Repaired edit -> BLUE (40, 40, 220); escalated T2I regen -> YELLOW (235, 220, 40)
            col = (40, 40, 220) if is_edit else (235, 220, 40)
            Image.new("RGB", (600, 600), col).save(out_p, format="PNG")
            return ImageGenResult(output_path=str(out_p), provider="dummy", model="dummy-1", seed=req.seed or 1, width=600, height=600)

        async def health_check(self):
            return {"ok": True}

    cfg = MangaFlowConfig()
    cfg.max_qa_rounds = 2
    cfg.qa_pass_threshold = 8.3
    cfg.fallback_image_provider = "none"
    qa_llm = _AtomicQALLM()
    img_prov = _TrackingImageProvider()
    monkeypatch.setattr(runner_mod, "create_llm_provider", lambda _c: qa_llm)
    runner = MangaPipelineRunner(cfg, work, image_provider=img_prov)
    runner.history.record("p2_1", str(img1), action="generate", provider="dummy", seed=1)
    runner.history.record("p2_2", str(img2), action="generate", provider="dummy", seed=2)
    runner.compose_and_export(m)

    asyncio.run(runner.run_qa_and_repair(m))

    # 1) p2_1 kept its Round 1 improved BLUE edit (NOT clobbered by p2_2's rollback!)
    px1 = Image.open(img1).convert("RGB").getpixel((300, 300))
    assert px1[2] > 180 and px1[0] < 80, f"p2_1 improved repair should stay BLUE, got {px1}"
    # 2) p2_2 was rolled back after Round 1 regression AND escalated in Round 2 to T2I regenerate (YELLOW)!
    t2i_p22_calls = [c for c in img_prov.calls if c["panel_id"] == "p2_2" and not c["is_edit"]]
    assert len(t2i_p22_calls) == 1, f"p2_2 must escalate from i2i_refine to regenerate_t2i: {img_prov.calls}"
    # 3) negative_additions ("key", "padlock", "engraved letters") were merged into p2_2.negative_prompt!
    neg_p22 = str(t2i_p22_calls[0]["neg"]).lower()
    assert "key" in neg_p22 and "padlock" in neg_p22 and "engraved letters" in neg_p22
    px2 = Image.open(img2).convert("RGB").getpixel((300, 300))
    assert px2[0] > 200 and px2[1] > 190 and px2[2] < 80, f"p2_2 escalated T2I should be YELLOW, got {px2}"

    # 4) Verify final-round single-panel rollback also restores exact pre-repair `panel.texts`!
    work2 = tmp_path / "atomic_texts_rb"
    (work2 / "panels").mkdir(parents=True, exist_ok=True)
    im_a = work2 / "panels" / "p2_1.png"
    im_b = work2 / "panels" / "p2_2.png"
    Image.new("RGB", (600, 600), (200, 30, 30)).save(im_a)
    Image.new("RGB", (600, 600), (30, 200, 30)).save(im_b)
    pa = PanelSpec(
        id="p2_1", page=2, index_in_page=1, role=PanelRole.ESTABLISHING,
        polygon=s2[0].polygon, rect=s2[0].rect, gen_size=s2[0].gen_size, aspect_ratio=s2[0].aspect_ratio,
        image_path=str(im_a), status="generated", prompt_natural="a",
        texts=[TextOverlay(kind=BubbleKind.SPEECH, speaker="A", text="甲", pos=(0.20, 0.20))],
    )
    pb = PanelSpec(
        id="p2_2", page=2, index_in_page=2, role=PanelRole.CLOSEUP,
        polygon=s2[1].polygon, rect=s2[1].rect, gen_size=s2[1].gen_size, aspect_ratio=s2[1].aspect_ratio,
        image_path=str(im_b), status="generated", prompt_natural="b",
        texts=[TextOverlay(kind=BubbleKind.SPEECH, speaker="B", text="乙", pos=(0.81, 0.19))],
    )
    m2 = ProjectManifest(project_id="rb_txt", title="rb_txt", style=style, pages=[PageSpec(page=2, template_id="classic_2_weighted_top", panels=[pa, pb])])

    class _FinalRoundSplitLLM(LLMProvider):
        def __init__(self) -> None:
            self.qa_calls = 0

        async def chat_text(self, s, u, *, json_mode=False, temperature=None):
            return "{}"

        async def chat_vision(self, s, u, imgs, *, json_mode=False, temperature=None):
            if "overall_score" not in s:
                return json.dumps({"faces": [], "placements": [{"index": 0, "pos": [0.44, 0.44], "tail_target": [0.55, 0.65]}]})
            self.qa_calls += 1
            if self.qa_calls == 1:
                return json.dumps({
                    "overall_score": 7.8, "baked_text_or_empty_box": False,
                    "scores": {"character_consistency": 7.8}, "passed": False,
                    "issues": [
                        {"panel_id": "p2_1", "severity": "nice", "category": "character", "issue": "minor", "suggestion": "polish", "repair_action": "i2i_refine"},
                        {"panel_id": "p2_2", "severity": "nice", "category": "character", "issue": "minor", "suggestion": "polish", "repair_action": "i2i_refine"},
                    ],
                })
            # Final verify: p2_1 improved to 9.0, p2_2 introduced new text_leak -> ONLY p2_2 rolls back image + texts!
            return json.dumps({
                "overall_score": 8.9, "baked_text_or_empty_box": False,
                "scores": {"character_consistency": 9.0}, "passed": False,
                "issues": [{"panel_id": "p2_2", "severity": "must", "category": "text_leak", "issue": "baked katakana", "suggestion": "erase", "repair_action": "i2i_refine"}],
            })

        async def health_check(self):
            return {"ok": True}

    cfg1 = MangaFlowConfig()
    cfg1.max_qa_rounds = 1
    cfg1.qa_pass_threshold = 8.3
    cfg1.fallback_image_provider = "none"
    monkeypatch.setattr(runner_mod, "create_llm_provider", lambda _c: _FinalRoundSplitLLM())
    runner2 = MangaPipelineRunner(cfg1, work2, image_provider=_TrackingImageProvider())
    runner2.history.record("p2_1", str(im_a), action="generate", provider="dummy", seed=1)
    runner2.history.record("p2_2", str(im_b), action="generate", provider="dummy", seed=2)
    runner2.compose_and_export(m2)
    asyncio.run(runner2.run_qa_and_repair(m2))
    # p2_1 kept BLUE edit + updated bubble pos (0.44, 0.44)
    assert Image.open(im_a).convert("RGB").getpixel((300, 300))[2] > 180
    assert abs(pa.texts[0].pos[0] - 0.44) < 0.05
    # p2_2 rolled back to original GREEN art AND original bubble pos (0.81, 0.19)!
    assert Image.open(im_b).convert("RGB").getpixel((300, 300))[1] > 180
    assert pb.texts[0].pos == (0.81, 0.19)


def test_round4_palette_lock_camera_guard_reuse_bible_and_compile_cli(tmp_path: Path, monkeypatch, capsys):
    """Verify:
    - Full-color canonical_palette / state_palettes lock + FULL_COLOR_PALETTE_CONFLICT validator
    - Single unified physical camera space prompt guard + anti-blade/visor/hologram letter negatives
    - `--reuse-bible` cross-chapter character/location ID inheritance & self-contained reference adoption
    - Offline `mangaflow compile --dir ... --export-queue --json`
    """
    import asyncio
    from mangaflow import cli
    from mangaflow.core.config import MangaFlowConfig
    from mangaflow.director.prompt_compiler import compile_character_sheet_prompt, compile_panel_prompts
    from mangaflow.pipeline import runner as runner_mod
    from mangaflow.pipeline.runner import MangaPipelineRunner
    from mangaflow.providers.base import ImageGenResult, ImageProvider, LLMProvider

    style_col = build_style_spec("full_color_anime")
    ch = CharacterBible(
        id="char_heroine", name="红衣女侠", gender_tag="1girl",
        slots=CharacterLayeredSlots(
            head="long wavy dark brown hair, bright dark eyes",
            upper="crimson red wuxia tunic with gold trim",
            lower="crimson trousers and dark boots",
            signature_anchor="long wavy dark brown hair",
            canonical_palette="dark brown wavy hair, crimson red wuxia tunic with gold trim",
        ),
        state_variants={"real_world": "modern oversized navy-blue and gray tracksuit"},
        state_palettes={"real_world": "dark brown wavy hair, navy-blue and gray tracksuit"},
    )
    loc = LocationBible(id="loc_island", name="忘情岛", time_of_day="dusk", lighting="violet twilight", architecture_and_props="misty stone bridge")

    # 1) Character sheet & panel prompts inject CANONICAL COLOR LOCK + SINGLE UNIFIED PHYSICAL CAMERA SPACE + anti-letter negatives
    sh_nat_base, _, sh_neg = compile_character_sheet_prompt(ch, style_col)
    assert "CANONICAL COLOR LOCK (MUST NOT DRIFT)" in sh_nat_base and "crimson red wuxia tunic" in sh_nat_base
    sh_nat_rw, _, _ = compile_character_sheet_prompt(ch, style_col, state_variant="real_world")
    assert "CANONICAL COLOR LOCK (MUST NOT DRIFT)" in sh_nat_rw and "navy-blue and gray tracksuit" in sh_nat_rw
    for neg_tok in ("holographic letters", "rune alphabet", "visor text", "blade letters"):
        assert neg_tok in sh_neg

    slots = materialize_template("classic_2_weighted_top", style_col)
    p_conflict = PanelSpec(
        id="p1_1", page=1, index_in_page=1, role=PanelRole.MEDIUM,
        polygon=slots[0].polygon, rect=slots[0].rect, gen_size=slots[0].gen_size, aspect_ratio=slots[0].aspect_ratio,
        location_id="loc_island", character_ids=["char_heroine"],
        action_and_expression="standing proudly on the bridge wearing a teal green tunic",
    )
    p_clean = PanelSpec(
        id="p1_2", page=1, index_in_page=2, role=PanelRole.MEDIUM,
        polygon=slots[1].polygon, rect=slots[1].rect, gen_size=slots[1].gen_size, aspect_ratio=slots[1].aspect_ratio,
        location_id="loc_island", character_ids=["char_heroine"],
        action_and_expression="standing proudly on the bridge wearing her crimson red tunic",
    )
    m_pal = ProjectManifest(
        project_id="pal_test", title="PalTest", style=style_col, characters=[ch], locations=[loc],
        pages=[PageSpec(page=1, template_id="classic_2_weighted_top", panels=[p_conflict, p_clean])],
    )
    for p in m_pal.all_panels():
        p.prompt_natural, p.prompt_danbooru, p.negative_prompt = compile_panel_prompts(p, m_pal)
    assert "SINGLE UNIFIED PHYSICAL CAMERA SPACE" in p_clean.prompt_natural
    assert "disembodied foreground close-up hands" in p_clean.prompt_natural
    assert "CANONICAL COLOR LOCK (MUST NOT DRIFT)" in p_clean.prompt_natural
    assert "blade letters" in p_clean.negative_prompt

    vrep = validate_manifest(m_pal)
    conflict_warns = [w for w in vrep.warnings if w.code == "FULL_COLOR_PALETTE_CONFLICT"]
    assert len(conflict_warns) == 1 and conflict_warns[0].scope == "p1_1"

    # 2) `--reuse-bible` inherits previous chapter's character/location IDs, palettes, & copies reference PNGs -> Wave 1 marked done!
    ch1_dir = tmp_path / "ep01"
    (ch1_dir / "references").mkdir(parents=True, exist_ok=True)
    ref_hero_p = ch1_dir / "references" / "ref_char_heroine.png"
    ref_loc_p = ch1_dir / "references" / "ref_loc_island_wide.png"
    Image.new("RGB", (600, 400), (210, 80, 80)).save(ref_hero_p)
    Image.new("RGB", (600, 340), (80, 120, 210)).save(ref_loc_p)
    ch.reference_sheet_path = str(ref_hero_p)
    ch.reference_sheet_id = "ref-char_heroine"
    loc.reference_sheet_paths = {"wide": str(ref_loc_p)}
    loc.reference_sheet_id = "ref-loc_island"
    ch1_manifest_p = ch1_dir / "manifest.json"
    ch1_manifest_p.write_text(m_pal.model_dump_json(indent=2), encoding="utf-8")

    class _ReuseDirectorLLM(LLMProvider):
        def __init__(self) -> None:
            self.bible_prompt_seen = ""
            self.calls = 0

        async def chat_text(self, system_prompt, user_prompt, *, json_mode=False, temperature=None):
            self.calls += 1
            if self.calls == 1:
                self.bible_prompt_seen = user_prompt
                return json.dumps({
                    "title": "第2话",
                    "characters": [
                        # Deliberately give a renamed ID for returning character by name to test canonical ID recovery!
                        {"id": "char_new_dup", "name": "红衣女侠", "gender_tag": "1girl", "slots": {"head": "brown hair", "upper": "red robe"}, "state_variants": {"wedding": "embroidered bridal dress"}, "state_palettes": {"wedding": "bright scarlet gold bridal dress"}},
                        {"id": "char_rival", "name": "白衣琴师", "gender_tag": "1boy", "slots": {"head": "black hair", "upper": "white silk robe", "canonical_palette": "jet black hair, pure white silk robe"}},
                    ],
                    "locations": [
                        {"id": "loc_island", "name": "忘情岛", "time_of_day": "night"},
                    ],
                }, ensure_ascii=False)
            if self.calls == 2:
                return json.dumps({"pages": [{"page": 1, "panel_count": 2, "mood": "dialogue", "location_id": "loc_island", "summary": "重逢", "page_turn_hook": "新对手现身"}]}, ensure_ascii=False)
            return json.dumps({
                "panels": [
                    {"index_in_page": 1, "role": "establishing", "beat_summary": "忘情岛夜景", "location_id": "loc_island", "character_ids": ["char_heroine"], "action_and_expression": "standing on bridge in crimson red tunic", "texts": []},
                    {"index_in_page": 2, "role": "medium", "beat_summary": "琴师登场", "location_id": "loc_island", "character_ids": ["char_heroine", "char_rival"], "action_and_expression": "heroine facing white-robed rival", "texts": []},
                ]
            }, ensure_ascii=False)

        async def chat_vision(self, s, u, imgs, *, json_mode=False, temperature=None):
            return "{}"

        async def health_check(self):
            return {"ok": True}

    class _NoCloudImg(ImageProvider):
        name = "dummy"
        async def generate(self, req):
            raise AssertionError("plan_only must not generate images!")
        async def health_check(self):
            return {"ok": True}

    reuse_llm = _ReuseDirectorLLM()
    monkeypatch.setattr(runner_mod, "create_llm_provider", lambda _c: reuse_llm)
    cfg = MangaFlowConfig()
    cfg.fallback_image_provider = "none"
    ch2_dir = tmp_path / "ep02"
    runner_ep2 = MangaPipelineRunner(cfg, ch2_dir, image_provider=_NoCloudImg())
    m_ep2 = asyncio.run(
        runner_ep2.run_novel2manga(
            "第二话故事正文：红衣女侠重返忘情岛，遇见白衣琴师。",
            style=style_col, target_pages=1, plan_only=True, reuse_bible_from=ch1_manifest_p,
        )
    )
    assert "上一话已定型视觉圣经" in reuse_llm.bible_prompt_seen
    # Returning heroine recovered canonical ID `char_heroine`, preserved canonical_palette, merged new `wedding` state, and copied ref PNG locally!
    hero_ep2 = m_ep2.get_character("char_heroine")
    assert hero_ep2 is not None and m_ep2.get_character("char_rival") is not None
    assert "crimson red wuxia tunic" in hero_ep2.slots.canonical_palette
    assert "real_world" in hero_ep2.state_variants and "wedding" in hero_ep2.state_variants
    assert Path(hero_ep2.reference_sheet_path).parent.resolve() == (ch2_dir / "references").resolve()
    assert Path(hero_ep2.reference_sheet_path).is_file()

    q_ep2 = json.loads((ch2_dir / "render_queue.json").read_text(encoding="utf-8"))
    by_tid = {j["target_id"]: j for j in q_ep2["jobs"]}
    assert by_tid["ref_char_heroine"]["status"] == "done"
    assert by_tid["ref_loc_island_wide"]["status"] == "done"
    assert by_tid["ref_char_rival"]["status"] == "pending"

    # 3) Offline `mangaflow compile --dir ... --export-queue --json`
    valid_cfg = tmp_path / "cfg_c.yaml"
    cfg.save_yaml(valid_cfg)
    assert cli.main(["compile", "--dir", str(ch2_dir), "--export-queue", "--json", "-c", str(valid_cfg)]) == 0
    comp_out = json.loads(capsys.readouterr().out)
    assert comp_out["validation"]["ok"] is True
    assert comp_out["queue_summary"]["total"] == len(q_ep2["jobs"])


def test_round4_vf_scaled_weight_horizontal_orphan_desu_vector_bubbles_head_cache_and_win_pipe(tmp_path: Path, monkeypatch):
    """Verify:
    - `_scaled_variant_font` preserves & boosts VF weight axis (no silent reset to 400!)
    - `_wrap_text_lines_horizontal` prevents 1-char trailing orphan lines
    - `desu_bridge.py` exports native Fabric.js 5.3.0 vector polygon bubbles + independent tail polygons + thought circles + double-rect system_ui
    - `.cache/head_crops/` isolation + backward compatibility with legacy `references/.head_crop_*`
    - Windows PowerShell `OSError(22)` broken pipe exits cleanly with code 0
    """
    from mangaflow import cli
    from mangaflow.core.config import MangaFlowConfig
    from mangaflow.pipeline.runner import MangaPipelineRunner
    from mangaflow.postprocess.compositor import (
        _FONT_CANDIDATES_DIALOGUE,
        _FONT_META_BY_ID,
        _scaled_variant_font,
        _wrap_text_lines_horizontal,
        resolve_font,
    )
    from mangaflow.postprocess.desu_bridge import export_desu_project
    from mangaflow.providers.base import ImageGenResult, ImageProvider

    # 1) VF weight preservation & weight_delta boost in `_scaled_variant_font`
    f_base = resolve_font("", _FONT_CANDIDATES_DIALOGUE, 32, weight=600)
    f_rot = _scaled_variant_font(f_base, 26, weight_delta=100)
    if id(f_base) in _FONT_META_BY_ID:
        assert _FONT_META_BY_ID[id(f_base)][1] == 600
        assert _FONT_META_BY_ID[id(f_rot)][1] == 700
        # Verify heavier stroke ink on NotoSerifSC-VF when available on host
        if "VF" in _FONT_META_BY_ID[id(f_rot)][0]:
            f_thin = resolve_font(_FONT_META_BY_ID[id(f_rot)][0], [], 26, weight=400)
            im_thin = Image.new("L", (140, 60), 255)
            im_bold = Image.new("L", (140, 60), 255)
            ImageDraw.Draw(im_thin).text((70, 30), "BOSS8000", font=f_thin, fill=0, anchor="mm")
            ImageDraw.Draw(im_bold).text((70, 30), "BOSS8000", font=f_rot, fill=0, anchor="mm")
            assert int(np.sum(np.asarray(im_bold) < 128)) > int(np.sum(np.asarray(im_thin) < 128))

    # 2) Horizontal wrap orphan prevention & natural clause-pause line breaking (never splits words right before/after `……` or `，`)
    wrapped_h = _wrap_text_lines_horizontal("这是一段用于验证横排自动换行绝对不会出现孤零零一字的测试。", 10)
    assert len(wrapped_h) >= 2
    assert len(wrapped_h[-1].rstrip("。！？，")) >= 2, f"Orphan last line detected: {wrapped_h}"
    wrapped_pause = _wrap_text_lines_horizontal("本服第一高手……一笑奈何？！大神啊！", 10)
    assert wrapped_pause == ["本服第一高手……", "一笑奈何？！大神啊！"], f"Pause wrap split word: {wrapped_pause}"
    wrapped_comma = _wrap_text_lines_horizontal("不行，我一笑奈何的婚礼，怎么可以随便。", 10)
    assert wrapped_comma == ["不行，我一笑奈何的婚礼，", "怎么可以随便。"], f"Comma pause wrap split word: {wrapped_comma}"

    # 3) `desu_bridge.py` true Fabric 5.3.0 vector polygon bubbles + independent tail polygons + thought circles + double-line system_ui
    style = build_style_spec("monochrome_seinen")
    slots = materialize_template("classic_2_weighted_top", style)
    art_p = tmp_path / "art.png"
    Image.new("RGB", (800, 600), (245, 245, 245)).save(art_p)
    p1 = PanelSpec(
        id="p1_1", page=1, index_in_page=1, role=PanelRole.MEDIUM,
        polygon=slots[0].polygon, rect=slots[0].rect, gen_size=slots[0].gen_size, aspect_ratio=slots[0].aspect_ratio,
        image_path=str(art_p),
        texts=[
            TextOverlay(kind=BubbleKind.SPEECH, speaker="A", text="你好呀", pos=(0.20, 0.25), tail_target=(0.50, 0.70), reading_order=1),
            TextOverlay(kind=BubbleKind.WHISPER, speaker="B", text="悄悄话", pos=(0.50, 0.25), tail_target=(0.50, 0.70), reading_order=2),
            TextOverlay(kind=BubbleKind.SHOUT, speaker="C", text="住手！", pos=(0.80, 0.25), tail_target=(0.60, 0.70), reading_order=3),
        ],
    )
    p2 = PanelSpec(
        id="p1_2", page=1, index_in_page=2, role=PanelRole.MEDIUM,
        polygon=slots[1].polygon, rect=slots[1].rect, gen_size=slots[1].gen_size, aspect_ratio=slots[1].aspect_ratio,
        image_path=str(art_p),
        texts=[
            TextOverlay(kind=BubbleKind.THOUGHT, speaker="A", text="心里想着", pos=(0.25, 0.25), tail_target=(0.45, 0.75), reading_order=1),
            TextOverlay(kind=BubbleKind.SYSTEM_UI, speaker="SYS", text="命令模式启动", pos=(0.75, 0.25), tail_target=(0.55, 0.75), reading_order=2),
            TextOverlay(kind=BubbleKind.SFX, text="咯吱", pos=(0.50, 0.60), rotation=-12.0, reading_order=3),
        ],
    )
    m_desu = ProjectManifest(project_id="vec_desu", title="矢量气泡测试", style=style, pages=[PageSpec(page=1, template_id="classic_2_weighted_top", panels=[p1, p2])])
    zpath = Path(export_desu_project(m_desu, tmp_path / "vec_desu.zip", embed_reference_sheets=False))
    with zipfile.ZipFile(zpath, "r") as ozf:
        inner_bytes = ozf.read("page_01.zip")
    with zipfile.ZipFile(io.BytesIO(inner_bytes), "r") as izf:
        state = json.loads(json.loads(izf.read("state_000000.json").decode("utf-8")))
    objs = state["objects"]
    assert not any(o["type"] == "ellipse" for o in objs), "Legacy ellipse bubbles must be replaced by true vector polygons!"
    by_kind = {}
    for idx_o, o in enumerate(objs):
        bk = o.get("bubbleKind")
        if bk:
            by_kind.setdefault(bk, []).append((idx_o, o))
    # Every bubble body is a crisp Fabric polygon with >= 20 points (except double-rect system_ui)
    assert by_kind["speech"][0][1]["type"] == "polygon" and len(by_kind["speech"][0][1]["points"]) >= 40
    assert by_kind["whisper"][0][1]["type"] == "polygon" and by_kind["whisper"][0][1].get("strokeDashArray") == [8, 6]
    assert by_kind["shout"][0][1]["type"] == "polygon" and len(by_kind["shout"][0][1]["points"]) >= 24
    assert by_kind["thought"][0][1]["type"] == "polygon" and len(by_kind["thought"][0][1]["points"]) >= 60
    # Tails emitted BEFORE their bubble bodies so bubble fill masks base seam!
    assert by_kind["speech_tail"][0][0] < by_kind["speech"][0][0]
    assert by_kind["shout_tail"][0][0] < by_kind["shout"][0][0]
    assert by_kind["system_ui_tail"][0][0] < by_kind["system_ui"][0][0]
    # Thought emits 3 decreasing circles; system_ui emits outer + inner rect
    circles = [o for o in objs if o["type"] == "circle" and o.get("bubbleKind") == "thought_dot"]
    assert len(circles) == 3 and circles[0]["radius"] > circles[1]["radius"] > circles[2]["radius"]
    assert "system_ui_inner" in by_kind and by_kind["system_ui_inner"][0][1]["type"] == "rect"
    # Every Fabric 5.3.0 text object MUST include `styles: {}`; vertical speech/thought/shout/system use native `vertical-textbox`,
    # while `BubbleKind.SFX` MUST stay horizontal `textbox` with `paintFirst: "stroke"` so CJK SFX never reverses (`咯吱` != `吱咯`)!
    textboxes = [o for o in objs if o["type"] in ("textbox", "vertical-textbox")]
    assert len(textboxes) >= 6
    assert all(isinstance(tb.get("styles"), dict) for tb in textboxes)
    sfx_tbs = [tb for tb in textboxes if tb.get("bubbleKind") == "sfx"]
    non_sfx_tbs = [tb for tb in textboxes if tb.get("bubbleKind") != "sfx"]
    assert len(sfx_tbs) == 1 and sfx_tbs[0]["type"] == "textbox" and sfx_tbs[0].get("paintFirst") == "stroke"
    assert all(tb["type"] == "vertical-textbox" and tb.get("vertical-textbox") == tb.get("text") for tb in non_sfx_tbs)

    # 4) `.cache/head_crops/` isolation + legacy `references/.head_crop_*` backward compatibility
    class _NoCloud(ImageProvider):
        name = "dummy"
        async def generate(self, req):
            raise AssertionError("no cloud")
        async def health_check(self):
            return {"ok": True}

    r_fresh = MangaPipelineRunner(MangaFlowConfig(), tmp_path / "fresh_cache", image_provider=_NoCloud())
    hc_new = r_fresh._head_crop_path("c_new")
    assert ".cache" in hc_new.parts and "head_crops" in hc_new.parts and hc_new.name == ".head_crop_c_new.png"
    # Legacy file in references/ is transparently honored if already present
    legacy_hc = r_fresh.refs_dir / ".head_crop_c_old.png"
    Image.new("RGB", (64, 64), (200, 200, 200)).save(legacy_hc)
    assert r_fresh._head_crop_path("c_old") == legacy_hc

    # 5) Windows PowerShell `OSError(22, 'Invalid argument')` broken pipe returns exit code 0 cleanly!
    def _raise_win_pipe(_args):
        raise OSError(22, "Invalid argument")

    monkeypatch.setattr(cli, "_dispatch", _raise_win_pipe)
    assert cli.main(["styles"]) == 0









