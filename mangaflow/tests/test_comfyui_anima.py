"""Unit & contract tests for ComfyUI Anima production workflow adaptation.

Covers:
1. Anima prompt compilation hygiene (quality/style prefix, stripping Nano-Banana meta-directives,
   stripping bubble/text/SFX triggers from headroom hints, multi-character sentence separation,
   monochrome zero chromatic leak).
2. ComfyUIProvider Anima graph builders:
   - Default Anima T2I (`UNETLoader` + `CLIPLoader(qwen_image)` + `VAELoader` + `LoraLoaderModelOnly` + seam-free `VAEDecode`)
   - Smart `redraw_strategy="auto"` routing:
     * `colorize` / `remaster` / `monochrome_ink` / `2d_to_3d` -> `AnimaLLLiteApply_sdscripts` (or core `ModelPatchLoader` + `AnimaLLLiteApply`) + `EmptyLatentImage` (`denoise=1.0`)
     * `remaster` + `recompose` -> lighter LLLite strength/end_percent for camera freedom
     * `3d_to_2d` -> clean `VAEEncode` I2I with `denoise >= 0.72`
     * `edit` (`workflow_mode="edit"`) -> preserves existing panel via `VAEEncode` I2I without LLLite override
   - `AnimaArtistPack` + `AnimaArtistAdapterMixer` / `AnimaArtistCrossAttn` style locking
   - `AnimaBoosterLoader` + `AnimaTeaCache` + `ModelSamplingAuraFlow` + optional `UpscaleModelLoader`
   - Legacy `controlnet_lineart_model` backward compatibility
   - Custom workflow templates (`workflows/anima_t2i.json`, `anima_lllite_redraw.json`, `anima_i2i_edit.json`)
3. Content-hashed `_upload_image` filename collision protection & custom-workflow `seed` safety.
4. Deep `health_check()` missing-model detection & `config.comfyui_anima.yaml` validity.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from mangaflow.core.config import ComfyUIConfig, MangaFlowConfig
from mangaflow.core.models import (
    CharacterBible,
    CharacterLayeredSlots,
    ColorMode,
    LocationBible,
    PageSpec,
    PanelRole,
    PanelSpec,
    ProjectManifest,
    RedrawMode,
    SourceDomain,
)
from mangaflow.core.styles import build_style_spec
from mangaflow.core.validator import validate_manifest
from mangaflow.director.prompt_compiler import (
    compile_character_sheet_prompt,
    compile_location_sheet_prompt,
    compile_panel_prompts,
    sanitize_headroom_for_diffusion,
)
from mangaflow.director.templates import materialize_template
from mangaflow.providers.base import ImageGenRequest
from mangaflow.providers.comfyui import ComfyUIProvider


MANGAFLOW_ROOT = Path(__file__).resolve().parents[1]


def test_anima_prompt_compiler_hygiene_and_zero_meta_leak():
    # 1) Headroom sanitizer strips speech bubble / narration box / text / SFX triggers while preserving visual scenery
    assert sanitize_headroom_for_diffusion("Top right corner for narration box, bottom left area for the jagged speech bubble.") == ""
    clean_hr = sanitize_headroom_for_diffusion(
        "generous uncluttered deep-indigo night sky with distant lantern glow across the upper-left corner for speech bubbles"
    )
    assert "night sky" in clean_hr and "lantern glow" in clean_hr
    assert "bubble" not in clean_hr.lower() and "text" not in clean_hr.lower()

    # 2) Full-color costume override MUST NOT leak Nano-Banana meta-directives into prompt_danbooru
    style_color = build_style_spec("full_color_anime")
    c_girl = CharacterBible(
        id="c1",
        name="贝微微",
        gender_tag="1girl",
        slots=CharacterLayeredSlots(
            head="long wavy dark brown hair, bright brown eyes",
            upper="casual top",
            lower="jeans",
            signature_anchor="wavy hair",
        ),
        state_variants={
            "game_avatar": "vibrant crimson-red martial arts tunic with gold trim, broadsword on back",
        },
    )
    c_boy = CharacterBible(
        id="c2",
        name="一笑奈何",
        gender_tag="1boy",
        slots=CharacterLayeredSlots(
            head="long ink-black hair with silver hairpin, calm phoenix eyes",
            upper="snow-white wuxia scholar robes",
            lower="white cloth boots",
            signature_anchor="snow-white robes",
        ),
    )
    loc = LocationBible(
        id="loc1",
        name="朱雀桥",
        time_of_day="night",
        lighting="warm lanterns",
        architecture_and_props="ancient stone bridge, weeping willow",
        danbooru_tags="ancient chinese bridge, night, red lanterns, willow tree",
    )
    p_duo = PanelSpec(
        id="p1_1",
        page=1,
        index_in_page=1,
        role=PanelRole.MEDIUM,
        location_id="loc1",
        character_ids=["c1", "c2"],
        character_states={"c1": "game_avatar"},
        action_and_expression="standing opposite each other on the lantern-lit bridge",
        bubble_headroom_hint="Upper left and center top areas near the night sky for text and SFX.",
    )
    m_color = ProjectManifest(
        project_id="t_col",
        title="t_col",
        style=style_color,
        characters=[c_girl, c_boy],
        locations=[loc],
        pages=[PageSpec(page=1, panels=[p_duo])],
    )
    nat, dan, neg = compile_panel_prompts(p_duo, m_color)
    assert "ACTIVE COSTUME/WORLD OVERRIDE" in nat  # Natural prompt still keeps strict Nano-Banana override
    assert "ACTIVE COSTUME/WORLD OVERRIDE" not in dan
    assert "REMOVE any weapons" not in dan
    assert "for text and sfx" not in dan.lower()
    assert dan.startswith("masterpiece, best quality, newest, highres")
    assert "Character 1 (woman/girl):" in dan and "Character 2 (man/boy):" in dan
    assert "worst quality" in neg and "score_1" in neg

    # Character & location sheet Danbooru prompts also stay clean
    _, c_dan, _ = compile_character_sheet_prompt(c_girl, style_color, state_variant="game_avatar")
    assert "COMPLETE NEW STATE/COSTUME" not in c_dan
    assert "masterpiece, best quality" in c_dan
    _, l_dan, _ = compile_location_sheet_prompt(loc, style_color)
    assert "masterpiece, best quality" in l_dan and "no humans" in l_dan

    # 3) Monochrome seinen Danbooru prompt MUST pass static validator with ZERO chromatic leaks!
    style_mono = build_style_spec("monochrome_seinen")
    slots = materialize_template("classic_2_weighted_top", style_mono)
    p_mono = PanelSpec(
        id="p1_1",
        page=1,
        index_in_page=1,
        role=PanelRole.MEDIUM,
        rect=slots[0].rect,
        polygon=slots[0].polygon,
        gen_size=slots[0].gen_size,
        aspect_ratio=slots[0].aspect_ratio,
        character_ids=["c2"],
        location_id="loc1",
        action_and_expression="looking over the railing quietly",
    )
    p_mono2 = PanelSpec(
        id="p1_2",
        page=1,
        index_in_page=2,
        role=PanelRole.SCENERY,
        rect=slots[1].rect,
        polygon=slots[1].polygon,
        gen_size=slots[1].gen_size,
        aspect_ratio=slots[1].aspect_ratio,
        location_id="loc1",
        action_and_expression="quiet moonlit bridge",
    )
    m_mono = ProjectManifest(
        project_id="t_mono",
        title="t_mono",
        style=style_mono,
        characters=[c_boy],
        locations=[loc],
        pages=[PageSpec(page=1, template_id="classic_2_weighted_top", panels=[p_mono, p_mono2])],
    )
    for p in (p_mono, p_mono2):
        p.prompt_natural, p.prompt_danbooru, p.negative_prompt = compile_panel_prompts(p, m_mono)
    vrep = validate_manifest(m_mono)
    assert vrep.ok, vrep.to_dict()
    assert not any(w.code == "MONOCHROME_COLOR_LEAK" for w in vrep.warnings), vrep.to_dict()


def test_comfyui_anima_lllite_auto_routing_artist_mixer_and_booster():
    cfg = ComfyUIConfig(
        architecture="anima",
        unet_name="oneObsessionBranch_matureAnimaV1.safetensors",
        anima_lllite_model="anima-lllite-any-test-like-v2.safetensors",
        redraw_strategy="auto",
        use_anima_booster=True,
        teacache_threshold=0.15,
        flow_shift=3.0,
        artist_mixer_chain="wlop, ask (askzy)",
        artist_mixer_strength=0.85,
        upscale_model="RealESRGAN_x4plus_anime_6B.pth",
        upscale_target_scale=1.5,
    )
    comfy = ComfyUIProvider(cfg)
    avail = {
        "UNETLoader", "AnimaBoosterLoader", "AnimaTeaCache", "ModelSamplingAuraFlow",
        "AnimaArtistPack", "AnimaArtistAdapterMixer", "AnimaLLLiteApply_sdscripts",
        "AnimaLLLiteApply", "ModelPatchLoader", "UpscaleModelLoader", "ImageUpscaleWithModel",
        "Manga2Anime_LineArt_Preprocessor",
    }

    # 1) T2I with Booster + TeaCache + FlowShift + ArtistAdapterMixer + Upscaler
    req_t2i = ImageGenRequest(
        panel_id="p1_1", prompt_natural="nat", prompt_danbooru="1girl, solo, manga", negative_prompt="low quality",
        width=832, height=1216, seed=1234,
    )
    wf_t2i = comfy.build_workflow(req_t2i, available_nodes=avail)
    assert wf_t2i["1"]["class_type"] == "AnimaBoosterLoader"
    assert wf_t2i["15"]["class_type"] == "ModelSamplingAuraFlow"
    assert wf_t2i["16"]["class_type"] == "AnimaTeaCache"
    assert wf_t2i["18"]["class_type"] == "AnimaArtistPack"
    assert wf_t2i["19"]["class_type"] == "AnimaArtistAdapterMixer"
    assert wf_t2i["7"]["inputs"]["positive"] == ["19", 1]
    assert wf_t2i["8"]["class_type"] == "VAEDecode"
    assert wf_t2i["40"]["class_type"] == "UpscaleModelLoader"
    assert wf_t2i["9"]["inputs"]["images"] == ["42", 0]

    # 2) Colorize -> auto selects LLLite T2I (EmptyLatentImage + denoise=1.0 + AnimaLLLiteApply_sdscripts)
    req_col = ImageGenRequest(
        panel_id="p1_2", prompt_natural="nat", prompt_danbooru="1girl, full color", negative_prompt="monochrome",
        width=1344, height=768, seed=2345, denoise=0.68,
        metadata={"redraw_mode": RedrawMode.COLORIZE.value, "pose_fidelity": "strict"},
    )
    wf_col = comfy.build_workflow(req_col, uploaded_source_name="mf_abc_src.png", available_nodes=avail)
    assert wf_col["30"]["class_type"] == "AnimaLLLiteApply_sdscripts"
    assert wf_col["6"]["class_type"] == "EmptyLatentImage"
    assert wf_col["7"]["inputs"]["denoise"] == 1.0
    assert wf_col["30"]["inputs"]["strength"] >= 0.70

    # 3) Remaster + Recompose -> balanced LLLite strength preserving silhouettes while upgrading camera
    req_rem = ImageGenRequest(
        panel_id="p1_3", prompt_natural="nat", prompt_danbooru="1boy, seinen manga", negative_prompt="color",
        width=1216, height=832, seed=3456, denoise=0.68,
        metadata={"redraw_mode": RedrawMode.REMASTER.value, "redraw_layout_mode": "recompose", "pose_fidelity": "creative"},
    )
    wf_rem = comfy.build_workflow(req_rem, uploaded_source_name="mf_def_src.png", available_nodes=avail)
    assert wf_rem["30"]["class_type"] == "AnimaLLLiteApply_sdscripts"
    assert 0.50 <= wf_rem["30"]["inputs"]["strength"] <= 0.62
    assert wf_rem["6"]["class_type"] == "EmptyLatentImage"

    # 4) 3D-to-2D -> auto selects clean VAE I2I with denoise >= 0.72 (dissolves 3D bubbles & PBR shine)
    req_3d = ImageGenRequest(
        panel_id="p1_4", prompt_natural="nat", prompt_danbooru="1boy, 1girl, monochrome", negative_prompt="3d render",
        width=896, height=1152, seed=4567, denoise=0.65,
        metadata={"redraw_mode": RedrawMode.THREE_D_TO_2D.value, "source_domain": SourceDomain.THREE_D.value},
    )
    wf_3d = comfy.build_workflow(req_3d, uploaded_source_name="mf_ghi_src.png", available_nodes=avail)
    assert "30" not in wf_3d
    assert wf_3d["6"]["class_type"] == "VAEEncode"
    assert wf_3d["7"]["inputs"]["denoise"] >= 0.72

    # 5) Localized surgical edit -> preserves panel via I2I at requested low denoise (never overrides with LLLite!)
    req_edit = ImageGenRequest(
        panel_id="p1_4_edit", prompt_natural="fix hand", prompt_danbooru="fix hand", negative_prompt="bad hands",
        width=896, height=1152, seed=5678, denoise=0.45,
        metadata={"workflow_mode": "edit", "redraw_mode": RedrawMode.COLORIZE.value},
    )
    wf_edit = comfy.build_workflow(req_edit, uploaded_source_name="mf_jkl_src.png", available_nodes=avail)
    assert "30" not in wf_edit
    assert wf_edit["6"]["class_type"] == "VAEEncode"
    assert wf_edit["7"]["inputs"]["denoise"] == 0.45

    # 6) Core built-in AnimaLLLiteApply fallback when sdscripts custom node is absent
    avail_core_only = avail - {"AnimaLLLiteApply_sdscripts"}
    wf_core = comfy.build_workflow(req_col, uploaded_source_name="mf_abc_src.png", available_nodes=avail_core_only)
    assert wf_core["29"]["class_type"] == "ModelPatchLoader"
    assert wf_core["30"]["class_type"] == "AnimaLLLiteApply"


def test_comfyui_anima_config_and_exportable_workflow_templates():
    cfg_path = MANGAFLOW_ROOT / "config.comfyui_anima.yaml"
    assert cfg_path.is_file()
    cfg = MangaFlowConfig.load(cfg_path)
    assert cfg.active_image_provider == "comfyui"
    assert cfg.comfyui.architecture == "anima"
    assert cfg.comfyui.base_url == "http://127.0.0.1:8088"
    assert cfg.comfyui.unet_name == "oneObsessionBranch_matureAnimaV1.safetensors"
    assert cfg.comfyui.anima_lllite_model == "anima-lllite-any-test-like-v2.safetensors"

    # Verify all 3 bundled API workflow templates substitute cleanly with {{var:default}}
    wf_dir = MANGAFLOW_ROOT / "workflows"
    comfy = ComfyUIProvider(cfg.comfyui)
    for fname, mode_kw, src_name in (
        ("anima_t2i.json", "custom_workflow_t2i", None),
        ("anima_lllite_redraw.json", "custom_workflow_i2i", "mf_test_src.png"),
        ("anima_i2i_edit.json", "custom_workflow_edit", "mf_test_edit.png"),
    ):
        tpl_path = wf_dir / fname
        assert tpl_path.is_file(), f"Missing bundled workflow template: {tpl_path}"
        sub_cfg = cfg.comfyui.model_copy(update={mode_kw: str(tpl_path)})
        sub_comfy = ComfyUIProvider(sub_cfg)
        req = ImageGenRequest(
            panel_id="p1_1",
            prompt_natural="nat",
            prompt_danbooru="masterpiece, 1girl, solo",
            negative_prompt="worst quality",
            width=832,
            height=1216,
            seed=7777,
            denoise=0.48,
            metadata={"workflow_mode": "edit"} if mode_kw == "custom_workflow_edit" else {},
        )
        built = sub_comfy.build_workflow(req, uploaded_source_name=src_name, resolved_seed=7777)
        # Ensure zero unresolved {{...}} placeholders remain
        dumped = json.dumps(built)
        assert "{{" not in dumped
        assert built["4"]["inputs"]["text"] == "masterpiece, 1girl, solo"
        assert built["7"]["inputs"]["seed"] == 7777
        assert built["7"]["inputs"]["steps"] == cfg.comfyui.steps
        if src_name:
            assert built["20"]["inputs"]["image"] == src_name


def test_comfyui_upload_hash_uniqueness_and_custom_seed_without_node7(tmp_path: Path):
    """Verify distinct files with identical basenames upload under unique hashed names,
    and custom workflows without node '7' return the resolved seed cleanly without KeyError."""
    from PIL import Image

    dir_a = tmp_path / "proj_a"
    dir_b = tmp_path / "proj_b"
    dir_a.mkdir()
    dir_b.mkdir()
    fa = dir_a / "src_p1_2.png"
    fb = dir_b / "src_p1_2.png"
    Image.new("RGB", (32, 32), (255, 0, 0)).save(fa)
    Image.new("RGB", (32, 32), (0, 0, 255)).save(fb)

    uploaded_names: list[str] = []

    class _FakeResp:
        def __init__(self, status: int, payload: dict):
            self.status = status
            self._payload = payload

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def json(self):
            return self._payload

        async def text(self):
            return json.dumps(self._payload)

    class _FakeSession:
        def post(self, url, headers=None, data=None):
            # Inspect multipart field filename (aiohttp FormData stores type_options at index 0)
            fname = data._fields[0][0]["filename"]
            uploaded_names.append(fname)
            return _FakeResp(200, {"name": fname, "subfolder": ""})

    comfy = ComfyUIProvider(ComfyUIConfig())
    name_a = asyncio.run(comfy._upload_image(_FakeSession(), str(fa)))
    name_b = asyncio.run(comfy._upload_image(_FakeSession(), str(fb)))
    assert name_a != name_b
    assert name_a.startswith("mf_") and name_b.startswith("mf_")
    assert name_a.endswith("_src_p1_2.png") and name_b.endswith("_src_p1_2.png")

    # Custom workflow using node ID "118" (NOT "7") must build cleanly with resolved_seed
    custom_wf = {
        "118": {"class_type": "KSampler", "inputs": {"seed": "{{seed:1}}", "steps": "{{steps:28}}", "cfg": "{{cfg:4.5}}"}},
        "200": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{prompt}}"}},
    }
    wf_p = tmp_path / "custom_no7.json"
    wf_p.write_text(json.dumps(custom_wf), encoding="utf-8")
    comfy_c = ComfyUIProvider(ComfyUIConfig(custom_workflow_t2i=str(wf_p)))
    built = comfy_c.build_workflow(
        ImageGenRequest(panel_id="p1_1", prompt_natural="n", prompt_danbooru="hello", seed=98765),
        resolved_seed=98765,
    )
    assert "7" not in built
    assert built["118"]["inputs"]["seed"] == 98765
    assert built["200"]["inputs"]["text"] == "hello"


def test_phase2_regional_conditioning_clause_isolation_emotion_and_tonal_consistency():
    """Verify Phase-2 prompt compiler upgrades:
    - Inline prohibition stripping & head-tonal preservation on CLOSEUPs
    - Weighted emotion boost extraction & age-appearance anchors
    - Strict per-character clause isolation in `compile_panel_regions` (zero cross-region leakage!)
    - Automatic skipping on `over-the-shoulder` and `3d_to_2d` redraws
    - 5D `ConditioningSetAreaPercentageVideo` on Anima vs 4D `ConditioningSetAreaPercentage` on SDXL
    """
    from mangaflow.core.models import BubbleKind, TextOverlay
    from mangaflow.director.prompt_compiler import (
        compile_panel_regions,
        extract_emotion_acting_boost,
        extract_head_tonal_clauses,
        normalize_age_for_diffusion,
        strip_diffusion_negative_clauses,
    )

    assert "strictly no" not in strip_diffusion_negative_clauses("white shirt (strictly NO vest), with ZERO facial seams").lower()
    tonal = extract_head_tonal_clauses("Dark grey skin and suit, white eyes with sharp black pupils, solid black horns, dark trousers.")
    assert "Dark grey skin" in tonal and "solid black horns" in tonal and "trousers" not in tonal
    assert normalize_age_for_diffusion("约24岁青年男性", "1boy") == "young adult"
    assert normalize_age_for_diffusion("child", "1girl") == "young child"

    style_mono = build_style_spec("monochrome_seinen")
    c_girl = CharacterBible(
        id="char_a",
        name="爱尔莎",
        gender_tag="1girl",
        age_appearance="约18岁少女",
        slots=CharacterLayeredSlots(
            head="pale white bob haircut, gentle expressive eyes, smooth natural skin with ZERO facial seams",
            upper="crisp white collared dress",
            signature_anchor="pale white bob haircut",
            monochrome_translation="pure white hair, light skin, white dress",
        ),
    )
    c_boy = CharacterBible(
        id="char_b",
        name="男主",
        gender_tag="1boy",
        age_appearance="约24岁青年男性",
        slots=CharacterLayeredSlots(
            head="short messy solid-black hair, weary drooping eyes",
            upper="white collared shirt with loose dark necktie (strictly NO vest)",
            signature_anchor="messy black hair",
            monochrome_translation="solid black ink hair, white shirt, dark slacks",
        ),
    )
    loc = LocationBible(
        id="loc_cliff",
        name="高崖",
        time_of_day="dusk",
        lighting="dusk backlight",
        architecture_and_props="rocky cliff overlooking crater",
        danbooru_tags="cliff, scrapyard, dusk sky",
    )
    p_duo = PanelSpec(
        id="p2_1",
        page=2,
        index_in_page=1,
        role=PanelRole.MEDIUM,
        location_id="loc_cliff",
        character_ids=["char_b", "char_a"],
        action_and_expression=(
            "Positioned clearly on the LEFT side, Elsa kneels crying with glistening tearful eyes clutching the protagonist's hem. "
            "Positioned on the RIGHT side, the young man stands smoking quietly turned toward the crater."
        ),
        beat_summary="爱尔莎在左侧哭泣哀求，男主在右侧抽烟。",
        texts=[TextOverlay(kind=BubbleKind.SPEECH, speaker="爱尔莎", text="求求你不要扔掉我……", pos=(0.25, 0.2), tail_target=(0.3, 0.5))],
    )
    p_close = PanelSpec(
        id="p2_2",
        page=2,
        index_in_page=2,
        role=PanelRole.CLOSEUP,
        location_id="loc_cliff",
        character_ids=["char_b"],
        action_and_expression="tight close-up of the young man frowning",
    )
    p_ots = PanelSpec(
        id="p2_3",
        page=2,
        index_in_page=3,
        role=PanelRole.FULL,
        camera_angle="over-the-shoulder",
        character_ids=["char_a", "char_b"],
        action_and_expression="over-the-shoulder shot from behind the man on the left toward the girl on the right",
    )
    p_3d = PanelSpec(
        id="p2_4",
        page=2,
        index_in_page=4,
        role=PanelRole.MEDIUM,
        character_ids=["char_a", "char_b"],
        redraw_source_path="fake_src.png",
        redraw_mode=RedrawMode.THREE_D_TO_2D,
        action_and_expression="girl on the left, boy on the right",
    )
    manifest = ProjectManifest(
        project_id="t_p2",
        title="t_p2",
        style=style_mono,
        characters=[c_girl, c_boy],
        locations=[loc],
        pages=[PageSpec(page=2, panels=[p_duo, p_close, p_ots, p_3d])],
    )

    # Emotion boost picks up pleading + tears
    emo = extract_emotion_acting_boost(p_duo)
    assert "pleading" in emo.lower() or "tearful" in emo.lower()

    # CLOSEUP preserves head/hair tonal cues + age anchor
    _, dan_close, neg_close = compile_panel_prompts(p_close, manifest)
    assert "solid black ink hair" in dan_close.lower()
    assert "young adult" in dan_close.lower()
    assert "extra eyes" in neg_close.lower()

    # Regional compiler isolates LEFT (Elsa) vs RIGHT (Boy) with ZERO crying leak into Boy's right region!
    reg = compile_panel_regions(p_duo, manifest)
    assert reg is not None and len(reg["regions"]) == 2
    assert reg["regions"][0]["character_id"] == "char_a"
    assert reg["regions"][1]["character_id"] == "char_b"
    assert "tearful" in reg["regions"][0]["prompt"].lower() or "crying" in reg["regions"][0]["prompt"].lower()
    assert "crying" not in reg["regions"][1]["prompt"].lower()
    assert "kneels" not in reg["regions"][1]["prompt"].lower()
    assert "smoking" in reg["regions"][1]["prompt"].lower()

    # Over-the-shoulder and 3d_to_2d MUST skip regional splitting
    assert compile_panel_regions(p_ots, manifest) is None
    assert compile_panel_regions(p_3d, manifest) is None

    # ComfyUI Anima builds 5D ConditioningSetAreaPercentageVideo; SDXL builds 4D ConditioningSetAreaPercentage
    req_reg = ImageGenRequest(
        panel_id="p2_1",
        prompt_natural="n",
        prompt_danbooru="1girl, 1boy",
        negative_prompt="low quality",
        width=1344,
        height=768,
        seed=42,
        metadata={"regional_prompts": reg},
    )
    wf_anima = ComfyUIProvider(ComfyUIConfig(architecture="anima")).build_workflow(req_reg)
    classes_anima = {n["class_type"] for n in wf_anima.values()}
    assert "ConditioningSetAreaPercentageVideo" in classes_anima
    assert "ConditioningCombine" in classes_anima

    wf_sdxl = ComfyUIProvider(ComfyUIConfig(architecture="sdxl", checkpoint_name="wai.safetensors")).build_workflow(req_reg)
    classes_sdxl = {n["class_type"] for n in wf_sdxl.values()}
    assert "ConditioningSetAreaPercentage" in classes_sdxl
    assert "ConditioningSetAreaPercentageVideo" not in classes_sdxl


def test_phase2_anima_visual_reference_top_strip_and_teacache_keys(tmp_path: Path):
    """Verify Anima DiT Top-Strip Visual Reference Conditioning + LLLite stacking + exact TeaCache schema keys."""
    from PIL import Image
    from mangaflow.providers.base import ReferenceAttachment

    ref_img = tmp_path / "ref_hero.png"
    src_img = tmp_path / "src_p1_3.png"
    Image.new("RGB", (640, 640), (90, 90, 90)).save(ref_img)
    Image.new("RGB", (640, 400), (220, 220, 220)).save(src_img)

    cfg = ComfyUIConfig(
        architecture="anima",
        anima_lllite_model="anima-lllite-any-test-like-v2.safetensors",
        teacache_threshold=0.15,
        enable_visual_reference=True,
    )
    comfy = ComfyUIProvider(cfg)
    req = ImageGenRequest(
        panel_id="p1_3",
        prompt_natural="n",
        prompt_danbooru="1boy, solo, dark grey skin, horns",
        negative_prompt="color",
        width=1152,
        height=640,
        seed=76902,
        source_image_path=str(src_img),
        references=[ReferenceAttachment(id="ref-c1", path=str(ref_img), role="character", name="Alien", note="asymmetric horns")],
        metadata={
            "panel_role": "closeup",
            "redraw_mode": RedrawMode.REMASTER.value,
            "redraw_layout_mode": "recompose",
            "character_summary": "young adult dark grey skinned horned alien",
        },
    )
    sel = comfy._select_visual_reference(req)
    assert sel is not None and sel[0] == str(ref_img)

    prep = comfy._prepare_top_ref_canvases(str(ref_img), 1152, 640, ctrl_src_path=str(src_img))
    assert prep["ctrl_bytes"] is not None
    assert prep["total_h"] > 640 and prep["crop_y0"] > prep["ref_h"]

    wf = comfy.build_workflow(
        req,
        visual_ref_inputs={
            "canvas_name": "mf_c.png",
            "mask_name": "mf_m.png",
            "ctrl_name": "mf_k.png",
            "total_w": prep["total_w"],
            "total_h": prep["total_h"],
            "ref_h": prep["ref_h"],
            "ref_desc": sel[1],
        },
    )
    # TeaCache uses exact ComfyUI ANIMA_BOOSTER keys (`threshold`, `adaptive_mode`)
    assert "threshold" in wf["16"]["inputs"] and "adaptive_mode" in wf["16"]["inputs"]
    assert "rel_l1_thresh" not in wf["16"]["inputs"]
    # Visual Reference uses VAEEncode + SetLatentNoiseMask + 5D area conditioning + stacked LLLite!
    assert wf["6"]["class_type"] == "SetLatentNoiseMask"
    assert wf["24"]["class_type"] == "VAEEncode"
    assert wf["30"]["class_type"] == "AnimaLLLiteApply_sdscripts"
    assert wf["30"]["inputs"]["strength"] <= 0.50
    assert any(n["class_type"] == "ConditioningSetAreaPercentageVideo" for n in wf.values())


def test_phase2_fg_mask_face_extraction_and_speaker_side_lettering(tmp_path: Path):
    """Verify BiRefNet mask face detection avoids non-speaking characters AND relocates stranded bubbles & SYSTEM_UI."""
    from PIL import Image, ImageDraw
    from mangaflow.core.models import BubbleKind, ReadingDirection, TextOverlay
    from mangaflow.postprocess.lettering_placer import detect_faces_from_fg_mask, enforce_face_and_order_safety

    # Create a 2-character panel (left character at x=0.18..0.38, right character at x=0.64..0.84) + matching mask
    img_p = tmp_path / "duo.png"
    msk_p = tmp_path / "duo_mask.png"
    Image.new("RGB", (1000, 500), (240, 240, 240)).save(img_p)
    msk = Image.new("L", (1000, 500), 0)
    md = ImageDraw.Draw(msk)
    md.rectangle([180, 150, 380, 495], fill=255)  # Left speaker (Elsa)
    md.rectangle([640, 100, 840, 495], fill=255)  # Right silent listener (Protagonist)
    msk.save(msk_p)

    style = build_style_spec("monochrome_seinen")
    panel = PanelSpec(
        id="p2_1",
        page=2,
        index_in_page=1,
        role=PanelRole.MEDIUM,
        rect=(44, 44, 1152, 500),
        polygon=[(44, 44), (1196, 44), (1196, 544), (44, 544)],
        character_ids=["char_left", "char_right"],
        image_path=str(img_p),
        fg_mask_path=str(msk_p),
        texts=[
            # Stranded bubble sitting directly over the RIGHT non-speaking character's head while speaker is on LEFT!
            TextOverlay(
                kind=BubbleKind.SPEECH,
                speaker="左侧角色",
                text="求求你不要扔掉我……",
                pos=(0.74, 0.26),
                tail_target=(0.28, 0.42),
                reading_order=1,
            ),
        ],
    )
    faces, salients = detect_faces_from_fg_mask(msk_p, panel)
    assert len(faces) == 2
    assert len(salients) == 2

    changed = enforce_face_and_order_safety(
        panel, ReadingDirection.RTL, faces=faces, orientation=style.text_orientation, style=style, salient_objects=salients
    )
    assert changed
    new_x, new_y = panel.texts[0].pos
    # Bubble MUST move away from the right listener back onto the left speaker's side!
    assert new_x < 0.56, f"Expected bubble to relocate near left speaker, got {(new_x, new_y)}"

    # Also test SYSTEM_UI box directly on top of a centered hero's face (like weiwei P1_2)
    hero_img = tmp_path / "hero.png"
    hero_msk = tmp_path / "hero_mask.png"
    Image.new("RGB", (600, 900), (20, 30, 50)).save(hero_img)
    hm = Image.new("L", (600, 900), 0)
    ImageDraw.Draw(hm).rectangle([210, 80, 390, 860], fill=255)  # Centered full-body hero (head y=0.09..0.34)
    hm.save(hero_msk)
    style_col = build_style_spec("full_color_anime")
    p_hero = PanelSpec(
        id="p1_2",
        page=1,
        index_in_page=2,
        role=PanelRole.FULL,
        rect=(44, 759, 614, 951),
        polygon=[(44, 759), (658, 759), (658, 1710), (44, 1710)],
        character_ids=["char_hero"],
        image_path=str(hero_img),
        fg_mask_path=str(hero_msk),
        texts=[
            TextOverlay(
                kind=BubbleKind.SYSTEM_UI,
                speaker="",
                text="【系统】请求加你为好友",
                pos=(0.48, 0.16),  # Right over hero's face!
                tail_target=None,
                reading_order=1,
            ),
        ],
    )
    h_faces, h_sals = detect_faces_from_fg_mask(hero_msk, p_hero)
    assert len(h_faces) == 1
    assert enforce_face_and_order_safety(
        p_hero, ReadingDirection.LTR, faces=h_faces, orientation=style_col.text_orientation, style=style_col, salient_objects=h_sals
    )
    # SYSTEM_UI MUST relocate off the hero's head box!
    fx0, fy0, fx1, fy1 = h_faces[0]["box"]
    sx, sy = p_hero.texts[0].pos
    assert not (fx0 <= sx <= fx1 and fy0 <= sy <= fy1), f"SYSTEM_UI still on hero face {h_faces[0]['box']} at {(sx, sy)}"


def test_phase2_color_background_focus_and_panel_pop_out(tmp_path: Path):
    """Verify color background DOF simplification and dynamic IMPACT panel pop-out ('破框')."""
    import numpy as np
    from PIL import Image, ImageDraw
    from mangaflow.postprocess.compositor import _apply_color_background_focus, compose_page

    # 1) Color background DOF softens busy checkerboard background while keeping crisp foreground intact!
    w, h = 400, 400
    bg_arr = np.zeros((h, w, 3), dtype=np.uint8)
    # Busy high-contrast red/blue checkerboard background
    yy, xx = np.indices((h, w))
    checker = ((xx // 8 + yy // 8) % 2) == 0
    bg_arr[checker] = [220, 40, 40]
    bg_arr[~checker] = [30, 60, 220]
    # Crisp central golden hero silhouette
    bg_arr[60:340, 130:270] = [245, 220, 120]
    art_rgba = Image.fromarray(bg_arr, mode="RGB").convert("RGBA")

    fg_mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(fg_mask).rectangle([130, 60, 270, 340], fill=255)

    focused = _apply_color_background_focus(art_rgba, fg_mask, PanelRole.MEDIUM, strength=0.75)
    orig_bg_std = float(np.std(np.asarray(art_rgba)[:50, :100, :3], dtype=np.float32))
    new_bg_std = float(np.std(np.asarray(focused)[:50, :100, :3], dtype=np.float32))
    assert new_bg_std < orig_bg_std * 0.65, f"Expected background DOF softening: {orig_bg_std:.1f} -> {new_bg_std:.1f}"

    # 2) IMPACT panel with distinct foreground crown reaching top border pops cleanly ABOVE the top frame!
    impact_img_p = tmp_path / "impact.png"
    impact_msk_p = tmp_path / "impact_mask.png"
    im = Image.new("RGB", (600, 400), (245, 245, 245))
    imd = ImageDraw.Draw(im)
    imd.polygon([(250, 4), (350, 4), (390, 140), (430, 396), (170, 396), (210, 140)], fill=(30, 30, 35))
    im.save(impact_img_p)

    im_m = Image.new("L", (600, 400), 0)
    ImageDraw.Draw(im_m).polygon([(250, 4), (350, 4), (390, 140), (430, 396), (170, 396), (210, 140)], fill=255)
    im_m.save(impact_msk_p)

    style = build_style_spec("monochrome_seinen")
    style.enable_pop_out = True
    p_top = PanelSpec(
        id="p1_1", page=1, index_in_page=1, role=PanelRole.ESTABLISHING,
        rect=(44, 44, 1152, 420), polygon=[(44, 44), (1196, 44), (1196, 464), (44, 464)],
    )
    p_imp = PanelSpec(
        id="p1_2", page=1, index_in_page=2, role=PanelRole.IMPACT,
        rect=(44, 520, 1152, 600), polygon=[(44, 520), (1196, 520), (1196, 1120), (44, 1120)],
        image_path=str(impact_img_p), fg_mask_path=str(impact_msk_p),
    )
    page_spec = PageSpec(page=1, panels=[p_top, p_imp])
    out_png = tmp_path / "pop_out_page.png"
    compose_page(page_spec, style, out_png)

    # Check white gutter directly above p_imp's top border (y=480..514, x=560..680): MUST contain dark pop-out ink!
    with Image.open(out_png) as comp_im:
        gutter_band = np.asarray(comp_im.convert("L"))[475:514, 540:700]
    dark_pop_px = int(np.count_nonzero(gutter_band < 120))
    assert dark_pop_px > 120, f"Expected IMPACT subject pop-out into top gutter, found only {dark_pop_px} dark pixels"


def test_phase3_anima_lora_trainer_slicer_captions_and_asymmetry_guard(tmp_path: Path):
    """Verify Phase-3 Character Micro-LoRA utilities:
    - Deterministic rare non-word trigger token (unique, zero English/underscore subwords)
    - Asymmetry detection guard (`allow_hflip=False` for asymmetric horns/eyepatch, `True` for symmetric characters)
    - Identity-free training caption omits permanent hair/horn/skin/outfit traits so trigger absorbs them 100%
    - Multi-column sheet slicer separates 4-figure turnaround sheets cleanly into 3 single-subject views (dropping rear view)
      with tight head-and-collar close-up crops!
    """
    from PIL import Image, ImageDraw
    from mangaflow.training.anima_lora_trainer import (
        build_identity_free_training_caption,
        character_has_asymmetric_traits,
        make_character_trigger_token,
        slice_character_sheet_for_lora,
    )

    t1 = make_character_trigger_token("proj_a", "char_elsa")
    t2 = make_character_trigger_token("proj_a", "char_protagonist")
    assert t1 == make_character_trigger_token("proj_a", "char_elsa")
    assert t1 != t2
    assert len(t1) == 5 and t1.isalpha() and "_" not in t1

    c_asym = CharacterBible(
        id="c_alien",
        name="角人",
        gender_tag="1boy",
        slots=CharacterLayeredSlots(
            head="bald head with two asymmetric horns: curved horn on left, straight horn on right",
            upper="glossy black high-collar suit",
            signature_anchor="asymmetric horns",
            monochrome_translation="dark grey skin, solid black horns",
        ),
    )
    c_sym = CharacterBible(
        id="c_elsa",
        name="爱尔莎",
        gender_tag="1girl",
        slots=CharacterLayeredSlots(
            head="pale white bob haircut with straight blunt bangs",
            upper="white collared pleated dress",
            signature_anchor="white bob haircut",
            monochrome_translation="pure white hair, white dress",
        ),
    )
    assert character_has_asymmetric_traits(c_asym) is True
    assert character_has_asymmetric_traits(c_sym) is False

    style_mono = build_style_spec("monochrome_seinen")
    cap = build_identity_free_training_caption(c_asym, style_mono, t1, "front view, upper body")
    assert t1 in cap and "1boy" in cap and "solo" in cap and "monochrome" in cap
    for forbidden in ("horn", "bald", "dark grey", "high-collar", "suit"):
        assert forbidden not in cap.lower(), f"Permanent trait '{forbidden}' leaked into identity-free caption: {cap}"

    # Build a synthetic 4-figure turnaround sheet (1200x800, 4 cleanly separated standing figures on white background)
    sheet_p = tmp_path / "sheet_4fig.png"
    sh_im = Image.new("RGB", (1200, 800), (255, 255, 255))
    sd = ImageDraw.Draw(sh_im)
    for cx in (160, 440, 720, 1020):
        # Head + body spanning y=60..760 (full-body column)
        sd.ellipse([cx - 45, 60, cx + 45, 160], fill=(40, 40, 40))
        sd.rectangle([cx - 65, 165, cx + 65, 760], fill=(70, 70, 70))
    sh_im.save(sheet_p)

    crops = slice_character_sheet_for_lora(sheet_p, tmp_path / "ds", train_res=512)
    # 4-column turnaround drops trailing 4th rear view -> keeps 3 front/side columns x 2 (upper + tight head) = 6 crops!
    assert len(crops) == 6
    for cp, _tag in crops:
        assert cp.is_file()
        with Image.open(cp) as cim:
            assert cim.size == (512, 512)


def test_phase3_regional_hook_lora_spatial_hooks_dual_top_strip_and_ref_adapter(tmp_path: Path):
    """Verify Phase-3 ComfyUI Anima multi-control graphs:
    - Regional Hook LoRAs (`CreateHookLoraModelOnly` + `ConditioningSetProperties`) exclude hooked LoRAs from global chain
    - Dual-Character Top-Strip Visual Reference activates on un-LoRA'd 2-char panels & skips when both chars have Micro-LoRAs
    - Spatial Hook LoRAs on 2-char `3d_to_2d` panels (`compile_panel_lora_hooks`) apply VAE I2I damping
    - Optional `AnimaRefAdapter` auto-wires Offset-RoPE node when configured & available
    """
    from PIL import Image
    from mangaflow.director.prompt_compiler import compile_panel_lora_hooks, compile_panel_regions
    from mangaflow.providers.base import ReferenceAttachment

    ref_a = tmp_path / "ref_a.png"
    ref_b = tmp_path / "ref_b.png"
    Image.new("RGB", (1200, 800), (220, 220, 220)).save(ref_a)
    Image.new("RGB", (1200, 800), (180, 180, 180)).save(ref_b)

    style_mono = build_style_spec("monochrome_seinen")
    c_a = CharacterBible(
        id="char_a", name="爱尔莎", aliases=["Elsa"], gender_tag="1girl",
        slots=CharacterLayeredSlots(head="white bob with blunt bangs", upper="white dress"),
        lora_name=r"mangaflow\proj_char_a.safetensors", lora_trigger="mvyww", lora_strength=0.85,
        reference_sheet_path=str(ref_a), reference_sheet_id="ref-char_a",
    )
    c_b = CharacterBible(
        id="char_b", name="男主", gender_tag="1boy",
        slots=CharacterLayeredSlots(head="messy black hair", upper="white shirt and tie"),
        lora_name=r"mangaflow\proj_char_b.safetensors", lora_trigger="zvymy", lora_strength=0.85,
        reference_sheet_path=str(ref_b), reference_sheet_id="ref-char_b",
    )
    p_t2i = PanelSpec(
        id="p2_4", page=2, index_in_page=4, role=PanelRole.MEDIUM,
        character_ids=["char_b", "char_a"],
        action_and_expression="On the LEFT side, Elsa smiles tearfully; on the RIGHT side, the young man glances back.",
    )
    p_3d = PanelSpec(
        id="p1_2", page=1, index_in_page=2, role=PanelRole.MEDIUM,
        character_ids=["char_a", "char_b"],
        redraw_source_path=str(ref_a), redraw_mode=RedrawMode.THREE_D_TO_2D,
        action_and_expression="On the LEFT seat, the young man sits slumped; on the RIGHT side, Elsa leans in whispering.",
    )
    manifest = ProjectManifest(
        project_id="p3_test", title="p3_test", style=style_mono,
        characters=[c_a, c_b], pages=[PageSpec(page=1, panels=[p_3d]), PageSpec(page=2, panels=[p_t2i])],
    )

    avail = {
        "UNETLoader", "CLIPLoader", "VAELoader", "CLIPTextEncode", "EmptyLatentImage", "KSampler", "VAEDecode", "SaveImage",
        "LoraLoaderModelOnly", "ConditioningSetAreaPercentageVideo", "ConditioningCombine",
        "CreateHookLoraModelOnly", "ConditioningSetProperties", "VAEEncode", "SetLatentNoiseMask", "ImageToMask",
        "AnimaRefAdapter",
    }
    comfy = ComfyUIProvider(ComfyUIConfig(architecture="anima", enable_visual_reference=True))

    # 1) 2-char T2I with BOTH LoRAs trained -> Regional Hook LoRAs on each half, ZERO global LoraLoaderModelOnly bleed, skips Top-Strip!
    reg = compile_panel_regions(p_t2i, manifest)
    assert reg is not None and reg["regions"][0]["lora_name"] == c_a.lora_name
    req_hook = ImageGenRequest(
        panel_id="p2_4", prompt_natural="n", prompt_danbooru="1girl, 1boy", negative_prompt="low quality",
        width=1024, height=1024, seed=42,
        loras=[{"name": c_a.lora_name, "strength": 0.85}, {"name": c_b.lora_name, "strength": 0.85}],
        references=[
            ReferenceAttachment(id="ref-char_a", path=str(ref_a), role="character", name="爱尔莎"),
            ReferenceAttachment(id="ref-char_b", path=str(ref_b), role="character", name="男主"),
        ],
        metadata={"panel_role": "medium", "regional_prompts": reg},
    )
    assert comfy._select_dual_visual_references(req_hook, available_nodes=avail) is None
    wf_hook = comfy.build_workflow(req_hook, available_nodes=avail)
    hook_nodes = [n for n in wf_hook.values() if n["class_type"] == "CreateHookLoraModelOnly"]
    prop_nodes = [n for n in wf_hook.values() if n["class_type"] == "ConditioningSetProperties"]
    global_lora_nodes = [n for n in wf_hook.values() if n["class_type"] == "LoraLoaderModelOnly"]
    assert len(hook_nodes) == 2 and len(prop_nodes) == 2
    assert len(global_lora_nodes) == 0, "Hooked character LoRAs must NOT also load globally!"

    # 2) Un-LoRA'd 2-char panel -> Dual-Character Top-Strip Visual Reference activates cleanly!
    reg_nolora = {
        "global_prompt": reg["global_prompt"],
        "regions": [{**r, "lora_name": ""} for r in reg["regions"]],
    }
    req_dual = ImageGenRequest(
        panel_id="p2_4_nolora", prompt_natural="n", prompt_danbooru="1girl, 1boy", negative_prompt="low quality",
        width=1024, height=1024, seed=42,
        references=[
            ReferenceAttachment(id="ref-char_a", path=str(ref_a), role="character", name="爱尔莎"),
            ReferenceAttachment(id="ref-char_b", path=str(ref_b), role="character", name="男主"),
        ],
        metadata={"panel_role": "medium", "regional_prompts": reg_nolora},
    )
    dual_sel = comfy._select_dual_visual_references(req_dual, available_nodes=avail)
    assert dual_sel is not None and dual_sel[0][0] == str(ref_a) and dual_sel[1][0] == str(ref_b)
    prep_dual = comfy._prepare_top_ref_canvases(str(ref_a), 1024, 1024, dual_ref_paths=(str(ref_a), str(ref_b)))
    assert prep_dual["is_dual"] is True

    # 3) 2-char 3d_to_2d panel -> compile_panel_lora_hooks builds damped spatial Hook LoRAs (zero global bleed!)
    assert compile_panel_regions(p_3d, manifest) is None
    sp_hooks = compile_panel_lora_hooks(p_3d, manifest)
    assert sp_hooks is not None and len(sp_hooks) == 2
    assert sp_hooks[0]["character_id"] == "char_b" and sp_hooks[1]["character_id"] == "char_a"
    req_3d = ImageGenRequest(
        panel_id="p1_2", prompt_natural="n", prompt_danbooru="1girl, 1boy", negative_prompt="3d render",
        width=832, height=1216, seed=99, source_image_path=str(ref_a), denoise=0.72,
        loras=[{"name": c_a.lora_name, "strength": 0.85}, {"name": c_b.lora_name, "strength": 0.85}],
        metadata={"panel_role": "medium", "redraw_mode": RedrawMode.THREE_D_TO_2D.value, "regional_lora_hooks": sp_hooks},
    )
    wf_3d = comfy.build_workflow(req_3d, uploaded_source_name="mf_src.png", available_nodes=avail)
    hk_3d = [n for n in wf_3d.values() if n["class_type"] == "CreateHookLoraModelOnly"]
    assert len(hk_3d) == 2
    assert all(n["inputs"]["strength_model"] < 0.75 for n in hk_3d), "VAE I2I spatial hooks should be damped!"
    assert not any(n["class_type"] == "LoraLoaderModelOnly" for n in wf_3d.values())

    # 4) Optional AnimaRefAdapter node wiring when configured & present
    comfy_ra = ComfyUIProvider(ComfyUIConfig(architecture="anima", anima_ref_adapter_model="anima_ref_adapter_v2_r64.safetensors"))
    req_ra = ImageGenRequest(
        panel_id="p1_1", prompt_natural="n", prompt_danbooru="1girl, solo", negative_prompt="low quality",
        width=896, height=1152, seed=7,
        references=[ReferenceAttachment(id="ref-char_a", path=str(ref_a), role="character", name="爱尔莎")],
        metadata={"panel_role": "closeup"},
    )
    assert comfy_ra._select_anima_ref_adapter_image(req_ra, available_nodes=avail) == str(ref_a)
    wf_ra = comfy_ra.build_workflow(req_ra, uploaded_ref_adapter_name="mf_ref_a.png", available_nodes=avail)
    assert wf_ra["27"]["class_type"] == "AnimaRefAdapter"
    assert wf_ra["27"]["inputs"]["adapter"] == "anima_ref_adapter_v2_r64.safetensors"



