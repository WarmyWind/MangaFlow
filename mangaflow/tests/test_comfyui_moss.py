"""Unit & contract tests for ComfyUI MOSS-Image (OpenMOSS 5B DiT) second engine adaptation.

Covers:
1. `config.comfyui_moss.yaml` loading, `ComfyUIConfig.architecture == "moss_image"`, defaults
   (`steps=50, cfg=3.0, sampler_name="euler", flow_shift=5.0, moss_skip_neg_layer=22, clip_type="moss_image"`),
   and all 3 bundled exportable workflow templates (`moss_t2i.json`, `moss_charref.json`, `moss_control_redraw.json`).
2. Native MOSS-Image JSON/BBox layout compiler (`compile_moss_json_layout`, `compile_moss_whole_page_json_layout`,
   `compile_moss_panel_prompt`, `build_moss_reference_prefix`) using official `yxyx` + `abs_centralized` coordinates.
3. `ComfyUIProvider` MOSS-Image workflow graphs:
   - Core T2I (`UNETLoader` + `CLIPLoader(type="moss_image")` + `VAELoader(flux2-vae)` + `ModelSamplingAuraFlow(5.0)`
     + `SkipLayerGuidanceDiTSimple(single_layers="22")` + `EmptyFlux2LatentImage` + `LoraLoaderModelOnly`)
   - Graceful skip when `SkipLayerGuidanceDiTSimple` is absent
   - Zero-shot CharRef (`moss_charref_lora` + `MOSSImageOstrisEditModelPatch(kv_cache=True)` + `TextEncodeMOSSImageOstrisEdit`
     + automatic `Picture 1..N` reference anchor injection inside JSON `summary.caption`)
   - `manga2manga` Control LoRA routing (`colorize` -> `lineart`, `3d_to_2d` -> `depth`)
   - Graceful degradation (no crash!) when `ComfyUI-MOSS-Image-Ostris-Edit` custom nodes are not installed
4. `health_check()` / `mangaflow doctor` version & node guard:
   - ComfyUI `v0.37.0` -> `ok=False`, reports `comfyui>=0.42.0(current:0.37.0)`, `clip_type:moss_image`,
     `nodes:EmptyFlux2LatentImage`, and actionable `upgrade_hint`
   - ComfyUI `v0.43.0` with MOSS weights & nodes -> `ok=True` with readiness notes
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import patch

from mangaflow.core.config import ComfyUIConfig, MangaFlowConfig
from mangaflow.core.models import (
    BubbleKind,
    CharacterBible,
    CharacterLayeredSlots,
    LocationBible,
    PageSpec,
    PanelRole,
    PanelSpec,
    ProjectManifest,
    RedrawMode,
    TextOverlay,
)
from mangaflow.core.styles import build_style_spec
from mangaflow.director.prompt_compiler import (
    build_moss_reference_prefix,
    compile_moss_json_layout,
    compile_moss_panel_prompt,
    compile_moss_whole_page_json_layout,
    compile_location_sheet_prompt,
)
from mangaflow.director.templates import materialize_template
from mangaflow.providers.base import ImageGenRequest, ReferenceAttachment
from mangaflow.providers.comfyui import ComfyUIProvider, resolve_comfyui_lora_name


MANGAFLOW_ROOT = Path(__file__).resolve().parents[1]


def test_comfyui_lora_resolution_normalizes_path_and_comfyui_suffix() -> None:
    available = [r"MOSS/Style/MOSS-Image-Anime-LoRA-ComfyUI.safetensors"]
    assert resolve_comfyui_lora_name(r"MOSS\Style\MOSS-Image-Anime-LoRA.safetensors", available) == available[0]
    assert resolve_comfyui_lora_name("MOSS.Style.MOSS Image Anime LoRA.safetensors", available) == available[0]
    assert resolve_comfyui_lora_name("missing.safetensors", available) is None


def test_moss_redraw_routes_bw_colorize_and_commercial_remaster_differently() -> None:
    base = ComfyUIConfig(
        architecture="moss_image",
        moss_depth_control_lora="depth.safetensors",
        moss_depth_control_strength=0.72,
        moss_depth_control_end=0.62,
        moss_edit_node_mode="none",
    )
    provider = ComfyUIProvider(base)
    available_nodes = {"MOSSImageControl", "DepthAnythingV2Preprocessor"}
    bw = ImageGenRequest(
        panel_id="bw",
        prompt_natural="clean anime colorization",
        width=1024,
        height=1024,
        source_image_path="source.png",
        metadata={"redraw_mode": "colorize", "redraw_mode_id": "bw_to_full_color"},
    )
    redraw = ImageGenRequest(
        panel_id="redraw",
        prompt_natural="rough webcomic scene",
        negative_prompt="",
        width=1344,
        height=768,
        source_image_path="source.png",
        metadata={"redraw_mode": "remaster", "redraw_mode_id": "webcomic_to_anime_color"},
    )
    bw_spec = provider._resolve_moss_depth_control(bw, available_nodes=available_nodes)
    redraw_spec = provider._resolve_moss_depth_control(redraw, available_nodes=available_nodes)
    assert bw_spec and bw_spec[1] >= 0.78 and bw_spec[2] >= 0.58
    assert redraw_spec and redraw_spec[1] <= 0.50 and redraw_spec[2] <= 0.48
    wf = provider.build_workflow(
        redraw,
        uploaded_source_name="source.png",
        available_nodes=available_nodes,
        available_loras=["depth.safetensors"],
        resolved_seed=7,
    )
    assert wf["34"]["inputs"]["strength"] <= 0.50
    assert "rough amateur sketch" in wf["5"]["inputs"]["text"]
    assert "crisp controlled G-pen lineart" in wf["4"]["inputs"]["text"]


def test_moss_solo_prompt_adds_clone_guard() -> None:
    cfg = ComfyUIConfig(architecture="moss_image", moss_edit_node_mode="none")
    provider = ComfyUIProvider(cfg)
    req = ImageGenRequest(
        panel_id="solo",
        prompt_natural="one hero standing in a wide street",
        negative_prompt="",
        width=1344,
        height=768,
        metadata={"num_characters": 1, "panel_role": "medium"},
    )
    wf = provider.build_workflow(req, resolved_seed=9)
    assert "single main character focus" in wf["4"]["inputs"]["text"]
    assert "duplicate character" in wf["5"]["inputs"]["text"]


def test_location_reference_inherits_2d_style_and_rejects_realism() -> None:
    style = build_style_spec("full_color_anime")
    loc = LocationBible(
        id="loc_ref", name="station", time_of_day="day", lighting="soft daylight",
        architecture_and_props="clean station platform",
    )
    natural, _dan, negative = compile_location_sheet_prompt(loc, style, view="wide")
    assert "same 2D manga/anime drawing dimension" in natural
    assert "photorealistic" in negative and "3d render" in negative


def test_moss_config_and_exportable_workflow_templates():
    cfg_path = MANGAFLOW_ROOT / "config.comfyui_moss.yaml"
    assert cfg_path.is_file()
    cfg = MangaFlowConfig.load(cfg_path)
    assert cfg.active_image_provider == "comfyui"
    assert cfg.comfyui.architecture == "moss_image"
    assert cfg.comfyui.clip_type == "moss_image"
    assert cfg.comfyui.steps == 50
    assert cfg.comfyui.cfg == 3.0
    assert cfg.comfyui.sampler_name == "euler"
    assert cfg.comfyui.flow_shift == 5.0
    assert cfg.comfyui.moss_skip_neg_layer == 22
    assert cfg.comfyui.moss_use_json_layout is True

    comfy = ComfyUIProvider(cfg.comfyui)
    assert comfy.prefers_danbooru_tags is False
    assert comfy.supports_multi_reference is True

    wf_dir = MANGAFLOW_ROOT / "workflows"
    for fname, mode_kw, src_name, extra_cfg in (
        ("moss_t2i.json", "custom_workflow_t2i", None, {}),
        ("moss_charref.json", "custom_workflow_t2i", None, {"moss_charref_lora": "moss_image_charref_v2.safetensors"}),
        ("moss_control_redraw.json", "custom_workflow_i2i", "mf_src.png", {"moss_control_loras": {"lineart": "moss_control_lineart.safetensors"}}),
    ):
        tpl_path = wf_dir / fname
        assert tpl_path.is_file(), f"Missing MOSS workflow template: {tpl_path}"
        sub_cfg = cfg.comfyui.model_copy(update={mode_kw: str(tpl_path), **extra_cfg})
        sub_comfy = ComfyUIProvider(sub_cfg)
        req = ImageGenRequest(
            panel_id="p1_1",
            prompt_natural="Detailed manga panel in crisp ink linework.",
            prompt_danbooru="1girl, solo",
            negative_prompt="worst quality",
            width=832,
            height=1216,
            seed=2026,
            source_image_path=src_name,
            metadata={"redraw_mode": RedrawMode.COLORIZE.value} if src_name else {},
        )
        built = sub_comfy.build_workflow(
            req,
            uploaded_source_name=src_name,
            uploaded_moss_refs=[("mf_char.png", "character", "Hero")] if fname == "moss_charref.json" else None,
            resolved_seed=2026,
        )
        dumped = json.dumps(built)
        assert "{{" not in dumped, f"Unresolved placeholder in {fname}: {dumped}"
        assert built["2"]["inputs"]["type"] == "moss_image"
        assert built["6"]["class_type"] == "EmptyFlux2LatentImage"
        assert built["7"]["inputs"]["seed"] == 2026
        assert built["7"]["inputs"]["steps"] == 50
        assert built["7"]["inputs"]["cfg"] == 3.0


def test_moss_json_bbox_layout_compiler_panel_and_whole_page():
    style = build_style_spec("monochrome_seinen")
    slots = materialize_template("classic_2_weighted_top", style)
    c_left = CharacterBible(
        id="c1", name="爱尔莎", gender_tag="1girl",
        slots=CharacterLayeredSlots(head="white bob haircut with straight blunt bangs", upper="white collared dress"),
    )
    c_right = CharacterBible(
        id="c2", name="男主", gender_tag="1boy",
        slots=CharacterLayeredSlots(head="messy black hair, weary eyes", upper="white shirt with loose necktie"),
    )
    loc = LocationBible(
        id="loc1", name="垃圾场高崖", time_of_day="dusk", lighting="dramatic dusk backlight",
        architecture_and_props="cliff overlooking scrap crater",
    )
    p1 = PanelSpec(
        id="p1_1", page=1, index_in_page=1, role=PanelRole.MEDIUM,
        rect=slots[0].rect, polygon=slots[0].polygon, gen_size=(1344, 768), aspect_ratio="16:9",
        location_id="loc1", character_ids=["c2", "c1"],
        action_and_expression="On the LEFT side, Elsa kneels crying; on the RIGHT side, the young man stands smoking.",
        texts=[TextOverlay(kind=BubbleKind.SPEECH, speaker="爱尔莎", text="不要扔掉我……", pos=(0.25, 0.2))],
    )
    p2 = PanelSpec(
        id="p1_2", page=1, index_in_page=2, role=PanelRole.CLOSEUP,
        rect=slots[1].rect, polygon=slots[1].polygon, gen_size=(1024, 1024), aspect_ratio="1:1",
        location_id="loc1", character_ids=["c2"],
        action_and_expression="Close-up of the young man frowning quietly.",
    )
    manifest = ProjectManifest(
        project_id="moss_test", title="moss_test", style=style,
        characters=[c_left, c_right], locations=[loc],
        pages=[PageSpec(page=1, template_id="classic_2_weighted_top", panels=[p1, p2])],
    )

    # 1) Multi-character panel -> official MOSS JSON/BBox schema (`yxyx` + `abs_centralized`)
    layout = compile_moss_json_layout(p1, manifest, width=1344, height=768)
    assert layout is not None
    assert layout["bbox_format"] == "yxyx"
    assert layout["bbox_coord_space"] == "abs_centralized"
    assert layout["summary"]["caption"]
    assert len(layout["items"]) == 2
    assert layout["items"][0]["label"] == "character"
    # Left item xmin < 0 < right item xmax, bounded within [-672..672] and [-384..384]
    y0_l, x0_l, y1_l, x1_l = layout["items"][0]["bbox"]
    y0_r, x0_r, y1_r, x1_r = layout["items"][1]["bbox"]
    assert -384 <= y0_l < y1_l <= 384
    assert -672 <= x0_l < x1_l <= x0_r < x1_r <= 672

    # 2) Tall narrow portrait single-character panel -> natural language prompt + optional Picture 1 anchor;
    #    Square/Wide (>=0.90 aspect) single-character panel -> 1-item MOSS JSON/BBox layout preventing split panels & clones!
    p2_prompt = compile_moss_panel_prompt(p2, manifest, width=768, height=1344, use_json_layout=True, ref_roles=[("character", "男主")])
    assert not p2_prompt.startswith("{")
    assert "Picture 1 (男主)" in p2_prompt
    p2_sq = compile_moss_json_layout(p2, manifest, width=1024, height=1024)
    assert p2_sq is not None and len(p2_sq["items"]) == 1 and p2_sq["items"][0]["label"] == "character"
    p2_wide = compile_moss_json_layout(p2, manifest, width=1344, height=768)
    assert p2_wide is not None and len(p2_wide["items"]) == 1 and p2_wide["items"][0]["label"] == "character"

    # 3) Whole-page JSON layout converts every panel rect + optional text items into centralized yxyx bboxes
    wp_layout = compile_moss_whole_page_json_layout(manifest.pages[0], manifest, include_text_items=True)
    assert wp_layout["bbox_format"] == "yxyx"
    assert wp_layout["bbox_coord_space"] == "abs_centralized"
    labels = [it["label"] for it in wp_layout["items"]]
    assert labels.count("panel") == 2 and labels.count("text") == 1
    assert any(it.get("text") == "不要扔掉我……" for it in wp_layout["items"])
    assert "Picture 1" in build_moss_reference_prefix([("source", "source panel"), ("character", "爱尔莎")])


def test_moss_workflow_graphs_t2i_charref_control_and_graceful_fallback(tmp_path: Path):
    ref_char = tmp_path / "ref_elsa.png"
    src_panel = tmp_path / "src_p1.png"
    ref_char.write_bytes(b"png")
    src_panel.write_bytes(b"png")

    full_moss_nodes = {
        "UNETLoader", "CLIPLoader", "VAELoader", "LoraLoaderModelOnly", "ModelSamplingAuraFlow",
        "SkipLayerGuidanceDiTSimple", "EmptyFlux2LatentImage", "CLIPTextEncode", "KSampler", "VAEDecode", "SaveImage",
        "LoadImage", "ImageScale", "VAEEncode",
        "TextEncodeMOSSImageOstrisEdit", "MOSSImageOstrisEditModelPatch",
    }

    # 1) Standard T2I with AuraFlow(5.0) + SkipLayerGuidanceDiTSimple(22) + EmptyFlux2LatentImage + LoraLoaderModelOnly
    cfg_t2i = ComfyUIConfig(
        architecture="moss_image",
        unet_name="moss_image_sft_int8_convrot.safetensors",
        clip_name="qwen3.5_9b_int8_convrot.safetensors",
        clip_type="moss_image",
        vae_name="flux2-vae.safetensors",
        steps=50,
        cfg=3.0,
        sampler_name="euler",
        scheduler="simple",
        flow_shift=5.0,
        moss_skip_neg_layer=22,
        default_loras=[{"name": "MOSS-Manga-Alpha-LoRA.safetensors", "strength": 0.75}],
    )
    comfy_t2i = ComfyUIProvider(cfg_t2i)
    req_t2i = ImageGenRequest(
        panel_id="p1_1", prompt_natural="Natural prompt", prompt_danbooru="1girl", negative_prompt="low quality",
        width=835, height=1219, seed=11,
    )
    wf_t2i = comfy_t2i.build_workflow(req_t2i, available_nodes=full_moss_nodes)
    assert wf_t2i["2"]["inputs"]["type"] == "moss_image"
    assert wf_t2i["6"]["class_type"] == "EmptyFlux2LatentImage"
    assert wf_t2i["6"]["inputs"]["width"] % 16 == 0 and wf_t2i["6"]["inputs"]["height"] % 16 == 0
    assert wf_t2i["15"]["class_type"] == "ModelSamplingAuraFlow" and wf_t2i["15"]["inputs"]["shift"] == 5.0
    assert wf_t2i["17"]["class_type"] == "SkipLayerGuidanceDiTSimple" and wf_t2i["17"]["inputs"]["single_layers"] == "22"
    assert wf_t2i["10"]["class_type"] == "LoraLoaderModelOnly"
    assert wf_t2i["4"]["class_type"] == "CLIPTextEncode"
    assert "Natural prompt" in wf_t2i["4"]["inputs"]["text"]
    assert "SINGLE UNDIVIDED FULL-BLEED TEXTLESS FRAME" in wf_t2i["4"]["inputs"]["text"]

    # Graceful skip when SkipLayerGuidanceDiTSimple is not present
    wf_no_slg = comfy_t2i.build_workflow(req_t2i, available_nodes=full_moss_nodes - {"SkipLayerGuidanceDiTSimple"})
    assert "17" not in wf_no_slg

    # 2) Zero-shot CharRef + KV-Cache + JSON/BBox summary injection
    cfg_cr = cfg_t2i.model_copy(update={"moss_charref_lora": "moss_image_charref_v2.safetensors", "moss_charref_strength": 0.90})
    comfy_cr = ComfyUIProvider(cfg_cr)
    json_layout_str = json.dumps({"summary": {"caption": "Two characters on cliff."}, "items": [], "bbox_format": "yxyx", "bbox_coord_space": "abs_centralized"})
    req_cr = ImageGenRequest(
        panel_id="p2_1", prompt_natural="fallback", prompt_danbooru="1girl, 1boy", negative_prompt="low quality",
        width=1344, height=768, seed=22,
        references=[ReferenceAttachment(id="ref-c1", path=str(ref_char), role="character", name="爱尔莎")],
        metadata={"moss_json_prompt": json_layout_str},
    )
    sel_refs = comfy_cr._select_moss_edit_refs(req_cr, available_nodes=full_moss_nodes)
    assert len(sel_refs) == 1 and sel_refs[0][1] == "character"
    wf_cr = comfy_cr.build_workflow(req_cr, uploaded_moss_refs=[("mf_ref_elsa.png", "character", "爱尔莎")], available_nodes=full_moss_nodes)
    assert wf_cr["28"]["class_type"] == "MOSSImageOstrisEditModelPatch" and wf_cr["28"]["inputs"]["kv_cache"] is True
    assert wf_cr["4"]["class_type"] == "TextEncodeMOSSImageOstrisEdit"
    assert "image1" in wf_cr["4"]["inputs"]
    lora_names_cr = [n["inputs"]["lora_name"] for n in wf_cr.values() if n["class_type"] == "LoraLoaderModelOnly"]
    assert "moss_image_charref_v2.safetensors" in lora_names_cr
    parsed_p = json.loads(wf_cr["4"]["inputs"]["prompt"])
    assert "Picture 1" in parsed_p["summary"]["caption"]

    # 3) Control LoRA redraw routing (`colorize` -> `lineart`, `3d_to_2d` -> `depth`)
    cfg_ctrl = cfg_t2i.model_copy(
        update={"moss_control_loras": {"lineart": "moss_control_lineart.safetensors", "depth": "moss_control_depth.safetensors"}}
    )
    comfy_ctrl = ComfyUIProvider(cfg_ctrl)
    req_col = ImageGenRequest(
        panel_id="p1_col", prompt_natural="Colorize cleanly.", prompt_danbooru="1girl", negative_prompt="mono",
        width=1024, height=1024, seed=33, source_image_path=str(src_panel),
        metadata={"redraw_mode": RedrawMode.COLORIZE.value},
    )
    wf_col = comfy_ctrl.build_workflow(
        req_col,
        uploaded_source_name="mf_src.png",
        uploaded_moss_refs=[("mf_src.png", "source", "source panel")],
        available_nodes=full_moss_nodes,
    )
    lora_names_col = [n["inputs"]["lora_name"] for n in wf_col.values() if n["class_type"] == "LoraLoaderModelOnly"]
    assert "moss_control_lineart.safetensors" in lora_names_col
    assert wf_col["6"]["class_type"] == "EmptyFlux2LatentImage"

    req_3d = ImageGenRequest(
        panel_id="p1_3d", prompt_natural="Translate 3D to 2D.", prompt_danbooru="1girl", negative_prompt="3d",
        width=1024, height=1024, seed=34, source_image_path=str(src_panel),
        metadata={"redraw_mode": RedrawMode.THREE_D_TO_2D.value},
    )
    assert comfy_ctrl._resolve_moss_control_lora(req_3d) == ("moss_control_depth.safetensors", 0.85)

    # 4) Graceful degradation when Ostris-Edit custom nodes are NOT installed -> falls back cleanly to CLIPTextEncode + JSON/BBox!
    nodes_no_ostris = full_moss_nodes - {"TextEncodeMOSSImageOstrisEdit", "MOSSImageOstrisEditModelPatch"}
    assert comfy_cr._select_moss_edit_refs(req_cr, available_nodes=nodes_no_ostris) == []
    wf_fb = comfy_cr.build_workflow(
        req_cr,
        uploaded_moss_refs=[("mf_ref_elsa.png", "character", "爱尔莎")],
        available_nodes=nodes_no_ostris,
    )
    assert wf_fb["4"]["class_type"] == "CLIPTextEncode"
    assert "28" not in wf_fb
    assert wf_fb["6"]["class_type"] == "EmptyFlux2LatentImage"


def test_moss_health_check_v037_version_guard_and_v043_ready():
    cfg = MangaFlowConfig.load(MANGAFLOW_ROOT / "config.comfyui_moss.yaml").comfyui
    cfg_with_cr = cfg.model_copy(update={"moss_charref_lora": "moss_image_charref_v2.safetensors"})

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

    def _make_fake_session_cls(stats_payload: dict, obj_info_payload: dict):
        class _FakeSession:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def get(self, url, headers=None):
                if url.endswith("/system_stats"):
                    return _FakeResp(200, stats_payload)
                return _FakeResp(200, obj_info_payload)

        return _FakeSession

    # Case A: Local ComfyUI 0.37.0 (old version, no moss_image CLIP type, no EmptyFlux2LatentImage, missing weights)
    stats_037 = {"system": {"comfyui_version": "0.37.0"}, "devices": [{"name": "cuda:0 RTX 3090", "vram_total": 24 * 1024**3, "vram_free": 22 * 1024**3}]}
    obj_037 = {
        "UNETLoader": {"input": {"required": {"unet_name": [["oneObsessionBranch_matureAnimaV1.safetensors"]]}}},
        "CLIPLoader": {"input": {"required": {"clip_name": [["qwen_3_06b_base.safetensors"]], "type": [["qwen_image", "sdxl"]]}}},
        "VAELoader": {"input": {"required": {"vae_name": [["qwen_image_vae.safetensors"]]}}},
        "LoraLoaderModelOnly": {"input": {"required": {"lora_name": [["some_anima.safetensors"]]}}},
        "SkipLayerGuidanceDiTSimple": {"input": {"required": {}}},
    }
    comfy_old = ComfyUIProvider(cfg_with_cr)
    with patch("mangaflow.providers.comfyui.aiohttp.ClientSession", _make_fake_session_cls(stats_037, obj_037)):
        rep_old = asyncio.run(comfy_old.health_check())
    assert rep_old["ok"] is False
    assert rep_old["comfyui_version"] == "0.37.0"
    assert any("comfyui>=0.42.0" in m for m in rep_old["missing"])
    assert "clip_type:moss_image" in rep_old["missing"]
    assert "nodes:EmptyFlux2LatentImage" in rep_old["missing"]
    assert "upgrade_hint" in rep_old and "0.42.0" in rep_old["upgrade_hint"]

    # Case B: Upgraded ComfyUI 0.43.0 with MOSS weights + Ostris-Edit + CharRef LoRA -> PASS!
    stats_043 = {"system": {"comfyui_version": "0.43.0"}, "devices": [{"name": "cuda:0 RTX 3090", "vram_total": 24 * 1024**3, "vram_free": 22 * 1024**3}]}
    obj_043 = {
        "UNETLoader": {"input": {"required": {"unet_name": [["moss_image_sft_int8_convrot.safetensors"]]}}},
        "CLIPLoader": {"input": {"required": {"clip_name": [["qwen3.5_9b_int8_convrot.safetensors"]], "type": [["moss_image", "qwen_image"]]}}},
        "VAELoader": {"input": {"required": {"vae_name": [["flux2-vae.safetensors"]]}}},
        "LoraLoaderModelOnly": {
            "input": {
                "required": {
                    "lora_name": [[
                        "moss_image_charref_v2.safetensors",
                        "moss_image_color_depth_control.safetensors",
                        "moss_image_edit_lora_rank_64_bf16.safetensors",
                    ]]
                }
            }
        },
        "EmptyFlux2LatentImage": {"input": {"required": {}}},
        "SkipLayerGuidanceDiTSimple": {"input": {"required": {}}},
        "TextEncodeMOSSImageOstrisEdit": {"input": {"required": {}}},
        "MOSSImageOstrisEditModelPatch": {"input": {"required": {}}},
    }
    comfy_new = ComfyUIProvider(cfg_with_cr)
    with patch("mangaflow.providers.comfyui.aiohttp.ClientSession", _make_fake_session_cls(stats_043, obj_043)):
        rep_new = asyncio.run(comfy_new.health_check())
    assert rep_new["ok"] is True, rep_new
    assert rep_new["missing"] == []
    assert "ostris_edit=ready" in rep_new["detail"]
    assert "charref=ready" in rep_new["detail"]
    assert "json_bbox=ready" in rep_new["detail"]
    assert "skip_layer=ready" in rep_new["detail"]
    assert "moss_image_sft_int8_convrot.safetensors" in rep_new["available_moss_models"]

    # Case C: ComfyUI 0.49.0 with native TextEncodeMOSSImageEdit + MOSSImageControl + native BiRefNet -> prefers native path!
    stats_049 = {"system": {"comfyui_version": "0.49.0"}, "devices": [{"name": "cuda:0 RTX 3090", "vram_total": 24 * 1024**3, "vram_free": 22 * 1024**3}]}
    obj_049 = {
        **obj_043,
        "TextEncodeMOSSImageEdit": {"input": {"required": {}}},
        "MOSSImageControl": {"input": {"required": {}}},
        "DepthAnythingV2Preprocessor": {"input": {"required": {}}},
        "FluxKontextImageScale": {"input": {"required": {}}},
        "LoadBackgroundRemovalModel": {"input": {"required": {}}},
        "RemoveBackground": {"input": {"required": {}}},
    }
    with patch("mangaflow.providers.comfyui.aiohttp.ClientSession", _make_fake_session_cls(stats_049, obj_049)):
        rep_049 = asyncio.run(ComfyUIProvider(cfg_with_cr).health_check())
    assert rep_049["ok"] is True
    assert "moss_edit=native_ready" in rep_049["detail"]
    assert "moss_control=ready" in rep_049["detail"]
    assert "depth_control=ready" in rep_049["detail"]
    assert "edit_lora=ready" in rep_049["detail"]
    assert "birefnet=ready" in rep_049["detail"]
    assert "charref=ready" in rep_049["detail"]


def test_moss_v049_native_edit_workflow_and_single_view_crop(tmp_path: Path):
    from PIL import Image, ImageDraw

    # Build a synthetic 4-view white-background turnaround sheet (1200x800) and a single portrait (800x1024)
    sheet_path = tmp_path / "turnaround_4view.png"
    sheet = Image.new("RGB", (1200, 800), (255, 255, 255))
    dr = ImageDraw.Draw(sheet)
    for x0 in (60, 360, 660, 960):
        dr.rectangle([x0, 80, x0 + 180, 740], fill=(40, 40, 40))
    sheet.save(sheet_path)

    cropped_bytes = ComfyUIProvider._extract_single_view_from_sheet(str(sheet_path))
    assert cropped_bytes is not None
    import io as _io
    with Image.open(_io.BytesIO(cropped_bytes)) as cim:
        assert cim.width < sheet.width * 0.65 and cim.height == 800

    single_path = tmp_path / "single_portrait.png"
    Image.new("RGB", (800, 1024), (255, 255, 255)).save(single_path)
    assert ComfyUIProvider._extract_single_view_from_sheet(str(single_path)) is None

    # Verify v0.49 native TextEncodeMOSSImageEdit workflow generation (no legacy MOSSImageOstrisEditModelPatch!)
    native_nodes = {
        "UNETLoader", "CLIPLoader", "VAELoader", "LoraLoaderModelOnly", "ModelSamplingAuraFlow",
        "SkipLayerGuidanceDiTSimple", "EmptyFlux2LatentImage", "CLIPTextEncode", "KSampler", "VAEDecode", "SaveImage",
        "LoadImage", "ImageScale", "FluxKontextImageScale", "TextEncodeMOSSImageEdit", "MOSSImageControl",
        "TextEncodeMOSSImageOstrisEdit", "MOSSImageOstrisEditModelPatch",
    }
    cfg_nat = ComfyUIConfig(
        architecture="moss_image",
        unet_name="moss_image_sft_int8_convrot.safetensors",
        clip_name="qwen3.5_9b_int8_convrot.safetensors",
        clip_type="moss_image",
        vae_name="flux2-vae.safetensors",
        steps=35,
        cfg=3.0,
        sampler_name="euler",
        scheduler="simple",
        flow_shift=5.0,
        moss_skip_neg_layer=22,
        moss_charref_lora="moss_image_charref_v2.safetensors",
    )
    comfy_nat = ComfyUIProvider(cfg_nat)
    req = ImageGenRequest(
        panel_id="p_nat", prompt_natural="Close-up of Elsa crying.", prompt_danbooru="1girl", negative_prompt="blurry",
        width=1024, height=1024, seed=77,
        references=[ReferenceAttachment(id="c1", path=str(sheet_path), role="character", name="Elsa")],
    )
    wf = comfy_nat.build_workflow(req, uploaded_moss_refs=[("mf_elsa_single.png", "character", "Elsa")], available_nodes=native_nodes)
    assert "28" not in wf  # Must NOT inject broken v0.42 MOSSImageOstrisEditModelPatch!
    assert wf["4"]["class_type"] == "TextEncodeMOSSImageEdit"
    assert wf["5"]["class_type"] == "TextEncodeMOSSImageEdit"
    assert wf["4"]["inputs"]["edit_format"] == "ai-toolkit"
    assert wf["5"]["inputs"]["edit_format"] == "ai-toolkit"
    assert "images.image_0" in wf["4"]["inputs"] and "images.image_0" in wf["5"]["inputs"]
    assert any(n["class_type"] == "FluxKontextImageScale" for n in wf.values())

    # Official OpenMOSS Edit LoRA auto-selects edit_format="Moss-Image-Edit"
    cfg_edit = cfg_nat.model_copy(update={"moss_charref_lora": "moss_image_edit_lora_rank_64_bf16.safetensors"})
    wf_edit = ComfyUIProvider(cfg_edit).build_workflow(req, uploaded_moss_refs=[("mf_elsa_single.png", "character", "Elsa")], available_nodes=native_nodes)
    assert wf_edit["4"]["inputs"]["edit_format"] == "Moss-Image-Edit"
    assert wf["4"]["inputs"]["image_strength"] == 1.0

    # Role-aware 3-view sheet (`[full | wider 3/4 portrait | side]`): medium/closeup picks center 3/4 portrait!
    sheet3_path = tmp_path / "sheet_3view.png"
    sheet3 = Image.new("RGB", (1344, 896), (255, 255, 255))
    dr3 = ImageDraw.Draw(sheet3)
    dr3.rectangle([80, 60, 300, 860], fill=(20, 20, 20))      # View 0 (narrow full-body, w=220)
    dr3.rectangle([420, 60, 820, 896], fill=(180, 40, 40))    # View 1 (wider 3/4 hero portrait, w=400, red)
    dr3.rectangle([940, 60, 1260, 896], fill=(40, 40, 180))   # View 2 (side profile, blue)
    sheet3.save(sheet3_path)

    crop_close = ComfyUIProvider._extract_single_view_from_sheet(str(sheet3_path), panel_role="closeup")
    crop_full = ComfyUIProvider._extract_single_view_from_sheet(str(sheet3_path), panel_role="full")
    assert crop_close is not None and crop_full is not None
    with Image.open(_io.BytesIO(crop_close)) as ic, Image.open(_io.BytesIO(crop_full)) as ifu:
        # Center pixel of closeup crop hits View 1 (red), full crop hits View 0 (dark gray)!
        rc, gc, bc = ic.getpixel((ic.width // 2, ic.height // 2))
        rf, gf, bf = ifu.getpixel((ifu.width // 2, ifu.height // 2))
        assert rc > 140 and gc < 80, f"Expected center red hero portrait for closeup, got {(rc, gc, bc)}"
        assert rf < 60 and gf < 60 and bf < 60, f"Expected leftmost dark full-body for full shot, got {(rf, gf, bf)}"

    # Multi-character MOSS JSON/BBox binds exact Picture N into EACH matching item caption!
    from mangaflow.director.prompt_compiler import bind_moss_json_picture_refs
    raw_json = json.dumps(
        {
            "summary": {"caption": "Two characters in office."},
            "items": [
                {"label": "character", "caption": "男主: messy black hair", "bbox": [-300, -400, 300, -20]},
                {"label": "character", "caption": "老张: bald head", "bbox": [-300, 20, 300, 400]},
            ],
            "bbox_format": "yxyx",
            "bbox_coord_space": "abs_centralized",
        },
        ensure_ascii=False,
    )
    bound = json.loads(
        bind_moss_json_picture_refs(
            raw_json,
            [("up1.png", "character", "男主"), ("up2.png", "character", "老张 (office)")],
        )
    )
    assert "Picture 1 (男主)" in bound["summary"]["caption"]
    assert "Picture 1 (男主)" in bound["items"][0]["caption"]
    assert "Picture 2 (老张 (office))" in bound["items"][1]["caption"]


def test_moss_comic2manga_depth_control_bubble_cleaner_and_surgical_edit(tmp_path: Path):
    import io as _io
    import numpy as np
    from PIL import Image, ImageDraw

    # 1) Pure-NumPy/PIL speech bubble suppressor removes enclosed bright bubble with floating dark text glyphs,
    #    while leaving a plain character portrait without text bubbles completely untouched!
    src_with_bubble = tmp_path / "src_bubble.png"
    im = Image.new("RGB", (600, 450), (70, 90, 120))
    dr = ImageDraw.Draw(im)
    # Draw an enclosed white speech bubble on left with dark border + 3 floating dark text glyph bars inside
    dr.ellipse([40, 60, 200, 260], fill=(250, 250, 250), outline=(10, 10, 10), width=4)
    dr.rectangle([90, 105, 110, 130], fill=(15, 15, 15))
    dr.rectangle([125, 105, 145, 130], fill=(15, 15, 15))
    dr.rectangle([100, 155, 140, 185], fill=(15, 15, 15))
    # Draw a plain bright non-bubble circle (e.g. moon / face highlight with no floating dark text strokes) on right
    dr.ellipse([380, 100, 520, 240], fill=(240, 235, 225), outline=(40, 40, 40), width=3)
    im.save(src_with_bubble)

    cleaned_bytes = ComfyUIProvider._suppress_source_bubbles_for_depth(str(src_with_bubble))
    assert cleaned_bytes is not None
    with Image.open(_io.BytesIO(cleaned_bytes)) as cim:
        c_arr = np.asarray(cim)
        # Speech bubble interior (around x=120, y=160) should now blend smoothly toward background (70,90,120) instead of bright white 250!
        bubble_mean = float(c_arr[110:210, 80:160].mean())
        assert bubble_mean < 165.0, f"Bubble should have been suppressed, got mean={bubble_mean:.1f}"
        # Plain bright circle on right (x=450, y=170) has NO dark text glyphs -> must stay untouched!
        moon_mean = float(c_arr[140:200, 420:480].mean())
        assert moon_mean > 220.0, f"Non-bubble bright region was wrongly altered, mean={moon_mean:.1f}"

    # 2) Stacked MOSSImageControl(depth_map) + CharRef v2 workflow for comic2manga (`colorize` & `remaster` recompose)
    ref_char = tmp_path / "ref_hero.png"
    Image.new("RGB", (512, 768), (200, 200, 200)).save(ref_char)
    v049_nodes = {
        "UNETLoader", "CLIPLoader", "VAELoader", "LoraLoaderModelOnly", "ModelSamplingAuraFlow",
        "SkipLayerGuidanceDiTSimple", "EmptyFlux2LatentImage", "CLIPTextEncode", "KSampler", "VAEDecode", "SaveImage",
        "LoadImage", "ImageScale", "FluxKontextImageScale", "TextEncodeMOSSImageEdit",
        "MOSSImageControl", "DepthAnythingV2Preprocessor",
    }
    cfg = MangaFlowConfig.load(MANGAFLOW_ROOT / "config.comfyui_moss.yaml").comfyui
    comfy = ComfyUIProvider(cfg)

    req_col = ImageGenRequest(
        panel_id="p1_1",
        prompt_natural="Preserve Image 1's framing and colorize cleanly.",
        prompt_danbooru="1girl",
        negative_prompt="blurry",
        width=1344,
        height=768,
        seed=99,
        source_image_path=str(src_with_bubble),
        references=[ReferenceAttachment(id="c1", path=str(ref_char), role="character", name="小女孩")],
        metadata={"redraw_mode": RedrawMode.COLORIZE.value},
    )
    # Must NOT include source_image_path in TextEncodeMOSSImageEdit when DepthControl is active!
    sel_col = comfy._select_moss_edit_refs(req_col, available_nodes=v049_nodes)
    assert len(sel_col) == 1 and sel_col[0][1] == "character"
    wf_col = comfy.build_workflow(
        req_col,
        uploaded_source_name="mf_clean_src.png",
        uploaded_moss_refs=[("mf_ref_girl.png", "character", "小女孩")],
        available_nodes=v049_nodes,
    )
    lora_names = [n["inputs"]["lora_name"] for n in wf_col.values() if n["class_type"] == "LoraLoaderModelOnly"]
    assert "moss_image_color_depth_control.safetensors" in lora_names
    assert "moss_image_charref_v2.safetensors" in lora_names
    assert wf_col["32"]["class_type"] == "DepthAnythingV2Preprocessor"
    assert wf_col["34"]["class_type"] == "MOSSImageControl"
    assert wf_col["34"]["inputs"]["strength"] >= 0.72
    assert wf_col["34"]["inputs"]["end_percent"] <= 0.62
    assert wf_col["7"]["inputs"]["positive"] == ["34", 0]
    assert wf_col["7"]["inputs"]["negative"] == ["34", 1]
    assert "Image 1" not in wf_col["4"]["inputs"]["prompt"]
    assert "depth-guided source scene" in wf_col["4"]["inputs"]["prompt"]

    # Remaster + recompose relaxes depth strength/end_percent cleanly for commercial art elevation!
    from dataclasses import replace as _dc_replace
    req_rem = _dc_replace(
        req_col,
        metadata={"redraw_mode": RedrawMode.REMASTER.value, "redraw_layout_mode": "recompose"},
    )
    d_rem = comfy._resolve_moss_depth_control(req_rem, available_nodes=v049_nodes)
    assert d_rem is not None and d_rem[1] <= 0.58 and d_rem[2] <= 0.54

    # 3) Surgical edit mode uses official Moss-Image-Edit LoRA with empty CLIPTextEncode("") negative & no SLG!
    req_edit = ImageGenRequest(
        panel_id="p1_1_edit",
        prompt_natural="Change jacket color to crimson red.",
        prompt_danbooru="",
        negative_prompt="blurry",
        width=1024,
        height=1024,
        seed=101,
        source_image_path=str(src_with_bubble),
        metadata={"workflow_mode": "edit"},
    )
    sel_edit = comfy._select_moss_edit_refs(req_edit, available_nodes=v049_nodes)
    assert len(sel_edit) == 1 and sel_edit[0][1] == "source"
    wf_ed = comfy.build_workflow(
        req_edit,
        uploaded_source_name="mf_target.png",
        uploaded_moss_refs=[("mf_target.png", "source", "target panel")],
        available_nodes=v049_nodes,
    )
    assert wf_ed["4"]["class_type"] == "TextEncodeMOSSImageEdit"
    assert wf_ed["4"]["inputs"]["edit_format"] == "Moss-Image-Edit"
    assert wf_ed["5"]["class_type"] == "CLIPTextEncode" and wf_ed["5"]["inputs"]["text"] == ""
    assert "17" not in wf_ed  # SLG skipped on Moss-Image-Edit!
    assert "34" not in wf_ed  # DepthControl disabled on surgical edit!
    edit_loras = [n["inputs"]["lora_name"] for n in wf_ed.values() if n["class_type"] == "LoraLoaderModelOnly"]
    assert "moss_image_edit_lora_rank_64_bf16.safetensors" in edit_loras

    # 4) Left-to-right Picture 1..N ordering matches regional_prompts.regions (eliminates 2-char costume swaps!)
    ref_left = tmp_path / "ref_zhenshui.png"
    ref_right = tmp_path / "ref_weiwei.png"
    Image.new("RGB", (512, 768), (200, 40, 40)).save(ref_left)
    Image.new("RGB", (512, 768), (40, 160, 160)).save(ref_right)
    req_lr = ImageGenRequest(
        panel_id="p2_2",
        prompt_natural="Zhenshui on left, Weiwei on right.",
        prompt_danbooru="",
        negative_prompt="blurry",
        width=640,
        height=1536,
        seed=55,
        # Passed in manifest character_ids order [Weiwei, Zhenshui] — OPPOSITE to left-to-right regions!
        references=[
            ReferenceAttachment(id="ref-char_bei_weiwei", path=str(ref_right), role="character", name="贝微微 / 芦苇微微"),
            ReferenceAttachment(id="ref-char_zhenshui_wuxiang", path=str(ref_left), role="character", name="真水无香"),
        ],
        metadata={
            "regional_prompts": {
                "regions": [
                    {"character_id": "char_zhenshui_wuxiang", "character_name": "真水无香", "x": 0.0, "width": 0.52},
                    {"character_id": "char_bei_weiwei", "character_name": "贝微微 / 芦苇微微", "x": 0.48, "width": 0.52},
                ]
            }
        },
    )
    sel_lr = comfy._select_moss_edit_refs(req_lr, available_nodes=v049_nodes)
    assert len(sel_lr) == 2
    assert "真水无香" in sel_lr[0][2] and "贝微微" in sel_lr[1][2]

    # 5) Non-human insert/scenery guard injects STRICTLY NO HUMANS & NO INSETS + negative tags
    req_ins = ImageGenRequest(
        panel_id="p2_4",
        prompt_natural="Close-up of a glowing computer monitor in a dorm room. No humans present in frame.",
        prompt_danbooru="",
        negative_prompt="blurry",
        width=1024,
        height=1024,
        seed=66,
        metadata={"panel_role": "insert"},
    )
    wf_ins = comfy.build_workflow(req_ins, available_nodes=v049_nodes)
    assert "STRICTLY NO HUMANS & NO INSETS" in wf_ins["4"]["inputs"]["text"]
    assert "picture in picture" in wf_ins["5"]["inputs"]["text"]

    # 6) Textless CJK sanitizer strips raw Chinese character/location names from MOSS prompts AFTER Picture N binding!
    req_cjk = ImageGenRequest(
        panel_id="p1_cov",
        prompt_natural="Cinematic manga magazine color lead / cover illustration. Environment: 落魂谷鬼洞 (night): dark rocky cave. - 噬魂（主角）: spiky light hair, dark armor.",
        prompt_danbooru="",
        negative_prompt="blurry",
        width=832,
        height=1216,
        seed=88,
        metadata={"panel_role": "cover"},
    )
    wf_cjk = comfy.build_workflow(
        req_cjk,
        uploaded_moss_refs=[("mf_shihun.png", "character", "噬魂（主角）")],
        available_nodes=v049_nodes,
    )
    cjk_prompt = wf_cjk["4"]["inputs"]["prompt"]
    assert "Picture 1" in cjk_prompt
    assert "噬魂" not in cjk_prompt and "落魂谷鬼洞" not in cjk_prompt and "manga magazine" not in cjk_prompt.lower()


def test_moss_textless_preserves_cjk_scene_description():
    prompt = "晨光下的海港，黄雨衣管理员手提铜灯走过石板路。"
    clean = ComfyUIProvider._strip_cjk_for_moss_textless_prompt
    assert clean(prompt) == prompt
    assert "林川" not in clean("Picture 1 (林川) stands by the sea")
    data = {"summary": {"caption": prompt}, "items": [{"caption": prompt}]}
    assert json.loads(clean(json.dumps(data, ensure_ascii=False))) == data
