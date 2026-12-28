from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from mangaflow.providers.comfyui import resolve_comfyui_lora_name
from mangaflow_studio_core import offline_planner as planner
from mangaflow_studio_core.panel_ops import _build_comfyui_workflow, _match_comfy_lora_name, clean_redraw_source


def test_resolve_comfyui_lora_preserves_windows_verbatim_backslash() -> None:
    available = [
        r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors",
        r"MOSS\Style\MOSS-Manga-Alpha-LoRA.safetensors",
    ]
    resolved = resolve_comfyui_lora_name(r"MOSS\Style\MOSS-Image-Anime-LoRA.safetensors", available)
    assert resolved == r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors"
    matched = _match_comfy_lora_name("MOSS/Style/MOSS-Image-Anime-LoRA.safetensors", set(available), True)
    assert matched == r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors"


def test_clean_redraw_source_removes_corner_stamp_box_without_gray_blur_on_face(tmp_path: Path) -> None:
    im = Image.new("RGB", (400, 300), (248, 248, 248))
    draw = ImageDraw.Draw(im)
    # Dark outer frame
    draw.rectangle([0, 0, 399, 299], outline=(10, 10, 10), width=4)
    # Character dark face in center
    draw.ellipse([130, 55, 250, 195], fill=(95, 95, 95), outline=(15, 15, 15), width=3)
    # Corner scanlation stamp box in bottom-right (like 軟綿綿漢化)
    draw.rectangle([300, 210, 396, 296], fill=(255, 255, 255), outline=(10, 10, 10), width=3)
    draw.ellipse([325, 240, 375, 285], outline=(15, 15, 15), width=3)
    draw.line([310, 222, 385, 222], fill=(20, 20, 20), width=4)

    src = tmp_path / "stamp_panel.png"
    im.save(src)
    cleaned_im = Image.open(io.BytesIO(clean_redraw_source(src))).convert("RGB")
    arr = np.asarray(cleaned_im, dtype=np.float32)

    # Center face region must stay intact (not smeared bright or wiped)
    face_mean = float(arr[110:150, 175:215].mean())
    assert 80.0 <= face_mean <= 115.0, f"face disturbed: {face_mean}"
    # Corner stamp box dark ink must be thoroughly removed (mostly bright clean fill)
    stamp_dark_ratio = float((arr[212:294, 302:394].mean(axis=2) < 90.0).mean())
    assert stamp_dark_ratio < 0.03, f"corner stamp border/ink survived: {stamp_dark_ratio:.3f}"


def test_moss_commercial_redraw_uses_empty_latent_instead_of_sparse_vae_encode() -> None:
    buf = io.BytesIO()
    Image.new("RGB", (512, 512), (250, 250, 250)).save(buf, format="PNG")
    wf = _build_comfyui_workflow(
        prompt="Commercial anime redraw",
        negative="rough sketch",
        width=768,
        height=512,
        seed=42,
        steps=28,
        cfg=2.5,
        sampler_name="euler",
        scheduler="simple",
        model_name="moss_image_sft_int8_convrot.safetensors",
        architecture="moss_image",
        mode="i2i",
        uploaded_image_name="src.png",
        moss_edit_backend="native",
        moss_edit_format="Moss-Image-Edit",
        uploaded_moss_refs=[("src.png", "source", "Original Manga Panel", 0)],
        available_nodes={"TextEncodeMOSSImageEdit", "EmptyFlux2LatentImage", "ModelSamplingAuraFlow"},
        source_panel_path="src.png",
        source_image_bytes=buf.getvalue(),
        moss_commercial_redraw=True,
    )
    assert wf["6"]["class_type"] == "EmptyFlux2LatentImage"
    assert wf["7"]["inputs"]["denoise"] == 1.0


def test_lyrical_3page_plan_varies_panel_counts_and_deduplicates_hooks(tmp_path: Path) -> None:
    novel = Path(r"D:\Projects\MangaWorkflow\测试素材\微微一笑很倾城.txt")
    story = novel.read_text(encoding="utf-8")[:3200] if novel.exists() else (
        "“微微，来忘情岛，我们把婚离了。”贝微微在宿舍电脑前看着真水无香的消息。" * 60
    )
    manifest = planner.build_offline_novel_manifest(
        project_id="test_lyrical_rhythm",
        title="微微测试",
        story_text=story,
        style_preset="webtoon_color",
        pages_count=3,
        work_dir=tmp_path,
        pacing_mode="lyrical",
    )
    counts = [len(p.panels) for p in manifest.pages]
    hooks = [p.page_turn_hook for p in manifest.pages]
    assert len(set(counts)) >= 2, f"expected varied panel counts across 3 lyrical pages, got {counts}"
    assert len(set(hooks)) == len(hooks), f"expected unique hooks per page, got {hooks}"
