"""Offline adversarial fixtures. Repository artwork, when present, is opened read-only."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from mangaflow_studio_core import models_catalog, panel_ops, pro_presets, style_lock
from mangaflow_studio_core.continuity_engine import audit_manifest_continuity
from mangaflow_studio_core.visual_qa_agent import (
    inspect_page_visual_consistency,
    inspect_panel_visual_consistency,
    inspect_project_visual_consistency,
    measure_panel_quality,
)


def _art(shirt: str = "#45588b") -> Image.Image:
    image = Image.new("RGB", (400, 320), "#bec7d1")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 224, 399, 319), fill="#787b82")
    draw.polygon([(0, 0), (70, 0), (148, 224), (0, 224)], fill="#655846")
    draw.ellipse((130, 40, 265, 172), fill="#ffddb6", outline="black", width=4)
    draw.pieslice((120, 20, 278, 176), 180, 362, fill="#342938")
    draw.ellipse((161, 112, 172, 122), fill="black")
    draw.ellipse((220, 112, 231, 122), fill="black")
    draw.rectangle((118, 169, 287, 316), fill=shirt, outline="black", width=5)
    return image


def _bubble(shape: str = "ellipse") -> Image.Image:
    image = _art()
    draw = ImageDraw.Draw(image)
    getattr(draw, shape)((15, 20, 182, 133), fill="white", outline="black", width=3)
    for x in range(54, 145, 15):
        for y in (56, 80):
            draw.rectangle((x, y, x + 9, y + 14), outline="black", width=2)
            draw.line((x + 3, y + 7, x + 9, y + 7), fill="black", width=2)
    return image


def _project(tmp_path: Path, *images: Image.Image, style: str = "full_color_anime") -> tuple[Path, dict]:
    path = tmp_path / "book"
    (path / "panels").mkdir(parents=True)
    panels = []
    for i, im in enumerate(images, start=1):
        filename = path / "panels" / f"p1_{i}.png"
        im.save(filename)
        panels.append({"id": filename.stem, "index_in_page": i, "page": 1,
                       "image_path": str(filename), "location_id": "room", "character_ids": []})
    manifest = {"project_id": path.name, "style": {"preset": style}, "characters": [],
                "pages": [{"page": 1, "panels": panels}]}
    _save(path, manifest)
    return path, manifest


def _save(path: Path, manifest: dict) -> None:
    (path / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")


def _inspect(path: Path, panel_id: str = "p1_1", **kwargs) -> dict:
    report = asyncio.run(inspect_panel_visual_consistency(
        session=None, projects_dir=path.parent, project_id=path.name, panel_id=panel_id,
        persist_qa=False, **kwargs,
    ))
    assert report["checks"] and report["metrics"]["deterministic_checks"]
    json.dumps(report, allow_nan=False)
    return report


def _codes(report: dict) -> set[str]:
    return {d["defect_type"] for d in report["defects"]}


def _assert_fatal(report: dict) -> None:
    assert not report["passed"] and report["score"] <= 15
    assert max(report["domain_scores"].values()) <= 15
    defect = next(d for d in report["defects"] if d["defect_type"] == "blank_or_low_entropy_panel")
    assert defect["priority"] == "P0" and defect["severity"] == "high"
    assert defect["repair_action"] == "full_rerender"
    assert defect["repair_strategy"] == "full_panel_rerender"


def test_white_page_fails_closed(tmp_path: Path) -> None:
    path, _ = _project(tmp_path, Image.new("RGB", (512, 512), "white"))
    report = _inspect(path)
    _assert_fatal(report)
    assert report["metrics"]["near_white_ratio"] == 1
    assert report["metrics"]["entropy"] == report["metrics"]["edge_density"] == 0


@pytest.mark.parametrize("color", ["black", "#c964db", "#a0aab9", "#ffffff00"])
def test_solid_and_transparent_frames(tmp_path: Path, color: str) -> None:
    path, _ = _project(tmp_path, Image.new("RGBA", (240, 320), color))
    _assert_fatal(_inspect(path))


def test_near_flat_noise_and_single_dot(tmp_path: Path) -> None:
    arr = np.random.default_rng(4).integers(126, 130, (400, 300), dtype=np.uint8)
    arr[40, 50] = 0
    path, _ = _project(tmp_path, Image.fromarray(arr))
    _assert_fatal(_inspect(path))


def test_broken_image_is_audited_even_in_style_lock(tmp_path: Path) -> None:
    path, _ = _project(tmp_path, _art())
    (path / "panels/p1_1.png").write_bytes(b"broken png")
    _assert_fatal(_inspect(path))
    audit = style_lock.audit_project_style_coherence(tmp_path, path.name)
    assert audit["summary"]["blank_or_low_entropy_panel_count"] == 1
    assert audit["panel_count"] == 1 and not audit["anchor_path"]


@pytest.mark.parametrize("style", ["monochrome_seinen", "shonen_action_ink", "bw_remaster_hd", "color_to_screentone"])
def test_monochrome_bleed_shared_across_reports(tmp_path: Path, style: str) -> None:
    path, manifest = _project(tmp_path, _art("blue"), style=style)
    report = _inspect(path)
    assert "monochrome_color_bleed" in _codes(report) and not report["passed"]
    assert report["metrics"]["chroma_ratio"] > 0.15
    assert all(report["domain_scores"][d] < 80 for d in ("scene_environment", "scene_lighting", "costume_props"))
    audit = style_lock.audit_project_style_coherence(tmp_path, path.name)
    assert audit["summary"]["monochrome_color_bleed_count"] == 1
    assert "monochrome_color_bleed" in audit["outliers"][0]["flags"]
    assert any(i["code"] == "CONTINUITY_MONOCHROME_COLOR_BLEED" for i in audit_manifest_continuity(manifest)["issues"])


def test_color_frontispiece_and_grayscale_ink_are_valid(tmp_path: Path) -> None:
    path, manifest = _project(tmp_path, _art(), _art().convert("1", dither=Image.Dither.NONE), style="monochrome_seinen")
    manifest["pages"][0]["color_mode_override"] = "full_color"
    _save(path, manifest)
    assert _inspect(path)["passed"]
    manifest["pages"][0].pop("color_mode_override")
    _save(path, manifest)
    assert "monochrome_color_bleed" not in _codes(_inspect(path, "p1_2"))
    assert _inspect(path, "p1_2")["metrics"]["low_information"] is False


@pytest.mark.parametrize("shape", ["ellipse", "rectangle"])
def test_baked_bubble_is_not_an_empty_highlight(tmp_path: Path, shape: str) -> None:
    path, _ = _project(tmp_path, _bubble(shape))
    report = _inspect(path)
    assert "ai_baked_text_or_bubble" in _codes(report)
    assert report["metrics"]["baked_text_score"] > 0.7
    assert {"speech bubble", "watermark", "japanese text"} <= set(report["negative_additions"])
    assert report["domain_scores"]["face_head"] < 80


def test_cover_lettering_clusters(tmp_path: Path) -> None:
    im = _art()
    draw = ImageDraw.Draw(im)
    draw.rectangle((0, 0, 399, 74), fill="white")
    draw.text((12, 5), "MANGA TITLE", font=ImageFont.load_default(size=52), fill="black")
    path, _ = _project(tmp_path, im)
    assert "ai_baked_text_or_bubble" in _codes(_inspect(path))


@pytest.mark.parametrize("ink", ["red", "blue", "green"])
def test_colored_corner_signature(tmp_path: Path, ink: str) -> None:
    im = _art()
    ImageDraw.Draw(im).text((286, 286), "W R0k. 12", fill=ink, font=ImageFont.load_default(size=22))
    path, _ = _project(tmp_path, im)
    result = _inspect(path)
    assert "corner_watermark_artifact" in _codes(result)
    assert result["metrics"]["watermark_corner"] == "右下"


def test_bright_disks_and_solid_corner_are_not_text(tmp_path: Path) -> None:
    im = _art()
    draw = ImageDraw.Draw(im)
    draw.ellipse((10, 10, 118, 98), fill="white", outline="black", width=4)
    draw.rectangle((322, 270, 399, 319), fill="red")
    path, _ = _project(tmp_path, im)
    report = _inspect(path)
    assert report["score"] >= 88 and report["passed"] and not report["defects"]
    assert report == _inspect(path)


@pytest.mark.parametrize("field", ["source_panel_path", "redraw_source_path", "source_crop"])
def test_redraw_structure_and_reference_control(tmp_path: Path, field: str) -> None:
    image = _art()
    path, manifest = _project(tmp_path, image)
    panel = manifest["pages"][0]["panels"][0]
    panel[field] = "original.png"
    _save(path, manifest)
    image.convert("L").save(path / "original.png")
    matched = _inspect(path)
    assert matched["metrics"]["source_corr"] > 0.98 and matched["score"] >= 88
    image.transpose(Image.Transpose.ROTATE_180).save(path / "original.png")
    mismatch = _inspect(path)
    assert "source_structure_mismatch" in _codes(mismatch)
    assert mismatch["score"] < 60 and not mismatch["passed"]
    audit = style_lock.audit_project_style_coherence(tmp_path, path.name)
    assert audit["summary"]["mean_source_corr"] == mismatch["metrics"]["source_corr"]
    assert audit["summary"]["source_structure_mismatch_count"] == 1


def test_registered_page_crop_and_unpaired_page(tmp_path: Path) -> None:
    path, m = _project(tmp_path, _art(), _art())
    sheet = Image.new("RGB", (800, 320), "white")
    sheet.paste(_art(), (400, 0))
    sheet.save(path / "sheet.png")
    page = m["pages"][0]
    page["source_manga_page_path"] = "sheet.png"
    page["panels"][0]["source_crop"] = [0.5, 0, 1, 1]
    _save(path, m)
    assert _inspect(path)["metrics"]["source_corr"] >= 0.99
    unpaired = _inspect(path, "p1_2")
    assert unpaired["metrics"]["source_corr"] is None
    assert any(c["status"] == "skipped" for c in unpaired["checks"])


def test_empty_reports_never_default_to_perfect(tmp_path: Path) -> None:
    path, _ = _project(tmp_path)
    args = {"session": None, "projects_dir": tmp_path, "project_id": path.name, "persist_qa": False}
    for report in (asyncio.run(inspect_page_visual_consistency(**args, page=1)),
                   asyncio.run(inspect_project_visual_consistency(**args))):
        assert not report["passed"] and report["score"] == 0
        assert report["checks"][0]["status"] == "skipped"


def test_adjacent_clone_with_small_color_change_and_relative_paths(tmp_path: Path) -> None:
    path, m = _project(tmp_path, _art(), _art("#47588f"), _art().transpose(Image.Transpose.FLIP_TOP_BOTTOM))
    for panel in m["pages"][0]["panels"]:
        panel["image_path"] = f"panels/{panel['id']}.png"
    warnings = audit_manifest_continuity(m, project_dir=path)["issues"]
    assert [i["panel_id"] for i in warnings if i["code"] == "CONTINUITY_PANEL_CLONE_RISK"] == ["p1_2"]


def test_cloned_sources_across_different_renderings(tmp_path: Path) -> None:
    path, m = _project(tmp_path, _art(), _art().transpose(Image.Transpose.ROTATE_180))
    for i, p in enumerate(m["pages"][0]["panels"]):
        p["redraw_source_path"] = f"source_{i}.png"
        _art().save(path / p["redraw_source_path"])
    warnings = audit_manifest_continuity(m)["issues"]
    assert any(i["code"] == "CONTINUITY_PANEL_CLONE_RISK" and "源裁切图" in i["detail"] for i in warnings)


def test_cross_page_outfit_world_and_declared_scene_change(tmp_path: Path) -> None:
    _, m = _project(tmp_path, _art("red"), _art("blue"))
    first, second = m["pages"][0]["panels"]
    first.update(character_ids=["hero"], prompt_natural="red jacket, medieval palace")
    second.update(character_ids=["hero"], prompt_natural="blue jacket, futuristic city", page=2)
    m["pages"] = [{"page": 1, "panels": [first]}, {"page": 2, "panels": [second]}]
    issues = audit_manifest_continuity(m)["issues"]
    assert {"CONTINUITY_COSTUME_COLOR_DRIFT", "CONTINUITY_SCENE_WORLD_DRIFT"} <= {i["code"] for i in issues}
    second["beat_summary"] = "次日换衣后前往另一座城"
    assert not audit_manifest_continuity(m)["issues"]
    second["beat_summary"] = ""
    second["prompt_natural"] = first["prompt_natural"] = ""
    assert any("躯干" in issue["detail"] for issue in audit_manifest_continuity(m)["issues"])


def test_master_anchor_excludes_defects_and_preserves_manual_pin(tmp_path: Path) -> None:
    clean = _art().convert("L")
    path, _ = _project(tmp_path, Image.new("L", (300, 500), 255), _bubble().convert("L"),
                       _art("red"), clean, style="monochrome_seinen")
    assert style_lock.ensure_project_style_anchor(tmp_path, path.name)["master_style_anchor_path"] == "panels/p1_4.png"
    locked = style_lock.get_project_style_lock(tmp_path, path.name)
    assert [a["panel_id"] for a in locked["candidate_anchors"] if a["eligible"]] == ["p1_4"]
    style_lock.update_project_style_lock(tmp_path, path.name, {"master_style_anchor_path": "p1_3"})
    assert style_lock.ensure_project_style_anchor(tmp_path, path.name)["master_style_anchor_path"] == "panels/p1_3.png"


def test_invalid_book_does_not_pin_unsafe_anchor(tmp_path: Path) -> None:
    path, _ = _project(tmp_path, _bubble(), Image.new("RGB", (400, 250), "#4488aa"))
    assert not style_lock.ensure_project_style_anchor(tmp_path, path.name)["master_style_anchor_path"]
    assert not (path / "workbench_meta.json").exists()


def test_style_anchor_filters_failed_qa_and_uses_qa_score(tmp_path: Path) -> None:
    path, _ = _project(tmp_path, _art(), _art("#d47a54"))
    (path / "workbench_meta.json").write_text(
        json.dumps({"panels": {
            "p1_1": {"qa_score": 60, "qa_passed": False},
            "p1_2": {"qa_score": 92, "qa_passed": True},
        }}),
        encoding="utf-8",
    )
    locked = style_lock.get_project_style_lock(tmp_path, path.name)
    eligible = [c["panel_id"] for c in locked["candidate_anchors"] if c["eligible"]]
    assert eligible == ["p1_2"]
    assert style_lock.ensure_project_style_anchor(tmp_path, path.name)["master_style_anchor_path"] == "panels/p1_2.png"


def test_pro_preset_resolves_cached_comfyui_lora_filename(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "mangaflow_studio_core.lora_hub.scan_installed_loras",
        lambda: {"moss-image-anime-lora-comfyui.safetensors": r"MOSS\Style\MOSS-Image-Anime-LoRA-ComfyUI.safetensors"},
    )
    resolved, skipped = pro_presets._resolve_preset_loras_against_local_comfyui({
        "loras": [{"name": r"MOSS\Style\MOSS-Image-Anime-LoRA.safetensors", "strength": 0.4}]
    })
    assert skipped == []
    assert resolved["loras"][0]["name"].replace("\\", "/") == "MOSS/Style/MOSS-Image-Anime-LoRA-ComfyUI.safetensors"


def test_color_project_never_reports_color_bleed_in_style_audit(tmp_path: Path) -> None:
    path, _ = _project(tmp_path, _art("#d47a54"), _art("#4c88d1"), style="full_color_anime")
    audit = style_lock.audit_project_style_coherence(tmp_path, path.name)
    assert audit["summary"]["color_bleed_count"] == 0
    assert audit["summary"]["monochrome_color_bleed_count"] == 0


def test_visual_qa_deducts_style_lock_p0_drift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path, _ = _project(tmp_path, _art())

    def fake_style_audit(*_args, **_kwargs) -> dict:
        return {"outliers": [{
            "panel_id": "p1_1", "severity": "P0", "drift_sigma": 3.54,
            "flags": ["airbrush_otome_drift"],
        }]}

    monkeypatch.setattr(style_lock, "audit_project_style_coherence", fake_style_audit)
    report = asyncio.run(inspect_page_visual_consistency(
        session=None, projects_dir=tmp_path, project_id=path.name, page=1, persist_qa=False,
    ))
    assert report["score"] < 100
    assert any(d["defect_type"] == "style_drift" for d in report["defects"])
    assert any("画风离群" in d["description"] for d in report["defects"])


def test_corner_stamp_cleaner_removes_outer_frame_and_keeps_subject_area(tmp_path: Path) -> None:
    image = Image.new("RGB", (400, 320), "#bfc7d0")
    draw = ImageDraw.Draw(image)
    draw.rectangle((280, 242, 395, 315), outline="black", width=7)
    draw.text((300, 260), "漢化", fill="black")
    draw.rectangle((90, 90, 220, 280), fill="#7d8b9a")
    source = tmp_path / "stamp.png"
    image.save(source)
    with Image.open(__import__("io").BytesIO(panel_ops.clean_redraw_source(source))) as cleaned:
        assert cleaned.getpixel((282, 245)) != (0, 0, 0)
        assert cleaned.getpixel((150, 150)) == image.getpixel((150, 150))


def test_workspace_discovery_hides_docs_and_review_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(models_catalog, "WORKSPACE_ROOT", tmp_path)
    for name in ("ReadMe.zh-CN.md", "AGENTS.md", "HANDOFF_qa.MD", "handoff.md", "CONTRIBUTING.md",
                 "Changelog.txt", "license-GPL.txt", "TRIAL_REPORT.md", "CLAUDE.md", "requirements-dev.txt",
                 "夏天的故事.md", "story.txt", "volume.cbz"):
        (tmp_path / name).touch()
    for folder in ("mangaflow-REVIEW", "_codex_blackbox_trial", "MangaFlowStudio", "Team Aurora"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "sample.png").touch()
    inventory = models_catalog.discover_workspace_sources()
    assert {n["name"] for n in inventory["novels"]} == {"夏天的故事.md", "story.txt"}
    assert {Path(n["path"]).name for n in inventory["comics"]} == {"volume.cbz", "Team Aurora"}


_OUTPUT = Path(__file__).resolve().parents[2] / "mangaflow_outputs"


@pytest.mark.parametrize(("book", "pid"), [
    ("circuit_love_v2_commercial", "p1_1"), ("opm_ch1_redraw_commercial", "p4_1"),
])
def test_commercial_images_when_available(book: str, pid: str) -> None:
    path = _OUTPUT / book
    if not (path / "panels" / f"{pid}.png").exists():
        pytest.skip("Optional local calibration artwork")
    report = _inspect(path, pid)
    assert report["passed"] and report["score"] >= 88
    if book.startswith("circuit"):
        with Image.open(path / "pages/page_01.png") as page:
            assert not measure_panel_quality(page.convert("RGB"), composed_page=True)["defects"]


@pytest.mark.parametrize(("book", "pid", "code"), [
    ("一拳超人_黑盒试产_1226_1339", "p1_1", "source_structure_mismatch"),
    ("一拳超人_黑盒试产_1226_1339", "p2_1", "source_structure_mismatch"),
    ("微微一笑很倾城_黑盒试产_1226_1343", "p1_1", "ai_baked_text_or_bubble"),
    ("Team_Aurora_黑盒试产_1B_1226_1354", "p1_3", "ai_baked_text_or_bubble"),
    ("Team_Aurora_黑盒试产_1B_1226_1354", "p1_4", "corner_watermark_artifact"),
])
def test_blackbox_images_when_available(book: str, pid: str, code: str) -> None:
    path = _OUTPUT / book
    if not (path / "panels" / f"{pid}.png").exists():
        pytest.skip("Optional local calibration artwork")
    report = _inspect(path, pid)
    assert not report["passed"] and code in _codes(report)
