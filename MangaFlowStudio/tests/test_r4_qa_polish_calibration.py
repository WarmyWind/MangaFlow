"""R4 Honest QA/Style-Lock Calibration, Commercial Polish & Shared Contract Unit Tests.

Verifies BOTH:
  - False-positive fixes (continuous red speedlines in corners, night-sky shadow area vs ink lines,
    cross-scene day/night cuts, B&W Gothic spires, non-human purple alien skin, dark-scene BiRefNet
    mid-alpha noise, sunset ambient white-balance).
  - Strict anti-gaming & false-negative catches (white-on-dark baked katakana, real baked caption
    boxes, real colored corner watermarks, real highlight washout, real source mismatch, real
    human bronze skin drift, real airbrushed otome drift).
  - Deterministic `commercial_polish.py` (filmic highlight roll-off, ink-exact protection,
    monochrome calibration, idempotency, byte-identical revert).
  - Locked Shared Contracts #1/#2/#3 (`polish_project_panels`, `ensure_project_style_anchor`,
    `select_cast_compatible_style_anchor`, `evaluate_panel_candidate`, `diagnose_project_for_repair`).
  - Compositor headroom-preserving crop (`smart_cover_crop_resize`) & web-novel postscript cleanup.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from mangaflow_studio_core import commercial_polish, lettering_export, offline_planner, style_lock, visual_qa_agent

_OUTPUTS = Path(__file__).resolve().parents[2] / "mangaflow_outputs"


def _make_cel_panel(
    bg_rgb: tuple[int, int, int],
    *,
    w: int = 384,
    h: int = 288,
    accent_rgb: tuple[int, int, int] = (242, 218, 198),
) -> Image.Image:
    im = Image.new("RGB", (w, h), bg_rgb)
    dr = ImageDraw.Draw(im)
    dr.rectangle((36, 36, w // 2 - 12, h - 36), fill=(min(255, bg_rgb[0] + 24), min(255, bg_rgb[1] + 18), bg_rgb[2]), outline=(10, 10, 12), width=4)
    dr.ellipse((w // 2 + 12, 48, w - 36, h - 48), fill=accent_rgb, outline=(10, 10, 12), width=4)
    dr.rectangle((w // 2 + 34, 72, w // 2 + 64, 100), fill=(254, 254, 255))
    return im


def _make_airbrush_panel(w: int = 384, h: int = 288) -> Image.Image:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.clip(135 + 60 * np.sin(xx * 0.12) + 45 * np.cos(yy * 0.10), 0, 255)
    g = np.clip(125 + 55 * np.sin(xx * 0.12 + 0.3) + 40 * np.cos(yy * 0.10), 0, 255)
    b = np.clip(148 + 52 * np.sin(xx * 0.12 + 0.6) + 38 * np.cos(yy * 0.10), 0, 255)
    return Image.fromarray(np.stack([r, g, b], axis=-1).astype(np.uint8), mode="RGB")


def _write_mini_project(
    tmp_path: Path,
    name: str,
    panels_spec: list[tuple[str, int, str, list[str], Image.Image]],
    *,
    style_preset: str = "full_color_anime",
) -> Path:
    pdir = tmp_path / name
    (pdir / "panels").mkdir(parents=True, exist_ok=True)
    pages_map: dict[int, list[dict]] = {}
    for idx, (pid, pg_num, loc_id, cids, im) in enumerate(panels_spec, start=1):
        img_p = pdir / "panels" / f"{pid}.png"
        im.save(img_p, "PNG")
        pages_map.setdefault(pg_num, []).append({
            "id": pid,
            "page": pg_num,
            "index_in_page": idx,
            "role": "medium",
            "location_id": loc_id,
            "character_ids": cids,
            "rect": [44, 44, 560, 420],
            "image_path": str(img_p),
            "negative_prompt": "realistic, photo, 3d render, oil painting, western comic, semi-realistic, blurred, bad hands, extra fingers, text, watermark, speech bubble, airbrushed, otome male, feminine face, girlish face, bishoujo, lipstick, glossy lips, translucent, ghost",
        })
    manifest = {
        "project_id": name,
        "title": name,
        "mode": "novel2manga",
        "style": {"preset": style_preset, "page_width": 1240, "page_height": 1754, "color_mode": "monochrome" if "mono" in style_preset or "ink" in style_preset else "full_color"},
        "characters": [
            {"id": "c1", "name": "男主", "gender_tag": "1boy"},
            {"id": "c2", "name": "女主", "gender_tag": "1girl"},
        ],
        "locations": [{"id": "loc_night", "name": "夜宿舍"}, {"id": "loc_day", "name": "阳光庭院"}],
        "pages": [{"page": p, "panels": pnls} for p, pnls in sorted(pages_map.items())],
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return pdir


# ---------------------------------------------------------------------------
# 1. Honest Calibration Tests (FP Fixes + Strict FN/TP Anti-Gaming Guards)
# ---------------------------------------------------------------------------

def test_corner_detector_rejects_continuous_red_speedlines_and_keeps_real_stamps() -> None:
    # Continuous vivid red action sleeve/speedlines sweeping from center into bottom-left corner
    im_speed = _make_cel_panel((220, 195, 165), w=480, h=360)
    dr = ImageDraw.Draw(im_speed)
    for k in range(14):
        dr.line([(0, 290 + k * 5), (260, 210 + k * 6)], fill=(235, 32, 24), width=3)
    sc_speed, _, _ = visual_qa_agent._corner_score_detailed(np.asarray(im_speed))
    assert sc_speed == 0.0, f"Continuous red speedlines should NOT trigger corner_watermark_artifact, got {sc_speed}"

    # Real isolated colored corner watermark stamp MUST still trigger + return localized bbox_norm!
    im_stamp = _make_cel_panel((185, 192, 200), w=480, h=360)
    ImageDraw.Draw(im_stamp).text((352, 322), "SCAN 2026", fill="red", font=ImageFont.load_default(size=22))
    sc_stamp, corner, bbox = visual_qa_agent._corner_score_detailed(np.asarray(im_stamp))
    assert sc_stamp >= 0.90 and corner == "右下" and bbox is not None
    assert bbox[0] >= 0.65 and bbox[1] >= 0.75


def test_white_on_dark_baked_text_caught_while_clean_night_scene_passes() -> None:
    # Synthetic dark-navy night sky with razor-sharp white baked katakana/SFX across top band
    im_baked = _make_cel_panel((18, 28, 52), w=512, h=512)
    dr = ImageDraw.Draw(im_baked)
    dr.rectangle((0, 0, 511, 180), fill=(16, 26, 50))
    dr.text((130, 32), "SUU DARYA!!", fill=(252, 252, 255), font=ImageFont.load_default(size=34))
    rgb = np.asarray(im_baked)
    gray = np.asarray(im_baked.convert("L"))
    sc, clue, bbox = visual_qa_agent._lettering_score_detailed(gray, rgb, monochrome=False)
    assert sc >= 0.85, f"White-on-dark baked text MUST be caught! got score={sc}"
    assert bbox is not None and bbox[1] < 0.30 and "白" in clue

    # Clean dark night sky with a soft glowing moon/lamp halo must NOT false-fire!
    im_clean = _make_cel_panel((18, 28, 52), w=512, h=512)
    dr2 = ImageDraw.Draw(im_clean)
    dr2.rectangle((0, 0, 511, 180), fill=(16, 26, 50))
    dr2.ellipse((210, 35, 290, 115), fill=(165, 180, 210))
    dr2.ellipse((225, 50, 275, 100), fill=(248, 250, 255))
    sc_clean, _, _ = visual_qa_agent._lettering_score_detailed(np.asarray(im_clean.convert("L")), np.asarray(im_clean), monochrome=False)
    assert sc_clean == 0.0, f"Clean night scene false-triggered lettering_score={sc_clean}"


def test_cross_scene_day_night_cuts_do_not_penalize_rendering_medium_coherence(tmp_path: Path) -> None:
    # Same crisp 2D cel style across night dorm (`loc_night`) and sunlit courtyard (`loc_day`)
    pdir = _write_mini_project(
        tmp_path,
        "day_night_cel",
        [
            ("p1_1", 1, "loc_night", ["c1"], _make_cel_panel((22, 28, 44))),
            ("p1_2", 1, "loc_night", ["c2"], _make_cel_panel((28, 34, 52))),
            ("p1_3", 1, "loc_day", ["c2"], _make_cel_panel((195, 210, 224))),
            ("p1_4", 1, "loc_day", ["c1"], _make_cel_panel((205, 214, 198))),
        ],
    )
    audit = style_lock.audit_project_style_coherence(tmp_path, pdir.name)
    assert audit["summary"]["p0_count"] == 0, audit["outliers"]
    assert audit["coherence_score"] >= 90.0, f"Legitimate day↔night crisp cel book should score >=90, got {audit['coherence_score']}"

    # Adding an airbrushed painterly outlier MUST still drop coherence and flag airbrush_otome_drift!
    _make_airbrush_panel().save(pdir / "panels" / "p1_4.png", "PNG")
    audit_bad = style_lock.audit_project_style_coherence(tmp_path, pdir.name)
    by_id = {o["panel_id"]: o for o in audit_bad["outliers"]}
    assert "p1_4" in by_id and "airbrush_otome_drift" in by_id["p1_4"]["flags"]
    assert audit_bad["coherence_score"] < 85.0


def test_dark_scene_mid_alpha_does_not_false_trigger_translucency_bleed() -> None:
    dark_im = _make_cel_panel((18, 22, 34), w=320, h=240, accent_rgb=(44, 50, 68))
    noisy_alpha = np.full((240, 320), 120, dtype=np.uint8)
    res_dark = style_lock.measure_foreground_translucency_bleed(dark_im, noisy_alpha)
    assert res_dark["has_translucency_bleed"] is False, res_dark

    # Bright backlit ghostly white panel MUST still trigger!
    ghost_im = Image.new("RGB", (320, 240), (248, 242, 212))
    res_ghost = style_lock.measure_foreground_translucency_bleed(ghost_im, noisy_alpha)
    assert res_ghost["has_translucency_bleed"] is True, res_ghost


def test_non_human_purple_skin_skipped_and_sunset_ambient_adapted() -> None:
    # Non-human purple alien ref + fiery orange fireball background -> MUST skip human warm-skin realism check!
    purple_ref = Image.new("RGB", (240, 240), (250, 250, 250))
    ImageDraw.Draw(purple_ref).ellipse((60, 40, 180, 180), fill=(156, 84, 178))
    fire_panel = _make_airbrush_panel(320, 240)
    # Paint fiery orange glow + purple face
    dr = ImageDraw.Draw(fire_panel)
    dr.rectangle((0, 0, 319, 239), fill=(210, 128, 62))
    dr.ellipse((90, 40, 230, 190), fill=(152, 80, 174), outline="black", width=4)
    res_alien = visual_qa_agent.measure_style_and_skin_consistency(fire_panel, purple_ref)
    assert res_alien["valid"] is False and res_alien["has_style_realism_drift"] is False

    # Human fair skin ref vs warm golden-sunset lit face -> ambient adaptation prevents mild sunset false positive
    human_ref = Image.new("RGB", (240, 240), (250, 250, 250))
    ImageDraw.Draw(human_ref).ellipse((50, 30, 190, 190), fill=(246, 224, 206))
    sunset_panel = Image.new("RGB", (320, 240), (225, 132, 68))  # strong orange sunset backdrop
    ImageDraw.Draw(sunset_panel).ellipse((100, 50, 220, 190), fill=(238, 194, 162), outline="black", width=3)
    res_sun = visual_qa_agent.measure_style_and_skin_consistency(sunset_panel, human_ref)
    assert res_sun["has_skin_tone_drift"] is False, res_sun


# ---------------------------------------------------------------------------
# 2. Real-Work Pixel Regression Checks (Read-Only on Safe Outputs, Zero Aurora!)
# ---------------------------------------------------------------------------

def test_real_safe_artwork_fp_and_fn_calibrations() -> None:
    # FP 1: r3_final_weiwei_v3/p2_5 red hanfu speedlines -> NOT corner_watermark_artifact
    p25 = _OUTPUTS / "r3_final_weiwei_v3" / "panels" / "p2_5.png"
    if p25.is_file():
        im = visual_qa_agent.load_qa_image(p25)
        assert im is not None
        q = visual_qa_agent.measure_panel_quality(im)
        assert not any(d["defect_type"] == "corner_watermark_artifact" for d in q["defects"])

    # FP 2: v2_final_menglong/p1_4 crisp B&W Gothic spires -> NOT ai_baked_text_or_bubble
    p14 = _OUTPUTS / "v2_final_menglong" / "panels" / "p1_4.png"
    if p14.is_file():
        im = visual_qa_agent.load_qa_image(p14)
        assert im is not None
        q = visual_qa_agent.measure_panel_quality(im, manifest={"style": {"preset": "shonen_action_ink"}})
        assert not any(d["defect_type"] == "ai_baked_text_or_bubble" for d in q["defects"])

    # FN Caught (Anti-Gaming!): weiwei_moss/p2_4 white katakana on dark navy sky -> MUST BE CAUGHT!
    p24_moss = _OUTPUTS / "weiwei_moss" / "panels" / "p2_4.png"
    if p24_moss.is_file():
        im = visual_qa_agent.load_qa_image(p24_moss)
        assert im is not None
        q = visual_qa_agent.measure_panel_quality(im)
        assert any(d["defect_type"] == "ai_baked_text_or_bubble" for d in q["defects"]), q["metrics"]

    # TP Preserved (Anti-Gaming!): r3_final_opm_v3/p1_2 real baked text & washout -> MUST STAY CAUGHT!
    opm12 = _OUTPUTS / "r3_final_opm_v3" / "panels" / "p1_2.png"
    if opm12.is_file():
        im = visual_qa_agent.load_qa_image(opm12)
        assert im is not None
        q = visual_qa_agent.measure_panel_quality(im)
        assert any(d["defect_type"] == "ai_baked_text_or_bubble" for d in q["defects"])


# ---------------------------------------------------------------------------
# 3. Deterministic Commercial Polish & Locked Shared Contracts #1/#2/#3
# ---------------------------------------------------------------------------

def test_commercial_polish_rolloff_ink_preservation_idempotency_and_revert(tmp_path: Path) -> None:
    # Panel 1: clean cel; Panel 2: mildly washed-out bright highlights (L*>94) with black G-pen ink lines
    p1 = _make_cel_panel((150, 165, 190))
    p2 = _make_cel_panel((244, 246, 248))
    pdir = _write_mini_project(
        tmp_path,
        "polish_demo",
        [
            ("p1_1", 1, "loc_day", [], p1),
            ("p1_2", 1, "loc_day", ["c1"], p2),
        ],
    )
    p2_path = pdir / "panels" / "p1_2.png"
    orig_bytes = p2_path.read_bytes()
    orig_fp = style_lock.compute_image_style_fingerprint(p2_path)

    # First polish run
    res1 = commercial_polish.polish_project_panels(tmp_path, pdir.name, harmonize_strength=0.28, recompose=False)
    assert res1["ok"] is True and res1["panels_processed"] == 2 and res1["has_backup"] is True
    polished_bytes_1 = p2_path.read_bytes()
    pol_fp = style_lock.compute_image_style_fingerprint(p2_path)
    assert pol_fp["highlight_wash"] <= orig_fp["highlight_wash"], (orig_fp["highlight_wash"], pol_fp["highlight_wash"])

    # Second polish run must be idempotent (starts from pristine backup, never double-cooks!)
    res2 = commercial_polish.polish_project_panels(tmp_path, pdir.name, harmonize_strength=0.28, recompose=False)
    assert res2["ok"] is True
    assert p2_path.read_bytes() == polished_bytes_1

    # Revert restores exact original bytes!
    rev = commercial_polish.polish_project_panels(tmp_path, pdir.name, revert=True, recompose=False)
    assert rev["ok"] is True and rev["reverted"] is True
    assert p2_path.read_bytes() == orig_bytes


def test_locked_contracts_anchor_candidate_eval_and_diagnose_for_repair(tmp_path: Path) -> None:
    # Build project with 2-char panel p1_1, 0-char clean scenery p1_2, and baked-text outlier p1_3
    im_clean = _make_cel_panel((140, 158, 186))
    im_baked = _make_cel_panel((140, 158, 186))
    dr = ImageDraw.Draw(im_baked)
    dr.ellipse((20, 20, 175, 125), fill="white", outline="black", width=3)
    for x in range(52, 142, 14):
        for y in (52, 76):
            dr.rectangle((x, y, x + 9, y + 14), outline="black", width=2)
            dr.line((x + 2, y + 7, x + 9, y + 7), fill="black", width=2)

    pdir = _write_mini_project(
        tmp_path,
        "contract_demo",
        [
            ("p1_1", 1, "loc_day", ["c1", "c2"], im_clean),
            ("p1_2", 1, "loc_day", [], im_clean),
            ("p1_3", 1, "loc_day", ["c1"], im_baked),
        ],
    )
    # Contract #2: ensure_project_style_anchor(prefer_low_cast=True) selects 0-char p1_2 over 2-char p1_1!
    sb = style_lock.ensure_project_style_anchor(tmp_path, pdir.name, prefer_low_cast=True, refresh_if_better=True)
    assert sb["master_style_anchor_path"] == "panels/p1_2.png"

    # Contract #2b: select_cast_compatible_style_anchor falls back to 0-char ref_loc_*.png when pinned multi-char anchor is blocked!
    (pdir / "references").mkdir(exist_ok=True)
    _make_cel_panel((145, 160, 188), w=256, h=256).save(pdir / "references" / "ref_loc_1_establishing.png", "PNG")
    # Pin p1_1 ([c1, c2]) manually and exclude p1_2 so fallback reaches ref_loc_1_establishing.png for solo [c1]
    manifest = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
    manifest["pages"][0]["panels"] = [p for p in manifest["pages"][0]["panels"] if p["id"] != "p1_2"]
    manifest.setdefault("style", {})["style_reference_paths"] = []
    fb = style_lock.select_cast_compatible_style_anchor(
        pdir, manifest, {"master_style_anchor_path": "panels/p1_1.png", "style_signature": sb["style_signature"]}, ["c1"], exclude_panel_id="p1_3",
    )
    assert fb["fallback_used"] is True and fb["rel_path"] == "references/ref_loc_1_establishing.png"

    # Contract #3a: evaluate_panel_candidate scores clean candidate strictly higher than baked-text candidate
    pg = manifest["pages"][0]
    pnl_bad = next(p for p in pg["panels"] if p["id"] == "p1_3")
    ev_bad = visual_qa_agent.evaluate_panel_candidate(im_baked, pdir=pdir, manifest=manifest, page=pg, panel=pnl_bad, anchor_signature=sb["style_signature"])
    ev_good = visual_qa_agent.evaluate_panel_candidate(im_clean, pdir=pdir, manifest=manifest, page=pg, panel=pnl_bad, anchor_signature=sb["style_signature"])
    assert ev_bad["passed"] is False and ev_bad["repair_route"] in ("localized_inpaint", "full_panel_rerender")
    assert ev_good["passed"] is True and ev_good["composite_score"] > ev_bad["composite_score"] + 15.0

    # Contract #3b: diagnose_project_for_repair works synchronously (even inside an active asyncio loop!)
    async def _call_inside_loop() -> dict:
        return visual_qa_agent.diagnose_project_for_repair(tmp_path, pdir.name, target_score=90.0)

    diag = asyncio.run(_call_inside_loop())
    assert diag["ready_for_release"] is False
    assert diag["anchor_panel_id"] == "p1_2"
    assert any(pp["panel_id"] == "p1_3" and pp["repair_route"] in ("localized_inpaint", "full_panel_rerender") for pp in diag["panel_plans"])
    assert "vqa_report" in diag and "style_audit" in diag


# ---------------------------------------------------------------------------
# 4. Compositor Headroom Preservation & Web-Novel Postscript / World Cleanup
# ---------------------------------------------------------------------------

def test_render_scene_page_preserves_top_headroom_for_wide_strip(tmp_path: Path) -> None:
    """Regression for r3_final_weiwei_v3/p1_3 decapitation: square portrait pasted into 2.5:1 strip keeps top head."""
    from mangaflow_studio_core.project_service import resolve_project_asset

    pdir = tmp_path / "headroom"
    (pdir / "panels").mkdir(parents=True)
    # 500x500 square portrait: bright red crown/head marker in upper band (y=60..140), blue torso below (y=220..480)
    im = Image.new("RGB", (500, 500), (220, 225, 232))
    dr = ImageDraw.Draw(im)
    dr.ellipse((190, 55, 310, 175), fill=(230, 45, 45), outline="black", width=4)  # Head in upper band!
    dr.rectangle((160, 210, 340, 480), fill=(35, 65, 165), outline="black", width=4)  # Torso below
    art_p = pdir / "panels" / "p1_1.png"
    im.save(art_p, "PNG")

    scene = {
        "canvas_width": 1240,
        "canvas_height": 600,
        "border_width": 4,
        "panels": [{"id": "p1_1", "index_in_page": 1, "role": "medium", "rect": [44, 44, 1152, 460], "image_path": str(art_p)}],
        "bubbles": [],
    }
    page_img = lettering_export.render_scene_page_image(pdir, {"panels": scene["panels"]}, scene, {"page_width": 1240, "page_height": 600}, resolve_project_asset)
    # Red head pixels MUST be visible inside the composed wide strip (blind center-crop would have chopped them off!)
    crop_arr = np.asarray(page_img.crop((44, 44, 1196, 504)))
    red_px = int(((crop_arr[..., 0] > 190) & (crop_arr[..., 1] < 80) & (crop_arr[..., 2] < 80)).sum())
    assert red_px > 500, f"Head was chopped off in wide strip crop! red_px={red_px}"


def test_web_novel_postscript_stripped_and_excerpt_balanced() -> None:
    dirty = (
        "“微微，我们离婚吧。”真水无香说道。\n"
        "作者有话要说：\n"
        "今天刚写，冲动的发了，其实是杉杉同学的情节启发了我，嘿嘿。\n"
        "微微一笑很倾城 微微抢亲\n"
        "晚上八点整。红衣女侠背着大刀威风凛凛地站在长安城门前。"
    )
    cleaned = lettering_export.clean_web_novel_text(dirty)
    assert "杉杉同学" not in cleaned
    assert "今天刚写" not in cleaned
    assert "微微，我们离婚吧" in cleaned
    assert "红衣女侠" in cleaned

    # Excerpt must never leave a dangling unmatched parenthesis like `（旅……`
    ex = offline_planner._lettering_excerpt("他低头看着终端屏幕（旅程才刚刚开始呢", 10)
    assert not ex.endswith("（……") and ex.count("（") == ex.count("）")


# ---------------------------------------------------------------------------
# 5. Phase 4 Targeted Regressions (Window/Collar FP, 3-Person Bubbles, Seq Ch1)
# ---------------------------------------------------------------------------

def test_phase4_window_grid_collar_fp_and_six_anti_gaming_sentinels() -> None:
    # Synthetic dark skyscraper window grid (1 solid slab + 1px flecks, dark wall above/below) -> MUST NOT fire!
    im_win = Image.new("RGB", (512, 300), (245, 245, 248))
    dr = ImageDraw.Draw(im_win)
    dr.rectangle((390, 20, 511, 130), fill=(48, 52, 62))
    for wx in range(404, 504, 14):
        dr.rectangle((wx, 56, wx + 8, 66), fill=(242, 240, 232))
    sc_win, _, _ = visual_qa_agent._lettering_score_detailed(np.asarray(im_win.convert("L")), np.asarray(im_win), monochrome=False)
    assert sc_win == 0.0, f"Dark skyscraper window grid false-fired lettering_score={sc_win}"

    # Synthetic B&W collar slab + hair shading (one 80px wide slab + tiny flecks) -> MUST NOT fire!
    im_col = Image.new("RGB", (512, 445), (250, 250, 250))
    dr2 = ImageDraw.Draw(im_col)
    dr2.rectangle((0, 300, 82, 345), fill=(18, 18, 18))
    for lx in (92, 108, 120):
        dr2.line([(lx, 306), (lx + 2, 336)], fill=(20, 20, 20), width=2)
    sc_col, _, _ = visual_qa_agent._lettering_score_detailed(np.asarray(im_col.convert("L")), np.asarray(im_col), monochrome=True)
    assert sc_col == 0.0, f"B&W collar slab false-fired lettering_score={sc_col}"

    # Real R4 benchmark panels (read-only when present)
    mobi_p11 = _OUTPUTS / "r4_accept_opm_mobi" / "panels" / "p1_1.png"
    if mobi_p11.is_file():
        im = visual_qa_agent.load_qa_image(mobi_p11)
        assert im is not None
        q = visual_qa_agent.measure_panel_quality(im)
        assert not any(d["defect_type"] == "ai_baked_text_or_bubble" for d in q["defects"]), q["metrics"]

    ml_v1 = _OUTPUTS / "r4_accept_menglong" / "history" / "p2_3" / "v001.png"
    if ml_v1.is_file():
        im = visual_qa_agent.load_qa_image(ml_v1)
        assert im is not None
        q = visual_qa_agent.measure_panel_quality(im, manifest={"style": {"preset": "shonen_action_ink"}})
        assert not any(d["defect_type"] == "ai_baked_text_or_bubble" for d in q["defects"]), q["metrics"]

    # All 6 Anti-Gaming Sentinels (3 TP/FN MUST flag, 3 FP MUST clear)
    for rel_tp in ("r3_final_opm_v3/panels/p1_2.png", "r3_final_opm_v3/panels/p2_2.png", "r3_final_opm_v3/panels/p2_4.png", "weiwei_moss/panels/p2_4.png"):
        tp_p = _OUTPUTS / rel_tp
        if tp_p.is_file():
            im = visual_qa_agent.load_qa_image(tp_p)
            assert im is not None
            q = visual_qa_agent.measure_panel_quality(im)
            assert any(d["defect_type"] == "ai_baked_text_or_bubble" for d in q["defects"]), f"Sentinel TP/FN missed: {rel_tp}"

    v2_opm = _OUTPUTS / "v2_final_opm"
    if (v2_opm / "manifest.json").is_file():
        rep = asyncio.run(visual_qa_agent.inspect_panel_visual_consistency(
            session=None, projects_dir=_OUTPUTS, project_id="v2_final_opm", panel_id="p1_5", persist_qa=False,
        ))
        assert any(d["defect_type"] == "source_structure_mismatch" for d in rep["defects"])

    opm_comm = _OUTPUTS / "opm_ch1_redraw_commercial"
    if (opm_comm / "panels" / "p2_2.png").is_file():
        rep = asyncio.run(visual_qa_agent.inspect_panel_visual_consistency(
            session=None, projects_dir=_OUTPUTS, project_id="opm_ch1_redraw_commercial", panel_id="p2_2", persist_qa=False,
        ))
        assert not any(d["defect_type"] == "style_realism_drift" for d in rep["defects"])


def test_phase4_three_person_group_shot_avoids_center_forehead() -> None:
    from mangaflow.core.models import BubbleKind, PanelRole, PanelSpec, ReadingDirection, TextOverlay
    from mangaflow.postprocess.lettering_placer import _infer_offline_protected_faces, enforce_face_and_order_safety

    # Narrow 574x495 panel (like r4_accept_weiwei p1_3 / p2_3) with 2 long horizontal dialogue bubbles
    panel_rect = [623.0, 561.0, 574.0, 495.0]
    bubbles = [
        {"id": "b1", "kind": "speech", "orientation": "horizontal", "font_size": 28,
         "text": "原结局也可以，去跳崖的路上，一路走一路插回忆达到30分钟", "x": 910.0, "y": 660.0},
        {"id": "b2", "kind": "speech", "orientation": "horizontal", "font_size": 28,
         "text": "那你……后面的结局怎么想到的？比原来的结局好太多了。", "x": 910.0, "y": 950.0},
    ]
    solved = lettering_export.solve_panel_bubble_layout(
        bubbles, panel_rect, 1240.0, 1754.0, reading_direction="rtl", avoid_face_zone=True,
    )
    for b in solved:
        # Must stay compact enough to dock off-center instead of spanning 80% across all foreheads!
        assert float(b["width"]) <= 574.0 * 0.62, f"Bubble too wide ({b['width']}px) on 574px panel!"
        ov = lettering_export.bubble_face_zone_overlap_ratio(
            float(b["x"]), float(b["y"]), float(b["width"]) * 0.5, float(b["height"]) * 0.5, panel_rect,
        )
        assert ov <= 0.25, f"Bubble still overlaps upper-center portrait head zone: ov={ov:.2f}, b={b}"

    # 3-person group shot in lettering_placer protects ensemble head band (0.22, 0.14, 0.78, 0.54)
    pnl = PanelSpec(
        id="p1_1", page=1, index_in_page=1, role=PanelRole.ESTABLISHING,
        rect=(43, 43, 1154, 492), character_ids=["c1", "c2", "c3"],
        texts=[TextOverlay(kind=BubbleKind.SPEECH, text="微微，来忘情岛把婚离了。", pos=(0.50, 0.28), tail_target=(0.30, 0.50), reading_order=1)],
    )
    faces = _infer_offline_protected_faces(pnl)
    assert any(f["name"] == "center_subject:ensemble_heads" for f in faces)
    enforce_face_and_order_safety(pnl, ReadingDirection.RTL, faces)
    # Bubble must vacate dead-center forehead (0.50, 0.28)!
    assert abs(pnl.texts[0].pos[0] - 0.50) >= 0.14 or pnl.texts[0].pos[1] <= 0.16 or pnl.texts[0].pos[1] >= 0.65


def test_phase4_offline_planner_samples_sequential_chapter1_on_long_novel(tmp_path: Path) -> None:
    ch1 = (
        "第一章 初入江湖\n"
        "贝微微刚登录梦游江湖，就收到真水无香的消息。\n"
        "“微微，来忘情岛，我们把婚离了。”真水无香说道。\n"
        "“为什么呀？”微微愣了一下问道。\n"
        "“不用了啦，游戏里结婚本来就当不得真。”微微淡淡一笑。\n"
        "红衣女侠芦苇微微骑上骏马，朝忘情岛疾驰而去。\n"
    ) * 5
    late_chapters = (
        "\n第二十章 两年之后\n"
        "路灯光下，两年后的毕业典礼上，肖奈微笑着牵起微微的手。\n"
        "“两年后的今天，我们终于站在终点了！”肖奈说道。\n"
    ) * 180  # > 10,000 chars simulating a full multi-chapter novel!

    manifest = offline_planner.build_offline_novel_manifest(
        project_id="seq_ch1_test",
        title="微微一笑很倾城",
        story_text=ch1 + late_chapters,
        style_preset="webtoon_color",
        pages_count=2,
        work_dir=tmp_path / "seq_ch1",
    )
    all_beats_text = "\n".join(p.beat_summary for pg in manifest.pages for p in pg.panels)
    all_bubbles_text = "\n".join(t.text for pg in manifest.pages for p in pg.panels for t in p.texts)
    assert "忘情岛" in all_beats_text or "忘情岛" in all_bubbles_text
    assert "两年后" not in all_beats_text and "两年后" not in all_bubbles_text, "2-page opening jumped to Chapter 20!"
    assert int(manifest.metadata.get("cursor_char_offset") or 0) < 3500
    assert "肖奈" not in {c.name for c in manifest.characters}


def test_phase5_source_conditioned_redraw_style_lock_and_anti_gaming(tmp_path: Path) -> None:
    """Faithful `manga2manga` halftone/sparse redraws must not false-flag `airbrush_otome_drift`,
    while real blur, washout, and structure-mismatch sabotage must STILL fail hard!"""
    from PIL import ImageFilter

    pdir = tmp_path / "m2m_src_cond"
    (pdir / "panels").mkdir(parents=True)
    (pdir / "source_crops").mkdir(parents=True)

    # Create 3 crisp dense inked B&W sources + faithfully colorized renders,
    # plus 1 sparse halftone-dot sky source + faithfully tinted render (`p1_4`).
    def _make_dense_bw(seed: int) -> Image.Image:
        im = Image.new("RGB", (256, 256), (242, 242, 242))
        dr = ImageDraw.Draw(im)
        for k in range(0, 256, 18):
            dr.line([(k, 0), ((k + seed * 17) % 256, 255)], fill=(12, 12, 12), width=3)
            dr.rectangle([20 + (k % 90), 20 + ((k * 3) % 140), 90 + (k % 90), 80 + ((k * 3) % 140)], outline=(10, 10, 10), width=3)
        return im

    def _colorize_crisp(src: Image.Image, tint: tuple[int, int, int]) -> Image.Image:
        g = np.asarray(src.convert("L"), dtype=np.float32) / 255.0
        out = np.zeros((src.height, src.width, 3), dtype=np.uint8)
        for c, t in enumerate(tint):
            out[..., c] = np.clip(g * t, 0, 255).astype(np.uint8)
        return Image.fromarray(out, mode="RGB")

    def _make_halftone_sky() -> Image.Image:
        yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
        base = 128.0 + 18.0 * np.sin(xx * 0.45) * np.cos(yy * 0.45) + 14.0 * (yy / 255.0)
        g = np.clip(base, 65, 210).astype(np.uint8)
        im = Image.fromarray(np.stack([g, g, g], axis=-1), mode="RGB")
        dr = ImageDraw.Draw(im)
        # Two crisp thin antennae (like OPM MOBI p1_5)
        dr.polygon([(70, 255), (86, 145), (98, 145), (90, 255)], fill=(170, 170, 170), outline=(14, 14, 14))
        dr.ellipse([78, 132, 104, 156], fill=(160, 160, 160), outline=(14, 14, 14))
        return im

    manifest = {
        "project_id": "m2m_src_cond",
        "mode": "manga2manga",
        "style": {"preset": "webtoon_color", "color_mode": "full_color"},
        "pages": [{"page": 1, "panels": []}],
    }
    tints = [(230, 175, 130), (225, 168, 128), (228, 172, 134)]
    for idx in range(1, 5):
        pid = f"p1_{idx}"
        src = _make_dense_bw(idx) if idx <= 3 else _make_halftone_sky()
        pnl = _colorize_crisp(src, tints[idx - 1] if idx <= 3 else (200, 168, 148))
        src_p = pdir / "source_crops" / f"{pid}_clean.png"
        pnl_p = pdir / "panels" / f"{pid}.png"
        src.save(src_p)
        pnl.save(pnl_p)
        manifest["pages"][0]["panels"].append({
            "id": pid, "page": 1, "index_in_page": idx, "location_id": "loc_1",
            "image_path": f"panels/{pid}.png", "redraw_source_path": f"source_crops/{pid}_clean.png",
        })
    (pdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    style_lock.update_project_style_lock(tmp_path, "m2m_src_cond", {"master_style_anchor_path": "panels/p1_1.png"})

    aud_clean = style_lock.audit_project_style_coherence(tmp_path, "m2m_src_cond")
    assert aud_clean["coherence_score"] >= 90.0, f"Faithful halftone redraw falsely penalized: {aud_clean}"
    assert not any("airbrush_otome_drift" in o["flags"] for o in aud_clean["outliers"]), aud_clean["outliers"]

    # Anti-Gaming Sabotage 1: Blur a crisp-source panel (`p1_2`) -> MUST catch `airbrush_otome_drift` & drop SL!
    p12 = pdir / "panels" / "p1_2.png"
    orig_p12 = Image.open(p12).copy()
    orig_p12.filter(ImageFilter.GaussianBlur(radius=4.5)).save(p12)
    aud_blur = style_lock.audit_project_style_coherence(tmp_path, "m2m_src_cond")
    p12_out = next((o for o in aud_blur["outliers"] if o["panel_id"] == "p1_2"), None)
    assert p12_out is not None and ("airbrush_otome_drift" in p12_out["flags"] or p12_out["severity"] == "P0"), aud_blur
    assert aud_blur["coherence_score"] < aud_clean["coherence_score"] - 12.0, aud_blur

    # Anti-Gaming Sabotage 2: Wash out `p1_2` to blown white -> MUST still catch `highlight_washout`!
    washed = Image.fromarray(np.clip(np.asarray(orig_p12, dtype=np.float32) * 0.18 + 218.0, 0, 255).astype(np.uint8), mode="RGB")
    washed.save(p12)
    aud_wash = style_lock.audit_project_style_coherence(tmp_path, "m2m_src_cond")
    p12_wash = next((o for o in aud_wash["outliers"] if o["panel_id"] == "p1_2"), None)
    assert p12_wash is not None and "highlight_washout" in p12_wash["flags"], aud_wash

    # Real R4/Phase-5 benchmark verification (read-only when outputs exist)
    for good_pid in ("r4_p5_opm_pdf", "r4_p5_opm_mobi"):
        if (_OUTPUTS / good_pid / "manifest.json").is_file():
            aud_g = style_lock.audit_project_style_coherence(_OUTPUTS, good_pid)
            assert aud_g["coherence_score"] >= 90.0, f"{good_pid} SL={aud_g['coherence_score']} outliers={aud_g['outliers']}"
    if (_OUTPUTS / "r3_final_opm_v3" / "manifest.json").is_file():
        aud_bad1 = style_lock.audit_project_style_coherence(_OUTPUTS, "r3_final_opm_v3")
        assert aud_bad1["coherence_score"] < 75.0, f"Bad baseline r3_final_opm_v3 inflated to {aud_bad1['coherence_score']}"
    if (_OUTPUTS / "v2_final_opm" / "manifest.json").is_file():
        aud_bad2 = style_lock.audit_project_style_coherence(_OUTPUTS, "v2_final_opm")
        assert aud_bad2["coherence_score"] < 85.0 and aud_bad2["summary"]["p0_count"] >= 1, aud_bad2["summary"]


def test_phase5_intra_page_jump_single_outlier_does_not_cascade_to_healthy_siblings(tmp_path: Path) -> None:
    """1 severe style outlier on a 5-panel page must flag ITSELF as P0, never cascade-flag 4 healthy siblings!"""
    pdir = tmp_path / "jump_iso"
    (pdir / "panels").mkdir(parents=True)
    manifest = {
        "project_id": "jump_iso",
        "mode": "novel2manga",
        "style": {"preset": "webtoon_color", "color_mode": "full_color"},
        "pages": [{"page": 1, "panels": []}],
    }
    for idx in range(1, 5):
        im = _make_cel_panel((120 + idx * 4, 150 + idx * 3, 210 - idx * 3))
        im.save(pdir / "panels" / f"p1_{idx}.png")
        manifest["pages"][0]["panels"].append({"id": f"p1_{idx}", "page": 1, "index_in_page": idx, "image_path": f"panels/p1_{idx}.png"})

    # Panel 5: strong smooth airbrush sinusoidal gradient (no ink, zero baked-text/blank defects, P0 drift >= 2.0σ!)
    _make_airbrush_panel().save(pdir / "panels" / "p1_5.png")
    manifest["pages"][0]["panels"].append({"id": "p1_5", "page": 1, "index_in_page": 5, "image_path": "panels/p1_5.png"})

    (pdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    style_lock.update_project_style_lock(tmp_path, "jump_iso", {"master_style_anchor_path": "panels/p1_1.png"})
    aud = style_lock.audit_project_style_coherence(tmp_path, "jump_iso")
    out_ids = {o["panel_id"]: o for o in aud["outliers"]}
    assert "p1_5" in out_ids and out_ids["p1_5"]["severity"] == "P0", out_ids
    assert "intra_page_style_jump" in out_ids["p1_5"]["flags"], out_ids["p1_5"]
    # Healthy siblings p1_1..p1_4 MUST NOT be cascade-flagged!
    for healthy_id in ("p1_1", "p1_2", "p1_3", "p1_4"):
        assert healthy_id not in out_ids, f"Healthy sibling {healthy_id} was cascade-flagged by p1_5: {out_ids[healthy_id]}"


def test_phase5_commercial_polish_skips_heavy_ink_boost_and_warms_desaturated_sparse_panel(tmp_path: Path) -> None:
    pdir = tmp_path / "polish_guard"
    (pdir / "panels").mkdir(parents=True)
    manifest = {
        "project_id": "polish_guard",
        "mode": "novel2manga",
        "style": {"preset": "webtoon_color", "color_mode": "full_color"},
        "pages": [{"page": 1, "panels": []}],
    }
    # 2 vivid warm heavy-ink panels + 1 desaturated sparse sky panel
    for idx in (1, 2):
        im = Image.new("RGB", (256, 256), (235, 160, 95))
        dr = ImageDraw.Draw(im)
        for k in range(0, 256, 12):
            dr.line([(k, 0), (255 - k, 255)], fill=(12, 12, 12), width=3)
            dr.line([(0, k), (255, k)], fill=(18, 18, 18), width=2)
        im.save(pdir / "panels" / f"p1_{idx}.png")
        manifest["pages"][0]["panels"].append({"id": f"p1_{idx}", "page": 1, "index_in_page": idx, "location_id": "loc_sky", "image_path": f"panels/p1_{idx}.png"})

    sparse_gray = Image.new("RGB", (256, 256), (146, 148, 152))
    dr3 = ImageDraw.Draw(sparse_gray)
    dr3.rectangle([90, 120, 120, 255], fill=(135, 138, 140), outline=(15, 15, 15), width=3)
    sparse_gray.save(pdir / "panels" / "p1_3.png")
    manifest["pages"][0]["panels"].append({"id": "p1_3", "page": 1, "index_in_page": 3, "location_id": "loc_sky", "image_path": "panels/p1_3.png"})

    (pdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    sat_before = style_lock.compute_image_style_fingerprint(pdir / "panels" / "p1_3.png")["sat_median"]

    res = commercial_polish.polish_project_panels(tmp_path, "polish_guard", harmonize_strength=0.22, backup=True, recompose=False)
    assert res["ok"] is True and res["panels_processed"] == 3
    by_pid = {a["panel_id"]: a for a in res["actions"]}
    # Already heavy-ink panels MUST skip Stage 3 ink boost!
    assert by_pid["p1_1"]["stage3_ink"].get("skipped_reason") == "already_crisp_ink", by_pid["p1_1"]
    assert by_pid["p1_2"]["stage3_ink"].get("skipped_reason") == "already_crisp_ink", by_pid["p1_2"]
    # Desaturated sparse panel MUST gently warm toward sibling chroma!
    sat_after = style_lock.compute_image_style_fingerprint(pdir / "panels" / "p1_3.png")["sat_median"]
    assert sat_after > sat_before + 0.03, f"Expected sparse panel chroma warming: {sat_before} -> {sat_after}"


def test_phase6_diagnose_promotes_style_p1_when_vqa_passes_but_sl_below_target(tmp_path: Path) -> None:
    """When VQA >= 90 and P0 == 0 but Style Lock < 90 (P1 jump/drift), diagnose MUST emit GPU rerender plan!"""
    # 1. Real r4_final_menglong verification (VQA=100, SL=88.9, P0=0, P1=2: p1_3 drift=1.79, p1_4 drift=0.98)
    ml_dir = _OUTPUTS / "r4_final_menglong"
    if (ml_dir / "manifest.json").is_file():
        diag = visual_qa_agent.diagnose_project_for_repair(_OUTPUTS, "r4_final_menglong", target_score=90.0)
        assert diag["vqa_score"] >= 90
        assert diag["style_coherence_score"] < 90.0
        assert diag["ready_for_release"] is False
        assert "repair_panels" in diag["recommended_project_actions"], diag["recommended_project_actions"]
        assert diag["panel_plans"], "Expected non-empty repair queue for SL < 90 project"
        top = diag["panel_plans"][0]
        assert top["panel_id"] == "p1_3", f"Expected highest-drift p1_3 first, got {top}"
        assert top["repair_route"] == "full_panel_rerender"
        assert top["polish_only_sufficient"] is False
        assert top["conditioning_overrides"].get("seed_strategy") == "offset_new"
        assert top["prompt_patch"]["positive_additions"] and top["prompt_patch"]["negative_additions"]

    # 2. Synthetic 4-panel monochrome project with VQA=100, P0=0, and P1 intra_page_style_jump dropping SL < 90
    pdir = tmp_path / "bw_sl_sub90"
    (pdir / "panels").mkdir(parents=True)
    manifest = {
        "project_id": "bw_sl_sub90",
        "mode": "novel2manga",
        "style": {"preset": "shonen_action_ink", "color_mode": "monochrome"},
        "pages": [{"page": 1, "panels": []}],
    }
    for idx in range(1, 5):
        im = _make_cel_panel((220, 220, 220), accent_rgb=(180, 180, 180)).convert("L").convert("RGB")
        im.save(pdir / "panels" / f"p1_{idx}.png")
        manifest["pages"][0]["panels"].append({"id": f"p1_{idx}", "page": 1, "index_in_page": idx, "image_path": f"panels/p1_{idx}.png"})
    (pdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    style_lock.update_project_style_lock(tmp_path, "bw_sl_sub90", {"master_style_anchor_path": "panels/p1_1.png"})

    orig_audit = style_lock.audit_project_style_coherence

    def _stub_sub90_audit(proj_dir: Path, pid: str) -> dict:
        base = orig_audit(proj_dir, pid)
        base["coherence_score"] = 88.5
        base["summary"]["p0_count"] = 0
        base["summary"]["p1_count"] = 2
        base["summary"]["max_intra_page_jump"] = 1.96
        base["outliers"] = [
            {"panel_id": "p1_3", "page": 1, "drift_sigma": 1.78, "intra_page_jump": 1.96, "severity": "P1", "flags": ["style_signature_drift", "intra_page_style_jump"]},
            {"panel_id": "p1_4", "page": 1, "drift_sigma": 0.98, "intra_page_jump": 1.96, "severity": "P1", "flags": ["intra_page_style_jump"]},
        ]
        return base

    style_lock.audit_project_style_coherence = _stub_sub90_audit  # type: ignore[assignment]
    try:
        diag_s = visual_qa_agent.diagnose_project_for_repair(tmp_path, "bw_sl_sub90", target_score=90.0)
    finally:
        style_lock.audit_project_style_coherence = orig_audit  # type: ignore[assignment]

    assert diag_s["vqa_score"] == 100 and diag_s["p0_count"] == 0
    assert diag_s["style_coherence_score"] == 88.5 and diag_s["ready_for_release"] is False
    assert "repair_panels" in diag_s["recommended_project_actions"]
    assert diag_s["panel_plans"][0]["panel_id"] == "p1_3"
    assert diag_s["panel_plans"][0]["repair_route"] == "full_panel_rerender"
    assert diag_s["panel_plans"][0]["polish_only_sufficient"] is False
    assert diag_s["panel_plans"][0]["conditioning_overrides"]["seed_strategy"] == "offset_new"


def test_phase6_lettering_copy_yaoyao_tilde_and_orphan_connectors() -> None:
    # 1. Mixed CJK+Latin `小雨YaoYao` -> `小雨妖妖` without `\b` failure, while layout primitives keep atomic Latin!
    raw_yy = "微微，听说他晚上八点要和小雨YaoYao结婚哎……"
    assert lettering_export.clean_web_novel_text(raw_yy) == "微微，听说他晚上八点要和小雨妖妖结婚哎……"
    assert lettering_export.sanitize_bubble_text(raw_yy, kind="speech") == "微微，听说他晚上八点要和小雨妖妖结婚哎……"
    lines = lettering_export.layout_horizontal_lines(raw_yy, max_chars_per_line=8)
    assert sum("YaoYao" in ln for ln in lines) == 1

    # 2. Collapse repeated wave-tildes (`~~~`) so vertical bubbles never show a 3-cell blank gap!
    tilde_copy = lettering_export.sanitize_bubble_text("波~~~，好儿子，生日快乐！", kind="speech")
    assert "~~~" not in tilde_copy and "～～" not in tilde_copy
    assert tilde_copy == "波～，好儿子，生日快乐！"

    # 3. Trim orphaned trailing transition connectors left at truncation boundaries (`。 另外` -> `。`)
    orphan_copy = lettering_export.sanitize_bubble_text(
        "第二世界里主职业有5种：武士、法师、道士、弓箭手和盗贼。 另外", kind="narration"
    )
    assert orphan_copy == "第二世界里主职业有5种：武士、法师、道士、弓箭手和盗贼。"
    ex = offline_planner._lettering_excerpt(
        "第二世界里主职业有5种：武士、法师、道士、弓箭手和盗贼。 另外还有隐藏职业", 31
    )
    assert ex.endswith("。") and "另外" not in ex


def test_phase6_offline_planner_gender_cast_and_world_isolation(tmp_path: Path) -> None:
    # 1. Accurate gender inference even when preceding pronoun `他` refers to someone else
    ctx = "听说他晚上八点要和小雨妖妖结婚哎。雷神妮妮说道：“好可惜哦。” 贝微微是大美女。肖奈微笑着走来。"
    assert offline_planner.infer_character_gender_tag("小雨妖妖", ctx, 0) == "1girl"
    assert offline_planner.infer_character_gender_tag("雷神妮妮", ctx, 1) == "1girl"
    assert offline_planner.infer_character_gender_tag("贝微微", ctx, 0) == "1girl"
    assert offline_planner.infer_character_gender_tag("真水无香", ctx, 0) == "1boy"
    assert offline_planner.infer_character_gender_tag("肖奈", ctx, 0) == "1boy"

    # 2. Dorm online-chat panels must not physically place male online sender in girls' dorm,
    #    wuxia panels must stay isolated from dorm bunk beds, and YaoYao must become 妖妖 in bubbles!
    story = (
        "“微微，来忘情岛，我们把婚离了。”贝微微一上游戏，就看见游戏里的“老公”真水无香发过来这样一条消息。"
        "不是吧，不过是宿舍宽带坏了修了半个月。\n"
        "微微回过去：“为什么呀？”真水无香：“微微，抱歉了，我送你一套仙器装备。”\n"
        "“芦苇微微”是一个一身劲装的红衣女侠，骑上骏马奔向忘情岛与朱雀桥。\n"
        "第二天中午在宿舍，电脑里雷神妮妮继续八卦：“听说他晚上八点要和小雨YaoYao结婚哎……”\n"
    )
    manifest = offline_planner.build_offline_novel_manifest(
        project_id="ww_iso",
        title="微微一笑很倾城",
        story_text=story,
        style_preset="webtoon_color",
        pages_count=2,
        work_dir=tmp_path / "ww_iso",
    )
    char_by_id = {c.id: c for c in manifest.characters}
    loc_by_id = {l.id: l for l in manifest.locations}
    assert any(c.name == "贝微微" and c.gender_tag == "1girl" for c in manifest.characters)

    for pg in manifest.pages:
        for pnl in pg.panels:
            loc_name = loc_by_id.get(pnl.location_id or "").name if pnl.location_id in loc_by_id else ""
            # Zero YaoYao in generated bubbles!
            for t in pnl.texts:
                assert "YaoYao" not in t.text, f"Unconverted YaoYao in {pnl.id}: {t.text}"
            # Girls' dorm online-chat panel must NOT physically include male sender 真水无香
            if "宿舍" in loc_name and any(k in pnl.beat_summary for k in ("发过来", "消息", "回过去", "电脑里")):
                panel_names = {char_by_id[cid].name for cid in pnl.character_ids if cid in char_by_id}
                assert "真水无香" not in panel_names, f"Remote male game sender placed physically in dorm: {pnl.id} {panel_names}"
            # Wuxia/game panels must NOT bleed dorm bunk beds into positive prompts & must suppress them in negative
            if any(k in loc_name for k in ("忘情岛", "江湖", "武侠", "网游")):
                assert "bunk" not in pnl.prompt_natural.lower() and "dormitory" not in pnl.prompt_natural.lower(), pnl.prompt_natural
                assert "bunk beds" in (pnl.negative_prompt or "").lower(), pnl.negative_prompt



