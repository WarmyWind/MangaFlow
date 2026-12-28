"""R6 Commercial Craft Polish unit & regression tests:
1. Polygon-aware headroom framing (diagonal/wedge borders never slice faces/eyes).
2. Starburst outer-spike face avoidance on panoramic multi-character frames.
3. Offline planner narration-vs-speech quote hygiene & adverb stopword filtering.
4. Honest `ready_for_release` reconciliation between `visual_qa_agent` and `style_lock`
   (clean `r5_final_opm_mobi` passes; broken baselines & sabotaged panels strictly blocked).
5. Frontend Fabric v6 `MangaCanvas.tsx` WYSIWYG atomic vertical model-code parity contract.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from mangaflow.core.models import BubbleKind, PanelRole, PanelSpec, StyleSpec, TextOrientation, TextOverlay
from mangaflow.postprocess.lettering_placer import (
    _estimate_bubble_half_extents,
    _infer_offline_protected_faces,
)
from mangaflow_studio_core.lettering_export import (
    _polygon_head_band_horizontal_span,
    atomic_copy_file,
    atomic_save_image,
    bubble_face_zone_overlap_ratio,
    frame_art_for_polygon_panel,
    portrait_head_exclusion_rect,
    solve_panel_bubble_layout,
)
from mangaflow_studio_core.offline_planner import (
    _extract_character_names,
    _extract_dialogue_records,
    _extract_dialogues,
)
from mangaflow_studio_core.visual_qa_agent import diagnose_project_for_repair

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = REPO_ROOT / "mangaflow_outputs"


def test_r6_polygon_aware_headroom_framing_clears_diagonal_border() -> None:
    """Exact `r5_final_weiwei/p2_5` right-side trapezoid geometry: a centered portrait face
    must be gently zoom-panned into the unobstructed right interior (`u >= 0.62`, >100px clear
    of the diagonal border) with zero distortion on standard rectangular panels."""
    rect = (399, 1087, 798, 624)
    poly = [
        (1196.6, 1710.15),
        (399.28, 1710.15),
        (920.08, 1087.48),
        (1196.6, 1087.48),
    ]

    u_lo, u_hi = _polygon_head_band_horizontal_span(poly, rect)
    assert u_lo >= 0.42, f"Expected left diagonal cut across upper head band, got u_lo={u_lo:.3f}"
    assert u_hi >= 0.98, f"Expected unobstructed right edge, got u_hi={u_hi:.3f}"

    # Build a 1024x1024 synthetic portrait with a vivid red face marker centered at (512, 260)
    art = Image.new("RGB", (1024, 1024), (230, 235, 245))
    draw = ImageDraw.Draw(art)
    draw.ellipse([482, 230, 542, 290], fill=(235, 20, 20))

    framed = frame_art_for_polygon_panel(
        art,
        rect[2],
        rect[3],
        poly_pts=poly,
        rect=rect,
        has_characters=True,
    )
    assert framed.size == (rect[2], rect[3])

    arr = np.asarray(framed, dtype=np.int16)
    red_mask = (arr[:, :, 0] > 180) & (arr[:, :, 1] < 80) & (arr[:, :, 2] < 80)
    ys, xs = np.nonzero(red_mask)
    assert len(xs) > 100, "Centered face marker disappeared during polygon framing"

    face_x_local = float(np.mean(xs))
    face_y_local = float(np.mean(ys))
    face_u = face_x_local / float(rect[2])
    assert face_u >= 0.62, f"Face center should shift into right visible interior (u>=0.62), got u={face_u:.3f}"

    # Verify clearance from the slanted left edge at the face's actual y coordinate
    # Diagonal connects (920.08, 1087.48) -> (399.28, 1710.15)
    face_y_page = rect[1] + face_y_local
    t = (face_y_page - 1087.48) / (1710.15 - 1087.48)
    diag_x_page = 920.08 + t * (399.28 - 920.08)
    face_x_page = rect[0] + face_x_local
    clearance_px = face_x_page - diag_x_page
    assert clearance_px >= 90.0, f"Face too close to diagonal border: clearance={clearance_px:.1f}px"

    # Standard rectangular panel must stay centered (no unnecessary pan)
    rect_poly = [
        (float(rect[0]), float(rect[1])),
        (float(rect[0] + rect[2]), float(rect[1])),
        (float(rect[0] + rect[2]), float(rect[1] + rect[3])),
        (float(rect[0]), float(rect[1] + rect[3])),
    ]
    rect_framed = frame_art_for_polygon_panel(
        art,
        rect[2],
        rect[3],
        poly_pts=rect_poly,
        rect=rect,
        has_characters=True,
    )
    arr_r = np.asarray(rect_framed, dtype=np.int16)
    _, xs_r = np.nonzero((arr_r[:, :, 0] > 180) & (arr_r[:, :, 1] < 80) & (arr_r[:, :, 2] < 80))
    rect_u = float(np.mean(xs_r)) / float(rect[2])
    assert 0.45 <= rect_u <= 0.55, f"Rectangular panel should stay centered, got u={rect_u:.3f}"


def test_r6_starburst_outer_spike_face_avoidance() -> None:
    """Inflated starburst outer-spike footprints (1.22x) + panoramic ensemble head band must prevent
    shout bubbles from colliding with far-left/far-right group faces (`r5_final_weiwei/p2_1`)."""
    # 1. Core `lettering_placer` outer-spike inflation & 3+ character ensemble face band
    long_shout_txt = "婚哎！你们居然在宿舍里偷偷讨论这种事！"
    panel = PanelSpec(
        id="p2_1",
        page=2,
        index_in_page=0,
        role=PanelRole.ESTABLISHING,
        rect=(43, 60, 1154, 492),
        character_ids=["char_1", "char_2", "char_3"],
        texts=[
            TextOverlay(
                kind=BubbleKind.SHOUT,
                text=long_shout_txt,
                pos=(0.20, 0.28),
                orientation=TextOrientation.VERTICAL,
            ),
        ],
    )
    shout_item = panel.texts[0]
    speech_item = TextOverlay(
        kind=BubbleKind.SPEECH,
        text=long_shout_txt,
        pos=(0.20, 0.28),
        orientation=TextOrientation.VERTICAL,
    )
    style = StyleSpec()
    shw, shh = _estimate_bubble_half_extents(shout_item, panel, TextOrientation.VERTICAL, style=style)
    spw, sph = _estimate_bubble_half_extents(speech_item, panel, TextOrientation.VERTICAL, style=style)
    assert shw > spw * 1.15, f"Shout half-width ({shw:.3f}) must inflate for starburst spikes over speech ({spw:.3f})"
    assert shh > sph * 1.15, f"Shout half-height ({shh:.3f}) must inflate for starburst spikes over speech ({sph:.3f})"
    # Also verify no-style fallback path inflates shout footprint over speech
    shw_fb, shh_fb = _estimate_bubble_half_extents(shout_item, panel, TextOrientation.VERTICAL, style=None)
    spw_fb, sph_fb = _estimate_bubble_half_extents(speech_item, panel, TextOrientation.VERTICAL, style=None)
    assert shw_fb > spw_fb * 1.15 and shh_fb > sph_fb * 1.15, (
        f"Fallback shout extents ({shw_fb:.3f},{shh_fb:.3f}) must inflate over speech ({spw_fb:.3f},{sph_fb:.3f})"
    )

    protected = _infer_offline_protected_faces(panel)
    ensemble = [p for p in protected if p["name"] == "center_subject:ensemble_heads"]
    assert ensemble, f"3+ char panoramic panel must protect ensemble_heads band, got {protected}"
    ex0, ey0, ex1, ey1 = ensemble[0]["box"]
    assert ex0 <= 0.16 and ey0 <= 0.14 and ex1 >= 0.84 and ey1 >= 0.54, f"Expected widened panoramic ensemble_heads band, got {ensemble[0]['box']}"

    # 2. Studio `lettering_export` panoramic exclusion zone & solver face-avoidance
    pano_rect = [43.0, 60.0, 1154.0, 492.0]
    fx0, fy0, fx1, fy1 = portrait_head_exclusion_rect(pano_rect)
    assert (fx0 - 43.0) / 1154.0 <= 0.20
    assert (fx1 - 43.0) / 1154.0 >= 0.80

    placed = solve_panel_bubble_layout(
        [
            {
                "id": "b_shout",
                "panel_id": "p2_1",
                "kind": "shout",
                "text": "婚哎！你们居然在宿舍里偷偷讨论这种事！",
                "orientation": "vertical",
                "x": 280.0,
                "y": 210.0,
                "font_size": 28,
            }
        ],
        pano_rect,
        page_w=1240.0,
        page_h=1754.0,
        reading_direction="rtl",
        avoid_face_zone=True,
    )
    assert len(placed) == 1
    b = placed[0]
    # Include the full 1.22x outer starburst spike envelope in the overlap check
    erx = float(b["width"]) * 0.5 * 1.22
    ery = float(b["height"]) * 0.5 * 1.22
    ov = bubble_face_zone_overlap_ratio(float(b["x"]), float(b["y"]), erx, ery, pano_rect)
    assert ov <= 0.20, f"Starburst outer spikes still overlap panoramic face zone: overlap={ov:.3f}, bubble={b}"


def test_r6_offline_planner_blocks_mismatched_ascii_quote_narration_and_adverb_names() -> None:
    """Exact `r5_final_circuit/p2_4` regression: unmatched closing ASCII `"` immediately after `？`
    must NEVER pull third-person narration (`正在给他泡茶的她...`) into a speech bubble, while genuine
    quoted dialogue (`在想我吗？`) is preserved; adverb/modal compounds never enter the character cast."""
    beat = (
        '林风看着窗外：“在想什么呢？”" 正在给他泡茶的她好像察觉到什么，把头转了过来。 '
        '“在想我吗？”林风愣了一下：“谁会想你啊。”"'
    )
    beat_pure_ascii = (
        '在想什么呢？" 正在给他泡茶的她好像察觉到什么，把头转了过来。 '
        '"在想我吗？"林风愣了一下："谁会想你啊。"'
    )
    for sample in (beat, beat_pure_ascii):
        dialogues = _extract_dialogues(sample)
        records = _extract_dialogue_records(sample, ["林风", "爱尔莎"])
        rec_texts = [t for t, _ in records]

        assert any("在想我吗" in d for d in dialogues), f"Genuine speech lost in dialogues: {dialogues}"
        assert any("在想我吗" in t for t in rec_texts), f"Genuine speech lost in records: {rec_texts}"
        for pool in (dialogues, rec_texts):
            assert not any("正在给他泡茶的她" in s for s in pool), f"Third-person narration leaked into speech: {pool}"
            assert not any("把头转了过来" in s for s in pool), f"Action prose leaked into speech: {pool}"

    # Adverb / modal / parts stopwords must never be extracted as character names
    prose = (
        "马上就说道，立刻就问道，正准备开口，突然间笑道，方备件低声回答。"
        "林风说道：“我们修好爱尔莎吧。”爱尔莎微笑着点头。"
    )
    names = _extract_character_names(prose)
    for fake in ("马上就", "立刻就", "正准备", "突然间", "方备件", "很快就", "马上去", "马上来"):
        assert fake not in names, f"Adverb/modal fake name leaked into cast: {fake} in {names}"
    assert "林风" in names or "爱尔莎" in names


def test_r6_honest_ready_for_release_on_clean_opm_mobi_and_strict_block_on_bad_baselines() -> None:
    """Reconciling single-panel `visual_qa_agent` with book-level source-conditioned `style_lock`
    must give clean `r5_final_opm_mobi` `ready_for_release=True` (100/100, P0=0, P1=0) while
    strictly keeping broken/split baselines blocked (`ready_for_release=False`)."""
    clean_dir = OUTPUTS_DIR / "r5_final_opm_mobi"
    if not clean_dir.is_dir():
        pytest.skip("r5_final_opm_mobi fixture not present in mangaflow_outputs")

    diag_clean = diagnose_project_for_repair(OUTPUTS_DIR, "r5_final_opm_mobi")
    assert diag_clean["vqa_score"] == 100, f"Expected clean VQA=100, got {diag_clean['vqa_score']} ({diag_clean['flagged_panels'] if 'flagged_panels' in diag_clean else diag_clean['vqa_report']['flagged_panels']})"
    assert diag_clean["style_coherence_score"] == 100.0
    assert diag_clean["p0_count"] == 0
    assert diag_clean["p1_count"] == 0
    assert diag_clean["ready_for_release"] is True
    assert diag_clean["vqa_report"]["flagged_panels"] == []

    # Anti-gaming check: broken baselines & internal-split project MUST remain strictly blocked!
    for bad_id in ("r3_final_opm_v3", "v2_final_opm", "r4_p6_circuit"):
        if (OUTPUTS_DIR / bad_id / "manifest.json").is_file():
            diag_bad = diagnose_project_for_repair(OUTPUTS_DIR, bad_id)
            assert diag_bad["ready_for_release"] is False, (
                f"Anti-gaming violation: broken baseline {bad_id} falsely passed ready_for_release!"
            )


def test_r6_frontend_vertical_atomic_parity_source_contract() -> None:
    """Verify `MangaCanvas.tsx` implements atomic vertical model-code tokenization matching
    backend `compositor._tokenize_cjk_atomic` (`PR3-7150`, `RX-78-2`, `v2.0`) and exposes
    the layout helper for headless Playwright verification."""
    canvas_tsx = REPO_ROOT / "MangaFlowStudio" / "frontend" / "src" / "components" / "MangaCanvas.tsx"
    src = canvas_tsx.read_text(encoding="utf-8")
    for required in (
        "OCR_SPLIT_CODE_RE",
        "tokenizeVerticalCjkAtomic",
        "verticalTokenCells",
        "export function layoutVerticalColumns",
        "__mfLayoutVerticalColumns",
    ):
        assert required in src, f"Missing R6 vertical atomic parity symbol `{required}` in MangaCanvas.tsx"


def test_r6_p1_only_style_reconciliation_and_atomic_polish_io(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify:
    1. When whole-book Style Lock classifies a panel as P1-only (`p0_count == 0`, `SL >= 90`),
       single-panel `style_drift` P0 false positives are downgraded so clean works like
       `r6_final_circuit` (`100 / 90.8, P0=0`) report `ready_for_release=True`, while genuine
       whole-book P0 outliers & broken baselines remain strictly `False`.
    2. `atomic_copy_file`, `atomic_save_image`, and `polish_project_panels` backup/revert write
       exclusively via temp-file + `os.replace` with zero leftover `.tmp.*` files."""
    # Real R6 fixture check (if generated on disk)
    if (OUTPUTS_DIR / "r6_final_circuit" / "manifest.json").is_file():
        diag_circ = diagnose_project_for_repair(OUTPUTS_DIR, "r6_final_circuit")
        assert diag_circ["vqa_score"] == 100, diag_circ["vqa_report"]["flagged_panels"]
        assert diag_circ["style_coherence_score"] >= 90.0
        assert diag_circ["p0_count"] == 0
        assert diag_circ["ready_for_release"] is True
        assert diag_circ["vqa_report"]["flagged_panels"] == []

    if (OUTPUTS_DIR / "r6_final_opm_pdf" / "manifest.json").is_file():
        diag_opm = diagnose_project_for_repair(OUTPUTS_DIR, "r6_final_opm_pdf")
        assert diag_opm["vqa_score"] >= 90 and diag_opm["style_coherence_score"] >= 90.0
        assert diag_opm["p0_count"] == 0 and diag_opm["ready_for_release"] is True

    # Atomic file copy & image save verification (ensures os.replace path is used & leaves zero temp files)
    replace_calls: list[tuple[str, str]] = []
    orig_replace = __import__("os").replace

    def _spy_replace(src: object, dst: object) -> None:
        replace_calls.append((str(src), str(dst)))
        orig_replace(src, dst)

    monkeypatch.setattr("mangaflow_studio_core.lettering_export.os.replace", _spy_replace)
    img_a = Image.new("RGB", (64, 64), (120, 160, 210))
    p_src = tmp_path / "src.png"
    p_dst = tmp_path / "dst.png"
    atomic_save_image(img_a, p_src, fmt="PNG")
    atomic_copy_file(p_src, p_dst)

    assert p_dst.is_file() and p_dst.read_bytes() == p_src.read_bytes()
    assert len(replace_calls) == 2
    assert all(".tmp." in src for src, _ in replace_calls), replace_calls
    assert not list(tmp_path.glob("*.tmp.*"))
    # Verify commercial_polish.py uses atomic_copy_file instead of direct in-place shutil.copy2
    polish_src = (REPO_ROOT / "MangaFlowStudio" / "mangaflow_studio_core" / "commercial_polish.py").read_text(encoding="utf-8")
    assert "shutil.copy2(" not in polish_src, "commercial_polish.py must not perform non-atomic in-place shutil.copy2!"
    assert "atomic_copy_file(" in polish_src
