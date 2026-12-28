"""Sprint 2B regressions for offline Chinese novel pacing and lettering safety."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mangaflow_studio_core import lettering_export, offline_planner as planner
from mangaflow.core.models import BubbleKind, PanelRole, PanelSpec, ReadingDirection, TextOverlay
from mangaflow.postprocess.lettering_placer import (
    detect_placement_violations,
    enforce_face_and_order_safety,
)


def _weiwei_excerpt() -> str:
    root = next(p for p in Path(__file__).resolve().parents[2].iterdir() if p.is_dir() and any(ord(c) > 127 for c in p.name))
    novel = next(p for p in root.iterdir() if p.is_file() and p.name == "微微一笑很倾城.txt")
    return novel.read_text(encoding="utf-8")[:3200]


def test_offline_weiwei_cast_scene_speaker_and_pacing(tmp_path: Path) -> None:
    manifest = planner.build_offline_novel_manifest(
        project_id="r3_weiwei",
        title="微微一笑很倾城",
        story_text=_weiwei_excerpt(),
        style_preset="full_color_anime",
        pages_count=3,
        work_dir=tmp_path / "r3",
    )
    names = {c.name for c in manifest.characters}
    assert {"贝微微", "真水无香", "小雨妖妖"} <= names
    assert any("芦苇微微" in c.aliases for c in manifest.characters)
    locations = {loc.name for loc in manifest.locations}
    assert not locations & {"现代办公区", "公寓客厅", "霓虹夜街"}
    assert any("宿舍" in loc or "忘情岛" in loc or "网游" in loc for loc in locations)

    first_line = next(
        t for page in manifest.pages for panel in page.panels for t in panel.texts
        if "来忘情岛" in t.text
    )
    assert first_line.speaker != "贝微微"
    assert first_line.speaker == "真水无香"

    all_text = "\n".join(t.text for page in manifest.pages for panel in page.panels for t in panel.texts)
    assert "不要脸108" not in all_text
    assert all_text.count("支持芦苇微微抢亲！") <= 2
    assert all(page.page_turn_hook for page in manifest.pages)
    assert any(page.scene_change for page in manifest.pages)
    assert len({len(page.panels) for page in manifest.pages}) >= 2

    dialogue = [
        t for page in manifest.pages for panel in page.panels
        for t in panel.texts if t.kind in (BubbleKind.SPEECH, BubbleKind.SHOUT)
    ]
    assert all(t.tail_target != (0.50, 0.56) for t in dialogue)
    assert len({tuple(t.tail_target or ()) for t in dialogue}) > 1


@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_mixed_latin_word_is_an_atomic_lettering_unit(orientation: str) -> None:
    text = "\u542c\u8bf4\u4ed6\u665a\u4e0a\u516b\u70b9\u8981\u548c\u5c0f\u96e8YaoYao\u7ed3\u5a5a\u54ce\u2026\u2026"
    if orientation == "horizontal":
        lines = lettering_export.layout_horizontal_lines(text, max_chars_per_line=8)
        assert all("YaoYao" not in line or line.count("YaoYao") == 1 for line in lines)
        assert sum("YaoYao" in line for line in lines) == 1
    else:
        cols = lettering_export.layout_vertical_columns(text, max_chars_per_col=8)
        assert sum("YaoYao" in "".join(col) for col in cols) == 1
        assert any("YaoYao" in "".join(col) for col in cols)


def test_web_cleaner_removes_mixed_spellings_ids_and_repeated_chant() -> None:
    dirty = "\u77e5Xing\u7684\u7709\u773c\uff0cMeiYan\u5f88\u7f8e\u3002\u5c0f\u96e8\u5996\u5996\u4e0d\u8981\u8138108\u3002" + "\u652f\u6301\u82a6\u82c7\u5fae\u5fae\u62a2\u4eb2\uff01" * 4
    clean = lettering_export.clean_web_novel_text(dirty)
    assert "MeiYan" not in clean and "知Xing" not in clean
    assert "不要脸108" not in clean
    assert clean.count("支持芦苇微微抢亲！") <= 2


def test_reading_order_and_shout_face_collision_box() -> None:
    bubbles = [
        {"id": "reply", "text": "\u56de\u5e94", "x": 0.20, "y": 0.55, "kind": "speech"},
        {"id": "question", "text": "\u5fae\u5fae\uff0c\u600e\u4e48\u56de\u4e8b\uff1f", "x": 0.80, "y": 0.20, "kind": "speech"},
    ]
    ordered = lettering_export.sort_bubbles_reading_order(bubbles, reading_direction="rtl")
    assert ordered[0]["id"] == "question" and ordered[0]["reading_order"] == 1

    panel = PanelSpec(
        id="p1_1", page=1, index_in_page=1, role=PanelRole.IMPACT,
        rect=(0, 0, 800, 800),
        texts=[TextOverlay(kind=BubbleKind.SHOUT, text="不要遮脸！", pos=(0.50, 0.28), tail_target=(0.50, 0.70))],
    )
    faces = [{"name": "hero", "box": (0.34, 0.10, 0.66, 0.46)}]
    enforce_face_and_order_safety(panel, ReadingDirection.RTL, faces)
    violations = detect_placement_violations(panel, ReadingDirection.RTL, faces)
    assert not any("overlaps face" in item for item in violations)

