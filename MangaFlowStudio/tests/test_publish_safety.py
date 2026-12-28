"""Concurrency, QA coverage and publishing regressions. All fixtures are generated locally."""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import aiohttp
import pytest
from PIL import Image, ImageDraw

from mangaflow_studio_core import localization, project_service, scene_store
from mangaflow_studio_core import visual_qa_agent as qa
from mangaflow_studio_core.daemon import EmbeddedDaemonServer
from mangaflow_studio_core.job_manager import WorkbenchJobManager


@pytest.fixture
def book(tmp_path):
    folder = tmp_path / "harbor"
    (folder / "panels").mkdir(parents=True)
    panels = []
    for index in (1, 2):
        img = Image.new("RGB", (304, 340), "#9ccde3")
        draw = ImageDraw.Draw(img)
        draw.polygon([(0, 300), (153, 41), (300, 300)], fill="#42847a")
        draw.ellipse((27, 42, 87, 102), fill="#ffcc44")
        draw.rectangle((0, 270, 304, 340), fill="#22467a")
        path = folder / "panels" / f"p1_{index}.png"
        img.save(path)
        panels.append({
            "id": path.stem, "page": 1, "index_in_page": index, "image_path": str(path),
            "rect": [0, (index - 1) * 400, 640, 400], "status": "generated",
            "texts": [{"text": f"第{index}格", "kind": "speech", "pos": [0.5, 0.3]}],
        })
    project_service._write_json(folder / "manifest.json", {
        "title": "海港", "project_id": folder.name, "language": "zh", "mode": "novel2manga",
        "style": {"preset": "full_color_anime", "page_width": 640, "page_height": 800,
                  "reading_direction": "rtl", "page_width_mm": 123},
        "pages": [{"page": 1, "panels": panels}], "extension": "keep",
    })
    return folder


def read_book(book):
    return json.loads((book / "manifest.json").read_text(encoding="utf8"))


def test_stale_scene_put_is_rejected_and_legacy_client_still_works(book):
    async def run():
        daemon = EmbeddedDaemonServer(host="127.0.0.1", port=0, projects_dir=book.parent,
                                      register_discovery=False, release_vram_on_stop=False)
        info = daemon.start()
        try:
            url = f"{info['url']}/api/workbench/projects/harbor/pages/1/scene"
            async with aiohttp.ClientSession(headers={"Authorization": f"Bearer {info['token']}"}) as client:
                scene = (await (await client.get(url)).json())["scene"]
                payload = {"bubbles": scene["bubbles"], "base_revision": scene["revision"]}
                first, second = await asyncio.gather(client.put(url, json=payload), client.put(url, json=payload))
                assert sorted([first.status, second.status]) == [200, 409]
                loser = await (first if first.status == 409 else second).json()
                assert loser["code"] == "scene_conflict" and loser["revision"] == scene["revision"] + 1
                assert (await client.put(url, json={"base_revision": "bad"})).status == 400
                assert (await client.put(url, json={"bubbles": scene["bubbles"]})).status == 200
        finally:
            daemon.stop()

    asyncio.run(run())


@pytest.mark.parametrize("replace_art", [True, False])
def test_qa_only_commits_current_artwork(book, monkeypatch, replace_art):
    async def critic(*args, **kwargs):
        project_service.save_workbench_panel_params(book, "p1_2", {"prompt_natural": "new prompt"})
        if replace_art:
            Image.new("RGB", (75, 50), "white").save(book / "panels/p1_1.png")
        return {"score": 88}

    monkeypatch.setattr(qa, "_call_vlm_visual_critic", critic)
    result = asyncio.run(qa.inspect_panel_visual_consistency(
        session=object(), projects_dir=book.parent, project_id=book.name,
        panel_id="p1_1", vlm_config={"provider": "mock"},
    ))
    panels = read_book(book)["pages"][0]["panels"]
    assert panels[1]["prompt_natural"] == "new prompt"
    assert result["qa_persisted"] is not replace_art
    assert ("qa_score" in panels[0]) is not replace_art
    assert ("p1_1" in project_service.load_workbench_meta(book)["panels"]) is not replace_art


def test_incomplete_qa_and_safe_draft(book):
    publish = project_service.export_project_publishing_suite
    original = publish(book.parent, book.name, formats=["pdf", "cbz"])
    before = Path(original["pdf_path"]).read_bytes()
    (book / "panels/p1_2.png").unlink()
    report = asyncio.run(qa.inspect_project_visual_consistency(
        session=None, projects_dir=book.parent, project_id=book.name, persist_qa=False))
    assert not report["passed"] and not report["complete"] and report["coverage"] == .5
    assert report["health_level"] == "pending"
    with pytest.raises(project_service.IncompleteArtwork) as caught:
        publish(book.parent, book.name, formats=["pdf"])
    assert caught.value.report["missing_panels"] == ["p1_2"]
    (book / "panels/p1_1.png").write_bytes(b"broken")
    with pytest.raises(project_service.IncompleteArtwork) as caught:
        publish(book.parent, book.name, formats=["cbz"])
    assert caught.value.report["invalid_panels"] == ["p1_1"]
    draft = publish(book.parent, book.name, formats=["pdf", "cbz"], allow_draft=True)
    assert draft["draft"] and draft["pdf_path"].endswith("_draft.pdf")
    assert draft["cbz_path"].endswith("_draft.cbz")
    assert Path(original["pdf_path"]).read_bytes() == before


def test_language_switch_cannot_return_stale_pdf(book):
    project = book.parent, book.name
    sc = scene_store.load_page_scene(*project, 1)
    for n, item in enumerate(sc["bubbles"]):
        localization.update_bubble_translation(*project, 1, item["id"], "en", f"Hello {n}", recompose=False)
    localization.set_project_active_language(*project, "en", recompose=False)
    publish = project_service.export_project_publishing_suite
    def export(lang):
        result = publish(*project, language=lang, formats=["pdf"])
        assert result["pdf_url"] and result["pdf_path"].endswith(f"_{lang}.pdf")
        data = Path(result["pdf_path"]).read_bytes()
        assert b"/Outlines" in data
        assert (b"/TwoPageRight" if lang == "zh" else b"/TwoPageLeft") in data
        width = float(re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)", data)[1])
        assert width * 25.4 / 72 == pytest.approx(123, abs=0.1)
        return re.findall(rb"\xff\xd8\xff.*?\xff\xd9", data, re.S)
    zh = export("zh")
    assert zh and zh != export("en")
    assert export("zh") == zh
    assert read_book(book)["extension"] == "keep"
    assert scene_store.load_page_scene(*project, 1)["active_language"] == "en"


def test_late_cancel_preserves_terminal_state(book):
    jm = WorkbenchJobManager(book.parent, "")
    for status in ("done", "failed", "cancelled"):
        jm.jobs["finished"] = {"status": status, "events": []}
        assert not jm.cancel_job("finished")
        assert jm.jobs["finished"] == {"status": status, "events": []}
