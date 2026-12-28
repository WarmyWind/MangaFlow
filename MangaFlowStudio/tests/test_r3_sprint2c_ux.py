from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from PIL import Image

from mangaflow_studio_core import bgm_studio, upload_service


def test_comic_inspect_default_suggested_range_is_fast_4_pages(tmp_path: Path) -> None:
    img_dir = tmp_path / "comic_pages"
    img_dir.mkdir()
    for i in range(1, 13):
        Image.new("RGB", (200, 300), (240, 240, 240)).save(img_dir / f"p_{i:02d}.png")
    info = upload_service.inspect_comic_source([img_dir])
    assert info["total_pages"] == 12
    assert info["suggested_range"] == {"page_start": 1, "page_end": 4}
    assert info["selected_range"] == {"page_start": 1, "page_end": 4}


def test_multipart_upload_sha256_deduplicates_identical_files(tmp_path: Path) -> None:
    payload_bytes = b"MangaFlow duplicate upload test payload " * 128

    class _FakePart:
        def __init__(self, name: str, filename: str | None, data: bytes) -> None:
            self.name = name
            self.filename = filename
            self._data = data
            self._offset = 0

        async def text(self) -> str:
            return self._data.decode("utf-8")

        async def read_chunk(self, size: int = 65536) -> bytes:
            if self._offset >= len(self._data):
                return b""
            chunk = self._data[self._offset : self._offset + size]
            self._offset += len(chunk)
            return chunk

    class _FakeReader:
        def __init__(self, parts: list[_FakePart]) -> None:
            self._parts = list(parts)

        async def next(self) -> Any:
            return self._parts.pop(0) if self._parts else None

    class _FakeReq:
        def __init__(self, parts: list[_FakePart]) -> None:
            self._parts = parts

        async def multipart(self) -> _FakeReader:
            return _FakeReader(self._parts)

    async def _run() -> tuple[dict[str, Any], dict[str, Any]]:
        r1 = await upload_service.handle_multipart_upload(
            _FakeReq([_FakePart("category", None, b"novel"), _FakePart("file", "story.txt", payload_bytes)]),  # type: ignore[arg-type]
            tmp_path,
        )
        r2 = await upload_service.handle_multipart_upload(
            _FakeReq([_FakePart("category", None, b"novel"), _FakePart("file", "story_copy.txt", payload_bytes)]),  # type: ignore[arg-type]
            tmp_path,
        )
        return r1, r2

    res1, res2 = asyncio.run(_run())
    assert res1["deduplicated"] is False
    assert res2["deduplicated"] is True
    assert res1["files"][0]["path"] == res2["files"][0]["path"]


def test_share_poster_copy_matches_static_webtoon_without_fake_shonen_bgm(tmp_path: Path) -> None:
    proj = tmp_path / "campus_romance"
    (proj / "pages").mkdir(parents=True)
    Image.new("RGB", (600, 850), (245, 240, 250)).save(proj / "pages" / "page_01.png")
    manifest = {
        "project_id": "campus_romance",
        "title": "微微校园测试",
        "mode": "novel2manga",
        "style": {"preset": "webtoon_color", "color_mode": "full_color"},
        "metadata": {"pacing_mode": "lyrical"},
        "pages": [{"page": 1, "panels": [{"id": "p1_1"}, {"id": "p1_2"}]}],
    }
    (proj / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    res = bgm_studio.export_project_share_poster(tmp_path, "campus_romance", theme="obsidian")
    assert res["ok"] is True
    assert Path(res["poster_path"]).is_file()
    assert res["width"] == 1200 and res["height"] == 1600
