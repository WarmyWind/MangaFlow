"""Dedicated test suite for the universal `manga2manga` comic redraw engine (Wave 1A).

Covers:
1. Universal comic ingestion (`mangaflow.core.comic_loader`):
   - Natural-sorted image directories & multi-file inputs
   - CBZ / ZIP archives (ignoring `__MACOSX` & dotfiles)
   - EPUB OPF spine-ordered extraction (and fallback)
   - Pure-Python PDF 1.4/1.5+ parser (`/ObjStm`, `/DCTDecode`, `/FlateDecode`, tiny noise filtering)
   - Pure-Python MOBI/PalmDB/EXTH parser (thumbnail, tiny icon, KF8 `BOUNDARY`, duplicate CoverOffset filtering)
   - Double-page spread detection & RTL/LTR splitting, `parse_page_range` edge cases
   - Read-only smoke tests against real local comics when available
2. Universal panel segmentation (`mangaflow.director.manga_redraw`):
   - 6+ difficult synthetic comic scenarios (asymmetric white-gutter, enclosed white-sky frames,
     cross-gutter SFX blocking, corner folio page numbers, black-gutter pages, continuous full-bleed
     3D single frames with white speech bubbles, tilted hand-drawn T-junction gutters)
   - Hybrid CV + VLM red-grid segmentation (`detect_panels_with_vlm`, `segment_page_hybrid`) with Mock LLM
   - Real comic representative page segmentation assertions when workspace samples exist
"""

from __future__ import annotations

import asyncio
import io
import json
import struct
import zipfile
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from mangaflow.core.comic_loader import (
    _PurePythonPDFReader,
    extract_comic_pages,
    inspect_comic,
    natural_sort_key,
    parse_page_range,
)
from mangaflow.core.models import ReadingDirection
from mangaflow.director.manga_redraw import (
    assess_cv_segmentation,
    detect_panels_from_page,
    detect_panels_with_vlm,
    segment_page_hybrid,
)
from mangaflow.providers.base import LLMProvider

WORKSPACE_ROOT = Path(r"D:\Projects\MangaWorkflow")
REAL_MURATA_MOBI = WORKSPACE_ROOT / "[一拳超人]第01卷.mobi"
REAL_ONE_PDF = WORKSPACE_ROOT / "[一拳超人(原作版)]第001-009話.pdf"
REAL_AURORA_DIR = WORKSPACE_ROOT / "Team Aurora"


# ======================================================================================
# Helpers for synthesizing test comics & mock VLM
# ======================================================================================

def _make_solid_png_bytes(size: tuple[int, int], rgb: tuple[int, int, int]) -> bytes:
    im = Image.new("RGB", size, rgb)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _make_solid_jpg_bytes(size: tuple[int, int], rgb: tuple[int, int, int], *, stripe: bool = True) -> bytes:
    im = Image.new("RGB", size, rgb)
    if stripe:
        # Add mild texture so JPEG payload exceeds 4KB comfortably when testing MOBI size filters
        rng = np.random.default_rng(sum(rgb) + size[0])
        noise = rng.integers(-22, 23, size=(size[1], size[0], 3), dtype=np.int16)
        arr = np.clip(np.asarray(im, dtype=np.int16) + noise, 0, 255).astype(np.uint8)
        im = Image.fromarray(arr)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _build_synthetic_pdf_15_objstm(dest: Path) -> None:
    """Build a valid PDF 1.5 file containing:
    - Page 1: /FlateDecode RGB image (300x420, red)
    - Page 2: /FlateDecode Grayscale image (300x420, bright gray)
    - Page 3: /DCTDecode JPEG image (300x420, blue)
    - Page 4: tiny 16x16 tracker icon (must be filtered out automatically!)
    With all /Page & /Pages objects stored inside a compressed /Type /ObjStm!
    """
    p1_rgb = bytes([210, 40, 40]) * (300 * 420)
    p1_stream = zlib.compress(p1_rgb)

    p2_gray = bytes([180]) * (300 * 420)
    p2_stream = zlib.compress(p2_gray)

    p3_jpg = _make_solid_jpg_bytes((300, 420), (35, 60, 220), stripe=False)

    p4_icon = zlib.compress(bytes([0, 0, 0]) * (16 * 16))

    # Build ObjStm containing Catalog(10), Pages(11), Page1(12), Page2(13), Page3(14), Page4(15)
    sub_objs: list[tuple[int, bytes]] = [
        (10, b"<</Type/Catalog/Pages 11 0 R>>"),
        (11, b"<</Type/Pages/Count 4/Kids[12 0 R 13 0 R 14 0 R 15 0 R]>>"),
        (12, b"<</Type/Page/Parent 11 0 R/MediaBox[0 0 300 420]/Resources<</XObject<</Im1 1 0 R>>>>>>"),
        (13, b"<</Type/Page/Parent 11 0 R/MediaBox[0 0 300 420]/Resources<</XObject<</Im2 2 0 R>>>>>>"),
        (14, b"<</Type/Page/Parent 11 0 R/MediaBox[0 0 300 420]/Resources<</XObject<</Im3 3 0 R>>>>>>"),
        (15, b"<</Type/Page/Parent 11 0 R/MediaBox[0 0 16 16]/Resources<</XObject<</Im4 4 0 R>>>>>>"),
    ]
    header_parts: list[bytes] = []
    body_parts: list[bytes] = []
    rel = 0
    for oid, body in sub_objs:
        header_parts.append(f"{oid} {rel}".encode("ascii"))
        body_parts.append(body + b" ")
        rel += len(body) + 1
    header_bytes = b" ".join(header_parts) + b" "
    objstm_raw = header_bytes + b"".join(body_parts)
    objstm_comp = zlib.compress(objstm_raw)

    chunks = [
        b"%PDF-1.5\n%\xe2\xe3\xcf\xd3\n",
        f"1 0 obj\n<</Type/XObject/Subtype/Image/Width 300/Height 420/ColorSpace/DeviceRGB/BitsPerComponent 8/Filter/FlateDecode/Length {len(p1_stream)}>>\nstream\n".encode("ascii"),
        p1_stream,
        b"\nendstream\nendobj\n",
        f"2 0 obj\n<</Type/XObject/Subtype/Image/Width 300/Height 420/ColorSpace/DeviceGray/BitsPerComponent 8/Filter/FlateDecode/Length {len(p2_stream)}>>\nstream\n".encode("ascii"),
        p2_stream,
        b"\nendstream\nendobj\n",
        f"3 0 obj\n<</Type/XObject/Subtype/Image/Width 300/Height 420/ColorSpace/DeviceRGB/BitsPerComponent 8/Filter/DCTDecode/Length {len(p3_jpg)}>>\nstream\n".encode("ascii"),
        p3_jpg,
        b"\nendstream\nendobj\n",
        f"4 0 obj\n<</Type/XObject/Subtype/Image/Width 16/Height 16/ColorSpace/DeviceRGB/BitsPerComponent 8/Filter/FlateDecode/Length {len(p4_icon)}>>\nstream\n".encode("ascii"),
        p4_icon,
        b"\nendstream\nendobj\n",
        f"5 0 obj\n<</Type/ObjStm/N {len(sub_objs)}/First {len(header_bytes)}/Filter/FlateDecode/Length {len(objstm_comp)}>>\nstream\n".encode("ascii"),
        objstm_comp,
        b"\nendstream\nendobj\n%%EOF\n",
    ]
    dest.write_bytes(b"".join(chunks))


def _build_synthetic_mobi(dest: Path) -> None:
    """Build a synthetic PalmDB + MOBI + EXTH comic file containing:
    - rec 0: PalmDOC + MOBI header (`first_image_index=2`) + EXTH (201 cover_offset=4, 202 thumb_offset=5)
    - rec 1: dummy text record
    - rec 2: Page 1 (red JPEG 320x460)
    - rec 3: tiny 100x100 metadata icon (must be filtered out!)
    - rec 4: Page 2 (green PNG 320x460, >4KB via mild noise)
    - rec 5: Page 3 (blue JPEG 320x460)
    - rec 6: duplicate CoverOffset (EXTH 201 = first_img + 4 -> rec 6, visually identical to Page 1 -> filtered!)
    - rec 7: ThumbOffset (EXTH 202 = first_img + 5 -> rec 7, 160x240 thumbnail -> filtered!)
    - rec 8: BOUNDARY record
    - rec 9: post-BOUNDARY dummy JPEG (must be ignored once primary pool ended!)
    """
    p1_jpg = _make_solid_jpg_bytes((320, 460), (215, 50, 50))
    tiny_icon = _make_solid_jpg_bytes((100, 100), (200, 200, 200), stripe=False)

    rng = np.random.default_rng(99)
    g_arr = np.clip(np.array([45, 195, 55], dtype=np.int16) + rng.integers(-15, 16, size=(460, 320, 3)), 0, 255).astype(np.uint8)
    buf_g = io.BytesIO()
    Image.fromarray(g_arr).save(buf_g, format="PNG")
    p2_png = buf_g.getvalue()

    p3_jpg = _make_solid_jpg_bytes((320, 460), (50, 75, 220))
    thumb_jpg = _make_solid_jpg_bytes((160, 240), (215, 50, 50))
    post_boundary_jpg = _make_solid_jpg_bytes((320, 460), (240, 240, 30))

    # Build Record 0: 16B PalmDOC + 232B MOBI header + EXTH
    palmdoc = struct.pack(">HHIHHI", 1, 0, 100, 1, 4096, 0)  # 16 bytes
    mobi_hdr = bytearray(232)
    mobi_hdr[0:4] = b"MOBI"
    struct.pack_into(">I", mobi_hdr, 4, 232)      # header_length
    struct.pack_into(">I", mobi_hdr, 8, 2)        # mobi_type
    struct.pack_into(">I", mobi_hdr, 12, 65001)   # UTF-8
    struct.pack_into(">I", mobi_hdr, 92, 2)       # first_image_index = 2 (offset 108 in rec0)
    struct.pack_into(">I", mobi_hdr, 112, 0x40)   # exth_flags (offset 128 in rec0)

    exth_recs = struct.pack(">III", 201, 12, 4) + struct.pack(">III", 202, 12, 5)
    exth_hdr = b"EXTH" + struct.pack(">II", 12 + len(exth_recs), 2) + exth_recs
    rec0 = palmdoc + bytes(mobi_hdr) + exth_hdr

    records = [
        rec0,
        b"<html><body>comic</body></html>",
        p1_jpg,
        tiny_icon,
        p2_png,
        p3_jpg,
        p1_jpg,            # rec 6 = first_image_index(2) + cover_offset(4)
        thumb_jpg,         # rec 7 = first_image_index(2) + thumb_offset(5)
        b"BOUNDARY",       # rec 8
        post_boundary_jpg, # rec 9
    ]

    pdb_hdr = bytearray(78)
    pdb_hdr[0:10] = b"TEST_COMIC"
    pdb_hdr[60:64] = b"BOOK"
    pdb_hdr[64:68] = b"MOBI"
    struct.pack_into(">H", pdb_hdr, 76, len(records))

    table_size = len(records) * 8
    cur_off = 78 + table_size
    rec_table = bytearray()
    for i, r in enumerate(records):
        rec_table.extend(struct.pack(">II", cur_off, i))
        cur_off += len(r)

    dest.write_bytes(bytes(pdb_hdr) + bytes(rec_table) + b"".join(records))


class _MockSegmentLLM(LLMProvider):
    """Mock Vision LLM verifying grid overlay input and returning controlled JSON responses."""

    def __init__(self, response_json: dict[str, Any] | Exception) -> None:
        self.response = response_json
        self.calls: list[dict[str, Any]] = []

    async def chat_text(self, system: str, user: str, *, json_mode: bool = False, temperature: float = 0.4) -> str:
        return "{}"

    async def chat_vision(
        self,
        system: str,
        user: str,
        image_paths: list[str | Path],
        *,
        json_mode: bool = False,
        temperature: float = 0.3,
    ) -> str:
        # Verify the red coordinate grid image exists and is readable at call time
        grid_sizes: list[tuple[int, int]] = []
        has_red_grid = False
        for ip in image_paths:
            im = Image.open(ip).convert("RGB")
            grid_sizes.append(im.size)
            arr = np.asarray(im)
            # Check for red grid overlay pixels (R high, G/B low)
            if int(np.sum((arr[:, :, 0] > 180) & (arr[:, :, 1] < 90) & (arr[:, :, 2] < 90))) > 50:
                has_red_grid = True
        self.calls.append({"user": user, "grid_sizes": grid_sizes, "has_red_grid": has_red_grid})
        if isinstance(self.response, Exception):
            raise self.response
        return json.dumps(self.response, ensure_ascii=False)

    async def health_check(self) -> dict[str, Any]:
        return {"ok": True}


# ======================================================================================
# 1. `comic_loader.py` Unit Tests
# ======================================================================================

def test_parse_page_range_valid_and_errors():
    assert parse_page_range(None, 5) == [1, 2, 3, 4, 5]
    assert parse_page_range("", 5) == [1, 2, 3, 4, 5]
    assert parse_page_range("1-5", 10) == [1, 2, 3, 4, 5]
    assert parse_page_range("2, 4, 7-9", 10) == [2, 4, 7, 8, 9]
    assert parse_page_range("10-", 12) == [10, 11, 12]
    assert parse_page_range("-4", 10) == [1, 2, 3, 4]
    # Deduplicates while preserving user order
    assert parse_page_range("3,1-4,2", 10) == [3, 1, 2, 4]

    for bad in ("0-2", "5-2", "1-11", "11", "abc", "-", "1-2-3"):
        with pytest.raises(ValueError):
            parse_page_range(bad, 10)
    with pytest.raises(ValueError):
        parse_page_range("1-2", 0)


def test_comic_loader_directory_natural_sort_and_spread_splitting(tmp_path: Path):
    img_dir = tmp_path / "chap1"
    img_dir.mkdir()
    # Deliberately create page_10 before page_2, plus hidden junk file and a 2-color spread
    Image.new("RGB", (300, 420), (200, 30, 30)).save(img_dir / "page_1.png")
    Image.new("RGB", (300, 420), (30, 200, 30)).save(img_dir / "page_2.png")
    # Page 10 is a wide double-page spread: LEFT=yellow, RIGHT=blue
    spread = Image.new("RGB", (800, 500), (230, 220, 30))
    ImageDraw.Draw(spread).rectangle([400, 0, 799, 499], fill=(30, 60, 230))
    spread.save(img_dir / "page_10.png")
    (img_dir / ".DS_Store").write_bytes(b"junk")

    assert natural_sort_key("page_2.png") < natural_sort_key("page_10.png")

    info = inspect_comic([img_dir])
    assert info.format == "images"
    assert info.total_pages == 3
    assert info.spread_count == 1
    assert [p.label for p in info.pages] == ["page_1.png", "page_2.png", "page_10.png"]
    assert info.pages[2].is_spread is True
    assert info.to_dict()["spread_count"] == 1

    # RTL spread split: page 10 splits into RIGHT (blue) first, then LEFT (yellow)
    out_rtl = extract_comic_pages(
        [img_dir],
        tmp_path / "rtl_out",
        page_range="2-3",
        split_spreads=True,
        reading_direction=ReadingDirection.RTL,
    )
    assert len(out_rtl) == 3  # page_2 + page_10_right + page_10_left
    assert Image.open(out_rtl[0]).getpixel((100, 100)) == (30, 200, 30)
    assert Image.open(out_rtl[1]).getpixel((100, 100)) == (30, 60, 230)   # Right half first in RTL!
    assert Image.open(out_rtl[2]).getpixel((100, 100)) == (230, 220, 30)  # Left half second in RTL!

    # LTR spread split: LEFT (yellow) first, then RIGHT (blue), with max_pages cap
    out_ltr = extract_comic_pages(
        [img_dir],
        tmp_path / "ltr_out",
        page_range="3",
        split_spreads=True,
        reading_direction=ReadingDirection.LTR,
    )
    assert len(out_ltr) == 2
    assert Image.open(out_ltr[0]).getpixel((100, 100)) == (230, 220, 30)  # Left half first in LTR!
    assert Image.open(out_ltr[1]).getpixel((100, 100)) == (30, 60, 230)   # Right half second in LTR!

    capped = extract_comic_pages([img_dir], tmp_path / "cap_out", max_pages=2)
    assert len(capped) == 2


def test_comic_loader_cbz_and_epub_spine_order(tmp_path: Path):
    # 1) CBZ with __MACOSX junk and unsorted numbering
    cbz_path = tmp_path / "vol1.cbz"
    with zipfile.ZipFile(cbz_path, "w") as zf:
        zf.writestr("__MACOSX/._p1.png", b"junk")
        zf.writestr(".hidden.png", b"junk")
        zf.writestr("ch1/p10.png", _make_solid_png_bytes((240, 340), (30, 30, 210)))
        zf.writestr("ch1/p2.png", _make_solid_png_bytes((240, 340), (30, 210, 30)))
        zf.writestr("ch1/p1.png", _make_solid_png_bytes((240, 340), (210, 30, 30)))

    cbz_info = inspect_comic([cbz_path])
    assert cbz_info.format == "cbz"
    assert cbz_info.total_pages == 3
    assert [p.label for p in cbz_info.pages] == ["p1.png", "p2.png", "p10.png"]
    cbz_pages = extract_comic_pages([cbz_path], tmp_path / "cbz_out")
    assert Image.open(cbz_pages[0]).getpixel((50, 50)) == (210, 30, 30)
    assert Image.open(cbz_pages[2]).getpixel((50, 50)) == (30, 30, 210)

    # 2) EPUB whose OPF spine intentionally reverses filename alphabetical order (z_first -> a_second)
    epub_path = tmp_path / "manga.epub"
    container_xml = (
        '<?xml version="1.0"?>'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>'
        "</container>"
    )
    opf_xml = (
        '<?xml version="1.0"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
        "<manifest>"
        '<item id="pg1" href="text/p1.xhtml" media-type="application/xhtml+xml"/>'
        '<item id="pg2" href="text/p2.xhtml" media-type="application/xhtml+xml"/>'
        '<item id="img_z" href="images/z_first.png" media-type="image/png"/>'
        '<item id="img_a" href="images/a_second.png" media-type="image/png"/>'
        "</manifest>"
        '<spine><itemref idref="pg1"/><itemref idref="pg2"/></spine>'
        "</package>"
    )
    with zipfile.ZipFile(epub_path, "w") as zf:
        zf.writestr("META-INF/container.xml", container_xml)
        zf.writestr("OEBPS/content.opf", opf_xml)
        zf.writestr("OEBPS/text/p1.xhtml", '<html><body><img src="../images/z_first.png"/></body></html>')
        zf.writestr("OEBPS/text/p2.xhtml", '<html><body><svg><image xlink:href="../images/a_second.png"/></svg></body></html>')
        zf.writestr("OEBPS/images/z_first.png", _make_solid_png_bytes((240, 340), (220, 40, 40)))
        zf.writestr("OEBPS/images/a_second.png", _make_solid_png_bytes((240, 340), (40, 40, 220)))

    epub_info = inspect_comic([epub_path])
    assert epub_info.format == "epub"
    assert [p.label for p in epub_info.pages] == ["z_first.png", "a_second.png"]
    epub_pages = extract_comic_pages([epub_path], tmp_path / "epub_out")
    assert Image.open(epub_pages[0]).getpixel((50, 50)) == (220, 40, 40)
    assert Image.open(epub_pages[1]).getpixel((50, 50)) == (40, 40, 220)


def test_comic_loader_pure_python_pdf_objstm_flate_dct_and_synthetic_mobi(tmp_path: Path):
    # 1) Pure-Python PDF 1.5 with /ObjStm + /FlateDecode RGB & Gray + /DCTDecode + 16x16 tracker icon
    pdf_path = tmp_path / "synth_15.pdf"
    _build_synthetic_pdf_15_objstm(pdf_path)

    reader = _PurePythonPDFReader(pdf_path)
    assert len(reader.entries) == 3  # 16x16 icon filtered!
    im0 = reader.decode_image(reader.entries[0])
    im1 = reader.decode_image(reader.entries[1])
    im2 = reader.decode_image(reader.entries[2])
    assert im0.size == (300, 420) and im0.getpixel((50, 50)) == (210, 40, 40)
    assert im1.size == (300, 420) and im1.getpixel((50, 50)) == (180, 180, 180)
    assert im2.size == (300, 420) and im2.getpixel((50, 50))[2] > 190

    # Also test end-to-end inspect_comic & extract_comic_pages on Pillow-created PDF
    pillow_pdf = tmp_path / "pillow.pdf"
    imgs = [Image.new("RGB", (300, 400), c) for c in ((200, 50, 50), (50, 200, 50))]
    imgs[0].save(pillow_pdf, save_all=True, append_images=imgs[1:])
    p_info = inspect_comic([pillow_pdf])
    assert p_info.format == "pdf" and p_info.total_pages == 2
    p_out = extract_comic_pages([pillow_pdf], tmp_path / "pdf_out", page_range="2")
    assert len(p_out) == 1 and Image.open(p_out[0]).getpixel((50, 50))[1] > 180

    # 2) Pure-Python MOBI with tiny icon, duplicate EXTH 201 cover, EXTH 202 thumbnail, and KF8 BOUNDARY
    mobi_path = tmp_path / "synth.mobi"
    _build_synthetic_mobi(mobi_path)
    m_info = inspect_comic([mobi_path])
    assert m_info.format == "mobi"
    assert m_info.total_pages == 3  # Only the 3 genuine pages kept!
    m_out = extract_comic_pages([mobi_path], tmp_path / "mobi_out")
    assert len(m_out) == 3
    p1_rgb = Image.open(m_out[0]).getpixel((160, 230))
    p2_rgb = Image.open(m_out[1]).getpixel((160, 230))
    p3_rgb = Image.open(m_out[2]).getpixel((160, 230))
    assert p1_rgb[0] > 170 and p1_rgb[1] < 90
    assert p2_rgb[1] > 160 and p2_rgb[0] < 90
    assert p3_rgb[2] > 180 and p3_rgb[0] < 90


# ======================================================================================
# 2. Universal Panel Segmentation Unit Tests (6+ Difficult Synthetic Scenarios + Hybrid)
# ======================================================================================

def test_segmentation_6_challenging_synthetic_comic_scenarios(tmp_path: Path):
    # Scenario 1: Classic asymmetric white-gutter Japanese manga page (RTL & LTR)
    s1 = Image.new("RGB", (800, 1130), (255, 255, 255))
    d = ImageDraw.Draw(s1)
    for (x, y, w, h), col in [
        ((36, 36, 728, 350), (190, 190, 190)),
        ((412, 414, 352, 680), (150, 170, 210)),
        ((36, 414, 354, 325), (210, 160, 160)),
        ((36, 767, 354, 327), (160, 210, 160)),
    ]:
        d.rectangle([x, y, x + w, y + h], fill=col, outline=(0, 0, 0), width=4)
    p1 = tmp_path / "s1_asymmetric.png"
    s1.save(p1)
    _, r1_rtl = detect_panels_from_page(p1, reading_direction=ReadingDirection.RTL)
    _, r1_ltr = detect_panels_from_page(p1, reading_direction=ReadingDirection.LTR)
    assert len(r1_rtl) == 4 and len(r1_ltr) == 4
    assert r1_rtl[0][1] < r1_rtl[1][1]  # Top wide first
    assert r1_rtl[1][0] > r1_rtl[2][0]  # RTL: right tall panel before left column
    assert r1_ltr[1][0] < r1_ltr[3][0] and r1_ltr[2][0] < r1_ltr[3][0]  # LTR: left column (top->bot) before right tall panel
    assert r1_ltr[1][1] < r1_ltr[2][1]

    # Scenario 2: Enclosed pure-white interior sky + black frame borders (MUST NOT over-split white interiors!)
    s2 = Image.new("RGB", (800, 1140), (255, 255, 255))
    d2 = ImageDraw.Draw(s2)
    frames = [(40, 40, 720, 330), (40, 400, 720, 340), (40, 770, 720, 330)]
    for x, y, w, h in frames:
        # Pure white interior with only a thin horizon line at bottom 15% and tiny bird at top 10%
        d2.rectangle([x, y, x + w, y + h], fill=(255, 255, 255), outline=(0, 0, 0), width=5)
        d2.line([(x + 80, y + 40), (x + 120, y + 55), (x + 160, y + 40)], fill=(15, 15, 15), width=4)
        d2.rectangle([x + 10, y + h - 55, x + w - 10, y + h - 6], fill=(120, 120, 120))
    p2 = tmp_path / "s2_white_sky.png"
    s2.save(p2)
    _, r2 = detect_panels_from_page(p2, reading_direction=ReadingDirection.RTL)
    assert len(r2) == 3, f"Enclosed white-sky panels were over-split: {r2}"
    assert r2[0][1] < r2[1][1] < r2[2][1]

    # Scenario 3: Cross-gutter heavy black SFX / speech bubble blocking ~25-30% of gutters
    s3 = Image.new("RGB", (800, 1140), (255, 255, 255))
    d3 = ImageDraw.Draw(s3)
    d3.rectangle([36, 36, 764, 370], fill=(215, 215, 215), outline=(0, 0, 0), width=5)
    d3.rectangle([36, 404, 764, 738], fill=(185, 185, 185), outline=(0, 0, 0), width=5)
    d3.rectangle([36, 772, 764, 1104], fill=(200, 200, 200), outline=(0, 0, 0), width=5)
    # Huge bold SFX blocks bridging the top horizontal gutter (~28% width)
    d3.rectangle([500, 320, 690, 450], fill=(15, 15, 15))
    # Speech bubble oval protruding across the lower horizontal gutter (~22% width)
    d3.ellipse([90, 690, 250, 825], fill=(255, 255, 255), outline=(0, 0, 0), width=6)
    p3 = tmp_path / "s3_cross_sfx.png"
    s3.save(p3)
    _, r3 = detect_panels_from_page(p3, reading_direction=ReadingDirection.RTL)
    assert len(r3) == 3, f"Cross-gutter SFX/bubble blocked segmentation: {r3}"

    # Scenario 4: Bottom-corner page number folio + top running header noise (MUST be filtered!)
    s4 = Image.new("RGB", (800, 1160), (255, 255, 255))
    d4 = ImageDraw.Draw(s4)
    d4.rectangle([40, 70, 760, 540], fill=(195, 195, 195), outline=(0, 0, 0), width=4)
    d4.rectangle([40, 575, 760, 1065], fill=(175, 175, 175), outline=(0, 0, 0), width=4)
    # Draw bold page-number digits in bottom-left margin (y = 1110..1138, bottom 4%)
    d4.rectangle([46, 1112, 62, 1138], fill=(15, 15, 15))
    d4.rectangle([70, 1112, 90, 1138], fill=(15, 15, 15))
    # Small top-right folio marker in top 3%
    d4.rectangle([710, 12, 755, 32], fill=(20, 20, 20))
    p4 = tmp_path / "s4_folio_noise.png"
    s4.save(p4)
    _, r4 = detect_panels_from_page(p4, reading_direction=ReadingDirection.RTL)
    assert len(r4) == 2, f"Margin folio created false panel: {r4}"
    # Bottom panel must NOT stretch down to cover the folio at y=1138!
    assert r4[-1][1] + r4[-1][3] < 1095

    # Scenario 5: Dark / black-gutter manga page (flashback / noir style)
    s5 = Image.new("RGB", (800, 1130), (8, 8, 8))
    d5 = ImageDraw.Draw(s5)
    for x, y, w, h in [(38, 38, 724, 340), (38, 412, 345, 680), (415, 412, 347, 680)]:
        d5.rectangle([x, y, x + w, y + h], fill=(210, 210, 210), outline=(250, 250, 250), width=4)
        # Put dark shadow inside panel to confirm enclosed dark shadows are NOT falsely split!
        d5.rectangle([x + 30, y + 60, x + w - 30, y + 180], fill=(12, 12, 12))
    p5 = tmp_path / "s5_dark_gutter.png"
    s5.save(p5)
    _, r5 = detect_panels_from_page(p5, reading_direction=ReadingDirection.RTL)
    assert len(r5) == 3, f"Dark-gutter segmentation failed: {r5}"
    assert r5[1][0] > r5[2][0]

    # Scenario 6: Continuous colorful full-bleed 3D CG single frame with overlaid white speech bubbles
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:1000, 0:800]
    arr6 = np.stack(
        [
            np.clip(50 + (xx * 180 // 800) + rng.integers(-12, 13, (1000, 800)), 0, 255),
            np.clip(70 + (yy * 130 // 1000) + rng.integers(-12, 13, (1000, 800)), 0, 255),
            np.clip(190 - (xx * 120 // 800) + rng.integers(-12, 13, (1000, 800)), 0, 255),
        ],
        axis=2,
    ).astype(np.uint8)
    s6 = Image.fromarray(arr6)
    d6 = ImageDraw.Draw(s6)
    # Overlay a large white speech bubble + white narration box just like 3D webcomics!
    d6.ellipse([230, 560, 560, 920], fill=(248, 248, 248), outline=(10, 10, 10), width=5)
    d6.rectangle([30, 420, 195, 630], fill=(242, 242, 242), outline=(15, 15, 15), width=4)
    p6 = tmp_path / "s6_3d_full_bleed.png"
    s6.save(p6)
    assess6 = assess_cv_segmentation(p6, reading_direction=ReadingDirection.LTR)
    assert assess6.is_full_bleed is True
    assert assess6.rects == [(0, 0, 800, 1000)]
    assert assess6.needs_vlm is False


def test_segmentation_tilted_hand_drawn_t_junction_gutter(tmp_path: Path):
    """Slightly tilted (~1.5 deg) vertical hand-drawn gutter with T-junction (tall left + 2 right panels)."""
    img = Image.new("RGB", (600, 840), (255, 255, 255))
    d = ImageDraw.Draw(img)
    # Top wide panel (white interior!)
    d.rectangle([24, 20, 576, 240], fill=(255, 255, 255), outline=(0, 0, 0), width=5)
    d.ellipse([240, 60, 420, 210], fill=(100, 100, 100))
    # Bottom-left tall panel with 1.5-deg tilted right border (x=292 at top -> x=308 at bottom)
    d.polygon([(24, 260), (292, 260), (308, 816), (24, 816)], fill=(255, 255, 255), outline=(0, 0, 0))
    d.line([(24, 260), (292, 260), (308, 816), (24, 816), (24, 260)], fill=(0, 0, 0), width=5)
    d.rectangle([60, 480, 250, 760], fill=(160, 160, 160))
    # Bottom-right upper panel
    d.polygon([(308, 260), (576, 260), (576, 526), (316, 526)], fill=(255, 255, 255), outline=(0, 0, 0))
    d.line([(308, 260), (576, 260), (576, 526), (316, 526), (308, 260)], fill=(0, 0, 0), width=5)
    # Bottom-right lower panel
    d.polygon([(316, 544), (576, 544), (576, 816), (324, 816)], fill=(255, 255, 255), outline=(0, 0, 0))
    d.line([(316, 544), (576, 544), (576, 816), (324, 816), (316, 544)], fill=(0, 0, 0), width=5)

    p = tmp_path / "tilted_t_junction.png"
    img.save(p)
    _, rects = detect_panels_from_page(p, reading_direction=ReadingDirection.RTL)
    assert len(rects) == 4, f"Tilted T-junction failed: {rects}"


def test_hybrid_and_vlm_panel_segmentation_grid_overlay_snapping_and_fallback(tmp_path: Path):
    # Clean 2-panel page with crisp black borders (offsets slightly from round 0.1 ticks to test pixel snapping!)
    img = Image.new("RGB", (800, 1000), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([44, 48, 756, 472], fill=(200, 200, 200), outline=(0, 0, 0), width=5)
    d.rectangle([44, 518, 756, 952], fill=(180, 180, 180), outline=(0, 0, 0), width=5)
    p = tmp_path / "hybrid_test.png"
    img.save(p)

    # 1) High-confidence CV page in mode="hybrid" MUST NOT invoke VLM (0 LLM calls!)
    llm_unused = _MockSegmentLLM({"is_single_frame": False, "panels": []})
    _, r_hyb = asyncio.run(segment_page_hybrid(p, llm_unused, mode="hybrid", reading_direction=ReadingDirection.RTL))
    assert len(r_hyb) == 2
    assert len(llm_unused.calls) == 0

    # 2) mode="vlm" renders the 0.1-step red grid overlay, calls VLM, snaps imprecise coords to real borders,
    #    deduplicates overlapping VLM boxes, and drops tiny noise boxes!
    llm_vlm = _MockSegmentLLM(
        {
            "is_single_frame": False,
            "panels": [
                {"box": [0.06, 0.53, 0.94, 0.94], "note": "bottom slightly inset"},
                {"box": [0.06, 0.06, 0.94, 0.46], "note": "top slightly inset"},
                {"box": [0.061, 0.061, 0.939, 0.459], "note": "duplicate box"},
                {"box": [0.02, 0.97, 0.08, 0.99], "note": "tiny page number"},
            ],
        }
    )
    _, r_vlm = asyncio.run(segment_page_hybrid(p, llm_vlm, mode="vlm", reading_direction=ReadingDirection.RTL))
    assert len(llm_vlm.calls) == 1
    assert llm_vlm.calls[0]["has_red_grid"] is True
    assert len(r_vlm) == 2
    assert r_vlm[0][1] < r_vlm[1][1]  # Sorted top-to-bottom!
    # Verify pixel edge snapping pulled y0 from ~60px (0.06*1000) cleanly onto the real border at ~48px!
    assert abs(r_vlm[0][1] - 48) <= 8

    # 3) VLM error safely falls back to CV rects without crashing
    llm_err = _MockSegmentLLM(RuntimeError("network timeout"))
    _, r_fb = asyncio.run(detect_panels_with_vlm(p, llm_err, cv_hint_rects=r_hyb))
    assert r_fb == r_hyb

    # 4) Invalid mode raises ValueError cleanly
    with pytest.raises(ValueError):
        asyncio.run(segment_page_hybrid(p, None, mode="bogus"))


# ======================================================================================
# 3. Read-Only Real-Comic Smoke & Representative Segmentation Quality Tests
# ======================================================================================

@pytest.mark.skipif(not REAL_MURATA_MOBI.is_file(), reason="Real MOBI sample not present in workspace")
def test_real_mobi_inspect_and_representative_pages_segmentation(tmp_path: Path):
    info = inspect_comic([REAL_MURATA_MOBI])
    assert info.format == "mobi"
    assert info.total_pages >= 190
    assert all(min(p.width, p.height) >= 250 for p in info.pages)

    # Extract pages 15 & 16 (p15: 3 wide tiers + protruding bubbles + folio "13";
    # p16: open-bleed white-sky top-left + top-right + bottom + folio "14")
    extracted = extract_comic_pages([REAL_MURATA_MOBI], tmp_path / "mobi_p15_16", page_range="15-16")
    assert len(extracted) == 2

    (w15, h15), r15 = detect_panels_from_page(extracted[0], reading_direction=ReadingDirection.RTL)
    assert len(r15) == 3, f"Expected 3 panels on MOBI p15, got {r15}"
    assert r15[0][1] < r15[1][1] < r15[2][1]
    assert (r15[-1][1] + r15[-1][3]) < h15 * 0.96  # Folio "13" excluded!

    (_, h16), r16 = detect_panels_from_page(extracted[1], reading_direction=ReadingDirection.RTL)
    assert len(r16) == 3, f"Expected 3 panels on MOBI p16 (white bleed intact), got {r16}"
    assert r16[0][0] > r16[1][0]  # RTL: top-right panel before top-left panel!
    assert r16[2][1] > r16[0][1]  # Bottom wide panel last!


@pytest.mark.skipif(not REAL_ONE_PDF.is_file(), reason="Real PDF sample not present in workspace")
def test_real_pdf_inspect_and_representative_pages_segmentation(tmp_path: Path):
    info = inspect_comic([REAL_ONE_PDF])
    assert info.format == "pdf"
    assert info.total_pages == 135  # 16x16 tracker icon filtered automatically

    # Extract pages 1 & 2 (p1: enclosed white sky; p2: 4-panel T-junction with tilted gutter + bold SFX)
    extracted = extract_comic_pages([REAL_ONE_PDF], tmp_path / "pdf_p1_2", page_range="1-2")
    assert len(extracted) == 2

    _, r1 = detect_panels_from_page(extracted[0], reading_direction=ReadingDirection.RTL)
    assert len(r1) == 2, f"Expected 2 panels on PDF p1 (white sky enclosed), got {r1}"

    _, r2 = detect_panels_from_page(extracted[1], reading_direction=ReadingDirection.RTL)
    assert len(r2) == 4, f"Expected 4 panels on PDF p2 (tilted gutter + cross-border SFX), got {r2}"


@pytest.mark.skipif(not REAL_AURORA_DIR.is_dir(), reason="Real Team Aurora dir not present in workspace")
def test_real_3d_dir_inspect_and_full_bleed_single_frame_segmentation():
    info = inspect_comic([REAL_AURORA_DIR])
    assert info.format == "images"
    assert info.total_pages == 33
    assert info.pages[0].label == "Aurora_17_01.webp"
    assert info.pages[4].label == "Aurora_17_05.webp"

    p5 = Path(info.pages[4].source_ref)
    assess = assess_cv_segmentation(p5, reading_direction=ReadingDirection.LTR)
    assert assess.is_full_bleed is True
    assert len(assess.rects) == 1
    assert assess.rects[0] == (0, 0, info.pages[4].width, info.pages[4].height)


# ======================================================================================
# 4. Wave 1B Tests: 3D Styles, Mode-Aware Nano Banana Prompts, Redraw Director
#    (preserve / repanel / recompose), Shared Zero-GCP Queue + Sync, CLI & QA
# ======================================================================================

def test_wave1b_styles_3d_prompt_compiler_and_nano_banana_source_note(tmp_path: Path):
    from mangaflow.core.config import NanoBananaConfig
    from mangaflow.core.models import (
        CharacterBible,
        CharacterLayeredSlots,
        LocationBible,
        PageSpec,
        PanelRole,
        PanelSpec,
        ProjectManifest,
        RedrawMode,
        SourceDomain,
    )
    from mangaflow.core.styles import build_style_spec, is_3d_style, list_style_presets
    from mangaflow.director.prompt_compiler import (
        build_source_ref_note,
        compile_character_sheet_prompt,
        compile_location_sheet_prompt,
        compile_panel_prompts,
    )
    from mangaflow.providers.base import ImageGenRequest, ReferenceAttachment
    from mangaflow.providers.nano_banana import NanoBananaProvider, build_reference_preamble

    presets = {p["id"] for p in list_style_presets()}
    assert {"cinematic_3d_comic", "stylized_3d_anime"}.issubset(presets)
    assert len(presets) >= 14

    s3d = build_style_spec("cinematic_3d_comic")
    s3d_anime = build_style_spec("stylized_3d_anime")
    s_mono = build_style_spec("monochrome_seinen")
    assert is_3d_style(s3d) is True
    assert is_3d_style(s3d_anime) is True
    assert is_3d_style(s_mono) is False
    assert is_3d_style(s_mono, RedrawMode.TWO_D_TO_3D) is True
    assert is_3d_style(s3d, RedrawMode.THREE_D_TO_2D) is False

    ch = CharacterBible(
        id="c1",
        name="战士",
        gender_tag="1boy",
        slots=CharacterLayeredSlots(head="short spiky dark hair, sharp eyes", upper="cape and bodysuit"),
    )
    loc = LocationBible(id="l1", name="废墟街道", lighting="dramatic sunset volumetric light", architecture_and_props="cracked asphalt, ruined buildings")

    # 1) 2D-to-3D MUST NOT put `3d render` in negative_prompt, and MUST suppress flat 2D outlines!
    p_3d = PanelSpec(
        id="p1_1", page=1, index_in_page=1, role=PanelRole.IMPACT,
        character_ids=["c1"], location_id="l1",
        redraw_source_path="src.png", redraw_mode=RedrawMode.TWO_D_TO_3D,
        source_erase_hints="top-left white speech bubble, bottom-right scanlation seal",
        action_and_expression="leaping over rubble with clenched fist",
    )
    m_3d = ProjectManifest(project_id="m3d", title="3D Test", mode="manga2manga", style=s3d, characters=[ch], locations=[loc], pages=[PageSpec(page=1, panels=[p_3d])])
    nat3d, dan3d, neg3d = compile_panel_prompts(p_3d, m_3d)
    assert "2D-TO-3D CGI RECONSTRUCTION" in nat3d
    assert "EXPLICIT SOURCE ARTIFACT ERASURE" in nat3d and "scanlation seal" in nat3d
    assert "3d render" not in neg3d.lower()
    assert "flat 2d drawing" in neg3d.lower() and "2d ink outline" in neg3d.lower()
    assert "pbr materials" in dan3d.lower()

    cnat3d, _, cneg3d = compile_character_sheet_prompt(ch, s3d, is_redraw=True, redraw_mode=RedrawMode.TWO_D_TO_3D)
    assert "3D CGI character turnaround" in cnat3d and "3d render" not in cneg3d.lower()
    lnat3d, _, lneg3d = compile_location_sheet_prompt(loc, s3d, is_redraw=True, redraw_mode=RedrawMode.TWO_D_TO_3D)
    assert "3D CGI environment" in lnat3d and "3d render" not in lneg3d.lower()

    # 2) Remaster, Colorize, and Recompose prompt compilation
    p_rem = PanelSpec(
        id="p1_1", page=1, index_in_page=1, role=PanelRole.MEDIUM,
        character_ids=["c1"], redraw_source_path="sketch.png",
        redraw_mode=RedrawMode.REMASTER, source_domain=SourceDomain.SKETCH,
        redraw_layout_mode="recompose", pose_fidelity="auto",
        action_and_expression="dramatic low-angle confrontation",
    )
    m_rem = ProjectManifest(project_id="mrem", title="Remaster", mode="manga2manga", style=s_mono, characters=[ch], pages=[PageSpec(page=1, panels=[p_rem])])
    nat_rem, _, _ = compile_panel_prompts(p_rem, m_rem)
    assert "COMMERCIAL MANGA REMASTERING" in nat_rem
    assert "CINEMATIC RECOMPOSITION" in nat_rem
    assert "story-beat" in nat_rem  # pose_fidelity="auto" + recompose -> creative!

    p_col = PanelSpec(
        id="p1_1", page=1, index_in_page=1, role=PanelRole.MEDIUM,
        redraw_source_path="bw.png", redraw_mode=RedrawMode.COLORIZE, pose_fidelity="auto",
        action_and_expression="quiet dialogue",
    )
    m_col = ProjectManifest(project_id="mcol", title="Colorize", mode="manga2manga", style=build_style_spec("full_color_anime"), pages=[PageSpec(page=1, panels=[p_col])])
    nat_col, _, _ = compile_panel_prompts(p_col, m_col)
    assert "FAITHFUL B&W-TO-FULL-COLOR COLORIZATION" in nat_col
    assert "Strictly preserve" in nat_col  # pose_fidelity="auto" + colorize -> strict!

    # 3) Nano Banana mode-aware Image 1 source_ref_note & style_anchor preamble
    src_img = tmp_path / "src.png"
    anc_img = tmp_path / "anc.png"
    Image.new("RGB", (64, 64), (180, 180, 180)).save(src_img)
    Image.new("RGB", (64, 64), (120, 140, 180)).save(anc_img)

    note = build_source_ref_note(RedrawMode.REMASTER, pose_fidelity="balanced", layout_mode="preserve")
    assert "rough storyboard draft" in note
    nb = NanoBananaProvider(NanoBananaConfig())
    req = ImageGenRequest(
        panel_id="p1_1", prompt_natural="test", prompt_danbooru="test",
        source_image_path=str(src_img),
        references=[ReferenceAttachment(id="anc", path=str(anc_img), role="style_anchor", name="Anchor p1_1")],
        metadata={"source_ref_note": note},
    )
    atts = nb._collect_attachments(req)
    assert len(atts) == 2
    assert atts[0].note == note
    pre = build_reference_preamble(atts)
    assert "rough storyboard draft" in pre
    assert "established style and palette anchor panel" in pre


def test_wave1b_redraw_director_preserve_repanel_recompose_and_global_crop_selection(tmp_path: Path):
    from mangaflow.core.models import RedrawLayoutMode, RedrawMode
    from mangaflow.core.styles import build_style_spec
    from mangaflow.core.validator import validate_manifest
    from mangaflow.director.manga_redraw import MangaRedrawDirector

    # Create 2 synthetic 2-panel pages
    src_pages: list[Path] = []
    for pg in (1, 2):
        im = Image.new("RGB", (800, 1120), (255, 255, 255))
        d = ImageDraw.Draw(im)
        d.rectangle([36, 36, 764, 520], fill=(195, 195, 195), outline=(0, 0, 0), width=5)
        d.rectangle([36, 560, 764, 1084], fill=(175, 175, 175), outline=(0, 0, 0), width=5)
        p = tmp_path / f"src_page_{pg}.png"
        im.save(p)
        src_pages.append(p)

    class _MockRedrawDirectorLLM(LLMProvider):
        def __init__(self) -> None:
            self.vision_calls = 0
            self.recompose_calls = 0
            self.reconcile_calls = 0

        async def chat_text(self, system: str, user: str, *, json_mode: bool = False, temperature: float = 0.4) -> str:
            if "全话全局回溯融合" in system or "character_merges" in system:
                self.reconcile_calls += 1
                return "{}"
            self.recompose_calls += 1
            return json.dumps(
                {
                    "panels": [
                        {
                            "index_in_page": 1,
                            "role": "impact",
                            "camera_angle": "low-angle",
                            "gaze_direction": "looking off-panel",
                            "action_and_expression": "dramatic upgraded low-angle wide shot in ruins",
                            "bubble_headroom_hint": "open turbulent sky at top right",
                        },
                        {
                            "index_in_page": 2,
                            "role": "closeup",
                            "camera_angle": "dutch-angle",
                            "gaze_direction": "looking at another",
                            "action_and_expression": "intense dutch-angle facial close-up",
                            "bubble_headroom_hint": "dark shadow margin on left",
                        },
                    ]
                },
                ensure_ascii=False,
            )

        async def chat_vision(self, system: str, user: str, image_paths, *, json_mode: bool = False, temperature: float = 0.3) -> str:
            self.vision_calls += 1
            page_no = ((self.vision_calls - 1) % 2) + 1
            if page_no == 1:
                return json.dumps(
                    {
                        "page_summary": "第1页开场",
                        "glossary_updates": {"A-City": "A市"},
                        "location": {
                            "id": "loc_city",
                            "name": "废墟城市",
                            "time_of_day": "day",
                            "lighting": "harsh sunlit smoke",
                            "architecture_and_props": "collapsed buildings",
                            "best_location_panel_index": 1,
                        },
                        "characters": [
                            {
                                "id": "char_hero",
                                "name": "主角",
                                "gender_tag": "1boy",
                                "best_panel_index": 2,
                                "visibility_quality": "back",
                                "slots": {"head": "bald head, focused eyes", "upper": "yellow jumpsuit, white cape"},
                            }
                        ],
                        "panels": [
                            {
                                "index_in_page": 1,
                                "role": "establishing",
                                "beat_summary": "城市废墟远景",
                                "character_ids": [],
                                "action_and_expression": "ruined city skyline with smoke",
                                "source_erase_hints": "top-left SFX, bottom-right watermark",
                                "texts": [
                                    {"kind": "sfx", "text": "轰隆隆...", "pos": [0.5, 0.2]},
                                    {"kind": "narration", "text": "XX汉化组 www.demo.moe", "pos": [0.9, 0.9]},
                                    {"kind": "narration", "text": "13", "pos": [0.1, 0.95]},
                                ],
                            },
                            {
                                "index_in_page": 2,
                                "role": "medium",
                                "beat_summary": "主角背影登场",
                                "character_ids": ["char_hero"],
                                "action_and_expression": "hero seen from behind facing smoke",
                                "source_erase_hints": "right speech bubble",
                                "texts": [{"kind": "speech", "speaker": "主角", "text": "发生什么事了?", "pos": [0.75, 0.2]}],
                            },
                        ],
                    },
                    ensure_ascii=False,
                )
            return json.dumps(
                {
                    "page_summary": "第2页特写与变身",
                    "location": {"id": "loc_city", "name": "废墟城市", "best_location_panel_index": 1},
                    "characters": [
                        {
                            "id": "char_hero",
                            "name": "主角",
                            "gender_tag": "1boy",
                            "best_panel_index": 1,
                            "visibility_quality": "closeup_front",
                            "active_state": "",
                            "state_variants": {"battle_damaged": "torn white cape, scorched yellow suit"},
                            "slots": {"head": "bald head, sharp serious eyes", "upper": "yellow jumpsuit, white cape"},
                        }
                    ],
                    "panels": [
                        {
                            "index_in_page": 1,
                            "role": "closeup",
                            "beat_summary": "主角正面特写",
                            "character_ids": ["char_hero"],
                            "action_and_expression": "front close-up of hero staring calmly",
                            "texts": [{"kind": "speech", "speaker": "主角", "text": "走吧...", "pos": [0.7, 0.2]}],
                        },
                        {
                            "index_in_page": 2,
                            "role": "impact",
                            "beat_summary": "战损形态爆发",
                            "character_ids": ["char_hero"],
                            "character_states": {"char_hero": "battle_damaged"},
                            "action_and_expression": "hero charging forward in torn cape",
                            "texts": [{"kind": "shout", "speaker": "主角", "text": "接招!", "pos": [0.3, 0.2]}],
                        },
                    ],
                },
                ensure_ascii=False,
            )

        async def health_check(self) -> dict[str, Any]:
            return {"ok": True}

    style_color = build_style_spec("full_color_anime")

    # 1) PRESERVE mode + global best crop selection + watermark filtering + CJK punctuation normalization
    llm1 = _MockRedrawDirectorLLM()
    m_pres = asyncio.run(
        MangaRedrawDirector(llm1).build_redraw_manifest(
            src_pages,
            work_dir=tmp_path / "work_pres",
            project_id="pres_test",
            title="重绘测试",
            target_style=style_color,
            redraw_mode=RedrawMode.COLORIZE,
            layout_mode=RedrawLayoutMode.PRESERVE,
            pose_fidelity="auto",
            segment_mode="cv",
        )
    )
    assert len(m_pres.pages) == 2 and all(pg.template_id == "detected_redraw" for pg in m_pres.pages)
    # Global best crop MUST pick Page 2 Panel 1 (closeup_front, rank=6) over Page 1 Panel 2 (back, rank=2)!
    assert m_pres.metadata["redraw_char_source_crops"]["char_hero"].endswith("src_p2_1.png")
    assert "char_hero:battle_damaged" in m_pres.metadata["redraw_char_state_source_crops"]
    assert m_pres.metadata["redraw_loc_source_crops"]["loc_city"].endswith("src_p1_1.png")
    assert m_pres.metadata["glossary"]["A-City"] == "A市"
    # Watermark ("XX汉化组 www.demo.moe") and bare page number ("13") MUST be filtered out!
    p1_1_texts = [t.text for t in m_pres.pages[0].panels[0].texts]
    assert len(p1_1_texts) == 1 and "……" in p1_1_texts[0]
    assert m_pres.pages[0].panels[1].texts[0].text == "发生什么事了？"  # normalized to full-width CJK!
    assert m_pres.pages[0].panels[0].pose_fidelity == "strict"  # colorize + auto -> strict!
    assert m_pres.pages[0].panels[1].include_prev_panel_ref is True  # same location consecutive lock!
    assert m_pres.pages[1].panels[1].include_prev_panel_ref is False  # state switched to battle_damaged -> isolated!

    # 2) REPANEL mode: reflows 4 panels onto 2 non-repeating polygon templates (2 per page) and passes strict validator!
    llm2 = _MockRedrawDirectorLLM()
    m_rep = asyncio.run(
        MangaRedrawDirector(llm2).build_redraw_manifest(
            src_pages,
            work_dir=tmp_path / "work_rep",
            project_id="rep_test",
            title="重排测试",
            target_style=style_color,
            redraw_mode=RedrawMode.REMASTER,
            layout_mode=RedrawLayoutMode.REPANEL,
            panels_per_page=2,
            segment_mode="cv",
        )
    )
    assert len(m_rep.pages) == 2
    assert m_rep.pages[0].template_id != "detected_redraw"
    assert m_rep.pages[0].template_id != m_rep.pages[1].template_id
    vrep = validate_manifest(m_rep)
    assert vrep.ok, vrep.to_dict()

    # 3) RECOMPOSE mode: triggers director camera-upgrade pass (`chat_text`) and auto-sets `pose_fidelity="creative"`!
    llm3 = _MockRedrawDirectorLLM()
    m_rec = asyncio.run(
        MangaRedrawDirector(llm3).build_redraw_manifest(
            src_pages,
            work_dir=tmp_path / "work_rec",
            project_id="rec_test",
            title="重构分镜测试",
            target_style=style_color,
            redraw_mode=RedrawMode.REMASTER,
            layout_mode=RedrawLayoutMode.RECOMPOSE,
            panels_per_page=2,
            pose_fidelity="auto",
            segment_mode="cv",
        )
    )
    assert llm3.recompose_calls == 2  # 1 recompose director pass per repaneled page!
    assert llm3.reconcile_calls == 1
    assert m_rec.pages[0].panels[0].camera_angle == "low-angle"
    assert m_rec.pages[0].panels[0].pose_fidelity == "creative"
    assert m_rec.pages[0].panels[0].redraw_layout_mode == "recompose"
    assert "CINEMATIC RECOMPOSITION" in m_rec.pages[0].panels[0].prompt_natural


def test_wave1b_zero_gcp_render_queue_and_sync_end_to_end_both_workflows(tmp_path: Path, monkeypatch):
    from mangaflow.core.config import MangaFlowConfig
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
    from mangaflow.director.novel_adapter import NovelToMangaDirector
    from mangaflow.director.templates import materialize_template
    from mangaflow.pipeline import runner as runner_mod
    from mangaflow.pipeline.runner import MangaPipelineRunner
    from mangaflow.postprocess.ink_normalize import detect_color_cast
    from mangaflow.providers.base import ImageGenResult, ImageProvider

    class _ForbiddenCloudImageProvider(ImageProvider):
        name = "nano_banana"

        async def generate(self, req) -> ImageGenResult:
            raise AssertionError("Zero-GCP queue workflow MUST NEVER call cloud ImageProvider.generate()!")

        async def health_check(self) -> dict[str, Any]:
            return {"ok": True}

    cfg = MangaFlowConfig()
    cfg.fallback_image_provider = "none"

    # ---- A) novel2manga zero-GCP 3-wave queue + head crop + sync_renders(compose=True) ----
    style_mono = build_style_spec("monochrome_seinen")
    slots = materialize_template("classic_2_weighted_top", style_mono)
    c1 = CharacterBible(
        id="c1",
        name="阿岚",
        gender_tag="1boy",
        slots=CharacterLayeredSlots(head="short black hair", upper="dark coat", signature_anchor="eye scar"),
        state_variants={"casual": "modern hoodie, relaxed posture"},
    )
    l1 = LocationBible(id="l1", name="站台", lighting="cold rain")
    p1 = PanelSpec(
        id="p1_1", page=1, index_in_page=1, role=slots[0].suggested_role,
        polygon=slots[0].polygon, rect=slots[0].rect, bleed=slots[0].bleed,
        gen_size=slots[0].gen_size, aspect_ratio=slots[0].aspect_ratio,
        location_id="l1", character_ids=["c1"], action_and_expression="standing on wet platform",
        texts=[TextOverlay(kind=BubbleKind.SPEECH, speaker="阿岚", text="雨还没停。", pos=(0.75, 0.2))],
    )
    p2 = PanelSpec(
        id="p1_2", page=1, index_in_page=2, role=slots[1].suggested_role,
        polygon=slots[1].polygon, rect=slots[1].rect, bleed=slots[1].bleed,
        gen_size=slots[1].gen_size, aspect_ratio=slots[1].aspect_ratio,
        location_id="l1", character_ids=["c1"], character_states={"c1": "casual"},
        include_prev_panel_ref=True, action_and_expression="looking up calmly",
    )
    m_n2m = ProjectManifest(
        project_id="n2m_q", title="零GCP小说队列测试", mode="novel2manga", style=style_mono,
        characters=[c1], locations=[l1], pages=[PageSpec(page=1, template_id="classic_2_weighted_top", location_id="l1", panels=[p1, p2])],
    )
    NovelToMangaDirector.recompile_all_prompts(m_n2m)

    r_n2m = MangaPipelineRunner(cfg, tmp_path / "n2m_proj", image_provider=_ForbiddenCloudImageProvider())
    r_n2m.save_manifest(m_n2m)
    q1 = r_n2m.export_render_queue(m_n2m, stage="all")
    assert q1["schema_version"] == 1
    assert r_n2m.queue_path.is_file()
    by_id = {j["target_id"]: j for j in q1["jobs"]}
    assert by_id["ref_c1"]["wave"] == 1 and by_id["ref_l1_wide"]["wave"] == 1
    assert by_id["ref_c1_casual"]["wave"] == 2 and by_id["ref_c1_casual"]["depends_on"] == ["ref_c1"]
    assert by_id["p1_1"]["wave"] == 3 and by_id["p1_2"]["wave"] == 3
    assert "p1_1" in by_id["p1_2"]["depends_on"]
    assert "ref_c1_casual" in by_id["p1_2"]["depends_on"]

    # Simulate external subagent writing Wave 1 (deliberately yellowed JPEG to test alt-ext + monochrome normalization!)
    Image.new("RGB", (600, 400), (240, 225, 130)).save(r_n2m.refs_dir / "ref_c1.jpg", format="JPEG")
    Image.new("RGB", (640, 360), (200, 200, 200)).save(r_n2m.refs_dir / "ref_l1_wide.png", format="PNG")
    s1 = r_n2m.sync_renders(m_n2m, compose=False)
    assert set(s1["synced_refs"]) == {"ref_c1", "ref_l1_wide"}
    # Monochrome reference sheet MUST be auto-normalized to zero color cast!
    assert detect_color_cast(m_n2m.characters[0].reference_sheet_path)["has_color_cast"] is False
    # Refreshed queue MUST now contain Wave 2's auto-extracted `.head_crop_c1.png` reference!
    q2 = json.loads(r_n2m.queue_path.read_text(encoding="utf-8"))
    j_state = next(j for j in q2["jobs"] if j["target_id"] == "ref_c1_casual")
    assert len(j_state["references"]) == 1 and ".head_crop_c1.png" in j_state["references"][0]["path"]
    assert Path(j_state["references"][0]["path"]).is_file()

    # Simulate Wave 2 + Wave 3 external renders, then sync_renders(compose=True)
    Image.new("RGB", (600, 400), (190, 190, 190)).save(r_n2m.refs_dir / "ref_c1_casual.png")
    Image.new("RGB", (800, 600), (210, 210, 210)).save(r_n2m.panels_dir / "p1_1.png")
    Image.new("RGB", (800, 600), (170, 170, 170)).save(r_n2m.panels_dir / "p1_2.webp", format="WEBP")
    s2 = r_n2m.sync_renders(m_n2m, compose=True)
    assert "p1_1" in s2["synced_panels"] and "p1_2" in s2["synced_panels"]
    assert s2["queue_summary"]["pending"] == 0
    assert s2["pdf"] and Path(s2["pdf"]).is_file()
    assert s2["desu_project_zip"] and Path(s2["desu_project_zip"]).is_file()
    assert r_n2m.history.list_versions("p1_1")[0]["provider"] == "image_generator"

    # ---- B) manga2manga CBZ -> plan_only=True -> queue Image 1 source_ref_note + style_anchor -> sync_renders ----
    cbz_p = tmp_path / "mini_comic.cbz"
    pg_img = Image.new("RGB", (800, 1120), (255, 255, 255))
    d = ImageDraw.Draw(pg_img)
    d.rectangle([36, 36, 764, 520], fill=(200, 200, 200), outline=(0, 0, 0), width=5)
    d.rectangle([36, 560, 764, 1084], fill=(170, 170, 170), outline=(0, 0, 0), width=5)
    buf = io.BytesIO()
    pg_img.save(buf, format="PNG")
    with zipfile.ZipFile(cbz_p, "w") as zf:
        zf.writestr("page_01.png", buf.getvalue())

    class _MiniRedrawLLM(LLMProvider):
        async def chat_text(self, system, user, *, json_mode=False, temperature=0.4) -> str:
            return "{}"

        async def chat_vision(self, system, user, image_paths, *, json_mode=False, temperature=0.3) -> str:
            return json.dumps(
                {
                    "page_summary": "测试页",
                    "location": {"id": "loc_1", "name": "街道", "lighting": "daylight", "best_location_panel_index": 1},
                    "characters": [
                        {
                            "id": "char_1", "name": "英雄", "gender_tag": "1boy", "best_panel_index": 1,
                            "visibility_quality": "closeup_front",
                            "slots": {"head": "short black hair", "upper": "red cape"},
                        }
                    ],
                    "panels": [
                        {"index_in_page": 1, "role": "medium", "beat_summary": "登场", "character_ids": ["char_1"], "action_and_expression": "standing heroically", "texts": [{"kind": "speech", "speaker": "英雄", "text": "我来了！", "pos": [0.75, 0.2]}]},
                        {"index_in_page": 2, "role": "closeup", "beat_summary": "凝视", "character_ids": ["char_1"], "action_and_expression": "determined gaze", "texts": []},
                    ],
                },
                ensure_ascii=False,
            )

        async def health_check(self) -> dict[str, Any]:
            return {"ok": True}

    monkeypatch.setattr(runner_mod, "create_llm_provider", lambda _c: _MiniRedrawLLM())
    r_m2m = MangaPipelineRunner(cfg, tmp_path / "m2m_proj", image_provider=_ForbiddenCloudImageProvider())
    m_m2m = asyncio.run(
        r_m2m.run_manga2manga(
            [cbz_p],
            target_style=build_style_spec("cinematic_3d_comic"),
            title="CBZ转3D测试",
            redraw_mode=RedrawMode.TWO_D_TO_3D,
            segment_mode="cv",
            plan_only=True,
        )
    )
    q_m2m = json.loads(r_m2m.queue_path.read_text(encoding="utf-8"))
    j_p1 = next(j for j in q_m2m["jobs"] if j["target_id"] == "p1_1")
    assert j_p1["references"][0]["role"] == "source"
    assert "3D CGI" in j_p1["references"][0]["note"]
    assert "3d render" not in j_p1["negative_prompt"].lower()
    # Write p1_1 render, sync, and verify p1_2 queue automatically wires `prev_panel`!
    Image.new("RGB", (800, 600), (140, 170, 210)).save(r_m2m.panels_dir / "p1_1.png")
    r_m2m.sync_renders(m_m2m, compose=False)
    q_m2m_2 = json.loads(r_m2m.queue_path.read_text(encoding="utf-8"))
    j_p2 = next(j for j in q_m2m_2["jobs"] if j["target_id"] == "p1_2")
    assert any(r["role"] == "prev_panel" for r in j_p2["references"])


def test_wave1b_cli_comic_pages_queue_sync_plan_only_and_qa_redraw_audit(tmp_path: Path, capsys):
    from mangaflow import cli
    from mangaflow.core.config import MangaFlowConfig
    from mangaflow.core.models import PageSpec, PanelRole, PanelSpec, ProjectManifest, RedrawMode
    from mangaflow.core.styles import build_style_spec
    from mangaflow.core.validator import validate_manifest
    from mangaflow.qa.reviewer import EditorialQAReviewer

    valid_cfg = tmp_path / "cfg.yaml"
    MangaFlowConfig().save_yaml(valid_cfg)

    # 1) CLI parser covers all Wave 1B flags cleanly
    parser = cli.build_parser()
    a_m2m = parser.parse_args(
        [
            "manga2manga", "-c", str(valid_cfg),
            "-i", "book.pdf", "-o", str(tmp_path / "out"),
            "--page-range", "1-3", "--max-pages", "3", "--split-spreads", "--pdf-dpi", "200",
            "--segment-mode", "hybrid", "--layout-mode", "recompose", "--panels-per-page", "4",
            "--redraw-mode", "2d_to_3d", "--style", "cinematic_3d_comic",
            "--pose-fidelity", "auto", "--no-translate", "--plan-only", "--json",
        ]
    )
    assert a_m2m.page_range == "1-3" and a_m2m.max_pages == 3 and a_m2m.split_spreads is True
    assert a_m2m.segment_mode == "hybrid" and a_m2m.layout_mode == "recompose" and a_m2m.panels_per_page == 4
    assert a_m2m.redraw_mode == "2d_to_3d" and a_m2m.pose_fidelity == "auto" and a_m2m.no_translate is True
    assert a_m2m.plan_only is True and a_m2m.json is True

    a_n2m = parser.parse_args(["novel2manga", "-i", "story.txt", "-o", str(tmp_path / "out2"), "--plan-only"])
    assert a_n2m.plan_only is True

    # 2) `comic-pages` table & --json output on synthetic CBZ
    cbz_p = tmp_path / "sample.cbz"
    with zipfile.ZipFile(cbz_p, "w") as zf:
        zf.writestr("p1.png", _make_solid_png_bytes((400, 600), (200, 200, 200)))
        zf.writestr("p2_spread.png", _make_solid_png_bytes((1200, 600), (180, 180, 180)))
    assert cli.main(["comic-pages", "-i", str(cbz_p), "-c", str(valid_cfg)]) == 0
    tbl = capsys.readouterr().out
    assert "SPREAD" in tbl and "2 page(s)" in tbl
    assert cli.main(["comic-pages", "-i", str(cbz_p), "--json", "-c", str(valid_cfg)]) == 0
    cp_json = json.loads(capsys.readouterr().out)
    assert cp_json["total_pages"] == 2 and cp_json["spread_count"] == 1

    # 3) `export-queue` on nonexistent dir fails cleanly without creating directories
    ghost = tmp_path / "ghost_q"
    assert cli.main(["export-queue", "-d", str(ghost), "-c", str(valid_cfg)]) == 1
    assert not ghost.exists()

    # 4) `export-queue` + `sync-renders --compose` CLI roundtrip
    proj_dir = tmp_path / "cli_q_proj"
    proj_dir.mkdir()
    style = build_style_spec("full_color_anime")
    p_skinny = PanelSpec(
        id="p1_1", page=1, index_in_page=1, role=PanelRole.ESTABLISHING,
        rect=(20, 20, 1200, 200),  # 6:1 ultra-wide original manga strip!
        polygon=[(20, 20), (1220, 20), (1220, 220), (20, 220)],
        gen_size=(1408, 640), aspect_ratio="21:9",
        prompt_natural="panoramic city skyline", prompt_danbooru="scenery",
        redraw_source_path="orig_strip.png", redraw_mode=RedrawMode.COLORIZE,
    )
    m_strip = ProjectManifest(
        project_id="cli_q_proj", title="条形格校验测试", mode="manga2manga", style=style,
        pages=[PageSpec(page=1, template_id="detected_redraw", panels=[p_skinny])],
        metadata={"redraw_mode": "colorize", "layout_mode": "preserve"},
    )
    # Validator downgrades extreme passthrough aspect distortion to warning (ok=True)
    vrep = validate_manifest(m_strip)
    assert vrep.ok is True
    assert any(w.code in ("ASPECT_RATIO_MISMATCH", "ESTIMATED_CROP_LOSS") for w in vrep.warnings)

    (proj_dir / "manifest.json").write_text(m_strip.model_dump_json(indent=2), encoding="utf-8")
    assert cli.main(["export-queue", "-d", str(proj_dir), "--stage", "panels", "--only", "p1_1", "--json", "-c", str(valid_cfg)]) == 0
    eq_out = json.loads(capsys.readouterr().out)
    assert eq_out["summary"]["total"] == 1 and eq_out["jobs"][0]["target_id"] == "p1_1"

    (proj_dir / "panels").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (1200, 200), (110, 160, 210)).save(proj_dir / "panels" / "p1_1.png")
    assert cli.main(["sync-renders", "-d", str(proj_dir), "--compose", "--json", "-c", str(valid_cfg)]) == 0
    sr_out = json.loads(capsys.readouterr().out)
    assert sr_out["synced_panels"] == ["p1_1"] and Path(sr_out["pdf"]).is_file()

    # 5) EditorialQAReviewer injects redraw-specific audit checklist ONLY for `manga2manga`
    captured_msgs: list[str] = []

    class _CaptureQALLM(LLMProvider):
        async def chat_text(self, s, u, *, json_mode=False, temperature=0.2) -> str:
            return "{}"

        async def chat_vision(self, s, u, imgs, *, json_mode=False, temperature=0.2) -> str:
            captured_msgs.append(u)
            return json.dumps({"overall_score": 8.8, "scores": {"style_adherence": 9.0}, "passed": True, "issues": [], "notes": "great"})

        async def health_check(self) -> dict[str, Any]:
            return {"ok": True}

    reviewer = EditorialQAReviewer(_CaptureQALLM())
    asyncio.run(reviewer.review_page(m_strip, m_strip.pages[0], round_no=1))
    assert "重绘（manga2manga）专项审计清单" in captured_msgs[-1]
    assert "汉化组印章" in captured_msgs[-1]

    m_novel = m_strip.model_copy(update={"mode": "novel2manga"})
    asyncio.run(reviewer.review_page(m_novel, m_novel.pages[0], round_no=1))
    assert "重绘（manga2manga）专项审计清单" not in captured_msgs[-1]


# ======================================================================================
# 5. Round 1 Audit Regression Suite (P0-1 ~ P0-6 & P1-1 ~ P1-4)
# ======================================================================================

def test_round1_p0_1_plan_only_queue_preserves_wave2_3_refs_and_monochrome_panel_postprocess(tmp_path: Path):
    from mangaflow.core.config import MangaFlowConfig
    from mangaflow.core.models import (
        CharacterBible,
        CharacterLayeredSlots,
        LocationBible,
        PageSpec,
        PanelRole,
        PanelSpec,
        ProjectManifest,
        RedrawMode,
    )
    from mangaflow.core.styles import build_style_spec
    from mangaflow.director.novel_adapter import NovelToMangaDirector
    from mangaflow.director.templates import materialize_template
    from mangaflow.pipeline.runner import MangaPipelineRunner
    from mangaflow.postprocess.ink_normalize import detect_color_cast
    from mangaflow.providers.base import ImageGenResult, ImageProvider

    class _NoCloudProvider(ImageProvider):
        name = "nano_banana"

        async def generate(self, req) -> ImageGenResult:
            raise AssertionError("Must not call cloud generate!")

        async def health_check(self) -> dict[str, Any]:
            return {"ok": True}

    src_crop = tmp_path / "src_p1_1.png"
    Image.new("RGB", (400, 500), (200, 200, 200)).save(src_crop)

    style = build_style_spec("monochrome_seinen")
    slots = materialize_template("classic_2_weighted_top", style)
    ch = CharacterBible(
        id="c1", name="英雄", gender_tag="1boy",
        slots=CharacterLayeredSlots(head="short dark hair", upper="cape"),
        state_variants={"armor_mode": "full heavy steel armor"},
    )
    loc = LocationBible(id="l1", name="街道", lighting="harsh noon sun")
    p1 = PanelSpec(
        id="p1_1", page=1, index_in_page=1, role=PanelRole.MEDIUM,
        polygon=slots[0].polygon, rect=slots[0].rect, gen_size=slots[0].gen_size, aspect_ratio=slots[0].aspect_ratio,
        location_id="l1", character_ids=["c1"], redraw_source_path=str(src_crop), redraw_mode=RedrawMode.REMASTER,
        action_and_expression="standing in ruins",
    )
    p2 = PanelSpec(
        id="p1_2", page=1, index_in_page=2, role=PanelRole.IMPACT,
        polygon=slots[1].polygon, rect=slots[1].rect, gen_size=slots[1].gen_size, aspect_ratio=slots[1].aspect_ratio,
        location_id="l1", character_ids=["c1"], character_states={"c1": "armor_mode"},
        include_prev_panel_ref=True, redraw_source_path=str(src_crop), redraw_mode=RedrawMode.REMASTER,
        action_and_expression="charging in full armor",
    )
    m = ProjectManifest(
        project_id="p01_q", title="P0-1队列测试", mode="manga2manga", style=style,
        characters=[ch], locations=[loc],
        pages=[PageSpec(page=1, template_id="classic_2_weighted_top", location_id="l1", panels=[p1, p2])],
        metadata={"redraw_mode": "remaster"},
    )
    NovelToMangaDirector.recompile_all_prompts(m)

    cfg = MangaFlowConfig()
    cfg.fallback_image_provider = "none"
    runner = MangaPipelineRunner(cfg, tmp_path / "proj", image_provider=_NoCloudProvider())
    runner.save_manifest(m)

    # Plan-only export: NO reference or panel files exist yet on disk, yet Wave 2 & Wave 3 MUST keep full planned refs!
    q = runner.export_render_queue(m, stage="all")
    by_id = {j["target_id"]: j for j in q["jobs"]}

    # Wave 2 planned head crop ref present with exists=False & from_job="ref_c1"
    j_w2 = by_id["ref_c1_armor_mode"]
    assert len(j_w2["references"]) >= 1
    assert ".head_crop_c1.png" in j_w2["references"][0]["path"]
    assert j_w2["references"][0]["exists"] is False
    assert j_w2["references"][0]["from_job"] == "ref_c1"
    assert "Image 1:" in j_w2["reference_preamble"] and "Image 1:" in j_w2["full_prompt"]

    # Wave 3 p1_1 has source (exists=True) + planned ref_c1 (exists=False) + planned ref_l1_wide (exists=False)
    j_p1 = by_id["p1_1"]
    roles_p1 = [r["role"] for r in j_p1["references"]]
    assert roles_p1 == ["source", "character", "background"]
    assert j_p1["references"][0]["exists"] is True
    assert j_p1["references"][1]["exists"] is False and j_p1["references"][1]["from_job"] == "ref_c1"
    assert j_p1["references"][2]["exists"] is False and j_p1["references"][2]["from_job"] == "ref_l1_wide"
    assert "Image 1:" in j_p1["full_prompt"] and "Image 2:" in j_p1["full_prompt"] and "Image 3:" in j_p1["full_prompt"]
    # Monochrome panel postprocess MUST enable normalize_monochrome=True!
    assert j_p1["postprocess"]["normalize_monochrome"] is True

    # Wave 3 p1_2 has source + prev_panel (p1_1) + character state (ref_c1_armor_mode) + background
    j_p2 = by_id["p1_2"]
    roles_p2 = [r["role"] for r in j_p2["references"]]
    assert "source" in roles_p2 and "prev_panel" in roles_p2 and "character" in roles_p2 and "background" in roles_p2

    # Drop a yellowed monochrome panel into panels/p1_1.png and verify sync_renders() auto-normalizes color cast!
    Image.new("RGB", (600, 400), (242, 224, 125)).save(runner.panels_dir / "p1_1.png")
    runner.sync_renders(m, compose=False)
    assert detect_color_cast(m.get_panel("p1_1").image_path)["has_color_cast"] is False


def test_round1_p0_2_xy_cut_reading_order_nested_columns_and_real_one_page2():
    from mangaflow.director.manga_redraw import sort_rects_in_reading_order

    # 1) RTL classic L-nested page: Top wide + Right column (2 stacked) + Left tall full-height
    top = (20, 20, 760, 220)
    right_up = (410, 260, 370, 380)
    right_dn = (410, 660, 370, 380)
    left_tall = (20, 260, 370, 780)
    ordered_rtl = sort_rects_in_reading_order([left_tall, right_dn, top, right_up], ReadingDirection.RTL)
    assert ordered_rtl == [top, right_up, right_dn, left_tall]

    # 2) LTR mirror: Top wide + Left column (2 stacked) + Right tall full-height
    left_up = (20, 260, 370, 380)
    left_dn = (20, 660, 370, 380)
    right_tall = (410, 260, 370, 780)
    ordered_ltr = sort_rects_in_reading_order([right_tall, left_dn, top, left_up], ReadingDirection.LTR)
    assert ordered_ltr == [top, left_up, left_dn, right_tall]

    # 3) Real ONE PDF Page 2 regression: strict RTL [Top, Right-Upper, Right-Lower, Left-Tall]
    if REAL_ONE_PDF.is_file():
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            pages = extract_comic_pages([REAL_ONE_PDF], Path(td), page_range="2")
            _, r2 = detect_panels_from_page(pages[0], reading_direction=ReadingDirection.RTL)
            assert len(r2) == 4
            assert r2[0][1] < r2[1][1]            # #1 Top wide
            assert r2[1][0] > r2[3][0]            # #2 Right-Upper is right of #4 Left-Tall
            assert r2[2][0] > r2[3][0]            # #3 Right-Lower comes BEFORE #4 Left-Tall!
            assert r2[1][1] < r2[2][1]            # #2 Right-Upper above #3 Right-Lower


def test_round1_p0_3_p0_4_global_bible_reconcile_fake_state_fold_cloth_keep_and_inset_crop_penalties(tmp_path: Path):
    from mangaflow.core.models import CharacterBible, CharacterLayeredSlots, RedrawLayoutMode, RedrawMode
    from mangaflow.core.styles import build_style_spec
    from mangaflow.director.manga_redraw import MangaRedrawDirector
    from mangaflow.director.prompt_compiler import compile_character_sheet_prompt

    # 1) Non-costume state variant in `compile_character_sheet_prompt` MUST KEEP base upper/lower clothing!
    style_col = build_style_spec("full_color_anime")
    ch = CharacterBible(
        id="c_girl", name="少女", gender_tag="1girl",
        slots=CharacterLayeredSlots(head="twintails, brown eyes", upper="black hoodie", lower="pleated skirt, boots", signature_anchor="hair ribbons"),
        state_variants={
            "scratched_face": "dust smudges and small band-aid on cheek",
            "casual_uniform": "white sailor school uniform with navy skirt",
        },
    )
    nat_local, _, _ = compile_character_sheet_prompt(ch, style_col, state_variant="scratched_face")
    assert "black hoodie" in nat_local and "pleated skirt" in nat_local and "band-aid" in nat_local
    nat_override, _, _ = compile_character_sheet_prompt(ch, style_col, state_variant="casual_uniform")
    assert "black hoodie" not in nat_override and "sailor school uniform" in nat_override

    # 2) End-to-end `_reconcile_global_bible` + fake-state folding + partial_limb/inset crop avoidance
    pages_src: list[Path] = []
    for pg in (1, 2):
        im = Image.new("RGB", (800, 1120), (255, 255, 255))
        d = ImageDraw.Draw(im)
        d.rectangle([36, 36, 764, 520], fill=(190, 190, 190), outline=(0, 0, 0), width=5)
        d.rectangle([36, 560, 764, 1084], fill=(170, 170, 170), outline=(0, 0, 0), width=5)
        p = tmp_path / f"rec_pg_{pg}.png"
        im.save(p)
        pages_src.append(p)

    class _ReconcileLLM(LLMProvider):
        def __init__(self) -> None:
            self.v_calls = 0

        async def chat_text(self, system: str, user: str, *, json_mode: bool = False, temperature: float = 0.4) -> str:
            return json.dumps(
                {
                    "character_merges": {"char_orange_suit_01": {"into": "char_alice", "state": "hero_suit"}},
                    "location_merges": {"loc_bedroom": "loc_cabin"},
                    "dropped_states": {"char_alice": ["groggy_waking"]},
                    "characters": [
                        {
                            "id": "char_alice",
                            "name": "艾丽丝",
                            "gender_tag": "1girl",
                            "slots": {
                                "head": "blonde bun hair, blue eyes",
                                "upper": "cream cardigan over white camisole",
                                "lower": "beige pleated skirt",
                                "signature_anchor": "cube pendant necklace",
                            },
                            "state_variants": {
                                "hero_suit": "orange tactical bodysuit with white goggles and sleek combat boots"
                            },
                        }
                    ],
                    "locations": [
                        {
                            "id": "loc_cabin",
                            "name": "飞机客舱",
                            "time_of_day": "day",
                            "lighting": "soft daylight through oval aircraft windows",
                            "architecture_and_props": "plush reclining cabin seats, overhead bins, oval cabin windows",
                        }
                    ],
                },
                ensure_ascii=False,
            )

        async def chat_vision(self, system: str, user: str, image_paths, *, json_mode: bool = False, temperature: float = 0.3) -> str:
            self.v_calls += 1
            if self.v_calls == 1:
                return json.dumps(
                    {
                        "page_summary": "第1页特写惊醒",
                        "location": {"id": "loc_bedroom", "name": "卧室", "best_location_panel_index": 1},
                        "characters": [
                            {
                                "id": "char_alice", "name": "艾丽丝", "gender_tag": "1girl",
                                "best_panel_index": 1, "visibility_quality": "closeup_front", "has_inset_split": True,
                                "active_state": "crying",
                                "state_variants": {"crying": "tears rolling down cheeks", "groggy_waking": "half-closed sleepy eyes"},
                                "slots": {"head": "blonde hair", "upper": "Bare shoulders", "lower": "Not visible"},
                            }
                        ],
                        "panels": [
                            {
                                "index_in_page": 1, "role": "closeup", "beat_summary": "惊醒",
                                "character_ids": ["char_alice"], "character_states": {"char_alice": "crying"},
                                "has_inset_split": True,
                                "action_and_expression": "split-screen composition with inset panel showing char_alice crying",
                                "texts": [{"kind": "speech", "speaker": "char_alice", "text": "快醒醒!", "pos": [0.7, 0.2]}],
                            },
                            {
                                "index_in_page": 2, "role": "insert", "beat_summary": "局部腿部",
                                "character_ids": ["char_orange_suit_01"],
                                "action_and_expression": "orange booted legs stepping out",
                                "texts": [],
                            },
                        ],
                    },
                    ensure_ascii=False,
                )
            return json.dumps(
                {
                    "page_summary": "第2页机舱中景",
                    "location": {"id": "loc_cabin", "name": "飞机客舱", "best_location_panel_index": 1},
                    "characters": [
                        {
                            "id": "char_alice", "name": "艾丽丝", "gender_tag": "1girl",
                            "best_panel_index": 1, "visibility_quality": "medium_front", "has_inset_split": False,
                            "slots": {"head": "blonde bun hair", "upper": "cream cardigan", "lower": "beige skirt"},
                        },
                        {
                            "id": "char_orange_suit_01", "name": "橙衣人", "gender_tag": "1girl",
                            "best_panel_index": 2, "visibility_quality": "partial_limb",
                            "slots": {"head": "Not visible", "upper": "orange suit", "lower": "white boots"},
                        },
                    ],
                    "panels": [
                        {
                            "index_in_page": 1, "role": "medium", "beat_summary": "客舱对话",
                            "character_ids": ["char_alice"], "action_and_expression": "seated in aircraft cabin",
                            "texts": [],
                        },
                        {
                            "index_in_page": 2, "role": "full", "beat_summary": "橙衣形态",
                            "character_ids": ["char_orange_suit_01"], "action_and_expression": "posing in orange suit",
                            "texts": [],
                        },
                    ],
                },
                ensure_ascii=False,
            )

        async def health_check(self) -> dict[str, Any]:
            return {"ok": True}

    m = asyncio.run(
        MangaRedrawDirector(_ReconcileLLM()).build_redraw_manifest(
            pages_src,
            work_dir=tmp_path / "rec_work",
            project_id="reconcile_test",
            title="融合测试",
            target_style=style_col,
            redraw_mode=RedrawMode.THREE_D_TO_2D,
            layout_mode=RedrawLayoutMode.PRESERVE,
            segment_mode="cv",
        )
    )
    # Fragmented char_orange_suit_01 merged into char_alice; split loc_bedroom merged into loc_cabin!
    assert [c.id for c in m.characters] == ["char_alice"]
    assert [l.id for l in m.locations] == ["loc_cabin"]
    ch_a = m.characters[0]
    assert "cream cardigan" in ch_a.slots.upper and "Bare shoulders" not in ch_a.slots.upper
    assert "Not visible" not in ch_a.slots.lower
    # Fake emotion states ("crying", "groggy_waking") folded out; genuine costume ("hero_suit") preserved!
    assert "crying" not in ch_a.state_variants and "groggy_waking" not in ch_a.state_variants
    assert "hero_suit" in ch_a.state_variants
    # Folded crying detail merged into p1_1 action, inset phrase rewritten, char_alice ID replaced in prompt!
    p1_1 = m.pages[0].panels[0]
    assert "tears" in p1_1.action_and_expression.lower()
    assert "split-screen" not in p1_1.action_and_expression.lower()
    assert "char_alice" not in p1_1.prompt_natural
    assert p1_1.texts[0].speaker == "艾丽丝"
    # Best source crop MUST pick Page 2 Panel 1 (clean medium_front, rank=7) over Page 1 Panel 1 (has_inset_split)!
    assert m.metadata["redraw_char_source_crops"]["char_alice"].endswith("src_p2_1.png")
    # Merged panel p2_2 now points to char_alice with character_states={"char_alice": "hero_suit"}!
    assert m.pages[1].panels[1].character_ids == ["char_alice"]
    assert m.pages[1].panels[1].character_states.get("char_alice") == "hero_suit"


def test_round1_p0_5_repanel_portrait_templates_bucket_sync_validator_and_framing_harmony(tmp_path: Path):
    from mangaflow.core.models import PageSpec, PanelRole, PanelSpec, ProjectManifest, RedrawLayoutMode, RedrawMode
    from mangaflow.core.styles import build_style_spec
    from mangaflow.core.validator import validate_manifest
    from mangaflow.director.manga_redraw import _choose_best_template_for_units
    from mangaflow.director.prompt_compiler import compile_panel_prompts
    from mangaflow.director.templates import materialize_template
    from mangaflow.providers.base import pick_aspect_ratio, pick_sdxl_bucket

    # 1) Exact aspect_ratio <-> gen_size synchronization across boundary ratio 2.04!
    assert pick_aspect_ratio(204, 100) == "21:9"
    assert pick_sdxl_bucket(204, 100) == (1536, 640)  # NO longer mismatched 1344x768!

    # 2) Four 4:5 portrait source stills (1184x1440) MUST pick `balanced_4_portrait_grid` (max AR ratio <= 1.45!)
    style = build_style_spec("full_color_anime")
    portrait_units = [{"src_w": 1184, "src_h": 1440, "role": PanelRole.MEDIUM} for _ in range(4)]
    tid = _choose_best_template_for_units(portrait_units, style, last_template_id=None, recent_templates=[])
    assert tid == "balanced_4_portrait_grid"
    slots = materialize_template(tid, style)
    for s in slots:
        slot_ar = s.rect[2] / s.rect[3]
        ratio = max(slot_ar / (1184 / 1440), (1184 / 1440) / slot_ar)
        assert ratio <= 1.50, f"Slot {s.index_in_page} AR ratio {ratio:.2f} too high!"

    # 3) Validator flags SOURCE_SLOT_AR_MISMATCH error if portrait crop is crammed into a 21:9 repanel slot
    src_port = tmp_path / "port.png"
    Image.new("RGB", (400, 500), (150, 150, 150)).save(src_port)
    bad_p = PanelSpec(
        id="p1_1", page=1, index_in_page=1, role=PanelRole.MEDIUM,
        rect=(44, 44, 1152, 480), polygon=[(44, 44), (1196, 44), (1196, 524), (44, 524)],
        gen_size=(1536, 640), aspect_ratio="21:9",
        prompt_natural="scene", prompt_danbooru="scene",
        redraw_source_path=str(src_port), redraw_layout_mode="repanel",
    )
    m_bad = ProjectManifest(project_id="ar_bad", title="AR Bad", mode="manga2manga", style=style, pages=[PageSpec(page=1, template_id="cinematic_4_strips", panels=[bad_p])])
    vrep = validate_manifest(m_bad)
    assert any(e.code == "SOURCE_SLOT_AR_MISMATCH" for e in vrep.errors)

    # 4) Non-recompose redraw panels MUST NOT contradict Image 1 with `do NOT depict legs or shoes` or `cropped legs`!
    nat_r, _, neg_r = compile_panel_prompts(bad_p, m_bad)
    assert "do NOT depict legs or shoes" not in nat_r
    assert "cropped legs" not in neg_r


def test_round1_p0_6_p1_monochrome_sanitization_ltr_to_rtl_bubbles_sfx_rot_and_cli_ergonomics(tmp_path: Path, capsys):
    from mangaflow import cli
    from mangaflow.core.config import MangaFlowConfig
    from mangaflow.core.models import BubbleKind, PageSpec, PanelRole, PanelSpec, ProjectManifest, RedrawMode, TextOverlay
    from mangaflow.core.styles import build_style_spec
    from mangaflow.core.validator import validate_manifest
    from mangaflow.director.manga_redraw import _parse_texts_from_pinfo
    from mangaflow.director.prompt_compiler import (
        clean_prompt_placeholders_and_ids,
        compile_panel_prompts,
        sanitize_for_monochrome,
    )

    # 1) Monochrome sanitizer avoids `warm-shaded`, `pale light-toned`, `white/pure white`, and sanitizes `source_erase_hints`
    san = sanitize_for_monochrome("orange jacket, pale blonde hair, white/silver cape, red text")
    assert "warm" not in san.lower() and "orange" not in san.lower() and "red" not in san.lower()
    assert "pale light-toned" not in san.lower()
    assert "white/bright white" not in san.lower()

    assert clean_prompt_placeholders_and_ids("Not visible in frame, char_1 smiling, N/A", {"char_1": "阿岚"}) == "阿岚 smiling"

    style_mono = build_style_spec("monochrome_seinen")
    p_mono = PanelSpec(
        id="p1_1", page=1, index_in_page=1, role=PanelRole.MEDIUM,
        rect=(44, 44, 1152, 1666), polygon=[(44, 44), (1196, 44), (1196, 1710), (44, 1710)],
        gen_size=(832, 1216), aspect_ratio="2:3",
        redraw_source_path="src.png", redraw_mode=RedrawMode.REMASTER,
        source_erase_hints="bold red text banner and yellow corner watermark",
        action_and_expression="intense stare",
    )
    m_mono = ProjectManifest(project_id="mono_clean", title="Mono", mode="manga2manga", style=style_mono, pages=[PageSpec(page=1, template_id="full_bleed_splash", panels=[p_mono])])
    nat_m, dan_m, neg_m = compile_panel_prompts(p_mono, m_mono)
    p_mono.prompt_natural, p_mono.prompt_danbooru, p_mono.negative_prompt = nat_m, dan_m, neg_m
    v_mono = validate_manifest(m_mono)
    assert not any(w.code == "MONOCHROME_NATURAL_COLOR_LEAK" for w in v_mono.warnings), v_mono.warnings

    # 2) LTR -> RTL bubble order adaptation + SFX rotation clamping [-24, +24] + speaker normalization
    pinfo = {
        "texts": [
            {"kind": "narration", "speaker": "旁白", "text": "她轻声说道。", "pos": [0.16, 0.25]},
            {"kind": "speech", "speaker": "None", "text": "快醒醒!", "pos": [0.78, 0.28], "tail_target": [0.55, 0.45]},
            {"kind": "sfx", "speaker": "SFX", "text": "沙沙", "pos": [0.5, 0.7], "rotation": 90.0},
        ]
    }
    parsed = _parse_texts_from_pinfo(
        pinfo, "zh", source_direction=ReadingDirection.LTR, target_direction=ReadingDirection.RTL
    )
    assert parsed[0].speaker == "" and parsed[1].speaker == "" and parsed[2].speaker == ""
    assert -24.0 <= parsed[2].rotation <= 24.0  # Vertical CJK SFX never lies flat at 90 deg!
    # Adapted for RTL: order=1 narration is now RIGHT of (or clearly above) order=2 speech!
    p_mono.texts = parsed
    v_rtl_ok = validate_manifest(m_mono)
    assert not any(e.code == "BUBBLE_READING_ORDER_INVERTED" for e in v_rtl_ok.errors)

    # 3) Validator catches narration + speech RTL reading-order inversion!
    p_mono.texts = [
        TextOverlay(kind=BubbleKind.NARRATION, text="先读旁白", pos=(0.15, 0.22), reading_order=1),
        TextOverlay(kind=BubbleKind.SPEECH, text="后读对白", pos=(0.82, 0.24), reading_order=2),
    ]
    v_rtl_bad = validate_manifest(m_mono)
    assert any(e.code == "BUBBLE_READING_ORDER_INVERTED" for e in v_rtl_bad.errors)

    # 4) CLI ergonomics: positional `comic-pages <path>` AND `manga2manga --glossary`
    valid_cfg = tmp_path / "cfg.yaml"
    MangaFlowConfig().save_yaml(valid_cfg)
    cbz_p = tmp_path / "pos_arg.cbz"
    with zipfile.ZipFile(cbz_p, "w") as zf:
        zf.writestr("p1.png", _make_solid_png_bytes((400, 600), (200, 200, 200)))
    assert cli.main(["comic-pages", str(cbz_p), "--json", "-c", str(valid_cfg)]) == 0
    pos_json = json.loads(capsys.readouterr().out)
    assert pos_json["total_pages"] == 1

    a_gl = cli.build_parser().parse_args(
        ["manga2manga", "-i", str(cbz_p), "-o", str(tmp_path / "out"), "--glossary", "Aurora=极光,Edward=爱德华"]
    )
    assert a_gl.glossary == "Aurora=极光,Edward=爱德华"


# ======================================================================================
# 6. Wave 3A Universal Geometry, Smart-Crop, SFX, Lettering & Prompt Guard Regression Suite
# ======================================================================================

def test_wave3a_slanted_polygon_safe_zone_clamping_and_lettering_placer_overlay(tmp_path: Path):
    from mangaflow.core.models import BubbleKind, PageSpec, PanelRole, PanelSpec, TextOverlay
    from mangaflow.core.styles import build_style_spec
    from mangaflow.director.templates import materialize_template
    from mangaflow.postprocess.compositor import (
        box_min_polygon_clearance,
        clamp_box_inside_polygon,
        compose_page,
    )
    from mangaflow.postprocess.lettering_placer import (
        _render_grid_overlay,
        detect_placement_violations,
        enforce_face_and_order_safety,
        optimize_panel_lettering,
    )

    style = build_style_spec("monochrome_seinen")
    slots = materialize_template("slanted_action_3", style)
    s3 = slots[2]  # Panel 3: top border drops steeply from left to right!

    # 1) Pure geometry: box placed in top-right cut-off zone MUST be pushed strictly inside slanted polygon!
    rx, ry, rw, rh = s3.rect
    inset_px = max(16.0, style.border_width * 4.0)
    bad_cx = rx + rw * 0.85
    bad_cy = ry + rh * 0.14  # Inside bounding rect, OUTSIDE slanted top border!
    assert box_min_polygon_clearance(bad_cx, bad_cy, 110.0, 42.0, s3.polygon, inset_px) < -20.0
    safe_cx, safe_cy = clamp_box_inside_polygon(bad_cx, bad_cy, 110.0, 42.0, s3.polygon, inset_px)
    assert box_min_polygon_clearance(safe_cx, safe_cy, 110.0, 42.0, s3.polygon, inset_px) >= -0.75
    assert safe_cy > bad_cy + 50.0  # Pushed downward cleanly below the slanted black border!

    # 2) Full compose_page on slanted Panel 3: SFX at (0.84, 0.12) must NEVER spill above slanted edge
    art_p = tmp_path / "slanted_art.png"
    Image.new("RGB", (1344, 768), (205, 205, 205)).save(art_p)
    p3 = PanelSpec(
        id="p1_3", page=1, index_in_page=3, role=PanelRole.CLOSEUP,
        polygon=s3.polygon, rect=s3.rect, gen_size=s3.gen_size, aspect_ratio=s3.aspect_ratio,
        image_path=str(art_p),
        texts=[
            TextOverlay(kind=BubbleKind.SFX, text="嗡——", pos=(0.84, 0.12), rotation=-6.0, reading_order=1),
            TextOverlay(kind=BubbleKind.SPEECH, speaker="甲", text="别动！", pos=(0.82, 0.18), reading_order=2),
            TextOverlay(kind=BubbleKind.SPEECH, speaker="乙", text="什么声音？", pos=(0.76, 0.22), reading_order=3),
        ],
    )
    out_png = Path(compose_page(PageSpec(page=1, template_id="slanted_action_3", panels=[p3]), style, tmp_path / "slanted_p1.png"))
    arr = np.asarray(Image.open(out_png).convert("RGB"))
    # Top-right triangular void strictly ABOVE Panel 3's slanted top edge MUST remain clean paper white!
    # At x = rx + rw*0.85, top edge y is > ry + 115; check strip [ry+10 : ry+75, rx+rw*0.80 : rx+rw-20]
    x_chk0 = int(rx + rw * 0.80)
    x_chk1 = int(rx + rw - 20)
    void_patch = arr[ry + 10 : ry + 75, x_chk0:x_chk1]
    assert int(np.min(void_patch)) == 255, "SFX or bubble leaked across slanted top border into page gutter!"

    # 3) Lettering placer grid overlay draws deep-blue dashed polygon boundary on non-rectangular panels!
    grid_p = tmp_path / "slanted_grid.jpg"
    _render_grid_overlay(art_p, grid_p, target_size=(rw, rh), polygon=s3.polygon, rect=s3.rect, has_characters=True)
    g_arr = np.asarray(Image.open(grid_p).convert("RGB"))
    # Deep-blue dashed line & slate exclusion tint must introduce clear blue-dominant pixels (`B > R + 35`) in upper-right!
    top_right_g = g_arr[: int(g_arr.shape[0] * 0.35), int(g_arr.shape[1] * 0.55) :]
    blue_dom = (top_right_g[:, :, 2].astype(int) - top_right_g[:, :, 0].astype(int)) > 35
    assert int(np.sum(blue_dom)) > 200, "Slanted polygon deep-blue boundary/shade missing from grid overlay!"

    # 4) `detect_placement_violations` catches slanted border breach + SFX covering salient claw, and `enforce_face_and_order_safety` fixes both!
    p_sal = PanelSpec(
        id="p2_3", page=2, index_in_page=3, role=PanelRole.IMPACT,
        polygon=s3.polygon, rect=s3.rect, gen_size=s3.gen_size, aspect_ratio=s3.aspect_ratio,
        image_path=str(art_p),
        texts=[
            TextOverlay(kind=BubbleKind.SFX, text="咔吧咔吧", pos=(0.50, 0.52), rotation=-8.0, reading_order=1),
            TextOverlay(kind=BubbleKind.SPEECH, speaker="少女", text="呜——", pos=(0.86, 0.10), tail_target=(0.30, 0.60), reading_order=2),
        ],
    )
    salients = [{"name": "前景巨爪", "box": (0.30, 0.35, 0.72, 0.78)}]
    viols = detect_placement_violations(p_sal, ReadingDirection.RTL, faces=[], style=style, salient_objects=salients)
    assert any("salient foreground object" in v for v in viols), viols
    assert any("slanted polygon" in v for v in viols), viols

    changed = enforce_face_and_order_safety(p_sal, ReadingDirection.RTL, faces=[], style=style, salient_objects=salients)
    assert changed is True
    # SFX moved off the giant claw center & speech bubble moved strictly inside the slanted polygon (zero residual polygon breach!)
    sfx_pos = p_sal.texts[0].pos
    assert not (0.38 <= sfx_pos[0] <= 0.64 and 0.42 <= sfx_pos[1] <= 0.68), f"SFX stayed on salient claw: {sfx_pos}"
    post_viols = detect_placement_violations(p_sal, ReadingDirection.RTL, faces=[], style=style, salient_objects=salients)
    assert not any("slanted polygon" in v for v in post_viols), f"Bubble stayed outside slanted border: {p_sal.texts[1].pos}, {post_viols}"

    # 5) `optimize_panel_lettering` prompt explicitly requests live-image tail_target recalibration & salient_objects!
    captured_placer_prompts: list[tuple[str, str]] = []

    class _MockPlacerLLM(LLMProvider):
        async def chat_text(self, s, u, *, json_mode=False, temperature=0.2) -> str:
            return "{}"

        async def chat_vision(self, s, u, imgs, *, json_mode=False, temperature=0.2) -> str:
            captured_placer_prompts.append((s, u))
            return json.dumps({
                "faces": [{"name": "少女", "box": [0.22, 0.56, 0.36, 0.74]}],
                "salient_objects": [{"name": "前景巨爪", "box": [0.40, 0.38, 0.74, 0.78]}],
                "placements": [
                    {"index": 0, "pos": [0.18, 0.28], "tail_target": None, "rotation": -10},
                    {"index": 1, "pos": [0.24, 0.38], "tail_target": [0.29, 0.66], "rotation": 0},
                ],
            })

        async def health_check(self) -> dict[str, Any]:
            return {"ok": True}

    ok_opt = asyncio.run(optimize_panel_lettering(_MockPlacerLLM(), p_sal, ReadingDirection.RTL, style=style))
    assert ok_opt is True
    sys_p, usr_p = captured_placer_prompts[0]
    assert "salient_objects" in sys_p and "强制实图重校准" in sys_p
    assert "斜切多边形边界警示" in usr_p and "重新测算 `tail_target`" in usr_p
    assert abs(p_sal.texts[1].tail_target[1] - 0.66) < 0.02


def test_wave3a_smart_cover_crop_protects_top_horns_and_slanted_frames(tmp_path: Path):
    from mangaflow.core.styles import build_style_spec
    from mangaflow.director.templates import materialize_template
    from mangaflow.postprocess.compositor import compute_smart_cover_crop_box, smart_cover_crop_resize
    from mangaflow.postprocess.lettering_placer import _render_grid_overlay

    # Synthesize 1344x756 character image: light sky background + crimson antennae tip at y=7%..17% + dark torso y=17%..95%
    img = Image.new("RGB", (1344, 756), (232, 238, 245))
    d = ImageDraw.Draw(img)
    # Bright red antennae/horns high up (y=54..135) on right-center (x=820..1020)
    d.rectangle([840, 54, 880, 145], fill=(225, 30, 30))
    d.rectangle([970, 54, 1010, 145], fill=(225, 30, 30))
    # Character head & broad shoulders below (y=135..710)
    d.ellipse([780, 130, 1070, 420], fill=(45, 52, 68))
    d.rectangle([680, 390, 1170, 720], fill=(35, 40, 52))

    # Wide target slot matching Group B p1_3 (`1119x406`, vertical crop from 756 -> 488, naive center starts at y0=134!)
    naive_box = compute_smart_cover_crop_box(img, 1119, 406, has_characters=False)
    smart_box = compute_smart_cover_crop_box(img, 1119, 406, has_characters=True)
    assert naive_box[1] == 134  # Naive center crop slices straight through y=54..134, killing the antennae!
    assert smart_box[1] <= 45, f"Smart cover-crop failed to protect high antennae: {smart_box}"

    naive_res = np.asarray(smart_cover_crop_resize(img, 1119, 406, has_characters=False))
    smart_res = np.asarray(smart_cover_crop_resize(img, 1119, 406, has_characters=True))
    red_naive = int(np.sum((naive_res[:, :, 0] > 180) & (naive_res[:, :, 1] < 70)))
    red_smart = int(np.sum((smart_res[:, :, 0] > 180) & (smart_res[:, :, 1] < 70)))
    assert red_smart > 4000 and red_smart > red_naive * 5, f"Red antennae not preserved: smart={red_smart}, naive={red_naive}"

    # Slanted polygon (slanted_action_3 P3 drops steeply on right where the subject sits!) -> pushes y0 even further up!
    style = build_style_spec("monochrome_seinen")
    s3 = materialize_template("slanted_action_3", style)[2]
    # Shift character slightly lower so flat rect wouldn't need y0=0, while slanted top edge DOES require upward shift!
    img2 = Image.new("RGB", (1344, 900), (235, 240, 245))
    d2 = ImageDraw.Draw(img2)
    d2.rectangle([860, 165, 1020, 250], fill=(225, 30, 30))
    d2.rectangle([760, 245, 1120, 860], fill=(40, 45, 58))
    flat_box = compute_smart_cover_crop_box(img2, s3.rect[2], s3.rect[3], polygon=None, rect=s3.rect, has_characters=True)
    slanted_box = compute_smart_cover_crop_box(img2, s3.rect[2], s3.rect[3], polygon=s3.polygon, rect=s3.rect, has_characters=True)
    assert slanted_box[1] < flat_box[1], f"Slanted polygon should shift y0 higher to clear diagonal border: {slanted_box} vs {flat_box}"

    # Verify `_render_grid_overlay` crops identically to `smart_cover_crop_resize` (red antennae visible in grid top!)
    src_p = tmp_path / "antennae_src.png"
    grid_p = tmp_path / "antennae_grid.jpg"
    img.save(src_p)
    _render_grid_overlay(src_p, grid_p, target_size=(1119, 406), has_characters=True)
    g_arr = np.asarray(Image.open(grid_p).convert("RGB"))
    # Right-upper interior away from red `.1-.9` grid lines should contain strong red antennae patch!
    ant_roi = g_arr[20:110, int(g_arr.shape[1] * 0.60) : int(g_arr.shape[1] * 0.80)]
    assert int(np.sum((ant_roi[:, :, 0] > 180) & (ant_roi[:, :, 1] < 80))) > 500


def test_wave3a_bold_horizontal_sfx_dash_and_fullwidth_exclamations():
    from mangaflow.postprocess.compositor import _render_sfx_image, resolve_font

    sfx_font = resolve_font("", [r"C:\Windows\Fonts\NotoSansSC-VF.ttf", r"C:\Windows\Fonts\simhei.ttf"], 64, weight=900)
    # 1) Bold horizontal `——` brush dash has thick inked body (>= 0.22 * fs pixels vertical thickness near root!)
    dash_img = _render_sfx_image("嗡——", sfx_font, 64, inverted=False)
    arr = np.asarray(dash_img)
    # Dark ink pixels (alpha > 200 and R < 60) in right half (the `——` dash region)
    dash_half = arr[:, int(arr.shape[1] * 0.48) : int(arr.shape[1] * 0.72)]
    dark_mask = (dash_half[:, :, 3] > 200) & (dash_half[:, :, 0] < 60)
    col_thickness = np.sum(dark_mask, axis=0)
    assert int(np.max(col_thickness)) >= 14, f"Horizontal SFX dash too thin (toothpick): max thickness={int(np.max(col_thickness))}px"

    # 2) `轰隆隆!!` normalizes `!!` -> bold widened `！！` while keeping tight punchy comic kerning
    boom_img = _render_sfx_image("轰隆隆!!", sfx_font, 64, inverted=False)
    naive_bb = ImageDraw.Draw(Image.new("RGBA", (10, 10))).textbbox((0, 0), "轰隆隆！！", font=sfx_font)
    assert boom_img.width < (naive_bb[2] - naive_bb[0]) * 0.90
    # Verify both exclamation marks have crisp dark ink mass in the right third
    right_third = np.asarray(boom_img)[:, int(boom_img.width * 0.72) :]
    excl_ink = int(np.sum((right_third[:, :, 3] > 200) & (right_third[:, :, 0] < 60)))
    assert excl_ink > 600, f"Exclamation ink too sparse/skinny: {excl_ink}px"


def test_wave3a_cjk_verb_sfx_sanitizer_validator_gaze_id_scrub_rear_guard_stagger_and_ref_priority(tmp_path: Path):
    from mangaflow.core.config import MangaFlowConfig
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
    from mangaflow.core.validator import validate_manifest
    from mangaflow.director.manga_redraw import (
        _choose_best_template_for_units,
        _clean_overlay_text,
        _sanitize_cjk_sfx,
    )
    from mangaflow.director.prompt_compiler import compile_panel_prompts
    from mangaflow.director.templates import PAGE_TEMPLATES, materialize_template
    from mangaflow.pipeline.runner import MangaPipelineRunner
    from mangaflow.providers.base import ImageGenResult, ImageProvider

    # 1) Universal Chinese verb-SFX sanitizer & `CJK_VERB_SFX` validator
    assert _sanitize_cjk_sfx("伸——") == "唰——"
    assert _sanitize_cjk_sfx("抓！") == "咔！"
    assert _sanitize_cjk_sfx("走") == "踏"
    assert _clean_overlay_text("踢!!", BubbleKind.SFX, "zh") == "嘭！！"
    assert _sanitize_cjk_sfx("轰隆隆！！") == "轰隆隆！！"
    assert _sanitize_cjk_sfx("咔吧咔吧") == "咔吧咔吧"

    style_mono = build_style_spec("monochrome_seinen")
    slots4 = materialize_template("balanced_4_portrait_stagger", style_mono)
    assert len(PAGE_TEMPLATES) >= 16 and len(slots4) == 4

    # 2) Two consecutive 4-panel portrait pages alternate `balanced_4_portrait_grid` & `balanced_4_portrait_stagger` (ZERO REPEATED_TEMPLATE!)
    portrait_units = [{"src_w": 1184, "src_h": 1440, "role": PanelRole.MEDIUM} for _ in range(4)]
    t_pg1 = _choose_best_template_for_units(portrait_units, style_mono, last_template_id=None, recent_templates=[])
    t_pg2 = _choose_best_template_for_units(portrait_units, style_mono, last_template_id=t_pg1, recent_templates=[t_pg1])
    assert {t_pg1, t_pg2} == {"balanced_4_portrait_grid", "balanced_4_portrait_stagger"}

    # 3) Asymmetric rear-view 3D left/right guard + `recompose` anti-perspective-copy + `gaze_direction` ID scrub + `CJK_VERB_SFX`
    ch_asym = CharacterBible(
        id="char_001", name="怪人", gender_tag="1other",
        slots=CharacterLayeredSlots(
            head="bald cranium, sharp eyes",
            upper="purple organic carapace",
            signature_anchor="asymmetric broken left horn and spiked right shoulder",
        ),
    )
    ch_hero = CharacterBible(
        id="char_002", name="英雄", gender_tag="1boy",
        slots=CharacterLayeredSlots(head="determined eyes", upper="cape"),
    )
    loc = LocationBible(id="loc_1", name="废墟街道", lighting="harsh daylight")

    p_rear = PanelSpec(
        id="p1_1", page=1, index_in_page=1, role=PanelRole.IMPACT,
        polygon=slots4[0].polygon, rect=slots4[0].rect, gen_size=slots4[0].gen_size, aspect_ratio=slots4[0].aspect_ratio,
        location_id="loc_1", character_ids=["char_001"],
        camera_angle="over-the-shoulder",
        gaze_direction="looking at char_002 from behind",
        action_and_expression="seen from behind charging toward city ruins",
        redraw_source_path=str(tmp_path / "src.png"), redraw_mode=RedrawMode.REMASTER, redraw_layout_mode="recompose",
        texts=[TextOverlay(kind=BubbleKind.SFX, text="伸——", pos=(0.5, 0.5))],
    )
    p_front = PanelSpec(
        id="p1_2", page=1, index_in_page=2, role=PanelRole.MEDIUM,
        polygon=slots4[1].polygon, rect=slots4[1].rect, gen_size=slots4[1].gen_size, aspect_ratio=slots4[1].aspect_ratio,
        location_id="loc_1", character_ids=["char_001"], include_prev_panel_ref=True,
        camera_angle="eye-level", gaze_direction="looking at camera",
        action_and_expression="standing calmly facing forward",
        redraw_source_path=str(tmp_path / "src.png"), redraw_mode=RedrawMode.REMASTER, redraw_layout_mode="preserve",
        texts=[TextOverlay(kind=BubbleKind.SFX, text="唰——", pos=(0.5, 0.5))],
    )
    m = ProjectManifest(
        project_id="w3a_test", title="W3A", mode="manga2manga", language="zh", style=style_mono,
        characters=[ch_asym, ch_hero], locations=[loc],
        pages=[PageSpec(page=1, template_id="balanced_4_portrait_stagger", panels=[p_rear, p_front])],
    )
    nat_r, dan_r, neg_r = compile_panel_prompts(p_rear, m)
    p_rear.prompt_natural, p_rear.prompt_danbooru, p_rear.negative_prompt = nat_r, dan_r, neg_r
    assert "3D ANATOMICAL LEFT/RIGHT SPATIAL GUARD" in nat_r
    assert "anatomical LEFT side MUST stay on the viewer's LEFT" in nat_r
    assert "strictly DO NOT copy the previous panel's architectural perspective" in nat_r
    assert "char_002" not in nat_r and "英雄" in nat_r
    assert "char_002" not in dan_r

    nat_f, _, _ = compile_panel_prompts(p_front, m)
    assert "3D ANATOMICAL LEFT/RIGHT SPATIAL GUARD" not in nat_f

    vrep = validate_manifest(m)
    verb_warns = [w for w in vrep.warnings if w.code == "CJK_VERB_SFX"]
    assert len(verb_warns) == 1 and verb_warns[0].scope == "p1_1"

    # 4) Reference priority order in BOTH `_build_panel_references` and `export_render_queue`:
    #    `source` -> `character` -> `background` -> `prev_panel` -> `style_anchor`!
    class _DummyImg(ImageProvider):
        name = "nano_banana"
        async def generate(self, req) -> ImageGenResult:
            raise AssertionError("zero cloud calls")
        async def health_check(self) -> dict[str, Any]:
            return {"ok": True}

    Image.new("RGB", (400, 500), (180, 180, 180)).save(tmp_path / "src.png")
    runner = MangaPipelineRunner(MangaFlowConfig(), tmp_path / "prio_work", image_provider=_DummyImg())
    runner.ensure_dirs()
    Image.new("RGB", (400, 300), (200, 200, 200)).save(runner.refs_dir / "ref_char_001.png")
    Image.new("RGB", (400, 300), (190, 190, 190)).save(runner.refs_dir / "ref_loc_1_wide.png")
    Image.new("RGB", (400, 500), (170, 170, 170)).save(runner.panels_dir / "p1_1.png")
    ch_asym.reference_sheet_path = str(runner.refs_dir / "ref_char_001.png")
    loc.reference_sheet_paths["wide"] = str(runner.refs_dir / "ref_loc_1_wide.png")
    p_rear.image_path = str(runner.panels_dir / "p1_1.png")

    live_refs = runner._build_panel_references(m, p_front, p_rear)
    live_roles = [r.role for r in live_refs]
    assert live_roles.index("character") < live_roles.index("background") < live_roles.index("prev_panel"), live_roles

    q = runner.export_render_queue(m, stage="panels")
    j_p2 = next(j for j in q["jobs"] if j["target_id"] == "p1_2")
    q_roles = [r["role"] for r in j_p2["references"]]
    assert q_roles[:4] == ["source", "character", "background", "prev_panel"], q_roles


def test_wave3b_tight_rtl_bubble_order_collision_tail_sfx_avoidance_legacy_sfx_and_shout_pad(tmp_path: Path):
    from mangaflow.core.models import BubbleKind, PageSpec, PanelRole, PanelSpec, ProjectManifest, TextOverlay
    from mangaflow.core.styles import build_style_spec
    from mangaflow.director.manga_redraw import BIBLE_RECONCILE_SYSTEM_PROMPT
    from mangaflow.postprocess.compositor import (
        _measure_bubble_box,
        _render_sfx_image,
        _resolve_panel_bubble_collisions,
        resolve_font,
        sanitize_cjk_sfx,
    )
    from mangaflow.postprocess.lettering_placer import (
        PLACER_SYSTEM_PROMPT,
        detect_placement_violations,
        enforce_face_and_order_safety,
        optimize_manifest_lettering,
    )

    style_rtl = build_style_spec("monochrome_seinen")
    style_ltr = build_style_spec("webtoon_color")

    # 1) Tightened `dx > 0.04` catches 3 crowded left-side bubbles in LTR order on an RTL page & restores strict RTL order!
    p_crowd = PanelSpec(
        id="p1_2", page=1, index_in_page=2, role=PanelRole.MEDIUM,
        rect=(44, 44, 1152, 540), polygon=[(44, 44), (1196, 44), (1196, 584), (44, 584)],
        texts=[
            TextOverlay(kind=BubbleKind.SPEECH, speaker="甲", text="第一句", pos=(0.14, 0.24), tail_target=(0.45, 0.55), reading_order=1),
            TextOverlay(kind=BubbleKind.SPEECH, speaker="甲", text="第二句", pos=(0.21, 0.27), tail_target=(0.45, 0.55), reading_order=2),
            TextOverlay(kind=BubbleKind.SPEECH, speaker="甲", text="第三句", pos=(0.28, 0.30), tail_target=(0.45, 0.55), reading_order=3),
        ],
    )
    viols_rtl = detect_placement_violations(p_crowd, ReadingDirection.RTL, faces=[], style=style_rtl)
    assert any("RTL reading order violated" in v for v in viols_rtl), viols_rtl
    enforce_face_and_order_safety(p_crowd, ReadingDirection.RTL, faces=[], style=style_rtl)
    assert p_crowd.texts[0].pos[0] > p_crowd.texts[1].pos[0] > p_crowd.texts[2].pos[0], [t.pos for t in p_crowd.texts]
    assert not any("reading order violated" in v for v in detect_placement_violations(p_crowd, ReadingDirection.RTL, faces=[], style=style_rtl))
    assert "自然分散在画面左右两侧" in PLACER_SYSTEM_PROMPT

    # 2) `_resolve_panel_bubble_collisions` preserves RTL/LTR reading order when pushing overlapping bubbles horizontally!
    scratch_d = ImageDraw.Draw(Image.new("RGBA", (16, 16), (0, 0, 0, 0)))
    b_ord1 = TextOverlay(kind=BubbleKind.SPEECH, text="先说的话", pos=(0.49, 0.30), reading_order=1)
    b_ord2 = TextOverlay(kind=BubbleKind.SPEECH, text="后说的话", pos=(0.51, 0.30), reading_order=2)
    p_col = PanelSpec(id="p_col", page=1, index_in_page=1, role=PanelRole.MEDIUM, rect=(44, 44, 1152, 600), texts=[b_ord1, b_ord2])
    boxes_rtl = [_measure_bubble_box(scratch_d, p_col, t, style_rtl, 2) for t in (b_ord1, b_ord2)]
    _resolve_panel_bubble_collisions(boxes_rtl, 2, reading_direction=ReadingDirection.RTL)
    assert boxes_rtl[0]["cx"] > boxes_rtl[1]["cx"], f"RTL collision pushed order=1 LEFT of order=2: {boxes_rtl[0]['cx']} vs {boxes_rtl[1]['cx']}"

    boxes_ltr = [_measure_bubble_box(scratch_d, p_col, t, style_ltr, 2) for t in (b_ord1, b_ord2)]
    _resolve_panel_bubble_collisions(boxes_ltr, 2, reading_direction=ReadingDirection.LTR)
    assert boxes_ltr[0]["cx"] < boxes_ltr[1]["cx"], f"LTR collision pushed order=1 RIGHT of order=2: {boxes_ltr[0]['cx']} vs {boxes_ltr[1]['cx']}"

    # 3) SFX avoids speech bubble `pos -> tail_target` pointer segment + face glasses `+0.025` safety buffer!
    p_tail = PanelSpec(
        id="p1_1", page=1, index_in_page=1, role=PanelRole.ESTABLISHING,
        rect=(44, 44, 1152, 540), polygon=[(44, 44), (1196, 44), (1196, 584), (44, 584)],
        texts=[
            TextOverlay(kind=BubbleKind.SPEECH, speaker="少女", text="呜——", pos=(0.24, 0.22), tail_target=(0.26, 0.72), reading_order=1),
            TextOverlay(kind=BubbleKind.SFX, text="轰隆隆！！", pos=(0.25, 0.48), rotation=-6.0, reading_order=2),
        ],
    )
    viols_tail = detect_placement_violations(p_tail, ReadingDirection.RTL, faces=[], style=style_rtl)
    assert any("crosses speech bubble" in v for v in viols_tail), viols_tail
    enforce_face_and_order_safety(p_tail, ReadingDirection.RTL, faces=[], style=style_rtl)
    assert not any("crosses speech bubble" in v for v in detect_placement_violations(p_tail, ReadingDirection.RTL, faces=[], style=style_rtl))

    # Grazing glasses rim (bubble right edge ~0.363 is strictly OUTSIDE raw face x0=0.37, inside +0.025 glasses buffer!)
    p_glass = PanelSpec(
        id="p1_3", page=1, index_in_page=3, role=PanelRole.CLOSEUP,
        rect=(44, 44, 600, 760), polygon=[(44, 44), (644, 44), (644, 804), (44, 804)],
        texts=[TextOverlay(kind=BubbleKind.SPEECH, speaker="戴眼镜者", text="等一下。", pos=(0.295, 0.45), reading_order=1)],
    )
    face_glasses = [{"name": "眼镜角色", "box": (0.37, 0.30, 0.65, 0.62)}]
    v_glass = detect_placement_violations(p_glass, ReadingDirection.RTL, faces=face_glasses, style=style_rtl)
    assert any("glasses margin" in v for v in v_glass), v_glass
    assert enforce_face_and_order_safety(p_glass, ReadingDirection.RTL, faces=face_glasses, style=style_rtl) is True
    assert not detect_placement_violations(p_glass, ReadingDirection.RTL, faces=face_glasses, style=style_rtl)

    # 4) Legacy verb SFX auto-cleaned in BOTH `compositor._render_sfx_image` AND `optimize_manifest_lettering`!
    sfx_font = resolve_font("", [r"C:\Windows\Fonts\NotoSansSC-VF.ttf", r"C:\Windows\Fonts\simhei.ttf"], 64, weight=900)
    im_verb = np.asarray(_render_sfx_image("伸——", sfx_font, 64, inverted=False))
    im_clean = np.asarray(_render_sfx_image("唰——", sfx_font, 64, inverted=False))
    assert im_verb.shape == im_clean.shape and np.array_equal(im_verb, im_clean)
    assert sanitize_cjk_sfx("伸——") == "唰——"

    art_p = tmp_path / "leg_sfx.png"
    Image.new("RGB", (600, 600), (200, 200, 200)).save(art_p)
    p_leg = PanelSpec(
        id="p1_1", page=1, index_in_page=1, role=PanelRole.MEDIUM,
        rect=(44, 44, 600, 600), image_path=str(art_p),
        texts=[TextOverlay(kind=BubbleKind.SFX, text="伸——", pos=(0.75, 0.25))],
    )
    m_leg = ProjectManifest(
        project_id="leg_sfx", title="LegacySFX", language="zh", style=style_rtl,
        pages=[PageSpec(page=1, panels=[p_leg])],
    )

    class _NoopPlacerLLM(LLMProvider):
        async def chat_text(self, s, u, *, json_mode=False, temperature=0.2) -> str:
            return "{}"
        async def chat_vision(self, s, u, imgs, *, json_mode=False, temperature=0.2) -> str:
            return json.dumps({"faces": [], "salient_objects": [], "placements": [{"index": 0, "pos": [0.75, 0.25], "tail_target": None, "rotation": -8}]})
        async def health_check(self) -> dict[str, Any]:
            return {"ok": True}

    asyncio.run(optimize_manifest_lettering(_NoopPlacerLLM(), m_leg))
    assert p_leg.texts[0].text == "唰——"

    # 5) SHOUT `+8%` breathing padding & BIBLE_RECONCILE headwear/goggles/hairstyle preservation prompt
    t_sp = TextOverlay(kind=BubbleKind.SPEECH, text="什么！？", pos=(0.5, 0.5), font_size=28)
    t_sh = TextOverlay(kind=BubbleKind.SHOUT, text="什么！？", pos=(0.5, 0.5), font_size=28)
    box_sp = _measure_bubble_box(scratch_d, p_col, t_sp, style_rtl, 2)
    box_sh = _measure_bubble_box(scratch_d, p_col, t_sh, style_rtl, 2)
    assert box_sh["half_h"] > box_sp["half_h"] * 1.03 and box_sh["half_w"] > box_sp["half_w"] * 1.03
    assert "护目镜" in BIBLE_RECONCILE_SYSTEM_PROMPT and "发型变更" in BIBLE_RECONCILE_SYSTEM_PROMPT


def test_wave3c_cli_reletter_offline_zero_llm_fixes_tail_sfx_verb_sfx_and_validates_clean(tmp_path: Path, capsys, monkeypatch):
    from mangaflow import cli
    from mangaflow.core.config import MangaFlowConfig
    from mangaflow.core.models import BubbleKind, PageSpec, PanelRole, PanelSpec, ProjectManifest, TextOverlay
    from mangaflow.core.styles import build_style_spec
    from mangaflow.core.validator import validate_manifest
    from mangaflow.director.templates import materialize_template
    from mangaflow.pipeline import runner as runner_mod
    from mangaflow.postprocess.lettering_placer import detect_placement_violations

    # Hard guard: `reletter --offline` MUST NOT instantiate any LLM provider!
    monkeypatch.setattr(runner_mod, "create_llm_provider", lambda _cfg: (_ for _ in ()).throw(AssertionError("Must not call LLM in --offline mode!")))

    proj_dir = tmp_path / "offline_reletter_proj"
    (proj_dir / "panels").mkdir(parents=True, exist_ok=True)
    art1 = proj_dir / "panels" / "p1_1.png"
    art2 = proj_dir / "panels" / "p1_2.png"
    Image.new("RGB", (1344, 768), (195, 200, 210)).save(art1)
    Image.new("RGB", (1344, 768), (195, 200, 210)).save(art2)

    style = build_style_spec("monochrome_seinen")
    slots = materialize_template("classic_2_weighted_top", style)
    p1 = PanelSpec(
        id="p1_1", page=1, index_in_page=1, role=PanelRole.ESTABLISHING,
        polygon=slots[0].polygon, rect=slots[0].rect, gen_size=slots[0].gen_size, aspect_ratio=slots[0].aspect_ratio,
        image_path=str(art1), prompt_natural="ruined street", prompt_danbooru="scenery",
        texts=[
            TextOverlay(kind=BubbleKind.SPEECH, speaker="少女", text="呜——", pos=(0.24, 0.22), tail_target=(0.26, 0.72), reading_order=1),
            TextOverlay(kind=BubbleKind.SFX, text="轰隆隆！！", pos=(0.25, 0.48), rotation=-6.0, reading_order=2),
        ],
    )
    p2 = PanelSpec(
        id="p1_2", page=1, index_in_page=2, role=PanelRole.CLOSEUP,
        polygon=slots[1].polygon, rect=slots[1].rect, gen_size=slots[1].gen_size, aspect_ratio=slots[1].aspect_ratio,
        image_path=str(art2), prompt_natural="dramatic hand reaching", prompt_danbooru="hand",
        texts=[
            TextOverlay(kind=BubbleKind.SPEECH, speaker="甲", text="先说", pos=(0.18, 0.24), reading_order=1),
            TextOverlay(kind=BubbleKind.SPEECH, speaker="甲", text="后说", pos=(0.26, 0.26), reading_order=2),
            TextOverlay(kind=BubbleKind.SFX, text="伸——", pos=(0.78, 0.65), rotation=-8.0, reading_order=3),
        ],
    )
    manifest = ProjectManifest(
        project_id="offline_rel", title="离线排字测试", language="zh", style=style,
        pages=[PageSpec(page=1, template_id="classic_2_weighted_top", panels=[p1, p2])],
    )
    (proj_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    cfg_path = tmp_path / "cfg_offline.yaml"
    MangaFlowConfig().save_yaml(cfg_path)

    rc = cli.main(["reletter", "-d", str(proj_dir), "--offline", "--json", "-c", str(cfg_path)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["offline"] is True and out["updated_panels"] == 2
    assert Path(out["pdf"]).is_file()

    # Reload persisted manifest.json -> verify SFX off speech tail, RTL order fixed, AND `"伸——"` rewritten to `"唰——"` with 0 CJK_VERB_SFX warnings!
    reloaded = ProjectManifest.model_validate_json((proj_dir / "manifest.json").read_text(encoding="utf-8"))
    rp1 = reloaded.get_panel("p1_1")
    rp2 = reloaded.get_panel("p1_2")
    assert not any("crosses speech bubble" in v for v in detect_placement_violations(rp1, ReadingDirection.RTL, faces=[], style=style))
    assert rp2.texts[0].pos[0] > rp2.texts[1].pos[0]
    assert rp2.texts[2].text == "唰——"
    vrep = validate_manifest(reloaded)
    assert vrep.ok and not any(w.code == "CJK_VERB_SFX" for w in vrep.warnings)


def test_wave3d_offline_protected_faces_cross_face_leap_sfx_dispersion_and_conservative_stability(tmp_path: Path):
    from mangaflow.core.models import BubbleKind, PageSpec, PanelRole, PanelSpec, ProjectManifest, TextOverlay
    from mangaflow.core.styles import build_style_spec
    from mangaflow.director.templates import materialize_template
    from mangaflow.postprocess.lettering_placer import (
        _infer_offline_protected_faces,
        detect_placement_violations,
        optimize_manifest_lettering_offline,
    )

    style = build_style_spec("monochrome_seinen")
    slots_slant = materialize_template("slanted_action_3", style)
    s3 = slots_slant[2]

    # Synthesize a textured panel image with busy foreground center & clean open corners for SFX low-density preference
    busy_art = tmp_path / "busy_center.png"
    rng = np.random.default_rng(42)
    arr = np.full((600, 1000, 3), 235, dtype=np.uint8)
    arr[150:480, 260:720] = rng.integers(20, 230, size=(330, 460, 3), dtype=np.uint8)
    Image.fromarray(arr).save(busy_art)

    # 1) 3-bubble closeup (`p1_2`): order=1 sits at center x=0.51 covering girl's face; order=2,3 crowded on left!
    p_closeup = PanelSpec(
        id="p1_2", page=1, index_in_page=2, role=PanelRole.CLOSEUP,
        rect=(44, 44, 1152, 540), polygon=[(44, 44), (1196, 44), (1196, 584), (44, 584)],
        character_ids=["char_girl"], image_path=str(busy_art),
        texts=[
            TextOverlay(kind=BubbleKind.SPEECH, speaker="女孩", text="呜哇啊啊——", pos=(0.51, 0.30), tail_target=(0.50, 0.56), reading_order=1),
            TextOverlay(kind=BubbleKind.SPEECH, speaker="女孩", text="爸爸——", pos=(0.16, 0.30), tail_target=(0.50, 0.56), reading_order=2),
            TextOverlay(kind=BubbleKind.SPEECH, speaker="女孩", text="妈妈——", pos=(0.20, 0.35), tail_target=(0.50, 0.56), reading_order=3),
        ],
    )

    # 2) 3 clumped left-column SFX on slanted Panel 3 (`p2_3`) -> must disperse across >=2 quadrants inside slanted polygon!
    p_sfx3 = PanelSpec(
        id="p2_3", page=2, index_in_page=3, role=PanelRole.IMPACT,
        polygon=s3.polygon, rect=s3.rect, gen_size=s3.gen_size, aspect_ratio=s3.aspect_ratio,
        image_path=str(busy_art),
        texts=[
            TextOverlay(kind=BubbleKind.SFX, text="咔吧", pos=(0.18, 0.24), rotation=-6.0, reading_order=1),
            TextOverlay(kind=BubbleKind.SFX, text="轰隆", pos=(0.20, 0.48), rotation=-8.0, reading_order=2),
            TextOverlay(kind=BubbleKind.SFX, text="嗡——", pos=(0.18, 0.74), rotation=-5.0, reading_order=3),
        ],
    )

    # 3) Already-clean safe panel -> conservative stability MUST NOT move any bubble or SFX!
    orig_safe_positions = [(0.84, 0.24), (0.16, 0.66), (0.82, 0.78)]
    p_clean = PanelSpec(
        id="p2_1", page=2, index_in_page=1, role=PanelRole.MEDIUM,
        rect=(44, 44, 1152, 540), polygon=[(44, 44), (1196, 44), (1196, 584), (44, 584)],
        character_ids=["char_hero"],
        texts=[
            TextOverlay(kind=BubbleKind.SPEECH, speaker="甲", text="准备好了。", pos=orig_safe_positions[0], tail_target=(0.50, 0.52), reading_order=1),
            TextOverlay(kind=BubbleKind.SPEECH, speaker="甲", text="出发吧。", pos=orig_safe_positions[1], tail_target=(0.50, 0.52), reading_order=2),
            TextOverlay(kind=BubbleKind.SFX, text="唰——", pos=orig_safe_positions[2], rotation=-8.0, reading_order=3),
        ],
    )

    m = ProjectManifest(
        project_id="w3d_offline", title="W3D测试", language="zh", style=style,
        pages=[
            PageSpec(page=1, template_id="classic_2_weighted_top", panels=[p_closeup]),
            PageSpec(page=2, template_id="slanted_action_3", panels=[p_clean, p_sfx3]),
        ],
    )
    updated = optimize_manifest_lettering_offline(m)
    assert updated == 2  # ONLY p1_2 & p2_3 modified; p2_1 stayed completely untouched!

    # Verify p1_2: bubble #1 leaped across center face to right margin (x >= 0.74); #2 & #3 stay left & staggered; 0 violations!
    prot_faces = _infer_offline_protected_faces(p_closeup)
    assert len(prot_faces) >= 2
    b1, b2, b3 = p_closeup.texts
    assert b1.pos[0] >= 0.74, f"Bubble #1 failed to leap right across face: {b1.pos}"
    assert b2.pos[0] <= 0.30 and b3.pos[0] <= 0.30, f"Bubbles #2/#3 should remain on left margin: {b2.pos}, {b3.pos}"
    assert abs(b3.pos[1] - b2.pos[1]) >= 0.18 or abs(b3.pos[0] - b2.pos[0]) >= 0.14, f"Bubbles #2/#3 still crowded: {b2.pos}, {b3.pos}"
    assert not detect_placement_violations(p_closeup, ReadingDirection.RTL, faces=prot_faces, style=style)

    # Verify p2_3: 3 SFX dispersed across at least 2 distinct quadrants & zero slanted-polygon violations!
    quads = {(t.pos[0] >= 0.5, t.pos[1] >= 0.5) for t in p_sfx3.texts}
    assert len(quads) >= 2, f"SFX remained piled in one quadrant: {[t.pos for t in p_sfx3.texts]}"
    assert any(t.pos[0] >= 0.55 for t in p_sfx3.texts), f"No SFX moved out of left column: {[t.pos for t in p_sfx3.texts]}"
    assert not any(
        "slanted polygon" in v
        for v in detect_placement_violations(p_sfx3, ReadingDirection.RTL, faces=[], style=style)
    )

    # Verify p2_1: conservative stability preserved exact original coordinates!
    assert [t.pos for t in p_clean.texts] == orig_safe_positions






