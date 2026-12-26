"""Universal Comic & Manga Input Loader (Images, Directories, PDF, MOBI/AZW3, CBZ/ZIP, EPUB).

Zero-overfitting, standards-compliant ingestion for arbitrary manga/comic formats:
- Image files & directories (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tif`, `.tiff`) with natural numeric sorting
- `.pdf` via `pypdfium2` / `pymupdf (fitz)` when installed, gracefully falling back to a full pure-Python
  PDF 1.4/1.5+ parser supporting `/ObjStm` compressed object streams, `/Pages` tree traversal, `/DCTDecode`,
  `/JPXDecode`, `/FlateDecode` (including PNG predictors & Indexed/CMYK/Gray/RGB color spaces), and raw images
- `.mobi` / `.azw` / `.azw3` / `.prc` via pure-Python PalmDB + MOBI + EXTH parser with automatic thumbnail,
  tiny metadata icon, KF8 `BOUNDARY`, and duplicate `CoverOffset` (EXTH 201) filtering
- `.cbz` / `.zip` natural-sorted image extraction & `.epub` OPF spine-ordered extraction
- Flexible 1-based page range selection (`parse_page_range`) and optional RTL/LTR double-page spread splitting
"""

from __future__ import annotations

import hashlib
import io
import posixpath
import re
import struct
import xml.etree.ElementTree as ET
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import numpy as np
from PIL import Image, ImageChops, ImageOps

from .models import ReadingDirection

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})
PDF_EXTENSIONS: frozenset[str] = frozenset({".pdf"})
MOBI_EXTENSIONS: frozenset[str] = frozenset({".mobi", ".azw", ".azw3", ".prc"})
ZIP_COMIC_EXTENSIONS: frozenset[str] = frozenset({".cbz", ".zip"})
EPUB_EXTENSIONS: frozenset[str] = frozenset({".epub"})

SPREAD_ASPECT_THRESHOLD = 1.28

_NAT_SPLIT_RE = re.compile(r"(\d+)")


def natural_sort_key(text: str) -> list[int | str]:
    """Natural alphanumeric sort key (`page_2.png` sorts before `page_10.png`)."""
    parts = _NAT_SPLIT_RE.split(text.lower())
    return [int(p) if p.isdigit() else p for p in parts]


def _is_ignored_member(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return True
    if any(p == "__MACOSX" or p.startswith(".") for p in parts):
        return True
    name_low = parts[-1].lower()
    if name_low in {"thumbs.db", "desktop.ini", ".ds_store"}:
        return True
    return False


def _is_spread_size(width: int, height: int) -> bool:
    return height > 0 and (float(width) / float(height)) > SPREAD_ASPECT_THRESHOLD


@dataclass
class ComicPageInfo:
    """Metadata for a single detected comic page (1-based index)."""

    index: int
    label: str
    width: int
    height: int
    is_spread: bool
    source_format: str
    source_ref: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "label": self.label,
            "width": self.width,
            "height": self.height,
            "is_spread": self.is_spread,
            "source_format": self.source_format,
            "source_ref": self.source_ref,
        }


@dataclass
class ComicInspectResult:
    """Summary of an inspected comic input (single file, archive, e-book, or image directory)."""

    source_path: str
    format: str
    total_pages: int
    spread_count: int
    pages: list[ComicPageInfo] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "format": self.format,
            "total_pages": self.total_pages,
            "spread_count": self.spread_count,
            "pages": [p.to_dict() for p in self.pages],
        }


def parse_page_range(spec: str | None, total_pages: int) -> list[int]:
    """Parse 1-based page range spec (`'1-5'`, `'2,4,7-9'`, `'10-'`, `'-4'`) into deduplicated ordered indices."""
    if total_pages < 0:
        raise ValueError(f"total_pages must be non-negative, got {total_pages}.")
    if spec is None or not str(spec).strip():
        return list(range(1, total_pages + 1))
    if total_pages == 0:
        raise ValueError(f"Cannot select page range '{spec}' from an empty comic (0 pages).")

    cleaned = str(spec).replace("，", ",").replace("～", "-").replace("~", "-").strip()
    tokens = [t.strip() for t in cleaned.split(",") if t.strip()]
    if not tokens:
        return list(range(1, total_pages + 1))

    result: list[int] = []
    seen: set[int] = set()

    for tok in tokens:
        if "-" in tok:
            parts = tok.split("-")
            if len(parts) != 2:
                raise ValueError(f"Invalid page range token '{tok}' in '{spec}'.")
            left_s, right_s = parts[0].strip(), parts[1].strip()
            if not left_s and not right_s:
                raise ValueError(f"Invalid empty range '-' in '{spec}'.")
            if left_s and not left_s.isdigit():
                raise ValueError(f"Invalid start page '{left_s}' in '{spec}'.")
            if right_s and not right_s.isdigit():
                raise ValueError(f"Invalid end page '{right_s}' in '{spec}'.")
            start = int(left_s) if left_s else 1
            end = int(right_s) if right_s else total_pages
            if start < 1 or end > total_pages or start > end:
                raise ValueError(
                    f"Page range '{tok}' out of bounds (valid pages: 1..{total_pages})."
                )
            for p in range(start, end + 1):
                if p not in seen:
                    seen.add(p)
                    result.append(p)
        else:
            if not tok.isdigit():
                raise ValueError(f"Invalid page number '{tok}' in '{spec}'.")
            p = int(tok)
            if p < 1 or p > total_pages:
                raise ValueError(
                    f"Page {p} out of bounds (valid pages: 1..{total_pages})."
                )
            if p not in seen:
                seen.add(p)
                result.append(p)

    return result


# ======================================================================================
# 1. Pure-Python PDF 1.4/1.5+ Image & Page Extractor (Fallback when pypdfium2/fitz absent)
# ======================================================================================

_PDF_OBJ_START_RE = re.compile(rb"(?:^|[\r\n\s])(\d+)\s+(\d+)\s+obj(?=(?:\s|<<|\[|\(|/|%))")
_PDF_REF_RE = re.compile(rb"(\d+)\s+\d+\s+R\b")
_PDF_NAME_REF_RE = re.compile(rb"/([^\s/<>\[\]()]+)\s+(\d+)\s+\d+\s+R\b")


def _pdf_skip_ws_and_comments(data: bytes, pos: int) -> int:
    n = len(data)
    while pos < n:
        b = data[pos]
        if b in (0x20, 0x09, 0x0A, 0x0D, 0x0C, 0x00):
            pos += 1
        elif b == 0x25:  # '%' comment until EOL
            nl = data.find(b"\n", pos)
            cr = data.find(b"\r", pos)
            ends = [x for x in (nl, cr) if x != -1]
            pos = min(ends) + 1 if ends else n
        else:
            break
    return pos


def _pdf_find_matching_dict_end(data: bytes, start: int) -> int:
    """Given `data[start:start+2] == b'<<'`, return index right AFTER matching `>>` (or -1)."""
    n = len(data)
    i = start
    depth = 0
    while i < n:
        ch = data[i]
        if ch == 0x28:  # '(' literal string
            i += 1
            paren = 1
            while i < n and paren > 0:
                if data[i] == 0x5C:  # backslash escape
                    i += 2
                    continue
                if data[i] == 0x28:
                    paren += 1
                elif data[i] == 0x29:
                    paren -= 1
                i += 1
            continue
        if ch == 0x25:  # comment
            nl = data.find(b"\n", i)
            i = nl + 1 if nl != -1 else n
            continue
        if ch == 0x3C and i + 1 < n and data[i + 1] == 0x3C:
            depth += 1
            i += 2
            continue
        if ch == 0x3E and i + 1 < n and data[i + 1] == 0x3E:
            depth -= 1
            i += 2
            if depth == 0:
                return i
            continue
        i += 1
    return -1


def _pdf_extract_dict_entry(dict_bytes: bytes, key: bytes) -> bytes | None:
    """Extract raw value bytes immediately following `/Key` inside a PDF `<< ... >>` dict."""
    inner = dict_bytes.strip()
    if inner.startswith(b"<<") and inner.endswith(b">>"):
        inner = inner[2:-2]
    n = len(inner)
    i = 0
    depth_dict = 0
    depth_arr = 0
    while i < n:
        ch = inner[i]
        if ch == 0x28:  # literal string
            i += 1
            paren = 1
            while i < n and paren > 0:
                if inner[i] == 0x5C:
                    i += 2
                    continue
                if inner[i] == 0x28:
                    paren += 1
                elif inner[i] == 0x29:
                    paren -= 1
                i += 1
            continue
        if ch == 0x3C and i + 1 < n and inner[i + 1] == 0x3C:
            depth_dict += 1
            i += 2
            continue
        if ch == 0x3E and i + 1 < n and inner[i + 1] == 0x3E:
            depth_dict = max(0, depth_dict - 1)
            i += 2
            continue
        if ch == 0x5B:
            depth_arr += 1
            i += 1
            continue
        if ch == 0x5D:
            depth_arr = max(0, depth_arr - 1)
            i += 1
            continue
        if depth_dict == 0 and depth_arr == 0 and ch == 0x2F:
            # Parse PDF name token
            j = i + 1
            while j < n and inner[j] not in b" \t\r\n\f\x00/<>[]()%":
                j += 1
            name = inner[i:j]
            if name == key:
                vstart = _pdf_skip_ws_and_comments(inner, j)
                if vstart >= n:
                    return None
                vc = inner[vstart]
                if vc == 0x3C and vstart + 1 < n and inner[vstart + 1] == 0x3C:
                    vend = _pdf_find_matching_dict_end(inner, vstart)
                    return inner[vstart:vend] if vend != -1 else None
                if vc == 0x5B:  # array
                    k = vstart + 1
                    ad = 1
                    while k < n and ad > 0:
                        if inner[k] == 0x5B:
                            ad += 1
                        elif inner[k] == 0x5D:
                            ad -= 1
                        k += 1
                    return inner[vstart:k]
                if vc == 0x2F:  # name value
                    k = vstart + 1
                    while k < n and inner[k] not in b" \t\r\n\f\x00/<>[]()%":
                        k += 1
                    return inner[vstart:k]
                # Number, bool, null, or indirect reference (`N G R`)
                k = vstart
                while k < n and inner[k] not in b"/<>[]()%":
                    k += 1
                return inner[vstart:k].strip()
            i = j
            continue
        i += 1
    return None


def _pdf_int(val: bytes | None, objects: dict[int, bytes] | None = None) -> int | None:
    if not val:
        return None
    s = val.strip()
    m = _PDF_REF_RE.fullmatch(s)
    if m and objects is not None:
        ref_body = objects.get(int(m.group(1)))
        if ref_body:
            s = ref_body.strip()
    m_int = re.match(rb"(-?\d+)", s)
    return int(m_int.group(1)) if m_int else None


def _pdf_filters(dict_bytes: bytes) -> list[bytes]:
    fval = _pdf_extract_dict_entry(dict_bytes, b"/Filter")
    if not fval:
        return []
    return re.findall(rb"/([A-Za-z0-9]+)", fval)


def _pdf_unfilter_png_predictor(raw: bytes, width: int, components: int, bpc: int) -> bytes:
    """Undo PDF `/Predictor` 10..15 (PNG row filters: None, Sub, Up, Average, Paeth)."""
    bpp = max(1, (components * bpc + 7) // 8)
    row_bytes = (width * components * bpc + 7) // 8
    stride = row_bytes + 1
    if len(raw) < stride:
        return raw
    n_rows = len(raw) // stride
    out = bytearray(n_rows * row_bytes)
    prev_row = bytearray(row_bytes)

    for r in range(n_rows):
        base = r * stride
        ftype = raw[base]
        row = bytearray(raw[base + 1 : base + 1 + row_bytes])
        if ftype == 1:  # Sub
            for i in range(bpp, row_bytes):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif ftype == 2:  # Up
            for i in range(row_bytes):
                row[i] = (row[i] + prev_row[i]) & 0xFF
        elif ftype == 3:  # Average
            for i in range(row_bytes):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev_row[i]) >> 1)) & 0xFF
        elif ftype == 4:  # Paeth
            for i in range(row_bytes):
                a = row[i - bpp] if i >= bpp else 0
                b = prev_row[i]
                c = prev_row[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 0xFF
        out[r * row_bytes : (r + 1) * row_bytes] = row
        prev_row = row
    return bytes(out)


@dataclass
class _PDFImageEntry:
    obj_num: int
    width: int
    height: int
    dict_bytes: bytes
    stream_start: int
    stream_end: int
    page_order: int = 0


class _PurePythonPDFReader:
    """Standards-compliant pure-Python PDF image/page extractor (handles PDF 1.4 & 1.5+ ObjStm)."""

    def __init__(self, pdf_path: Path) -> None:
        self.pdf_path = pdf_path
        self.raw = pdf_path.read_bytes()
        self.objects: dict[int, bytes] = {}
        self.streams: dict[int, tuple[bytes, int, int]] = {}
        self._parse_objects()
        self._expand_object_streams()
        self.entries: list[_PDFImageEntry] = self._collect_page_images()

    def _parse_objects(self) -> None:
        raw = self.raw
        n = len(raw)
        pos = 0
        while pos < n:
            m = _PDF_OBJ_START_RE.search(raw, pos)
            if not m:
                break
            obj_num = int(m.group(1))
            body_start = _pdf_skip_ws_and_comments(raw, m.end())
            if body_start >= n:
                break

            if raw[body_start : body_start + 2] == b"<<":
                dict_end = _pdf_find_matching_dict_end(raw, body_start)
                if dict_end == -1:
                    pos = m.end()
                    continue
                dict_bytes = raw[body_start:dict_end]
                after_dict = _pdf_skip_ws_and_comments(raw, dict_end)
                if raw[after_dict : after_dict + 6] == b"stream":
                    s_start = after_dict + 6
                    if raw[s_start : s_start + 2] == b"\r\n":
                        s_start += 2
                    elif raw[s_start : s_start + 1] in (b"\n", b"\r"):
                        s_start += 1
                    length_val = _pdf_extract_dict_entry(dict_bytes, b"/Length")
                    direct_len = None
                    if length_val and re.fullmatch(rb"\d+", length_val.strip()):
                        direct_len = int(length_val.strip())

                    s_end = -1
                    if direct_len is not None and s_start + direct_len <= n:
                        probe = raw[s_start + direct_len : min(n, s_start + direct_len + 32)]
                        if b"endstream" in probe:
                            s_end = s_start + direct_len
                    if s_end == -1:
                        es = raw.find(b"endstream", s_start)
                        if es == -1:
                            pos = dict_end
                            continue
                        s_end = es
                        while s_end > s_start and raw[s_end - 1] in (0x0A, 0x0D):
                            s_end -= 1

                    self.objects[obj_num] = dict_bytes
                    self.streams[obj_num] = (dict_bytes, s_start, s_end)
                    endobj_pos = raw.find(b"endobj", s_end)
                    pos = (endobj_pos + 6) if endobj_pos != -1 else (s_end + 9)
                    continue

                self.objects[obj_num] = dict_bytes
                endobj_pos = raw.find(b"endobj", after_dict)
                pos = (endobj_pos + 6) if endobj_pos != -1 else dict_end
                continue

            # Non-dict object (array, int, name, etc.)
            endobj_pos = raw.find(b"endobj", body_start)
            if endobj_pos == -1:
                break
            self.objects[obj_num] = raw[body_start:endobj_pos].strip()
            pos = endobj_pos + 6

    def _expand_object_streams(self) -> None:
        for obj_num, (dict_bytes, s_start, s_end) in list(self.streams.items()):
            type_val = _pdf_extract_dict_entry(dict_bytes, b"/Type")
            if type_val != b"/ObjStm":
                continue
            count = _pdf_int(_pdf_extract_dict_entry(dict_bytes, b"/N"), self.objects)
            first = _pdf_int(_pdf_extract_dict_entry(dict_bytes, b"/First"), self.objects)
            if not count or first is None:
                continue
            sdata = self.raw[s_start:s_end]
            filters = _pdf_filters(dict_bytes)
            if b"FlateDecode" in filters:
                try:
                    sdata = zlib.decompress(sdata)
                except zlib.error:
                    continue
            header_tokens = sdata[:first].split()
            if len(header_tokens) < count * 2:
                continue
            pairs: list[tuple[int, int]] = []
            try:
                for k in range(count):
                    pairs.append((int(header_tokens[2 * k]), int(header_tokens[2 * k + 1])))
            except ValueError:
                continue
            for idx, (sub_num, rel_off) in enumerate(pairs):
                a = first + rel_off
                b = (first + pairs[idx + 1][1]) if idx + 1 < len(pairs) else len(sdata)
                if sub_num not in self.objects:
                    self.objects[sub_num] = sdata[a:b].strip()

    def _resolve_value(self, val: bytes | None) -> bytes | None:
        if not val:
            return None
        s = val.strip()
        m = _PDF_REF_RE.fullmatch(s)
        if m:
            target = self.objects.get(int(m.group(1)))
            if target is not None:
                return target.strip()
        return s

    def _resolve_dict(self, val: bytes | None) -> bytes | None:
        resolved = self._resolve_value(val)
        if resolved and resolved.startswith(b"<<"):
            return resolved
        return None

    def _collect_page_objs_in_order(self) -> list[tuple[bytes, bytes | None]]:
        """Traverse `/Catalog -> /Pages -> /Kids` to obtain `(page_dict, inherited_resources)` in true page order."""
        pages_root_num: int | None = None
        for oid, body in self.objects.items():
            if not body.startswith(b"<<"):
                continue
            if _pdf_extract_dict_entry(body, b"/Type") == b"/Catalog":
                pval = _pdf_extract_dict_entry(body, b"/Pages")
                if pval:
                    m = _PDF_REF_RE.search(pval)
                    if m:
                        pages_root_num = int(m.group(1))
                        break

        if pages_root_num is None:
            # Find root `/Type /Pages` node without `/Parent`
            for oid, body in self.objects.items():
                if body.startswith(b"<<") and _pdf_extract_dict_entry(body, b"/Type") == b"/Pages":
                    if _pdf_extract_dict_entry(body, b"/Parent") is None:
                        pages_root_num = oid
                        break

        if pages_root_num is None:
            return []

        visited: set[int] = set()
        pages_out: list[tuple[bytes, bytes | None]] = []

        def walk(node_id: int, inherited_res: bytes | None) -> None:
            if node_id in visited:
                return
            visited.add(node_id)
            body = self.objects.get(node_id)
            if not body or not body.startswith(b"<<"):
                return
            res = self._resolve_dict(_pdf_extract_dict_entry(body, b"/Resources")) or inherited_res
            ntype = _pdf_extract_dict_entry(body, b"/Type")
            if ntype == b"/Pages":
                kids_val = _pdf_extract_dict_entry(body, b"/Kids") or b""
                for m in _PDF_REF_RE.finditer(kids_val):
                    walk(int(m.group(1)), res)
            elif ntype == b"/Page":
                pages_out.append((body, res))

        walk(pages_root_num, None)
        return pages_out

    def _build_image_entry(self, obj_num: int) -> _PDFImageEntry | None:
        if obj_num not in self.streams:
            return None
        dict_bytes, s_start, s_end = self.streams[obj_num]
        if _pdf_extract_dict_entry(dict_bytes, b"/Subtype") != b"/Image":
            return None
        if _pdf_extract_dict_entry(dict_bytes, b"/ImageMask") == b"true":
            return None
        w = _pdf_int(_pdf_extract_dict_entry(dict_bytes, b"/Width"), self.objects)
        h = _pdf_int(_pdf_extract_dict_entry(dict_bytes, b"/Height"), self.objects)
        if not w or not h or w <= 0 or h <= 0:
            return None
        return _PDFImageEntry(
            obj_num=obj_num,
            width=w,
            height=h,
            dict_bytes=dict_bytes,
            stream_start=s_start,
            stream_end=s_end,
        )

    def _collect_page_images(self) -> list[_PDFImageEntry]:
        page_objs = self._collect_page_objs_in_order()
        ordered: list[_PDFImageEntry] = []

        if page_objs:
            for p_idx, (pdict, inherited_res) in enumerate(page_objs, start=1):
                res = self._resolve_dict(_pdf_extract_dict_entry(pdict, b"/Resources")) or inherited_res
                if not res:
                    continue
                xobj = self._resolve_dict(_pdf_extract_dict_entry(res, b"/XObject"))
                if not xobj:
                    continue
                candidates: list[_PDFImageEntry] = []
                for m in _PDF_NAME_REF_RE.finditer(xobj):
                    ref_id = int(m.group(2))
                    entry = self._build_image_entry(ref_id)
                    if entry is not None:
                        entry.page_order = p_idx
                        candidates.append(entry)
                if not candidates:
                    continue
                # Pick primary scan image for the page (largest pixel area)
                best = max(candidates, key=lambda e: e.width * e.height)
                ordered.append(best)

        # Fallback: direct stream scan if PDF had no parseable /Pages tree
        if not ordered:
            smask_ids: set[int] = set()
            for dict_bytes, _, _ in self.streams.values():
                sm = _pdf_extract_dict_entry(dict_bytes, b"/SMask")
                if sm:
                    m_sm = _PDF_REF_RE.search(sm)
                    if m_sm:
                        smask_ids.add(int(m_sm.group(1)))
            seen_hashes: set[str] = set()
            for obj_num in self.streams:
                if obj_num in smask_ids:
                    continue
                entry = self._build_image_entry(obj_num)
                if entry is None:
                    continue
                payload = self.raw[entry.stream_start : entry.stream_end]
                digest = hashlib.sha256(payload).hexdigest()
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)
                ordered.append(entry)

        # Filter tiny tracker/watermark/icon pages when real comic pages are present
        if ordered:
            max_min_dim = max(min(e.width, e.height) for e in ordered)
            if max_min_dim >= 250:
                filtered = [e for e in ordered if min(e.width, e.height) >= 120 and (e.width * e.height) >= 16000]
                if filtered:
                    ordered = filtered
            else:
                filtered = [e for e in ordered if min(e.width, e.height) >= 32]
                if filtered:
                    ordered = filtered

        return ordered

    def decode_image(self, entry: _PDFImageEntry) -> Image.Image:
        data = self.raw[entry.stream_start : entry.stream_end]
        filters = _pdf_filters(entry.dict_bytes)

        # Apply stream filters in pipeline order
        if filters and filters[0] == b"FlateDecode" and len(filters) > 1:
            data = zlib.decompress(data)
            filters = filters[1:]

        if b"DCTDecode" in filters or b"JPXDecode" in filters:
            im = Image.open(io.BytesIO(data))
            if im.mode == "CMYK":
                # Adobe-style PDF CMYK JPEGs often use inverted /Decode [1 0 1 0 1 0 1 0]
                dec_val = _pdf_extract_dict_entry(entry.dict_bytes, b"/Decode")
                if dec_val and b"1 0 1 0" in dec_val:
                    im = ImageChops.invert(im)
                im = im.convert("RGB")
            else:
                im = im.convert("RGB")
            return im

        if b"FlateDecode" in filters:
            data = zlib.decompress(data)

        # Raw pixel buffer reconstruction
        w, h = entry.width, entry.height
        bpc = _pdf_int(_pdf_extract_dict_entry(entry.dict_bytes, b"/BitsPerComponent"), self.objects) or 8
        cs_raw = self._resolve_value(_pdf_extract_dict_entry(entry.dict_bytes, b"/ColorSpace")) or b"/DeviceRGB"
        cs_resolved = self._resolve_dict(cs_raw)
        mode = "RGB"
        components = 3
        palette: bytes | None = None

        if b"/DeviceGray" in cs_raw:
            mode, components = "L", 1
        elif b"/DeviceCMYK" in cs_raw:
            mode, components = "CMYK", 4
        elif b"/Indexed" in cs_raw:
            mode, components = "P", 1
            # Try to resolve indexed palette bytes if inline or stream
            refs = _PDF_REF_RE.findall(cs_raw)
            if refs:
                pal_id = int(refs[-1])
                if pal_id in self.streams:
                    pdict, ps, pe = self.streams[pal_id]
                    pdata = self.raw[ps:pe]
                    if b"FlateDecode" in _pdf_filters(pdict):
                        pdata = zlib.decompress(pdata)
                    palette = pdata
        elif b"/ICCBased" in cs_raw:
            m_ref = _PDF_REF_RE.search(cs_raw)
            if m_ref and int(m_ref.group(1)) in self.streams:
                icc_dict = self.streams[int(m_ref.group(1))][0]
                n_comp = _pdf_int(_pdf_extract_dict_entry(icc_dict, b"/N"), self.objects) or 3
                if n_comp == 1:
                    mode, components = "L", 1
                elif n_comp == 4:
                    mode, components = "CMYK", 4
        elif cs_resolved:
            n_comp = _pdf_int(_pdf_extract_dict_entry(cs_resolved, b"/N"), self.objects)
            if n_comp == 1:
                mode, components = "L", 1
            elif n_comp == 4:
                mode, components = "CMYK", 4

        # Check optional PNG predictor in /DecodeParms
        dparms = self._resolve_dict(_pdf_extract_dict_entry(entry.dict_bytes, b"/DecodeParms"))
        if dparms:
            predictor = _pdf_int(_pdf_extract_dict_entry(dparms, b"/Predictor"), self.objects) or 1
            if predictor >= 10:
                data = _pdf_unfilter_png_predictor(data, w, components, bpc)

        if bpc == 1 and components == 1:
            im = Image.frombytes("1", (w, h), data)
            return im.convert("RGB")
        if bpc == 4 and components == 1:
            arr = np.frombuffer(data, dtype=np.uint8)
            hi = (arr >> 4) * 17
            lo = (arr & 0x0F) * 17
            unpacked = np.empty(arr.size * 2, dtype=np.uint8)
            unpacked[0::2] = hi
            unpacked[1::2] = lo
            row_stride = (w + 1) // 2 * 2
            mat = unpacked[: h * row_stride].reshape(h, row_stride)[:, :w]
            return Image.fromarray(mat, mode="L").convert("RGB")

        expected = w * h * components
        if len(data) < expected:
            data = data + bytes(expected - len(data))
        im = Image.frombytes(mode, (w, h), data[:expected])
        if mode == "P" and palette:
            im.putpalette(palette)
        return im.convert("RGB")


def _try_import_pdf_backend() -> tuple[str, Any]:
    """Prefer `pypdfium2`, then `fitz` (PyMuPDF), else built-in pure Python."""
    try:
        import pypdfium2 as pdfium  # type: ignore[import-not-found]
        return "pypdfium2", pdfium
    except Exception:
        pass
    try:
        import fitz  # type: ignore[import-not-found]
        return "fitz", fitz
    except Exception:
        pass
    return "pure_python", None


# ======================================================================================
# 2. Pure-Python MOBI / AZW / AZW3 / PRC Reader (PalmDB + MOBI + EXTH)
# ======================================================================================

def _detect_image_magic(head: bytes) -> str | None:
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    return None


@dataclass
class _MobiImageRecord:
    record_index: int
    offset: int
    length: int
    width: int
    height: int
    img_format: str


def _scan_mobi_images(mobi_path: Path) -> list[_MobiImageRecord]:
    """Parse PalmDB + MOBI + EXTH headers and return ordered comic page image records."""
    file_size = mobi_path.stat().st_size
    if file_size < 86:
        raise ValueError(f"File too small to be a valid MOBI/AZW archive: {mobi_path}")

    with mobi_path.open("rb") as f:
        pdb_header = f.read(78)
        num_records = struct.unpack(">H", pdb_header[76:78])[0]
        if num_records < 2:
            raise ValueError(f"Invalid PalmDB record count ({num_records}) in {mobi_path}")

        offsets: list[int] = []
        for _ in range(num_records):
            entry = f.read(8)
            if len(entry) < 8:
                break
            off, _attr_uid = struct.unpack(">II", entry)
            offsets.append(off)
        offsets.append(file_size)

        def read_record(idx: int) -> bytes:
            start = offsets[idx]
            end = offsets[idx + 1] if idx + 1 < len(offsets) else file_size
            if start < 0 or end <= start or start >= file_size:
                return b""
            f.seek(start)
            return f.read(end - start)

        rec0 = read_record(0)
        first_image_index = 1
        cover_rec_idx: int | None = None
        thumb_rec_idx: int | None = None

        if len(rec0) >= 132 and rec0[16:20] == b"MOBI":
            mobi_hdr_len = struct.unpack(">I", rec0[20:24])[0]
            raw_first_img = struct.unpack(">I", rec0[108:112])[0]
            if 1 <= raw_first_img < num_records:
                first_image_index = raw_first_img
            exth_flags = struct.unpack(">I", rec0[128:132])[0]
            if (exth_flags & 0x40) and (16 + mobi_hdr_len + 12) <= len(rec0):
                exth_pos = 16 + mobi_hdr_len
                if rec0[exth_pos : exth_pos + 4] == b"EXTH":
                    _exth_len, exth_cnt = struct.unpack(">II", rec0[exth_pos + 4 : exth_pos + 12])
                    p = exth_pos + 12
                    for _ in range(exth_cnt):
                        if p + 8 > len(rec0):
                            break
                        rtype, rlen = struct.unpack(">II", rec0[p : p + 8])
                        if rlen < 8 or p + rlen > len(rec0):
                            break
                        rdata = rec0[p + 8 : p + rlen]
                        if rtype == 201 and len(rdata) == 4:
                            off201 = struct.unpack(">I", rdata)[0]
                            if off201 != 0xFFFFFFFF:
                                cover_rec_idx = first_image_index + off201
                        elif rtype == 202 and len(rdata) == 4:
                            off202 = struct.unpack(">I", rdata)[0]
                            if off202 != 0xFFFFFFFF:
                                thumb_rec_idx = first_image_index + off202
                        p += rlen

        records: list[_MobiImageRecord] = []
        first_page_thumb: np.ndarray | None = None

        for idx in range(first_image_index, len(offsets) - 1):
            start = offsets[idx]
            end = offsets[idx + 1]
            rec_len = end - start
            if rec_len <= 0:
                continue
            f.seek(start)
            head = f.read(min(16, rec_len))

            # Dual-format MOBI7/KF8 boundary: stop once primary image pool ends
            if head.startswith(b"BOUNDARY"):
                if records:
                    break
                continue

            if idx == thumb_rec_idx:
                continue

            img_fmt = _detect_image_magic(head)
            if img_fmt is None:
                continue
            # Filter tiny non-comic metadata icons (< 4KB)
            if rec_len < 4096:
                continue

            f.seek(start)
            data = f.read(rec_len)
            try:
                with Image.open(io.BytesIO(data)) as im:
                    w, h = im.size
                    if min(w, h) < 250:
                        continue
                    # Skip duplicate EXTH CoverOffset (201) appended after actual comic pages
                    if cover_rec_idx is not None and idx == cover_rec_idx and records and first_page_thumb is not None:
                        cur_thumb = np.asarray(im.convert("L").resize((32, 32)), dtype=np.float32)
                        if float(np.mean(np.abs(cur_thumb - first_page_thumb))) < 3.5:
                            continue
                    if first_page_thumb is None:
                        first_page_thumb = np.asarray(im.convert("L").resize((32, 32)), dtype=np.float32)
            except Exception:
                continue

            records.append(
                _MobiImageRecord(
                    record_index=idx,
                    offset=start,
                    length=rec_len,
                    width=w,
                    height=h,
                    img_format=img_fmt,
                )
            )

    return records


# ======================================================================================
# 3. CBZ / ZIP & EPUB Archive Readers
# ======================================================================================

def _list_cbz_members(zf: zipfile.ZipFile) -> list[str]:
    members: list[str] = []
    for info in zf.infolist():
        if info.is_dir():
            continue
        if _is_ignored_member(info.filename):
            continue
        if Path(info.filename).suffix.lower() in IMAGE_EXTENSIONS:
            members.append(info.filename)
    members.sort(key=natural_sort_key)
    return members


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def _extract_img_srcs_from_xhtml(raw_html: bytes, html_member: str) -> list[str]:
    """Parse XHTML/HTML spine document and extract referenced image paths in document order."""
    base_dir = posixpath.dirname(html_member)
    refs: list[str] = []
    text = raw_html.decode("utf-8", errors="ignore")

    # Fast, tolerant regex preserving exact appearance order across <img src=...>, <image xlink:href=...>, <image href=...>
    for m in re.finditer(
        r"<(?:img|image)\b[^>]*(?:src|xlink:href|href)\s*=\s*[\"']([^\"'#?]+)",
        text,
        flags=re.IGNORECASE,
    ):
        rel = unquote(m.group(1)).replace("\\", "/")
        joined = posixpath.normpath(posixpath.join(base_dir, rel)) if base_dir else posixpath.normpath(rel)
        joined = joined.lstrip("/")
        if Path(joined).suffix.lower() in IMAGE_EXTENSIONS:
            refs.append(joined)
    return refs


def _list_epub_members(zf: zipfile.ZipFile) -> list[str]:
    """Extract EPUB comic image paths in OPF spine reading order, falling back to natural sort."""
    all_names = set(zf.namelist())
    name_lower_map = {n.lower(): n for n in all_names}

    opf_path: str | None = None
    if "META-INF/container.xml" in all_names:
        try:
            root = ET.fromstring(zf.read("META-INF/container.xml"))
            for el in root.iter():
                if _local_tag(el.tag) == "rootfile":
                    fp = el.attrib.get("full-path")
                    if fp and fp in all_names:
                        opf_path = fp
                        break
        except Exception:
            opf_path = None

    if opf_path is None:
        opfs = sorted(n for n in all_names if n.lower().endswith(".opf") and not _is_ignored_member(n))
        opf_path = opfs[0] if opfs else None

    ordered_images: list[str] = []
    seen: set[str] = set()

    if opf_path:
        try:
            opf_dir = posixpath.dirname(opf_path)
            opf_root = ET.fromstring(zf.read(opf_path))
            manifest_hrefs: dict[str, str] = {}
            spine_idrefs: list[str] = []
            for el in opf_root.iter():
                lt = _local_tag(el.tag)
                if lt == "item":
                    iid = el.attrib.get("id", "")
                    href = el.attrib.get("href", "")
                    if iid and href:
                        resolved = posixpath.normpath(posixpath.join(opf_dir, unquote(href))) if opf_dir else posixpath.normpath(unquote(href))
                        manifest_hrefs[iid] = resolved.lstrip("/")
                elif lt == "itemref":
                    idref = el.attrib.get("idref", "")
                    if idref:
                        spine_idrefs.append(idref)

            for idref in spine_idrefs:
                href = manifest_hrefs.get(idref)
                if not href:
                    continue
                actual = href if href in all_names else name_lower_map.get(href.lower())
                if not actual:
                    continue
                if Path(actual).suffix.lower() in IMAGE_EXTENSIONS:
                    if actual not in seen:
                        seen.add(actual)
                        ordered_images.append(actual)
                else:
                    html_bytes = zf.read(actual)
                    for img_cand in _extract_img_srcs_from_xhtml(html_bytes, actual):
                        resolved_img = img_cand if img_cand in all_names else name_lower_map.get(img_cand.lower())
                        if resolved_img and resolved_img not in seen and not _is_ignored_member(resolved_img):
                            seen.add(resolved_img)
                            ordered_images.append(resolved_img)
        except Exception:
            ordered_images = []

    if ordered_images:
        return ordered_images
    return _list_cbz_members(zf)


# ======================================================================================
# 4. Unified Input Resolution, Inspection & Extraction Public API
# ======================================================================================

def _normalize_inputs(inputs: list[str | Path] | str | Path) -> list[Path]:
    if isinstance(inputs, (str, Path)):
        paths = [Path(inputs)]
    else:
        paths = [Path(p) for p in inputs]
    if not paths:
        raise ValueError("No comic input paths provided.")
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Comic input not found: {p}")
    return paths


def _collect_image_files_from_dir(directory: Path) -> list[Path]:
    direct = [
        p
        for p in directory.iterdir()
        if p.is_file() and not _is_ignored_member(p.name) and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if direct:
        direct.sort(key=lambda p: natural_sort_key(p.name))
        return direct
    recursive = [
        p
        for p in directory.rglob("*")
        if p.is_file()
        and not _is_ignored_member(str(p.relative_to(directory)))
        and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    recursive.sort(key=lambda p: natural_sort_key(str(p.relative_to(directory))))
    return recursive


def _classify_inputs(paths: list[Path]) -> tuple[str, Path | list[Path]]:
    """Classify inputs into ('pdf'|'mobi'|'cbz'|'epub'|'images', payload)."""
    if len(paths) == 1:
        p = paths[0]
        if p.is_dir():
            imgs = _collect_image_files_from_dir(p)
            if not imgs:
                raise ValueError(f"No supported comic image files found in directory: {p}")
            return "images", imgs
        ext = p.suffix.lower()
        if ext in PDF_EXTENSIONS:
            return "pdf", p
        if ext in MOBI_EXTENSIONS:
            return "mobi", p
        if ext in ZIP_COMIC_EXTENSIONS:
            return "cbz", p
        if ext in EPUB_EXTENSIONS:
            return "epub", p
        if ext in IMAGE_EXTENSIONS:
            return "images", [p]
        raise ValueError(f"Unsupported comic input format '{ext}': {p}")

    # Multiple inputs: gather image files and/or directories of images in natural order
    collected: list[Path] = []
    for p in paths:
        if p.is_dir():
            collected.extend(_collect_image_files_from_dir(p))
        elif p.suffix.lower() in IMAGE_EXTENSIONS:
            collected.append(p)
        else:
            raise ValueError(
                f"Multi-input mode supports image files/directories; container '{p.name}' must be passed alone."
            )
    if not collected:
        raise ValueError("No supported comic image files found in provided inputs.")
    collected.sort(key=lambda p: natural_sort_key(str(p)))
    return "images", collected


def inspect_comic(
    inputs: list[str | Path] | str | Path,
    *,
    pdf_dpi: int = 180,
) -> ComicInspectResult:
    """Fast read-only inspection of any comic source (returns page count, sizes, spreads without disk extraction)."""
    paths = _normalize_inputs(inputs)
    fmt, payload = _classify_inputs(paths)
    source_label = str(paths[0].resolve()) if len(paths) == 1 else f"{paths[0].parent.resolve()} ({len(paths)} inputs)"
    pages: list[ComicPageInfo] = []

    if fmt == "images":
        assert isinstance(payload, list)
        for i, img_path in enumerate(payload, start=1):
            with Image.open(img_path) as im:
                w, h = im.size
            pages.append(
                ComicPageInfo(
                    index=i,
                    label=img_path.name,
                    width=w,
                    height=h,
                    is_spread=_is_spread_size(w, h),
                    source_format="images",
                    source_ref=str(img_path.resolve()),
                )
            )

    elif fmt == "cbz":
        assert isinstance(payload, Path)
        with zipfile.ZipFile(payload, "r") as zf:
            members = _list_cbz_members(zf)
            for i, member in enumerate(members, start=1):
                with zf.open(member, "r") as fp:
                    with Image.open(fp) as im:
                        w, h = im.size
                pages.append(
                    ComicPageInfo(
                        index=i,
                        label=Path(member).name,
                        width=w,
                        height=h,
                        is_spread=_is_spread_size(w, h),
                        source_format="cbz",
                        source_ref=member,
                    )
                )

    elif fmt == "epub":
        assert isinstance(payload, Path)
        with zipfile.ZipFile(payload, "r") as zf:
            members = _list_epub_members(zf)
            for i, member in enumerate(members, start=1):
                with zf.open(member, "r") as fp:
                    with Image.open(fp) as im:
                        w, h = im.size
                pages.append(
                    ComicPageInfo(
                        index=i,
                        label=Path(member).name,
                        width=w,
                        height=h,
                        is_spread=_is_spread_size(w, h),
                        source_format="epub",
                        source_ref=member,
                    )
                )

    elif fmt == "mobi":
        assert isinstance(payload, Path)
        recs = _scan_mobi_images(payload)
        for i, rec in enumerate(recs, start=1):
            pages.append(
                ComicPageInfo(
                    index=i,
                    label=f"page_{i:04d}.{rec.img_format}",
                    width=rec.width,
                    height=rec.height,
                    is_spread=_is_spread_size(rec.width, rec.height),
                    source_format="mobi",
                    source_ref=f"record:{rec.record_index}",
                )
            )

    elif fmt == "pdf":
        assert isinstance(payload, Path)
        backend, mod = _try_import_pdf_backend()
        if backend == "pypdfium2":
            doc = mod.PdfDocument(str(payload))
            try:
                scale = pdf_dpi / 72.0
                for i in range(len(doc)):
                    page = doc[i]
                    w_pt, h_pt = page.get_size()
                    w = max(1, int(round(w_pt * scale)))
                    h = max(1, int(round(h_pt * scale)))
                    pages.append(
                        ComicPageInfo(
                            index=i + 1,
                            label=f"page_{i + 1:04d}.png",
                            width=w,
                            height=h,
                            is_spread=_is_spread_size(w, h),
                            source_format="pdf",
                            source_ref=f"pdf_page:{i + 1}",
                        )
                    )
            finally:
                doc.close()
        elif backend == "fitz":
            doc = mod.open(str(payload))
            try:
                scale = pdf_dpi / 72.0
                for i, page in enumerate(doc):
                    rect = page.rect
                    w = max(1, int(round(rect.width * scale)))
                    h = max(1, int(round(rect.height * scale)))
                    pages.append(
                        ComicPageInfo(
                            index=i + 1,
                            label=f"page_{i + 1:04d}.png",
                            width=w,
                            height=h,
                            is_spread=_is_spread_size(w, h),
                            source_format="pdf",
                            source_ref=f"pdf_page:{i + 1}",
                        )
                    )
            finally:
                doc.close()
        else:
            reader = _PurePythonPDFReader(payload)
            for i, entry in enumerate(reader.entries, start=1):
                pages.append(
                    ComicPageInfo(
                        index=i,
                        label=f"page_{i:04d}.png",
                        width=entry.width,
                        height=entry.height,
                        is_spread=_is_spread_size(entry.width, entry.height),
                        source_format="pdf",
                        source_ref=f"pdf_obj:{entry.obj_num}",
                    )
                )

    spread_count = sum(1 for p in pages if p.is_spread)
    return ComicInspectResult(
        source_path=source_label,
        format=fmt,
        total_pages=len(pages),
        spread_count=spread_count,
        pages=pages,
    )


def _split_spread_image(img: Image.Image, reading_direction: ReadingDirection) -> list[Image.Image]:
    """Split a double-page spread horizontally into two single pages in strict RTL or LTR order."""
    w, h = img.size
    if not _is_spread_size(w, h):
        return [img]
    mid = w // 2
    left = img.crop((0, 0, mid, h))
    right = img.crop((mid, 0, w, h))
    return [right, left] if reading_direction == ReadingDirection.RTL else [left, right]


def _save_normalized_page(img: Image.Image, out_dir: Path, out_index: int) -> Path:
    dest = out_dir / f"page_{out_index:04d}.png"
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    rgb.save(dest, format="PNG")
    return dest


def extract_comic_pages(
    inputs: list[str | Path] | str | Path,
    out_dir: str | Path,
    *,
    page_range: str | None = None,
    max_pages: int | None = None,
    split_spreads: bool = False,
    reading_direction: ReadingDirection = ReadingDirection.RTL,
    pdf_dpi: int = 180,
    source_page_numbers: list[int] | None = None,
) -> list[Path]:
    """Extract selected comic pages into normalized sequential PNG files in `out_dir`."""
    paths = _normalize_inputs(inputs)
    fmt, payload = _classify_inputs(paths)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    cap = max_pages if (max_pages is not None and max_pages > 0) else None

    def emit(img: Image.Image, source_number: int) -> bool:
        """Save image (splitting spread if requested). Returns False when `max_pages` cap is reached."""
        parts = _split_spread_image(img, reading_direction) if split_spreads else [img]
        for part in parts:
            if cap is not None and len(saved) >= cap:
                return False
            saved.append(_save_normalized_page(part, out, len(saved) + 1))
            # Preserve the original 1-based number even for reordered selections and split spreads.
            if source_page_numbers is not None:
                source_page_numbers.append(source_number)
        return cap is None or len(saved) < cap

    if fmt == "images":
        assert isinstance(payload, list)
        selected = parse_page_range(page_range, len(payload))
        for pno in selected:
            with Image.open(payload[pno - 1]) as im:
                if not emit(im.copy(), pno):
                    break

    elif fmt in ("cbz", "epub"):
        assert isinstance(payload, Path)
        with zipfile.ZipFile(payload, "r") as zf:
            members = _list_cbz_members(zf) if fmt == "cbz" else _list_epub_members(zf)
            selected = parse_page_range(page_range, len(members))
            for pno in selected:
                data = zf.read(members[pno - 1])
                with Image.open(io.BytesIO(data)) as im:
                    if not emit(im.copy(), pno):
                        break

    elif fmt == "mobi":
        assert isinstance(payload, Path)
        recs = _scan_mobi_images(payload)
        selected = parse_page_range(page_range, len(recs))
        with payload.open("rb") as f:
            for pno in selected:
                rec = recs[pno - 1]
                f.seek(rec.offset)
                data = f.read(rec.length)
                with Image.open(io.BytesIO(data)) as im:
                    if not emit(im.copy(), pno):
                        break

    elif fmt == "pdf":
        assert isinstance(payload, Path)
        backend, mod = _try_import_pdf_backend()
        if backend == "pypdfium2":
            doc = mod.PdfDocument(str(payload))
            try:
                selected = parse_page_range(page_range, len(doc))
                scale = pdf_dpi / 72.0
                for pno in selected:
                    bmp = doc[pno - 1].render(scale=scale)
                    pil_img = bmp.to_pil()
                    if not emit(pil_img, pno):
                        break
            finally:
                doc.close()
        elif backend == "fitz":
            doc = mod.open(str(payload))
            try:
                selected = parse_page_range(page_range, len(doc))
                scale = pdf_dpi / 72.0
                mat = mod.Matrix(scale, scale)
                for pno in selected:
                    pix = doc[pno - 1].get_pixmap(matrix=mat, alpha=False)
                    pil_img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                    if not emit(pil_img, pno):
                        break
            finally:
                doc.close()
        else:
            reader = _PurePythonPDFReader(payload)
            selected = parse_page_range(page_range, len(reader.entries))
            for pno in selected:
                pil_img = reader.decode_image(reader.entries[pno - 1])
                if not emit(pil_img, pno):
                    break

    return saved
