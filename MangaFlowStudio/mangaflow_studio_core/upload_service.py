"""Upload & inspection service for reference novels, reference comics, and style images."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any

from aiohttp import web
from PIL import Image

from . import WORKSPACE_ROOT

ALLOWED_NOVEL_EXTS = {".txt", ".md"}
ALLOWED_COMIC_EXTS = {".pdf", ".mobi", ".cbz", ".epub", ".zip", ".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def _safe_filename(name: str, fallback: str = "upload.bin") -> str:
    clean = Path(name or fallback).name
    clean = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", clean).strip(" .")
    return clean or fallback


def ensure_uploads_dir(projects_dir: Path) -> Path:
    d = projects_dir / "_studio_uploads"
    d.mkdir(parents=True, exist_ok=True)
    return d


def resolve_source_path(raw_path: str, projects_dir: Path) -> Path:
    """Resolve an uploaded, workspace-level, or desktop-picked source path safely."""
    p = Path(raw_path).expanduser().resolve()
    allowed_roots = [
        projects_dir.resolve(),
        WORKSPACE_ROOT.resolve(),
    ]
    if not any(p == root or p.is_relative_to(root) for root in allowed_roots):
        raise ValueError(f"Path outside allowed workspace/projects directories: {raw_path}")
    if not p.exists():
        raise FileNotFoundError(f"Source not found: {raw_path}")
    return p


def inspect_novel_source(path: Path) -> dict[str, Any]:
    """Inspect a novel file (.txt/.md) using MangaFlow's encoding-aware chapter splitter."""
    try:
        from mangaflow.core.novel_loader import load_novel_text, split_chapters

        text = load_novel_text(path)
        chapters = split_chapters(text, filename_stem=path.stem)
        chap_list = [
            {
                "index": c.index,
                "number": c.index,
                "title": c.title,
                "char_count": len(c.text),
                "preview": c.text[:140].replace("\n", " "),
            }
            for c in chapters[:200]
        ]
        return {
            "kind": "novel",
            "path": str(path),
            "name": path.name,
            "total_chars": len(text),
            "chapter_count": len(chapters),
            "chapters": chap_list,
            "excerpt": text[:400],
            "full_text": text[:60000],
        }
    except Exception as exc:
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        return {
            "kind": "novel",
            "path": str(path),
            "name": path.name,
            "total_chars": len(raw_text),
            "chapter_count": 0,
            "chapters": [],
            "excerpt": raw_text[:400],
            "full_text": raw_text[:60000],
            "warning": str(exc),
        }


def _build_preview_urls(source_path: Path, total_pages: int, page_start: int | None, page_end: int | None) -> tuple[dict[str, int], list[dict[str, Any]]]:
    tot = max(0, int(total_pages))
    if tot <= 0:
        return {"page_start": 1, "page_end": 1}, []
    p_lo = max(1, min(tot, int(page_start or 1)))
    default_hi = min(tot, p_lo + 3)
    p_hi = max(p_lo, min(tot, int(page_end or default_hi)))
    # Cap preview strip response to 48 URLs per request so UI renders instantaneously
    q_path = urllib.parse.quote(str(source_path), safe="")
    urls = [
        {
            "page": p,
            "url": f"/api/workbench/comic-source/preview?path={q_path}&page={p}&w=320",
        }
        for p in range(p_lo, min(p_hi, p_lo + 47) + 1)
    ]
    return {"page_start": p_lo, "page_end": p_hi}, urls


def inspect_comic_source(
    paths: list[Path],
    *,
    page_start: int | None = None,
    page_end: int | None = None,
) -> dict[str, Any]:
    """Inspect a comic archive/PDF/MOBI/EPUB/CBZ or image list with page-range & thumbnail preview metadata."""
    if not paths:
        raise ValueError("No comic paths provided")
    primary = paths[0]
    if len(paths) > 1 or primary.is_dir():
        parent = primary if primary.is_dir() else primary.parent
        candidates = list(parent.iterdir()) if primary.is_dir() else paths
        imgs = sorted(
            [p for p in candidates if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS],
            key=lambda x: x.name.lower(),
        )
        total = len(imgs)
        sel_range, previews = _build_preview_urls(parent, total, page_start, page_end)
        pages_meta: list[dict[str, Any]] = []
        for idx, img_p in enumerate(imgs[:500], start=1):
            w_px = h_px = 0
            try:
                with Image.open(img_p) as im:
                    w_px, h_px = im.size
            except Exception:
                pass
            pages_meta.append(
                {
                    "index": idx,
                    "label": img_p.name,
                    "width": w_px,
                    "height": h_px,
                    "is_spread": bool(w_px > 0 and h_px > 0 and (w_px / float(h_px)) >= 1.25),
                }
            )
        return {
            "kind": "comic_images",
            "path": str(parent),
            "paths": [str(p) for p in imgs],
            "name": f"{total} 张参考漫画页",
            "page_count": total,
            "total_pages": total,
            "format": "images",
            "suggested_range": {"page_start": 1, "page_end": min(total, 4) if total else 1},
            "selected_range": sel_range,
            "pages_meta": pages_meta,
            "preview_urls": previews,
        }
    try:
        from mangaflow.core.comic_loader import inspect_comic

        info = inspect_comic(primary)
        info_dict = info.to_dict() if hasattr(info, "to_dict") else (info if isinstance(info, dict) else {})
        total = int(info_dict.get("total_pages") or info_dict.get("page_count") or 0)
        sel_range, previews = _build_preview_urls(primary, total, page_start, page_end)
        raw_pages = info_dict.get("pages") if isinstance(info_dict.get("pages"), list) else []
        pages_meta = [
            {
                "index": int(pg.get("index") or i),
                "label": str(pg.get("label") or f"page_{i:04d}"),
                "width": int(pg.get("width") or 0),
                "height": int(pg.get("height") or 0),
                "is_spread": bool(pg.get("is_spread")),
            }
            for i, pg in enumerate(raw_pages[:500], start=1)
            if isinstance(pg, dict)
        ]
        compact_details = {
            "source_path": str(info_dict.get("source_path") or primary),
            "format": str(info_dict.get("format") or primary.suffix.lstrip(".")),
            "total_pages": total,
            "spread_count": int(info_dict.get("spread_count") or 0),
        }
        return {
            "kind": "comic",
            "path": str(primary),
            "paths": [str(primary)],
            "name": primary.name,
            "page_count": total,
            "total_pages": total,
            "format": str(info_dict.get("format") or primary.suffix.lstrip(".")),
            "suggested_range": {"page_start": 1, "page_end": min(total, 4) if total else 1},
            "selected_range": sel_range,
            "pages_meta": pages_meta,
            "preview_urls": previews,
            "details": compact_details,
        }
    except Exception as exc:
        fallback_cnt = 1 if primary.suffix.lower() in ALLOWED_IMAGE_EXTS else 0
        sel_range, previews = _build_preview_urls(primary, fallback_cnt, page_start, page_end)
        return {
            "kind": "comic",
            "path": str(primary),
            "paths": [str(primary)],
            "name": primary.name,
            "page_count": fallback_cnt,
            "total_pages": fallback_cnt,
            "format": primary.suffix.lstrip("."),
            "suggested_range": {"page_start": 1, "page_end": max(1, fallback_cnt)},
            "selected_range": sel_range,
            "pages_meta": [],
            "preview_urls": previews,
            "warning": str(exc),
        }


def render_comic_source_page_thumbnail(
    source_path: Path,
    projects_dir: Path,
    *,
    page: int = 1,
    width: int = 320,
) -> Path:
    """Extract and disk-cache a fast JPEG thumbnail for a single 1-indexed page of a comic PDF/MOBI/CBZ/EPUB or image dir."""
    eff_page = max(1, int(page or 1))
    eff_w = max(120, min(1200, int(width or 320)))

    cache_dir = ensure_uploads_dir(projects_dir) / "_comic_thumb_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    st = source_path.stat()
    sig_raw = f"{source_path.resolve()}|{st.st_mtime_ns}|{st.st_size}|{eff_page}|{eff_w}"
    cache_key = hashlib.sha256(sig_raw.encode("utf-8")).hexdigest()[:24]
    cached_jpg = cache_dir / f"{cache_key}.jpg"
    if cached_jpg.is_file() and cached_jpg.stat().st_size > 128:
        return cached_jpg

    img_to_scale: Path | None = None
    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    try:
        if source_path.is_dir():
            imgs = sorted(
                [p for p in source_path.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS],
                key=lambda x: x.name.lower(),
            )
            if not imgs or eff_page > len(imgs):
                raise FileNotFoundError(f"Page {eff_page} out of range (1..{len(imgs)})")
            img_to_scale = imgs[eff_page - 1]
        elif source_path.suffix.lower() in ALLOWED_IMAGE_EXTS:
            if eff_page != 1:
                raise FileNotFoundError(f"Single image source only has page 1 (requested {eff_page})")
            img_to_scale = source_path
        else:
            from mangaflow.core.comic_loader import extract_comic_pages

            tmp_ctx = tempfile.TemporaryDirectory(prefix="mf_cthumb_")
            dpi = 110 if eff_w <= 480 else 150
            extracted = extract_comic_pages(
                [source_path],
                Path(tmp_ctx.name),
                page_range=str(eff_page),
                max_pages=1,
                pdf_dpi=dpi,
            )
            if not extracted or not extracted[0].is_file():
                raise FileNotFoundError(f"Page {eff_page} could not be extracted from {source_path.name}")
            img_to_scale = extracted[0]

        with Image.open(img_to_scale) as raw_im:
            rgb = raw_im.convert("RGB")
            iw, ih = rgb.size
            if iw > eff_w:
                nh = max(1, int(round(ih * (eff_w / float(iw)))))
                rgb = rgb.resize((eff_w, nh), Image.Resampling.LANCZOS)
            tmp_jpg = cache_dir / f".{cache_key}_{uuid.uuid4().hex[:6]}.jpg"
            rgb.save(tmp_jpg, format="JPEG", quality=84, optimize=True)
            os.replace(tmp_jpg, cached_jpg)
        return cached_jpg
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


async def handle_multipart_upload(
    request: web.Request,
    projects_dir: Path,
    category: str = "auto",
) -> dict[str, Any]:
    """Save one or more uploaded files (novel, comic, or style reference images) with SHA-256 deduplication."""
    reader = await request.multipart()
    uploads_root = ensure_uploads_dir(projects_dir)
    index_path = uploads_root / "_sha256_index.json"
    sha_index: dict[str, str] = {}
    if index_path.is_file():
        try:
            loaded = json.loads(index_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                sha_index = {str(k): str(v) for k, v in loaded.items() if isinstance(k, str) and isinstance(v, str)}
        except Exception:
            sha_index = {}

    batch_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    batch_dir = uploads_root / batch_id
    staged_items: list[tuple[Path, str, str, str]] = []  # (tmp_path, fname, ext, sha256)
    detected_category = category
    index_dirty = False

    while True:
        part = await reader.next()
        if part is None:
            break
        if part.name == "category":
            val = (await part.text()).strip().lower()
            if val in {"novel", "comic", "reference", "auto"}:
                detected_category = val
            continue
        if not part.filename:
            continue
        fname = _safe_filename(part.filename)
        ext = Path(fname).suffix.lower()
        if detected_category == "auto":
            if ext in ALLOWED_NOVEL_EXTS:
                detected_category = "novel"
            elif ext in ALLOWED_COMIC_EXTS:
                detected_category = "comic"

        tmp_path = uploads_root / f".tmp_{uuid.uuid4().hex[:10]}{ext}"
        hasher = hashlib.sha256()
        with tmp_path.open("wb") as fh:
            while True:
                chunk = await part.read_chunk(128 * 1024)
                if not chunk:
                    break
                hasher.update(chunk)
                fh.write(chunk)
        staged_items.append((tmp_path, fname, ext, hasher.hexdigest()))

    saved_files: list[Path] = []
    deduplicated_flags: list[bool] = []
    # Deduplicate single-file uploads (e.g. large 100MB MOBI/PDF/CBZ/novel archives);
    # for multi-file image batches, keep every uploaded page inside `batch_dir` so directory page numbering stays intact!
    allow_dedup = len(staged_items) == 1
    for tmp_path, fname, ext, digest in staged_items:
        reused: Path | None = None
        if allow_dedup:
            existing_rel = sha_index.get(digest)
            if existing_rel:
                cand = (uploads_root / existing_rel).resolve()
                if cand.is_file() and cand.is_relative_to(uploads_root.resolve()):
                    reused = cand
        if reused is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            saved_files.append(reused)
            deduplicated_flags.append(True)
        else:
            batch_dir.mkdir(parents=True, exist_ok=True)
            target = batch_dir / fname
            idx = 1
            while target.exists():
                target = batch_dir / f"{Path(fname).stem}_{idx}{ext}"
                idx += 1
            os.replace(tmp_path, target)
            if allow_dedup:
                try:
                    sha_index[digest] = str(target.relative_to(uploads_root)).replace("\\", "/")
                    index_dirty = True
                except ValueError:
                    pass
            saved_files.append(target)
            deduplicated_flags.append(False)

    if index_dirty:
        try:
            tmp_idx = uploads_root / f".sha256_{uuid.uuid4().hex[:6]}.json"
            tmp_idx.write_text(json.dumps(sha_index, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp_idx, index_path)
        except OSError:
            pass

    if not saved_files:
        raise web.HTTPBadRequest(text=json.dumps({"error": "No files uploaded"}), content_type="application/json")

    if detected_category == "novel":
        inspection = inspect_novel_source(saved_files[0])
    elif detected_category == "comic":
        inspection = inspect_comic_source(saved_files)
    else:
        inspection = {
            "kind": "reference",
            "path": str(saved_files[0]),
            "paths": [str(p) for p in saved_files],
            "name": saved_files[0].name,
            "count": len(saved_files),
        }

    return {
        "batch_id": batch_id,
        "category": detected_category,
        "deduplicated": any(deduplicated_flags),
        "files": [
            {
                "name": p.name,
                "path": str(p),
                "size_bytes": p.stat().st_size,
                "deduplicated": dedup,
            }
            for p, dedup in zip(saved_files, deduplicated_flags)
        ],
        "inspection": inspection,
    }
