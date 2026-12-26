"""Command-line interface for MangaFlow."""

from __future__ import annotations

import argparse
import asyncio
import errno
import json
import logging
import os
import sys
import unicodedata
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .core.comic_loader import inspect_comic
from .core.config import MangaFlowConfig
from .core.models import ColorMode, ReadingDirection, RedrawLayoutMode, RedrawMode, SourceDomain, TextOrientation
from .core.novel_loader import (
    detect_chapter_numbering_anomaly,
    load_novel_text,
    select_novel_excerpt,
    split_chapters,
)
from .core.styles import STYLE_PRESETS, build_style_spec, list_style_presets
from .director.templates import PAGE_TEMPLATES, list_templates_summary
from .pipeline.runner import MangaPipelineRunner
from .postprocess.screentone import convert_file_to_screentone
from .providers.registry import run_doctor


# ---------------- Unicode-Aware Table Formatting Helpers ----------------

def _display_width(text: str) -> int:
    w = 0
    for ch in text:
        eaw = unicodedata.east_asian_width(ch)
        w += 2 if eaw in ("F", "W") else 1
    return w


def _pad_cell(text: str, width: int, align: str = "left") -> str:
    s = str(text)
    dw = _display_width(s)
    pad = max(0, width - dw)
    if align == "right":
        return " " * pad + s
    return s + " " * pad


def _format_table(headers: list[str], rows: list[list[Any]], alignments: list[str] | None = None) -> str:
    str_rows = [[str(c) for c in r] for r in rows]
    col_count = len(headers)
    widths = [_display_width(h) for h in headers]
    for r in str_rows:
        for i in range(min(col_count, len(r))):
            widths[i] = max(widths[i], _display_width(r[i]))
    aligns = alignments or ["left"] * col_count

    header_line = "  ".join(_pad_cell(headers[i], widths[i], aligns[i]) for i in range(col_count))
    sep_line = "  ".join("-" * widths[i] for i in range(col_count))
    body_lines = [
        "  ".join(_pad_cell(r[i] if i < len(r) else "", widths[i], aligns[i]) for i in range(col_count))
        for r in str_rows
    ]
    return "\n".join([header_line, sep_line, *body_lines])


def _fmt_mb(path_str: str | None) -> str:
    if not path_str:
        return "-"
    p = Path(path_str)
    if not p.is_file():
        return "missing"
    sz = p.stat().st_size
    if sz >= 1024 * 1024:
        return f"{sz / (1024 * 1024):.2f} MB"
    return f"{sz / 1024:.1f} KB"


def _desu_launch_hint(cfg: MangaFlowConfig, desu_zip: str | None) -> dict[str, str]:
    """Build exact manga-editor-desu launch command & direct `?load_project=...` URL."""
    if not desu_zip:
        return {}
    zpath = Path(desu_zip).resolve()
    editor_dir = Path(cfg.desu.editor_dir).resolve()
    workspace_root = editor_dir.parent
    default_projects_dir = (workspace_root / "mangaflow_outputs").resolve()
    server_url = cfg.desu.server_url.rstrip("/")
    serve_script = editor_dir / "serve.py"

    if zpath.is_relative_to(default_projects_dir):
        rel = zpath.relative_to(default_projects_dir).as_posix()
        cmd = f'uv run --project "{workspace_root / "mangaflow"}" python "{serve_script}" --port 8765'
    else:
        base = zpath.parent.parent if zpath.parent.name == "export" else zpath.parent
        rel = zpath.relative_to(base).as_posix()
        cmd = f'uv run --project "{workspace_root / "mangaflow"}" python "{serve_script}" --port 8765 --projects-dir "{base}"'
    url = f"{server_url}/?load_project={quote(rel, safe='/')}"
    return {"command": cmd, "url": url, "rel_path": rel}


def _doctor_remediation_hint(role: str, info: dict[str, Any]) -> str:
    """Route actionable troubleshooting guidance strictly via structured auth_mode/protocol/provider fields."""
    auth_mode = str(info.get("auth_mode") or "").lower().strip()
    protocol = str(info.get("protocol") or "").lower().strip()
    prov = str(info.get("provider") or "").lower().strip()
    err = str(info.get("error") or info.get("detail") or "").lower()

    if "429" in err or "resource_exhausted" in err or "quota" in err or "rate limit" in err:
        return "后端认证正常，但当前触发了临时限流/配额峰值 (HTTP 429)。建议保持 `concurrency: 1`、`min_request_interval_seconds: 5.0` 并稍后重试。"
    if auth_mode == "gcloud_adc" or protocol == "vertex_ai":
        return "请运行 `gcloud auth application-default login` 或 `gcloud auth login`，并核对 `vertex_project` 权限与网络代理。"
    if auth_mode == "api_key":
        return "请检查配置中的 `auth.api_key` 或对应环境变量（如 `GEMINI_API_KEY` / `OPENAI_API_KEY`），确认密钥有效且未欠费。"
    if auth_mode == "bearer_token":
        return "请检查 `auth.bearer_token` 或 `auth.bearer_token_env` 指向的 OAuth/订阅 Token 是否有效未过期。"
    if protocol == "moss_image":
        if info.get("upgrade_hint"):
            return str(info["upgrade_hint"])
        return (
            "MOSS-Image 需要 ComfyUI >= 0.42.0（推荐 0.43.0+）及核心权重 "
            "moss_image_sft_int8_convrot.safetensors / qwen3.5_9b_int8_convrot.safetensors / flux2-vae.safetensors；"
            "请先升级 ComfyUI 并按 config.comfyui_moss.yaml 注释下载模型。"
        )
    if prov == "comfyui" or protocol in ("anima", "sdxl", "flux"):
        return "请确认 ComfyUI 服务已启动且 `base_url` 端口可访问（默认 http://127.0.0.1:8088）。"
    if "connect" in err or "refused" in err or "timeout" in err:
        return f"请检查 {role} ({prov}) 的网络连通性、代理设置与 `base_url`。"
    return f"请检查 {role} ({prov}) 配置中的地址、模型名与认证方式。"


def _build_status_payload(runner: MangaPipelineRunner) -> dict[str, Any]:
    manifest = runner.load_manifest()
    panels = manifest.all_panels()
    status_counts: dict[str, int] = {}
    qa_scores: list[float] = []
    low_qa_panels: list[dict[str, Any]] = []
    needs_review_panels: list[dict[str, Any]] = []
    qa_threshold = float(runner.cfg.qa_pass_threshold)
    has_qa = bool(manifest.qa_history)
    for p in panels:
        status_counts[p.status] = status_counts.get(p.status, 0) + 1
        sc_val: float | None = None
        if p.qa_score is not None:
            sc_val = float(p.qa_score)
            qa_scores.append(sc_val)
            if sc_val < 7.5:
                low_qa_panels.append({"panel_id": p.id, "qa_score": sc_val})
        if (
            (sc_val is not None and sc_val < qa_threshold)
            or p.status in ("needs_fix", "failed")
            or (has_qa and p.status != "qa_passed")
        ):
            needs_review_panels.append(
                {
                    "panel_id": p.id,
                    "status": p.status,
                    "qa_score": sc_val,
                    "feedback": (p.qa_feedback or "")[:96],
                }
            )

    hist_rows = runner.history.summarize_all()
    total_versions = sum(int(r["versions"]) for r in hist_rows)
    multi_ver_targets = sum(1 for r in hist_rows if int(r["versions"]) > 1)

    composed_count = sum(1 for pg in manifest.pages if pg.composed_image_path and Path(pg.composed_image_path).is_file())
    pdf_path = manifest.output_pdf
    pdf_bytes = Path(pdf_path).stat().st_size if (pdf_path and Path(pdf_path).is_file()) else 0
    desu_path = manifest.desu_project_zip
    desu_bytes = Path(desu_path).stat().st_size if (desu_path and Path(desu_path).is_file()) else 0

    vrep = runner.validate(manifest)
    avg_qa = round(sum(qa_scores) / len(qa_scores), 2) if qa_scores else None
    hist_avg_qa = (
        round(sum(r.overall_score for r in manifest.qa_history) / len(manifest.qa_history), 2)
        if manifest.qa_history
        else None
    )

    return {
        "project_id": manifest.project_id,
        "title": manifest.title,
        "mode": manifest.mode,
        "language": manifest.language,
        "style": manifest.style.preset,
        "color_mode": manifest.style.color_mode.value,
        "reading_direction": manifest.style.reading_direction.value,
        "text_orientation": manifest.style.text_orientation.value,
        "pages": len(manifest.pages),
        "composed_pages": composed_count,
        "panels": len(panels),
        "panel_statuses": status_counts,
        "history_targets": len(hist_rows),
        "history_total_versions": total_versions,
        "history_multi_version_targets": multi_ver_targets,
        "qa_reports": len(manifest.qa_history),
        "avg_panel_qa_score": avg_qa,
        "avg_page_qa_score": hist_avg_qa,
        "qa_pass_threshold": qa_threshold,
        "low_qa_panels": low_qa_panels,
        "needs_review_panels": needs_review_panels,
        "pdf": pdf_path,
        "pdf_bytes": pdf_bytes,
        "desu_zip": desu_path,
        "desu_zip_bytes": desu_bytes,
        "validation_ok": vrep.ok,
        "validation_errors": len(vrep.errors),
        "validation_warnings": len(vrep.warnings),
    }


def _add_style_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--style", default="monochrome_seinen", help="Style preset ID (see `mangaflow styles`)")
    parser.add_argument("--color-mode", choices=[m.value for m in ColorMode], help="Override color mode")
    parser.add_argument("--accent-color", help="Spot accent color for duotone mode (e.g. 'crimson red')")
    parser.add_argument("--art-style", help="Custom art style prompt override")
    parser.add_argument("--artist-tags", help="Comma-separated fixed artist tags (for Anima/SDXL)")
    parser.add_argument("--style-ref", nargs="+", help="1-3 target artist/style reference image paths for style transfer")
    parser.add_argument("--anatomy-proportion", help="Custom anatomical proportion guidance (e.g. realistic 7.5-head seinen)")
    parser.add_argument("--reading-dir", choices=["rtl", "ltr"], help="Reading direction override")
    parser.add_argument("--text-orient", choices=["vertical", "horizontal"], help="Dialogue text orientation override")
    parser.add_argument("--extra-positive", help="Extra positive style keywords")
    parser.add_argument("--extra-negative", help="Extra negative keywords")


def _style_from_args(args: argparse.Namespace):
    overrides: dict[str, Any] = {}
    if getattr(args, "color_mode", None):
        overrides["color_mode"] = ColorMode(args.color_mode)
    if getattr(args, "accent_color", None):
        overrides["accent_color"] = args.accent_color
    if getattr(args, "art_style", None):
        overrides["art_style"] = args.art_style
    if getattr(args, "artist_tags", None):
        overrides["artist_tags"] = [t.strip() for t in args.artist_tags.split(",") if t.strip()]
    if getattr(args, "style_ref", None):
        overrides["style_reference_paths"] = [str(Path(p).resolve()) for p in args.style_ref]
    if getattr(args, "anatomy_proportion", None):
        overrides["anatomy_proportion"] = args.anatomy_proportion
    if getattr(args, "reading_dir", None):
        overrides["reading_direction"] = ReadingDirection(args.reading_dir)
    if getattr(args, "text_orient", None):
        overrides["text_orientation"] = TextOrientation(args.text_orient)
    if getattr(args, "extra_positive", None):
        overrides["extra_positive"] = args.extra_positive
    if getattr(args, "extra_negative", None):
        overrides["extra_negative"] = args.extra_negative
    return build_style_spec(args.style, overrides)


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser supporting `-c/--config`, `--provider`, and `--json` before OR after subcommands."""
    # Shared parent inherited by every subcommand using SUPPRESS so root values aren't overwritten!
    shared_parent = argparse.ArgumentParser(add_help=False)
    shared_parent.add_argument("--config", "-c", default=argparse.SUPPRESS, help="Path to config.yaml / config.json")
    shared_parent.add_argument(
        "--provider",
        choices=["nano_banana", "comfyui", "openai_compat"],
        default=argparse.SUPPRESS,
        help="Override active image provider",
    )
    shared_parent.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Output structured JSON")

    parser = argparse.ArgumentParser(
        prog="mangaflow",
        description="Universal Professional Manga Generation & Redraw Engine",
    )
    parser.add_argument("--config", "-c", default=None, help="Path to config.yaml / config.json")
    parser.add_argument(
        "--provider",
        choices=["nano_banana", "comfyui", "openai_compat"],
        default=None,
        help="Override active image provider",
    )
    parser.add_argument("--json", action="store_true", default=False, help="Output structured JSON")

    sub = parser.add_subparsers(dest="cmd", required=True)

    # 1) novel2manga
    p_n2m = sub.add_parser(
        "novel2manga",
        parents=[shared_parent],
        help="Convert a novel/script into multi-page manga + Manga Editor Desu project",
    )
    p_n2m.add_argument("--input", "-i", required=True, help="Path to novel/script text/markdown file (UTF-8/GB18030/GBK auto-detected)")
    p_n2m.add_argument("--out", "-o", required=True, help="Output project directory")
    p_n2m.add_argument("--pages", "-p", type=int, default=4, help="Target page count")
    p_n2m.add_argument("--chapter", type=int, default=None, help="Select a single 1-based chapter index (see `mangaflow chapters`)")
    p_n2m.add_argument("--chapter-range", default=None, help="Select an inclusive 1-based chapter range, e.g. '1-2'")
    p_n2m.add_argument("--max-chars", type=int, default=16000, help="Maximum source characters fed to director LLM (auto-truncates cleanly at boundary)")
    p_n2m.add_argument("--title", default="", help="Optional manga title override")
    p_n2m.add_argument("--cover", action="store_true", help="Make page 1 a full-bleed cover")
    p_n2m.add_argument("--cover-full-color", action="store_true", help="Render page 1 cover in full color even for monochrome manga")
    p_n2m.add_argument("--lang", default="zh", help="Dialogue language (zh / ja / en)")
    p_n2m.add_argument("--page-mode", choices=["panel", "whole_page"], default="panel", help="Panel-by-panel or whole-page layout-guided rendering")
    p_n2m.add_argument("--reuse-bible", default=None, help="Path to previous chapter's manifest.json (or dir) to inherit character/location IDs & reference sheets")
    p_n2m.add_argument("--plan-only", action="store_true", help="Direct storyboard, validate, and export render_queue.json only (zero cloud image calls)")
    p_n2m.add_argument("--no-qa", action="store_true", help="Skip VLM QA loop")
    _add_style_args(p_n2m)

    # 1b) chapters (inspect detected chapters in any long-form novel TXT)
    p_ch = sub.add_parser(
        "chapters",
        parents=[shared_parent],
        help="Detect and list chapters (encoding-safe & ad-cleaned) in a novel text file",
    )
    p_ch.add_argument("--input", "-i", required=True, help="Path to novel text/markdown file")
    p_ch.add_argument("--limit", type=int, default=None, help="Max rows to display in table mode (default 30; pass 0 to list all)")

    # 1c) comic-pages (inspect pages & spreads in any PDF / MOBI / CBZ / EPUB / image dir)
    p_cp = sub.add_parser(
        "comic-pages",
        parents=[shared_parent],
        help="Inspect page count, resolutions, and spreads in any comic (PDF/MOBI/CBZ/EPUB/images)",
    )
    p_cp.add_argument("paths", nargs="*", help="Positional path(s) to PDF, MOBI/AZW3, CBZ/ZIP, EPUB, image(s), or directory")
    p_cp.add_argument("--input", "-i", nargs="+", default=None, help="Path(s) to PDF, MOBI/AZW3, CBZ/ZIP, EPUB, image(s), or directory")
    p_cp.add_argument("--pdf-dpi", type=int, default=180, help="Target DPI for PDF inspection when pypdfium2/PyMuPDF is installed")
    p_cp.add_argument("--limit", type=int, default=None, help="Max rows to display in table mode (default 30; pass 0 to list all)")

    # 2) manga2manga (Redraw / Style Transfer / Remaster / Colorize / 2D<->3D)
    p_m2m = sub.add_parser(
        "manga2manga",
        parents=[shared_parent],
        help="Redraw/restyle existing comics (PDF/MOBI/CBZ/EPUB/images) into a new target style",
    )
    p_m2m.add_argument("--input", "-i", nargs="+", required=True, help="Source comic input(s): PDF, MOBI/AZW3, CBZ/ZIP, EPUB, image(s), or directory")
    p_m2m.add_argument("--out", "-o", required=True, help="Output project directory")
    p_m2m.add_argument("--title", default="Manga Redraw", help="Project title")
    p_m2m.add_argument("--page-range", default=None, help="1-based source page range to process (e.g. '1-5', '2,4,7-9', '10-')")
    p_m2m.add_argument("--max-pages", type=int, default=None, help="Maximum number of extracted source pages to process")
    p_m2m.add_argument("--split-spreads", action="store_true", help="Automatically split double-page spreads in source reading direction")
    p_m2m.add_argument("--pdf-dpi", type=int, default=180, help="PDF rasterization DPI when pypdfium2/PyMuPDF is installed")
    p_m2m.add_argument("--segment-mode", choices=["cv", "hybrid", "vlm"], default="hybrid", help="Panel segmentation strategy")
    p_m2m.add_argument("--layout-mode", choices=[m.value for m in RedrawLayoutMode], default="preserve",
                       help="Layout strategy: preserve (keep original frames) / repanel (polygon templates) / recompose (templates + cinematic camera upgrade)")
    p_m2m.add_argument("--panels-per-page", type=int, default=0, help="Panels per page for repanel/recompose mode (0 = dynamic 2-4 rhythm)")
    p_m2m.add_argument("--source-dir", choices=["rtl", "ltr"], default="rtl", help="Source manga reading direction")
    p_m2m.add_argument("--lang", default="zh", help="Target lettering/translation language")
    p_m2m.add_argument("--no-translate", action="store_true", help="Keep original source language dialogue/SFX without translating")
    p_m2m.add_argument("--glossary", default="", help="Optional comma-separated term glossary, e.g. 'SourceA=TargetA,SourceB=TargetB'")
    p_m2m.add_argument("--redraw-mode", choices=[m.value for m in RedrawMode], default="auto",
                       help="Transformation mode: auto / colorize / monochrome_ink / artist_style / 3d_to_2d / 2d_to_3d / genre_shift / remaster")
    p_m2m.add_argument("--source-domain", choices=[d.value for d in SourceDomain], default="manga",
                       help="Source input domain: manga / webtoon / 3d_render / photorealistic / rough_sketch")
    p_m2m.add_argument("--pose-fidelity", choices=["auto", "strict", "balanced", "creative"], default="auto",
                       help="How tightly to lock original proportions/pose ('auto' picks the optimal default per mode)")
    p_m2m.add_argument("--genre-shift", default="", help="Explicit genre/demographic shift note")
    p_m2m.add_argument("--repack-stills", type=int, default=0,
                       help="Legacy alias for --layout-mode repanel --panels-per-page N on 3D/photo stills")
    p_m2m.add_argument("--denoise", type=float, default=0.68, help="Redraw strength for ComfyUI I2I (0.2-1.0)")
    p_m2m.add_argument("--plan-only", action="store_true", help="Segment, analyze, validate, and export render_queue.json only (zero cloud image calls)")
    p_m2m.add_argument("--no-qa", action="store_true", help="Skip VLM QA loop")
    _add_style_args(p_m2m)

    # 2b) Zero-GCP shared render queue & offline compile workflow (`compile`, `export-queue`, `sync-renders`)
    p_compile = sub.add_parser("compile", parents=[shared_parent], help="Offline recompile dual-backend prompts, validate manifest, and optionally export render_queue.json")
    p_compile.add_argument("--dir", "-d", required=True, help="Project directory containing manifest.json")
    p_compile.add_argument("--export-queue", action="store_true", help="Also export/refresh dependency-ordered render_queue.json")

    p_eq = sub.add_parser("export-queue", parents=[shared_parent], help="Export dependency-ordered render_queue.json for external/subagent rendering")
    p_eq.add_argument("--dir", "-d", required=True, help="Project directory containing manifest.json")
    p_eq.add_argument("--stage", choices=["all", "refs", "panels"], default="all", help="Which wave group to export")
    p_eq.add_argument("--only", default=None, help="Optional comma-separated target IDs to include (e.g. ref_c1,p1_1)")

    p_sr = sub.add_parser("sync-renders", parents=[shared_parent], help="Ingest externally rendered images into manifest/history and refresh render_queue.json")
    p_sr.add_argument("--dir", "-d", required=True, help="Project directory containing manifest.json")
    p_sr.add_argument("--compose", action="store_true", help="Also compose pages, PDF, and Desu .zip after syncing")

    # 3) resume / compose / reletter
    p_res = sub.add_parser("resume", parents=[shared_parent], help="Resume an existing project from manifest.json")
    p_res.add_argument("--dir", "-d", required=True, help="Project directory containing manifest.json")
    p_res.add_argument("--no-qa", action="store_true")
    p_res.add_argument("--force", action="store_true", help="Re-generate all panels even if already generated")
    p_res.add_argument("--pages", default=None, help="Optional 1-based page filter (e.g. '1-4' or '2,4,6') for incremental generation")
    p_res.add_argument("--skip-refs", action="store_true", help="Skip generating character/location reference sheets")
    p_res.add_argument("--recompile", action="store_true", help="Recompile dual-backend prompts before rendering")
    p_res.add_argument("--train-loras", action="store_true", help="Force-enable automatic Anima Character Micro-LoRA training")
    p_res.add_argument("--no-train-loras", action="store_true", help="Disable automatic Anima Character Micro-LoRA training for this run")

    p_tl = sub.add_parser("train-loras", parents=[shared_parent], help="Train (or refresh cached) Anima Character Micro-LoRAs from reference sheets")
    p_tl.add_argument("--dir", "-d", required=True, help="Project directory containing manifest.json")
    p_tl.add_argument("--force", action="store_true", help="Re-train LoRAs even when a cached .safetensors exists")
    p_tl.add_argument("--min-panels", type=int, default=None, help="Minimum panel appearances required to train a character LoRA (default from config)")

    p_comp = sub.add_parser("compose", parents=[shared_parent], help="Re-composite pages, PDF, and Manga Editor Desu .zip")
    p_comp.add_argument("--dir", "-d", required=True, help="Project directory containing manifest.json")

    p_rel = sub.add_parser("reletter", parents=[shared_parent], help="Run VLM vision-guided (or --offline deterministic) bubble placement and re-compose")
    p_rel.add_argument("--dir", "-d", required=True, help="Project directory containing manifest.json")
    p_rel.add_argument("--offline", action="store_true", help="Zero-LLM deterministic pass (polygon clamp, RTL/LTR order, SFX tail avoidance, CJK verb-SFX cleanup)")

    # 3b) status / validate / edit / history / rollback
    p_stat = sub.add_parser("status", parents=[shared_parent], help="Show one-screen project status, QA, artifact sizes, and health")
    p_stat.add_argument("--dir", "-d", required=True, help="Project directory containing manifest.json")

    p_val = sub.add_parser("validate", parents=[shared_parent], help="Run static pre-flight validation on manifest.json")
    p_val.add_argument("--dir", "-d", required=True, help="Project directory containing manifest.json")

    p_edit = sub.add_parser("edit", parents=[shared_parent], help="Apply a single-sentence localized retouch edit to one panel")
    p_edit.add_argument("--dir", "-d", required=True, help="Project directory containing manifest.json")
    p_edit.add_argument("--target", "-t", required=True, help="Panel ID to edit (e.g. p1_3)")
    p_edit.add_argument("--instruction", "-m", required=True, help="Natural language retouch instruction")
    p_edit.add_argument("--denoise", type=float, default=0.45, help="Denoise strength for ComfyUI I2I/edit")

    p_hist = sub.add_parser("history", parents=[shared_parent], help="List archived render versions (all panels if --target omitted)")
    p_hist.add_argument("--dir", "-d", required=True, help="Project directory")
    p_hist.add_argument("--target", "-t", default=None, help="Optional Panel/Page ID (omit to summarize all targets)")

    p_rb = sub.add_parser("rollback", parents=[shared_parent], help="Restore an earlier archived render version and re-compose")
    p_rb.add_argument("--dir", "-d", required=True)
    p_rb.add_argument("--target", "-t", required=True)
    p_rb.add_argument("--version", "-v", type=int, required=True)

    # 4) screentone utility
    p_tone = sub.add_parser("screentone", parents=[shared_parent], help="Convert any color/gray image to s10/s11 (4,2) manga halftone screentone")
    p_tone.add_argument("src", help="Input image path")
    p_tone.add_argument("dst", help="Output image path")
    p_tone.add_argument("--preset", choices=["light", "medium", "dark", "rough"], default="medium")

    # 5) inspection utilities
    sub.add_parser("doctor", parents=[shared_parent], help="Check connectivity & auth for Nano Banana, ComfyUI, and LLM backends")
    sub.add_parser("styles", parents=[shared_parent], help=f"List all {len(STYLE_PRESETS)} built-in manga style presets")
    sub.add_parser("templates", parents=[shared_parent], help=f"List all {len(PAGE_TEMPLATES)} built-in professional polygon page layout templates")

    return parser


def _dispatch(args: argparse.Namespace) -> int:
    as_json = bool(getattr(args, "json", False))
    cfg = MangaFlowConfig.load(getattr(args, "config", None))
    if getattr(args, "provider", None):
        cfg.active_image_provider = args.provider

    if args.cmd == "styles":
        presets = list_style_presets()
        if as_json:
            print(json.dumps(presets, ensure_ascii=False, indent=2))
        else:
            rows = [
                [p["id"], p["color_mode"], p["reading_direction"].upper(), p["text_orientation"], p["name"]]
                for p in presets
            ]
            print(f"MangaFlow Built-in Style Presets ({len(presets)}):\n")
            print(_format_table(["ID", "Color Mode", "Dir", "Text", "Name"], rows))
        return 0

    if args.cmd == "templates":
        tpls = list_templates_summary()
        if as_json:
            print(json.dumps(tpls, ensure_ascii=False, indent=2))
        else:
            rows = [
                [t["id"], str(t["panel_count"]), ",".join(t["moods"]), t["name"]]
                for t in tpls
            ]
            print(f"MangaFlow Polygon Page Templates ({len(tpls)}):\n")
            print(_format_table(["ID", "Panels", "Moods", "Name"], rows, ["left", "right", "left", "left"]))
        return 0

    if args.cmd == "screentone":
        out = convert_file_to_screentone(args.src, args.dst, preset=args.preset)
        if as_json:
            print(json.dumps({"output": out, "preset": args.preset}, ensure_ascii=False, indent=2))
        else:
            print(f"Saved screentone image -> {out}")
        return 0

    if args.cmd == "doctor":
        rep = asyncio.run(run_doctor(cfg))
        all_ok = all(bool(info.get("ok")) for info in rep.values() if isinstance(info, dict))
        if as_json:
            print(json.dumps(rep, ensure_ascii=False, indent=2))
        else:
            rows = []
            tips: list[str] = []
            for role, info in rep.items():
                ok = bool(info.get("ok"))
                prov = info.get("provider", "-")
                model = info.get("model") or info.get("text_model") or info.get("protocol") or "-"
                detail = info.get("error") or info.get("detail") or info.get("auth_mode") or ("ready" if ok else "failed")
                rows.append([role, "PASS" if ok else "FAIL", prov, model, str(detail)[:72]])
                if not ok:
                    tips.append(f"  - [{role}] {_doctor_remediation_hint(role, info)}")
            print("MangaFlow Backend Diagnostics:\n")
            print(_format_table(["Role", "Status", "Provider", "Model/Proto", "Detail"], rows))
            if tips:
                print("\nRemediation Suggestions:")
                print("\n".join(tips))
        return 0 if all_ok else 1

    if args.cmd == "status":
        runner = MangaPipelineRunner(cfg, args.dir, create_dirs=False)
        info = _build_status_payload(runner)
        if as_json:
            print(json.dumps(info, ensure_ascii=False, indent=2))
        else:
            st_summary = ", ".join(f"{k}={v}" for k, v in sorted(info["panel_statuses"].items())) or "none"
            qa_str = (
                f"panel_avg={info['avg_panel_qa_score']}" if info["avg_panel_qa_score"] is not None
                else (f"page_avg={info['avg_page_qa_score']}" if info["avg_page_qa_score"] is not None else "not run")
            )
            low_qas = info.get("low_qa_panels") or []
            needs_rev = info.get("needs_review_panels") or []
            if low_qas:
                low_desc = ", ".join(f"{x['panel_id']}={x['qa_score']:.2f}" for x in low_qas)
                qa_str += f" [LOW <7.5: {low_desc}]"
            if needs_rev and info["validation_ok"]:
                health_str = f"NEEDS_REVIEW ({len(needs_rev)} panel(s) below QA gate, warnings={info['validation_warnings']})"
            elif info["validation_ok"]:
                health_str = f"PASS (warnings={info['validation_warnings']})"
            else:
                health_str = f"FAIL (errors={info['validation_errors']}, warnings={info['validation_warnings']})"
            proj_display = (
                info["title"]
                if info["project_id"] == info["title"]
                else f"{info['project_id']} — {info['title']}"
            )
            rows = [
                ["Project", proj_display],
                ["Mode / Style", f"{info['mode']} | {info['style']} ({info['color_mode']}, {info['reading_direction'].upper()}/{info['text_orientation']})"],
                ["Pages", f"{info['pages']} total ({info['composed_pages']} composed PNG)"],
                ["Panels", f"{info['panels']} total ({st_summary})"],
                ["History", f"{info['history_targets']} target(s), {info['history_total_versions']} version(s) ({info['history_multi_version_targets']} multi-take)"],
                ["QA", f"{info['qa_reports']} report(s), {qa_str}"],
                ["PDF Artifact", f"{_fmt_mb(info['pdf'])} ({info['pdf'] or '-'})"],
                ["Desu Project", f"{_fmt_mb(info['desu_zip'])} ({info['desu_zip'] or '-'})"],
                ["Pre-flight Health", health_str],
            ]
            print("MangaFlow Project Status:\n")
            print(_format_table(["Metric", "Value"], rows))
            if needs_rev:
                print("\nNEEDS_REVIEW Panels:")
                for item in needs_rev:
                    sc_txt = f"{item['qa_score']:.2f}" if item["qa_score"] is not None else "n/a"
                    fb_txt = f" — {item['feedback']}" if item.get("feedback") else ""
                    print(f"  - {item['panel_id']} (status={item['status']}, qa={sc_txt}){fb_txt}")
                print("  Tip: run `mangaflow edit --dir <dir> -t <panel_id> -m \"...\"` or `mangaflow reletter --dir <dir>`.")
        return 0

    if args.cmd == "validate":
        runner = MangaPipelineRunner(cfg, args.dir, create_dirs=False)
        manifest = runner.load_manifest()
        rep = runner.validate(manifest)
        if as_json:
            print(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2))
        else:
            status_lbl = "PASS" if rep.ok else "FAIL"
            print(f"MangaFlow Pre-Flight Validation: {status_lbl} (errors={len(rep.errors)}, warnings={len(rep.warnings)})\n")
            if rep.errors or rep.warnings:
                rows = [
                    [iss.severity.upper(), iss.scope, iss.code, iss.message]
                    for iss in (*rep.errors, *rep.warnings)
                ]
                print(_format_table(["Severity", "Scope", "Code", "Message"], rows))
            else:
                print("All geometry, reading-order, aspect-ratio, monochrome, and lettering checks passed cleanly.")
        return 0 if rep.ok else 2

    if args.cmd == "compose":
        runner = MangaPipelineRunner(cfg, args.dir, create_dirs=False)
        manifest = runner.load_manifest()
        pages, pdf, desu = runner.compose_and_export(manifest)
        hint = _desu_launch_hint(cfg, desu)
        if as_json:
            print(
                json.dumps(
                    {"pages": pages, "pdf": pdf, "desu_project_zip": desu, "desu_launch": hint},
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            print(f"Composed {len(pages)} page(s) -> {runner.pages_dir}")
            if pdf:
                print(f"PDF Bundle    -> {pdf} ({_fmt_mb(pdf)})")
            if desu:
                print(f"Desu Project  -> {desu} ({_fmt_mb(desu)})")
            if hint:
                print("\nOpen in manga-editor-desu:")
                print(f"  1) Start server : {hint['command']}")
                print(f"  2) Open browser : {hint['url']}")
        return 0

    if args.cmd == "reletter":
        is_offline = bool(getattr(args, "offline", False))

        async def _reletter():
            runner = MangaPipelineRunner(cfg, args.dir, create_dirs=False)
            manifest = runner.load_manifest()
            count = await runner.optimize_lettering(manifest, offline=is_offline)
            pages, pdf, desu = runner.compose_and_export(manifest)
            return count, pages, pdf, desu

        count, pages, pdf, desu = asyncio.run(_reletter())
        hint = _desu_launch_hint(cfg, desu)
        if as_json:
            print(
                json.dumps(
                    {
                        "offline": is_offline,
                        "updated_panels": count,
                        "pages": pages,
                        "pdf": pdf,
                        "desu_project_zip": desu,
                        "desu_launch": hint,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            mode_lbl = "offline (zero-LLM)" if is_offline else "vision-guided"
            print(f"Refined lettering ({mode_lbl}) on {count} panel(s), recomposed {len(pages)} page(s).")
            if pdf:
                print(f"PDF Bundle   -> {pdf} ({_fmt_mb(pdf)})")
            if desu:
                print(f"Desu Project -> {desu} ({_fmt_mb(desu)})")
            if hint:
                print(f"Desu URL     -> {hint['url']}")
        return 0

    if args.cmd == "edit":
        runner = MangaPipelineRunner(cfg, args.dir, create_dirs=False)
        manifest = runner.load_manifest()
        snap = asyncio.run(runner.edit_target(manifest, args.target, args.instruction, denoise=args.denoise))
        if as_json:
            print(json.dumps(snap, ensure_ascii=False, indent=2))
        else:
            print(f"Edited {args.target} -> v{snap['version']:03d} ({snap['archived_path']})")
        return 0

    if args.cmd == "history":
        runner = MangaPipelineRunner(cfg, args.dir, create_dirs=False)
        if not Path(args.dir).is_dir():
            raise FileNotFoundError(f"Project directory not found: {args.dir}")

        if args.target:
            vers = runner.history.list_versions(args.target)
            if not vers:
                known = False
                if runner.manifest_path.is_file():
                    m = runner.load_manifest()
                    known_ids = {p.id for p in m.all_panels()} | {f"page_{pg.page:02d}" for pg in m.pages}
                    known = args.target in known_ids
                if not known:
                    raise ValueError(f"Target '{args.target}' not found in project history or manifest.")
            if as_json:
                print(json.dumps(vers, ensure_ascii=False, indent=2))
            else:
                if not vers:
                    print(f"No archived render versions yet for target '{args.target}'.")
                else:
                    rows = [
                        [
                            f"v{int(v['version']):03d}",
                            v.get("action", ""),
                            v.get("provider", ""),
                            str(v.get("seed", "")),
                            v.get("timestamp", ""),
                            (v.get("edit_instruction") or "")[:44],
                        ]
                        for v in vers
                    ]
                    print(f"Render History for '{args.target}' ({len(vers)} version(s)):\n")
                    print(_format_table(["Ver", "Action", "Provider", "Seed", "Timestamp", "Edit Instruction"], rows))
            return 0

        # No --target -> summarize ALL targets with archived render versions
        summary = runner.history.summarize_all()
        if as_json:
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        else:
            if not summary:
                print(f"No archived render history found in {args.dir}.")
            else:
                rows = [
                    [
                        r["target"],
                        str(r["versions"]),
                        f"v{int(r['latest_version']):03d}",
                        r["latest_action"],
                        r["provider"],
                        r["timestamp"],
                        (r["edit_instruction"] or "")[:36],
                    ]
                    for r in summary
                ]
                print(f"Project Render History Summary ({len(summary)} target(s)):\n")
                print(
                    _format_table(
                        ["Target", "Count", "Latest", "Action", "Provider", "Timestamp", "Last Edit"],
                        rows,
                        ["left", "right", "left", "left", "left", "left", "left"],
                    )
                )
        return 0

    if args.cmd == "rollback":
        runner = MangaPipelineRunner(cfg, args.dir, create_dirs=False)
        manifest = runner.load_manifest()
        panel = manifest.get_panel(args.target)
        if not panel or not panel.image_path:
            raise ValueError(f"Panel '{args.target}' not found or has no active output.")
        restored = runner.history.restore(args.target, args.version, panel.image_path)
        runner.compose_and_export(manifest)
        if as_json:
            print(json.dumps({"restored": restored}, ensure_ascii=False, indent=2))
        else:
            print(f"Restored {args.target} to v{args.version:03d} and recomposed pages.")
        return 0

    if args.cmd == "train-loras":
        async def _train_loras():
            runner = MangaPipelineRunner(cfg, args.dir, create_dirs=False)
            manifest = runner.load_manifest()
            runner.ensure_dirs()
            return await runner.train_character_loras(
                manifest,
                force=bool(getattr(args, "force", False)),
                min_panels=getattr(args, "min_panels", None),
            )

        res = asyncio.run(_train_loras())
        if as_json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(f"Anima Character Micro-LoRA training finished: {len(res['trained'])} ready, {len(res['skipped'])} skipped, {len(res['errors'])} error(s).")
            for item in res["trained"]:
                tag = "CACHED" if item.get("cached") else f"{item.get('train_seconds', '?')}s"
                print(f"  - {item['name']} ({item['character_id']}): {item['lora_name']} [trigger={item['lora_trigger']}, {tag}]")
            for err in res["errors"]:
                print(f"  - ERROR {err['character_id']}: {err['error']}", file=sys.stderr)
        return 0 if not res["errors"] else 1

    if args.cmd == "resume":
        if getattr(args, "train_loras", False):
            cfg.comfyui.auto_train_character_loras = True
        if getattr(args, "no_train_loras", False):
            cfg.comfyui.auto_train_character_loras = False

        only_pages_set: set[int] | None = None
        raw_pages_arg = getattr(args, "pages", None)
        if raw_pages_arg:
            only_pages_set = set()
            for tok in str(raw_pages_arg).replace("，", ",").split(","):
                t = tok.strip()
                if not t:
                    continue
                if "-" in t:
                    a_s, b_s = t.split("-", 1)
                    a_i, b_i = int(a_s.strip()), int(b_s.strip())
                    only_pages_set.update(range(min(a_i, b_i), max(a_i, b_i) + 1))
                else:
                    only_pages_set.add(int(t))

        async def _resume():
            runner = MangaPipelineRunner(cfg, args.dir, create_dirs=False)
            manifest = runner.load_manifest()
            runner.ensure_dirs()
            if getattr(args, "recompile", False):
                from .director.novel_adapter import NovelToMangaDirector
                NovelToMangaDirector.recompile_all_prompts(manifest)
                runner.save_manifest(manifest)
            await runner._image_provider.prepare_batch()
            try:
                if not getattr(args, "skip_refs", False):
                    await runner.generate_reference_sheets(manifest, force=bool(getattr(args, "force", False)))
                elif cfg.comfyui.auto_train_character_loras and cfg.active_image_provider == "comfyui" and cfg.comfyui.architecture == "anima":
                    await runner.train_character_loras(manifest, force=bool(getattr(args, "force", False)))
                await runner.generate_panels(manifest, only_pages=only_pages_set, force=bool(getattr(args, "force", False)))
            finally:
                await runner._image_provider.finish_batch()
            runner.compose_and_export(manifest)
            if not args.no_qa:
                await runner.run_qa_and_repair(manifest)
            return manifest

        m = asyncio.run(_resume())
        hint = _desu_launch_hint(cfg, m.desu_project_zip)
        if as_json:
            print(json.dumps({"project_id": m.project_id, "pdf": m.output_pdf, "desu_zip": m.desu_project_zip, "desu_launch": hint}, ensure_ascii=False, indent=2))
        else:
            print(f"Resumed '{m.project_id}' -> PDF: {m.output_pdf} | Desu: {m.desu_project_zip}")
            if hint:
                print(f"Desu URL -> {hint['url']}")
        return 0

    if args.cmd == "chapters":
        in_path = Path(args.input)
        full_text = load_novel_text(in_path)
        chaps = split_chapters(full_text, filename_stem=in_path.stem)
        has_num_anomaly = detect_chapter_numbering_anomaly(chaps)
        eff_limit = args.limit if args.limit is not None else (0 if as_json else 30)
        shown = chaps[:eff_limit] if eff_limit > 0 else chaps
        if as_json:
            print(
                json.dumps(
                    {
                        "file": str(in_path),
                        "total_chapters": len(chaps),
                        "total_chars": len(full_text),
                        "numbering_anomaly": has_num_anomaly,
                        "chapters": [c.to_dict() for c in shown],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            print(f"Detected {len(chaps)} chapter(s) in '{in_path.name}' ({len(full_text):,} cleaned chars):\n")
            rows = [[str(c.index), c.title, f"{c.char_count:,}"] for c in shown]
            print(_format_table(["#", "Chapter Title", "Chars"], rows, ["right", "left", "right"]))
            if eff_limit > 0 and len(chaps) > eff_limit:
                rem = len(chaps) - eff_limit
                print(f"\n... 还有 {rem} 章未显示，传 --limit 0 查看全部。")
            if has_num_anomaly:
                print("\n[Note: 检测到源文本章号存在跳变或乱序，已按原文件顺序保留]")
        return 0

    if args.cmd == "comic-pages":
        comic_inputs = [*(args.input or []), *(args.paths or [])]
        if not comic_inputs:
            raise ValueError("Please provide at least one comic path via positional argument or --input/-i.")
        res = inspect_comic(comic_inputs, pdf_dpi=args.pdf_dpi)
        eff_limit = args.limit if args.limit is not None else (0 if as_json else 30)
        shown = res.pages[:eff_limit] if eff_limit > 0 else res.pages
        if as_json:
            payload = res.to_dict()
            if eff_limit > 0:
                payload["pages"] = [p.to_dict() for p in shown]
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            src_name = Path(res.source_path).name if len(comic_inputs) == 1 else res.source_path
            print(
                f"Inspected '{src_name}' ({res.format.upper()}): "
                f"{res.total_pages} page(s), {res.spread_count} double-page spread(s):\n"
            )
            rows = [
                [
                    str(p.index),
                    p.label,
                    f"{p.width}x{p.height}",
                    "SPREAD" if p.is_spread else "-",
                    p.source_ref if len(p.source_ref) <= 44 else "..." + p.source_ref[-41:],
                ]
                for p in shown
            ]
            print(_format_table(["#", "Label", "Size", "Spread", "Source Ref"], rows, ["right", "left", "right", "left", "left"]))
            if eff_limit > 0 and len(res.pages) > eff_limit:
                rem = len(res.pages) - eff_limit
                print(f"\n... 还有 {rem} 页未显示，传 --limit 0 查看全部。")
        return 0

    if args.cmd == "compile":
        runner = MangaPipelineRunner(cfg, args.dir, create_dirs=False)
        manifest = runner.load_manifest()
        rep = runner.compile_project(manifest, export_queue=bool(args.export_queue))
        vdict = rep["validation"]
        if as_json:
            print(json.dumps(rep, ensure_ascii=False, indent=2))
        else:
            status_lbl = "PASS" if vdict["ok"] else "FAIL"
            print(
                f"Compiled '{rep['project_id']}' ({rep['panels']} panel(s)) -> "
                f"Validation: {status_lbl} (errors={vdict['error_count']}, warnings={vdict['warning_count']})"
            )
            if rep.get("queue_path"):
                qs = rep["queue_summary"]
                print(
                    f"Exported render queue -> {rep['queue_path']} "
                    f"(total={qs['total']}, done={qs['done']}, pending={qs['pending']})"
                )
        return 0 if vdict["ok"] else 1

    if args.cmd == "export-queue":
        runner = MangaPipelineRunner(cfg, args.dir, create_dirs=False)
        manifest = runner.load_manifest()
        only_ids = (
            {tok.strip() for tok in str(args.only).split(",") if tok.strip()}
            if getattr(args, "only", None)
            else None
        )
        queue = runner.export_render_queue(manifest, stage=args.stage, only_ids=only_ids)
        if as_json:
            print(json.dumps(queue, ensure_ascii=False, indent=2))
        else:
            s = queue["summary"]
            print(
                f"Exported render queue -> {runner.queue_path} "
                f"(stage={queue['stage']}, total={s['total']}, done={s['done']}, pending={s['pending']})\n"
            )
            rows = [
                [
                    str(j["wave"]),
                    j["kind"],
                    j["target_id"],
                    j["status"].upper(),
                    j["aspect_ratio"],
                    str(len(j["references"])),
                    ",".join(j["depends_on"]) or "-",
                ]
                for j in queue["jobs"]
            ]
            if rows:
                print(_format_table(["Wave", "Kind", "Target", "Status", "AR", "Refs", "Depends On"], rows, ["right", "left", "left", "left", "left", "right", "left"]))
        return 0

    if args.cmd == "sync-renders":
        runner = MangaPipelineRunner(cfg, args.dir, create_dirs=False)
        manifest = runner.load_manifest()
        rep = runner.sync_renders(manifest, compose=bool(args.compose))
        hint = _desu_launch_hint(cfg, rep.get("desu_project_zip")) if args.compose else {}
        if hint:
            rep["desu_launch"] = hint
        if as_json:
            print(json.dumps(rep, ensure_ascii=False, indent=2))
        else:
            qs = rep["queue_summary"]
            print(f"Synced renders for '{rep['project_id']}':")
            print(f"  Refs synced   : {len(rep['synced_refs'])} ({', '.join(rep['synced_refs']) or 'none'})")
            print(f"  Panels synced : {len(rep['synced_panels'])} ({', '.join(rep['synced_panels']) or 'none'})")
            print(f"  Queue status  : done={qs['done']}/{qs['total']}, pending={qs['pending']} -> {rep['queue_path']}")
            if rep.get("pdf"):
                print(f"  PDF Bundle    : {rep['pdf']} ({_fmt_mb(rep['pdf'])})")
            if rep.get("desu_project_zip"):
                print(f"  Desu Project  : {rep['desu_project_zip']} ({_fmt_mb(rep['desu_project_zip'])})")
            if hint:
                print(f"  Desu URL      : {hint['url']}")
        return 0

    if args.cmd == "novel2manga":
        in_path = Path(args.input)
        if not in_path.is_file():
            raise FileNotFoundError(f"Input story file not found: {in_path}")
        story, sel_info = select_novel_excerpt(
            in_path,
            chapter=args.chapter,
            chapter_range=args.chapter_range,
            max_chars=args.max_chars,
        )
        logging.getLogger("mangaflow").info(
            f"[NovelLoader] {in_path.name}: {sel_info['total_chapters']} chapter(s) detected -> "
            f"using {sel_info['selection']} ({sel_info['used_chars']} chars)"
        )
        if sel_info["truncated"]:
            print(
                f"[MangaFlow Notice] Source excerpt ({sel_info['original_chars']} chars) exceeded --max-chars={args.max_chars}; "
                f"cleanly truncated to {sel_info['used_chars']} chars at chapter/paragraph boundary. "
                f"Use --chapter N or --chapter-range A-B to target specific chapters.",
                file=sys.stderr,
            )
        body_pages = max(1, args.pages - (1 if args.cover else 0))
        chars_per_body = int(sel_info["used_chars"]) / body_pages
        if chars_per_body > 1800:
            suggested = min(12, max(args.pages + 2, int(round(int(sel_info["used_chars"]) / 1400)) + (1 if args.cover else 0)))
            print(
                f"[MangaFlow Tip] Selected excerpt averages ~{int(chars_per_body)} chars/body page "
                f"({sel_info['used_chars']} chars across {body_pages} body page(s)); "
                f"for fuller pacing consider --pages {suggested}.",
                file=sys.stderr,
            )
        style = _style_from_args(args)
        runner = MangaPipelineRunner(cfg, args.out)
        m = asyncio.run(
            runner.run_novel2manga(
                story,
                style=style,
                target_pages=args.pages,
                include_cover=args.cover,
                cover_full_color=args.cover_full_color,
                title=args.title,
                language=args.lang,
                page_mode=args.page_mode,
                run_qa=not args.no_qa,
                plan_only=bool(args.plan_only),
                reuse_bible_from=getattr(args, "reuse_bible", None),
            )
        )
        if args.plan_only:
            payload = {"project_id": m.project_id, "plan_only": True, "manifest": str(runner.manifest_path), "render_queue": str(runner.queue_path)}
            if as_json:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                print(f"Planned '{m.project_id}' -> manifest: {runner.manifest_path} | queue: {runner.queue_path}")
            return 0
        hint = _desu_launch_hint(cfg, m.desu_project_zip)
        if as_json:
            print(json.dumps({"project_id": m.project_id, "pdf": m.output_pdf, "desu_zip": m.desu_project_zip, "desu_launch": hint}, ensure_ascii=False, indent=2))
        else:
            print(f"Finished '{m.project_id}' -> PDF: {m.output_pdf} | Desu: {m.desu_project_zip}")
            if hint:
                print(f"Desu URL -> {hint['url']}")
        return 0

    if args.cmd == "manga2manga":
        style = _style_from_args(args)
        user_glossary: dict[str, str] = {}
        raw_gl = str(getattr(args, "glossary", "") or "").replace("，", ",").strip()
        if raw_gl:
            for pair in raw_gl.split(","):
                item = pair.strip()
                if not item:
                    continue
                if "=" in item:
                    k, v = item.split("=", 1)
                elif ":" in item:
                    k, v = item.split(":", 1)
                elif "：" in item:
                    k, v = item.split("：", 1)
                else:
                    continue
                if k.strip() and v.strip():
                    user_glossary[k.strip()] = v.strip()
        runner = MangaPipelineRunner(cfg, args.out)
        m = asyncio.run(
            runner.run_manga2manga(
                args.input,
                target_style=style,
                title=args.title,
                source_reading_direction=ReadingDirection(args.source_dir),
                target_language=args.lang,
                denoise=args.denoise,
                redraw_mode=RedrawMode(args.redraw_mode),
                source_domain=SourceDomain(args.source_domain),
                pose_fidelity=args.pose_fidelity,
                genre_shift_note=args.genre_shift,
                repack_stills_per_page=args.repack_stills,
                page_range=args.page_range,
                max_pages=args.max_pages,
                split_spreads=bool(args.split_spreads),
                pdf_dpi=args.pdf_dpi,
                segment_mode=args.segment_mode,
                layout_mode=RedrawLayoutMode(args.layout_mode),
                panels_per_page=args.panels_per_page,
                translate=not bool(args.no_translate),
                glossary=user_glossary or None,
                run_qa=not args.no_qa,
                plan_only=bool(args.plan_only),
                reuse_bible_from=getattr(args, "reuse_bible", None),
            )
        )
        if args.plan_only:
            payload = {"project_id": m.project_id, "plan_only": True, "manifest": str(runner.manifest_path), "render_queue": str(runner.queue_path)}
            if as_json:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                print(f"Planned redraw '{m.project_id}' -> manifest: {runner.manifest_path} | queue: {runner.queue_path}")
            return 0
        hint = _desu_launch_hint(cfg, m.desu_project_zip)
        if as_json:
            print(json.dumps({"project_id": m.project_id, "pdf": m.output_pdf, "desu_zip": m.desu_project_zip, "desu_launch": hint}, ensure_ascii=False, indent=2))
        else:
            print(f"Finished redraw '{m.project_id}' -> PDF: {m.output_pdf} | Desu: {m.desu_project_zip}")
            if hint:
                print(f"Desu URL -> {hint['url']}")
        return 0

    return 1


def _silence_broken_stdout() -> None:
    """Safely redirect stdout to devnull when downstream pipe closes (prevents Windows PowerShell errno 22/32 exit -1)."""
    if sys.stdout is sys.__stdout__:
        try:
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, sys.stdout.fileno())
            os.close(devnull)
        except Exception:
            try:
                sys.stdout = open(os.devnull, "w", encoding="utf-8")
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        rc = _dispatch(args)
        try:
            sys.stdout.flush()
        except OSError as flush_exc:
            if isinstance(flush_exc, BrokenPipeError) or getattr(flush_exc, "errno", None) in (errno.EPIPE, errno.EINVAL, 22, 32):
                _silence_broken_stdout()
                return 0
            raise
        return rc
    except BrokenPipeError:
        _silence_broken_stdout()
        return 0
    except OSError as exc:
        if getattr(exc, "errno", None) in (errno.EPIPE, errno.EINVAL, 22, 32):
            _silence_broken_stdout()
            return 0
        print(f"[MangaFlow Error] {exc}", file=sys.stderr)
        return 1
    except (FileNotFoundError, ValueError, RuntimeError, KeyError, json.JSONDecodeError) as exc:
        print(f"[MangaFlow Error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BrokenPipeError:
        _silence_broken_stdout()
        raise SystemExit(0)
    except OSError as _exc:
        if getattr(_exc, "errno", None) in (errno.EPIPE, errno.EINVAL, 22, 32):
            _silence_broken_stdout()
            raise SystemExit(0)
        raise
