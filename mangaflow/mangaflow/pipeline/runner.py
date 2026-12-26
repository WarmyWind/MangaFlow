"""Resumable Full-Automation Pipeline Runner for Novel-to-Manga & Manga-to-Manga workflows.

Orchestrates every stage cleanly with disk persistence (`manifest.json`):
1. Story/Redraw Direction (`NovelToMangaDirector` or `MangaRedrawDirector`)
2. Visual Bible Reference Sheet Generation (Character Sheets + Location Sheets)
3. Batch Panel Image Generation (Nano Banana multi-ref / ComfyUI Anima+LoRA+ControlNet / OpenAI-compat,
   with automatic fallback provider, deterministic seed diversity, and ComfyUI 24G VRAM handoff)
4. Optional `s10/s11` Screentone Post-Processing (for `color_to_screentone` mode)
5. Professional Polygon Page Compositing + Vertical/Horizontal CJK Lettering + Multi-page PDF
6. Native `manga-editor-desu` `.zip` Tool-Backbone Project Export
7. Optional Automated VLM Editorial QA + Targeted Repair Loop
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import shutil
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from ..core.comic_loader import extract_comic_pages
from ..core.config import MangaFlowConfig
from ..core.history import RenderHistoryStore
from ..core.models import (
    ColorMode,
    PanelRole,
    PanelSpec,
    ProjectManifest,
    ReadingDirection,
    RedrawLayoutMode,
    RedrawMode,
    SourceDomain,
    StyleSpec,
)
from ..core.validator import ValidationReport, validate_manifest
from ..director.manga_redraw import MangaRedrawDirector
from ..director.novel_adapter import NovelToMangaDirector, sanitize_slug
from ..director.prompt_compiler import (
    _dedupe_tags,
    _is_costume_or_world_override,
    build_source_ref_note,
    character_descriptor_for_role,
    compile_character_sheet_prompt,
    compile_location_sheet_prompt,
    compile_moss_panel_prompt,
    compile_moss_whole_page_json_layout,
    compile_panel_lora_hooks,
    compile_panel_regions,
    sanitize_for_visual_safety,
)
from ..postprocess.compositor import compose_all_pages, compose_page, render_layout_blueprint
from ..postprocess.desu_bridge import export_desu_project
from ..postprocess.ink_normalize import normalize_monochrome_image
from ..postprocess.lettering_placer import optimize_manifest_lettering, optimize_manifest_lettering_offline
from ..postprocess.screentone import convert_file_to_screentone
from ..providers.base import ImageGenRequest, ImageProvider, ReferenceAttachment
from ..providers.comfyui import ComfyUIProvider
from ..providers.nano_banana import build_reference_preamble
from ..providers.registry import create_image_provider, create_llm_provider
from ..qa.reviewer import EditorialQAReviewer, apply_qa_report_to_page, panel_has_text_leak

logger = logging.getLogger("mangaflow")


class MangaPipelineRunner:
    """Stateful, resumable orchestrator unifying Novel-to-Manga, Manga-to-Manga, QA, and Desu export."""

    def __init__(
        self,
        config: MangaFlowConfig,
        work_dir: str | Path,
        *,
        image_provider: ImageProvider | None = None,
        progress_callback: Callable[[str], None] | None = None,
        create_dirs: bool = True,
    ) -> None:
        self.cfg = config
        self.work_dir = Path(work_dir)
        self.manifest_path = self.work_dir / "manifest.json"
        self.queue_path = self.work_dir / "render_queue.json"
        self.refs_dir = self.work_dir / "references"
        self.cache_dir = self.work_dir / ".cache" / "head_crops"
        self.fg_masks_dir = self.work_dir / ".cache" / "fg_masks"
        self.panels_dir = self.work_dir / "panels"
        self.toned_dir = self.work_dir / "panels_toned"
        self.pages_dir = self.work_dir / "pages"
        self.export_dir = self.work_dir / "export"
        self.blueprints_dir = self.work_dir / "blueprints"
        if create_dirs:
            self.ensure_dirs()
        self.history = RenderHistoryStore(self.work_dir)

        self._image_provider = image_provider or create_image_provider(config)
        self._fallback_provider = (
            create_image_provider(config, override_name=config.fallback_image_provider)
            if config.fallback_image_provider != "none"
            else None
        )
        self._progress = progress_callback or (lambda msg: logger.info(msg))

    def ensure_dirs(self) -> None:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        for d in (self.refs_dir, self.panels_dir, self.pages_dir, self.export_dir, self.blueprints_dir):
            d.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _normalize_ref_if_monochrome(path: str | Path, style: StyleSpec) -> str:
        """Eliminate any accidental sepia/yellowed color cast on monochrome reference sheets."""
        p = Path(path)
        if style.color_mode == ColorMode.MONOCHROME and p.is_file():
            with Image.open(p) as im:
                cal = normalize_monochrome_image(im)
            cal.save(p, format="PNG")
        return str(p)

    @staticmethod
    def _extract_head_portrait_crop(base_sheet_path: str | Path, dest_path: Path) -> str:
        """Crop ONLY the center 3/4 head/face portrait band from a 3-view model sheet.

        Prevents weapons, armor, or opposite-world outfits in the full-body base sheet from
        contaminating cross-world / costume-change `state_variant` reference sheets!
        """
        with Image.open(base_sheet_path) as im:
            w, h = im.size
            # Center 3/4 upper-body column head region (x: 33%..67%, y: 2%..44%)
            x0, y0 = int(round(w * 0.33)), int(round(h * 0.02))
            x1, y1 = int(round(w * 0.67)), int(round(h * 0.44))
            crop = im.crop((x0, y0, max(x0 + 16, x1), max(y0 + 16, y1))).convert("RGB")
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        crop.save(dest_path, format="PNG")
        return str(dest_path)

    def _head_crop_path(self, char_id: str) -> Path:
        """Resolve head-portrait crop path under `.cache/head_crops/` while seamlessly supporting legacy `references/.head_crop_*`."""
        legacy = self.refs_dir / f".head_crop_{char_id}.png"
        if legacy.is_file():
            return legacy
        return self.cache_dir / f".head_crop_{char_id}.png"

    def _adopt_inherited_reference_files(self, manifest: ProjectManifest) -> int:
        """Copy inherited reference sheets from a previous chapter into this project's `references/` dir for full self-containment."""
        self.ensure_dirs()
        copied = 0
        refs_resolved = self.refs_dir.resolve()

        def _copy_if_needed(src_str: str | None, dest: Path) -> str | None:
            nonlocal copied
            if not src_str:
                return None
            src = Path(src_str)
            if not src.is_file():
                return None
            try:
                if src.resolve() == dest.resolve():
                    return str(dest)
                if src.resolve().parent == refs_resolved and dest.is_file():
                    return str(dest)
            except Exception:
                pass
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            copied += 1
            return str(dest)

        for ch in manifest.characters:
            ch.reference_sheet_id = ch.reference_sheet_id or f"ref-{ch.id}"
            adopted = _copy_if_needed(ch.reference_sheet_path, self.refs_dir / f"ref_{ch.id}.png")
            if adopted:
                ch.reference_sheet_path = adopted
            new_state_paths: dict[str, str] = {}
            for sv, spath in (ch.state_reference_paths or {}).items():
                sdest = self.refs_dir / f"ref_{ch.id}_{sanitize_slug(sv)}.png"
                adopted_sv = _copy_if_needed(spath, sdest)
                if adopted_sv:
                    new_state_paths[sv] = adopted_sv
            if new_state_paths:
                ch.state_reference_paths = new_state_paths

        for loc in manifest.locations:
            loc.reference_sheet_id = loc.reference_sheet_id or f"ref-{loc.id}"
            new_loc_paths: dict[str, str] = {}
            for view, lpath in (loc.reference_sheet_paths or {}).items():
                ldest = self.refs_dir / f"ref_{loc.id}_{sanitize_slug(view)}.png"
                adopted_loc = _copy_if_needed(lpath, ldest)
                if adopted_loc:
                    new_loc_paths[view] = adopted_loc
            if new_loc_paths:
                loc.reference_sheet_paths = new_loc_paths
        return copied

    def save_manifest(self, manifest: ProjectManifest) -> None:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(
            manifest.model_dump_json(indent=2),
            encoding="utf-8",
        )

    def load_manifest(self) -> ProjectManifest:
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"No manifest.json found in {self.work_dir}")
        return ProjectManifest.model_validate_json(self.manifest_path.read_text(encoding="utf-8"))

    async def _call_image_provider(self, req: ImageGenRequest) -> str:
        """Execute generation with intelligent safety-sanitization retry, 429 backoff, and optional fallback."""
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                res = await self._image_provider.generate(req)
                return res.output_path
            except Exception as exc:
                last_exc = exc
                err_low = str(exc).lower()
                self._progress(f"[retry {attempt+1}] {req.panel_id} via {self._image_provider.name} failed: {exc}")
                req.seed = (req.seed * 48271 + 17) % (2**31 - 1) if req.seed else 12345
                if any(k in err_low for k in ("prohibited_content", "responsible ai", "content_policy", "safety")):
                    req.prompt_natural = sanitize_for_visual_safety(req.prompt_natural, strict=True)
                    req.prompt_danbooru = sanitize_for_visual_safety(req.prompt_danbooru, strict=True)
                    self._progress(f"[safety-sanitize] Applied strict visual-safety rewrite for {req.panel_id}")
                    await asyncio.sleep(2.0)
                elif "429" in err_low or "resource_exhausted" in err_low:
                    await asyncio.sleep(15.0 * (attempt + 1))
                else:
                    await asyncio.sleep(2.5)

        if self._fallback_provider is not None:
            self._progress(f"[fallback] {req.panel_id} switching to {self._fallback_provider.name}")
            res = await self._fallback_provider.generate(req)
            return res.output_path
        raise RuntimeError(f"Image generation failed for {req.panel_id}: {last_exc}") from last_exc

    @staticmethod
    def _manifest_redraw_mode(manifest: ProjectManifest) -> RedrawMode | None:
        if manifest.mode != "manga2manga":
            return None
        raw = str((manifest.metadata or {}).get("redraw_mode") or "").strip().lower()
        if raw:
            try:
                return RedrawMode(raw)
            except ValueError:
                pass
        for p in manifest.all_panels():
            if p.redraw_source_path:
                return p.redraw_mode
        return RedrawMode.AUTO

    @staticmethod
    def _file_sha256_short(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()[:16]

    @staticmethod
    def _discover_rendered_file(directory: Path, stem: str) -> Path | None:
        """Locate rendered asset matching `<stem>.(png|jpg|jpeg|webp)` and normalize non-PNG to canonical `<stem>.png`."""
        png_path = directory / f"{stem}.png"
        alt_candidates = [directory / f"{stem}{ext}" for ext in (".jpg", ".jpeg", ".webp")]
        existing_alts = [p for p in alt_candidates if p.is_file()]

        if png_path.is_file():
            # If a newer alt format was dropped alongside an older PNG, convert the newer alt into canonical PNG
            newest_alt = max(existing_alts, key=lambda p: p.stat().st_mtime) if existing_alts else None
            if newest_alt is not None and newest_alt.stat().st_mtime > png_path.stat().st_mtime + 0.5:
                with Image.open(newest_alt) as im:
                    im.convert("RGB").save(png_path, format="PNG")
            return png_path

        if existing_alts:
            newest_alt = max(existing_alts, key=lambda p: p.stat().st_mtime)
            with Image.open(newest_alt) as im:
                im.convert("RGB").save(png_path, format="PNG")
            return png_path
        return None

    async def generate_reference_sheets(self, manifest: ProjectManifest, *, force: bool = False) -> None:
        """Generate multi-view Character Reference Sheets, state variant sheets & Location Sheets in parallel."""
        style = manifest.style
        redraw_mode = self._manifest_redraw_mode(manifest)
        redraw_crops: dict[str, str] = manifest.metadata.get("redraw_char_source_crops") or {}
        redraw_state_crops: dict[str, str] = manifest.metadata.get("redraw_char_state_source_crops") or {}
        redraw_loc_crops: dict[str, str] = manifest.metadata.get("redraw_loc_source_crops") or {}
        concurrency = (
            self.cfg.nano_banana.concurrency
            if self._image_provider.name == "nano_banana"
            else (self.cfg.comfyui.batch_concurrency if self._image_provider.name == "comfyui" else self.cfg.openai_image.concurrency)
        )
        sem = asyncio.Semaphore(max(1, concurrency))

        all_panels = manifest.all_panels()
        active_char_ids = {cid for p in all_panels for cid in p.character_ids} if all_panels else set()
        active_loc_ids = {p.location_id for p in all_panels if p.location_id} if all_panels else set()
        target_chars = [ch for ch in manifest.characters if (not active_char_ids or ch.id in active_char_ids)]
        target_locs = [loc for loc in manifest.locations if (not active_loc_ids or loc.id in active_loc_ids)]

        async def _gen_char_base(ch) -> None:
            dest = self.refs_dir / f"ref_{ch.id}.png"
            ch.reference_sheet_id = ch.reference_sheet_id or f"ref-{ch.id}"
            if dest.is_file() and not force:
                ch.reference_sheet_path = str(dest)
                return
            src_crop = redraw_crops.get(ch.id)
            nat, dan, neg = compile_character_sheet_prompt(
                ch, style, is_redraw=bool(src_crop), redraw_mode=redraw_mode
            )
            refs: list[ReferenceAttachment] = []
            if src_crop and Path(src_crop).is_file():
                refs.append(
                    ReferenceAttachment(
                        id=f"src_{ch.id}",
                        path=src_crop,
                        role="other",
                        name=f"original comic appearance of {ch.name}",
                        note="preserve character identity while converting cleanly into the target art style",
                    )
                )
            for s_idx, spath in enumerate(style.style_reference_paths[:3], start=1):
                if spath and Path(spath).is_file():
                    refs.append(
                        ReferenceAttachment(
                            id=f"style_ref_{s_idx}",
                            path=spath,
                            role="style",
                            name=f"Target Artist/Style Sample #{s_idx}",
                            note="render character reference sheet strictly in this target artist/style aesthetic",
                        )
                    )
            base_loras = list(style.loras)
            if ch.lora_name and not (force and self.cfg.comfyui.auto_train_character_loras):
                base_loras.append({"name": ch.lora_name, "strength": ch.lora_strength})
            req = ImageGenRequest(
                panel_id=f"ref_{ch.id}",
                prompt_natural=nat,
                prompt_danbooru=dan,
                negative_prompt=neg,
                width=1344,
                height=896,
                aspect_ratio="3:2",
                seed=abs(hash(ch.id)) % (2**31 - 1) + 101,
                references=refs,
                loras=base_loras,
                output_path=str(dest),
                metadata={"panel_role": "character_sheet", "color_mode": style.color_mode.value},
            )
            async with sem:
                self._progress(f"Generating character reference sheet: {ch.name} ({ch.id})")
                generated = await self._call_image_provider(req)
                ch.reference_sheet_path = self._normalize_ref_if_monochrome(generated, style)
                self.save_manifest(manifest)

        async def _gen_loc(loc) -> None:
            dest = self.refs_dir / f"ref_{loc.id}_wide.png"
            loc.reference_sheet_id = loc.reference_sheet_id or f"ref-{loc.id}"
            if dest.is_file() and not force:
                loc.reference_sheet_paths["wide"] = str(dest)
                return
            src_loc_crop = redraw_loc_crops.get(loc.id)
            nat, dan, neg = compile_location_sheet_prompt(
                loc, style, view="wide", is_redraw=bool(src_loc_crop), redraw_mode=redraw_mode
            )
            loc_refs: list[ReferenceAttachment] = []
            if src_loc_crop and Path(src_loc_crop).is_file():
                loc_refs.append(
                    ReferenceAttachment(
                        id=f"src_{loc.id}",
                        path=src_loc_crop,
                        role="other",
                        name=f"original environment crop of {loc.name}",
                        note="preserve key architecture/setting cues while re-rendering cleanly in target style with zero characters or text",
                    )
                )
            for s_idx, spath in enumerate(style.style_reference_paths[:3], start=1):
                if spath and Path(spath).is_file():
                    loc_refs.append(
                        ReferenceAttachment(
                            id=f"style_ref_{s_idx}",
                            path=spath,
                            role="style",
                            name=f"Target Artist/Style Sample #{s_idx}",
                            note="render location sheet strictly in this target artist/style aesthetic",
                        )
                    )
            req = ImageGenRequest(
                panel_id=f"ref_{loc.id}",
                prompt_natural=nat,
                prompt_danbooru=dan,
                negative_prompt=neg,
                width=1344,
                height=768,
                aspect_ratio="16:9",
                seed=abs(hash(loc.id)) % (2**31 - 1) + 202,
                references=loc_refs,
                loras=list(style.loras),
                output_path=str(dest),
                metadata={"panel_role": "scenery", "color_mode": style.color_mode.value},
            )
            async with sem:
                self._progress(f"Generating location reference sheet: {loc.name} ({loc.id})")
                generated = await self._call_image_provider(req)
                loc.reference_sheet_paths["wide"] = self._normalize_ref_if_monochrome(generated, style)
                self.save_manifest(manifest)

        # Wave 1: Active base character sheets + active location sheets in parallel
        await asyncio.gather(
            *(_gen_char_base(ch) for ch in target_chars),
            *(_gen_loc(loc) for loc in target_locs),
        )

        # Wave 1.5: Automatic In-Session Anima Character Micro-LoRA Training (recurring characters >= min_panels!)
        if (
            isinstance(self._image_provider, ComfyUIProvider)
            and self.cfg.comfyui.architecture == "anima"
            and self.cfg.comfyui.auto_train_character_loras
        ):
            await self.train_character_loras(manifest, force=force)

        # Wave 2: Base-conditioned state/age variant sheets for any state_variants actually used in panels!
        used_states: dict[str, set[str]] = {}
        for p in all_panels:
            for cid, sv in (p.character_states or {}).items():
                if sv:
                    used_states.setdefault(cid, set()).add(sv)

        async def _gen_char_state(ch, sv: str) -> None:
            sdest = self.refs_dir / f"ref_{ch.id}_{sanitize_slug(sv)}.png"
            if sdest.is_file() and not force:
                ch.state_reference_paths[sv] = str(sdest)
                return
            state_src_crop = redraw_state_crops.get(f"{ch.id}:{sv}")
            nat, dan, neg = compile_character_sheet_prompt(
                ch, style, is_redraw=bool(state_src_crop), state_variant=sv, redraw_mode=redraw_mode
            )
            srefs: list[ReferenceAttachment] = []
            if ch.reference_sheet_path and Path(ch.reference_sheet_path).is_file():
                sv_desc = ch.state_variants[sv]
                # ALWAYS physically crop HEAD/FACE portrait ONLY so swords/armor/base outfits NEVER contaminate state_variant sheets!
                head_crop_path = self._extract_head_portrait_crop(
                    ch.reference_sheet_path,
                    self._head_crop_path(ch.id),
                )
                srefs.append(
                    ReferenceAttachment(
                        id=f"head_{ch.id}",
                        path=head_crop_path,
                        role="character",
                        name=f"{ch.name} facial identity portrait (HEAD ONLY)",
                        note=(
                            f"Use Image 1 STRICTLY for facial bone structure, eye shape, and hair identity ONLY; "
                            f"do NOT inherit any weapons, armor, or clothing from any other form — draw this exact state/outfit: {sv_desc}"
                        ),
                    )
                )
            if state_src_crop and Path(state_src_crop).is_file():
                srefs.append(
                    ReferenceAttachment(
                        id=f"src_{ch.id}_{sanitize_slug(sv)}",
                        path=state_src_crop,
                        role="other",
                        name=f"original source appearance of {ch.name} ({sv})",
                        note="preserve this alternate state/costume design while converting cleanly into target art style",
                    )
                )
            for s_idx, spath in enumerate(style.style_reference_paths[:3], start=1):
                if spath and Path(spath).is_file():
                    srefs.append(
                        ReferenceAttachment(
                            id=f"style_ref_{s_idx}",
                            path=spath,
                            role="style",
                            name=f"Target Artist/Style Sample #{s_idx}",
                            note="render character state sheet strictly in this target artist/style aesthetic",
                        )
                    )
            state_loras = list(style.loras) + ([{"name": ch.lora_name, "strength": ch.lora_strength}] if ch.lora_name else [])
            sreq = ImageGenRequest(
                panel_id=f"ref_{ch.id}_{sv}",
                prompt_natural=nat,
                prompt_danbooru=dan,
                negative_prompt=neg,
                width=1344,
                height=896,
                aspect_ratio="3:2",
                seed=abs(hash(f"{ch.id}_{sv}")) % (2**31 - 1) + 303,
                references=srefs,
                loras=state_loras,
                output_path=str(sdest),
                metadata={
                    "panel_role": "character_sheet" if ch.lora_name else "medium",
                    "color_mode": style.color_mode.value,
                },
            )
            async with sem:
                self._progress(f"Generating character state variant sheet: {ch.name} [{sv}]")
                generated = await self._call_image_provider(sreq)
                ch.state_reference_paths[sv] = self._normalize_ref_if_monochrome(generated, style)
                self.save_manifest(manifest)

        state_tasks = [
            _gen_char_state(ch, sv)
            for ch in target_chars
            for sv in sorted(used_states.get(ch.id, set()))
            if sv in ch.state_variants
        ]
        if state_tasks:
            await asyncio.gather(*state_tasks)

        # Recompile prompts now that reference sheet IDs, paths & LoRA triggers are populated
        NovelToMangaDirector.recompile_all_prompts(manifest)
        self.save_manifest(manifest)

    async def train_character_loras(
        self,
        manifest: ProjectManifest,
        *,
        force: bool = False,
        min_panels: int | None = None,
    ) -> dict[str, Any]:
        """Train (or reuse cached) Rectified-Flow Anima Character Micro-LoRAs for recurring characters.

        Populates `ch.lora_name`, `ch.lora_trigger`, and `ch.lora_strength`, recompiles prompts, and saves `manifest.json`.
        Degrades gracefully when ComfyUI is remote or local runtime is unavailable.
        """
        from ..training.anima_lora_trainer import train_anima_character_lora

        threshold = max(1, int(self.cfg.comfyui.char_lora_min_panels if min_panels is None else min_panels))
        counts: dict[str, int] = {}
        for p in manifest.all_panels():
            for cid in p.character_ids:
                counts[cid] = counts.get(cid, 0) + 1

        trained: list[dict[str, Any]] = []
        skipped: list[str] = []
        errors: list[dict[str, str]] = []
        any_updated = False

        for ch in manifest.characters:
            appearances = counts.get(ch.id, 0)
            if appearances < threshold:
                skipped.append(f"{ch.id} (panels={appearances} < {threshold})")
                continue
            if not ch.reference_sheet_path or not Path(ch.reference_sheet_path).is_file():
                skipped.append(f"{ch.id} (no reference sheet)")
                continue
            try:
                res = await asyncio.to_thread(
                    train_anima_character_lora,
                    ch,
                    manifest.style,
                    self.cfg.comfyui,
                    project_id=manifest.project_id,
                    cache_work_dir=self.work_dir,
                    force=force,
                    progress_callback=self._progress,
                )
                if res is None:
                    skipped.append(f"{ch.id} (trainer unavailable)")
                    continue
                ch.lora_name = str(res["lora_name"])
                ch.lora_trigger = str(res["lora_trigger"])
                ch.lora_strength = float(res["lora_strength"])
                any_updated = True
                trained.append({"character_id": ch.id, "name": ch.name, **res})
                self.save_manifest(manifest)
            except Exception as exc:
                self._progress(f"[AnimaLoRA WARNING] Training failed for {ch.name} ({ch.id}): {exc}")
                errors.append({"character_id": ch.id, "error": str(exc)})

        if any_updated:
            if isinstance(self._image_provider, ComfyUIProvider):
                self._image_provider._caps_cache = None
            NovelToMangaDirector.recompile_all_prompts(manifest)
            self.save_manifest(manifest)

        return {"trained": trained, "skipped": skipped, "errors": errors}

    def _find_episode_style_anchor(self, manifest: ProjectManifest, exclude_ids: set[str]) -> PanelSpec | None:
        """Return the earliest already-generated panel in a manga2manga project to serve as a cross-page style anchor."""
        if manifest.mode != "manga2manga" or manifest.style.style_reference_paths:
            return None
        for pg in sorted(manifest.pages, key=lambda x: x.page):
            for p in pg.panels:
                if p.id in exclude_ids:
                    continue
                if p.image_path and Path(p.image_path).is_file():
                    return p
        return None

    def _build_panel_references(
        self,
        manifest: ProjectManifest,
        panel: PanelSpec,
        prev_panel: PanelSpec | None,
    ) -> list[ReferenceAttachment]:
        refs: list[ReferenceAttachment] = []
        used_paths: set[str] = set()

        def _append_unique(att: ReferenceAttachment) -> None:
            if not att.path or not Path(att.path).is_file():
                return
            rp = str(Path(att.path).resolve())
            if rp in used_paths:
                return
            used_paths.add(rp)
            refs.append(att)

        # Priority order: character -> background -> prev_panel -> style -> style_anchor
        # (ensuring character identity sheets are NEVER evicted by a 3-reference backend cap!)
        # 1) Character reference sheets (supporting dedicated state/age variant sheets & explicit override notes!)
        for cid in panel.character_ids:
            ch = manifest.get_character(cid)
            if not ch:
                continue
            sv = panel.character_states.get(cid, "")
            state_path = ch.state_reference_paths.get(sv) if sv else None
            ref_path = state_path if (state_path and Path(state_path).is_file()) else ch.reference_sheet_path
            if ref_path and Path(ref_path).is_file():
                note_parts = [p for p in [ch.slots.signature_anchor] if p]
                if sv and sv in ch.state_variants:
                    note_parts.append(f"IMPORTANT AGE/STATE IN THIS PANEL: {ch.state_variants[sv]}")
                _append_unique(
                    ReferenceAttachment(
                        id=(f"{ch.reference_sheet_id or f'ref-{ch.id}'}-{sv}" if state_path else (ch.reference_sheet_id or f"ref-{ch.id}")),
                        path=ref_path,
                        role="character",
                        name=f"{ch.name} ({sv})" if sv else ch.name,
                        note="; ".join(note_parts),
                    )
                )
        # 2) Location reference sheet (skipped for isolated macro inserts)
        if panel.location_id and panel.role != PanelRole.INSERT:
            loc = manifest.get_location(panel.location_id)
            if loc:
                wp = loc.reference_sheet_paths.get("wide")
                if wp and Path(wp).is_file():
                    _append_unique(
                        ReferenceAttachment(
                            id=loc.reference_sheet_id or f"ref-{loc.id}",
                            path=wp,
                            role="background",
                            name=loc.name,
                            note=f"{loc.time_of_day} lighting",
                        )
                    )
        # 3) Previous panel visual continuity (same location)
        if (
            panel.include_prev_panel_ref
            and prev_panel is not None
            and prev_panel.image_path
            and Path(prev_panel.image_path).is_file()
        ):
            _append_unique(
                ReferenceAttachment(
                    id=f"prev_{prev_panel.id}",
                    path=prev_panel.image_path,
                    role="prev_panel",
                    name=f"Panel {prev_panel.index_in_page}",
                    note="maintain lighting, atmosphere, and visual continuity",
                )
            )
        # Attach explicit artist/style reference images if configured on StyleSpec!
        for s_idx, spath in enumerate(manifest.style.style_reference_paths[:3], start=1):
            if spath and Path(spath).is_file():
                _append_unique(
                    ReferenceAttachment(
                        id=f"style_ref_{s_idx}",
                        path=spath,
                        role="style",
                        name=f"Target Artist/Style Sample #{s_idx}",
                        note="adopt exact linework, shading, hatching, eye proportions, and color treatment from this style sample",
                    )
                )
        # For manga2manga without explicit --style-ref, lock cross-page visual finish onto earliest rendered panel
        exclude_anchor = {panel.id}
        if prev_panel is not None:
            exclude_anchor.add(prev_panel.id)
        anchor_panel = self._find_episode_style_anchor(manifest, exclude_ids=exclude_anchor)
        if anchor_panel is not None and anchor_panel.image_path:
            _append_unique(
                ReferenceAttachment(
                    id=f"style_anchor_{anchor_panel.id}",
                    path=anchor_panel.image_path,
                    role="style_anchor",
                    name=f"Episode Style Anchor ({anchor_panel.id})",
                    note="match exact rendering finish, lighting/ink weight, and color grading of this established panel",
                )
            )
        return refs

    def export_render_queue(
        self,
        manifest: ProjectManifest,
        *,
        stage: str = "all",
        only_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        """Export zero-GCP external render queue (`render_queue.json`, Schema v1) shared by novel2manga & manga2manga.

        Organizes jobs into 3 dependency-ordered waves:
        - wave=1: Base character reference sheets (`ref_char`) & location sheets (`ref_loc`)
        - wave=2: State/costume variant character sheets (`ref_char_state`, auto-generating head crops when wave 1 exists)
        - wave=3: Panels (`panel`, preserving Nano Banana `Image 1..N` preambles & `prev_panel` dependencies)
        """
        st = (stage or "all").strip().lower()
        if st not in {"all", "refs", "panels"}:
            raise ValueError(f"Invalid render queue stage '{stage}'. Expected 'all', 'refs', or 'panels'.")

        self.ensure_dirs()
        style = manifest.style
        redraw_mode = self._manifest_redraw_mode(manifest)
        redraw_crops: dict[str, str] = manifest.metadata.get("redraw_char_source_crops") or {}
        redraw_state_crops: dict[str, str] = manifest.metadata.get("redraw_char_state_source_crops") or {}
        redraw_loc_crops: dict[str, str] = manifest.metadata.get("redraw_loc_source_crops") or {}

        jobs: list[dict[str, Any]] = []

        def _serialize_job(
            *,
            wave: int,
            kind: str,
            target_id: str,
            output_path: Path,
            attachments: list[tuple[ReferenceAttachment, str | None]],
            groups: list[dict[str, Any]] | None,
            prompt_natural: str,
            negative_prompt: str,
            aspect_ratio: str,
            width: int,
            height: int,
            seed: int,
            depends_on: list[str],
            postprocess: dict[str, Any],
        ) -> dict[str, Any]:
            raw_atts = [att for att, _ in attachments]
            preamble = build_reference_preamble(raw_atts, groups) if raw_atts else ""
            full_prompt = f"{preamble}\n\n{prompt_natural}" if preamble else prompt_natural
            ref_entries: list[dict[str, Any]] = []
            for idx, (a, from_job) in enumerate(attachments, start=1):
                p_resolved = Path(a.path).resolve()
                entry: dict[str, Any] = {
                    "image_index": idx,
                    "id": a.id,
                    "role": a.role,
                    "name": a.name,
                    "note": a.note,
                    "path": str(p_resolved),
                    "exists": p_resolved.is_file(),
                }
                if from_job:
                    entry["from_job"] = from_job
                ref_entries.append(entry)
            return {
                "wave": wave,
                "kind": kind,
                "target_id": target_id,
                "status": "done" if output_path.is_file() else "pending",
                "depends_on": depends_on,
                "output_path": str(output_path.resolve()),
                "aspect_ratio": aspect_ratio,
                "width": width,
                "height": height,
                "seed": seed,
                "references": ref_entries,
                "reference_preamble": preamble,
                "prompt_natural": prompt_natural,
                "full_prompt": full_prompt,
                "negative_prompt": negative_prompt,
                "postprocess": postprocess,
            }

        ref_post: dict[str, Any] = {
            "normalize_monochrome": bool(style.color_mode == ColorMode.MONOCHROME),
            "screentone_preset": None,
        }

        # Precompute used states so Wave 2 & Wave 3 share identical canonical paths even in --plan-only mode
        used_states: dict[str, set[str]] = {}
        for p in manifest.all_panels():
            for cid, sv in (p.character_states or {}).items():
                if sv:
                    used_states.setdefault(cid, set()).add(sv)

        # ---- Wave 1: Base character sheets & location sheets ----
        if st in ("all", "refs"):
            for ch in manifest.characters:
                dest = self.refs_dir / f"ref_{ch.id}.png"
                src_crop = redraw_crops.get(ch.id)
                nat, _dan, neg = compile_character_sheet_prompt(
                    ch, style, is_redraw=bool(src_crop), redraw_mode=redraw_mode
                )
                atts: list[tuple[ReferenceAttachment, str | None]] = []
                if src_crop and Path(src_crop).is_file():
                    atts.append(
                        (
                            ReferenceAttachment(
                                id=f"src_{ch.id}",
                                path=src_crop,
                                role="other",
                                name=f"original comic appearance of {ch.name}",
                                note="preserve character identity while converting cleanly into the target art style",
                            ),
                            None,
                        )
                    )
                for s_idx, spath in enumerate(style.style_reference_paths[:3], start=1):
                    if spath and Path(spath).is_file():
                        atts.append(
                            (
                                ReferenceAttachment(
                                    id=f"style_ref_{s_idx}",
                                    path=spath,
                                    role="style",
                                    name=f"Target Artist/Style Sample #{s_idx}",
                                    note="render character sheet strictly in this target artist/style aesthetic",
                                ),
                                None,
                            )
                        )
                jobs.append(
                    _serialize_job(
                        wave=1,
                        kind="ref_char",
                        target_id=f"ref_{ch.id}",
                        output_path=dest,
                        attachments=atts,
                        groups=None,
                        prompt_natural=nat,
                        negative_prompt=neg,
                        aspect_ratio="3:2",
                        width=1344,
                        height=896,
                        seed=abs(hash(ch.id)) % (2**31 - 1) + 101,
                        depends_on=[],
                        postprocess=dict(ref_post),
                    )
                )

            for loc in manifest.locations:
                dest = self.refs_dir / f"ref_{loc.id}_wide.png"
                src_loc_crop = redraw_loc_crops.get(loc.id)
                nat, _dan, neg = compile_location_sheet_prompt(
                    loc, style, view="wide", is_redraw=bool(src_loc_crop), redraw_mode=redraw_mode
                )
                atts = []
                if src_loc_crop and Path(src_loc_crop).is_file():
                    atts.append(
                        (
                            ReferenceAttachment(
                                id=f"src_{loc.id}",
                                path=src_loc_crop,
                                role="other",
                                name=f"original environment crop of {loc.name}",
                                note="preserve key architecture/setting cues while re-rendering cleanly in target style with zero characters or text",
                            ),
                            None,
                        )
                    )
                for s_idx, spath in enumerate(style.style_reference_paths[:3], start=1):
                    if spath and Path(spath).is_file():
                        atts.append(
                            (
                                ReferenceAttachment(
                                    id=f"style_ref_{s_idx}",
                                    path=spath,
                                    role="style",
                                    name=f"Target Artist/Style Sample #{s_idx}",
                                    note="render location sheet strictly in this target artist/style aesthetic",
                                ),
                                None,
                            )
                        )
                jobs.append(
                    _serialize_job(
                        wave=1,
                        kind="ref_loc",
                        target_id=f"ref_{loc.id}_wide",
                        output_path=dest,
                        attachments=atts,
                        groups=None,
                        prompt_natural=nat,
                        negative_prompt=neg,
                        aspect_ratio="16:9",
                        width=1344,
                        height=768,
                        seed=abs(hash(loc.id)) % (2**31 - 1) + 202,
                        depends_on=[],
                        postprocess=dict(ref_post),
                    )
                )

            # ---- Wave 2: State/costume variant character sheets (ALWAYS include planned head-crop reference!) ----
            for ch in manifest.characters:
                base_sheet_p = Path(ch.reference_sheet_path) if ch.reference_sheet_path else (self.refs_dir / f"ref_{ch.id}.png")
                head_crop_dest = self._head_crop_path(ch.id)
                for sv in sorted(used_states.get(ch.id, set())):
                    if sv not in ch.state_variants:
                        continue
                    slug = sanitize_slug(sv)
                    sdest = self.refs_dir / f"ref_{ch.id}_{slug}.png"
                    state_src_crop = redraw_state_crops.get(f"{ch.id}:{sv}")
                    nat, _dan, neg = compile_character_sheet_prompt(
                        ch, style, is_redraw=bool(state_src_crop), state_variant=sv, redraw_mode=redraw_mode
                    )
                    satts: list[tuple[ReferenceAttachment, str | None]] = []
                    if base_sheet_p.is_file():
                        head_crop_path = self._extract_head_portrait_crop(base_sheet_p, head_crop_dest)
                    else:
                        head_crop_path = str(head_crop_dest)
                    satts.append(
                        (
                            ReferenceAttachment(
                                id=f"head_{ch.id}",
                                path=head_crop_path,
                                role="character",
                                name=f"{ch.name} facial identity portrait (HEAD ONLY)",
                                note=(
                                    f"Use Image 1 STRICTLY for facial bone structure, eye shape, and hair identity ONLY; "
                                    f"do NOT inherit any weapons, armor, or clothing from any other form — draw this exact state/outfit: {ch.state_variants[sv]}"
                                ),
                            ),
                            f"ref_{ch.id}",
                        )
                    )
                    if state_src_crop and Path(state_src_crop).is_file():
                        satts.append(
                            (
                                ReferenceAttachment(
                                    id=f"src_{ch.id}_{slug}",
                                    path=state_src_crop,
                                    role="other",
                                    name=f"original source appearance of {ch.name} ({sv})",
                                    note="preserve this alternate state/costume design while converting cleanly into target art style",
                                ),
                                None,
                            )
                        )
                    for s_idx, spath in enumerate(style.style_reference_paths[:3], start=1):
                        if spath and Path(spath).is_file():
                            satts.append(
                                (
                                    ReferenceAttachment(
                                        id=f"style_ref_{s_idx}",
                                        path=spath,
                                        role="style",
                                        name=f"Target Artist/Style Sample #{s_idx}",
                                        note="render character state sheet strictly in this target artist/style aesthetic",
                                    ),
                                    None,
                                )
                            )
                    jobs.append(
                        _serialize_job(
                            wave=2,
                            kind="ref_char_state",
                            target_id=f"ref_{ch.id}_{slug}",
                            output_path=sdest,
                            attachments=satts,
                            groups=None,
                            prompt_natural=nat,
                            negative_prompt=neg,
                            aspect_ratio="3:2",
                            width=1344,
                            height=896,
                            seed=abs(hash(f"{ch.id}_{sv}")) % (2**31 - 1) + 303,
                            depends_on=[f"ref_{ch.id}"],
                            postprocess=dict(ref_post),
                        )
                    )

        # ---- Wave 3: Panels (includes planned Wave 1/2/prev_panel/style_anchor paths even in --plan-only!) ----
        if st in ("all", "panels"):
            sorted_pages = sorted(manifest.pages, key=lambda pg: pg.page)
            first_episode_panel = sorted_pages[0].panels[0] if (sorted_pages and sorted_pages[0].panels) else None

            for page in sorted_pages:
                eff_cm = page.color_mode_override or style.color_mode
                panel_post: dict[str, Any] = {
                    "normalize_monochrome": bool(eff_cm == ColorMode.MONOCHROME),
                    "screentone_preset": style.screentone_preset if eff_cm == ColorMode.COLOR_TO_SCREENTONE else None,
                }
                prev_p: PanelSpec | None = None
                for panel in page.panels:
                    dest = self.panels_dir / f"{panel.id}.png"
                    deps: list[str] = []
                    atts_w3: list[tuple[ReferenceAttachment, str | None]] = []
                    seen_p: set[str] = set()

                    def _add_att(att: ReferenceAttachment, from_job: str | None) -> None:
                        rp = str(Path(att.path).resolve())
                        if rp in seen_p:
                            return
                        seen_p.add(rp)
                        atts_w3.append((att, from_job))

                    # Priority order: source -> character -> background -> prev_panel -> style -> style_anchor
                    # (guarantees character identity sheets ALWAYS outrank prev_panel even on 3-image backends!)
                    # 1) Image 1: redraw source crop (if manga2manga)
                    if panel.redraw_source_path and Path(panel.redraw_source_path).is_file():
                        _add_att(
                            ReferenceAttachment(
                                id="__source__",
                                path=panel.redraw_source_path,
                                role="source",
                                name="source panel",
                                note=build_source_ref_note(
                                    panel.redraw_mode, panel.pose_fidelity, panel.redraw_layout_mode
                                ),
                            ),
                            None,
                        )

                    # 2) Active character reference sheets (planned or already rendered!)
                    for cid in panel.character_ids:
                        ch = manifest.get_character(cid)
                        if not ch:
                            continue
                        sv = (panel.character_states or {}).get(cid, "")
                        if sv and sv in ch.state_variants:
                            slug = sanitize_slug(sv)
                            dep_id = f"ref_{cid}_{slug}"
                            ref_path = (
                                ch.state_reference_paths.get(sv)
                                if (ch.state_reference_paths.get(sv) and Path(ch.state_reference_paths[sv]).is_file())
                                else str(self.refs_dir / f"{dep_id}.png")
                            )
                            att_id = f"{ch.reference_sheet_id or f'ref-{ch.id}'}-{sv}"
                        else:
                            dep_id = f"ref_{cid}"
                            ref_path = (
                                ch.reference_sheet_path
                                if (ch.reference_sheet_path and Path(ch.reference_sheet_path).is_file())
                                else str(self.refs_dir / f"{dep_id}.png")
                            )
                            att_id = ch.reference_sheet_id or f"ref-{ch.id}"
                        deps.append(dep_id)
                        note_parts = [p for p in [ch.slots.signature_anchor] if p]
                        if sv and sv in ch.state_variants:
                            note_parts.append(f"IMPORTANT AGE/STATE IN THIS PANEL: {ch.state_variants[sv]}")
                        _add_att(
                            ReferenceAttachment(
                                id=att_id,
                                path=ref_path,
                                role="character",
                                name=f"{ch.name} ({sv})" if sv else ch.name,
                                note="; ".join(note_parts),
                            ),
                            dep_id,
                        )

                    # 3) Location reference sheet (planned or already rendered; skipped for macro inserts)
                    if panel.location_id and panel.role != PanelRole.INSERT:
                        loc = manifest.get_location(panel.location_id)
                        if loc:
                            loc_dep = f"ref_{loc.id}_wide"
                            loc_path = (
                                loc.reference_sheet_paths.get("wide")
                                if (loc.reference_sheet_paths.get("wide") and Path(loc.reference_sheet_paths["wide"]).is_file())
                                else str(self.refs_dir / f"{loc_dep}.png")
                            )
                            deps.append(loc_dep)
                            _add_att(
                                ReferenceAttachment(
                                    id=loc.reference_sheet_id or f"ref-{loc.id}",
                                    path=loc_path,
                                    role="background",
                                    name=loc.name,
                                    note=f"{loc.time_of_day} lighting",
                                ),
                                loc_dep,
                            )

                    # 4) Previous panel visual continuity (planned or already rendered!)
                    if panel.include_prev_panel_ref and prev_p is not None:
                        prev_path = (
                            prev_p.image_path
                            if (prev_p.image_path and Path(prev_p.image_path).is_file())
                            else str(self.panels_dir / f"{prev_p.id}.png")
                        )
                        deps.append(prev_p.id)
                        _add_att(
                            ReferenceAttachment(
                                id=f"prev_{prev_p.id}",
                                path=prev_path,
                                role="prev_panel",
                                name=f"Panel {prev_p.index_in_page}",
                                note="maintain lighting, atmosphere, and visual continuity",
                            ),
                            prev_p.id,
                        )

                    # Explicit target artist/style reference images
                    for s_idx, spath in enumerate(style.style_reference_paths[:3], start=1):
                        if spath and Path(spath).is_file():
                            _add_att(
                                ReferenceAttachment(
                                    id=f"style_ref_{s_idx}",
                                    path=spath,
                                    role="style",
                                    name=f"Target Artist/Style Sample #{s_idx}",
                                    note="adopt exact linework, shading, hatching, eye proportions, and color treatment from this style sample",
                                ),
                                None,
                            )

                    # Episode style anchor for manga2manga without explicit --style-ref (locks cross-page finish!)
                    if (
                        manifest.mode == "manga2manga"
                        and not style.style_reference_paths
                        and first_episode_panel is not None
                        and first_episode_panel.id != panel.id
                        and (prev_p is None or first_episode_panel.id != prev_p.id)
                    ):
                        anc_path = (
                            first_episode_panel.image_path
                            if (first_episode_panel.image_path and Path(first_episode_panel.image_path).is_file())
                            else str(self.panels_dir / f"{first_episode_panel.id}.png")
                        )
                        if first_episode_panel.id not in deps:
                            deps.append(first_episode_panel.id)
                        _add_att(
                            ReferenceAttachment(
                                id=f"style_anchor_{first_episode_panel.id}",
                                path=anc_path,
                                role="style_anchor",
                                name=f"Episode Style Anchor ({first_episode_panel.id})",
                                note="match exact rendering finish, lighting/ink weight, and color grading of this established panel",
                            ),
                            first_episode_panel.id,
                        )

                    jobs.append(
                        _serialize_job(
                            wave=3,
                            kind="panel",
                            target_id=panel.id,
                            output_path=dest,
                            attachments=atts_w3,
                            groups=panel.reference_groups,
                            prompt_natural=panel.prompt_natural or panel.prompt_danbooru,
                            negative_prompt=panel.negative_prompt,
                            aspect_ratio=panel.aspect_ratio,
                            width=panel.gen_size[0],
                            height=panel.gen_size[1],
                            seed=panel.seed,
                            depends_on=deps,
                            postprocess=dict(panel_post),
                        )
                    )
                    prev_p = panel

        if only_ids is not None:
            jobs = [j for j in jobs if j["target_id"] in only_ids]

        by_wave: dict[str, dict[str, int]] = {}
        for j in jobs:
            wk = str(j["wave"])
            slot = by_wave.setdefault(wk, {"total": 0, "done": 0, "pending": 0})
            slot["total"] += 1
            slot["done" if j["status"] == "done" else "pending"] += 1

        payload: dict[str, Any] = {
            "schema_version": 1,
            "project_id": manifest.project_id,
            "title": manifest.title,
            "mode": manifest.mode,
            "work_dir": str(self.work_dir.resolve()),
            "style_preset": style.preset,
            "color_mode": style.color_mode.value,
            "reading_direction": style.reading_direction.value,
            "stage": st,
            "summary": {
                "total": len(jobs),
                "done": sum(1 for j in jobs if j["status"] == "done"),
                "pending": sum(1 for j in jobs if j["status"] != "done"),
                "by_wave": by_wave,
            },
            "jobs": jobs,
        }
        self.queue_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return payload

    def sync_renders(
        self,
        manifest: ProjectManifest,
        *,
        compose: bool = False,
    ) -> dict[str, Any]:
        """Scan `references/` and `panels/` for externally generated images, normalize/record history,
        refresh `manifest.json` & `render_queue.json`, and optionally compose PDF + Desu `.zip`."""
        self.ensure_dirs()
        style = manifest.style
        prev_hashes: dict[str, str] = dict(manifest.metadata.get("synced_file_hashes") or {})
        synced_refs: list[str] = []
        synced_panels: list[str] = []
        missing_refs: list[str] = []
        missing_panels: list[str] = []

        # 1) Sync base character sheets & state variant sheets
        used_states: dict[str, set[str]] = {}
        for p in manifest.all_panels():
            for cid, sv in (p.character_states or {}).items():
                if sv:
                    used_states.setdefault(cid, set()).add(sv)

        for ch in manifest.characters:
            ch.reference_sheet_id = ch.reference_sheet_id or f"ref-{ch.id}"
            stem = f"ref_{ch.id}"
            found = self._discover_rendered_file(self.refs_dir, stem)
            if found is not None:
                sig = self._file_sha256_short(found)
                if prev_hashes.get(stem) != sig or ch.reference_sheet_path != str(found):
                    norm_path = self._normalize_ref_if_monochrome(found, style)
                    ch.reference_sheet_path = norm_path
                    prev_hashes[stem] = self._file_sha256_short(Path(norm_path))
                    self.history.record(stem, norm_path, action="generate", provider="image_generator", seed=0)
                    synced_refs.append(stem)
            else:
                missing_refs.append(stem)

            for sv in sorted(used_states.get(ch.id, set())):
                if sv not in ch.state_variants:
                    continue
                s_stem = f"ref_{ch.id}_{sanitize_slug(sv)}"
                s_found = self._discover_rendered_file(self.refs_dir, s_stem)
                if s_found is not None:
                    sig = self._file_sha256_short(s_found)
                    if prev_hashes.get(s_stem) != sig or ch.state_reference_paths.get(sv) != str(s_found):
                        norm_path = self._normalize_ref_if_monochrome(s_found, style)
                        ch.state_reference_paths[sv] = norm_path
                        prev_hashes[s_stem] = self._file_sha256_short(Path(norm_path))
                        self.history.record(s_stem, norm_path, action="generate", provider="image_generator", seed=0)
                        synced_refs.append(s_stem)
                else:
                    missing_refs.append(s_stem)

        # 2) Sync location reference sheets
        for loc in manifest.locations:
            loc.reference_sheet_id = loc.reference_sheet_id or f"ref-{loc.id}"
            lstem = f"ref_{loc.id}_wide"
            found = self._discover_rendered_file(self.refs_dir, lstem)
            if found is not None:
                sig = self._file_sha256_short(found)
                if prev_hashes.get(lstem) != sig or loc.reference_sheet_paths.get("wide") != str(found):
                    norm_path = self._normalize_ref_if_monochrome(found, style)
                    loc.reference_sheet_paths["wide"] = norm_path
                    prev_hashes[lstem] = self._file_sha256_short(Path(norm_path))
                    self.history.record(lstem, norm_path, action="generate", provider="image_generator", seed=0)
                    synced_refs.append(lstem)
            else:
                missing_refs.append(lstem)

        # 3) Sync panel renders (including monochrome paper/ink de-cast normalization!)
        page_cm_map = {pg.page: (pg.color_mode_override or style.color_mode) for pg in manifest.pages}
        for panel in manifest.all_panels():
            found = self._discover_rendered_file(self.panels_dir, panel.id)
            if found is not None:
                sig = self._file_sha256_short(found)
                target_out = str(found)
                eff_cm = page_cm_map.get(panel.page, style.color_mode)
                if prev_hashes.get(panel.id) != sig or not panel.image_path or not Path(panel.image_path).is_file():
                    if eff_cm == ColorMode.MONOCHROME:
                        eff_style = style if style.color_mode == ColorMode.MONOCHROME else style.model_copy(update={"color_mode": ColorMode.MONOCHROME})
                        target_out = self._normalize_ref_if_monochrome(found, eff_style)
                        sig = self._file_sha256_short(Path(target_out))
                    elif eff_cm == ColorMode.COLOR_TO_SCREENTONE:
                        toned_path = self.toned_dir / f"{panel.id}.png"
                        target_out = convert_file_to_screentone(found, toned_path, preset=style.screentone_preset)
                    panel.image_path = target_out
                    if panel.status != "qa_passed" or prev_hashes.get(panel.id) != sig:
                        panel.status = "generated"
                    panel.error = None
                    prev_hashes[panel.id] = sig
                    self.history.record(
                        panel.id,
                        target_out,
                        action="redraw" if panel.redraw_source_path else "generate",
                        provider="image_generator",
                        seed=panel.seed,
                        prompt=panel.prompt_natural or panel.prompt_danbooru,
                    )
                    synced_panels.append(panel.id)
            else:
                missing_panels.append(panel.id)

        manifest.metadata["synced_file_hashes"] = prev_hashes
        if synced_refs:
            NovelToMangaDirector.recompile_all_prompts(manifest)
        self.save_manifest(manifest)

        # Refresh render_queue.json so wave 2 head crops & wave 3 references are immediately up-to-date!
        queue = self.export_render_queue(manifest, stage="all")

        result: dict[str, Any] = {
            "project_id": manifest.project_id,
            "synced_refs": synced_refs,
            "synced_panels": synced_panels,
            "missing_refs": missing_refs,
            "missing_panels": missing_panels,
            "queue_path": str(self.queue_path.resolve()),
            "queue_summary": queue["summary"],
        }
        if compose:
            pages, pdf, desu = self.compose_and_export(manifest)
            result["composed_pages"] = pages
            result["pdf"] = pdf
            result["desu_project_zip"] = desu
        return result

    def _find_same_character_visual_ref(
        self,
        manifest: ProjectManifest,
        panel: PanelSpec,
    ) -> str | None:
        """Locate the clearest already-rendered earlier panel featuring the same single character (prefers close-up/impact/medium)."""
        if len(panel.character_ids) != 1:
            return None
        target_cid = panel.character_ids[0]
        target_sv = (panel.character_states or {}).get(target_cid, "")
        role_rank = {
            PanelRole.CLOSEUP: 0,
            PanelRole.IMPACT: 1,
            PanelRole.MEDIUM: 2,
            PanelRole.FULL: 3,
            PanelRole.COVER: 4,
            PanelRole.ESTABLISHING: 5,
        }
        candidates: list[tuple[int, int, str]] = []
        for pg in sorted(manifest.pages, key=lambda x: x.page):
            for p in pg.panels:
                if p.id == panel.id:
                    continue
                if not p.image_path or not Path(p.image_path).is_file():
                    continue
                if target_cid not in p.character_ids:
                    continue
                if (p.character_states or {}).get(target_cid, "") != target_sv:
                    continue
                # Strongly prefer single-character closeups/mediums over duo/establishing shots
                solo_pen = 0 if len(p.character_ids) == 1 else 3
                r_pen = role_rank.get(p.role, 6)
                if p.role == PanelRole.ESTABLISHING:
                    view_hint = f"{p.camera_angle} {p.gaze_direction} {p.action_and_expression}".lower()
                    if solo_pen > 0 or any(k in view_hint for k in ("looking away", "from behind", "over the shoulder", "over-the-shoulder", "back view", "rear view")):
                        continue
                    r_pen += 2
                candidates.append((solo_pen + r_pen, pg.page * 100 + p.index_in_page, p.image_path))
        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1]))
        return candidates[0][2]

    async def generate_panels(
        self,
        manifest: ProjectManifest,
        *,
        only_panel_ids: set[str] | None = None,
        only_pages: set[int] | None = None,
        force: bool = False,
    ) -> None:
        """Generate all pending/needs_fix panels in reading order, applying monochrome calibration or screentone."""
        style = manifest.style
        page_cm_map = {pg.page: (pg.color_mode_override or style.color_mode) for pg in manifest.pages}
        concurrency = (
            self.cfg.nano_banana.concurrency
            if self._image_provider.name == "nano_banana"
            else (self.cfg.comfyui.batch_concurrency if self._image_provider.name == "comfyui" else self.cfg.openai_image.concurrency)
        )
        sem = asyncio.Semaphore(max(1, concurrency))

        async def _run_one(panel: PanelSpec, prev_panel: PanelSpec | None) -> None:
            async with sem:
                raw_dest = self.panels_dir / f"{panel.id}.png"
                refs = self._build_panel_references(manifest, panel, prev_panel)
                char_loras = [
                    {"name": c.lora_name, "strength": c.lora_strength}
                    for cid in panel.character_ids
                    if (c := manifest.get_character(cid)) is not None and c.lora_name
                ]
                eff_cm = page_cm_map.get(panel.page, style.color_mode)
                eff_style = style.model_copy(update={"color_mode": eff_cm}) if eff_cm != style.color_mode else style
                req_meta: dict[str, Any] = {
                    "color_mode": eff_cm.value,
                    "panel_role": panel.role.value,
                    "num_characters": len(panel.character_ids),
                    "style_preset": style.preset,
                    "artist_tags": list(style.artist_tags),
                }
                if panel.character_ids:
                    char_descs = []
                    for cid in panel.character_ids[:2]:
                        ch_obj = manifest.get_character(cid)
                        if ch_obj is not None:
                            sv = (panel.character_states or {}).get(cid, "")
                            char_descs.append(
                                character_descriptor_for_role(ch_obj, panel.role, eff_style, state_variant=sv, for_diffusion=True)
                            )
                    if char_descs:
                        req_meta["character_summary"] = "; ".join(char_descs)
                    same_prev = self._find_same_character_visual_ref(manifest, panel)
                    if same_prev:
                        req_meta["same_char_prev_panel_path"] = same_prev

                regional_prompts = compile_panel_regions(panel, manifest)
                if regional_prompts is not None:
                    req_meta["regional_prompts"] = regional_prompts
                else:
                    regional_lora_hooks = compile_panel_lora_hooks(panel, manifest)
                    if regional_lora_hooks:
                        req_meta["regional_lora_hooks"] = regional_lora_hooks

                if isinstance(self._image_provider, ComfyUIProvider) and self.cfg.comfyui.architecture == "moss_image":
                    use_moss_json = bool(self.cfg.comfyui.moss_use_json_layout)
                    if (
                        panel.redraw_source_path
                        and self.cfg.comfyui.moss_depth_control_lora.strip()
                        and len(panel.character_ids) >= 2
                    ):
                        # In multi-character comic2manga DepthControl mode, MOSSImageControl(depth_map) governs exact spatial blocking;
                        # keep 1-item solo JSON/BBox enabled for solo wide/square panels so MOSS never splits into 2 views!
                        use_moss_json = False
                    req_meta["moss_json_prompt"] = compile_moss_panel_prompt(
                        panel,
                        manifest,
                        width=panel.gen_size[0],
                        height=panel.gen_size[1],
                        use_json_layout=use_moss_json,
                    )

                if panel.redraw_source_path:
                    req_meta["redraw_mode"] = panel.redraw_mode.value
                    req_meta["pose_fidelity"] = panel.pose_fidelity
                    req_meta["redraw_layout_mode"] = panel.redraw_layout_mode
                    req_meta["source_ref_note"] = build_source_ref_note(
                        panel.redraw_mode, panel.pose_fidelity, panel.redraw_layout_mode
                    )
                req = ImageGenRequest(
                    panel_id=panel.id,
                    prompt_natural=panel.prompt_natural,
                    prompt_danbooru=panel.prompt_danbooru,
                    negative_prompt=panel.negative_prompt,
                    width=panel.gen_size[0],
                    height=panel.gen_size[1],
                    aspect_ratio=panel.aspect_ratio,
                    seed=panel.seed,
                    references=refs,
                    reference_groups=panel.reference_groups,
                    source_image_path=panel.redraw_source_path,
                    denoise=panel.redraw_denoise,
                    loras=list(style.loras) + char_loras,
                    output_path=str(raw_dest),
                    metadata=req_meta,
                )
                self._progress(f"Generating panel {panel.id} ({panel.role.value}, {panel.aspect_ratio}, refs={len(refs)})")
                panel.attempts += 1
                try:
                    out_path = await self._call_image_provider(req)
                    # Apply monochrome ink/paper calibration on MOSS-Image B&W renders, or verified s10/s11 screentone
                    if (
                        eff_cm == ColorMode.MONOCHROME
                        and isinstance(self._image_provider, ComfyUIProvider)
                        and self.cfg.comfyui.architecture == "moss_image"
                    ):
                        out_path = self._normalize_ref_if_monochrome(out_path, eff_style)
                    elif eff_cm == ColorMode.COLOR_TO_SCREENTONE:
                        toned_path = self.toned_dir / f"{panel.id}.png"
                        out_path = convert_file_to_screentone(out_path, toned_path, preset=style.screentone_preset)
                    panel.image_path = out_path
                    panel.status = "generated"
                    panel.error = None
                    # Extract BiRefNet foreground cutout mask (~0.9s) for zero-VLM face-safe lettering, pop-out & color DOF!
                    if isinstance(self._image_provider, ComfyUIProvider) and self.cfg.comfyui.extract_fg_masks:
                        mask_dest = self.fg_masks_dir / f"{panel.id}_mask.png"
                        fg_mask = await self._image_provider.extract_foreground_mask(out_path, mask_dest)
                        if fg_mask:
                            panel.fg_mask_path = fg_mask
                    self.history.record(
                        panel.id,
                        out_path,
                        action="redraw" if panel.redraw_source_path else "generate",
                        provider=self._image_provider.name,
                        seed=panel.seed,
                        prompt=panel.prompt_danbooru if self._image_provider.prefers_danbooru_tags else (panel.prompt_natural or panel.prompt_danbooru),
                        references=[r.path for r in refs],
                    )
                except Exception as exc:
                    panel.status = "failed"
                    panel.error = str(exc)
                    self._progress(f"ERROR panel {panel.id}: {exc}")
                finally:
                    self.save_manifest(manifest)

        # Sequential per-page when include_prev_panel_ref or ComfyUI single-GPU visual-ref continuity is active
        sequential_mode = (
            isinstance(self._image_provider, ComfyUIProvider) and self.cfg.comfyui.enable_visual_reference
        )
        for page in sorted(manifest.pages, key=lambda p: p.page):
            if only_pages is not None and page.page not in only_pages:
                continue
            prev_p: PanelSpec | None = None
            batch_tasks = []
            for panel in page.panels:
                if only_panel_ids is not None and panel.id not in only_panel_ids:
                    prev_p = panel
                    continue
                if (
                    not force
                    and only_panel_ids is None
                    and panel.status in ("generated", "qa_passed")
                    and panel.image_path
                    and Path(panel.image_path).is_file()
                ):
                    prev_p = panel
                    continue
                if panel.include_prev_panel_ref or sequential_mode:
                    # Wait for pending tasks so earlier panels exist on disk first
                    if batch_tasks:
                        await asyncio.gather(*batch_tasks)
                        batch_tasks.clear()
                    await _run_one(panel, prev_p)
                else:
                    batch_tasks.append(asyncio.create_task(_run_one(panel, prev_p)))
                prev_p = panel
            if batch_tasks:
                await asyncio.gather(*batch_tasks)

    def validate(self, manifest: ProjectManifest) -> ValidationReport:
        """Run moss-manga-studio-style static pre-flight checks before burning GPU/API credits."""
        return validate_manifest(manifest)

    async def edit_target(
        self,
        manifest: ProjectManifest,
        target_id: str,
        instruction: str,
        *,
        denoise: float = 0.45,
        recompose: bool = True,
    ) -> dict[str, object]:
        """Targeted single-sentence natural-language retouch on a panel (`p1_2`) or full page (`page_01`).

        Archives every edit as a new render history version so you can compare or rollback anytime.
        """
        panel = manifest.get_panel(target_id)
        if panel is None:
            raise ValueError(f"Unknown panel target '{target_id}'. Available: {[p.id for p in manifest.all_panels()]}")
        if not panel.image_path or not Path(panel.image_path).is_file():
            raise FileNotFoundError(f"Panel '{target_id}' has no generated image yet to edit.")

        # Attach current panel as primary edit target + its ACTIVE character reference sheets (state-aware!)
        refs: list[ReferenceAttachment] = []
        for cid in panel.character_ids:
            ch = manifest.get_character(cid)
            if not ch:
                continue
            sv = (panel.character_states or {}).get(cid, "")
            ref_path = (
                ch.state_reference_paths.get(sv)
                if sv and ch.state_reference_paths.get(sv) and Path(ch.state_reference_paths[sv]).is_file()
                else ch.reference_sheet_path
            )
            if ref_path and Path(ref_path).is_file():
                refs.append(
                    ReferenceAttachment(
                        id=ch.reference_sheet_id or f"ref-{ch.id}",
                        path=ref_path,
                        role="character",
                        name=f"{ch.name} ({sv})" if sv else ch.name,
                        note=ch.state_variants.get(sv, ch.slots.signature_anchor) if sv else ch.slots.signature_anchor,
                    )
                )

        edit_prompt = (
            f"TARGETED SURGICAL MANGA RETOUCH on Image 1 (current panel artwork). "
            f"Apply ONLY this exact modification: {instruction}. "
            f"Keep the exact composition, camera angle, character identity, props, screens, visors, weapons, G-pen linework weight, "
            f"authentic halftone screentone/color style, and all unmentioned areas completely unchanged. "
            f"NEVER introduce or paint any new letters, words, English/Chinese labels, logos, runes-as-letters, speech bubbles, "
            f"Japanese katakana/SFX, panel borders, or watermarks onto screens, visors, blades, props, or backgrounds."
        )
        new_seed = (panel.seed * 48271 + 97) % (2**31 - 1) if panel.seed else 99991
        out_path = self.panels_dir / f"{panel.id}.png"
        req = ImageGenRequest(
            panel_id=f"{panel.id}_edit",
            prompt_natural=edit_prompt,
            prompt_danbooru=f"{panel.prompt_danbooru}, {instruction}",
            negative_prompt=panel.negative_prompt,
            width=panel.gen_size[0],
            height=panel.gen_size[1],
            aspect_ratio=panel.aspect_ratio,
            seed=new_seed,
            references=refs,
            source_image_path=panel.image_path,
            denoise=denoise,
            loras=list(manifest.style.loras),
            output_path=str(out_path),
            metadata={"workflow_mode": "edit"},
        )
        await self._image_provider.prepare_batch()
        try:
            produced = await self._call_image_provider(req)
            page_obj = next((pg for pg in manifest.pages if pg.page == panel.page), None)
            eff_cm = (page_obj.color_mode_override if page_obj and page_obj.color_mode_override else manifest.style.color_mode)
            if eff_cm == ColorMode.COLOR_TO_SCREENTONE:
                produced = convert_file_to_screentone(
                    produced, self.toned_dir / f"{panel.id}.png", preset=manifest.style.screentone_preset
                )
        finally:
            await self._image_provider.finish_batch()

        panel.image_path = produced
        panel.seed = new_seed
        panel.status = "generated"
        snap = self.history.record(
            panel.id,
            produced,
            action="edit",
            provider=self._image_provider.name,
            seed=new_seed,
            prompt=edit_prompt,
            edit_instruction=instruction,
            references=[r.path for r in refs],
        )
        self.save_manifest(manifest)
        if recompose:
            self.compose_and_export(manifest)
        return snap

    async def generate_whole_pages(self, manifest: ProjectManifest) -> None:
        """Whole-Page Layout-Guided Mode (inspired by MOSS-Image / Nano Banana full-page rendering).

        Generates a crisp wireframe layout blueprint per page, renders the entire page cohesively in one pass
        (with character & location reference sheets), then slices clean panels back into PanelSpec.image_path
        so crisp vector lettering & `manga-editor-desu` multi-layer export STILL work seamlessly!
        """
        from PIL import Image as PILImage

        style = manifest.style
        for page in sorted(manifest.pages, key=lambda p: p.page):
            bp_path = render_layout_blueprint(page, style, self.blueprints_dir / f"page_{page.page:02d}_blueprint.png")
            refs: list[ReferenceAttachment] = [
                ReferenceAttachment(
                    id=f"bp_p{page.page}",
                    path=bp_path,
                    role="source",
                    name=f"Page {page.page} panel layout blueprint",
                    note="follow the exact panel borders, panel positions, and reading order of this blueprint",
                )
            ]
            used_chars = []
            for p in page.panels:
                for cid in p.character_ids:
                    if cid not in used_chars:
                        used_chars.append(cid)
            for cid in used_chars:
                ch = manifest.get_character(cid)
                if ch and ch.reference_sheet_path and Path(ch.reference_sheet_path).is_file():
                    refs.append(
                        ReferenceAttachment(
                            id=ch.reference_sheet_id or f"ref-{ch.id}",
                            path=ch.reference_sheet_path,
                            role="character",
                            name=ch.name,
                            note=ch.slots.signature_anchor,
                        )
                    )
            if page.location_id:
                loc = manifest.get_location(page.location_id)
                if loc and loc.reference_sheet_paths.get("wide"):
                    refs.append(
                        ReferenceAttachment(
                            id=loc.reference_sheet_id or f"ref-{loc.id}",
                            path=loc.reference_sheet_paths["wide"],
                            role="background",
                            name=loc.name,
                        )
                    )

            panel_lines = [
                f"- Panel P{p.index_in_page} ({p.role.value}, camera={p.camera_angle}): {p.action_and_expression or p.beat_summary}"
                for p in page.panels
            ]
            whole_prompt = (
                f"Full-page professional manga page artwork following the exact polygon panel layout of Image 1. "
                f"{style.art_style}. {style.line_style}. Palette: {style.color_palette}.\n"
                f"Render EVERY numbered panel in Image 1 cohesively with unified lighting and ink lineweight:\n"
                + "\n".join(panel_lines)
                + "\nSTRICTLY NO speech bubbles, NO text, NO letters, NO panel numbers (remove the gray P1/P2 placeholder labels from Image 1)."
            )
            page_raw_out = self.panels_dir / f"whole_page_{page.page:02d}.png"
            for s_idx, spath in enumerate(style.style_reference_paths[:3], start=1):
                if spath and Path(spath).is_file():
                    refs.append(
                        ReferenceAttachment(
                            id=f"style_ref_{s_idx}",
                            path=spath,
                            role="style",
                            name=f"Target Artist/Style Sample #{s_idx}",
                            note="render full manga page strictly in this target artist/style aesthetic",
                        )
                    )
            whole_meta: dict[str, Any] = {"workflow_mode": "whole_page"}
            if (
                isinstance(self._image_provider, ComfyUIProvider)
                and self.cfg.comfyui.architecture == "moss_image"
                and self.cfg.comfyui.moss_use_json_layout
            ):
                whole_meta["moss_json_prompt"] = json.dumps(
                    compile_moss_whole_page_json_layout(
                        page,
                        manifest,
                        width=style.page_width,
                        height=style.page_height,
                    ),
                    ensure_ascii=False,
                )
            req = ImageGenRequest(
                panel_id=f"whole_p{page.page}",
                prompt_natural=whole_prompt,
                prompt_danbooru=whole_prompt,
                negative_prompt="text, speech bubbles, letters, numbers, watermark",
                width=style.page_width,
                height=style.page_height,
                aspect_ratio="2:3",
                seed=(page.page * 31337 + 77) % (2**31 - 1),
                references=refs,
                source_image_path=bp_path,
                denoise=0.88,
                loras=list(style.loras),
                output_path=str(page_raw_out),
                metadata=whole_meta,
            )
            self._progress(f"Generating whole layout-guided page {page.page} ({len(page.panels)} panels)")
            produced = await self._call_image_provider(req)
            if style.color_mode == ColorMode.COLOR_TO_SCREENTONE:
                produced = convert_file_to_screentone(
                    produced, self.toned_dir / f"whole_page_{page.page:02d}.png", preset=style.screentone_preset
                )
            self.history.record(
                f"page_{page.page:02d}",
                produced,
                action="generate",
                provider=self._image_provider.name,
                seed=req.seed,
                prompt=whole_prompt,
                references=[r.path for r in refs],
            )
            # Slice each panel bbox cleanly from the rendered full page so compositor & Desu layers stay intact
            full_img = PILImage.open(produced).convert("RGB").resize((style.page_width, style.page_height), PILImage.Resampling.LANCZOS)
            for p in page.panels:
                rx, ry, rw, rh = p.rect
                crop_out = self.panels_dir / f"{p.id}.png"
                full_img.crop((rx, ry, rx + rw, ry + rh)).save(crop_out)
                p.image_path = str(crop_out)
                p.status = "generated"
            self.save_manifest(manifest)

    def compose_and_export(self, manifest: ProjectManifest) -> tuple[list[str], str | None, str | None]:
        """Compose final PNG pages, bundle publication PDF, and export native `manga-editor-desu` `.zip` project."""
        self.ensure_dirs()
        # Record real active backend metadata so exports never hardcode stale models
        prov = self.cfg.active_image_provider
        manifest.metadata["active_image_provider"] = prov
        if prov == "nano_banana":
            manifest.metadata["active_image_model"] = self.cfg.nano_banana.model
            manifest.metadata["active_image_protocol"] = self.cfg.nano_banana.protocol
        elif prov == "comfyui":
            manifest.metadata["active_image_model"] = self.cfg.comfyui.unet_name or self.cfg.comfyui.checkpoint_name
            manifest.metadata["active_image_protocol"] = self.cfg.comfyui.architecture
        elif prov == "openai_compat":
            manifest.metadata["active_image_model"] = self.cfg.openai_image.model
            manifest.metadata["active_image_protocol"] = "openai_image"

        page_paths, pdf_path = compose_all_pages(manifest, self.pages_dir, export_pdf=True)
        desu_zip: str | None = None
        if self.cfg.desu.auto_export_project:
            zip_dest = self.export_dir / f"{manifest.project_id}_desu.zip"
            desu_zip = export_desu_project(
                manifest,
                zip_dest,
                config=self.cfg,
                embed_reference_sheets=self.cfg.desu.embed_reference_sheets,
            )
            self._progress(f"Exported native manga-editor-desu project: {desu_zip}")
        self.save_manifest(manifest)
        return page_paths, pdf_path, desu_zip

    async def optimize_lettering(
        self,
        manifest: ProjectManifest,
        *,
        only_panel_ids: set[str] | None = None,
        offline: bool = False,
    ) -> int:
        """Refine speech bubble/SFX placement (VLM vision-guided by default, or zero-API deterministic when `offline=True`)."""
        if offline:
            # Best-effort BiRefNet foreground mask population when ComfyUI is active so offline lettering avoids every face!
            if isinstance(self._image_provider, ComfyUIProvider) and self.cfg.comfyui.extract_fg_masks:
                for p in manifest.all_panels():
                    if only_panel_ids is not None and p.id not in only_panel_ids:
                        continue
                    if p.image_path and Path(p.image_path).is_file() and not (p.fg_mask_path and Path(p.fg_mask_path).is_file()):
                        fg_mask = await self._image_provider.extract_foreground_mask(
                            p.image_path, self.fg_masks_dir / f"{p.id}_mask.png"
                        )
                        if fg_mask:
                            p.fg_mask_path = fg_mask
            self._progress("[Lettering] Running zero-LLM offline deterministic lettering pass...")
            updated = optimize_manifest_lettering_offline(manifest, only_panel_ids=only_panel_ids)
            self.save_manifest(manifest)
            self._progress(f"[Lettering] Refined lettering offline on {updated} panel(s).")
            return updated
        llm = create_llm_provider(self.cfg)
        self._progress("[Lettering] Running VLM vision-guided face-safe bubble & tail placement...")
        updated = await optimize_manifest_lettering(llm, manifest, only_panel_ids=only_panel_ids)
        self.save_manifest(manifest)
        self._progress(f"[Lettering] Refined bubble coordinates on {updated} panel(s).")
        return updated

    def compile_project(
        self,
        manifest: ProjectManifest,
        *,
        export_queue: bool = False,
    ) -> dict[str, Any]:
        """Recompile dual-backend prompts, persist manifest, run static validation, and optionally export render queue."""
        self.ensure_dirs()
        NovelToMangaDirector.recompile_all_prompts(manifest)
        self.save_manifest(manifest)
        vrep = self.validate(manifest)
        result: dict[str, Any] = {
            "project_id": manifest.project_id,
            "panels": len(manifest.all_panels()),
            "validation": vrep.to_dict(),
        }
        if export_queue:
            queue = self.export_render_queue(manifest, stage="all")
            result["queue_path"] = str(self.queue_path.resolve())
            result["queue_summary"] = queue["summary"]
        return result

    async def run_qa_and_repair(self, manifest: ProjectManifest, *, max_rounds: int | None = None) -> None:
        """Run VLM editorial QA across composed pages with per-panel atomic anti-regression rollback,
        `panel.texts` restoration, adaptive `i2i_refine` -> `regenerate_t2i` escalation, and `negative_additions` injection.
        """
        rounds = self.cfg.max_qa_rounds if max_rounds is None else max_rounds
        if rounds <= 0:
            return
        llm = create_llm_provider(self.cfg)
        reviewer = EditorialQAReviewer(llm, pass_threshold=self.cfg.qa_pass_threshold)
        repaired_pages_last_round: set[int] = set()
        pre_repair_panel_snaps: dict[str, dict[str, Any]] = {}
        active_panel_version: dict[str, int] = {}
        failed_i2i_counts: dict[str, int] = {}
        panel_neg_additions: dict[str, list[str]] = {}

        def _merge_neg_additions(panel: PanelSpec, adds: list[str]) -> None:
            if not adds:
                return
            bucket = panel_neg_additions.setdefault(panel.id, [])
            for tok in adds:
                t = str(tok).strip()
                if t and t not in bucket:
                    bucket.append(t)
            panel.negative_prompt = _dedupe_tags(f"{panel.negative_prompt}, {', '.join(bucket)}")

        def _audit_per_panel_regressions(page, report) -> set[str]:
            """Compare every repaired panel on `page` against its pre-repair atomic snapshot; rollback ONLY regressed panels."""
            rolled_back: set[str] = set()
            for panel in page.panels:
                snap = pre_repair_panel_snaps.pop(panel.id, None)
                if snap is None:
                    continue
                prev_score = snap["qa_score"]
                new_score = panel.qa_score
                had_leak = bool(snap["had_text_leak"])
                new_leak = panel_has_text_leak(report, panel.id)
                score_regressed = (
                    prev_score is not None
                    and new_score is not None
                    and float(new_score) < float(prev_score) - 0.25
                )
                leak_introduced = (not had_leak) and new_leak
                if score_regressed or leak_introduced:
                    reason = (
                        f"new text_leak introduced ({prev_score} -> {new_score})"
                        if leak_introduced
                        else f"score dropped ({prev_score} -> {new_score})"
                    )
                    self._progress(
                        f"[QA Atomic Rollback] Panel {panel.id} regressed: {reason}; "
                        f"restoring v{int(snap['version']):03d} artwork & pre-repair lettering!"
                    )
                    if panel.image_path:
                        self.history.restore(panel.id, int(snap["version"]), panel.image_path)
                    panel.texts = copy.deepcopy(snap["texts"])
                    panel.qa_score = snap["qa_score"]
                    panel.qa_feedback = snap["qa_feedback"]
                    panel.status = snap["status"]
                    active_panel_version[panel.id] = int(snap["version"])
                    rolled_back.add(panel.id)
                    if snap.get("action") == "edit":
                        failed_i2i_counts[panel.id] = failed_i2i_counts.get(panel.id, 0) + 1
                else:
                    # Kept the repair; if an i2i_refine still failed to pass QA threshold or still has must issues, count it for escalation
                    still_must = any(i.panel_id == panel.id and i.severity == "must" for i in report.issues)
                    still_low = panel.qa_score is not None and float(panel.qa_score) < self.cfg.qa_pass_threshold
                    if snap.get("action") == "edit" and (still_must or still_low):
                        failed_i2i_counts[panel.id] = failed_i2i_counts.get(panel.id, 0) + 1
            return rolled_back

        for rno in range(1, rounds + 1):
            to_regen: set[str] = set()
            to_edit: list[tuple[str, str]] = []
            to_reletter: set[str] = set()
            all_passed = True
            rolled_back_this_round: set[str] = set()
            round_text_leaks: dict[str, bool] = {}

            for page in manifest.pages:
                self._progress(f"Editorial QA round {rno}: inspecting Page {page.page}")
                report = await reviewer.review_page(manifest, page, round_no=rno)
                manifest.qa_history.append(report)
                apply_qa_report_to_page(page, report, pass_threshold=self.cfg.qa_pass_threshold)

                rb_page = _audit_per_panel_regressions(page, report)
                rolled_back_this_round |= rb_page
                for p in page.panels:
                    round_text_leaks[p.id] = panel_has_text_leak(report, p.id)

                if not report.passed:
                    all_passed = False

                scheduled_for_page: set[str] = set()

                def _schedule_issue(panel: PanelSpec, iss) -> None:
                    _merge_neg_additions(panel, list(getattr(iss, "negative_additions", None) or []))
                    action = iss.repair_action
                    if action == "i2i_refine" and failed_i2i_counts.get(panel.id, 0) >= 1:
                        self._progress(
                            f"[QA Escalate] Panel {panel.id}: prior i2i_refine failed/regressed "
                            f"({failed_i2i_counts[panel.id]}x); escalating to regenerate_t2i!"
                        )
                        action = "regenerate_t2i"
                    if action == "adjust_bubble":
                        to_reletter.add(panel.id)
                    elif action == "i2i_refine" and panel.image_path and Path(panel.image_path).is_file():
                        to_edit.append((panel.id, iss.suggestion))
                    elif action == "regenerate_t2i":
                        if iss.suggestion and f"FIX: {iss.suggestion}" not in panel.action_and_expression:
                            panel.action_and_expression = f"{panel.action_and_expression}. FIX: {iss.suggestion}"
                        panel.seed = (panel.seed * 48271 + 31) % (2**31 - 1)
                        panel.status = "needs_fix"
                        to_regen.add(panel.id)

                for issue in report.issues:
                    panel = manifest.get_panel(issue.panel_id)
                    if panel is None:
                        continue
                    _merge_neg_additions(panel, list(getattr(issue, "negative_additions", None) or []))
                    if issue.severity != "must":
                        continue
                    scheduled_for_page.add(panel.id)
                    _schedule_issue(panel, issue)

                # Also close out any sub-threshold panel (`qa_score < qa_pass_threshold`) that has actionable feedback!
                for panel in page.panels:
                    if panel.id in scheduled_for_page:
                        continue
                    if panel.qa_score is not None and panel.qa_score < self.cfg.qa_pass_threshold:
                        all_passed = False
                        p_issues = [it for it in report.issues if it.panel_id == panel.id and it.suggestion]
                        if not p_issues:
                            continue
                        scheduled_for_page.add(panel.id)
                        _schedule_issue(panel, p_issues[0])

            self.save_manifest(manifest)
            if all_passed or (not to_regen and not to_edit and not to_reletter):
                if rolled_back_this_round:
                    self.compose_and_export(manifest)
                self._progress(f"Editorial QA round {rno}: passed or no further automated repairs required.")
                repaired_pages_last_round.clear()
                break

            edit_ids = {pid for pid, _ in to_edit if pid not in to_regen}
            touched_ids = set(to_regen) | edit_ids | set(to_reletter)
            repaired_pages_last_round = {
                p.page for p in manifest.all_panels() if p.id in touched_ids
            }

            # Capture per-panel atomic pre-repair snapshots (image version + texts + score + text_leak baseline)
            for pid in (set(to_regen) | edit_ids):
                panel = manifest.get_panel(pid)
                if panel is None:
                    continue
                hist = self.history.list_versions(pid)
                base_ver = active_panel_version.get(pid) or (int(hist[-1]["version"]) if hist else None)
                if base_ver is not None:
                    pre_repair_panel_snaps[pid] = {
                        "version": base_ver,
                        "qa_score": panel.qa_score,
                        "qa_feedback": panel.qa_feedback,
                        "status": panel.status,
                        "texts": copy.deepcopy(panel.texts),
                        "had_text_leak": bool(round_text_leaks.get(pid, False)),
                        "action": "regen" if pid in to_regen else "edit",
                    }

            if to_regen:
                NovelToMangaDirector.recompile_all_prompts(manifest)
                # Preserve all QA-injected negative_additions across prompt recompilation!
                for pid_neg, adds in panel_neg_additions.items():
                    p_obj = manifest.get_panel(pid_neg)
                    if p_obj is not None and adds:
                        p_obj.negative_prompt = _dedupe_tags(f"{p_obj.negative_prompt}, {', '.join(adds)}")
                await self._image_provider.prepare_batch()
                try:
                    await self.generate_panels(manifest, only_panel_ids=to_regen)
                finally:
                    await self._image_provider.finish_batch()
                for pid in to_regen:
                    active_panel_version.pop(pid, None)
                to_reletter |= to_regen

            for pid, instr in to_edit:
                if pid in to_regen:
                    continue
                self._progress(f"Editorial QA round {rno}: surgical retouch on {pid}: {instr[:100]}")
                try:
                    await self.edit_target(manifest, pid, instr, denoise=0.42, recompose=False)
                    active_panel_version.pop(pid, None)
                    to_reletter.add(pid)
                except Exception as exc:
                    self._progress(f"WARNING retouch failed for {pid}: {exc}")

            if to_reletter:
                await self.optimize_lettering(manifest, only_panel_ids=to_reletter)

            self.compose_and_export(manifest)

        # Final closure re-scoring on pages repaired in the very last QA round + per-panel atomic rollback!
        if repaired_pages_last_round:
            any_rolled_back = False
            for page in manifest.pages:
                if page.page not in repaired_pages_last_round:
                    continue
                self._progress(f"Editorial QA final verification: re-scoring repaired Page {page.page}")
                rep_final = await reviewer.review_page(manifest, page, round_no=rounds + 1)
                manifest.qa_history.append(rep_final)
                apply_qa_report_to_page(page, rep_final, pass_threshold=self.cfg.qa_pass_threshold)
                rb_final = _audit_per_panel_regressions(page, rep_final)
                if rb_final:
                    any_rolled_back = True
            self.save_manifest(manifest)
            if any_rolled_back:
                self.compose_and_export(manifest)

    async def run_novel2manga(
        self,
        story_text: str,
        *,
        style: StyleSpec,
        target_pages: int = 4,
        include_cover: bool = False,
        cover_full_color: bool = False,
        title: str = "",
        language: str = "zh",
        page_mode: str = "panel",
        run_qa: bool = True,
        plan_only: bool = False,
        reuse_bible_from: str | Path | ProjectManifest | None = None,
    ) -> ProjectManifest:
        """Full autonomous Novel-to-Manga workflow from raw prose to finished pages + Desu project."""
        llm = create_llm_provider(self.cfg)
        director = NovelToMangaDirector(llm)
        project_id = sanitize_slug(title or self.work_dir.name)

        prev_manifest: ProjectManifest | None = None
        reuse_src_str = ""
        if isinstance(reuse_bible_from, ProjectManifest):
            prev_manifest = reuse_bible_from
            reuse_src_str = prev_manifest.project_id
        elif reuse_bible_from is not None:
            p_prev = Path(reuse_bible_from)
            if p_prev.is_dir():
                p_prev = p_prev / "manifest.json"
            if not p_prev.is_file():
                raise FileNotFoundError(f"Previous chapter manifest for --reuse-bible not found: {p_prev}")
            prev_manifest = ProjectManifest.model_validate_json(p_prev.read_text(encoding="utf-8"))
            reuse_src_str = str(p_prev.resolve())

        self._progress(f"[Phase 1] Directing Novel-to-Manga storyboard ({target_pages} pages, style={style.preset}, mode={page_mode})")
        manifest = await director.build_manifest(
            story_text,
            project_id=project_id,
            style=style,
            target_pages=target_pages,
            include_cover=include_cover,
            cover_full_color=cover_full_color,
            title_override=title,
            language=language,
            reuse_bible_from=prev_manifest,
        )
        if prev_manifest is not None:
            copied_refs = self._adopt_inherited_reference_files(manifest)
            manifest.metadata["reused_bible_from"] = reuse_src_str
            NovelToMangaDirector.recompile_all_prompts(manifest)
            self._progress(
                f"[Reuse-Bible] Inherited bible from '{prev_manifest.project_id}' "
                f"(adopted {copied_refs} existing reference sheet(s) into {self.refs_dir})"
            )
        self.save_manifest(manifest)

        vrep = self.validate(manifest)
        if not vrep.ok:
            raise RuntimeError(f"Pre-flight validation failed before generation: {json.dumps(vrep.to_dict(), ensure_ascii=False)}")

        if plan_only:
            queue = self.export_render_queue(manifest, stage="all")
            self._progress(
                f"[Plan-Only] Exported render queue -> {self.queue_path} "
                f"({queue['summary']['pending']} pending job(s), ZERO cloud image calls)"
            )
            return manifest

        self._progress("[Phase 2] Generating visual reference sheets & manga artwork")
        await self._image_provider.prepare_batch()
        try:
            await self.generate_reference_sheets(manifest)
            if page_mode == "whole_page":
                await self.generate_whole_pages(manifest)
            else:
                await self.generate_panels(manifest)
        finally:
            await self._image_provider.finish_batch()

        self._progress("[Phase 3] Vision-guided face-safe lettering, page compositing, and Desu project export")
        try:
            await self.optimize_lettering(manifest)
        except Exception as exc:
            self._progress(f"WARNING vision lettering skipped ({exc}); falling back to offline BiRefNet face-safe lettering...")
            try:
                await self.optimize_lettering(manifest, offline=True)
            except Exception as exc2:
                self._progress(f"WARNING offline lettering fallback skipped: {exc2}")
        self.compose_and_export(manifest)

        if run_qa and self.cfg.max_qa_rounds > 0:
            self._progress("[Phase 4] Running VLM editorial QA & targeted repair loop")
            await self.run_qa_and_repair(manifest)
        return manifest

    async def run_manga2manga(
        self,
        source_pages: list[str | Path] | str | Path,
        *,
        target_style: StyleSpec,
        title: str = "Manga Redraw",
        source_reading_direction: ReadingDirection = ReadingDirection.RTL,
        target_language: str = "zh",
        preserve_original_text: bool = True,
        denoise: float = 0.68,
        redraw_mode: RedrawMode = RedrawMode.AUTO,
        source_domain: SourceDomain = SourceDomain.MANGA,
        pose_fidelity: str = "auto",
        genre_shift_note: str = "",
        repack_stills_per_page: int = 0,
        page_range: str | None = None,
        max_pages: int | None = None,
        split_spreads: bool = False,
        pdf_dpi: int = 180,
        segment_mode: str = "hybrid",
        layout_mode: RedrawLayoutMode | str = RedrawLayoutMode.PRESERVE,
        panels_per_page: int = 0,
        translate: bool = True,
        glossary: dict[str, str] | None = None,
        run_qa: bool = True,
        plan_only: bool = False,
    ) -> ProjectManifest:
        """Full autonomous Manga-to-Manga / Remaster / Colorize / 2D<->3D / Artist-Style / Repanel / Recompose workflow."""
        llm = create_llm_provider(self.cfg)
        director = MangaRedrawDirector(llm)
        project_id = sanitize_slug(title or self.work_dir.name)

        self.ensure_dirs()
        source_numbers: list[int] = []
        extracted_pages = extract_comic_pages(
            source_pages,
            self.work_dir / "source_pages",
            source_page_numbers=source_numbers,
            page_range=page_range,
            max_pages=max_pages,
            split_spreads=split_spreads,
            reading_direction=source_reading_direction,
            pdf_dpi=pdf_dpi,
        )
        if not extracted_pages:
            raise ValueError("No comic pages extracted from the provided input(s).")

        eff_layout = (
            layout_mode.value if isinstance(layout_mode, RedrawLayoutMode) else str(layout_mode)
        )
        self._progress(
            f"[Phase 1] Segmenting ({segment_mode}) & analyzing {len(extracted_pages)} extracted page(s) "
            f"(domain={source_domain.value}, mode={redraw_mode.value}, layout={eff_layout}, style={target_style.preset})"
        )
        manifest = await director.build_redraw_manifest(
            extracted_pages,
            source_page_numbers=source_numbers,
            work_dir=self.work_dir,
            project_id=project_id,
            title=title,
            target_style=target_style,
            source_reading_direction=source_reading_direction,
            target_language=target_language,
            preserve_original_text=preserve_original_text,
            denoise=denoise,
            redraw_mode=redraw_mode,
            source_domain=source_domain,
            pose_fidelity=pose_fidelity,
            genre_shift_note=genre_shift_note,
            repack_stills_per_page=repack_stills_per_page,
            segment_mode=segment_mode,
            layout_mode=layout_mode,
            panels_per_page=panels_per_page,
            translate=translate,
            glossary=glossary,
        )
        self.save_manifest(manifest)

        vrep = self.validate(manifest)
        if not vrep.ok:
            raise RuntimeError(f"Pre-flight validation failed before redraw generation: {json.dumps(vrep.to_dict(), ensure_ascii=False)}")

        if plan_only:
            queue = self.export_render_queue(manifest, stage="all")
            self._progress(
                f"[Plan-Only] Exported render queue -> {self.queue_path} "
                f"({queue['summary']['pending']} pending job(s), ZERO cloud image calls)"
            )
            return manifest

        self._progress("[Phase 2] Generating target-style reference sheets & panel redraws")
        await self._image_provider.prepare_batch()
        try:
            await self.generate_reference_sheets(manifest)
            await self.generate_panels(manifest)
        finally:
            await self._image_provider.finish_batch()

        self._progress("[Phase 3] Vision-guided face-safe lettering, page compositing, and Desu project export")
        try:
            await self.optimize_lettering(manifest)
        except Exception as exc:
            self._progress(f"WARNING vision lettering skipped ({exc}); falling back to offline BiRefNet face-safe lettering...")
            try:
                await self.optimize_lettering(manifest, offline=True)
            except Exception as exc2:
                self._progress(f"WARNING offline lettering fallback skipped: {exc2}")
        self.compose_and_export(manifest)

        if run_qa and self.cfg.max_qa_rounds > 0:
            self._progress("[Phase 4] Running VLM editorial QA & targeted repair loop")
            await self.run_qa_and_repair(manifest)
        return manifest
