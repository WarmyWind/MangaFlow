"""Unified Command Bus (Single Pydantic Schema -> Desktop GUI / MCP / CLI / OpenAI & Gemini Function Calling).

Every mutation updates the Single Source of Truth (`scene/page_XX.json`, `manifest.json`,
`workbench_meta.json`, `history/`) and broadcasts real-time WebSocket sync events to any
connected native Desktop window so AI and human creators co-edit seamlessly.
"""

from __future__ import annotations

import asyncio
import base64
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal

import aiohttp
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from . import WORKSPACE_ROOT
from .animatic import build_animatic_timeline
from .animatic_video import (
    auto_populate_living_panels,
    compute_page_audio_waveform,
    get_animatic_living_panels,
    get_animatic_voice_cast,
    get_gflow_status,
    list_animatic_clips,
    set_animatic_living_panel,
    set_animatic_voice_cast,
    upgrade_beat_gflow_video,
)
from .bgm_studio import (
    compute_page_ambient_palette,
    compute_project_studio_telemetry,
    export_project_share_poster,
    list_bgm_presets,
)
from .living_layers import ensure_panel_25d_layers
from .sfx_studio import list_comic_sfx_presets
from .style_lock import (
    audit_project_style_coherence,
    get_project_style_lock,
    harmonize_project_scene_tone,
    update_project_style_lock,
)
from .style_template_library import (
    apply_style_template_to_project,
    clone_style_template,
    create_style_template,
    delete_style_template,
    get_style_template,
    list_style_templates,
    save_style_template_from_project,
    update_style_template,
)
from .character_templates import (
    apply_template_to_project,
    create_character_template,
    get_character_template,
    search_character_templates,
    update_character_template,
)
from .continuity_engine import lint_and_suggest_drift_clean
from .doctor import run_studio_doctor
from .event_bus import WorkbenchEventHub, probe_live_daemon
from .job_manager import WorkbenchJobManager
from .localization import (
    get_project_localization_status,
    localize_project_pages,
    set_project_active_language,
    update_bubble_translation,
)
from .lora_hub import LoraDownloadManager, make_ssl_context, recommend_loras
from .models_catalog import (
    fetch_comfyui_catalog,
    get_backend_capabilities,
    get_style_presets_catalog,
)
from .panel_ops import BG_DEDETAIL_PARAM_KEYS, apply_panel_bg_dedetail, execute_panel_operation
from .pipeline_steps import (
    get_pipeline_status,
    run_bg_dedetail_postprocess,
    run_step_adaptation_outline,
    run_step_bible_extract,
    run_step_continuity_audit,
    run_step_export,
    run_step_postprocess,
    run_step_prompts_compile,
    run_step_qa_validate,
    run_step_ref_generate,
    run_step_storyboard_plan,
    update_storyboard_page,
)
from .pro_presets import apply_pro_preset_to_project, list_comic_redraw_modes, list_director_chips, list_pro_presets
from .project_service import (
    _read_json,
    _resolve_project_dir,
    apply_director_chips_to_panel,
    compare_panel_versions,
    compose_project_artifacts,
    create_project,
    export_project_collector_bundle,
    export_project_publishing_suite,
    extract_panel_generation_params,
    get_project_config,
    get_project_detail,
    get_project_source_pages_info,
    list_all_projects,
    load_workbench_meta,
    reletter_project_offline,
    rollback_panel_version,
    save_workbench_panel_params,
    update_project_config,
)
from .scene_store import (
    add_bubble,
    add_page_sticker,
    apply_layout_template_to_page,
    apply_project_lettering_font,
    apply_smart_bubbles_to_page,
    delete_bubble,
    delete_page_sticker,
    load_page_scene,
    make_page_snapshot,
    make_panel_snapshot,
    move_bubble,
    rebuild_scene_from_manifest,
    set_panel_fx,
    swap_page_panels,
    update_bubble,
    update_page_style,
)
from .upload_service import inspect_comic_source, resolve_source_path
from .visual_fx import list_sfx_and_fx_presets
from .visual_qa_agent import (
    inspect_page_visual_consistency,
    inspect_panel_visual_consistency,
    inspect_project_visual_consistency,
    repair_page_defects,
    repair_panel_defects,
)
from .vram_manager import (
    get_vram_status,
    release_vram,
    set_vram_policy,
)
from .workflow_protocol import (
    build_next_hil_gate_hint,
    build_workflow_guide,
    load_project_workflow_gates,
    update_project_workflow_gates,
)

ComfyArchitecture = Literal["anima", "moss_image", "sdxl", "flux", "custom"]


# ============================================================================
# 1. Strongly-Typed Pydantic v2 Command Input Schemas (22 Commands)
# ============================================================================

class LoraSpec(BaseModel):
    name: str = Field(..., description="Exact ComfyUI LoRA filename, e.g. 'Anima\\画风\\azur_lane_style.safetensors'")
    strength: float = Field(0.65, ge=-2.0, le=2.0, description="LoRA weight strength (-2.0 to 2.0)")
    enabled: bool = Field(True, description="Whether this LoRA is active")


class ProjectListArgs(BaseModel):
    limit: int = Field(50, ge=1, le=200, description="Maximum number of projects to return")


class ProjectOpenArgs(BaseModel):
    project_id: str = Field(..., description="Project directory ID under mangaflow_outputs")
    page: int = Field(1, ge=1, description="Page number to open in desktop canvas (1-based)")


class ProjectCreateArgs(BaseModel):
    title: str = Field(..., description="Project title")
    project_id: str = Field("", description="Optional custom project directory ID")
    mode: Literal["novel2manga", "manga2manga"] = Field("novel2manga")
    language: str = Field("zh")
    source_path: str = Field("", description="Optional local novel/comic file path")
    source_story: str = Field("", description="Optional initial script or novel text")
    style_preset: str = Field("monochrome_seinen", description="Style preset ID")
    style_template_id: str = Field("", description="Optional Style Template ID (built-in or custom) to auto-hydrate style, 3-track prompts, engine/LoRAs & fonts")
    provider: Literal["comfyui", "external_api"] = Field("comfyui")
    architecture: ComfyArchitecture = Field("moss_image", description="Default ComfyUI architecture")
    model: str = Field("", description="Default model/UNET filename")
    characters: list[dict[str, Any]] = Field(default_factory=list, description="Initial character bible list")
    locations: list[dict[str, Any]] = Field(default_factory=list, description="Initial location bible list")
    workflow_gates: dict[str, Any] | None = Field(
        None,
        description="Optional HIL confirmation gate settings: {auto_approve: bool, pause_at_gates: string[]}. Omit for backward-compatible auto_approve=True.",
    )


class ProjectGetConfigArgs(BaseModel):
    project_id: str = Field(..., description="Project directory ID")


class ProjectUpdateConfigArgs(BaseModel):
    project_id: str = Field(..., description="Project directory ID")
    title: str | None = None
    language: str | None = None
    script: dict[str, Any] | None = Field(None, description="Script fields: source_path, source_story, cursor_char_offset, cursor_chapter")
    style: dict[str, Any] | None = Field(None, description="Style preset & composition overrides")
    characters: list[dict[str, Any]] | None = Field(None, description="Updated character visual bible list")
    locations: list[dict[str, Any]] | None = Field(None, description="Updated location visual bible list")
    generation_defaults: dict[str, Any] | None = Field(None, description="Default engine/architecture/model/steps/cfg/MOSS CharRef settings")
    recompile_prompts: bool = Field(False, description="Recompile prompts across project panels after saving")


class ProjectContinuePagesArgs(BaseModel):
    project_id: str = Field(..., description="Project directory ID")
    pages_to_add: int = Field(2, ge=1, le=20, description="How many pages to continue generating in this batch")
    continue_mode: Literal["auto", "render_pending", "append"] = Field("auto", description="'auto' renders pending planned pages first, then appends new pages from script cursor")
    story_excerpt: str = Field("", description="Optional custom script excerpt for newly appended pages")
    overrides: dict[str, Any] | None = Field(None, description="Optional one-off generation parameter overrides")
    save_overrides_as_default: bool = Field(False, description="Persist overrides back as the project's default config")
    auto_visual_qa: bool = Field(False, description="Run deterministic 4-domain Visual QA automatically after each rendered panel")
    auto_approve: bool = Field(False, description="Set True ONLY if the user explicitly opted out of confirmation gates ('无需确认'/'全自动'/'一键直出').")
    user_confirmed: bool = Field(False, description="Set True after the user has confirmed the prerequisite references/style gate(s) before batch rendering.")


class PageRegenerateArgs(BaseModel):
    project_id: str = Field(..., description="Project directory ID")
    pages: list[int] = Field(..., min_length=1, description="1-based page numbers to regenerate, e.g. [2, 3]")
    overrides: dict[str, Any] | None = Field(None, description="Optional one-off generation parameter overrides")
    save_overrides_as_default: bool = Field(False, description="Persist overrides back as the project's default config")
    recompile_prompts: bool = Field(False, description="Recompile prompts from latest project bible before regenerating")
    randomize_seed: bool = Field(True, description="Use fresh seeds when regenerating selected pages")
    auto_visual_qa: bool = Field(False, description="Run deterministic 4-domain Visual QA automatically after each rendered panel")


class NovelToMangaArgs(BaseModel):
    title: str = Field(..., description="Manga title")
    source_path: str = Field("", description="Local path to reference novel (.txt / .md)")
    story: str = Field("", description="Inline novel/story text if source_path is omitted")
    chapter: int | None = Field(None, ge=1, description="Optional 1-based chapter index to adapt")
    pages: int = Field(2, ge=1, le=20, description="Number of manga pages to generate")
    cover: bool = Field(False, description="Include chapter cover splash page")
    cover_full_color: bool = Field(False, description="Render cover page in full color")
    style: str = Field("monochrome_seinen", description="MangaFlow style preset ID (see catalog_models)")
    style_template_id: str = Field("", description="Optional Style Template ID (see style_template_list) to auto-hydrate 3-track prompts, model/LoRAs & fonts")
    enable_pop_out: bool | None = Field(None, description="Optional subject frame-break ('主体破框张力') toggle")
    bg_focus_strength: float | None = Field(None, ge=0.0, le=1.0, description="Optional color manga background blur focus strength (0..1)")
    style_overrides: dict[str, Any] | None = Field(None, description="Optional additional MangaFlow style overrides")
    provider: Literal["comfyui", "external_api"] = Field("comfyui", description="Image backend")
    architecture: ComfyArchitecture = Field("anima", description="ComfyUI architecture: anima | moss_image | sdxl | flux | custom")
    model: str = Field("", description="Model / UNET / Checkpoint name")
    loras: list[LoraSpec] = Field(default_factory=list, description="Optional stacked LoRAs for ComfyUI")
    steps: int = Field(28, ge=1, le=100)
    cfg: float = Field(4.5, ge=0.5, le=30.0)
    sampler_name: str = Field("er_sde")
    scheduler: str = Field("simple")
    planner_mode: Literal["auto", "offline", "llm"] = Field("auto")
    api_type: Literal["nano_banana", "openai_compat"] = Field("nano_banana")
    base_url: str = Field("", description="Optional external API base URL")
    api_key: str = Field("", description="Optional external API key")
    auto_visual_qa: bool = Field(False, description="Run deterministic 4-domain Visual QA automatically after each rendered panel")
    auto_approve: bool = Field(False, description="Set True ONLY if the user explicitly opted out of confirmation gates ('无需确认'/'全自动'/'一键直出').")
    user_confirmed: bool = Field(False, description="Set True after the user has confirmed Gate 1+2 (scope, pages, recommended style preset, model & LoRAs).")
    workflow_gates: dict[str, Any] | None = Field(
        None,
        description="Optional HIL confirmation gate settings: {auto_approve: bool, pause_at_gates: string[]}. Omit for backward-compatible full auto-run.",
    )


class ComicToMangaArgs(BaseModel):
    title: str = Field(..., description="Redrawn manga title")
    inputs: list[str] = Field(..., min_length=1, description="Local file/dir paths to reference comic (PDF/MOBI/CBZ/EPUB/images)")
    pages: int = Field(2, ge=1, le=40, description="Max pages to redraw")
    page_start: int | None = Field(None, ge=1, description="Optional 1-based start page for multi-chapter PDF/MOBI slicing")
    page_end: int | None = Field(None, ge=1, description="Optional 1-based end page (inclusive) for multi-chapter slicing")
    page_range: str | None = Field(None, description="Optional explicit page range string such as '1-13'")
    fidelity: float | None = Field(None, ge=0.0, le=1.0, description="Optional source faithfulness slider (1.0=faithful, 0.0=bold director restaging)")
    redraw_mode: Literal[
        "webcomic_to_anime_color",
        "bw_to_full_color",
        "bw_remaster_hd",
        "style_transfer_2d",
        "auto",
        "colorize",
        "remaster",
        "monochrome_ink",
        "3d_to_2d",
        "2d_to_3d",
        "artist_style",
        "genre_shift",
    ] = Field("webcomic_to_anime_color")
    redraw_layout_mode: Literal["preserve", "repanel", "recompose"] = Field("preserve")
    panels_per_page: int = Field(4, ge=1, le=5, description="每页拼入的画格数，适用于 repanel 和 recompose")
    style: str = Field("full_color_anime", description="Target MangaFlow style preset ID")
    style_template_id: str = Field("", description="Optional Style Template ID (see style_template_list) to auto-hydrate 3-track prompts, model/LoRAs & fonts")
    enable_pop_out: bool | None = Field(None, description="Optional subject frame-break ('主体破框张力') toggle")
    bg_focus_strength: float | None = Field(None, ge=0.0, le=1.0, description="Optional color manga background blur focus strength (0..1)")
    style_overrides: dict[str, Any] | None = Field(None, description="Optional additional MangaFlow style overrides")
    style_reference_paths: list[str] = Field(default_factory=list, description="Optional 1-3 style reference image paths")
    provider: Literal["comfyui", "external_api"] = Field("comfyui")
    architecture: ComfyArchitecture = Field("anima", description="ComfyUI architecture: anima | moss_image | sdxl | flux | custom")
    model: str = Field("")
    loras: list[LoraSpec] = Field(default_factory=list)
    steps: int = Field(28, ge=1, le=100)
    cfg: float = Field(4.5, ge=0.5, le=30.0)
    denoise: float = Field(0.65, ge=0.05, le=1.0)
    planner_mode: Literal["auto", "offline", "llm"] = Field("auto")
    auto_visual_qa: bool = Field(False, description="Run deterministic 4-domain Visual QA automatically after each rendered panel")
    auto_approve: bool = Field(False, description="Set True ONLY if the user explicitly opted out of confirmation gates ('无需确认'/'全自动'/'一键直出').")
    user_confirmed: bool = Field(False, description="Set True after the user has confirmed Gate 1+2 (page range, redraw mode, style preset, model & LoRAs).")
    workflow_gates: dict[str, Any] | None = Field(
        None,
        description="Optional HIL confirmation gate settings: {auto_approve: bool, pause_at_gates: string[]}. Omit for backward-compatible full auto-run.",
    )


class JobStatusArgs(BaseModel):
    job_id: str | None = Field(None, description="Specific job ID (omit to list recent jobs)")


class JobCancelArgs(BaseModel):
    job_id: str = Field(..., description="Running job ID to cancel")


class PanelGetParamsArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    panel_id: str = Field(..., description="Panel ID (e.g. 'p1_1')")


class PanelUpdateParamsArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    panel_id: str = Field(..., description="Panel ID (e.g. 'p1_1')")
    provider: Literal["comfyui", "external_api"] | None = None
    architecture: ComfyArchitecture | None = None
    model: str | None = None
    clip_name: str | None = None
    clip_device: Literal["default", "cpu"] | None = None
    vae_name: str | None = None
    vae_tiled: bool | None = None
    loras: list[LoraSpec] | None = None
    steps: int | None = Field(None, ge=1, le=100)
    cfg: float | None = Field(None, ge=0.5, le=30.0)
    sampler_name: str | None = None
    scheduler: str | None = None
    seed: int | None = None
    width: int | None = Field(None, ge=256, le=2048)
    height: int | None = Field(None, ge=256, le=2048)
    denoise: float | None = Field(None, ge=0.05, le=1.0)
    prompt_natural: str | None = None
    prompt_danbooru: str | None = None
    negative_prompt: str | None = None
    enable_pop_out: bool | None = None
    bg_focus_strength: float | None = Field(None, ge=0.0, le=1.0)
    style_overrides: dict[str, Any] | None = None
    bg_dedetail_enabled: bool | None = None
    bg_dedetail_denoise: float | None = Field(None, ge=0.05, le=0.95)
    bg_dedetail_tweaker_lora: str | None = None
    bg_dedetail_tweaker_strength: float | None = Field(None, ge=-2.0, le=2.0)
    bg_dedetail_style_lora: str | None = None
    bg_dedetail_style_strength: float | None = Field(None, ge=-2.0, le=2.0)
    bg_dedetail_fg_expand: int | None = Field(None, ge=0, le=64)
    bg_dedetail_feather: float | None = Field(None, ge=0.0, le=48.0)
    bg_dedetail_steps: int | None = Field(None, ge=4, le=60)
    bg_dedetail_cfg: float | None = Field(None, ge=0.5, le=15.0)
    bg_dedetail_prompt: str | None = None


class PanelRegenerateArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    panel_id: str = Field(..., description="Panel ID (e.g. 'p1_1')")
    mode: Literal["t2i", "i2i"] = Field("t2i", description="'t2i' fresh generation or 'i2i' refine existing artwork")
    edit_instruction: str = Field("", description="Optional natural-language localized edit instruction")
    provider: Literal["comfyui", "external_api"] | None = None
    architecture: ComfyArchitecture | None = None
    model: str | None = None
    clip_name: str | None = None
    clip_device: Literal["default", "cpu"] | None = None
    vae_name: str | None = None
    vae_tiled: bool | None = None
    loras: list[LoraSpec] | None = None
    steps: int | None = Field(None, ge=1, le=100)
    cfg: float | None = Field(None, ge=0.5, le=30.0)
    sampler_name: str | None = None
    scheduler: str | None = None
    seed: int | None = None
    width: int | None = Field(None, ge=256, le=2048)
    height: int | None = Field(None, ge=256, le=2048)
    denoise: float | None = Field(None, ge=0.05, le=1.0)
    prompt_natural: str | None = None
    prompt_danbooru: str | None = None
    negative_prompt: str | None = None
    api_type: Literal["nano_banana", "openai_compat"] | None = None
    base_url: str | None = None
    api_key: str | None = None


class PanelInpaintArgs(BaseModel):
    project_id: str | None = Field(None, description="Project ID (optional when target_kind='standalone')")
    panel_id: str | None = Field(None, description="Panel ID (e.g. 'p1_1'; optional when target_id or standalone used)")
    target_kind: Literal["panel", "character_ref", "location_ref", "page", "standalone"] = Field(
        "panel", description="Target image category: panel, character_ref, location_ref, page, or standalone arbitrary image"
    )
    target_id: str | None = Field(None, description="Target identifier (panel_id, char_id, loc_id, or page number)")
    source_image_path: str | None = Field(None, description="Local path to arbitrary source image (for standalone or custom base)")
    source_image_data_url: str | None = Field(None, description="Base64 data URL of source image")
    prompt: str = Field(..., description="What to draw inside the masked region")
    edit_instruction: str = Field("", description="Optional concise localized modification instruction")
    negative_prompt: str = Field("", description="Negative prompt exclusions")
    mask_path: str | None = Field(None, description="Local path to black/white mask PNG (white=edit region)")
    mask_data_url: str | None = Field(None, description="Base64 data URL of black/white mask PNG")
    bbox: list[float] | None = Field(
        None,
        min_length=4,
        max_length=4,
        description="AI-friendly edit box [x0, y0, x1, y1]: normalized (0..1) if all <= 1.0, else pixels",
    )
    denoise: float = Field(0.72, ge=0.05, le=1.0)
    feather_radius: int = Field(8, ge=0, le=40)
    mask_expand: int = Field(8, ge=0, le=64, description="ComfyUI GrowMask expand pixels (0 disables GrowMask)")
    inpaint_crop_only: bool = Field(False, description="Crop around masked bbox for high-detail generation and paste back seamlessly")
    crop_padding: int = Field(64, ge=0, le=256, description="Context padding pixels around mask bbox when inpaint_crop_only=True")
    keep_original_size: bool = Field(False, description="Align generation size to original image resolution")
    provider: Literal["comfyui", "external_api"] | None = None
    architecture: ComfyArchitecture | None = None
    model: str | None = None
    clip_name: str | None = None
    clip_device: Literal["default", "cpu"] | None = None
    vae_name: str | None = None
    vae_tiled: bool | None = None
    loras: list[LoraSpec] | None = None
    steps: int | None = Field(None, ge=1, le=100)
    cfg: float | None = Field(None, ge=0.5, le=30.0)
    sampler_name: str | None = None
    scheduler: str | None = None
    seed: int | None = None
    width: int | None = Field(None, ge=256, le=2048)
    height: int | None = Field(None, ge=256, le=2048)
    api_type: Literal["nano_banana", "openai_compat"] | None = None
    base_url: str | None = None
    api_key: str | None = None


class PanelRollbackArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    panel_id: str = Field(..., description="Panel ID")
    version: int = Field(..., ge=1, description="1-based archived version number")


class PanelBgDedetailArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    panel_id: str = Field(..., description="Panel ID (e.g. 'p1_1')")
    bg_dedetail_denoise: float | None = Field(None, ge=0.05, le=0.95, description="Background-only repaint denoise strength (default 0.68)")
    bg_dedetail_tweaker_lora: str | None = Field(None, description="Optional negative-weight Detail Tweaker LoRA filename")
    bg_dedetail_tweaker_strength: float | None = Field(None, ge=-2.0, le=2.0, description="Detail Tweaker LoRA strength (default -0.95)")
    bg_dedetail_style_lora: str | None = Field(None, description="Optional painterly background LoRA filename")
    bg_dedetail_style_strength: float | None = Field(None, ge=-2.0, le=2.0, description="Painterly background LoRA strength (default 0.50)")
    bg_dedetail_fg_expand: int | None = Field(None, ge=0, le=64, description="Foreground protection GrowMask expand pixels (default 8)")
    bg_dedetail_feather: float | None = Field(None, ge=0.0, le=48.0, description="Foreground/background alpha Gaussian feather radius (default 6.0)")
    bg_dedetail_steps: int | None = Field(None, ge=4, le=60, description="MOSS-Image Pass 2 steps (default 18)")
    bg_dedetail_cfg: float | None = Field(None, ge=0.5, le=15.0, description="MOSS-Image Pass 2 CFG scale (default 2.4)")
    bg_dedetail_prompt: str | None = Field(None, description="Optional custom minimalist hand-painted background prompt")


class PanelVisualQaArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    panel_id: str = Field(..., description="Panel ID (e.g. 'p21_1')")
    vlm_config: dict[str, Any] | None = Field(None, description="Optional Vision LLM config ({provider, base_url, api_key, vision_model}) for full-scope 4-domain critic inspection")
    character_regions: dict[str, list[float]] | None = Field(None, description="Optional per-character normalized face/head bboxes {char_id: [x0,y0,x1,y1]}")
    body_zones: dict[str, dict[str, list[float]]] | None = Field(None, description="Optional full-body cybernetic/mechanical zones {char_id: {'neck': [...], 'joints': [...], 'hands': [...]}}")
    prev_panel_id: str | None = Field(None, description="Optional previous same-scene panel ID for cross-panel scene/lighting continuity comparison")
    audit_scope: Literal["full", "face", "body", "scene"] = Field("full", description="Audit scope: 'full' (face + body/cybernetics + costume + scene), 'face', 'body', or 'scene'")
    persist_qa: bool = Field(True, description="Persist qa_score, domain_scores, and defects to manifest.json and workbench_meta.json")


class PageVisualQaArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    page: int = Field(1, ge=1, description="1-based page number to audit across all panels & cross-panel scene continuity")
    vlm_config: dict[str, Any] | None = Field(None, description="Optional Vision LLM config for full-scope 4-domain critic inspection")
    panel_character_regions: dict[str, dict[str, list[float]]] | None = Field(None, description="Optional per-panel face regions {panel_id: {char_id: [x0,y0,x1,y1]}}")
    panel_body_zones: dict[str, dict[str, dict[str, list[float]]]] | None = Field(None, description="Optional per-panel body/cybernetic zones {panel_id: {char_id: {'neck': [...], 'joints': [...]}}}")
    audit_scope: Literal["full", "face", "body", "scene"] = Field("full")
    persist_qa: bool = Field(True)


class PanelAutoRepairArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    panel_id: str = Field(..., description="Panel ID (e.g. 'p21_1')")
    defects: list[dict[str, Any]] | None = Field(None, description="Optional explicit VisualDefect dicts from external Vision Agent (omit to auto-detect via VLM/deterministic checks)")
    vlm_config: dict[str, Any] | None = Field(None, description="Optional Vision LLM config for before/after verification")
    character_regions: dict[str, list[float]] | None = Field(None, description="Optional per-character normalized face bboxes {char_id: [x0,y0,x1,y1]}")
    body_zones: dict[str, dict[str, list[float]]] | None = Field(None, description="Optional per-character full-body cybernetic zones {char_id: {'neck': [...], 'joints': [...], 'hands': [...]}}")
    prev_panel_id: str | None = Field(None, description="Optional previous same-scene panel ID")
    audit_scope: Literal["full", "face", "body", "scene"] = Field("full")
    max_rounds: int = Field(2, ge=1, le=3, description="Maximum autonomous repair rounds")
    min_severity: Literal["low", "medium", "high"] = Field("medium", description="Minimum defect severity to auto-repair")
    auto_rollback_on_regression: bool = Field(True, description="Automatically rollback to best archived version if post-repair QA score regresses")
    seed: int = Field(-1, description="Optional deterministic base seed (-1 for random)")


class CanvasGetStateArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    page: int = Field(1, ge=1, description="1-based page number")


class BubbleAddArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    page: int = Field(1, ge=1)
    panel_id: str | None = Field(None, description="Target panel ID (defaults to first panel on page)")
    text: str = Field(..., description="Dialogue, narration, or SFX text")
    kind: Literal["speech", "shout", "thought", "whisper", "narration", "system_ui", "sfx", "title"] = Field("speech")
    speaker: str = Field("", description="Optional speaker name")
    pos_x: float | None = Field(None, ge=0.0, le=1.0, description="Panel-normalized center X (0..1)")
    pos_y: float | None = Field(None, ge=0.0, le=1.0, description="Panel-normalized center Y (0..1)")
    x: float | None = Field(None, description="Canvas pixel center X (overrides pos_x)")
    y: float | None = Field(None, description="Canvas pixel center Y (overrides pos_y)")
    width: float | None = Field(None, ge=40.0)
    height: float | None = Field(None, ge=32.0)
    font_size: int | None = Field(None, ge=10, le=240)
    font_family: str | None = None
    orientation: Literal["vertical", "horizontal"] | None = None
    inverted: bool = Field(False, description="True for black fill with white text")
    rotation: float = Field(0.0)
    tail_target: list[float] | None = Field(None, min_length=2, max_length=2, description="Panel-normalized tail target [nx, ny]")
    sfx_style: Literal["impact_red", "gold_shock", "ice_tremble", "ink_brush", "neon_pop", "soft_heart"] | None = Field(
        None, description="Expressive SFX art typography style preset ID"
    )
    sfx_outline_color: str | None = Field(None, description="Optional custom hex stroke color for SFX art typography")
    sfx_shadow: bool | None = Field(None, description="Enable/disable comic drop shadow for SFX art typography")
    sfx_scale_y: float | None = Field(None, ge=0.7, le=1.8, description="Vertical stretch scale for dramatic SFX lettering")


class BubbleUpdateArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    page: int = Field(1, ge=1)
    bubble_id: str = Field(..., description="Bubble ID from canvas_get_state or bubble_add")
    text: str | None = None
    kind: Literal["speech", "shout", "thought", "whisper", "narration", "system_ui", "sfx", "title"] | None = None
    speaker: str | None = None
    font_size: int | None = Field(None, ge=10, le=240)
    font_family: str | None = None
    orientation: Literal["vertical", "horizontal"] | None = None
    inverted: bool | None = None
    fill: str | None = None
    stroke: str | None = None
    stroke_width: float | None = Field(None, ge=0.0, le=24.0)
    rotation: float | None = None
    tail_dir: Literal["tl", "t", "tr", "l", "r", "bl", "b", "br", "none"] | None = Field(
        None, description="8-way speech bubble tail direction or 'none'"
    )
    tail_target: list[float] | None = Field(None, min_length=2, max_length=2)
    sfx_style: Literal["impact_red", "gold_shock", "ice_tremble", "ink_brush", "neon_pop", "soft_heart"] | None = Field(
        None, description="Expressive SFX art typography style preset ID"
    )
    sfx_outline_color: str | None = Field(None, description="Optional custom hex stroke color for SFX art typography")
    sfx_shadow: bool | None = Field(None, description="Enable/disable comic drop shadow for SFX art typography")
    sfx_scale_y: float | None = Field(None, ge=0.7, le=1.8, description="Vertical stretch scale for dramatic SFX lettering")


class BubbleMoveArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    page: int = Field(1, ge=1)
    bubble_id: str = Field(..., description="Bubble ID")
    x: float | None = Field(None, description="New canvas pixel center X")
    y: float | None = Field(None, description="New canvas pixel center Y")
    pos_x: float | None = Field(None, ge=0.0, le=1.0, description="New panel-normalized X (0..1)")
    pos_y: float | None = Field(None, ge=0.0, le=1.0, description="New panel-normalized Y (0..1)")
    width: float | None = Field(None, ge=40.0)
    height: float | None = Field(None, ge=32.0)


class BubbleDeleteArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    page: int = Field(1, ge=1)
    bubble_id: str = Field(..., description="Bubble ID to delete")


class PageReletterArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")


class ProjectSetLetteringFontArgs(BaseModel):
    project_id: str = Field(..., description="Project directory ID")
    speech_font: str = Field("", description="Font ID or CSS family for speech/thought/whisper bubbles (e.g. 'chill_round')")
    narration_font: str = Field("", description="Font ID or CSS family for narration caption boxes (e.g. 'lxgw_wenkai')")
    sfx_font: str = Field("", description="Font ID or CSS family for shout/SFX/title lettering (e.g. 'smiley_sans')")
    font_family: str = Field("", description="Optional single font ID or CSS family applied to all bubble types when per-kind fonts are omitted")
    scope: Literal["project", "page"] = Field("project", description="'project' to apply across all pages or 'page' for a single page")
    page: int | None = Field(None, ge=1, description="1-based page number (required when scope='page')")
    recompose: bool = Field(True, description="Immediately re-render composed page PNGs and PDF with the updated fonts")


class PageComposeArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")


class PageExportPdfArgs(BaseModel):
    allow_draft: bool = Field(False, description="Allow missing artwork in a separate draft export")
    project_id: str = Field(..., description="Project ID")
    language: Literal["zh", "en", "ja", "ko"] | None = Field(None, description="Optional target language edition to export")


class PageSnapshotArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    page: int = Field(1, ge=1)
    include_base64: bool = Field(False, description="Include base64-encoded PNG image data for vision models")
    max_width: int = Field(960, ge=240, le=1600)


class PanelSnapshotArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    panel_id: str = Field(..., description="Panel ID")
    include_base64: bool = Field(False, description="Include base64-encoded PNG image data")


class CatalogModelsArgs(BaseModel):
    comfy_url: str | None = Field(None, description="Optional override ComfyUI URL")


class PipelineStatusArgs(BaseModel):
    project_id: str = Field(..., description="Project ID to inspect 7-step decomposed pipeline status")


class StepBibleExtractArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    planner_mode: Literal["auto", "offline", "llm"] = Field("auto")
    overwrite: bool = Field(False, description="True to replace existing bible entries instead of merging")


class StepRefGenerateArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    target_type: Literal["all", "character", "location"] = Field("all")
    target_id: str | None = Field(None, description="Specific character or location ID (optional)")
    sheet_layout: Literal["turnaround_3view", "portrait_3view"] = Field(
        "turnaround_3view",
        description="Character reference layout: 'turnaround_3view' (front/side/back full-body 3:2) or 'portrait_3view'",
    )
    provider: Literal["comfyui", "external_api"] | None = None
    architecture: ComfyArchitecture | None = None
    model: str | None = None
    steps: int | None = Field(None, ge=1, le=100)
    cfg: float | None = Field(None, ge=0.5, le=30.0)
    seed: int | None = None
    auto_approve: bool = Field(False, description="Set True ONLY if the user explicitly opted out of confirmation gates ('无需确认'/'全自动'/'一键直出').")
    user_confirmed: bool = Field(False, description="Set True after the user has confirmed Gate 2+3 (style/model/LoRA and character/location bible).")


class StepAdaptationOutlineArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    target_pages: int | None = Field(None, ge=3, le=36, description="Optional target total pages (omit for auto commercial budget)")
    target_chars_per_page: int = Field(380, ge=240, le=500, description="Target CJK source characters per manga page (commercial sweet spot: 300-450)")


class StepStoryboardPlanArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    pages: int = Field(3, ge=1, le=20, description="Number of pages to plan (zero image rendering)")
    include_cover: bool = Field(False)
    cover_full_color: bool = Field(False)
    redraw_mode: str = Field("auto")
    source_inputs: list[str] | None = None
    page_start: int | None = Field(None, ge=1)
    page_end: int | None = Field(None, ge=1)
    page_range: str | None = None
    fidelity: float | None = Field(None, ge=0.0, le=1.0)
    redraw_layout_mode: Literal["preserve", "repanel", "recompose"] = Field("preserve")
    panels_per_page: int = Field(4, ge=1, le=5, description="每页拼入的画格数，适用于 repanel 和 recompose")
    planner_mode: Literal["auto", "offline", "llm"] = Field("auto")
    pacing_mode: Literal["auto", "balanced", "lyrical", "action"] = Field("auto", description="Storyboard rhythm: lyrical inserts wordless wide opener, silent Ma breathers, and full-page finale splash")
    append: bool = Field(False, description="True to append new pages instead of replanning from page 1")
    story_excerpt: str = Field("", description="Optional story excerpt override")


class StepStoryboardUpdateArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    page: int = Field(..., ge=1, description="1-based page number to edit")
    template_id: str | None = Field(None, description="Optional new PAGE_TEMPLATES id to re-materialize panel geometry")
    summary: str | None = Field(None, description="Optional updated page plot summary")
    panels: list[dict[str, Any]] | None = Field(None, description="Optional list of panel beat/role/cast/dialogue patches")


class StepPromptsCompileArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    page: int | None = Field(None, ge=1, description="Optional single page filter")
    panel_id: str | None = Field(None, description="Optional single panel ID filter")


class StepPostprocessArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    action: Literal["reletter", "screentone", "ink_normalize", "bg_dedetail"] = Field("reletter")
    pages: list[int] | None = Field(None, description="Optional target page numbers")
    panel_ids: list[str] | None = Field(None, description="Optional target panel IDs (for bg_dedetail)")
    screentone_lpi: int = Field(65, ge=35, le=120)
    screentone_contrast: float = Field(1.15, ge=0.6, le=2.0)
    screentone_preset: Literal["light", "medium", "dark", "rough"] | None = None
    bg_dedetail_denoise: float | None = Field(None, ge=0.05, le=0.95)
    bg_dedetail_tweaker_lora: str | None = None
    bg_dedetail_tweaker_strength: float | None = Field(None, ge=-2.0, le=2.0)
    bg_dedetail_style_lora: str | None = None
    bg_dedetail_style_strength: float | None = Field(None, ge=-2.0, le=2.0)
    bg_dedetail_fg_expand: int | None = Field(None, ge=0, le=64)
    bg_dedetail_feather: float | None = Field(None, ge=0.0, le=48.0)
    bg_dedetail_steps: int | None = Field(None, ge=4, le=60)
    bg_dedetail_cfg: float | None = Field(None, ge=0.5, le=15.0)
    bg_dedetail_prompt: str | None = None


class StepQaValidateArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")


class ProjectAuditContinuityArgs(BaseModel):
    project_id: str = Field(..., description="Project ID to audit for cross-panel novel semantics, carried-character visibility, and prop consistency")


class LoraRecommendArgs(BaseModel):
    architecture: str = Field("", description="Optional ComfyUI architecture filter: moss_image | anima | sdxl | flux | all")
    style_preset: str = Field("", description="Optional MangaFlow style preset ID to score compatibility")
    category: str = Field("", description="Optional category filter: style | character_ref | edit | control | speed | edit_control")
    query: str = Field("", description="Optional keyword filter")


class LoraDownloadArgs(BaseModel):
    lora_id: str = Field("", description="Curated LoRA ID from lora_recommend (e.g. 'moss_seinen_anime' or 'civitai_moss_90s_melancholy')")
    download_url: str = Field("", description="Optional direct .safetensors download URL or Civitai model page URL")
    filename: str = Field("", description="Optional target .safetensors filename")
    subdir: str = Field("", description="Optional relative subfolder under ComfyUI models/loras (e.g. 'MOSS/Style')")
    name: str = Field("", description="Optional display name")
    architecture: str = Field("", description="Optional preferred architecture when resolving multi-version Civitai model links")
    wait: bool = Field(False, description="Wait for download completion before returning")


class CharacterTemplateListArgs(BaseModel):
    query: str = Field("", description="Optional multi-keyword (space-separated AND) filter matching name, character_id, tags, slots, consistency_notes, ref labels, model, LoRAs, or prompt")
    tag: str = Field("", description="Optional single exact tag filter")
    tags: list[str] = Field(default_factory=list, description="Optional multi-tag filter list")
    tag_mode: Literal["all", "any"] = Field("all", description="Multi-tag matching logic: 'all' (AND, default) or 'any' (OR)")


class CharacterTemplateSaveArgs(BaseModel):
    template_id: str = Field("", description="Existing template ID to update (omit to create a new template)")
    from_project_id: str = Field("", description="Optional source project ID to snapshot an existing project character")
    from_character_id: str = Field("", description="Optional source character ID within from_project_id")
    name: str = Field("", description="Character template display name")
    tags: list[str] | None = Field(None, description="Search/filter tags, e.g. ['科幻', '少女', '手绘水彩']")
    role_summary: str | None = Field(None, description="Character role and backstory summary")
    gender_tag: str | None = Field(None, description="Danbooru gender unit: 1girl | 1boy | 1person")
    age_appearance: str | None = Field(None, description="Visible age & silhouette guidance")
    slots: dict[str, Any] | None = Field(None, description="Layered visual slots: head, upper, lower, signature_anchor, canonical_palette, monochrome_translation")
    consistency_notes: str | None = Field(None, description="Detailed consistency control notes directly used for prompt injection")
    state_variants: dict[str, str] | None = Field(None, description="Named alternate costume/state descriptions")
    generation_params: dict[str, Any] | None = Field(None, description="Bound image generation model, architecture, LoRAs, sampler, steps, cfg, seed, prompt")
    lora_name: str | None = Field(None, description="Optional dedicated character LoRA path")
    lora_strength: float | None = Field(None, ge=-2.0, le=2.0)
    lora_trigger: str | None = Field(None, description="Optional dedicated character LoRA trigger words")


class CharacterTemplateApplyArgs(BaseModel):
    template_id: str = Field(..., description="Character template ID to apply")
    project_id: str = Field(..., description="Target project ID under mangaflow_outputs")
    target_character_id: str = Field("", description="Optional target character ID (required when mode='overwrite')")
    mode: Literal["add", "overwrite"] = Field("add", description="'add' appends as a new character; 'overwrite' replaces target_character_id")
    apply_generation_params: bool = Field(False, description="Also apply the template's saved model/architecture/LoRA defaults to the target project")


class CharactersDriftLintArgs(BaseModel):
    project_id: str = Field("", description="Optional project ID to lint all cast members (or one via character_id)")
    character_id: str = Field("", description="Optional specific character ID inside project_id")
    template_id: str = Field("", description="Optional character template ID to lint")
    characters: list[dict[str, Any]] | None = Field(None, description="Optional draft character objects to lint directly")
    apply_clean: bool = Field(False, description="Persist 1-click anti-drift cleaned slots back to project_id or template_id")


class ProPresetListArgs(BaseModel):
    pass


class ProjectApplyProPresetArgs(BaseModel):
    project_id: str = Field(..., description="Target project ID under mangaflow_outputs")
    preset_id: str = Field(..., description="Curated commercial Pro Preset ID (e.g. 'healing_watercolor_moss', 'shonen_bw_screentone', 'cyber_scifi_cinematic', 'guofeng_ink_wash', 'modern_webtoon_strip')")
    apply_fonts: bool = Field(True, description="Automatically apply matched commercial lettering fonts")
    recompile_prompts: bool = Field(False, description="Recompile prompts across planned panels after applying preset")
    recompose: bool = Field(False, description="Re-render composed page PNGs and PDF with updated fonts immediately")


class PageExportWebtoonArgs(BaseModel):
    allow_draft: bool = Field(False, description="Allow missing artwork in a separate draft export")
    project_id: str = Field(..., description="Project ID")
    webtoon_width: int = Field(800, ge=320, le=2048, description="Mobile strip output width in pixels (default 800)")
    webtoon_gutter: int = Field(36, ge=0, le=200, description="Smooth vertical gutter pixels between pages (default 36)")
    webtoon_max_height: int = Field(16000, ge=2000, le=32000, description="Max height per PNG strip chunk before slicing")
    recompose: bool = Field(True, description="Re-compose latest canvas bubbles before stitching")
    language: Literal["zh", "en", "ja", "ko"] | None = Field(None, description="Optional target language edition to export")


class PageExportCbzArgs(BaseModel):
    allow_draft: bool = Field(False, description="Allow missing artwork in a separate draft export")
    project_id: str = Field(..., description="Project ID")
    recompose: bool = Field(True, description="Re-compose latest canvas bubbles before archiving to CBZ")
    language: Literal["zh", "en", "ja", "ko"] | None = Field(None, description="Optional target language edition to export")


class ProjectVisualQaArgs(BaseModel):
    project_id: str = Field(..., description="Project ID to run whole-book 4-domain Visual QA across all rendered pages")
    audit_scope: Literal["full", "face", "body", "scene"] = Field("full")
    vlm_config: dict[str, Any] | None = Field(None, description="Optional Vision LLM config")
    persist_qa: bool = Field(True, description="Persist per-panel QA scores back to manifest.json and workbench_meta.json")
    pages: list[int] | None = Field(None, description="Optional subset of 1-based page numbers (omit to audit all pages)")


class PageSmartBubblesArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    page: int = Field(1, ge=1, description="1-based page number")
    force_all: bool = Field(False, description="Reset manual pins and auto-layout all bubbles on the page")
    bubble_id: str | None = Field(None, description="Optional single bubble ID to unpin and auto-avoid face zones")
    recompose: bool = Field(True, description="Re-render composed page PNG after relocating bubbles")


class PageAutoRepairArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    page: int = Field(1, ge=1, description="1-based page number to batch-repair all flagged panels")
    panel_ids: list[str] | None = Field(None, description="Optional explicit subset of panel IDs on this page")
    max_panels: int = Field(6, ge=1, le=12, description="Maximum number of flagged panels to repair in one batch")
    max_rounds: int = Field(2, ge=1, le=3, description="Maximum repair rounds per panel")
    min_severity: Literal["low", "medium", "high"] = Field("medium")
    audit_scope: Literal["full", "face", "body", "scene"] = Field("full")
    auto_rollback_on_regression: bool = Field(True, description="Auto-rollback a panel if post-repair QA regresses")
    vlm_config: dict[str, Any] | None = Field(None, description="Optional Vision LLM config")
    seed: int = Field(-1, description="Optional deterministic base seed (-1 for random)")


class StudioDoctorArgs(BaseModel):
    comfy_url: str | None = Field(None, description="Optional override ComfyUI URL to diagnose")


class SfxPresetListArgs(BaseModel):
    pass


class PanelFxLayerSpec(BaseModel):
    type: Literal["focus_lines", "speed_lines", "screentone_vignette", "flash_burst"] = Field(
        ..., description="Procedural manga FX layer type"
    )
    intensity: float = Field(0.65, ge=0.1, le=1.0, description="FX visual strength (0.1..1.0)")
    density: float = Field(0.65, ge=0.1, le=1.0, description="Line/dot density (0.1..1.0)")
    color: str = Field("#111111", description="Hex color of FX lines/dots/burst")
    center_x: float = Field(0.5, ge=0.0, le=1.0, description="Normalized focal center X (0..1)")
    center_y: float = Field(0.5, ge=0.0, le=1.0, description="Normalized focal center Y (0..1)")
    angle: float = Field(0.0, ge=-180.0, le=180.0, description="Directional angle in degrees (for speed_lines/flash_burst)")


class PanelSetFxArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    panel_id: str = Field(..., description="Panel ID (e.g. 'p1_1')")
    fx_layers: list[PanelFxLayerSpec] = Field(default_factory=list, description="List of procedural FX layers (empty clears FX)")
    page: int | None = Field(None, ge=1, description="Optional 1-based page number hint")
    recompose: bool = Field(True, description="Immediately re-render composed page PNG with FX clipped inside panel mask")


class PageAddStickerArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    page: int = Field(1, ge=1, description="1-based page number")
    kind: Literal["anger_vein", "sweat_drop", "sparkle", "shock_bolt", "heart_pop", "gloom_lines"] = Field(
        ..., description="Comic emotion sticker kind"
    )
    panel_id: str | None = Field(None, description="Optional target panel ID")
    x: float | None = Field(None, description="Optional canvas pixel center X")
    y: float | None = Field(None, description="Optional canvas pixel center Y")
    pos_x: float | None = Field(None, ge=0.0, le=1.0, description="Optional panel-normalized X (0..1)")
    pos_y: float | None = Field(None, ge=0.0, le=1.0, description="Optional panel-normalized Y (0..1)")
    size: float | None = Field(None, ge=24.0, le=240.0, description="Sticker pixel size (24..240)")
    rotation: float = Field(0.0, ge=-180.0, le=180.0, description="Rotation angle in degrees")
    color: str = Field("", description="Optional hex color override")
    opacity: float = Field(1.0, ge=0.1, le=1.0, description="Sticker opacity (0.1..1.0)")
    recompose: bool = Field(True, description="Re-render composed page PNG with sticker")


class PageDeleteStickerArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    page: int = Field(1, ge=1, description="1-based page number")
    sticker_id: str = Field(..., description="Sticker ID to remove")
    recompose: bool = Field(True, description="Re-render composed page PNG after removal")


class PageApplyLayoutTemplateArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    page: int = Field(1, ge=1, description="1-based page number")
    template_id: str = Field(..., description="Target layout template ID from page-templates catalog")
    recompose: bool = Field(True, description="Re-render composed page PNG after reflowing panels & bubbles")


class PageSwapPanelsArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    page: int = Field(1, ge=1, description="1-based page number")
    panel_a_id: str = Field(..., description="First panel ID on the page (e.g. 'p1_1')")
    panel_b_id: str = Field(..., description="Second panel ID on the page (e.g. 'p1_2')")
    recompose: bool = Field(True, description="Re-render composed page PNG after swapping panels")


class PageUpdateStyleArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    page: int = Field(1, ge=1, description="1-based page number")
    page_mood: Literal["present", "flashback", "time_bridge"] | None = Field(None, description="Page gutter & border atmosphere mood")
    border_width: int | None = Field(None, ge=0, le=16, description="Panel border stroke width in pixels (0..16)")
    gutter_scale: float | None = Field(None, ge=0.5, le=1.8, description="Lossless gutter spacing multiplier (0.5..1.8)")
    panel_bleed_map: dict[str, bool] | None = Field(None, description="Optional per-panel borderless bleed toggle map {panel_id: bool}")
    recompose: bool = Field(True, description="Re-render composed page PNG with updated style")


class DirectorChipsCatalogArgs(BaseModel):
    pass


class PanelApplyDirectorChipsArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    panel_id: str = Field(..., description="Panel ID (e.g. 'p1_1')")
    chips: list[str] = Field(default_factory=list, description="List of Director Chip IDs across framing/angle/lighting/emotion axes")


class PanelCompareVersionsArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    panel_id: str = Field(..., description="Panel ID (e.g. 'p1_1')")
    version_a: int = Field(..., ge=1, description="First 1-based archived version number")
    version_b: int = Field(..., ge=1, description="Second 1-based archived version number")


class ProjectAnimaticTimelineArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    language: Literal["zh", "en", "ja", "ko"] | None = Field(None, description="Optional language track for dialogue captions")
    pages: list[int] | None = Field(None, description="Optional subset of 1-based page numbers")


class PageExportAnimaticHtmlArgs(BaseModel):
    allow_draft: bool = Field(False, description="Allow missing artwork in a separate draft export")
    project_id: str = Field(..., description="Project ID")
    language: Literal["zh", "en", "ja", "ko"] | None = Field(None, description="Optional language edition for exported HTML5 player")
    aspect: Literal["16:9", "9:16"] = Field("16:9", description="Default stage aspect ratio ('16:9' cinema or '9:16' vertical)")
    bgm_preset: str | None = Field(None, description="Optional built-in procedural BGM preset ID to inline for offline playback")
    recompose: bool = Field(True, description="Re-compose latest canvas bubbles before baking HTML5 frames")


class ProjectLocalizationStatusArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")


class ProjectLocalizePagesArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    target_lang: Literal["zh", "en", "ja", "ko"] = Field(..., description="Target language code ('en', 'ja', 'ko', or 'zh')")
    pages: list[int] | None = Field(None, description="Optional subset of 1-based page numbers (omit for full book)")
    use_llm: bool = Field(True, description="Use configured LLM when available, falling back automatically to deterministic offline manga translator")
    llm_config: dict[str, Any] | None = Field(None, description="Optional LLM config dict ({provider, base_url, api_key, text_model})")
    glossary: dict[str, str] | None = Field(None, description="Optional custom glossary mapping source terms to exact translations")
    activate: bool = Field(True, description="Switch active canvas display language to target_lang after translating")
    recompose: bool = Field(True, description="Re-render composed page PNGs after reflowing localized bubbles")


class ProjectSetLanguageArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    language: Literal["zh", "en", "ja", "ko"] = Field(..., description="Active language track to display on canvas & pages")
    recompose: bool = Field(True, description="Re-render composed page PNGs after switching language track")


class ProjectUpdateTranslationArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    page: int = Field(1, ge=1, description="1-based page number")
    bubble_id: str = Field(..., description="Bubble ID on the page")
    language: Literal["zh", "en", "ja", "ko"] = Field(..., description="Language track to edit")
    text: str = Field(..., description="Updated translated text for the bubble")
    recompose: bool = Field(True, description="Re-render composed page PNG if editing active language")


class VramStatusArgs(BaseModel):
    comfy_url: str | None = Field(None, description="Optional ComfyUI URL override")


class VramReleaseArgs(BaseModel):
    comfy_url: str | None = Field(None, description="Optional ComfyUI URL override")


class VramSetPolicyArgs(BaseModel):
    auto_release_enabled: bool | None = Field(None, description="Enable/disable automatic idle ComfyUI VRAM release")
    idle_timeout_sec: int | None = Field(None, ge=0, le=3600, description="Idle seconds before auto-releasing ComfyUI VRAM (0 = immediate)")


class GflowStatusArgs(BaseModel):
    pass


class AnimaticVoiceCastArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    lang: Literal["zh", "en", "ja", "ko"] | None = Field(None, description="Optional language code for voice catalog & speaker cast")


class AnimaticSetVoiceCastArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    lang: Literal["zh", "en", "ja", "ko"] | None = Field(None, description="Language track to update voice assignments for")
    voices: dict[str, Any] = Field(..., description="Map of speaker name -> {voice, rate?, pitch?} or voice ID string")


class ProjectExportAnimaticMp4Args(BaseModel):
    project_id: str = Field(..., description="Project ID")
    aspect: Literal["16:9", "9:16"] = Field("16:9", description="Video aspect ratio ('16:9' landscape cinema or '9:16' vertical short)")
    resolution: Literal["720p", "1080p"] = Field("720p", description="Output resolution ('720p' fast or '1080p' full HD)")
    fps: int = Field(24, ge=12, le=30, description="Frames per second (default 24)")
    lang: Literal["zh", "en", "ja", "ko"] | None = Field(None, description="Optional language track for subtitles & neural voiceover")
    page_start: int | None = Field(None, ge=1, description="Optional 1-based start page")
    page_end: int | None = Field(None, ge=1, description="Optional 1-based end page")
    enable_tts: bool = Field(True, description="Synthesize 0-credit Edge Neural AI character voiceover via gflow voice tts")
    tts_provider: Literal["edge", "gemini"] = Field("edge", description="TTS provider (default 'edge', 0 Flow credits)")
    burn_subtitles: bool = Field(True, description="Burn crisp Studio CJK cinema subtitles & speaker pills into MP4")
    use_gflow_clips: bool = Field(True, description="Splice any cached cloud-upgraded panel video clips automatically")
    bgm_path: str = Field("", description="Optional local BGM audio file path")
    bgm_preset: str = Field("", description="Optional built-in commercial procedural BGM preset ID (e.g. 'sunset_melancholy', 'shonen_impact')")
    bgm_volume: float = Field(0.25, ge=0.02, le=1.0, description="BGM volume level (0.02..1.0)")
    duck_music: bool = Field(True, description="Automatically duck BGM volume beneath spoken voiceover")
    enable_sfx: bool = Field(True, description="Mix beat-synchronized zero-VRAM procedural comic SFX cues under dialogue")
    render_mode: Literal["living_manga", "panel_cinematic"] = Field(
        "living_manga",
        description="'living_manga' (default): full manga page with in-place Living Panels & sharp bubbles on top; 'panel_cinematic': full-screen panel Ken Burns",
    )
    auto_pick_hero_panels: bool = Field(
        True,
        description="In 'living_manga' mode, automatically animate 1-2 hero panels per page when none are manually marked",
    )


class AnimaticBeatGflowVideoArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    panel_id: str = Field(..., description="Single panel ID to upgrade into a cloud AI video clip (e.g. 'p1_1')")
    page: int | None = Field(None, ge=1, description="Optional 1-based page number hint")
    model: Literal["veo-lite", "omni-1.2-flash", "veo-lite-lp"] = Field("veo-lite", description="Active non-retired Google Flow video model")
    duration: int = Field(4, ge=3, le=15, description="Clip duration in seconds (4/6/8 for veo-lite; 3..15 for omni-1.2-flash)")
    aspect: Literal["16:9", "9:16"] = Field("16:9", description="Video aspect ratio")
    prompt: str = Field("", description="Optional motion prompt describing gentle camera/character animation")
    max_credits: int = Field(30, ge=1, le=500, description="Hard Flow credit safety cap (--max-credits)")
    confirm_spend: bool = Field(False, description="MUST be True to spend Flow credits; False returns 0-credit dry-run quote")


class AnimaticListClipsArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")


class AnimaticListLivingPanelsArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")


class AnimaticSetLivingPanelArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    panel_id: str = Field(..., description="Panel ID (e.g. 'p1_1')")
    page: int | None = Field(None, ge=1, description="Optional 1-based page number hint")
    mode: Literal["static", "living_fx", "gflow_video", "gflow_ai_living"] = Field(
        "living_fx", description="Living panel mode: 'static', zero-credit 2.5D 'living_fx', or cloud 'gflow_video'/'gflow_ai_living'"
    )
    preset: Literal[
        "parallax_dolly",
        "frame_break_pop",
        "energy_pulse_mask",
        "atmosphere_depth",
        "kinetic_impact",
        "sunset_shimmer",
        "rain_drift",
        "breathe",
        "sakura_snow",
        "speed_pulse",
        "neon_flicker",
    ] | None = Field(
        None, description="True 2.5D spatial archetype (parallax_dolly|frame_break_pop|energy_pulse_mask|atmosphere_depth|kinetic_impact) or legacy preset alias"
    )
    atmosphere: Literal["sunset", "rain", "embers", "sakura", "ash"] | None = Field(
        None, description="Optional behind-character atmosphere mood for atmosphere_depth"
    )
    intensity: float | None = Field(None, ge=0.1, le=1.0, description="Effect strength (0.1..1.0)")
    loop: bool | None = Field(None, description="Whether living motion loops continuously")


class ListRedrawModesArgs(BaseModel):
    pass


class ComicSourceInspectArgs(BaseModel):
    path: str = Field(..., description="Local path to reference comic PDF/MOBI/CBZ/EPUB or image directory")
    page_start: int | None = Field(None, ge=1, description="Optional 1-based start page for thumbnail preview slice")
    page_end: int | None = Field(None, ge=1, description="Optional 1-based end page for thumbnail preview slice")


class ProjectSourcePageInfoArgs(BaseModel):
    project_id: str = Field(..., description="Project ID to inspect for original comic source pages")


class AnimaticAutoPopulateLivingPanelsArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    overwrite: bool = Field(False, description="If True, reassign all non-gflow_video pages; if False, only populate unconfigured pages")
    max_per_page: int = Field(1, ge=1, le=2, description="Max Living Panels to auto-assign per page (1 recommended for Golden Sparsity)")
    target_ratio: float = Field(0.20, ge=0.10, le=0.45, description="Target chapter hero sparsity ratio (0.15-0.22 recommended)")


class BgmListPresetsArgs(BaseModel):
    pass


class ProjectStudioTelemetryArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")


class PageAmbientPaletteArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    page: int = Field(..., ge=1, description="1-based page number")


class PageAudioWaveformArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    page: int = Field(..., ge=1, description="1-based page number")
    lang: Literal["zh", "en", "ja", "ko"] | None = Field(None, description="Optional language track; defaults to active language")
    bins: int = Field(24, ge=8, le=64, description="Number of normalized amplitude envelope bins per panel (8..64)")


class ProjectExportCollectorBundleArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    include_pages_png: bool = Field(False, description="Also include individual composed pages_png/ inside the Collector's Edition zip")
    include_source_pages: bool = Field(False, description="Also include archived comic source_pages/ when present")


class ProjectExportSharePosterArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    page: int = Field(1, ge=1, description="1-based page number to showcase as hero artwork on the poster (default Page 1)")
    theme: Literal["obsidian", "porcelain"] = Field("obsidian", description="Poster visual theme: dark Spatial Obsidian or light Porcelain Gallery")
    title_override: str = Field("", description="Optional custom poster headline (defaults to project title)")
    tagline: str = Field("", description="Optional custom subtitle/tagline beneath the title")


class SfxListPresetsArgs(BaseModel):
    pass


class AnimaticPanelLayersArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    panel_id: str = Field(..., description="Panel ID (e.g. 'p1_2') to decompose into cached 2.5D BG/FG/Glow layers")
    force: bool = Field(False, description="If True, recompute layers even if cached on disk")


class StyleLockGetArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")


class StyleLockUpdateArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    master_style_anchor_path: str | None = Field(
        None, description="Relative path (e.g. 'panels/p1_1.png') or panel ID (e.g. 'p1_1') to pin as Master Style Anchor (empty string clears)"
    )
    auto_pick_anchor: bool = Field(False, description="Automatically select the sharpest flat-cel hero panel as Master Style Anchor")
    enable_style_anchor_ref: bool | None = Field(None, description="Enable resolution-weighted Master Style Anchor ref on character panels")
    enable_scene_chain_ref: bool | None = Field(None, description="Enable previous-approved same-scene panel ref chaining")
    style_anchor_size: int | None = Field(None, ge=256, le=1024, description="Master Style Anchor VAE resolution in pixels (default 512)")
    scene_chain_size: int | None = Field(None, ge=256, le=768, description="Scene-chain anchor VAE resolution in pixels (default 384)")
    strict_style_lock: bool | None = Field(None, description="Enforce unified 2D manga style-lock guards on T2I, I2I, and Inpaint")
    enforce_gender_shields: bool | None = Field(None, description="Inject immutable masculine presentation guard & strip feminizing leaks for male characters")
    opaque_core_birefnet_guard: bool | None = Field(None, description="Enforce solid opaque interior foreground core + backlit low-confidence auto-skip on BiRefNet")
    auto_skip_bg_dedetail_on_inpaint: bool | None = Field(None, description="Automatically skip post-inpaint BiRefNet background de-detailing to prevent translucency ghosting")
    harmonize_scene_tone_strength: float | None = Field(None, ge=0.0, le=0.45, description="Default CIELAB ink-protected scene tone harmonization strength (0.0..0.45)")
    locked_loras: list[LoraSpec] | None = Field(None, description="Optional project-wide locked LoRA stack")


class StyleCoherenceAuditArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")


class StyleHarmonizePagesArgs(BaseModel):
    project_id: str = Field(..., description="Project ID")
    pages: list[int] | None = Field(None, description="Optional list of 1-based page numbers (omit for all pages)")
    strength: float | None = Field(None, ge=0.0, le=0.45, description="CIELAB midtone pull strength (0.0..0.45; default 0.22)")
    backup: bool = Field(True, description="Save reversible pre-harmonize backups under history/_harmonize_backup/")
    revert: bool = Field(False, description="If True, restore original pre-harmonize panel PNGs from backup and recompose")
    recompose: bool = Field(True, description="Re-render composed page PNGs after harmonization or revert")


class WorkflowGuideArgs(BaseModel):
    mode: Literal["all", "novel2manga", "manga2manga"] = Field(
        "all", description="Workflow mode to retrieve HIL confirmation gates, genre model/LoRA recommendations, and Agent prompt template for."
    )
    pages: int = Field(4, ge=1, le=100, description="Target page count (enables gate_6_page1_anchor recommendation automatically when pages >= 6).")


class WorkflowGateStatusArgs(BaseModel):
    project_id: str = Field(..., description="Project directory ID")


class WorkflowGateConfirmArgs(BaseModel):
    project_id: str = Field(..., description="Project directory ID")
    auto_approve: bool | None = Field(None, description="Set True to bypass remaining confirmation gates, or False to pause at configured gates.")
    pause_at_gates: list[str] | None = Field(
        None,
        description="Explicit list of pausable gate IDs: gate_3_bible, gate_4_references, gate_5_storyboard, gate_6_page1_anchor.",
    )
    confirm_gate: str | None = Field(None, description="Single canonical gate ID to mark as confirmed by the user.")
    confirm_gates: list[str] | None = Field(None, description="Multiple canonical gate IDs to mark as confirmed.")
    note: str | None = Field(None, description="Optional user confirmation note recorded with the confirmed gate(s).")
    mode: Literal["novel2manga", "manga2manga"] | None = Field(None, description="Optional workflow mode override.")


class StyleTemplateListArgs(BaseModel):
    category: str | None = Field(None, description="Optional category filter: jp_bw | full_color_webtoon | guofeng_watercolor | western_euro | scifi_dark | fantasy_cute | custom")
    architecture: str | None = Field(None, description="Optional base architecture filter: moss_image | anima | sdxl | flux")
    color_mode: str | None = Field(None, description="Optional color mode filter: monochrome | full_color | watercolor | ink_wash | duotone")
    search: str | None = Field(None, description="Optional fuzzy keyword search over name/tags/best_for")
    include_builtin: bool = Field(True, description="Include the 12 curated built-in mainstream comic style templates")
    include_custom: bool = Field(True, description="Include user-created/cloned custom style templates")


class StyleTemplateGetArgs(BaseModel):
    template_id: str = Field(..., description="Style template ID (built-in or custom)")


class StyleTemplateCreateArgs(BaseModel):
    name: str = Field(..., description="Display name of the new custom style template")
    id: str = Field("", description="Optional custom template ID slug")
    subtitle: str = Field("", description="Short subtitle describing engine & look")
    tagline: str = Field("", description="Concise 1-sentence visual pitch")
    description: str = Field("", description="Detailed notes on when/how to use this style")
    category: str = Field("full_color_webtoon", description="Category ID: jp_bw | full_color_webtoon | guofeng_watercolor | western_euro | scifi_dark | fantasy_cute")
    badge: str = Field("自定义画风")
    palette: list[str] = Field(default_factory=list, description="Up to 6 hex color swatches")
    tags: list[str] = Field(default_factory=list)
    best_for: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    base_style_preset: str = Field("full_color_anime", description="Base MangaFlow style preset key")
    color_mode: str = Field("full_color")
    reading_direction: Literal["rtl", "ltr"] = Field("rtl")
    text_orientation: Literal["vertical", "horizontal"] = Field("vertical")
    enable_pop_out: bool = Field(True)
    bg_focus_strength: float = Field(0.45, ge=0.0, le=1.0)
    bg_dedetail_enabled: bool = Field(False)
    is_anime_like: bool = Field(True, description="Set False for Western superhero, Franco-Belgian Ligne Claire, or painterly non-anime styles")
    provider: Literal["comfyui", "external_api"] = Field("comfyui")
    architecture: ComfyArchitecture = Field("moss_image")
    model: str = Field("")
    clip_name: str = Field("")
    vae_name: str = Field("")
    steps: int = Field(34, ge=1, le=100)
    cfg: float = Field(3.0, ge=0.5, le=30.0)
    sampler_name: str = Field("euler")
    scheduler: str = Field("simple")
    flow_shift: float | None = Field(None)
    denoise: float = Field(0.65, ge=0.05, le=1.0)
    loras: list[dict[str, Any]] = Field(default_factory=list, description="List of {name, strength, enabled, role?, trigger?}")
    style_prompt_natural: str = Field("", description="Track A: Natural-language style prose for MOSS / Nano Banana")
    style_tags_danbooru: str = Field("", description="Track B: Danbooru style tags for Anima / SDXL")
    style_negative_prompt: str = Field("", description="Track C: Style-specific anti-drift negative prompt")
    lettering_fonts: dict[str, str] | None = Field(None, description="{speech_font, narration_font, sfx_font}")


class StyleTemplateUpdateArgs(BaseModel):
    template_id: str = Field(..., description="Custom style template ID to update (built-in templates are read-only)")
    name: str | None = None
    subtitle: str | None = None
    tagline: str | None = None
    description: str | None = None
    category: str | None = None
    badge: str | None = None
    palette: list[str] | None = None
    tags: list[str] | None = None
    best_for: list[str] | None = None
    caveats: list[str] | None = None
    base_style_preset: str | None = None
    color_mode: str | None = None
    reading_direction: Literal["rtl", "ltr"] | None = None
    text_orientation: Literal["vertical", "horizontal"] | None = None
    enable_pop_out: bool | None = None
    bg_focus_strength: float | None = Field(None, ge=0.0, le=1.0)
    bg_dedetail_enabled: bool | None = None
    is_anime_like: bool | None = None
    provider: Literal["comfyui", "external_api"] | None = None
    architecture: ComfyArchitecture | None = None
    model: str | None = None
    clip_name: str | None = None
    vae_name: str | None = None
    steps: int | None = Field(None, ge=1, le=100)
    cfg: float | None = Field(None, ge=0.5, le=30.0)
    sampler_name: str | None = None
    scheduler: str | None = None
    flow_shift: float | None = None
    denoise: float | None = Field(None, ge=0.05, le=1.0)
    loras: list[dict[str, Any]] | None = None
    style_prompt_natural: str | None = None
    style_tags_danbooru: str | None = None
    style_negative_prompt: str | None = None
    lettering_fonts: dict[str, str] | None = None


class StyleTemplateDeleteArgs(BaseModel):
    template_id: str = Field(..., description="Custom style template ID to delete (built-in templates cannot be deleted)")


class StyleTemplateCloneArgs(BaseModel):
    template_id: str = Field(..., description="Source built-in or custom style template ID to clone")
    new_name: str = Field("", description="Optional name for the cloned editable custom template")
    overrides: dict[str, Any] | None = Field(None, description="Optional field overrides applied to the cloned template")


class StyleTemplateSaveFromProjectArgs(BaseModel):
    project_id: str = Field(..., description="Source project ID whose style/model/LoRAs/fonts will be snapshotted (API keys stripped)")
    name: str = Field("", description="Display name for the new custom style template")
    category: str | None = Field(None, description="Optional category override")
    description: str = Field("", description="Optional description")
    tags: list[str] | None = Field(None, description="Optional tags list")
    include_preview: bool = Field(True, description="Snapshot project anchor or Page 1 panel as preview thumbnail")


class StyleTemplateApplyArgs(BaseModel):
    project_id: str = Field(..., description="Target project ID")
    template_id: str = Field(..., description="Built-in or custom style template ID to apply")
    apply_fonts: bool = Field(True, description="Sync matched commercial CJK lettering fonts")
    recompile_prompts: bool = Field(True, description="Recompile panel prompts with the template's 3-track style recipe")
    recompose: bool = Field(False, description="Re-render composed page PNGs immediately")
    sync_generation_defaults: bool = Field(True, description="Sync engine architecture, model, LoRAs, and sampling defaults (preserves API keys)")
    sync_style_lock: bool = Field(True, description="Sync Style Lock v2 locked_loras & is_anime_like guard")


# ============================================================================
# 2. Command Registry & Tool Schema Exporters (OpenAI / Gemini / MCP)
# ============================================================================

@dataclass(frozen=True)
class CommandSpec:
    name: str
    description: str
    schema_model: type[BaseModel]
    category: str


COMMAND_SPECS: list[CommandSpec] = [
    CommandSpec("project_list", "List all MangaFlow manga projects with page/panel counts and export status.", ProjectListArgs, "project"),
    CommandSpec("project_open", "Inspect a project's full pages/panels/characters and open it on the live Desktop canvas.", ProjectOpenArgs, "project"),
    CommandSpec("project_create", "Create a new persistent manga project with its own script, character/location bible, style, and default image engine config. HIL Protocol: unless the user explicitly opts out ('无需确认'/'auto_approve'), first consult `workflow_guide` + `catalog_models` and confirm Gate 1+2 with a proactive genre-matched model/LoRA/style recommendation + alternatives before starting.", ProjectCreateArgs, "project"),
    CommandSpec("project_get_config", "Read a project's full persistent configuration (script, cursor progress, characters, locations, style, and generation defaults).", ProjectGetConfigArgs, "project"),
    CommandSpec("project_update_config", "Update and persist a project's script, characters, locations, style, or default image engine settings without regenerating existing pages.", ProjectUpdateConfigArgs, "project"),
    CommandSpec("project_continue_pages", "Incrementally generate or resume remaining pending pages of an existing project, reusing its saved script, character bible, reference sheets, style, and engine config. HIL Protocol: confirm pending storyboard/Page-1 gates via `workflow_gate_confirm` before resuming unless user opted out.", ProjectContinuePagesArgs, "workflow"),
    CommandSpec("page_regenerate", "Regenerate one or more specific pages of an existing project using saved project settings or temporary parameter overrides.", PageRegenerateArgs, "workflow"),
    CommandSpec("novel_to_manga", "One-click generate a multi-page manga from a reference novel file or inline text using ComfyUI or External Image API. HIL Protocol: unless the user explicitly said '无需确认'/'全自动', first propose a concrete genre-matched preset/model/LoRA recommendation + alternatives (Gate 1+2) and pass `workflow_gates` if pausing at Bible/Refs/Storyboard/Page-1.", NovelToMangaArgs, "workflow"),
    CommandSpec("comic_to_manga", "One-click redraw, colorize, remaster, or restyle a reference comic (PDF/MOBI/CBZ/EPUB/images). HIL Protocol: unless the user explicitly opted out ('无需确认'/'全自动'), first confirm page slice and recommend the best redraw mode + model/LoRA + expected visual result (Gate 1+2).", ComicToMangaArgs, "workflow"),
    CommandSpec("job_status", "Inspect live per-page & per-panel drawing progress for a generation job (or list recent jobs).", JobStatusArgs, "workflow"),
    CommandSpec("job_cancel", "Cancel a running manga generation job.", JobCancelArgs, "workflow"),
    CommandSpec("panel_get_params", "Read a panel's full generation parameters (provider, architecture, model, LoRAs & strengths, steps, CFG, sampler, scheduler, prompts, seed, references, history).", PanelGetParamsArgs, "panel"),
    CommandSpec("panel_update_params", "Update a panel's generation parameters (provider, architecture, model, LoRAs, weights, prompt, negative, steps, CFG, sampler, seed, size, denoise, style overrides) and sync to Desktop inspector.", PanelUpdateParamsArgs, "panel"),
    CommandSpec("panel_regenerate", "Regenerate (T2I) or refine (I2I) a single panel with optional parameter overrides and live-swap it on the Desktop canvas.", PanelRegenerateArgs, "panel"),
    CommandSpec("panel_inpaint", "Partially redraw a masked region (from mask file, dataURL, or normalized bbox [x0,y0,x1,y1]) with feathered blending and live canvas sync.", PanelInpaintArgs, "panel"),
    CommandSpec("panel_rollback", "Rollback a panel artwork to a previously archived render version (v1, v2, ...) and sync to the Desktop canvas.", PanelRollbackArgs, "panel"),
    CommandSpec("panel_bg_dedetail", "Run BiRefNet foreground-protected background-only de-detailing on a single panel (pixel-lossless character preservation, rollbackable).", PanelBgDedetailArgs, "panel"),
    CommandSpec("panel_visual_qa", "Full-Scope 4-Domain Visual QA Critic: audits face/eyes, full-body cybernetics & mechanical joints (neck seam, brass hinges, hands), costume, and cross-panel scene/lighting continuity.", PanelVisualQaArgs, "panel"),
    CommandSpec("page_visual_qa", "Full-Page 4-Domain Visual Consistency Audit across every panel on a page (character face + full-body cybernetics/joints + costume + cross-panel scene/lighting continuity).", PageVisualQaArgs, "observe"),
    CommandSpec("panel_auto_repair", "Closed-loop Full-Scope Visual Self-Repair Agent: detects or accepts visual defects across face, body/cybernetics, costume, or scene, routes each to localized CharRef inpaint / FaceDetailer / full rerender, re-verifies post-repair quality, and auto-rolls back on regression.", PanelAutoRepairArgs, "panel"),
    CommandSpec("canvas_get_state", "Get the canonical structured scene graph (scene/page_XX.json) including every panel and every bubble's ID, text, font, orientation, and coordinates.", CanvasGetStateArgs, "canvas"),
    CommandSpec("bubble_add", "Add a speech, shout, thought, whisper, narration, or SFX bubble onto a page and push it live to the Desktop canvas.", BubbleAddArgs, "canvas"),
    CommandSpec("bubble_update", "Modify text, font size, font family, vertical/horizontal orientation, bubble kind, or colors of an existing bubble on the live canvas.", BubbleUpdateArgs, "canvas"),
    CommandSpec("bubble_move", "Move or resize an existing bubble in canvas pixel or panel-normalized coordinates on the live canvas.", BubbleMoveArgs, "canvas"),
    CommandSpec("bubble_delete", "Delete a bubble by ID from the page scene and live Desktop canvas.", BubbleDeleteArgs, "canvas"),
    CommandSpec("page_reletter", "Run zero-cost offline MangaFlow face-avoiding smart re-lettering across the project and refresh the Desktop canvas.", PageReletterArgs, "canvas"),
    CommandSpec("project_set_lettering_font", "Batch-switch dialogue, narration, and SFX lettering fonts for one page or an entire project and re-render composed PNG/PDF.", ProjectSetLetteringFontArgs, "canvas"),
    CommandSpec("page_compose", "Re-compose final high-res pages, publication R2L PDF, and native project package.", PageComposeArgs, "canvas"),
    CommandSpec("page_export_pdf", "Compose and return the exported publication PDF local path and URL.", PageExportPdfArgs, "canvas"),
    CommandSpec("page_snapshot", "Render a visual snapshot of a page (PNG path + optional base64) along with exact panel & bubble bounding boxes for AI visual inspection.", PageSnapshotArgs, "observe"),
    CommandSpec("panel_snapshot", "Return a panel's current artwork PNG path (and optional base64) plus its exact generation parameters.", PanelSnapshotArgs, "observe"),
    CommandSpec("catalog_models", "Discover live ComfyUI models/architectures/LoRAs/samplers/VRAM, External Image API models, and MangaFlow style presets.", CatalogModelsArgs, "observe"),
    CommandSpec("pipeline_status", "Inspect a project's complete 7-step decomposed pipeline status, editable snapshots, validation score, and artifacts.", PipelineStatusArgs, "pipeline"),
    CommandSpec("step_bible_extract", "Step 2A: Extract Characters & Locations Bible from source script without creating pages or rendering artwork.", StepBibleExtractArgs, "pipeline"),
    CommandSpec("step_ref_generate", "Step 2B: Generate Character and/or Location reference sheets using project engine defaults or overrides. HIL Protocol: confirm Gate 3 (`gate_3_bible`) before generating references and show resulting reference sheets for Gate 4 (`gate_4_references`) approval unless user opted out.", StepRefGenerateArgs, "pipeline"),
    CommandSpec("step_adaptation_outline", "Step 2.5: Compute commercial manga page budget (300-450 chars/page) and structured multi-act Beat Sheet with rhythm templates, psychological breath slots, and time-skip transition bridges.", StepAdaptationOutlineArgs, "pipeline"),
    CommandSpec("step_storyboard_plan", "Step 3A: Plan multi-page storyboard & polygon layouts ONLY (zero image rendering) while preserving edited Character/Location Bible.", StepStoryboardPlanArgs, "pipeline"),
    CommandSpec("step_storyboard_update", "Step 3B: Switch a page's layout template or edit panel shot roles, beats, cast assignments, and dialogue bubbles.", StepStoryboardUpdateArgs, "pipeline"),
    CommandSpec("step_prompts_compile", "Step 4: Compile bilingual Natural + Danbooru + MOSS JSON prompts across all pages, one page, or one panel.", StepPromptsCompileArgs, "pipeline"),
    CommandSpec("step_postprocess", "Step 6: Run offline smart re-lettering, rollbackable Screentone halftone, monochrome Ink Normalization, or BiRefNet foreground-protected background-only de-detailing.", StepPostprocessArgs, "pipeline"),
    CommandSpec("step_qa_validate", "Step 7A: Run core MangaFlow manifest validator + continuity audit + asset readiness check returning score (0..100) and fixable items.", StepQaValidateArgs, "pipeline"),
    CommandSpec("project_audit_continuity", "Run cross-panel novel semantic & visual continuity audit catching vanished carried characters, conflicting container/box props, speaker-cast gaps, and state drift.", ProjectAuditContinuityArgs, "pipeline"),
    CommandSpec("lora_recommend", "Recommend verified LoRAs (HuggingFace & Civitai) matched to ComfyUI architecture and manga style, showing installed status and recommended weights.", LoraRecommendArgs, "observe"),
    CommandSpec("lora_download", "Download a curated, HuggingFace, or Civitai LoRA (.safetensors) atomically into the local ComfyUI models/loras directory.", LoraDownloadArgs, "workflow"),
    CommandSpec("character_template_list", "List portable saved Character Templates (multi-ref images, consistency notes, and bound model/LoRA params) with optional search/tag filtering.", CharacterTemplateListArgs, "project"),
    CommandSpec("character_template_save", "Save a project character into the portable Character Template Library (copying turnaround/costume refs & model/LoRA params) or create/update a template directly.", CharacterTemplateSaveArgs, "project"),
    CommandSpec("character_template_apply", "Apply a saved Character Template into a target manga project (copying primary + costume/variant refs, merging consistency notes & slots, and optionally syncing engine defaults).", CharacterTemplateApplyArgs, "project"),
    CommandSpec("characters_drift_lint", "Anti-Micro-Drift Character Design Linter: scans project cast, saved template, or draft character slots for diffusion-fragile micro-details (neck seams, tear moles, tiny asymmetric jewelry, micro tattoos) and returns 1-click auto-clean suggestions (with optional apply_clean).", CharactersDriftLintArgs, "pipeline"),
    CommandSpec("pro_preset_list", "List all curated Beginner-to-Pro commercial Manga Style Presets with auto-matched fonts, BiRefNet BG settings, panel resolutions, and pacing budgets.", ProPresetListArgs, "observe"),
    CommandSpec("project_apply_pro_preset", "One-click apply a curated commercial Manga Pro Preset to a project, configuring style, MOSS/Anima defaults, BiRefNet BG de-detail, lettering fonts, and pacing budget.", ProjectApplyProPresetArgs, "project"),
    CommandSpec("page_export_webtoon", "Export project manga pages stitched vertically into mobile-ready Webtoon long-strip PNG(s) with smooth gutters.", PageExportWebtoonArgs, "canvas"),
    CommandSpec("page_export_cbz", "Export project manga pages into a universal CBZ comic archive with embedded ComicInfo.xml metadata.", PageExportCbzArgs, "canvas"),
    CommandSpec("project_visual_qa", "Whole-Book 4-Domain Visual QA Overview across all rendered pages of a project, returning per-page health scores, domain breakdowns, and flagged panel jump targets.", ProjectVisualQaArgs, "observe"),
    CommandSpec("page_smart_bubbles", "1-Click Smart Bubble Auto-Layout: runs the anti-face-overlap and anti-edge-clipping placement solver across a page's bubbles, recomposes the page, and pushes live canvas sync.", PageSmartBubblesArgs, "canvas"),
    CommandSpec("page_auto_repair", "Batch Page Auto-Repair: sequentially repairs all flagged panels on a page with automatic regression rollback and live per-panel canvas sync.", PageAutoRepairArgs, "panel"),
    CommandSpec("studio_doctor", "1-Click Studio Doctor: diagnoses ComfyUI connectivity, MOSS/CharRef/BiRefNet readiness, bundled commercial Chinese fonts, Character Templates count, Civitai auth boolean status, and Desktop Shell health.", StudioDoctorArgs, "observe"),
    CommandSpec("sfx_preset_list", "List all Manga Visual Juice presets: 6 SFX art typography styles, 8 curated quick-insert SFX chips, 4 procedural Panel FX layers, and 6 vector comic emotion stickers.", SfxPresetListArgs, "observe"),
    CommandSpec("panel_set_fx", "Attach or replace procedural manga vector FX layers (focus lines, speed lines, halftone vignette, flash burst) clipped cleanly inside a panel mask.", PanelSetFxArgs, "canvas"),
    CommandSpec("page_add_sticker", "Insert a crisp vector comic emotion sticker (anger_vein, sweat_drop, sparkle, shock_bolt, heart_pop, gloom_lines) onto a page canvas.", PageAddStickerArgs, "canvas"),
    CommandSpec("page_delete_sticker", "Delete an emotion sticker by ID from a page scene and refresh the live canvas.", PageDeleteStickerArgs, "canvas"),
    CommandSpec("page_apply_layout_template", "Switch a page's panel layout template live while non-destructively preserving artworks, prompts, cast, FX layers, and reflowed bubbles.", PageApplyLayoutTemplateArgs, "canvas"),
    CommandSpec("page_swap_panels", "Atomically swap two panels on a page (artwork files, version histories, workbench_meta, prompts/cast/FX, and re-anchored bubbles).", PageSwapPanelsArgs, "canvas"),
    CommandSpec("page_update_style", "Update a page's visual mood (present/flashback/time_bridge), panel border width (0..16px), lossless gutter scale (0.5..1.8), and per-panel bleed toggles.", PageUpdateStyleArgs, "canvas"),
    CommandSpec("director_chips_catalog", "Return the 4-axis Visual Director Chips catalog (20 chips across framing, angle, lighting, and emotion).", DirectorChipsCatalogArgs, "observe"),
    CommandSpec("panel_apply_director_chips", "Compile selected Visual Director Chips idempotently into a panel's bilingual Natural + Danbooru prompts and sync panel role while preserving character anchors.", PanelApplyDirectorChipsArgs, "panel"),
    CommandSpec("panel_compare_versions", "Compare any two archived render versions (e.g. v1 vs v3) of a panel with image URLs and structured parameter diffs.", PanelCompareVersionsArgs, "panel"),
    CommandSpec("project_animatic_timeline", "Build a deterministic panel-by-panel Living Motion Manga / Animatic camera & dialogue timeline from every page's scene graph.", ProjectAnimaticTimelineArgs, "observe"),
    CommandSpec("page_export_animatic_html", "Export a 100% self-contained single-file offline HTML5 Living Motion Manga player with inlined JPEG frames, Ken Burns camera, 16:9/9:16 toggle, and captions.", PageExportAnimaticHtmlArgs, "canvas"),
    CommandSpec("project_localization_status", "Inspect a project's multi-language tracks (zh|en|ja|ko), translation coverage, and side-by-side per-page bubble translations.", ProjectLocalizationStatusArgs, "observe"),
    CommandSpec("project_localize_pages", "One-click translate manga bubbles into English, Japanese, or Korean (preserving original zh losslessly), flip horizontal/vertical orientation, reflow without overlap, and recompose.", ProjectLocalizePagesArgs, "canvas"),
    CommandSpec("project_set_language", "Losslessly switch a project's active display language track (zh|en|ja|ko) across all pages and recompose live canvas pages.", ProjectSetLanguageArgs, "canvas"),
    CommandSpec("project_update_translation", "Inline-edit a single bubble's translation for any language track (zh|en|ja|ko) and refresh the live canvas if active.", ProjectUpdateTranslationArgs, "canvas"),
    CommandSpec("vram_status", "Inspect live NVIDIA GPU VRAM usage, ComfyUI reachability, and idle auto-release policy.", VramStatusArgs, "observe"),
    CommandSpec("vram_release", "Unload ComfyUI models and free GPU VRAM via POST /free, returning before/after/freed MiB.", VramReleaseArgs, "workflow"),
    CommandSpec("vram_set_policy", "Configure and persist automatic idle ComfyUI VRAM release policy (enabled & idle timeout seconds).", VramSetPolicyArgs, "workflow"),
    CommandSpec("gflow_status", "Read-only 0-credit preflight checking gflow CLI install, auth/credits balance, active non-retired video models, and CPU ffmpeg availability.", GflowStatusArgs, "observe"),
    CommandSpec("animatic_voice_cast", "Inspect auto-detected speakers and per-character neural TTS voice casting for a project's dynamic animatic.", AnimaticVoiceCastArgs, "observe"),
    CommandSpec("animatic_set_voice_cast", "Update and persist per-character AI voice casting (voice ID, rate, pitch) in project animatic_config.json.", AnimaticSetVoiceCastArgs, "project"),
    CommandSpec("project_export_animatic_mp4", "Start a tracked Zero-VRAM CPU MP4 Dynamic Animatic export job with 0-credit gflow Edge Neural AI voiceover, CJK subtitles, BGM ducking, and .srt output.", ProjectExportAnimaticMp4Args, "workflow"),
    CommandSpec("animatic_beat_gflow_video", "Single-shot cloud AI video clip upgrade for ONE panel via gflow video i2v (0-credit dry-run unless confirm_spend=True; strict concurrency=1 lock, count=1, max_credits cap, zero auto-retry).", AnimaticBeatGflowVideoArgs, "workflow"),
    CommandSpec("animatic_list_clips", "List cached cloud-upgraded AI motion video clips per panel for a project.", AnimaticListClipsArgs, "observe"),
    CommandSpec("animatic_list_living_panels", "Inspect per-panel Living Motion Manga states (static|living_fx|gflow_video), exact bbox_norm fractions, 6 presets, and smart auto_hero_panels.", AnimaticListLivingPanelsArgs, "observe"),
    CommandSpec("animatic_set_living_panel", "Configure a panel's Living Motion Manga state (static, zero-credit living_fx preset, or cloud gflow_video) in animatic_config.json with live WS sync.", AnimaticSetLivingPanelArgs, "project"),
    CommandSpec("list_redraw_modes", "List the 4 curated Commercial Comic-to-Manga Redraw modes (webcomic_to_anime_color, bw_to_full_color, bw_remaster_hd, style_transfer_2d).", ListRedrawModesArgs, "observe"),
    CommandSpec("comic_source_inspect", "Inspect a multi-chapter comic PDF/MOBI/CBZ/EPUB or image dir, returning total page count, compact page metadata, and cached thumbnail preview URLs for a requested page slice.", ComicSourceInspectArgs, "observe"),
    CommandSpec("project_source_page_info", "Inspect whether a Comic-to-Manga redraw project has archived original source pages for Canvas Side-by-Side Source Compare.", ProjectSourcePageInfoArgs, "observe"),
    CommandSpec("animatic_auto_populate_living_panels", "One-click smart whole-book Living Motion Manga assignment picking 1-2 mood-matched Living Panels per page across the entire book while preserving cloud gflow_video clips.", AnimaticAutoPopulateLivingPanelsArgs, "project"),
    CommandSpec("bgm_list_presets", "List all 6 built-in commercial procedural loopable Manga BGM presets with mood, BPM, duration, and HTTP 206 preview URLs.", BgmListPresetsArgs, "observe"),
    CommandSpec("project_studio_telemetry", "Return project-level 2100 Studio Telemetry: pages, panels, bubbles, living panels, cloud clips, languages, source pages, recommended BGM preset, and recent exports.", ProjectStudioTelemetryArgs, "observe"),
    CommandSpec("page_ambient_palette", "Extract a fast cached 3-stop RGB ambient cinema palette from a manga page plus suggested living_fx and bgm_preset mood matches.", PageAmbientPaletteArgs, "observe"),
    CommandSpec("page_audio_waveform", "Extract normalized 0..1 audio amplitude waveform peaks per panel from cached TTS .mp3 files (with fast deterministic text-rhythm fallback) for DirectorTimelineStrip.", PageAudioWaveformArgs, "observe"),
    CommandSpec("project_export_collector_bundle", "One-click package existing project exports (PDF, CBZ, Webtoon PNG, Share Poster, Living HTML5, MP4/SRT, cover artwork, and README.txt) into a neat {project_id}_collector_bundle.zip with instant download URL.", ProjectExportCollectorBundleArgs, "canvas"),
    CommandSpec("project_export_share_poster", "Render a crisp 1200x1600 (3:4) 2100 Commercial Share Poster PNG (blurred ambient backdrop, framed hero cover, bundled CJK typography, page/living-panel/BGM badges, 0 GPU VRAM) ready for Xiaohongshu / Bilibili / X.", ProjectExportSharePosterArgs, "canvas"),
    CommandSpec("sfx_list_presets", "List all 8 built-in zero-VRAM procedural comic SFX cues (explosion_boom, punch_impact, electric_crackle, whoosh_speed, mech_click, rain_patter, wind_cliff, dramatic_hit) with HTTP 206 preview URLs.", SfxListPresetsArgs, "observe"),
    CommandSpec("animatic_panel_layers", "Decompose or return disk-cached zero-VRAM 2.5D layers (hole-filled bg_url, RGBA fg_url cutout, and foreground-excluded emissive glow_mask_url) for True 2.5D Dynamic Manga.", AnimaticPanelLayersArgs, "observe"),
    CommandSpec("style_lock_get", "Inspect a project's persistent Style Bible v2 lock (Master Style Anchor, 4-ref resolution-weighted settings, gender shields, BiRefNet guard, and ranked candidate anchor panels).", StyleLockGetArgs, "observe"),
    CommandSpec("style_lock_update", "Update and persist a project's Style Bible v2 settings or auto-pick the best flat-cel Master Style Anchor panel with live canvas sync.", StyleLockUpdateArgs, "project"),
    CommandSpec("style_coherence_audit", "Run a zero-VRAM forensic Style Coherence Audit across all project panels and reference sheets, returning coherence score (0..100), drift sigma outliers, stripped negative prompts, and translucency bleed flags.", StyleCoherenceAuditArgs, "observe"),
    CommandSpec("style_harmonize_pages", "Run reversible, ink-protected per-scene CIELAB tone harmonization across manga pages (preserving dark hand-drawn ink L*<28 and highlights L*>95 pixel-exact) or revert to original backups.", StyleHarmonizePagesArgs, "canvas"),
    CommandSpec("workflow_guide", "Return the canonical MangaFlowStudio HIL Confirmation Gates guide, explicit bypass rules, genre-to-model/LoRA/style recommendation matrix (enriched with local ComfyUI LoRAs), and ready-to-use consultative Chinese Agent prompt template.", WorkflowGuideArgs, "observe"),
    CommandSpec("workflow_gate_status", "Inspect a project's persisted Human-in-the-Loop (HIL) confirmation gate configuration, confirmed gates, pending gates, and currently paused awaiting gate.", WorkflowGateStatusArgs, "observe"),
    CommandSpec("workflow_gate_confirm", "Confirm one or more HIL workflow gates (e.g. gate_3_bible, gate_4_references, gate_5_storyboard, gate_6_page1_anchor), update pause_at_gates, or toggle auto_approve with live Desktop sync.", WorkflowGateConfirmArgs, "workflow"),
    CommandSpec("style_template_list", "List all 12 built-in mainstream comic/manga Style Templates plus user custom templates with live local ComfyUI LoRA/model readiness and curated downloadable upgrade recommendations.", StyleTemplateListArgs, "observe"),
    CommandSpec("style_template_get", "Inspect one built-in or custom Style Template's complete 3-track prompt recipe, model/LoRA stack, local install status, and optional downloadable upgrades.", StyleTemplateGetArgs, "observe"),
    CommandSpec("style_template_create", "Create and save a new portable custom Style Template with 3-track prompts, base model/LoRAs, color mode, and fonts.", StyleTemplateCreateArgs, "project"),
    CommandSpec("style_template_update", "Update an existing custom Style Template (built-in templates are read-only; clone first to customize).", StyleTemplateUpdateArgs, "project"),
    CommandSpec("style_template_delete", "Delete a user-created custom Style Template (built-in templates are protected).", StyleTemplateDeleteArgs, "project"),
    CommandSpec("style_template_clone", "Clone any built-in or custom Style Template into a new editable custom template with optional overrides.", StyleTemplateCloneArgs, "project"),
    CommandSpec("style_template_save_from_project", "Snapshot an existing project's style, 3-track prompts, model/LoRAs, and fonts (stripping API secrets) into a reusable custom Style Template.", StyleTemplateSaveFromProjectArgs, "project"),
    CommandSpec("style_template_apply", "Apply any built-in or custom Style Template to a project, wiring 3-track prompts, engine/LoRAs, Style Lock v2 guards, and lettering fonts with live Desktop sync.", StyleTemplateApplyArgs, "project"),
]

COMMAND_SPEC_MAP: dict[str, CommandSpec] = {c.name: c for c in COMMAND_SPECS}


def _clean_json_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    return model_cls.model_json_schema()


def _sanitize_schema_for_gemini(node: Any, defs: dict[str, Any]) -> Any:
    """Dereference `$ref`, collapse `anyOf` nullables, and strip `$defs`/`title` for Gemini Function Calling."""
    if isinstance(node, list):
        return [_sanitize_schema_for_gemini(item, defs) for item in node]
    if not isinstance(node, dict):
        return node

    # Resolve $ref directly from $defs
    if "$ref" in node:
        ref_name = str(node["$ref"]).split("/")[-1]
        target = defs.get(ref_name)
        merged = dict(target) if isinstance(target, dict) else {"type": "object"}
        for k, v in node.items():
            if k != "$ref":
                merged[k] = v
        return _sanitize_schema_for_gemini(merged, defs)

    # Collapse Pydantic v2 `anyOf` / `oneOf` nullables into Gemini nullable schema
    for union_key in ("anyOf", "oneOf"):
        if union_key in node and isinstance(node[union_key], list):
            variants = node[union_key]
            non_null = [v for v in variants if not (isinstance(v, dict) and v.get("type") == "null")]
            has_null = len(non_null) < len(variants)
            chosen = dict(non_null[0]) if non_null else {"type": "string"}
            for k, v in node.items():
                if k not in (union_key, "title", "$defs"):
                    chosen.setdefault(k, v)
            cleaned = _sanitize_schema_for_gemini(chosen, defs)
            if isinstance(cleaned, dict) and has_null:
                cleaned["nullable"] = True
            return cleaned

    if "allOf" in node and isinstance(node["allOf"], list) and node["allOf"]:
        merged_all: dict[str, Any] = {}
        for sub in node["allOf"]:
            if isinstance(sub, dict):
                merged_all.update(sub)
        for k, v in node.items():
            if k != "allOf":
                merged_all.setdefault(k, v)
        return _sanitize_schema_for_gemini(merged_all, defs)

    unsupported = {
        "$defs",
        "title",
        "additionalProperties",
        "default",
        "minItems",
        "maxItems",
        "minLength",
        "maxLength",
        "pattern",
        "examples",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "uniqueItems",
        "prefixItems",
        "format",
    }
    out: dict[str, Any] = {}
    for k, v in node.items():
        if k in unsupported:
            continue
        if k == "const":
            out["enum"] = [v]
            if "type" not in out:
                out["type"] = "string" if isinstance(v, str) else ("boolean" if isinstance(v, bool) else ("integer" if isinstance(v, int) else "number"))
            continue
        if k == "properties" and isinstance(v, dict):
            out["properties"] = {pk: _sanitize_schema_for_gemini(pv, defs) for pk, pv in v.items()}
        elif k == "items":
            out["items"] = _sanitize_schema_for_gemini(v, defs)
        else:
            out[k] = _sanitize_schema_for_gemini(v, defs)

    if out.get("type") == "object" and "properties" not in out:
        out["properties"] = {}
    if out.get("type") == "array" and (not isinstance(out.get("items"), dict) or "type" not in out["items"]):
        out["items"] = {"type": "string"}
    return out


def export_openai_tools() -> list[dict[str, Any]]:
    """Export OpenAI Function Calling `tools` array directly from Pydantic schemas."""
    return [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": _clean_json_schema(spec.schema_model),
            },
        }
        for spec in COMMAND_SPECS
    ]


def export_gemini_tools() -> list[dict[str, Any]]:
    """Export Google Gemini Function Calling `function_declarations` with sanitized OpenAPI schemas."""
    decls = []
    for spec in COMMAND_SPECS:
        raw = _clean_json_schema(spec.schema_model)
        defs = raw.get("$defs") if isinstance(raw.get("$defs"), dict) else {}
        sanitized = _sanitize_schema_for_gemini(raw, defs)
        decls.append(
            {
                "name": spec.name,
                "description": spec.description,
                "parameters": sanitized,
            }
        )
    return [{"function_declarations": decls}]


def export_mcp_tools() -> list[dict[str, Any]]:
    """Export standard MCP `tools/list` definitions."""
    return [
        {
            "name": spec.name,
            "description": spec.description,
            "inputSchema": _clean_json_schema(spec.schema_model),
        }
        for spec in COMMAND_SPECS
    ]


def _bbox_to_mask_data_url(width: int, height: int, bbox: list[float]) -> str:
    """Create a black/white mask PNG data URL from normalized (<=1) or pixel [x0, y0, x1, y1] bbox."""
    x0, y0, x1, y1 = [float(v) for v in bbox]
    if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.05:
        x0, x1 = x0 * width, x1 * width
        y0, y1 = y0 * height, y1 * height
    ix0, ix1 = sorted((max(0, int(round(x0))), min(width, int(round(x1)))))
    iy0, iy1 = sorted((max(0, int(round(y0))), min(height, int(round(y1)))))
    mask = Image.new("L", (max(1, width), max(1, height)), 0)
    ImageDraw.Draw(mask).rectangle([ix0, iy0, max(ix0 + 1, ix1), max(iy0 + 1, iy1)], fill=255)
    buf = io.BytesIO()
    mask.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# ============================================================================
# 3. Unified Command Bus Executor
# ============================================================================

class WorkbenchCommandBus:
    """Executes all 22 strong-typed workbench commands against local state & broadcasts live WS events."""

    def __init__(
        self,
        *,
        projects_dir: Path,
        comfy_url: str,
        session_getter: Callable[[], aiohttp.ClientSession],
        job_manager: WorkbenchJobManager,
        event_hub: WorkbenchEventHub,
        lora_downloader: LoraDownloadManager | None = None,
    ) -> None:
        self.projects_dir = projects_dir
        self.comfy_url = comfy_url
        self._session_getter = session_getter
        self.job_manager = job_manager
        self.event_hub = event_hub
        self.lora_downloader = lora_downloader or LoraDownloadManager(event_hub=event_hub)

    def _find_panel_page(self, project_id: str, panel_id: str) -> int:
        pdir = _resolve_project_dir(self.projects_dir, project_id)
        manifest = _read_json(pdir / "manifest.json") or {}
        for pg in manifest.get("pages") or []:
            for pnl in pg.get("panels") or []:
                if pnl.get("id") == panel_id:
                    return int(pg.get("page") or 1)
        return 1

    async def execute(self, name: str, raw_args: dict[str, Any] | None = None, *, origin: str = "ai") -> dict[str, Any]:
        spec = COMMAND_SPEC_MAP.get(name)
        if spec is None:
            raise ValueError(f"Unknown workbench command: '{name}'")
        args = spec.schema_model.model_validate(raw_args or {})
        handler: Callable[[Any, str], Awaitable[dict[str, Any]]] = getattr(self, f"_cmd_{name}")
        return await handler(args, origin)

    # ---- Project & Workflow ----

    async def _cmd_project_list(self, args: ProjectListArgs, origin: str) -> dict[str, Any]:
        projects = list_all_projects(self.projects_dir)[: args.limit]
        return {"projects": projects, "total": len(projects)}

    async def _cmd_project_open(self, args: ProjectOpenArgs, origin: str) -> dict[str, Any]:
        detail = get_project_detail(self.projects_dir, args.project_id)
        await self.event_hub.broadcast(
            "project_opened",
            {"project_id": args.project_id, "page": args.page, "title": detail.get("title")},
            origin=origin,
        )
        return detail

    async def _cmd_project_create(self, args: ProjectCreateArgs, origin: str) -> dict[str, Any]:
        cfg = await asyncio.to_thread(create_project, self.projects_dir, args.model_dump(mode="json"))
        await self.event_hub.broadcast(
            "project_opened",
            {"project_id": cfg["project_id"], "page": 1, "title": cfg.get("title")},
            origin=origin,
        )
        hint = await asyncio.to_thread(
            build_next_hil_gate_hint, "project_create", cfg, projects_dir=self.projects_dir
        )
        if hint is not None:
            cfg = {**cfg, "next_hil_gate": hint}
        return cfg

    async def _cmd_project_get_config(self, args: ProjectGetConfigArgs, origin: str) -> dict[str, Any]:
        return await asyncio.to_thread(get_project_config, self.projects_dir, args.project_id)

    async def _cmd_project_update_config(self, args: ProjectUpdateConfigArgs, origin: str) -> dict[str, Any]:
        patch = {
            k: v
            for k, v in args.model_dump(mode="json").items()
            if k != "project_id" and v is not None
        }
        cfg = await asyncio.to_thread(update_project_config, self.projects_dir, args.project_id, patch)
        await self.event_hub.broadcast(
            "scene_patch",
            {"project_id": args.project_id, "reason": "project_config_updated", "reload_project": True},
            origin=origin,
        )
        return cfg

    async def _cmd_project_continue_pages(self, args: ProjectContinuePagesArgs, origin: str) -> dict[str, Any]:
        job = self.job_manager.start_continue_job(
            self._session_getter(),
            args.project_id,
            args.model_dump(mode="json"),
        )
        await self.event_hub.broadcast("job_event", {"action": "started", "job": job}, origin=origin)
        return job

    async def _cmd_page_regenerate(self, args: PageRegenerateArgs, origin: str) -> dict[str, Any]:
        job = self.job_manager.start_regenerate_pages_job(
            self._session_getter(),
            args.project_id,
            args.model_dump(mode="json"),
        )
        await self.event_hub.broadcast("job_event", {"action": "started", "job": job}, origin=origin)
        return job

    async def _cmd_novel_to_manga(self, args: NovelToMangaArgs, origin: str) -> dict[str, Any]:
        payload = args.model_dump(mode="json")
        payload["mode"] = "novel2manga"
        if args.auto_approve and not isinstance(payload.get("workflow_gates"), dict):
            payload["workflow_gates"] = {"auto_approve": True}
        job = self.job_manager.start_job(self._session_getter(), payload)
        await self.event_hub.broadcast("job_event", {"action": "started", "job": job}, origin=origin)
        return job

    async def _cmd_comic_to_manga(self, args: ComicToMangaArgs, origin: str) -> dict[str, Any]:
        payload = args.model_dump(mode="json")
        payload["mode"] = "manga2manga"
        if args.auto_approve and not isinstance(payload.get("workflow_gates"), dict):
            payload["workflow_gates"] = {"auto_approve": True}
        job = self.job_manager.start_job(self._session_getter(), payload)
        await self.event_hub.broadcast("job_event", {"action": "started", "job": job}, origin=origin)
        return job

    async def _cmd_job_status(self, args: JobStatusArgs, origin: str) -> dict[str, Any]:
        if args.job_id:
            job = self.job_manager.get_job(args.job_id)
            if not job:
                raise FileNotFoundError(f"Job '{args.job_id}' not found")
            return job
        return {"jobs": self.job_manager.list_jobs()[:20]}

    async def _cmd_job_cancel(self, args: JobCancelArgs, origin: str) -> dict[str, Any]:
        existing = self.job_manager.get_job(args.job_id)
        if existing and existing.get("status") != "running":
            return {"job_id": args.job_id, "status": existing["status"]}
        ok = self.job_manager.cancel_job(args.job_id)
        if not ok:
            raise FileNotFoundError(f"Job '{args.job_id}' not found")
        await self.event_hub.broadcast("job_event", {"action": "cancelled", "job_id": args.job_id}, origin=origin)
        return {"job_id": args.job_id, "status": "cancelled"}

    # ---- Per-Panel Params & Redraw ----

    async def _cmd_panel_get_params(self, args: PanelGetParamsArgs, origin: str) -> dict[str, Any]:
        pdir = _resolve_project_dir(self.projects_dir, args.project_id)
        manifest = _read_json(pdir / "manifest.json")
        if not isinstance(manifest, dict):
            raise FileNotFoundError(f"manifest.json not found in {args.project_id}")
        wb_meta = load_workbench_meta(pdir)
        for pg in manifest.get("pages") or []:
            for pnl in pg.get("panels") or []:
                if pnl.get("id") == args.panel_id:
                    return extract_panel_generation_params(pdir, manifest, pnl, wb_meta)
        raise FileNotFoundError(f"Panel '{args.panel_id}' not found in '{args.project_id}'")

    async def _cmd_panel_update_params(self, args: PanelUpdateParamsArgs, origin: str) -> dict[str, Any]:
        pdir = _resolve_project_dir(self.projects_dir, args.project_id)
        patch = {
            k: v
            for k, v in args.model_dump(mode="json").items()
            if k not in ("project_id", "panel_id") and v is not None
        }
        save_workbench_panel_params(pdir, args.panel_id, patch)
        full_params = await self._cmd_panel_get_params(
            PanelGetParamsArgs(project_id=args.project_id, panel_id=args.panel_id), origin
        )
        page_num = self._find_panel_page(args.project_id, args.panel_id)
        await self.event_hub.broadcast(
            "panel_params_updated",
            {
                "project_id": args.project_id,
                "page": page_num,
                "panel_id": args.panel_id,
                "generation_params": full_params,
            },
            origin=origin,
        )
        return {"panel_id": args.panel_id, "page": page_num, "generation_params": full_params}

    async def _cmd_panel_regenerate(self, args: PanelRegenerateArgs, origin: str) -> dict[str, Any]:
        existing = await self._cmd_panel_get_params(
            PanelGetParamsArgs(project_id=args.project_id, panel_id=args.panel_id), origin
        )
        overrides = {
            k: v
            for k, v in args.model_dump(mode="json").items()
            if v is not None and not (k == "edit_instruction" and v == "")
        }
        payload = {**existing, **overrides, "project_id": args.project_id, "panel_id": args.panel_id}
        res = await execute_panel_operation(
            session=self._session_getter(),
            projects_dir=self.projects_dir,
            comfy_url=self.comfy_url,
            payload=payload,
        )
        page_num = self._find_panel_page(args.project_id, args.panel_id)
        if res.get("status") == "done":
            await self.event_hub.broadcast(
                "panel_updated",
                {
                    "project_id": args.project_id,
                    "page": page_num,
                    "panel_id": args.panel_id,
                    "image_data_url": res.get("image_data_url"),
                    "image_url": res.get("image_url"),
                    "generation_params": res.get("generation_params"),
                    "seed": res.get("seed"),
                    "action": args.mode,
                },
                origin=origin,
            )
        return res

    async def _cmd_panel_inpaint(self, args: PanelInpaintArgs, origin: str) -> dict[str, Any]:
        target_kind = str(args.target_kind or "panel")
        target_id = str(args.target_id or args.panel_id or "standalone").strip()
        panel_id = str(args.panel_id or target_id).strip()
        project_id = str(args.project_id or "_scratch").strip()

        existing: dict[str, Any] = {}
        src_im: Image.Image | None = None
        if target_kind == "panel" and project_id != "_scratch":
            existing = await self._cmd_panel_get_params(
                PanelGetParamsArgs(project_id=project_id, panel_id=panel_id), origin
            )
            pdir = _resolve_project_dir(self.projects_dir, project_id)
            panel_png = pdir / "panels" / f"{panel_id}.png"
            if panel_png.is_file():
                src_im = Image.open(panel_png).convert("RGB")
        elif args.source_image_path:
            sp = Path(args.source_image_path).expanduser().resolve()
            if not sp.is_file():
                raise FileNotFoundError(f"Source image not found: {sp}")
            src_im = Image.open(sp).convert("RGB")
        elif args.source_image_data_url:
            raw_b64 = args.source_image_data_url.split(",", 1)[1] if "," in args.source_image_data_url else args.source_image_data_url
            src_im = Image.open(io.BytesIO(base64.b64decode(raw_b64))).convert("RGB")
        elif project_id != "_scratch":
            pdir = _resolve_project_dir(self.projects_dir, project_id)
            if target_kind == "character_ref":
                cand = pdir / "references" / f"ref_{target_id}.png"
                if cand.is_file():
                    src_im = Image.open(cand).convert("RGB")
            elif target_kind == "location_ref":
                for c in (pdir / "references" / f"ref_{target_id}_establishing.png", pdir / "references" / f"ref_{target_id}_wide.png"):
                    if c.is_file():
                        src_im = Image.open(c).convert("RGB")
                        break
            elif target_kind == "page":
                pg_n = int("".join(ch for ch in target_id if ch.isdigit()) or "1")
                cand = pdir / "pages" / f"page_{pg_n:02d}.png"
                if cand.is_file():
                    src_im = Image.open(cand).convert("RGB")

        mask_data_url = args.mask_data_url
        if not mask_data_url and args.mask_path:
            mp = Path(args.mask_path).expanduser().resolve()
            if not mp.is_file():
                raise FileNotFoundError(f"Mask image not found: {mp}")
            mask_data_url = "data:image/png;base64," + base64.b64encode(mp.read_bytes()).decode("ascii")
        if not mask_data_url and args.bbox:
            w_ref = src_im.width if src_im is not None else int(args.width or 1024)
            h_ref = src_im.height if src_im is not None else int(args.height or 1024)
            mask_data_url = _bbox_to_mask_data_url(w_ref, h_ref, args.bbox)
        if not mask_data_url:
            raise ValueError("Provide one of 'mask_path', 'mask_data_url', or 'bbox' [x0, y0, x1, y1].")

        payload: dict[str, Any] = {
            **existing,
            "project_id": project_id,
            "panel_id": panel_id,
            "target_kind": target_kind,
            "target_id": target_id,
            "mode": "inpaint",
            "edit_instruction": args.edit_instruction,
            "prompt_natural": args.prompt,
            "prompt_danbooru": args.prompt,
            "negative_prompt": args.negative_prompt or existing.get("negative_prompt") or "",
            "denoise": args.denoise,
            "feather_radius": args.feather_radius,
            "mask_expand": args.mask_expand,
            "inpaint_crop_only": args.inpaint_crop_only,
            "crop_padding": args.crop_padding,
            "keep_original_size": args.keep_original_size,
            "mask_image_data_url": mask_data_url,
        }
        if args.source_image_path:
            payload["source_image_path"] = args.source_image_path
        if args.source_image_data_url:
            payload["source_image_data_url"] = args.source_image_data_url
        for field_name in (
            "provider", "architecture", "model", "clip_name", "clip_device", "vae_name", "vae_tiled",
            "steps", "cfg", "sampler_name", "scheduler", "seed", "width", "height",
            "api_type", "base_url", "api_key",
        ):
            val = getattr(args, field_name)
            if val is not None:
                payload[field_name] = val
        if args.loras is not None:
            payload["loras"] = [l.model_dump(mode="json") for l in args.loras]

        res = await execute_panel_operation(
            session=self._session_getter(),
            projects_dir=self.projects_dir,
            comfy_url=self.comfy_url,
            payload=payload,
        )
        if res.get("status") == "done" and project_id != "_scratch":
            if target_kind == "panel":
                page_num = self._find_panel_page(project_id, panel_id)
                await self.event_hub.broadcast(
                    "panel_updated",
                    {
                        "project_id": project_id,
                        "page": page_num,
                        "panel_id": panel_id,
                        "image_data_url": res.get("image_data_url"),
                        "image_url": res.get("image_url"),
                        "generation_params": res.get("generation_params"),
                        "seed": res.get("seed"),
                        "action": "inpaint",
                    },
                    origin=origin,
                )
            else:
                await self.event_hub.broadcast(
                    "scene_patch",
                    {"project_id": project_id, "reason": f"inpaint_{target_kind}", "reload_project": True},
                    origin=origin,
                )
        return res

    async def _cmd_panel_rollback(self, args: PanelRollbackArgs, origin: str) -> dict[str, Any]:
        res = await asyncio.to_thread(rollback_panel_version, self.projects_dir, args.project_id, args.panel_id, args.version)
        page_num = self._find_panel_page(args.project_id, args.panel_id)
        full_params = res.get("generation_params") or await self._cmd_panel_get_params(
            PanelGetParamsArgs(project_id=args.project_id, panel_id=args.panel_id), origin
        )
        await self.event_hub.broadcast(
            "panel_updated",
            {
                "project_id": args.project_id,
                "page": page_num,
                "panel_id": args.panel_id,
                "image_data_url": res.get("image_data_url"),
                "image_url": res.get("image_url"),
                "generation_params": full_params,
                "action": "rollback",
                "version": args.version,
            },
            origin=origin,
        )
        return res

    async def _cmd_panel_bg_dedetail(self, args: PanelBgDedetailArgs, origin: str) -> dict[str, Any]:
        overrides = {
            k: v
            for k, v in args.model_dump(mode="json").items()
            if k not in ("project_id", "panel_id") and v is not None
        }
        res = await apply_panel_bg_dedetail(
            self._session_getter(),
            self.projects_dir,
            args.project_id,
            args.panel_id,
            self.comfy_url,
            overrides=overrides,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {
                "project_id": args.project_id,
                "page": res.get("page"),
                "panel_id": args.panel_id,
                "reason": "panel_bg_dedetail",
                "skipped": bool(res.get("skipped")),
                "fg_ratio": res.get("fg_ratio"),
                "active_version": res.get("active_version"),
                "reload_page": not bool(res.get("skipped")),
                "reload_project": not bool(res.get("skipped")),
            },
            origin=origin,
        )
        return res

    async def _cmd_panel_visual_qa(self, args: PanelVisualQaArgs, origin: str) -> dict[str, Any]:
        return await inspect_panel_visual_consistency(
            session=self._session_getter(),
            projects_dir=self.projects_dir,
            project_id=args.project_id,
            panel_id=args.panel_id,
            vlm_config=args.vlm_config,
            character_regions=args.character_regions,
            body_zones=args.body_zones,
            prev_panel_id=args.prev_panel_id,
            audit_scope=args.audit_scope,
            persist_qa=args.persist_qa,
        )

    async def _cmd_page_visual_qa(self, args: PageVisualQaArgs, origin: str) -> dict[str, Any]:
        return await inspect_page_visual_consistency(
            session=self._session_getter(),
            projects_dir=self.projects_dir,
            project_id=args.project_id,
            page=args.page,
            vlm_config=args.vlm_config,
            panel_character_regions=args.panel_character_regions,
            panel_body_zones=args.panel_body_zones,
            audit_scope=args.audit_scope,
            persist_qa=args.persist_qa,
        )

    async def _cmd_panel_auto_repair(self, args: PanelAutoRepairArgs, origin: str) -> dict[str, Any]:
        res = await repair_panel_defects(
            session=self._session_getter(),
            projects_dir=self.projects_dir,
            project_id=args.project_id,
            panel_id=args.panel_id,
            comfy_url=self.comfy_url,
            defects=args.defects,
            vlm_config=args.vlm_config,
            character_regions=args.character_regions,
            body_zones=args.body_zones,
            prev_panel_id=args.prev_panel_id,
            audit_scope=args.audit_scope,
            max_rounds=args.max_rounds,
            min_severity=args.min_severity,
            auto_rollback_on_regression=args.auto_rollback_on_regression,
            seed=args.seed,
        )
        if res.get("repaired") or res.get("rolled_back"):
            await self.event_hub.broadcast(
                "scene_patch",
                {
                    "project_id": args.project_id,
                    "page": res.get("page"),
                    "panel_id": args.panel_id,
                    "reason": "panel_auto_repair",
                    "status": res.get("status"),
                    "score_after": res.get("score_after"),
                    "reload_page": True,
                    "reload_project": True,
                },
                origin=origin,
            )
        return res

    # ---- Canvas & Lettering Control ----

    async def _cmd_canvas_get_state(self, args: CanvasGetStateArgs, origin: str) -> dict[str, Any]:
        return load_page_scene(self.projects_dir, args.project_id, args.page, refresh_panels=True)

    async def _cmd_bubble_add(self, args: BubbleAddArgs, origin: str) -> dict[str, Any]:
        bubble, scene = add_bubble(
            self.projects_dir,
            args.project_id,
            args.page,
            text=args.text,
            kind=args.kind,
            panel_id=args.panel_id,
            speaker=args.speaker,
            pos_x=args.pos_x,
            pos_y=args.pos_y,
            x=args.x,
            y=args.y,
            width=args.width,
            height=args.height,
            font_size=args.font_size,
            font_family=args.font_family,
            orientation=args.orientation,
            inverted=args.inverted,
            rotation=args.rotation,
            tail_target=args.tail_target,
            sfx_style=args.sfx_style,
            sfx_outline_color=args.sfx_outline_color,
            sfx_shadow=args.sfx_shadow,
            sfx_scale_y=args.sfx_scale_y,
        )
        await self.event_hub.broadcast(
            "bubble_added",
            {
                "project_id": args.project_id,
                "page": args.page,
                "revision": scene["revision"],
                "bubble": bubble,
            },
            origin=origin,
        )
        return {"bubble": bubble, "revision": scene["revision"], "total_bubbles": len(scene["bubbles"])}

    async def _cmd_bubble_update(self, args: BubbleUpdateArgs, origin: str) -> dict[str, Any]:
        patch = {
            k: v
            for k, v in args.model_dump(mode="json").items()
            if k not in ("project_id", "page", "bubble_id") and v is not None
        }
        bubble, scene = update_bubble(self.projects_dir, args.project_id, args.page, args.bubble_id, patch)
        await self.event_hub.broadcast(
            "bubble_updated",
            {
                "project_id": args.project_id,
                "page": args.page,
                "revision": scene["revision"],
                "bubble": bubble,
            },
            origin=origin,
        )
        return {"bubble": bubble, "revision": scene["revision"]}

    async def _cmd_bubble_move(self, args: BubbleMoveArgs, origin: str) -> dict[str, Any]:
        bubble, scene = move_bubble(
            self.projects_dir,
            args.project_id,
            args.page,
            args.bubble_id,
            x=args.x,
            y=args.y,
            pos_x=args.pos_x,
            pos_y=args.pos_y,
            width=args.width,
            height=args.height,
        )
        await self.event_hub.broadcast(
            "bubble_moved",
            {
                "project_id": args.project_id,
                "page": args.page,
                "revision": scene["revision"],
                "bubble": bubble,
            },
            origin=origin,
        )
        return {"bubble": bubble, "revision": scene["revision"]}

    async def _cmd_bubble_delete(self, args: BubbleDeleteArgs, origin: str) -> dict[str, Any]:
        scene = delete_bubble(self.projects_dir, args.project_id, args.page, args.bubble_id)
        await self.event_hub.broadcast(
            "bubble_deleted",
            {
                "project_id": args.project_id,
                "page": args.page,
                "revision": scene["revision"],
                "bubble_id": args.bubble_id,
            },
            origin=origin,
        )
        return {"deleted_bubble_id": args.bubble_id, "revision": scene["revision"], "remaining_bubbles": len(scene["bubbles"])}

    async def _cmd_page_reletter(self, args: PageReletterArgs, origin: str) -> dict[str, Any]:
        res = await asyncio.to_thread(reletter_project_offline, self.projects_dir, args.project_id)
        detail = get_project_detail(self.projects_dir, args.project_id)
        for pg in detail.get("pages") or []:
            rebuild_scene_from_manifest(self.projects_dir, args.project_id, int(pg["page"]))
        await self.event_hub.broadcast(
            "scene_patch",
            {"project_id": args.project_id, "reason": "reletter", "reload_page": True},
            origin=origin,
        )
        return res

    async def _cmd_project_set_lettering_font(
        self, args: ProjectSetLetteringFontArgs, origin: str
    ) -> dict[str, Any]:
        res = await asyncio.to_thread(
            apply_project_lettering_font,
            self.projects_dir,
            args.project_id,
            speech_font=args.speech_font,
            narration_font=args.narration_font,
            sfx_font=args.sfx_font,
            font_family=args.font_family,
            scope=args.scope,
            page=args.page,
            recompose=args.recompose,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {
                "project_id": args.project_id,
                "page": args.page,
                "reason": "lettering_font_updated",
                "lettering_fonts": res.get("lettering_fonts"),
                "affected_pages": res.get("affected_pages"),
                "reload_page": True,
                "reload_project": True,
            },
            origin=origin,
        )
        return res

    async def _cmd_page_compose(self, args: PageComposeArgs, origin: str) -> dict[str, Any]:
        res = await asyncio.to_thread(compose_project_artifacts, self.projects_dir, args.project_id)
        await self.event_hub.broadcast(
            "scene_patch",
            {"project_id": args.project_id, "reason": "compose", "desu_zip": res.get("desu_zip"), "pdf_url": res.get("pdf_url")},
            origin=origin,
        )
        return res

    async def _cmd_page_export_pdf(self, args: PageExportPdfArgs, origin: str) -> dict[str, Any]:
        return await asyncio.to_thread(
            export_project_publishing_suite, self.projects_dir, args.project_id,
            formats=["pdf"], language=args.language, allow_draft=args.allow_draft,
        )

    # ---- Observation & Catalog ----

    async def _cmd_page_snapshot(self, args: PageSnapshotArgs, origin: str) -> dict[str, Any]:
        return await asyncio.to_thread(
            make_page_snapshot,
            self.projects_dir,
            args.project_id,
            args.page,
            include_base64=args.include_base64,
            max_width=args.max_width,
        )

    async def _cmd_panel_snapshot(self, args: PanelSnapshotArgs, origin: str) -> dict[str, Any]:
        return await asyncio.to_thread(
            make_panel_snapshot,
            self.projects_dir,
            args.project_id,
            args.panel_id,
            include_base64=args.include_base64,
        )

    async def _cmd_catalog_models(self, args: CatalogModelsArgs, origin: str) -> dict[str, Any]:
        comfy_cat = await fetch_comfyui_catalog(self._session_getter(), args.comfy_url or self.comfy_url)
        return {
            "backends": get_backend_capabilities(comfy_cat),
            "styles": get_style_presets_catalog(),
        }

    # ---- 7-Step Decomposed Pipeline Commands ----

    async def _cmd_pipeline_status(self, args: PipelineStatusArgs, origin: str) -> dict[str, Any]:
        return await asyncio.to_thread(get_pipeline_status, self.projects_dir, args.project_id)

    async def _cmd_step_bible_extract(self, args: StepBibleExtractArgs, origin: str) -> dict[str, Any]:
        res = await asyncio.to_thread(
            run_step_bible_extract,
            self.projects_dir,
            args.project_id,
            planner_mode=args.planner_mode,
            overwrite=args.overwrite,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {"project_id": args.project_id, "reason": "bible_extract", "reload_project": True},
            origin=origin,
        )
        hint = await asyncio.to_thread(
            build_next_hil_gate_hint,
            "step_bible_extract",
            {"project_id": args.project_id, **(res if isinstance(res, dict) else {})},
            projects_dir=self.projects_dir,
        )
        if hint is not None and isinstance(res, dict):
            res = {**res, "next_hil_gate": hint}
        return res

    async def _cmd_step_ref_generate(self, args: StepRefGenerateArgs, origin: str) -> dict[str, Any]:
        ov = {
            k: v
            for k, v in args.model_dump(mode="json").items()
            if k in ("provider", "architecture", "model", "steps", "cfg", "seed") and v is not None
        }
        res = await run_step_ref_generate(
            session=self._session_getter(),
            projects_dir=self.projects_dir,
            comfy_url=self.comfy_url,
            project_id=args.project_id,
            target_type=args.target_type,
            target_id=args.target_id,
            sheet_layout=args.sheet_layout,
            params_override=ov,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {"project_id": args.project_id, "reason": "ref_generate", "reload_project": True},
            origin=origin,
        )
        hint = await asyncio.to_thread(
            build_next_hil_gate_hint,
            "step_ref_generate",
            {"project_id": args.project_id, **(res if isinstance(res, dict) else {})},
            projects_dir=self.projects_dir,
        )
        if hint is not None and isinstance(res, dict):
            res = {**res, "next_hil_gate": hint}
        return res

    async def _cmd_step_storyboard_plan(self, args: StepStoryboardPlanArgs, origin: str) -> dict[str, Any]:
        res = await asyncio.to_thread(
            run_step_storyboard_plan,
            self.projects_dir,
            args.project_id,
            pages=args.pages,
            include_cover=args.include_cover,
            cover_full_color=args.cover_full_color,
            redraw_mode=args.redraw_mode,
            redraw_layout_mode=args.redraw_layout_mode,
            panels_per_page=args.panels_per_page,
            source_inputs=args.source_inputs,
            page_start=args.page_start, page_end=args.page_end, page_range=args.page_range,
            fidelity=args.fidelity,
            planner_mode=args.planner_mode,
            pacing_mode=args.pacing_mode,
            append=args.append,
            story_excerpt=args.story_excerpt,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {"project_id": args.project_id, "reason": "storyboard_plan", "reload_project": True},
            origin=origin,
        )
        hint = await asyncio.to_thread(
            build_next_hil_gate_hint,
            "step_storyboard_plan",
            {"project_id": args.project_id, **(res if isinstance(res, dict) else {})},
            projects_dir=self.projects_dir,
        )
        if hint is not None and isinstance(res, dict):
            res = {**res, "next_hil_gate": hint}
        return res

    async def _cmd_step_storyboard_update(self, args: StepStoryboardUpdateArgs, origin: str) -> dict[str, Any]:
        res = await asyncio.to_thread(
            update_storyboard_page,
            self.projects_dir,
            args.project_id,
            args.page,
            template_id=args.template_id,
            summary=args.summary,
            panels=args.panels,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {"project_id": args.project_id, "page": args.page, "reason": "storyboard_update", "reload_page": True},
            origin=origin,
        )
        return res

    async def _cmd_step_prompts_compile(self, args: StepPromptsCompileArgs, origin: str) -> dict[str, Any]:
        res = await asyncio.to_thread(
            run_step_prompts_compile,
            self.projects_dir,
            args.project_id,
            page=args.page,
            panel_id=args.panel_id,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {"project_id": args.project_id, "reason": "prompts_compile", "reload_project": True},
            origin=origin,
        )
        return res

    async def _cmd_step_postprocess(self, args: StepPostprocessArgs, origin: str) -> dict[str, Any]:
        if args.action == "bg_dedetail":
            raw = args.model_dump(mode="json")
            overrides = {k: raw[k] for k in BG_DEDETAIL_PARAM_KEYS if raw.get(k) is not None}
            res = await run_bg_dedetail_postprocess(
                self._session_getter(),
                self.projects_dir,
                args.project_id,
                self.comfy_url,
                pages=args.pages,
                panel_ids=args.panel_ids,
                overrides=overrides,
            )
        else:
            res = await asyncio.to_thread(
                run_step_postprocess,
                self.projects_dir,
                args.project_id,
                action=args.action,
                pages=args.pages,
                screentone_lpi=args.screentone_lpi,
                screentone_contrast=args.screentone_contrast,
                screentone_preset=args.screentone_preset,
            )
        await self.event_hub.broadcast(
            "scene_patch",
            {"project_id": args.project_id, "reason": f"postprocess_{args.action}", "reload_page": True, "reload_project": True},
            origin=origin,
        )
        return res

    async def _cmd_step_adaptation_outline(self, args: StepAdaptationOutlineArgs, origin: str) -> dict[str, Any]:
        return await asyncio.to_thread(
            run_step_adaptation_outline,
            self.projects_dir,
            args.project_id,
            target_pages=args.target_pages,
            target_chars_per_page=args.target_chars_per_page,
        )

    async def _cmd_step_qa_validate(self, args: StepQaValidateArgs, origin: str) -> dict[str, Any]:
        return await asyncio.to_thread(run_step_qa_validate, self.projects_dir, args.project_id)

    async def _cmd_project_audit_continuity(self, args: ProjectAuditContinuityArgs, origin: str) -> dict[str, Any]:
        return await asyncio.to_thread(run_step_continuity_audit, self.projects_dir, args.project_id)

    # ---- LoRA Hub Recommendations & Downloads ----

    async def _cmd_lora_recommend(self, args: LoraRecommendArgs, origin: str) -> dict[str, Any]:
        return await asyncio.to_thread(
            recommend_loras,
            architecture=args.architecture,
            style_preset=args.style_preset,
            category=args.category,
            query=args.query,
            download_manager=self.lora_downloader,
        )

    async def _cmd_lora_download(self, args: LoraDownloadArgs, origin: str) -> dict[str, Any]:
        task = await self.lora_downloader.start_download(
            self._session_getter(),
            lora_id=args.lora_id,
            download_url=args.download_url,
            filename=args.filename,
            subdir=args.subdir,
            name=args.name,
            architecture=args.architecture,
        )
        if args.wait:
            return await self.lora_downloader.wait_for_task(task["id"])
        return task

    # ---- Character Template Library ----

    async def _cmd_character_template_list(self, args: CharacterTemplateListArgs, origin: str) -> dict[str, Any]:
        return await asyncio.to_thread(
            search_character_templates,
            query=args.query,
            tag=args.tag,
            tags=args.tags or None,
            tag_mode=args.tag_mode,
        )

    async def _cmd_character_template_save(self, args: CharacterTemplateSaveArgs, origin: str) -> dict[str, Any]:
        data = {k: v for k, v in args.model_dump(mode="json").items() if v is not None}
        tpl_id = str(data.pop("template_id", "") or "").strip()
        if tpl_id:
            return await asyncio.to_thread(update_character_template, tpl_id, data)
        return await asyncio.to_thread(
            create_character_template,
            data,
            projects_dir=self.projects_dir,
        )

    async def _cmd_character_template_apply(self, args: CharacterTemplateApplyArgs, origin: str) -> dict[str, Any]:
        res = await asyncio.to_thread(
            apply_template_to_project,
            self.projects_dir,
            args.template_id,
            args.project_id,
            target_character_id=args.target_character_id,
            mode=args.mode,
            apply_generation_params=args.apply_generation_params,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {
                "project_id": args.project_id,
                "reason": "character_template_applied",
                "template_id": args.template_id,
                "character_id": res.get("character_id"),
                "reload_project": True,
            },
            origin=origin,
        )
        return res

    # ---- Anti-Micro-Drift Linter, Pro Presets & Multi-Format Export Suite ----

    async def _cmd_characters_drift_lint(self, args: CharactersDriftLintArgs, origin: str) -> dict[str, Any]:
        target_chars: list[dict[str, Any]] = []
        full_project_chars: list[dict[str, Any]] = []
        source_mode = "draft"
        if isinstance(args.characters, list):
            target_chars = [c for c in args.characters if isinstance(c, dict)]
        elif args.template_id:
            source_mode = "template"
            tpl = await asyncio.to_thread(get_character_template, args.template_id)
            target_chars = [
                {
                    "id": tpl.get("id") or args.template_id,
                    "name": tpl.get("name") or args.template_id,
                    "slots": tpl.get("slots") or {},
                    "consistency_notes": tpl.get("consistency_notes") or "",
                }
            ]
        elif args.project_id:
            source_mode = "project"
            cfg = await asyncio.to_thread(get_project_config, self.projects_dir, args.project_id)
            full_project_chars = list(cfg.get("characters") or [])
            if args.character_id:
                target_chars = [c for c in full_project_chars if str(c.get("id") or "") == args.character_id]
                if not target_chars:
                    raise FileNotFoundError(f"Character '{args.character_id}' not found in '{args.project_id}'")
            else:
                target_chars = full_project_chars
        else:
            raise ValueError("Provide 'project_id', 'template_id', or 'characters'.")

        res = await asyncio.to_thread(lint_and_suggest_drift_clean, target_chars)
        if args.apply_clean and res.get("changes"):
            if source_mode == "project" and args.project_id:
                cleaned_by_id = {str(c.get("id") or ""): c for c in res["cleaned_characters"]}
                merged_cast = [cleaned_by_id.get(str(orig.get("id") or ""), orig) for orig in full_project_chars]
                await asyncio.to_thread(update_project_config, self.projects_dir, args.project_id, {"characters": merged_cast})
                res["applied"] = True
                await self.event_hub.broadcast(
                    "scene_patch",
                    {"project_id": args.project_id, "reason": "characters_drift_cleaned", "reload_project": True},
                    origin=origin,
                )
            elif source_mode == "template" and args.template_id and res["cleaned_characters"]:
                c0 = res["cleaned_characters"][0]
                await asyncio.to_thread(
                    update_character_template,
                    args.template_id,
                    {"slots": c0.get("slots"), "consistency_notes": c0.get("consistency_notes")},
                )
                res["applied"] = True
        return res

    async def _cmd_pro_preset_list(self, _args: ProPresetListArgs, _origin: str) -> dict[str, Any]:
        return list_pro_presets()

    async def _cmd_project_apply_pro_preset(self, args: ProjectApplyProPresetArgs, origin: str) -> dict[str, Any]:
        res = await asyncio.to_thread(
            apply_pro_preset_to_project,
            self.projects_dir,
            args.project_id,
            args.preset_id,
            apply_fonts=args.apply_fonts,
            recompile_prompts=args.recompile_prompts,
            recompose=args.recompose,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {
                "project_id": args.project_id,
                "reason": "pro_preset_applied",
                "preset_id": args.preset_id,
                "reload_project": True,
                "reload_page": bool(args.recompose),
            },
            origin=origin,
        )
        return res

    async def _cmd_page_export_webtoon(self, args: PageExportWebtoonArgs, origin: str) -> dict[str, Any]:
        res = await asyncio.to_thread(
            export_project_publishing_suite,
            self.projects_dir,
            args.project_id,
            formats=["webtoon"],
            allow_draft=args.allow_draft,
            webtoon_width=args.webtoon_width,
            webtoon_gutter=args.webtoon_gutter,
            webtoon_max_height=args.webtoon_max_height,
            recompose=args.recompose,
            language=args.language,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {
                "project_id": args.project_id,
                "reason": "export_webtoon",
                "language": res.get("language"),
                "webtoon_url": res.get("webtoon_url"),
                "reload_project": True,
            },
            origin=origin,
        )
        return res

    async def _cmd_page_export_cbz(self, args: PageExportCbzArgs, origin: str) -> dict[str, Any]:
        res = await asyncio.to_thread(
            export_project_publishing_suite,
            self.projects_dir,
            args.project_id,
            formats=["cbz"],
            allow_draft=args.allow_draft,
            recompose=args.recompose,
            language=args.language,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {
                "project_id": args.project_id,
                "reason": "export_cbz",
                "language": res.get("language"),
                "cbz_url": res.get("cbz_url"),
                "reload_project": True,
            },
            origin=origin,
        )
        return res

    async def _cmd_project_visual_qa(self, args: ProjectVisualQaArgs, _origin: str) -> dict[str, Any]:
        return await inspect_project_visual_consistency(
            session=self._session_getter(),
            projects_dir=self.projects_dir,
            project_id=args.project_id,
            vlm_config=args.vlm_config,
            audit_scope=args.audit_scope,
            persist_qa=args.persist_qa,
            pages=args.pages,
        )

    async def _cmd_page_smart_bubbles(self, args: PageSmartBubblesArgs, origin: str) -> dict[str, Any]:
        res = await asyncio.to_thread(
            apply_smart_bubbles_to_page,
            self.projects_dir,
            args.project_id,
            args.page,
            force_all=args.force_all,
            bubble_id=args.bubble_id,
            recompose=args.recompose,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {
                "project_id": args.project_id,
                "page": args.page,
                "reason": "smart_bubbles",
                "relocated_count": res.get("relocated_count", 0),
                "reload_page": True,
            },
            origin=origin,
        )
        return res

    async def _cmd_page_auto_repair(self, args: PageAutoRepairArgs, origin: str) -> dict[str, Any]:
        async def _on_panel_repaired(panel_res: dict[str, Any]) -> None:
            await self.event_hub.broadcast(
                "scene_patch",
                {
                    "project_id": args.project_id,
                    "page": args.page,
                    "panel_id": panel_res.get("panel_id"),
                    "reason": "page_auto_repair_panel",
                    "status": panel_res.get("status"),
                    "score_before": panel_res.get("score_before"),
                    "score_after": panel_res.get("score_after"),
                    "repaired": bool(panel_res.get("repaired")),
                    "rolled_back": bool(panel_res.get("rolled_back")),
                    "reload_page": True,
                    "reload_project": True,
                },
                origin=origin,
            )

        res = await repair_page_defects(
            session=self._session_getter(),
            projects_dir=self.projects_dir,
            project_id=args.project_id,
            page=args.page,
            comfy_url=self.comfy_url,
            panel_ids=args.panel_ids,
            max_panels=args.max_panels,
            max_rounds=args.max_rounds,
            min_severity=args.min_severity,
            audit_scope=args.audit_scope,
            auto_rollback_on_regression=args.auto_rollback_on_regression,
            vlm_config=args.vlm_config,
            seed=args.seed,
            on_panel_repaired=_on_panel_repaired,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {
                "project_id": args.project_id,
                "page": args.page,
                "reason": "page_auto_repair_complete",
                "status": res.get("status"),
                "score_before": res.get("score_before"),
                "score_after": res.get("score_after"),
                "repaired_count": res.get("repaired_count", 0),
                "reload_page": True,
                "reload_project": True,
            },
            origin=origin,
        )
        return res

    async def _cmd_studio_doctor(self, args: StudioDoctorArgs, _origin: str) -> dict[str, Any]:
        return await run_studio_doctor(
            session=self._session_getter(),
            comfy_url=args.comfy_url or self.comfy_url,
            projects_dir=self.projects_dir,
        )

    # ---- Milestone 4 Wave A: Visual FX, Live Layout Director, Director Chips & A/B Compare ----

    async def _cmd_sfx_preset_list(self, _args: SfxPresetListArgs, _origin: str) -> dict[str, Any]:
        return list_sfx_and_fx_presets()

    async def _cmd_panel_set_fx(self, args: PanelSetFxArgs, origin: str) -> dict[str, Any]:
        res = await asyncio.to_thread(
            set_panel_fx,
            self.projects_dir,
            args.project_id,
            args.panel_id,
            [layer.model_dump(mode="json") for layer in args.fx_layers],
            page=args.page,
            recompose=args.recompose,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {
                "project_id": args.project_id,
                "page": res.get("page"),
                "panel_id": args.panel_id,
                "reason": "panel_fx_updated",
                "fx_layers": res.get("fx_layers"),
                "reload_page": True,
            },
            origin=origin,
        )
        return res

    async def _cmd_page_add_sticker(self, args: PageAddStickerArgs, origin: str) -> dict[str, Any]:
        res = await asyncio.to_thread(
            add_page_sticker,
            self.projects_dir,
            args.project_id,
            args.page,
            kind=args.kind,
            panel_id=args.panel_id,
            x=args.x,
            y=args.y,
            pos_x=args.pos_x,
            pos_y=args.pos_y,
            size=args.size,
            rotation=args.rotation,
            color=args.color,
            opacity=args.opacity,
            recompose=args.recompose,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {
                "project_id": args.project_id,
                "page": args.page,
                "reason": "sticker_added",
                "sticker": res.get("sticker"),
                "reload_page": True,
            },
            origin=origin,
        )
        return res

    async def _cmd_page_delete_sticker(self, args: PageDeleteStickerArgs, origin: str) -> dict[str, Any]:
        res = await asyncio.to_thread(
            delete_page_sticker,
            self.projects_dir,
            args.project_id,
            args.page,
            args.sticker_id,
            recompose=args.recompose,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {
                "project_id": args.project_id,
                "page": args.page,
                "reason": "sticker_deleted",
                "deleted_sticker_id": args.sticker_id,
                "reload_page": True,
            },
            origin=origin,
        )
        return res

    async def _cmd_page_apply_layout_template(
        self, args: PageApplyLayoutTemplateArgs, origin: str
    ) -> dict[str, Any]:
        res = await asyncio.to_thread(
            apply_layout_template_to_page,
            self.projects_dir,
            args.project_id,
            args.page,
            args.template_id,
            recompose=args.recompose,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {
                "project_id": args.project_id,
                "page": args.page,
                "reason": "layout_template_applied",
                "template_id": args.template_id,
                "reload_page": True,
                "reload_project": True,
            },
            origin=origin,
        )
        return res

    async def _cmd_page_swap_panels(self, args: PageSwapPanelsArgs, origin: str) -> dict[str, Any]:
        res = await asyncio.to_thread(
            swap_page_panels,
            self.projects_dir,
            args.project_id,
            args.page,
            args.panel_a_id,
            args.panel_b_id,
            recompose=args.recompose,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {
                "project_id": args.project_id,
                "page": args.page,
                "reason": "panels_swapped",
                "panel_a_id": args.panel_a_id,
                "panel_b_id": args.panel_b_id,
                "reload_page": True,
                "reload_project": True,
            },
            origin=origin,
        )
        return res

    async def _cmd_page_update_style(self, args: PageUpdateStyleArgs, origin: str) -> dict[str, Any]:
        res = await asyncio.to_thread(
            update_page_style,
            self.projects_dir,
            args.project_id,
            args.page,
            page_mood=args.page_mood,
            border_width=args.border_width,
            gutter_scale=args.gutter_scale,
            panel_bleed_map=args.panel_bleed_map,
            recompose=args.recompose,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {
                "project_id": args.project_id,
                "page": args.page,
                "reason": "page_style_updated",
                "page_mood": res.get("page_mood"),
                "border_width": res.get("border_width"),
                "gutter_scale": res.get("gutter_scale"),
                "reload_page": True,
            },
            origin=origin,
        )
        return res

    async def _cmd_director_chips_catalog(self, _args: DirectorChipsCatalogArgs, _origin: str) -> dict[str, Any]:
        return list_director_chips()

    async def _cmd_panel_apply_director_chips(
        self, args: PanelApplyDirectorChipsArgs, origin: str
    ) -> dict[str, Any]:
        res = await asyncio.to_thread(
            apply_director_chips_to_panel,
            self.projects_dir,
            args.project_id,
            args.panel_id,
            args.chips,
        )
        await self.event_hub.broadcast(
            "panel_params_updated",
            {
                "project_id": args.project_id,
                "page": res.get("page"),
                "panel_id": args.panel_id,
                "generation_params": res.get("generation_params"),
            },
            origin=origin,
        )
        return res

    async def _cmd_panel_compare_versions(
        self, args: PanelCompareVersionsArgs, _origin: str
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            compare_panel_versions,
            self.projects_dir,
            args.project_id,
            args.panel_id,
            args.version_a,
            args.version_b,
        )

    # ---- Milestone 4 Wave B: Living Motion Manga Animatic & Global Multi-Language Localization ----

    async def _cmd_project_animatic_timeline(
        self, args: ProjectAnimaticTimelineArgs, _origin: str
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            build_animatic_timeline,
            self.projects_dir,
            args.project_id,
            language=args.language,
            pages=args.pages,
        )

    async def _cmd_page_export_animatic_html(
        self, args: PageExportAnimaticHtmlArgs, origin: str
    ) -> dict[str, Any]:
        res = await asyncio.to_thread(
            export_project_publishing_suite,
            self.projects_dir,
            args.project_id,
            formats=["animatic_html"],
            allow_draft=args.allow_draft,
            recompose=args.recompose,
            language=args.language,
            aspect=args.aspect,
            bgm_preset=args.bgm_preset,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {
                "project_id": args.project_id,
                "reason": "export_animatic_html",
                "language": res.get("language"),
                "animatic_html_url": res.get("animatic_html_url"),
                "reload_project": True,
            },
            origin=origin,
        )
        return res

    async def _cmd_project_localization_status(
        self, args: ProjectLocalizationStatusArgs, _origin: str
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            get_project_localization_status,
            self.projects_dir,
            args.project_id,
        )

    async def _cmd_project_localize_pages(
        self, args: ProjectLocalizePagesArgs, origin: str
    ) -> dict[str, Any]:
        res = await asyncio.to_thread(
            localize_project_pages,
            self.projects_dir,
            args.project_id,
            args.target_lang,
            pages=args.pages,
            use_llm=args.use_llm,
            llm_config=args.llm_config,
            glossary=args.glossary,
            activate=args.activate,
            recompose=args.recompose,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {
                "project_id": args.project_id,
                "reason": "project_localized",
                "target_lang": res.get("target_lang"),
                "active_language": res.get("active_language"),
                "available_languages": res.get("available_languages"),
                "reload_page": True,
                "reload_project": True,
            },
            origin=origin,
        )
        return res

    async def _cmd_project_set_language(
        self, args: ProjectSetLanguageArgs, origin: str
    ) -> dict[str, Any]:
        res = await asyncio.to_thread(
            set_project_active_language,
            self.projects_dir,
            args.project_id,
            args.language,
            recompose=args.recompose,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {
                "project_id": args.project_id,
                "reason": "language_switched",
                "active_language": res.get("active_language"),
                "available_languages": res.get("available_languages"),
                "reload_page": True,
                "reload_project": True,
            },
            origin=origin,
        )
        return res

    async def _cmd_project_update_translation(
        self, args: ProjectUpdateTranslationArgs, origin: str
    ) -> dict[str, Any]:
        res = await asyncio.to_thread(
            update_bubble_translation,
            self.projects_dir,
            args.project_id,
            args.page,
            args.bubble_id,
            args.language,
            args.text,
            recompose=args.recompose,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {
                "project_id": args.project_id,
                "page": args.page,
                "bubble_id": args.bubble_id,
                "language": res.get("language"),
                "reason": "translation_updated",
                "reload_page": True,
            },
            origin=origin,
        )
        return res

    # ---- Milestone 5: GPU VRAM Guard, gflow Status, Voice Casting, Zero-VRAM MP4 & Cloud Clips ----

    async def _cmd_vram_status(self, args: VramStatusArgs, _origin: str) -> dict[str, Any]:
        return await get_vram_status(args.comfy_url or self.comfy_url, session=self._session_getter())

    async def _cmd_vram_release(self, args: VramReleaseArgs, _origin: str) -> dict[str, Any]:
        return await release_vram(args.comfy_url or self.comfy_url, session=self._session_getter())

    async def _cmd_vram_set_policy(self, args: VramSetPolicyArgs, _origin: str) -> dict[str, Any]:
        updated = set_vram_policy(
            auto_release_enabled=args.auto_release_enabled,
            idle_timeout_sec=args.idle_timeout_sec,
        )
        status = await get_vram_status(self.comfy_url, session=self._session_getter())
        return {
            "ok": True,
            "auto_release_enabled": updated["auto_release_enabled"],
            "idle_timeout_sec": updated["idle_timeout_sec"],
            "status": status,
        }

    async def _cmd_gflow_status(self, _args: GflowStatusArgs, _origin: str) -> dict[str, Any]:
        return await asyncio.to_thread(get_gflow_status)

    async def _cmd_animatic_voice_cast(self, args: AnimaticVoiceCastArgs, _origin: str) -> dict[str, Any]:
        return await asyncio.to_thread(get_animatic_voice_cast, self.projects_dir, args.project_id, lang=args.lang)

    async def _cmd_animatic_set_voice_cast(self, args: AnimaticSetVoiceCastArgs, _origin: str) -> dict[str, Any]:
        return await asyncio.to_thread(
            set_animatic_voice_cast, self.projects_dir, args.project_id, args.voices, lang=args.lang
        )

    async def _cmd_project_export_animatic_mp4(
        self, args: ProjectExportAnimaticMp4Args, origin: str
    ) -> dict[str, Any]:
        job = self.job_manager.start_animatic_mp4_job(args.project_id, args.model_dump(mode="json"))
        await self.event_hub.broadcast("job_event", {"action": "started", "job": job}, origin=origin)
        return job

    async def _cmd_animatic_beat_gflow_video(
        self, args: AnimaticBeatGflowVideoArgs, origin: str
    ) -> dict[str, Any]:
        res = await asyncio.to_thread(
            upgrade_beat_gflow_video,
            self.projects_dir,
            args.project_id,
            panel_id=args.panel_id,
            page=args.page,
            model=args.model,
            duration=args.duration,
            aspect=args.aspect,
            prompt=args.prompt,
            max_credits=args.max_credits,
            confirm_spend=args.confirm_spend,
        )
        if res.get("ok") and not res.get("requires_confirmation"):
            await self.event_hub.broadcast(
                "scene_patch",
                {
                    "project_id": args.project_id,
                    "panel_id": args.panel_id,
                    "reason": "animatic_clip_upgraded",
                    "clip_url": res.get("clip_url"),
                    "reload_project": True,
                },
                origin=origin,
            )
        return res

    async def _cmd_animatic_list_clips(self, args: AnimaticListClipsArgs, _origin: str) -> dict[str, Any]:
        return await asyncio.to_thread(list_animatic_clips, self.projects_dir, args.project_id)

    async def _cmd_animatic_list_living_panels(
        self, args: AnimaticListLivingPanelsArgs, _origin: str
    ) -> dict[str, Any]:
        return await asyncio.to_thread(get_animatic_living_panels, self.projects_dir, args.project_id)

    async def _cmd_animatic_set_living_panel(
        self, args: AnimaticSetLivingPanelArgs, origin: str
    ) -> dict[str, Any]:
        res = await asyncio.to_thread(
            set_animatic_living_panel,
            self.projects_dir,
            args.project_id,
            panel_id=args.panel_id,
            page=args.page,
            mode=args.mode,
            preset=args.preset,
            atmosphere=args.atmosphere,
            intensity=args.intensity,
            loop=args.loop,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {
                "project_id": args.project_id,
                "page": res.get("page"),
                "panel_id": args.panel_id,
                "mode": res["panel"]["mode"],
                "preset": res["panel"]["preset"],
                "reason": "living_panel_updated",
                "reload_project": True,
            },
            origin=origin,
        )
        return res

    async def _cmd_list_redraw_modes(self, _args: ListRedrawModesArgs, _origin: str) -> dict[str, Any]:
        modes = list_comic_redraw_modes()
        return {"ok": True, "modes": modes, "redraw_modes": modes}

    async def _cmd_comic_source_inspect(self, args: ComicSourceInspectArgs, _origin: str) -> dict[str, Any]:
        p = resolve_source_path(args.path, self.projects_dir)
        return await asyncio.to_thread(
            inspect_comic_source,
            [p],
            page_start=args.page_start,
            page_end=args.page_end,
        )

    async def _cmd_project_source_page_info(self, args: ProjectSourcePageInfoArgs, _origin: str) -> dict[str, Any]:
        return await asyncio.to_thread(get_project_source_pages_info, self.projects_dir, args.project_id)

    async def _cmd_animatic_auto_populate_living_panels(
        self, args: AnimaticAutoPopulateLivingPanelsArgs, origin: str
    ) -> dict[str, Any]:
        res = await asyncio.to_thread(
            auto_populate_living_panels,
            self.projects_dir,
            args.project_id,
            overwrite=args.overwrite,
            max_per_page=args.max_per_page,
            target_ratio=args.target_ratio,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {
                "project_id": args.project_id,
                "reason": "living_panels_auto_populated",
                "assigned_count": res.get("assigned_count", 0),
                "configured_living_count": res.get("configured_living_count", 0),
                "reload_project": True,
            },
            origin=origin,
        )
        return res

    async def _cmd_bgm_list_presets(self, _args: BgmListPresetsArgs, _origin: str) -> dict[str, Any]:
        presets = list_bgm_presets()
        return {"ok": True, "presets": presets, "bgm_presets": presets}

    async def _cmd_project_studio_telemetry(
        self, args: ProjectStudioTelemetryArgs, _origin: str
    ) -> dict[str, Any]:
        return await asyncio.to_thread(compute_project_studio_telemetry, self.projects_dir, args.project_id)

    async def _cmd_page_ambient_palette(
        self, args: PageAmbientPaletteArgs, _origin: str
    ) -> dict[str, Any]:
        return await asyncio.to_thread(compute_page_ambient_palette, self.projects_dir, args.project_id, args.page)

    async def _cmd_page_audio_waveform(
        self, args: PageAudioWaveformArgs, _origin: str
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            compute_page_audio_waveform,
            self.projects_dir,
            args.project_id,
            args.page,
            lang=args.lang,
            bins=args.bins,
        )

    async def _cmd_project_export_collector_bundle(
        self, args: ProjectExportCollectorBundleArgs, origin: str
    ) -> dict[str, Any]:
        res = await asyncio.to_thread(
            export_project_collector_bundle,
            self.projects_dir,
            args.project_id,
            include_pages_png=args.include_pages_png,
            include_source_pages=args.include_source_pages,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {
                "project_id": args.project_id,
                "reason": "collector_bundle_exported",
                "download_url": res.get("download_url"),
                "filename": res.get("filename"),
                "size_bytes": res.get("size_bytes"),
            },
            origin=origin,
        )
        return res

    async def _cmd_project_export_share_poster(
        self, args: ProjectExportSharePosterArgs, origin: str
    ) -> dict[str, Any]:
        res = await asyncio.to_thread(
            export_project_share_poster,
            self.projects_dir,
            args.project_id,
            page=args.page,
            theme=args.theme,
            title_override=args.title_override,
            tagline=args.tagline,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {
                "project_id": args.project_id,
                "reason": "share_poster_exported",
                "download_url": res.get("download_url"),
                "filename": res.get("filename"),
                "size_bytes": res.get("size_bytes"),
            },
            origin=origin,
        )
        return res

    async def _cmd_sfx_list_presets(self, _args: SfxListPresetsArgs, _origin: str) -> dict[str, Any]:
        cues = list_comic_sfx_presets()
        return {"ok": True, "cues": cues, "sfx_presets": cues}

    async def _cmd_animatic_panel_layers(
        self, args: AnimaticPanelLayersArgs, _origin: str
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            ensure_panel_25d_layers,
            self.projects_dir,
            args.project_id,
            args.panel_id,
            force=args.force,
        )

    # ---- Milestone 10: Style Lock v2 (Style Bible, 0-VRAM Coherence Audit & Ink-Protected Tone Harmonizer) ----

    async def _cmd_style_lock_get(self, args: StyleLockGetArgs, _origin: str) -> dict[str, Any]:
        return await asyncio.to_thread(get_project_style_lock, self.projects_dir, args.project_id)

    async def _cmd_style_lock_update(self, args: StyleLockUpdateArgs, origin: str) -> dict[str, Any]:
        patch = {
            k: v
            for k, v in args.model_dump(mode="json").items()
            if k != "project_id" and v is not None
        }
        res = await asyncio.to_thread(update_project_style_lock, self.projects_dir, args.project_id, patch)
        await self.event_hub.broadcast(
            "scene_patch",
            {
                "project_id": args.project_id,
                "reason": "style_lock_updated",
                "master_style_anchor_path": (res.get("style_bible") or {}).get("master_style_anchor_path", ""),
                "reload_project": True,
            },
            origin=origin,
        )
        return res

    async def _cmd_style_coherence_audit(self, args: StyleCoherenceAuditArgs, _origin: str) -> dict[str, Any]:
        return await asyncio.to_thread(audit_project_style_coherence, self.projects_dir, args.project_id)

    async def _cmd_style_harmonize_pages(self, args: StyleHarmonizePagesArgs, origin: str) -> dict[str, Any]:
        res = await asyncio.to_thread(
            harmonize_project_scene_tone,
            self.projects_dir,
            args.project_id,
            pages=args.pages,
            strength=args.strength,
            backup=args.backup,
            revert=args.revert,
            recompose=args.recompose,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {
                "project_id": args.project_id,
                "reason": "scene_tone_harmonized",
                "reverted": bool(res.get("reverted")),
                "affected_pages": res.get("affected_pages", []),
                "panels_processed": res.get("panels_processed", 0),
                "reload_page": True,
                "reload_project": True,
            },
            origin=origin,
        )
        return res

    # ---- R7: Human-in-the-Loop (HIL) Confirmation Gates & Consultative Workflow Protocol ----

    async def _cmd_workflow_guide(self, args: WorkflowGuideArgs, _origin: str) -> dict[str, Any]:
        return await asyncio.to_thread(build_workflow_guide, mode=args.mode, pages=args.pages)

    async def _cmd_workflow_gate_status(self, args: WorkflowGateStatusArgs, _origin: str) -> dict[str, Any]:
        return await asyncio.to_thread(load_project_workflow_gates, self.projects_dir, args.project_id)

    async def _cmd_workflow_gate_confirm(self, args: WorkflowGateConfirmArgs, origin: str) -> dict[str, Any]:
        patch = {
            k: v
            for k, v in args.model_dump(mode="json").items()
            if k != "project_id" and v is not None
        }
        res = await asyncio.to_thread(update_project_workflow_gates, self.projects_dir, args.project_id, patch)
        await self.event_hub.broadcast(
            "scene_patch",
            {
                "project_id": args.project_id,
                "reason": "workflow_gates_updated",
                "auto_approve": bool(res.get("auto_approve")),
                "confirmed_gates": list(res.get("confirmed_gates") or []),
                "pending_gates": list(res.get("pending_gates") or []),
                "awaiting_gate": res.get("awaiting_gate"),
                "reload_project": True,
            },
            origin=origin,
        )
        return res

    # ---- R9: Mainstream Comic & Manga Style Template Library (画风模板库) ----

    async def _cmd_style_template_list(self, args: StyleTemplateListArgs, _origin: str) -> dict[str, Any]:
        return await asyncio.to_thread(
            list_style_templates,
            category=args.category,
            architecture=args.architecture,
            color_mode=args.color_mode,
            search=args.search,
            include_builtin=args.include_builtin,
            include_custom=args.include_custom,
        )

    async def _cmd_style_template_get(self, args: StyleTemplateGetArgs, _origin: str) -> dict[str, Any]:
        tpl = await asyncio.to_thread(get_style_template, args.template_id)
        return {"ok": True, "template": tpl}

    async def _cmd_style_template_create(self, args: StyleTemplateCreateArgs, origin: str) -> dict[str, Any]:
        tpl = await asyncio.to_thread(create_style_template, args.model_dump(mode="json"))
        await self.event_hub.broadcast(
            "scene_patch",
            {"reason": "style_template_created", "template_id": tpl["id"]},
            origin=origin,
        )
        return {"ok": True, "template": tpl}

    async def _cmd_style_template_update(self, args: StyleTemplateUpdateArgs, origin: str) -> dict[str, Any]:
        patch = {
            k: v
            for k, v in args.model_dump(mode="json").items()
            if k != "template_id" and v is not None
        }
        tpl = await asyncio.to_thread(update_style_template, args.template_id, patch)
        await self.event_hub.broadcast(
            "scene_patch",
            {"reason": "style_template_updated", "template_id": tpl["id"]},
            origin=origin,
        )
        return {"ok": True, "template": tpl}

    async def _cmd_style_template_delete(self, args: StyleTemplateDeleteArgs, origin: str) -> dict[str, Any]:
        res = await asyncio.to_thread(delete_style_template, args.template_id)
        await self.event_hub.broadcast(
            "scene_patch",
            {"reason": "style_template_deleted", "template_id": args.template_id},
            origin=origin,
        )
        return res

    async def _cmd_style_template_clone(self, args: StyleTemplateCloneArgs, origin: str) -> dict[str, Any]:
        tpl = await asyncio.to_thread(
            clone_style_template,
            args.template_id,
            new_name=args.new_name,
            overrides=args.overrides,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {"reason": "style_template_cloned", "template_id": tpl["id"], "source_template_id": args.template_id},
            origin=origin,
        )
        return {"ok": True, "template": tpl}

    async def _cmd_style_template_save_from_project(
        self, args: StyleTemplateSaveFromProjectArgs, origin: str
    ) -> dict[str, Any]:
        opts = {
            k: v
            for k, v in args.model_dump(mode="json").items()
            if k != "project_id" and v is not None
        }
        tpl = await asyncio.to_thread(save_style_template_from_project, self.projects_dir, args.project_id, opts)
        await self.event_hub.broadcast(
            "scene_patch",
            {"project_id": args.project_id, "reason": "style_template_saved_from_project", "template_id": tpl["id"]},
            origin=origin,
        )
        return {"ok": True, "template": tpl}

    async def _cmd_style_template_apply(self, args: StyleTemplateApplyArgs, origin: str) -> dict[str, Any]:
        res = await asyncio.to_thread(
            apply_style_template_to_project,
            self.projects_dir,
            args.project_id,
            args.template_id,
            apply_fonts=args.apply_fonts,
            recompile_prompts=args.recompile_prompts,
            recompose=args.recompose,
            sync_generation_defaults=args.sync_generation_defaults,
            sync_style_lock=args.sync_style_lock,
        )
        await self.event_hub.broadcast(
            "scene_patch",
            {
                "project_id": args.project_id,
                "reason": "style_template_applied",
                "template_id": args.template_id,
                "template_name": (res.get("template") or {}).get("name", ""),
                "reload_project": True,
                "reload_page": bool(args.recompose),
            },
            origin=origin,
        )
        return res


# ============================================================================
# 4. Smart Dual-Mode Client (Auto-Forward to Live Desktop Daemon OR Headless)
# ============================================================================

class DaemonOrHeadlessClient:
    """Used by MCP Server & CLI: forwards to live Desktop Daemon when open, else executes Headless."""

    def __init__(
        self,
        *,
        projects_dir: Path | None = None,
        comfy_url: str = "http://127.0.0.1:8088",
        force_headless: bool = False,
        origin: str = "ai",
    ) -> None:
        self.projects_dir = (projects_dir or (WORKSPACE_ROOT / "mangaflow_outputs")).resolve()
        self.comfy_url = comfy_url
        self.force_headless = force_headless
        self.origin = origin
        self._session: aiohttp.ClientSession | None = None
        self._bus: WorkbenchCommandBus | None = None

    async def _ensure_headless(self) -> WorkbenchCommandBus:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(ssl=make_ssl_context()),
                timeout=aiohttp.ClientTimeout(total=300),
            )
        if self._bus is None:
            jm = WorkbenchJobManager(self.projects_dir, self.comfy_url)
            hub = WorkbenchEventHub()
            self._bus = WorkbenchCommandBus(
                projects_dir=self.projects_dir,
                comfy_url=self.comfy_url,
                session_getter=lambda: self._session,  # type: ignore[return-value]
                job_manager=jm,
                event_hub=hub,
            )
        return self._bus

    async def close(self) -> None:
        if self._bus is not None:
            await self._bus.lora_downloader.shutdown()
        if self._session is not None and not self._session.closed:
            await self._session.close()

    async def invoke(self, tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Invoke a command: prefers live Desktop Daemon (live canvas sync!), else runs Headless."""
        if not self.force_headless:
            daemon = await probe_live_daemon(timeout_seconds=1.2)
            if daemon and daemon.get("url"):
                headers = {"Content-Type": "application/json"}
                if daemon.get("token"):
                    headers["Authorization"] = f"Bearer {daemon['token']}"
                timeout = aiohttp.ClientTimeout(total=360)
                async with aiohttp.ClientSession(timeout=timeout) as s:
                    async with s.post(
                        f"{daemon['url'].rstrip('/')}/api/workbench/tools/invoke",
                        headers=headers,
                        json={"name": tool_name, "arguments": arguments or {}, "origin": self.origin},
                    ) as resp:
                        body = await resp.json()
                        if resp.status >= 400:
                            raise RuntimeError(body.get("error") or f"Daemon HTTP {resp.status}")
                        return {"transport": "daemon", "daemon_url": daemon["url"], **body}

        bus = await self._ensure_headless()
        result = await bus.execute(tool_name, arguments or {}, origin=self.origin)
        return {"transport": "headless", "ok": True, "name": tool_name, "result": result}
