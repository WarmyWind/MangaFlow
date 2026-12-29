"""Strongly typed data models for MangaFlow projects, bibles, storyboards, and QA."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field


class ColorMode(str, Enum):
    MONOCHROME = "monochrome"                 # Direct B&W ink + screentone generation
    COLOR_TO_SCREENTONE = "color_to_screentone"  # Color gen -> s10/s11 black-hat + (4,2) screentone
    FULL_COLOR = "full_color"                 # Full-color anime / graphic novel
    WATERCOLOR = "watercolor"                 # Soft hand-painted watercolor / pastel ink
    DUOTONE = "duotone"                       # Monochrome ink + 1 accent spot color (e.g. crimson)
    INK_WASH = "ink_wash"                     # East Asian ink wash (水墨) with subtle color wash


class ReadingDirection(str, Enum):
    RTL = "rtl"  # Japanese manga standard: right-to-left, top-to-bottom
    LTR = "ltr"  # Western comic / Chinese manhua left-to-right


class TextOrientation(str, Enum):
    VERTICAL = "vertical"      # Traditional Japanese/CJK vertical right-to-left columns
    HORIZONTAL = "horizontal"  # Standard horizontal wrapped text


class PanelRole(str, Enum):
    ESTABLISHING = "establishing"  # Wide location opener
    SCENERY = "scenery"            # No-human atmosphere / passage of time
    FULL = "full"                  # Head-to-toe body & spatial relationship
    MEDIUM = "medium"              # Waist-up action / conversation
    CLOSEUP = "closeup"            # Head/face emotion
    INSERT = "insert"              # Hand / prop / eye detail
    IMPACT = "impact"              # Climax / Dutch angle / dynamic splash
    COVER = "cover"                # Title page / chapter splash


class BubbleKind(str, Enum):
    SPEECH = "speech"          # Standard superellipse/oval dialogue bubble with tail
    SHOUT = "shout"            # Spiky starburst shout/impact bubble
    THOUGHT = "thought"        # Scalloped cloud bubble with trailing dots
    WHISPER = "whisper"        # Dashed or soft-outline quiet bubble
    NARRATION = "narration"    # Rectangular caption box (white or inverted black)
    SYSTEM_UI = "system_ui"    # Game/fantasy status window box
    SFX = "sfx"                # Stylized outlined manga onomatopoeia
    TITLE = "title"            # Cover title / subtitle / badge


class RedrawMode(str, Enum):
    AUTO = "auto"                    # General style-preserving redraw
    COLORIZE = "colorize"            # B&W manga -> full color
    MONOCHROME_INK = "monochrome_ink"  # Color comic/webtoon -> B&W ink & screentone
    ARTIST_STYLE = "artist_style"    # Transfer to target artist / reference style sheets
    THREE_D_TO_2D = "3d_to_2d"       # 3D CG / Unreal / photorealistic stills -> authentic 2D manga
    TWO_D_TO_3D = "2d_to_3d"         # 2D manga/comic -> volumetric 3D CGI rendered comic
    GENRE_SHIFT = "genre_shift"      # Demographic/genre shift (e.g., Shonen -> Gritty Seinen, Shojo -> Seinen)
    REMASTER = "remaster"            # Rough sketch / low-res scan -> polished pro manga


class RedrawLayoutMode(str, Enum):
    PRESERVE = "preserve"    # Keep original page panel geometry scaled onto target canvas
    REPANEL = "repanel"      # Reflow extracted panels into professional polygon manga templates
    RECOMPOSE = "recompose"  # Reflow + cinematic director camera/composition re-staging pass


class SourceDomain(str, Enum):
    MANGA = "manga"
    WEBTOON = "webtoon"
    THREE_D = "3d_render"
    PHOTO = "photorealistic"
    SKETCH = "rough_sketch"


class StyleSpec(BaseModel):
    """Complete user-customizable visual style & typography specification."""

    preset: str = "monochrome_seinen"
    name: str = "青年黑白网点日漫"
    genre_tone: Literal["general", "seinen", "shonen", "shojo", "adult", "fantasy", "comedy", "noir", "retro"] = "seinen"
    color_mode: ColorMode = ColorMode.MONOCHROME
    accent_color: str = ""  # Used when color_mode == DUOTONE (e.g. "crimson red", "#b91c1c")
    art_style: str = "Japanese seinen manga, crisp G-pen ink lineart with varied line weight, authentic halftone screentone shading, dramatic cinematic lighting"
    artist_tags: list[str] = Field(default_factory=list)  # Optional fixed artist tags for Anima/SDXL
    style_reference_paths: list[str] = Field(default_factory=list)  # Optional 1-3 artist/style reference images!
    line_style: str = "clean bold ink linework, fine cross-hatching"
    color_palette: str = "pure black ink, crisp white paper, layered grayscale halftone screentones"
    anatomy_proportion: str = ""  # Optional proportion guidance (e.g. realistic 7.5-head seinen vs stylized shonen)
    extra_positive: str = ""
    extra_negative: str = ""
    style_template_id: str = ""       # Active MangaFlowStudio Style Template ID (optional)
    style_prompt_natural: str = ""    # Track A: MOSS / Nano Banana natural-language style prose
    style_tags_danbooru: str = ""     # Track B: Anima / SDXL Danbooru style tags
    style_negative_prompt: str = ""   # Track C: Style-specific anti-drift negative prompt
    is_anime_like: bool = True        # False for Western Superhero, Franco-Belgian Ligne Claire, Painterly Impasto
    loras: list[dict[str, Any]] = Field(default_factory=list)  # [{"name": "...", "strength": 0.6}]
    reading_direction: ReadingDirection = ReadingDirection.RTL
    text_orientation: TextOrientation = TextOrientation.VERTICAL
    screentone_preset: Literal["light", "medium", "dark", "rough"] = "medium"
    page_width: int = 1240   # High-res B5/A4 ratio (e.g., 1240x1754 at ~150dpi, scales cleanly to 300dpi)
    page_height: int = 1754
    page_width_mm: float = 210.0
    page_height_mm: float = 297.0
    margin: int = 44
    tier_gutter: int = 28    # Vertical gap between rows (strictly wider than col_gutter!)
    col_gutter: int = 14     # Horizontal gap between columns in the same row
    border_width: int = 4
    show_page_number: bool = True
    enable_pop_out: bool = True          # Allow dynamic subject frame-break ("破框") on IMPACT / opt-in panels
    bg_focus_strength: float = 0.65      # Color manga background DOF blur & focal contrast suppression (0.0 = off)
    font_dialogue: str = ""
    font_narration: str = ""
    font_sfx: str = ""


class CharacterLayeredSlots(BaseModel):
    """Frame-scoped character visual descriptors to prevent close-up clothing leakage."""

    head: str = Field(..., description="Face shape, eyes, hair cut/parting, bangs, ears, headwear — ALWAYS included")
    upper: str = Field("", description="Neckline, shirt/jacket/sleeves/torso accessories — included for medium/full")
    lower: str = Field("", description="Pants/skirt/stockings/shoes — ONLY included for full-body/wide shots")
    signature_anchor: str = Field("", description="Single unmistakable visual signature (e.g. top ahoge, floral twin hairpins, scar)")
    monochrome_translation: str = Field("", description="Grayscale/screentone value map replacing color words in B&W mode")
    canonical_palette: str = Field("", description="Locked full-color hair/eye/main-outfit color palette for non-monochrome modes")


class CharacterBible(BaseModel):
    """Consistent visual profile for a recurring character."""

    id: str
    name: str
    aliases: list[str] = Field(default_factory=list)
    role_summary: str = ""
    gender_tag: str = "1girl"  # Danbooru gender unit ("1girl", "1boy", "1other")
    age_appearance: str = ""
    height_cm: int | None = None
    slots: CharacterLayeredSlots
    state_variants: dict[str, str] = Field(default_factory=dict)  # e.g. {"battle_damaged": "...", "puppet": "..."}
    state_palettes: dict[str, str] = Field(default_factory=dict)  # state_name -> locked full-color outfit/hair palette
    anime_anchor: str = ""       # Optional anchor character + diff tags for local Anima/SDXL
    lora_name: str = ""          # Optional dedicated character LoRA for ComfyUI
    lora_trigger: str = ""
    lora_strength: float = 0.75
    reference_sheet_path: str | None = None
    reference_sheet_id: str | None = None
    state_reference_paths: dict[str, str] = Field(default_factory=dict)  # state_name -> dedicated reference sheet path


class LocationBible(BaseModel):
    """Consistent visual profile for a recurring setting/location."""

    id: str
    name: str
    time_of_day: str = "day"
    lighting: str = ""
    architecture_and_props: str = ""
    danbooru_tags: str = ""
    monochrome_translation: str = ""
    reference_sheet_paths: dict[str, str] = Field(default_factory=dict)  # {"wide": path, "reverse": path}
    reference_sheet_id: str | None = None


class TextOverlay(BaseModel):
    """Speech bubble, narration box, or stylized SFX anchored to a panel."""

    kind: BubbleKind = BubbleKind.SPEECH
    speaker: str = ""
    text: str
    pos: tuple[float, float] = (0.25, 0.20)       # Normalized (x, y) center inside panel bounding box
    tail_target: tuple[float, float] | None = None  # Normalized (x, y) point tail points toward
    font_size: int | None = None
    orientation: TextOrientation | None = None    # Override page default if needed
    rotation: float = 0.0                         # Useful for dynamic SFX
    inverted: bool = False                        # Black fill with white text (dramatic narration / hook)
    tail_style: Literal["auto", "curved", "electric", "none"] = "auto"
    reading_order: int = 1
    # Preserve Studio language tracks across pipeline model validation and relettering.
    translations: dict[str, str] = Field(default_factory=dict)
    translation_quality: dict[str, dict[str, Any]] = Field(default_factory=dict)
    translation_source: str | None = None
    needs_review: bool | None = None
    original_orientation: str | None = None


class PanelSpec(BaseModel):
    """Single manga panel with polygon geometry, directorial intent, prompts, and assets."""

    id: str
    page: int
    index_in_page: int  # 1-based in strict reading order!
    role: PanelRole = PanelRole.MEDIUM
    # Polygon vertices in page pixel coordinates [(x0, y0), (x1, y1), ...] (supports slanted/diagonal panels!)
    polygon: list[tuple[float, float]] = Field(default_factory=list)
    rect: tuple[int, int, int, int] = (0, 0, 0, 0)  # Bounding box (x, y, w, h)
    bleed: bool = False
    gen_size: tuple[int, int] = (1024, 1024)
    aspect_ratio: str = "1:1"

    # Directorial metadata
    beat_summary: str = ""
    location_id: str | None = None
    character_ids: list[str] = Field(default_factory=list)
    character_states: dict[str, str] = Field(default_factory=dict)  # char_id -> variant name
    camera_angle: str = "eye-level"  # eye-level / low-angle / high-angle / birds-eye / dutch-angle
    gaze_direction: str = "looking at another"  # avoid accidental looking_at_viewer
    action_and_expression: str = ""
    bubble_headroom_hint: str = ""  # Concrete overhead visual element to leave bubble space

    # Compiled prompts (automatically refreshed by PromptCompiler)
    prompt_natural: str = ""   # For Nano Banana / Gemini / OpenAI / Flux
    prompt_danbooru: str = ""  # For ComfyUI Anima / SDXL
    negative_prompt: str = ""

    # References & Redraw source
    reference_ids: list[str] = Field(default_factory=list)
    reference_groups: list[dict[str, Any]] = Field(default_factory=list)
    include_prev_panel_ref: bool = False
    redraw_source_path: str | None = None  # Original cropped panel for manga2manga mode
    redraw_denoise: float = 0.65
    redraw_mode: RedrawMode = RedrawMode.AUTO
    source_domain: SourceDomain = SourceDomain.MANGA
    pose_fidelity: Literal["auto", "strict", "balanced", "creative"] = "balanced"
    genre_shift_note: str = ""  # e.g. "Convert stylized shonen anime into gritty mature realistic seinen proportions & heavy ink hatching"
    source_erase_hints: str = ""  # Explicit legacy bubbles / SFX / watermarks / page numbers to erase cleanly during redraw
    redraw_layout_mode: str = "preserve"  # preserve | repanel | recompose

    # Text overlays
    texts: list[TextOverlay] = Field(default_factory=list)

    # Generation & QA runtime state
    seed: int = 0
    status: Literal["pending", "generated", "qa_passed", "needs_fix", "failed"] = "pending"
    image_path: str | None = None
    fg_mask_path: str | None = None  # Foreground subject cutout mask (e.g. BiRefNet) for lettering, pop-out & color DOF
    pop_out: bool | None = None      # None = auto on IMPACT when style.enable_pop_out; True/False = explicit override
    attempts: int = 0
    qa_score: float | None = None
    qa_feedback: str = ""
    error: str | None = None


class PageSpec(BaseModel):
    """Single manga page definition."""

    page: int
    template_id: str = ""
    summary: str = ""
    location_id: str | None = None
    scene_change: bool = False
    page_turn_hook: str = ""
    panels: list[PanelSpec] = Field(default_factory=list)
    composed_image_path: str | None = None
    source_manga_page_path: str | None = None  # For manga2manga mode
    active_language: str | None = None
    available_languages: list[str] = Field(default_factory=list)
    source_page_number: int | None = None  # Original book, independent of the project page index.
    source_page_numbers: list[int] = Field(default_factory=list)  # All contributors to a repanelled page.
    color_mode_override: ColorMode | None = None  # e.g., FULL_COLOR magazine lead cover + MONOCHROME interior!


class QAIssue(BaseModel):
    panel_id: str
    severity: Literal["must", "nice"] = "must"
    category: Literal["character", "scene", "composition", "style", "anatomy", "text_leak", "bubble"] = "character"
    issue: str
    suggestion: str
    repair_action: Literal["regenerate_t2i", "i2i_refine", "adjust_bubble", "manual"] = "regenerate_t2i"
    negative_additions: list[str] = Field(default_factory=list)


class QAReport(BaseModel):
    round_no: int
    overall_score: float
    scores: dict[str, float] = Field(default_factory=dict)
    passed: bool = False
    issues: list[QAIssue] = Field(default_factory=list)
    notes: str = ""


class ProjectManifest(BaseModel):
    """Complete resumable project state for both novel2manga and manga2manga workflows."""

    project_id: str
    title: str
    subtitle: str = ""
    mode: Literal["novel2manga", "manga2manga"] = "novel2manga"
    language: str = "zh"
    style: StyleSpec = Field(default_factory=StyleSpec)
    source_story: str = ""
    source_pages: list[str] = Field(default_factory=list)
    characters: list[CharacterBible] = Field(default_factory=list)
    locations: list[LocationBible] = Field(default_factory=list)
    pages: list[PageSpec] = Field(default_factory=list)
    qa_history: list[QAReport] = Field(default_factory=list)
    desu_project_zip: str | None = None
    output_pdf: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def get_character(self, char_id: str) -> CharacterBible | None:
        return next((c for c in self.characters if c.id == char_id), None)

    def get_location(self, loc_id: str) -> LocationBible | None:
        return next((l for l in self.locations if l.id == loc_id), None)

    def all_panels(self) -> list[PanelSpec]:
        return [panel for page in self.pages for panel in page.panels]

    def get_panel(self, panel_id: str) -> PanelSpec | None:
        for page in self.pages:
            for panel in page.panels:
                if panel.id == panel_id:
                    return panel
        return None
