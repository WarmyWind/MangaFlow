export type ThemeMode = 'dark' | 'light';
export type StudioMode = 'easy' | 'pro';
export type StudioTool = 'select' | 'pan' | 'inpaint';
export type ProviderId = 'comfyui' | 'external_api';
export type ComfyArchitecture = 'anima' | 'moss_image' | 'sdxl' | 'flux' | 'custom';
export type BubbleKind =
  | 'speech'
  | 'shout'
  | 'thought'
  | 'whisper'
  | 'narration'
  | 'system_ui'
  | 'sfx'
  | 'title';
export type TextOrientation = 'vertical' | 'horizontal';

export interface LoraItem {
  name: string;
  normalized_path?: string;
  display_name: string;
  family: string;
  category: string;
  is_anima: boolean;
  is_moss?: boolean;
}

export interface LoraBinding {
  name: string;
  strength: number;
  enabled: boolean;
  trigger?: string;
}

export interface LoraHubConfig {
  loras_dir: string;
  comfyui_loras_dir: string;
  civitai_api_key_set: boolean;
  civitai_api_key_masked: string;
  hf_token_set: boolean;
  hf_token_masked: string;
  allow_relaxed_ssl: boolean;
  default_search_source: 'civitai' | 'huggingface';
  installed_count: number;
}

export interface LoraCatalogItem {
  id: string;
  source: 'huggingface' | 'civitai' | string;
  name: string;
  title_zh: string;
  architecture: string;
  base_model: string;
  category: 'style' | 'character_ref' | 'edit' | 'control' | 'speed' | string;
  style_tags: string[];
  recommended_weight: number;
  trigger_words: string[];
  size_mb: number;
  filename: string;
  subdir: string;
  expected_rel_path: string;
  download_url: string;
  repo_url: string;
  reason_zh: string;
  installed: boolean;
  installed_rel_path: string;
  match_score?: number;
  match_reason?: string;
  is_top_match?: boolean;
  downloads?: number;
  likes?: number;
  preview_url?: string;
  preview_proxy_url?: string;
  modelId?: number;
  modelVersionId?: number;
}

export interface LoraDownloadTask {
  id: string;
  lora_id: string;
  name: string;
  filename: string;
  subdir: string;
  dest_path: string;
  comfy_rel_path: string;
  url: string;
  status: 'queued' | 'downloading' | 'done' | 'error';
  downloaded_bytes: number;
  total_bytes: number;
  progress_pct: number;
  speed_mbps: number;
  error: string | null;
  created_at: string;
  updated_at: string;
}

export interface LoraRecommendResponse {
  loras_dir: string;
  config: LoraHubConfig;
  installed_count: number;
  items: LoraCatalogItem[];
  downloads: LoraDownloadTask[];
}

export interface LoraSearchResponse {
  source: 'civitai' | 'huggingface';
  query: string;
  architecture: string;
  loras_dir: string;
  civitai_api_key_set?: boolean;
  items: LoraCatalogItem[];
}

export interface ComfyPreset {
  id: string;
  label: string;
  architecture?: ComfyArchitecture;
  unet_name: string;
  clip_name: string;
  clip_type: string;
  vae_name: string;
  steps: number;
  cfg: number;
  sampler_name: string;
  scheduler: string;
  flow_shift?: number;
}

export interface ArchitectureOption {
  id: ComfyArchitecture;
  label: string;
}

export interface BucketOption {
  label: string;
  width: number;
  height: number;
  aspect: string;
}

export interface NamedOption {
  id: string;
  label: string;
}

export interface StylePreset {
  id: string;
  name: string;
  color_mode: string;
  genre_tone?: string;
  reading_direction?: string;
  text_orientation?: string;
  art_style?: string;
}

export interface VramInfo {
  device: string;
  total_gb: number;
  free_gb: number;
}

export type RedrawLayoutMode = 'preserve' | 'repanel' | 'recompose';

export interface RedrawOptions {
  redraw_layout_mode?: RedrawLayoutMode;
  panels_per_page?: number;
}

export interface NovelSelection {
  chapter?: number;
  chapter_range?: string;
}

export interface RecommendedEngine {
  architecture: 'moss_image' | 'anima';
  model?: string;
  clip_name?: string;
  vae_name?: string;
  reason: string;
}

export interface BackendCapabilities {
  comfyui: {
    recommended_default?: RecommendedEngine;
    id: 'comfyui';
    name: string;
    online: boolean;
    base_url: string;
    architectures: ArchitectureOption[];
    models: string[];
    unets: string[];
    checkpoints: string[];
    loras: LoraItem[];
    samplers: string[];
    schedulers: string[];
    vaes: string[];
    clips: string[];
    upscalers: string[];
    presets: ComfyPreset[];
    vram: VramInfo | null;
  };
  external_api: {
    id: 'external_api';
    name: string;
    online: boolean;
    google_env_ready: boolean;
    openai_env_ready: boolean;
    nano_banana_models: NamedOption[];
    openai_models: NamedOption[];
  };
  buckets: BucketOption[];
  redraw_modes: NamedOption[];
  redraw_layout_modes: NamedOption[];
}

export interface WorkspaceSource {
  name: string;
  path: string;
  size_bytes: number;
  kind: string;
  page_count?: number;
}

export interface ProjectSummary {
  id: string;
  title: string;
  mode: 'novel2manga' | 'manga2manga' | string;
  style: string;
  color_mode: string;
  provider: string;
  pages_count: number;
  total_panels: number;
  completed_panels: number;
  desu_zip: string | null;
  pdf_url: string | null;
  thumb_url: string;
  cover_url?: string | null;
  living_panels_count?: number;
  has_source_pages?: boolean;
  bgm_preset?: string;
  mtime: number;
}

export interface PanelRefAsset {
  name: string;
  role?: string;
  path: string;
  url: string;
}

export interface PanelVersionEntry {
  version: number;
  action?: string;
  provider?: string;
  model?: string;
  seed?: number;
  timestamp?: string;
  archived_path?: string;
  image_url?: string;
  generation_params?: Partial<PanelGenerationParams>;
}

export interface PanelGenerationParams {
  panel_id: string;
  page: number;
  index_in_page: number;
  role: string;
  status: string;
  provider: ProviderId;
  model: string;
  architecture: ComfyArchitecture | string;
  clip_name: string;
  clip_device?: 'default' | 'cpu';
  vae_name: string;
  vae_tiled?: boolean;
  flow_shift?: number | null;
  loras: LoraBinding[];
  steps: number;
  cfg: number;
  sampler_name: string;
  scheduler: string;
  seed: number;
  width: number;
  height: number;
  aspect_ratio: string;
  denoise: number;
  redraw_mode: string;
  prompt_natural: string;
  prompt_danbooru: string;
  negative_prompt: string;
  beat_summary: string;
  qa_score: number | null;
  qa_feedback: string;
  qa_domain_scores?: VisualQaDomainScores | null;
  qa_defects?: VisualQaDefect[];
  qa_unverified_dimensions?: string[];
  qa_passed?: boolean | null;
  enable_pop_out?: boolean;
  bg_focus_strength?: number;
  style_overrides?: {
    enable_pop_out?: boolean;
    bg_focus_strength?: number;
    [key: string]: unknown;
  };
  active_version?: number | null;
  director_chips?: string[];
  references: PanelRefAsset[];
  versions: PanelVersionEntry[];
  image_url: string;
  // Optional external API settings
  api_type?: 'nano_banana' | 'openai_compat';
  protocol?: string;
  image_size?: string;
  base_url?: string;
  api_key?: string;
  // BiRefNet Foreground-Protected Background-Only De-detailing
  bg_dedetail_enabled?: boolean;
  bg_dedetail_denoise?: number;
  bg_dedetail_tweaker_lora?: string;
  bg_dedetail_tweaker_strength?: number;
  bg_dedetail_style_lora?: string;
  bg_dedetail_style_strength?: number;
  bg_dedetail_fg_expand?: number;
  bg_dedetail_feather?: number;
  bg_dedetail_steps?: number;
  bg_dedetail_cfg?: number;
  bg_dedetail_prompt?: string;
}

export interface PanelBgDedetailResponse {
  ok: boolean;
  panel_id: string;
  page: number;
  skipped: boolean;
  skip_reason?: string;
  message?: string;
  fg_ratio: number;
  seed?: number;
  elapsed_s?: number;
  image_url: string;
  image_data_url?: string;
  active_version?: number | null;
  generation_params: PanelGenerationParams;
  version_entry?: PanelVersionEntry | null;
  meta?: Record<string, unknown>;
}

export interface ProjectPageInfo {
  page: number;
  template_id: string;
  summary: string;
  total_panels: number;
  completed_panels: number;
  progress_pct: number;
  composed_url: string;
  preview_url: string;
  has_source_page?: boolean;
  source_page_number?: number | null;
  source_page_numbers?: number[];
  source_page_url?: string | null;
  panels: (PanelGenerationParams & {
    rect: [number, number, number, number];
    polygon: [number, number][];
    texts: unknown[];
  })[];
}

export interface CharacterSummary {
  id: string;
  name: string;
  role_summary: string;
  lora_name: string;
  lora_strength: number;
  ref_url: string;
}

export interface LocationSummary {
  id: string;
  name: string;
  time_of_day: string;
  ref_url: string;
}

export interface ProjectDetail {
  id: string;
  title: string;
  mode: string;
  language: string;
  style: {
    preset?: string;
    name?: string;
    color_mode?: string;
    enable_pop_out?: boolean;
    bg_focus_strength?: number;
    style_template_id?: string | null;
    style_template_name?: string | null;
    [key: string]: unknown;
  };
  desu_zip: string | null;
  pdf_url: string | null;
  webtoon_url?: string | null;
  webtoon_urls?: string[];
  cbz_url?: string | null;
  animatic_html_url?: string | null;
  active_language?: LocalizationLangCode | string;
  available_languages?: string[];
  pages: ProjectPageInfo[];
  characters: CharacterSummary[];
  locations: LocationSummary[];
  render_queue: unknown;
  workbench_meta: Record<string, unknown>;
}

export interface CharacterLayeredSlots {
  head: string;
  upper: string;
  lower: string;
  signature_anchor: string;
  monochrome_translation: string;
  canonical_palette: string;
}

export interface ProjectCharacterConfig {
  id: string;
  name: string;
  role_summary: string;
  gender_tag: string;
  age_appearance: string;
  slots: CharacterLayeredSlots;
  state_variants: Record<string, string>;
  state_reference_paths: Record<string, string>;
  reference_sheet_path: string;
  ref_url: string;
  lora_name: string;
  lora_strength: number;
  lora_trigger: string;
}

export interface ProjectLocationConfig {
  id: string;
  name: string;
  time_of_day: string;
  lighting: string;
  architecture_and_props: string;
  monochrome_translation: string;
  reference_sheet_paths: Record<string, string>;
  ref_url: string;
}

export interface ProjectGenerationDefaults {
  provider: ProviderId;
  architecture: ComfyArchitecture | string;
  model: string;
  clip_name: string;
  clip_device?: 'default' | 'cpu' | string;
  vae_name: string;
  vae_tiled?: boolean;
  steps: number;
  cfg: number;
  sampler_name: string;
  scheduler: string;
  denoise: number;
  flow_shift: number | null;
  loras: LoraBinding[];
  planner_mode: 'auto' | 'offline' | 'llm' | string;
  api_type: 'nano_banana' | 'openai_compat' | string;
  base_url: string;
  api_key?: string;
  protocol: string;
  image_size: string;
  moss_use_json_layout: boolean;
  moss_skip_neg_layer: number | null;
  moss_kv_cache: boolean;
  moss_charref_lora: string;
  moss_charref_strength: number;
  moss_image_strength: number;
  moss_charref_crop_single_view: boolean;
  moss_edit_node_mode: string;
  moss_edit_format: string;
  // BiRefNet Foreground-Protected Background-Only De-detailing defaults
  bg_dedetail_enabled?: boolean;
  bg_dedetail_denoise?: number;
  bg_dedetail_tweaker_lora?: string;
  bg_dedetail_tweaker_strength?: number;
  bg_dedetail_style_lora?: string;
  bg_dedetail_style_strength?: number;
  bg_dedetail_fg_expand?: number;
  bg_dedetail_feather?: number;
  bg_dedetail_steps?: number;
  bg_dedetail_cfg?: number;
  bg_dedetail_prompt?: string;
}

export interface ProjectConfig {
  project_id: string;
  title: string;
  mode: 'novel2manga' | 'manga2manga' | string;
  language: string;
  script: {
    source_path: string;
    source_story: string;
    cursor_char_offset: number;
    cursor_chapter: number | null;
    total_chars: number;
  };
  style: {
    preset?: string;
    name?: string;
    color_mode?: string;
    reading_direction?: string;
    text_orientation?: string;
    art_style?: string;
    line_style?: string;
    color_palette?: string;
    anatomy_proportion?: string;
    extra_positive?: string;
    extra_negative?: string;
    enable_pop_out?: boolean;
    bg_focus_strength?: number;
    style_reference_paths?: string[];
    [key: string]: unknown;
  };
  characters: ProjectCharacterConfig[];
  locations: ProjectLocationConfig[];
  generation_defaults: ProjectGenerationDefaults;
  progress: {
    total_pages: number;
    completed_pages: number[];
    pending_pages: number[];
    next_page_num: number;
  };
}

export type PacingMode = 'auto' | 'balanced' | 'lyrical' | 'action';

export interface ScenePanel {
  id: string;
  index_in_page: number;
  role: string;
  rect: [number, number, number, number];
  polygon: [number, number][];
  polygon_norm?: [number, number][];
  bleed: boolean;
  image_path: string;
  image_url: string;
  status: string;
  character_ids?: string[];
  fx_layers?: PanelFxLayer[];
  generation_params: PanelGenerationParams;
}

export type BubbleTailDir = '' | 'none' | 'tl' | 't' | 'tr' | 'l' | 'r' | 'bl' | 'b' | 'br';

export interface TranslationReview {
  translation_source?: string;
  needs_review?: boolean;
  warnings?: string[];
}

export interface BubbleTranslation extends TranslationReview {
  translation_quality?: Record<string, TranslationReview>;
}

export interface LanguageQuality {
  filled_count: number;
  verified_count: number;
  needs_review_count: number;
  fallback_used: boolean;
  publish_ready: boolean;
  warnings: string[];
}

export interface SceneBubble extends BubbleTranslation {
  id: string;
  panel_id: string;
  kind: BubbleKind;
  speaker: string;
  text: string;
  pos: [number, number];
  tail_target: [number, number] | null;
  tail_dir?: BubbleTailDir;
  x: number;
  y: number;
  width: number;
  height: number;
  font_size: number;
  font_family: string;
  font_weight: number;
  orientation: TextOrientation;
  rotation: number;
  inverted: boolean;
  fill: string;
  stroke: string;
  stroke_width: number;
  tail_style: string;
  reading_order: number;
  sfx_style?: string;
  sfx_outline_color?: string;
  sfx_shadow?: boolean;
  sfx_scale_y?: number;
  translations?: Record<string, string>;
}

export interface PageScene {
  schema_version: number;
  revision: number;
  updated_at: string;
  project_id: string;
  page: number;
  template_id?: string;
  page_mood?: PageMoodId | string;
  active_language?: LocalizationLangCode | string;
  available_languages?: string[];
  canvas_width: number;
  canvas_height: number;
  has_source_page?: boolean;
  source_page_number?: number | null;
  source_page_numbers?: number[];
  source_page_url?: string | null;
  border_width?: number;
  gutter_scale?: number;
  panel_bleed_map?: Record<string, boolean>;
  page_width_mm: number;
  page_height_mm: number;
  panels: ScenePanel[];
  bubbles: SceneBubble[];
  stickers?: SceneSticker[];
}

export interface CanvasScenePayload {
  project_id: string;
  page: number;
  revision: number;
  canvas_info: {
    width: number;
    height: number;
    border_width: number;
    page_width_mm: number;
    page_height_mm: number;
  };
  scene: PageScene;
}

export interface JobPanelSnapshot {
  id: string;
  index_in_page: number;
  role: string;
  status: 'pending' | 'drawing' | 'done' | string;
  step: number;
  max_steps: number;
  pct: number;
  image_url: string;
  qa_score?: number | null;
  qa_domain_scores?: VisualQaDomainScores | null;
  qa_passed?: boolean | null;
}

export interface JobPageSnapshot {
  page: number;
  summary: string;
  status: 'pending' | 'drawing' | 'done' | string;
  total_panels: number;
  completed_panels: number;
  progress_pct: number;
  preview_url: string;
  panels: JobPanelSnapshot[];
}

export interface JobState {
  id: string;
  project_id: string;
  title: string;
  mode: string;
  provider: string;
  architecture?: string;
  model: string;
  style: string;
  status: 'running' | 'paused' | 'done' | 'failed' | 'cancelled' | string;
  phase?: string;
  awaiting_gate?: WorkflowGateId | null;
  workflow_gates?: Partial<ProjectWorkflowGatesResponse> | null;
  cancel_requested?: boolean;
  stage: string;
  stage_label: string;
  overall_pct: number;
  work_dir: string;
  desu_zip: string | null;
  pdf_url: string | null;
  qa_summary?: {
    average_score?: number;
    panels_audited?: number;
    flagged_panels?: number | string[];
    style_coherence_score?: number;
    ready_for_release?: boolean;
  } | null;
  quality_gate?: QualityGateSummary | null;
  pages: JobPageSnapshot[];
  logs: string[];
  error: string | null;
  progress?: number;
  current_beat?: number;
  total_beats?: number;
  eta_sec?: number | null;
  elapsed_sec?: number | null;
  mp4_url?: string | null;
  mp4_path?: string | null;
  srt_url?: string | null;
  srt_path?: string | null;
  mp4_size_bytes?: number;
  duration_sec?: number;
  result?: Record<string, unknown> | null;
  created_at: string;
  updated_at: string;
}

export interface DaemonInfo {
  studio: string;
  version: string;
  pid: number;
  mode: string;
  ws_clients: number;
  tools_count: number;
  projects_dir: string;
}

export interface BootstrapPayload {
  daemon: DaemonInfo;
  backends: BackendCapabilities;
  styles: StylePreset[];
  pro_presets?: ProStylePreset[];
  style_templates?: StyleTemplate[] | StyleTemplatesListResponse;
  starter_stories?: StarterStoryItem[];
  sfx_presets?: SfxPresetsCatalog;
  page_templates?: PageTemplateOption[];
  director_chips?: DirectorChipsCatalog;
  templates: unknown[];
  workspace_sources: {
    novels: WorkspaceSource[];
    comics: WorkspaceSource[];
  };
  projects: ProjectSummary[];
  jobs: JobState[];
}

export interface NovelInspection {
  kind: 'novel';
  path: string;
  name: string;
  total_chars: number;
  chapter_count: number;
  chapters: {
    index: number;
    number: number;
    title: string;
    char_count: number;
    preview: string;
  }[];
  excerpt: string;
  full_text?: string;
}

export interface ComicInspection {
  kind: 'comic' | 'comic_images';
  path: string;
  paths: string[];
  name: string;
  page_count: number;
  total_pages?: number;
  format: string;
  suggested_range?: { page_start: number; page_end: number };
  pages_meta?: { index: number; width: number; height: number; is_spread?: boolean }[];
  preview_urls?: { page: number; url: string }[];
  thumbnails?: { page: number; url: string }[];
  suggested_chapters?: { title?: string; page_start: number; page_end: number }[];
}

export interface StudioWsEvent {
  type:
    | 'connected'
    | 'pong'
    | 'project_opened'
    | 'job_event'
    | 'panel_params_updated'
    | 'panel_updated'
    | 'bubble_added'
    | 'bubble_updated'
    | 'bubble_moved'
    | 'bubble_deleted'
    | 'scene_patch'
    | 'lora_download_progress'
    | 'lora_download_done';
  origin: string;
  timestamp?: string;
  data: Record<string, unknown>;
}

export interface DesktopInfo {
  is_desktop: boolean;
  runtime: string;
  studio: string;
  daemon_url: string;
  ws_url: string;
  daemon_file: string;
  pid: number;
  projects_dir: string;
  mcp_config_json: string;
  cli_example: string;
}

export interface PyWebViewApi {
  get_desktop_info: () => Promise<DesktopInfo>;
  pick_novel_file: () => Promise<NovelInspection | null>;
  pick_comic_files: () => Promise<ComicInspection | null>;
  pick_style_images: () => Promise<string[]>;
  save_data_url: (defaultName: string, dataUrl: string) => Promise<{ saved: boolean; path?: string; cancelled?: boolean }>;
  open_in_explorer: (targetPath: string) => Promise<{ ok: boolean; path?: string; error?: string }>;
}

export type WorkspaceMode = 'canvas' | 'pipeline';
export type InpaintTargetKind = 'panel' | 'character_ref' | 'location_ref' | 'page' | 'standalone';

export interface InpaintTarget {
  kind: InpaintTargetKind;
  projectId: string;
  targetId: string;
  label: string;
  imageUrl: string;
  initialParams?: PanelGenerationParams | null;
  initialTool?: 'brush' | 'eraser';
}

export interface InpaintRunResult {
  status: 'done';
  provider: string;
  model?: string;
  panel_id: string;
  project_id: string;
  target_kind: InpaintTargetKind;
  target_id: string;
  seed?: number;
  width?: number;
  height?: number;
  crop_box?: [number, number, number, number] | null;
  outside_mask_max_diff?: number;
  masked_area_ratio?: number;
  before_data_url?: string;
  image_data_url?: string;
  image_url?: string;
  output_path?: string;
  generation_params?: PanelGenerationParams;
}

export type PipelineStepId =
  | 'source'
  | 'bible'
  | 'storyboard'
  | 'prompts'
  | 'panels'
  | 'postprocess'
  | 'qa_export';

export interface PipelineStepItem {
  id: PipelineStepId;
  index: number;
  title: string;
  full_title: string;
  subtitle: string;
  status: 'done' | 'partial' | 'pending';
  metrics_label: string;
}

export interface PageTemplateInfo {
  id: string;
  name: string;
  description: string;
  panel_count: number;
}

export interface PipelineTextOverlay {
  kind: BubbleKind;
  speaker?: string;
  text: string;
  pos?: [number, number];
  reading_order?: number;
}

export interface PipelinePanelSnapshot {
  id: string;
  page: number;
  index_in_page: number;
  role: string;
  rect: [number, number, number, number];
  polygon: [number, number][];
  bleed: boolean;
  gen_size: [number, number];
  aspect_ratio: string;
  beat_summary: string;
  character_ids: string[];
  location_id: string | null;
  redraw_mode: string;
  texts: PipelineTextOverlay[];
  prompt_natural: string;
  prompt_danbooru: string;
  negative_prompt: string;
  status: 'generated' | 'pending' | string;
  image_url: string;
  versions_count: number;
  active_version?: number | null;
  generation_params: PanelGenerationParams;
}

export interface PipelinePageSnapshot {
  page: number;
  template_id: string;
  summary: string;
  total_panels: number;
  completed_panels: number;
  progress_pct: number;
  composed_url: string;
  source_page_number?: number | null;
  source_page_numbers?: number[];
  source_page_url?: string;
  preview_url: string;
  panels: PipelinePanelSnapshot[];
}

export interface PipelineQaCheck {
  id: string;
  category: string;
  status: 'pass' | 'warn' | 'error';
  title: string;
  detail: string;
  target_step: PipelineStepId;
  target_id: string;
}

export interface PipelineQaReport {
  project_id: string;
  score: number;
  passed: boolean;
  errors_count: number;
  warnings_count: number;
  passes_count: number;
  missing_panels_count?: number;
  checks: PipelineQaCheck[];
  summary: string;
}

export interface PipelineStatusPayload {
  project_id: string;
  title: string;
  mode: 'novel2manga' | 'manga2manga' | string;
  language: string;
  recommended_next_step: PipelineStepId;
  overall_steps_done: number;
  total_steps: number;
  steps: PipelineStepItem[];
  source_info: {
    source_path: string;
    source_story: string;
    cursor_char_offset: number;
    cursor_chapter: number | null;
    total_chars: number;
    source_pages: string[];
  };
  style: ProjectConfig['style'];
  generation_defaults: ProjectGenerationDefaults;
  characters: ProjectCharacterConfig[];
  locations: ProjectLocationConfig[];
  pages: PipelinePageSnapshot[];
  templates: PageTemplateInfo[];
  postprocess_meta: Record<string, unknown>;
  validation_summary: PipelineQaReport;
  artifacts: {
    pdf_url: string | null;
    desu_zip_url: string | null;
    render_queue_url: string | null;
    webtoon_url?: string | null;
    webtoon_urls?: string[];
    cbz_url?: string | null;
    composed_pages: { page: number; url: string }[];
  };
}

// ============================================================================
// Character Template Library (人设模板库)
// ============================================================================

export type CharacterTemplateImageKind =
  | 'turnaround'
  | 'costume'
  | 'expression'
  | 'state_variant'
  | 'other';

export interface CharacterTemplateImage {
  id: string;
  kind: CharacterTemplateImageKind;
  label: string;
  filename: string;
  is_primary: boolean;
  width: number;
  height: number;
  created_at: string;
  url: string;
}

export interface CharacterTemplateGenerationParams {
  provider: ProviderId;
  architecture: ComfyArchitecture | string;
  model: string;
  clip_name: string;
  clip_device: 'default' | 'cpu' | string;
  vae_name: string;
  vae_tiled: boolean;
  steps: number;
  cfg: number;
  sampler_name: string;
  scheduler: string;
  flow_shift: number | null;
  seed: number;
  width: number;
  height: number;
  loras: LoraBinding[];
  moss_charref_lora: string;
  moss_charref_strength: number;
  prompt_natural: string;
  negative_prompt: string;
  api_type: 'nano_banana' | 'openai_compat' | string;
  base_url: string;
  protocol: string;
}

export interface CharacterTemplate {
  id: string;
  name: string;
  tags: string[];
  role_summary: string;
  gender_tag: string;
  age_appearance: string;
  slots: CharacterLayeredSlots;
  consistency_notes: string;
  state_variants: Record<string, string>;
  reference_images: CharacterTemplateImage[];
  generation_params: CharacterTemplateGenerationParams;
  lora_name: string;
  lora_strength: number;
  lora_trigger: string;
  source_project_id: string;
  source_character_id: string;
  created_at: string;
  updated_at: string;
  primary_image_url: string;
  images_count: number;
}

export interface CharacterTemplateTagCount {
  tag: string;
  count: number;
}

export interface CharacterTemplatesListResponse {
  templates: CharacterTemplate[];
  total: number;
  matched_count: number;
  total_count: number;
  all_tags: CharacterTemplateTagCount[];
  tags: string[];
}

export interface CharacterTemplateApplyResponse {
  ok: boolean;
  template_id: string;
  project_id: string;
  character_id: string;
  mode: 'add' | 'overwrite' | string;
  applied_generation_params: boolean;
  character: ProjectCharacterConfig | null;
  ref_url: string;
  state_reference_paths: Record<string, string>;
  project_config: ProjectConfig;
}

export interface CharacterTemplateCompiledPrompt {
  prompt_natural: string;
  prompt_danbooru: string;
  negative_prompt: string;
  recommended_width: number;
  recommended_height: number;
}

export interface CharacterTemplateRegenerateResponse {
  status: 'done';
  template_id: string;
  provider: string;
  model: string;
  seed: number;
  used_primary_as_charref: boolean;
  image: CharacterTemplateImage;
  template: CharacterTemplate;
}

// ============================================================================
// Commercial Manga Lettering Font Library
// ============================================================================

export type StudioFontCategory = 'dialogue' | 'narration' | 'sfx' | 'general';

export interface StudioFontItem {
  id: string;
  name: string;
  description: string;
  category: StudioFontCategory;
  css_family: string;
  fallback_stack: string;
  file_url: string;
  mime_type?: string;
  format: 'truetype' | 'opentype' | 'collection' | string;
  local_names?: string[];
  bundled: boolean;
  source: 'bundled' | 'user' | 'system' | string;
  recommended_for: string[];
  weight?: number;
  is_variable?: boolean;
}

export interface ProjectLetteringFonts {
  speech_font?: string;
  narration_font?: string;
  sfx_font?: string;
  updated_at?: string;
}

export interface StudioFontsResponse {
  fonts: StudioFontItem[];
  defaults: {
    speech_font: string;
    narration_font: string;
    sfx_font: string;
  };
  count: number;
}

export interface ApplyLetteringFontResponse {
  ok: boolean;
  project_id: string;
  scope: 'project' | 'page';
  affected_pages: number[];
  updated_bubbles: number;
  lettering_fonts: ProjectLetteringFonts;
  recomposed: boolean;
  pdf_url: string | null;
  composed_pages: { page: number; url: string }[];
}

// ============================================================================
// Beginner-to-Pro Commercial Workbench v4 Contracts
// (4-Domain Visual QA, Anti-Micro-Drift Linter, Pro Presets, Multi-Format Export)
// ============================================================================

export interface VisualQaDomainScores {
  face_head: number;
  body_cybernetics: number;
  costume_props: number;
  scene_environment: number;
  artifact_hygiene?: number;
}

export interface VisualQaDefect {
  panel_id?: string;
  domain: string;
  defect_type: string;
  severity: 'high' | 'medium' | 'low' | string;
  char_id?: string;
  description: string;
  bbox_norm?: number[] | null;
  repair_strategy?: string;
  repair_prompt?: string;
  recommended_denoise?: number;
}

export interface PanelVisualQaReport {
  unverified_dimensions?: string[];
  project_id: string;
  panel_id: string;
  page: number;
  passed: boolean;
  score: number;
  health_level: 'green' | 'amber' | 'red' | string;
  domain_scores: VisualQaDomainScores;
  defects: VisualQaDefect[];
  summary: string;
  image_path?: string;
  width?: number;
  height?: number;
}

export interface PageVisualQaReport {
  unverified_dimensions?: string[];
  project_id: string;
  page: number;
  panels_audited: number;
  passed: boolean;
  score: number;
  average_score: number;
  health_level: 'green' | 'amber' | 'red' | string;
  domain_scores: VisualQaDomainScores;
  total_defects: number;
  defects: VisualQaDefect[];
  summary: string;
  panel_reports: PanelVisualQaReport[];
}

export interface PanelVisualQaRepairResponse {
  status: 'clean' | 'repaired' | 'rolled_back' | 'partial' | string;
  project_id: string;
  panel_id: string;
  page: number;
  repaired: boolean;
  rolled_back: boolean;
  score_before: number;
  score_after: number;
  domain_scores_before?: VisualQaDomainScores;
  domain_scores_after?: VisualQaDomainScores;
  defects_before?: VisualQaDefect[];
  defects_after?: VisualQaDefect[];
  before_version?: number | null;
  after_version?: number | null;
  before_image_url?: string;
  after_image_url?: string;
  image_url?: string;
  versions?: PanelVersionEntry[];
  generation_params?: PanelGenerationParams;
  actions?: unknown[];
  elapsed_s?: number;
}

export interface VisualQaRepairComparison {
  panelId: string;
  label?: string;
  beforeTitle?: string;
  afterTitle?: string;
  beforeImageUrl: string;
  afterImageUrl: string;
  beforeScore?: number | null;
  afterScore?: number | null;
  rollbackVersion?: number | null;
  summary?: string;
  repairedDefects?: string[];
  paramDiffs?: {
    field: string;
    label: string;
    before: string;
    after: string;
  }[];
}

export interface ProStylePreset {
  id: string;
  name: string;
  subtitle?: string;
  tagline: string;
  badge?: string;
  recommended_for?: string[];
  accent_gradient?: [string, string];
  palette?: string[];
  style_preset: string;
  color_mode?: string;
  reading_direction?: string;
  text_orientation?: string;
  style_overrides?: Record<string, unknown>;
  generation_defaults?: Partial<ProjectGenerationDefaults>;
  lettering_fonts?: {
    speech_font?: string;
    narration_font?: string;
    sfx_font?: string;
  };
  panel_resolution_profile?: string;
  pacing_budget?: {
    chars_per_page_min?: number;
    chars_per_page_max?: number;
    target_chars_per_page?: number;
    recommended_panels_per_page?: number;
    breathing_panel_ratio?: number;
  };
  export_recommendation?: 'pdf' | 'webtoon' | string;
  beginner_tips?: string[];
}

export interface ProPresetsListResponse {
  presets: ProStylePreset[];
  count: number;
  default_preset_id: string;
}

export interface ApplyProPresetResponse {
  ok: boolean;
  project_id: string;
  preset: ProStylePreset;
  config: ProjectConfig;
  lettering_fonts?: ProjectLetteringFonts;
  summary: string;
}

export interface DriftLintWarning {
  code: string;
  severity: 'high' | 'medium' | 'low' | string;
  character_id: string;
  character_name: string;
  field: string;
  matched_text: string;
  title: string;
  reason: string;
  suggestion: string;
  auto_clean_preview?: string;
}

export interface DriftLintChange {
  character_id: string;
  character_name: string;
  field: string;
  before: string;
  after: string;
  removed_codes: string[];
}

export interface DriftLintResponse {
  ok: boolean;
  warnings_count: number;
  risk_level: 'clean' | 'low' | 'medium' | 'high' | string;
  summary: string;
  warnings: DriftLintWarning[];
  cleaned_characters: ProjectCharacterConfig[];
  changes: DriftLintChange[];
  applied: boolean;
}

export interface ProjectExportResponse {
  draft?: boolean;
  ok: boolean;
  project_id: string;
  language?: string;
  pages: number;
  formats_exported: string[];
  pdf_url: string | null;
  pdf_path?: string | null;
  webtoon_url: string | null;
  webtoon_urls: string[];
  webtoon_paths?: string[];
  cbz_url: string | null;
  cbz_path?: string | null;
  animatic_html_url?: string | null;
  animatic_html_path?: string | null;
  animatic_beats?: number;
  desu_zip: string | null;
  desu_zip_url: string | null;
}

// ============================================================================
// Milestone 2 Contracts: Starter Stories, Whole-Book QA, Smart Bubbles, Page Repair
// ============================================================================

export interface StarterStoryItem {
  id: string;
  title: string;
  genre: string;
  badge?: string;
  pro_preset_id: string;
  cover_gradient: [string, string];
  preview_hook: string;
  story: string;
  recommended_pages?: number;
  char_count?: number;
  tags?: string[];
}

export interface StarterStoriesResponse {
  stories: StarterStoryItem[];
  count: number;
}

export interface ProjectVisualQaFlaggedPanel {
  page: number;
  panel_id: string;
  score: number;
  defects_count: number;
}

export interface ProjectVisualQaPageEntry {
  page: number;
  template_id: string;
  page_mood?: string;
  summary?: string;
  panels_count: number;
  rendered_count: number;
  score: number | null;
  health_level: 'green' | 'amber' | 'red' | 'pending' | 'idle' | string;
  defects_count: number;
  page_image_url: string;
  flagged_panel_ids: string[];
  domain_scores?: VisualQaDomainScores | null;
}

export interface ProjectVisualQaReport {
  unverified_dimensions?: string[];
  project_id: string;
  audit_scope?: string;
  pages_audited: number;
  total_pages: number;
  average_score: number;
  score?: number;
  health_level: 'green' | 'amber' | 'red' | string;
  passed?: boolean;
  domain_scores?: VisualQaDomainScores;
  flagged_panels_count: number;
  flagged_panels?: ProjectVisualQaFlaggedPanel[];
  pages: ProjectVisualQaPageEntry[];
  summary: string;
}

export interface SmartBubblesResponse {
  ok: boolean;
  project_id?: string;
  page: number;
  relocated_count: number;
  total_bubbles?: number;
  scene: PageScene;
  page_image_url?: string;
}

export interface PageAutoRepairResponse {
  ok?: boolean;
  status?: 'clean' | 'repaired' | 'partial' | string;
  project_id: string;
  page: number;
  panels_attempted?: number;
  repaired_count: number;
  rolled_back_count?: number;
  skipped_count?: number;
  score_before?: number;
  score_after?: number;
  page_qa_after?: PageVisualQaReport;
  results?: PanelVisualQaRepairResponse[];
  summary?: string;
  elapsed_s?: number;
}

// ============================================================================
// Milestone 3 Contracts: Studio Doctor Self-Diagnostic
// ============================================================================

export interface StudioDoctorCheckItem {
  id: string;
  title: string;
  status: 'ok' | 'warn' | 'error' | string;
  detail: string;
  fix_hint?: string;
  meta?: Record<string, unknown>;
}

export interface StudioDoctorResponse {
  ok: boolean;
  health_level: 'green' | 'amber' | 'red' | string;
  comfyui_online: boolean;
  civitai_configured: boolean;
  checked_at?: string;
  counts?: {
    ok: number;
    warn: number;
    error: number;
    total: number;
  };
  checks: StudioDoctorCheckItem[];
  summary: string;
}

// ============================================================================
// Milestone 4 Wave A Contracts: Visual Juice Studio, Layout Director, Director Chips & A/B Compare
// ============================================================================

export type SfxStyleId =
  | ''
  | 'impact_red'
  | 'gold_shock'
  | 'ice_tremble'
  | 'ink_brush'
  | 'neon_pop'
  | 'soft_heart';

export interface SfxStylePreset {
  id: string;
  label: string;
  fill: string;
  outline: string;
  outer_halo: string;
  shadow_color: string;
  shadow_dx: number;
  shadow_dy: number;
  scale_y: number;
  skew_deg: number;
  preview_text: string;
}

export interface SfxQuickBankItem {
  text: string;
  sfx_style: string;
  label: string;
}

export type PanelFxType = 'focus_lines' | 'speed_lines' | 'screentone_vignette' | 'flash_burst';

export interface PanelFxLayer {
  type: PanelFxType | string;
  intensity: number;
  density: number;
  color: string;
  center_x: number;
  center_y: number;
  angle: number;
}

export interface PanelFxPreset {
  type: PanelFxType | string;
  label: string;
  description: string;
  default_layer: PanelFxLayer;
}

export type StickerKind =
  | 'anger_vein'
  | 'sweat_drop'
  | 'sparkle'
  | 'shock_bolt'
  | 'heart_pop'
  | 'gloom_lines';

export interface SceneSticker {
  id: string;
  kind: StickerKind | string;
  panel_id?: string;
  x: number;
  y: number;
  size: number;
  rotation: number;
  color?: string;
  opacity?: number;
}

export interface StickerPreset {
  kind: StickerKind | string;
  label: string;
  default_color: string;
  default_size: number;
}

export interface SfxPresetsCatalog {
  sfx_styles: SfxStylePreset[];
  sfx_quick_bank: SfxQuickBankItem[];
  panel_fx_presets: PanelFxPreset[];
  sticker_presets: StickerPreset[];
}

export type PageMoodId = 'present' | 'flashback' | 'time_bridge';

export interface PageTemplateSlotOption {
  x: number;
  y: number;
  w: number;
  h: number;
  polygon_norm?: [number, number][];
  is_polygon?: boolean;
}

export interface PageTemplateOption {
  id: string;
  name: string;
  description?: string;
  category?: 'koma_diagonal' | 'lyrical' | 'standard' | string;
  has_diagonal?: boolean;
  panel_count: number;
  slots: PageTemplateSlotOption[];
}

export interface DirectorChipItem {
  id: string;
  label: string;
  axis: 'framing' | 'angle' | 'lighting' | 'emotion' | string;
  role_hint?: string;
  natural: string;
  danbooru: string;
}

export interface DirectorChipAxis {
  id: 'framing' | 'angle' | 'lighting' | 'emotion' | string;
  label: string;
  chips: DirectorChipItem[];
}

export interface DirectorChipsCatalog {
  axes: DirectorChipAxis[];
  chips_count: number;
}

export interface PanelCompareVersionInfo {
  version: number;
  image_url: string;
  seed?: number;
  model?: string;
  architecture?: string;
  steps?: number;
  cfg?: number;
  sampler_name?: string;
  scheduler?: string;
  prompt_natural?: string;
  action?: string;
  timestamp?: string;
  generation_params?: Partial<PanelGenerationParams>;
}

export interface PanelCompareVersionsResponse {
  ok: boolean;
  project_id: string;
  panel_id: string;
  version_a: PanelCompareVersionInfo;
  version_b: PanelCompareVersionInfo;
  diffs: {
    field: string;
    label_zh: string;
    before: string;
    after: string;
  }[];
}

// ============================================================================
// Milestone 4 Wave B Contracts: Dynamic Animatic Player & Multi-Language Localization
// ============================================================================

export type LocalizationLangCode = 'zh' | 'en' | 'ja' | 'ko';

export interface AnimaticBeatBubble {
  id: string;
  kind: string;
  speaker: string;
  text: string;
  sfx_style?: string;
}

export interface AnimaticBeat {
  beat_index: number;
  page: number;
  panel_id: string;
  panel_index: number;
  role: string;
  page_mood?: string;
  canvas_width: number;
  canvas_height: number;
  rect: [number, number, number, number];
  norm_rect: { x: number; y: number; w: number; h: number };
  page_image_url: string;
  panel_image_url: string;
  pan_preset: 'zoom_in' | 'pan_lr' | 'impact_shake' | 'slow_drift' | string;
  duration_ms: number;
  speaker: string;
  kind: string;
  caption_text: string;
  sfx_text?: string;
  bubbles: AnimaticBeatBubble[];
}

export interface AnimaticTimelineResponse {
  ok: boolean;
  project_id: string;
  title: string;
  language: string;
  reading_direction: 'rtl' | 'ltr' | string;
  total_pages: number;
  total_beats: number;
  total_duration_ms: number;
  pages: {
    page: number;
    canvas_width: number;
    canvas_height: number;
    page_mood?: string;
    page_image_url: string;
  }[];
  beats: AnimaticBeat[];
}

export interface LocalizationLanguageMeta {
  code: LocalizationLangCode | string;
  label: string;
  short: string;
  native_name: string;
  default_orientation: 'vertical' | 'horizontal' | string;
  reading_direction: 'rtl' | 'ltr' | string;
}

export interface LocalizationBubbleRow extends BubbleTranslation {
  id: string;
  panel_id: string;
  kind: string;
  speaker: string;
  text: string;
  orientation: string;
  translations: Record<string, string>;
}

export interface LocalizationPageRow {
  page: number;
  bubbles: LocalizationBubbleRow[];
}

export interface LocalizationStatusResponse {
  ok: boolean;
  project_id: string;
  active_language: LocalizationLangCode | string;
  available_languages: string[];
  supported_languages: LocalizationLanguageMeta[];
  total_bubbles: number;
  language_coverage: Record<string, number>;
  language_quality?: Record<string, LanguageQuality>;
  pages: LocalizationPageRow[];
}

export interface LocalizePagesResponse {
  ok: boolean;
  project_id: string;
  target_lang: string;
  active_language: string;
  language_quality?: Record<string, LanguageQuality>;
  available_languages: string[];
  translated_count: number;
  translator_mode: 'llm' | 'offline_manga_dict' | string;
  affected_pages: number[];
  pages?: LocalizationPageRow[];
  page_image_urls?: Record<string, string>;
}

export interface SetProjectLanguageResponse {
  ok: boolean;
  project_id: string;
  active_language: string;
  available_languages: string[];
  language_quality?: Record<string, LanguageQuality>;
  affected_pages: number[];
  updated_bubbles: number;
}

export interface UpdateTranslationResponse {
  ok: boolean;
  project_id: string;
  page: number;
  bubble_id: string;
  language: string;
  text: string;
  language_quality?: Record<string, LanguageQuality>;
  active_language: string;
  bubble: SceneBubble;
  scene: PageScene;
  page_image_url?: string;
}

// ============================================================================
// Milestone 5 Contracts: GPU VRAM Guard, Zero-VRAM Real MP4 + AI Voiceover,
// and Single-Shot Google Flow Cloud AI Video Upgrade (gflow)
// ============================================================================

export interface VramStatusResponse {
  gpu_available: boolean;
  gpu_name: string;
  used_mib: number;
  total_mib: number;
  free_mib: number;
  utilization_pct: number;
  comfyui_reachable: boolean;
  auto_release_enabled: boolean;
  idle_timeout_sec: number;
  last_released_at: string | null;
}

export interface VramReleaseResponse {
  ok: boolean;
  comfyui_unloaded: boolean;
  before_mib: number;
  after_mib: number;
  freed_mib: number;
  message: string;
  status?: VramStatusResponse;
}

export interface VramPolicyResponse {
  ok?: boolean;
  auto_release_enabled: boolean;
  idle_timeout_sec: number;
}

export interface GflowVideoModelOption {
  id: string;
  name?: string;
  label?: string;
  alias?: string;
  retires_on?: string | null;
  credits_estimate?: number;
  max_duration?: number;
}

export interface GflowStatusResponse {
  installed: boolean;
  gflow_path?: string | null;
  authenticated: boolean;
  profile?: string | null;
  email?: string | null;
  credits?: number | null;
  active_video_models: (string | GflowVideoModelOption)[];
  tts_providers: string[];
  ffmpeg_available: boolean;
  zero_vram: boolean;
  error?: string | null;
}

export interface AnimaticVoiceAssignment {
  speaker: string;
  voice: string;
  rate?: string;
  pitch?: string;
  count?: number;
  beat_count?: number;
  sample_text?: string;
  sample_line?: string;
}

export interface AnimaticVoiceCatalogItem {
  id: string;
  name?: string;
  label?: string;
  gender?: string;
  locale?: string;
  lang?: string;
  style?: string;
  note?: string;
}

export interface AnimaticVoicesResponse {
  ok?: boolean;
  project_id: string;
  language?: string;
  lang?: string;
  speakers?: AnimaticVoiceAssignment[];
  voices?: Record<string, { voice: string; rate?: string; pitch?: string } | string>;
  voice_cast?: Record<string, { voice: string; rate?: string; pitch?: string } | string>;
  voice_catalog?: AnimaticVoiceCatalogItem[];
  catalog?: AnimaticVoiceCatalogItem[];
  available_voices?: AnimaticVoiceCatalogItem[];
}

export type LivingPanelMode = 'static' | 'living_fx' | 'gflow_video';
export type LivingPanelArchetypeId =
  | 'parallax_dolly'
  | 'frame_break_pop'
  | 'energy_pulse_mask'
  | 'atmosphere_depth'
  | 'kinetic_impact'
  | 'gflow_ai_living';

export type LivingPanelPresetId =
  | LivingPanelArchetypeId
  | 'sunset_shimmer'
  | 'rain_drift'
  | 'breathe'
  | 'sakura_snow'
  | 'speed_pulse'
  | 'neon_flicker';

export interface LivingPanelEntry {
  page: number;
  panel_id: string;
  mode: LivingPanelMode;
  preset: LivingPanelPresetId | string;
  archetype?: LivingPanelArchetypeId | string;
  atmosphere?: string;
  sfx_cue?: string | null;
  sfx_text?: string | null;
  intensity: number;
  loop: boolean;
  clip_url?: string | null;
  panel_image_url?: string | null;
  bg_url?: string | null;
  fg_url?: string | null;
  glow_mask_url?: string | null;
  has_layers?: boolean;
  bbox_norm: [number, number, number, number];
  polygon_norm?: [number, number][];
  is_auto_hero?: boolean;
}

export interface PanelLayersResponse {
  ok?: boolean;
  project_id?: string;
  panel_id: string;
  bg_url?: string | null;
  fg_url?: string | null;
  glow_mask_url?: string | null;
  panel_url?: string | null;
  panel_image_url?: string | null;
  width?: number;
  height?: number;
  fg_coverage?: number | null;
  fg_coverage_pct?: number | null;
  top_edge_crop_ratio?: number | null;
  side_edge_crop_ratio?: number | null;
  frame_break_safe?: boolean | null;
  frame_break_blocked_reason?: string | null;
  recommended_pop_dir?: 'top' | 'left' | 'right' | string | null;
  parallax_safe?: boolean | null;
  parallax_blocked_reason?: string | null;
  method?: string;
  cached?: boolean;
  zero_vram?: boolean;
}

export interface SfxCatalogItem {
  id: string;
  name?: string;
  label?: string;
  category?: string;
  description?: string;
  trigger_hint?: string;
  duration_sec?: number;
  preview_url?: string;
  triggers?: string[] | string;
}

export interface SfxCatalogResponse {
  ok?: boolean;
  cues?: SfxCatalogItem[];
  sfx?: SfxCatalogItem[];
  presets?: SfxCatalogItem[];
}

export interface LivingPanelPresetMeta {
  id: LivingPanelPresetId | string;
  label?: string;
  name?: string;
  description?: string;
}

export interface LivingPanelsResponse {
  ok?: boolean;
  project_id: string;
  panels: Record<string, LivingPanelEntry>;
  presets?: LivingPanelPresetMeta[];
  archetypes?: LivingPanelPresetMeta[];
  auto_hero_panels?: string[];
  configured_living_count?: number;
  sparsity_pct?: number;
  recommended_sparsity_range?: [number, number];
  total_pages?: number;
  estimated_render_sec?: number;
  updated_count?: number;
}

export interface AnimaticMp4ExportRequest {
  render_mode?: 'living_manga' | 'panel_cinematic';
  auto_pick_hero_panels?: boolean;
  aspect?: '16:9' | '9:16';
  resolution?: '720p' | '1080p';
  fps?: number;
  page_start?: number;
  page_end?: number;
  pages?: number[];
  lang?: LocalizationLangCode | string;
  language?: LocalizationLangCode | string;
  enable_tts?: boolean;
  tts_provider?: 'edge' | 'gemini';
  enable_sfx?: boolean;
  sfx_volume?: number;
  burn_subtitles?: boolean;
  use_gflow_clips?: boolean;
  bgm_preset?: string;
  bgm_path?: string;
  bgm_volume?: number;
  duck_music?: boolean;
}

export interface BgmPresetCatalogItem {
  id: string;
  name: string;
  mood: string;
  bpm?: number;
  duration_sec?: number;
  preview_url?: string;
  recommended_for?: string[];
  accent?: string;
  description?: string;
}

export interface BgmCatalogResponse {
  ok?: boolean;
  presets: BgmPresetCatalogItem[];
}

export interface PageAudioWaveformPanel {
  panel_id: string;
  index: number;
  speaker?: string;
  caption_text?: string;
  duration_sec?: number;
  source?: 'tts_mp3' | 'text_rhythm' | 'silent' | string;
  has_cached_audio?: boolean;
  peaks: number[];
}

export interface PageAudioWaveformResponse {
  ok?: boolean;
  project_id: string;
  page: number;
  language?: string;
  bins?: number;
  panels: PageAudioWaveformPanel[];
}

export interface CollectorBundleResponse {
  ok?: boolean;
  filename: string;
  download_url: string;
  file_url?: string;
  size_bytes: number;
  included_count: number;
  included_formats?: string[];
  cover_url?: string | null;
  pages?: number;
  living_panels_count?: number;
}

export interface ProjectTelemetryResponse {
  ok?: boolean;
  project_id: string;
  title?: string;
  total_pages: number;
  total_panels: number;
  rendered_panels?: number;
  total_bubbles: number;
  living_panels_count: number;
  auto_hero_panels_count?: number;
  gflow_clips_count: number;
  localized_languages?: string[];
  active_language?: string;
  has_source_pages?: boolean;
  source_pages_count?: number;
  recommended_bgm_preset?: string;
  recommended_bgm_name?: string;
  estimated_mp4_render_sec?: number;
}

export interface AnimaticMp4JobResult {
  mp4_url?: string;
  mp4_path?: string;
  video_url?: string;
  video_path?: string;
  srt_url?: string;
  srt_path?: string;
  filename?: string;
  duration_sec?: number;
  total_beats?: number;
  file_size_bytes?: number;
  aspect?: string;
  lang?: string;
}

export interface AnimaticExportMp4StartResponse {
  ok?: boolean;
  job_id?: string;
  id?: string;
  status?: string;
  job?: JobState;
  mp4_url?: string;
  mp4_path?: string;
  srt_url?: string;
  srt_path?: string;
}

export interface AnimaticCloudClip {
  panel_id: string;
  page?: number;
  clip_url: string;
  clip_path?: string;
  model?: string;
  duration?: number;
  aspect?: string;
  prompt?: string;
  created_at?: string;
  file_size_bytes?: number;
}

export interface AnimaticClipsResponse {
  ok?: boolean;
  project_id: string;
  clips: AnimaticCloudClip[];
}

export interface BeatGflowVideoRequest {
  page?: number;
  panel_id: string;
  model?: string;
  duration?: number;
  aspect?: '16:9' | '9:16';
  prompt?: string;
  max_credits?: number;
  confirm_spend: boolean;
}

export interface BeatGflowVideoResponse {
  ok?: boolean;
  requires_confirmation?: boolean;
  credits_balance?: number | null;
  model?: string;
  duration?: number;
  aspect?: string;
  max_credits?: number;
  estimated_credits?: number;
  start_frame_path?: string;
  start_frame_url?: string;
  prompt?: string;
  single_task_guard?: boolean;
  zero_vram?: boolean;
  panel_id?: string;
  page?: number;
  clip_url?: string;
  clip_path?: string;
  reconcile_required?: boolean;
  charged?: string;
  operation_id?: string | null;
  next_action?: string | null;
  message?: string;
  error?: string;
}

// ============================================================================
// Milestone 10 Contracts: Style Lock v2, 0-VRAM Coherence Audit & CIELAB Tone Harmonizer
// ============================================================================

export interface StyleSignature {
  flat_cel?: number;
  airbrush?: number;
  ink_p95?: number;
  dark_ink?: number;
  highlight_wash?: number;
  sat_median?: number;
  lab_l?: number;
  lab_a?: number;
  lab_b?: number;
}

export interface StyleBibleConfig {
  master_style_anchor_path?: string | null;
  master_style_anchor_url?: string | null;
  enable_style_anchor_ref: boolean;
  style_anchor_size: number;
  enable_scene_chain_ref: boolean;
  scene_chain_size: number;
  strict_style_lock: boolean;
  enforce_gender_shields: boolean;
  opaque_core_birefnet_guard: boolean;
  auto_skip_bg_dedetail_on_inpaint: boolean;
  harmonize_scene_tone_strength: number;
  locked_loras?: LoraBinding[];
  style_signature?: StyleSignature | null;
}

export interface StyleAnchorCandidate {
  panel_id: string;
  page: number;
  rel_path: string;
  url: string;
  score: number;
}

export interface QualityGateSummary {
  updated_at?: string;
  enabled?: boolean;
  before_vqa?: number;
  after_vqa?: number;
  before_sl?: number;
  after_sl?: number;
  vqa_before?: number;
  vqa_after?: number;
  style_before?: number;
  style_after?: number;
  anchor_panel_id?: string;
  repaired_panels?: string[];
  gpu_repairs_run?: number;
  polish_applied?: boolean;
  polish_reverted?: boolean;
  polish_actions?: number;
  ready_for_release?: boolean;
}

export interface StyleLockResponse {
  ok?: boolean;
  project_id: string;
  style_bible: StyleBibleConfig;
  candidate_anchors: StyleAnchorCandidate[];
  polish_has_backup?: boolean;
  last_quality_gate?: QualityGateSummary | null;
  style_template_id?: string | null;
  style_template_name?: string | null;
}

export interface StyleLockUpdateRequest extends Partial<StyleBibleConfig> {
  auto_pick_anchor?: boolean;
}

export interface StyleCoherenceRefSheet {
  name: string;
  flat_cel?: number;
  ink_p95?: number;
  dark_ink?: number;
  airbrush?: number;
  style_warning?: string | null;
}

export interface StyleCoherenceOutlier {
  panel_id: string;
  page: number;
  drift_sigma: number;
  severity: 'P0' | 'P1' | 'P2' | string;
  flags: string[];
  metrics?: Record<string, number | string | boolean>;
  thumb_url?: string | null;
}

export interface StyleCoherenceAuditResponse {
  ok?: boolean;
  project_id: string;
  coherence_score: number;
  anchor_path?: string | null;
  panel_count: number;
  summary: {
    mean_drift_sigma?: number;
    max_intra_page_jump?: number;
    p0_count?: number;
    p1_count?: number;
    stripped_neg_count?: number;
    ref_style_spread?: number;
  };
  ref_sheets: StyleCoherenceRefSheet[];
  outliers: StyleCoherenceOutlier[];
}

export interface HarmonizeSceneToneRequest {
  pages?: number[] | null;
  strength?: number;
  backup?: boolean;
  revert?: boolean;
}

export interface HarmonizeSceneToneResponse {
  ok?: boolean;
  project_id: string;
  reverted?: boolean;
  pages_processed?: number[];
  panels_updated?: number;
  strength?: number;
  message?: string;
}

export interface CommercialPolishRequest {
  pages?: number[] | null;
  panel_ids?: string[] | null;
  harmonize_strength?: number;
  backup?: boolean;
  revert?: boolean;
  recompose?: boolean;
}

export interface CommercialPolishResponse {
  ok?: boolean;
  project_id: string;
  reverted?: boolean;
  strength?: number;
  panels_processed: number;
  actions?: Record<string, unknown>[];
  skipped?: Record<string, unknown>[];
  affected_pages?: number[];
  page_urls?: Record<number, string>;
  has_backup?: boolean;
}

// ============================================================================
// R7 Contracts: Human-in-the-Loop (HIL) Workflow Confirmation Gates & Agent Guide
// ============================================================================

export type WorkflowGateId =
  | 'gate_1_scope'
  | 'gate_2_style_model_lora'
  | 'gate_3_bible'
  | 'gate_4_references'
  | 'gate_5_storyboard'
  | 'gate_6_page1_anchor'
  | string;

export interface WorkflowGateSpec {
  id: WorkflowGateId;
  title: string;
  subtitle?: string;
  description?: string;
  requirement?: 'required' | 'recommended' | 'recommended_long' | 'optional' | 'skip' | string;
  pause_after_stage?: string | null;
  items_to_confirm?: string[];
  default_paused?: boolean;
}

export interface WorkflowModeGuide {
  label: string;
  stages: ({ id: string; label: string } | string)[];
  gates: WorkflowGateSpec[];
}

export interface GenreRecommendationLora {
  name: string;
  weight?: number;
  strength?: number;
  role?: string;
  reason?: string;
  installed?: boolean;
}

export interface GenreRecommendationItem {
  genre_id: string;
  label: string;
  mode?: 'novel2manga' | 'manga2manga' | string;
  recommended_preset: string;
  style_preset?: string;
  redraw_mode?: string;
  architecture: ComfyArchitecture | string;
  model: string;
  loras: GenreRecommendationLora[];
  expected_visual_effect: string;
  best_for_examples: string[] | string;
  alternative_choice?: string | { label?: string; preset?: string; summary?: string };
  why_recommended?: string;
}

export interface WorkflowGuideResponse {
  ok?: boolean;
  version: string;
  default_policy: string;
  bypass_phrases: string[];
  workflows: {
    novel2manga: WorkflowModeGuide;
    manga2manga: WorkflowModeGuide;
    [key: string]: WorkflowModeGuide;
  };
  genre_recommendations?: GenreRecommendationItem[];
  agent_prompt_template_md: string;
}

export interface WorkflowGatesConfig {
  auto_approve: boolean;
  pause_at_gates: WorkflowGateId[];
  confirmed_gates?: WorkflowGateId[];
  note?: string;
}

export interface ProjectWorkflowGatesResponse {
  ok?: boolean;
  project_id: string;
  mode?: string;
  auto_approve: boolean;
  pause_at_gates: WorkflowGateId[];
  confirmed_gates: WorkflowGateId[];
  pending_gates: WorkflowGateId[];
  next_gate: WorkflowGateId | null;
  awaiting_gate: WorkflowGateId | null;
  note?: string;
  job?: JobState | null;
}

export interface ProjectWorkflowGatesUpdateRequest {
  auto_approve?: boolean;
  pause_at_gates?: WorkflowGateId[];
  confirm_gate?: WorkflowGateId;
  confirm_gates?: WorkflowGateId[];
  note?: string;
  mode?: string;
}

// ============================================================================
// R9 Contracts: Mainstream Comic & Custom Style Templates Library (画风模板库)
// ============================================================================

export type StyleTemplateCategoryId =
  | 'jp_bw'
  | 'full_color_webtoon'
  | 'guofeng_watercolor'
  | 'western_euro'
  | 'scifi_dark'
  | 'fantasy_cute'
  | 'custom'
  | string;

export interface StyleTemplateCategoryInfo {
  id: StyleTemplateCategoryId;
  label: string;
  count?: number;
}

export interface StyleTemplateLoraItem {
  name: string;
  strength: number;
  enabled?: boolean;
  role?: string;
  trigger?: string;
  installed?: boolean;
  resolved_name?: string;
}

export interface StyleTemplateRecommendedDownload {
  name: string;
  kind: 'lora' | 'checkpoint' | 'unet' | string;
  architecture: ComfyArchitecture | string;
  target_dir: string;
  source_url: string;
  mirror_url?: string;
  lora_hub_id?: string;
  trigger?: string;
  strength?: number | null;
  note: string;
  installed?: boolean;
}

export interface StyleTemplateCloudUplift {
  recommended: boolean;
  providers: string[];
  note: string;
}

export interface StyleTemplate {
  id: string;
  name: string;
  subtitle?: string;
  tagline?: string;
  description?: string;
  category: StyleTemplateCategoryId;
  category_label?: string;
  is_builtin: boolean;
  readonly?: boolean;
  badge?: string;
  palette: string[];
  accent_gradient?: [string, string] | string[];
  preview_url?: string | null;
  tags: string[];
  best_for: string[];
  caveats?: string[];
  base_style_preset: string;
  color_mode: string;
  reading_direction?: 'rtl' | 'ltr' | string;
  text_orientation?: 'vertical' | 'horizontal' | string;
  enable_pop_out?: boolean;
  bg_focus_strength?: number;
  bg_dedetail_enabled?: boolean;
  is_anime_like?: boolean;
  provider: ProviderId | string;
  architecture: ComfyArchitecture | string;
  model: string;
  clip_name?: string;
  vae_name?: string;
  steps?: number;
  cfg?: number;
  sampler_name?: string;
  scheduler?: string;
  flow_shift?: number | null;
  loras: StyleTemplateLoraItem[];
  style_prompt_natural: string;
  style_tags_danbooru: string;
  style_negative_prompt: string;
  lettering_fonts?: {
    speech_font?: string;
    narration_font?: string;
    sfx_font?: string;
  };
  pacing_budget?: {
    chars_per_page_min?: number;
    chars_per_page_max?: number;
    target_chars_per_page?: number;
  };
  recommended_downloads?: StyleTemplateRecommendedDownload[];
  cloud_uplift?: StyleTemplateCloudUplift | null;
  model_installed?: boolean;
  readiness?: 'ready' | 'partial' | 'needs_download' | string;
  created_at?: string;
  updated_at?: string;
}

export interface StyleTemplatesListResponse {
  ok?: boolean;
  templates: StyleTemplate[];
  categories: StyleTemplateCategoryInfo[];
  builtin_count: number;
  custom_count: number;
  total?: number;
}

export interface StyleTemplateApplyResponse {
  ok?: boolean;
  project_id: string;
  template_id: string;
  template_name?: string;
  recompiled_count?: number;
  template?: StyleTemplate;
  project_config?: ProjectConfig;
}

declare global {
  interface Window {
    pywebview?: {
      api?: PyWebViewApi;
    };
    __TAURI_INTERNALS__?: {
      invoke?: <T = unknown>(cmd: string, args?: Record<string, unknown>) => Promise<T>;
    };
    __TAURI__?: {
      core?: {
        invoke?: <T = unknown>(cmd: string, args?: Record<string, unknown>) => Promise<T>;
      };
      invoke?: <T = unknown>(cmd: string, args?: Record<string, unknown>) => Promise<T>;
    };
  }
}
