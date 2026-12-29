import type {
  RedrawOptions,
  NovelSelection,
  AnimaticClipsResponse,
  AnimaticExportMp4StartResponse,
  AnimaticMp4ExportRequest,
  AnimaticTimelineResponse,
  AnimaticVoicesResponse,
  ApplyLetteringFontResponse,
  ApplyProPresetResponse,
  BeatGflowVideoRequest,
  BeatGflowVideoResponse,
  BgmCatalogResponse,
  BootstrapPayload,
  CanvasScenePayload,
  CharacterTemplate,
  CharacterTemplateApplyResponse,
  CharacterTemplateCompiledPrompt,
  CharacterTemplateImage,
  CharacterTemplateImageKind,
  CharacterTemplateRegenerateResponse,
  CharacterTemplatesListResponse,
  CollectorBundleResponse,
  ComicInspection,
  CommercialPolishRequest,
  CommercialPolishResponse,
  DirectorChipsCatalog,
  DriftLintResponse,
  GflowStatusResponse,
  HarmonizeSceneToneRequest,
  HarmonizeSceneToneResponse,
  InpaintRunResult,
  JobState,
  LivingPanelMode,
  LivingPanelPresetId,
  LivingPanelsResponse,
  LocalizationLangCode,
  LocalizationStatusResponse,
  LocalizePagesResponse,
  LoraDownloadTask,
  LoraHubConfig,
  LoraRecommendResponse,
  LoraSearchResponse,
  NovelInspection,
  PageAudioWaveformResponse,
  PageAutoRepairResponse,
  PageMoodId,
  PageScene,
  PageTemplateOption,
  PageVisualQaReport,
  PanelBgDedetailResponse,
  PanelCompareVersionsResponse,
  PanelFxLayer,
  PanelGenerationParams,
  PanelLayersResponse,
  PanelVisualQaRepairResponse,
  PanelVisualQaReport,
  PipelineQaReport,
  PipelineStatusPayload,
  ProPresetsListResponse,
  ProjectConfig,
  ProjectDetail,
  ProjectExportResponse,
  ProjectSummary,
  ProjectTelemetryResponse,
  ProjectVisualQaReport,
  ProjectWorkflowGatesResponse,
  ProjectWorkflowGatesUpdateRequest,
  SceneBubble,
  SceneSticker,
  SetProjectLanguageResponse,
  SfxCatalogResponse,
  SfxPresetsCatalog,
  SmartBubblesResponse,
  StarterStoriesResponse,
  StudioDoctorResponse,
  StudioFontsResponse,
  StyleCoherenceAuditResponse,
  StyleLockResponse,
  StyleLockUpdateRequest,
  StyleTemplate,
  StyleTemplateApplyResponse,
  StyleTemplatesListResponse,
  UpdateTranslationResponse,
  VramPolicyResponse,
  VramReleaseResponse,
  VramStatusResponse,
  WorkflowGuideResponse,
} from '../types/studio';

export class ApiError extends Error {
  constructor(message: string, readonly status: number, readonly code?: string) {
    super(message);
  }
}

async function apiJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      ...(init?.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }),
      ...(init?.headers ?? {}),
    },
  });
  const text = await res.text();
  let data: unknown;
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    throw new Error(text || `HTTP ${res.status}`);
  }
  if (!res.ok) {
    const errObj = data as { error?: string; code?: string };
    throw new ApiError(errObj?.error || `请求失败 (${res.status})`, res.status, errObj?.code);
  }
  return data as T;
}

export const studioApi = {
  bootstrap: () => apiJson<BootstrapPayload>('/api/workbench/bootstrap'),

  listFonts: () => apiJson<StudioFontsResponse>('/api/workbench/fonts'),

  applyLetteringFont: (
    projectId: string,
    payload: {
      speech_font?: string;
      narration_font?: string;
      sfx_font?: string;
      font_family?: string;
      scope?: 'project' | 'page';
      page?: number;
      recompose?: boolean;
    },
  ) =>
    apiJson<ApplyLetteringFontResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/lettering/font`,
      {
        method: 'POST',
        body: JSON.stringify(payload),
      },
    ),

  refreshComfyCatalog: (url?: string) =>
    apiJson<Record<string, unknown>>(
      `/api/workbench/comfy/catalog${url ? `?url=${encodeURIComponent(url)}` : ''}`,
    ),

  // LoRA Hub: Recommendations, Live Civitai/HuggingFace Search, Downloads & Settings
  recommendLoras: (params?: {
    architecture?: string;
    style_preset?: string;
    category?: string;
    q?: string;
  }) => {
    const qs = new URLSearchParams();
    if (params?.architecture) qs.set('architecture', params.architecture);
    if (params?.style_preset) qs.set('style_preset', params.style_preset);
    if (params?.category) qs.set('category', params.category);
    if (params?.q) qs.set('q', params.q);
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    return apiJson<LoraRecommendResponse>(`/api/workbench/loras/recommend${suffix}`);
  },

  searchLoras: (params: {
    q?: string;
    source?: 'civitai' | 'huggingface';
    architecture?: string;
    limit?: number;
  }) => {
    const qs = new URLSearchParams();
    if (params.q !== undefined) qs.set('q', params.q);
    if (params.source) qs.set('source', params.source);
    if (params.architecture) qs.set('architecture', params.architecture);
    if (params.limit) qs.set('limit', String(params.limit));
    return apiJson<LoraSearchResponse>(`/api/workbench/loras/search?${qs.toString()}`);
  },

  listLoraDownloads: () =>
    apiJson<{ loras_dir: string; downloads: LoraDownloadTask[] }>('/api/workbench/loras/downloads'),

  downloadLora: (payload: {
    lora_id?: string;
    download_url?: string;
    filename?: string;
    subdir?: string;
    name?: string;
    architecture?: string;
    hf_token?: string;
    civitai_api_key?: string;
  }) =>
    apiJson<LoraDownloadTask>('/api/workbench/loras/download', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getLoraConfig: () => apiJson<LoraHubConfig>('/api/workbench/loras/config'),

  updateLoraConfig: (payload: {
    loras_dir?: string;
    civitai_api_key?: string;
    clear_civitai_api_key?: boolean;
    hf_token?: string;
    clear_hf_token?: boolean;
    allow_relaxed_ssl?: boolean;
  }) =>
    apiJson<LoraHubConfig>('/api/workbench/loras/config', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  listProjects: () => apiJson<{ projects: ProjectSummary[] }>('/api/workbench/projects'),

  createProject: (payload: Record<string, unknown>) =>
    apiJson<ProjectConfig>('/api/workbench/projects', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getProjectDetail: (projectId: string) =>
    apiJson<ProjectDetail>(`/api/workbench/projects/${encodeURIComponent(projectId)}`),

  getProjectConfig: (projectId: string) =>
    apiJson<ProjectConfig>(`/api/workbench/projects/${encodeURIComponent(projectId)}/config`),

  updateProjectConfig: (projectId: string, payload: Record<string, unknown>) =>
    apiJson<ProjectConfig>(`/api/workbench/projects/${encodeURIComponent(projectId)}/config`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),

  uploadCharacterRef: async (projectId: string, charId: string, file: File) => {
    const fd = new FormData();
    fd.append('image', file, file.name);
    return apiJson<{ character_id: string; reference_sheet_path: string; ref_url: string }>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/characters/${encodeURIComponent(charId)}/reference`,
      { method: 'POST', body: fd },
    );
  },

  uploadLocationRef: async (projectId: string, locId: string, file: File) => {
    const fd = new FormData();
    fd.append('image', file, file.name);
    return apiJson<{ location_id: string; reference_sheet_path: string; ref_url: string }>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/locations/${encodeURIComponent(locId)}/reference`,
      { method: 'POST', body: fd },
    );
  },

  // Pro Arbitrary-Image Masked Inpaint (v2.0)
  runInpaint: (payload: Record<string, unknown>) =>
    apiJson<InpaintRunResult>('/api/workbench/inpaint/run', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  // 7-Step Decomposed Pipeline API (v2.0)
  getPipelineStatus: (projectId: string) =>
    apiJson<PipelineStatusPayload>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/pipeline/status`,
    ),

  pipelineExtractBible: (projectId: string, payload: { planner_mode?: string; overwrite?: boolean } = {}) =>
    apiJson<{ project_id: string; pipeline_status: PipelineStatusPayload }>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/pipeline/bible/extract`,
      { method: 'POST', body: JSON.stringify(payload) },
    ),

  pipelineGenerateRefs: (
    projectId: string,
    payload: {
      target_type?: 'all' | 'character' | 'location';
      target_id?: string;
      sheet_layout?: 'turnaround_3view' | 'portrait_3view';
      params_override?: Record<string, unknown>;
    } = {},
  ) =>
    apiJson<{
      status: 'done';
      generated: { kind: string; id: string; name: string; ref_url: string; seed: number }[];
      pipeline_status: PipelineStatusPayload;
    }>(`/api/workbench/projects/${encodeURIComponent(projectId)}/pipeline/references/generate`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  pipelinePlanStoryboard: (projectId: string, payload: Record<string, unknown> & RedrawOptions) =>
    apiJson<{ project_id: string; pipeline_status: PipelineStatusPayload }>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/pipeline/storyboard/plan`,
      { method: 'POST', body: JSON.stringify(payload) },
    ),

  pipelineUpdateStoryboardPage: (
    projectId: string,
    pageNum: number,
    payload: { template_id?: string; summary?: string; panels?: Record<string, unknown>[] },
  ) =>
    apiJson<{ project_id: string; pipeline_status: PipelineStatusPayload }>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/pipeline/storyboard/pages/${pageNum}`,
      { method: 'PUT', body: JSON.stringify(payload) },
    ),

  pipelineCompilePrompts: (projectId: string, payload: { page?: number; panel_id?: string } = {}) =>
    apiJson<{ project_id: string; compiled_count: number; pipeline_status: PipelineStatusPayload }>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/pipeline/prompts/compile`,
      { method: 'POST', body: JSON.stringify(payload) },
    ),

  pipelineRenderPanels: (projectId: string, payload: Record<string, unknown>) =>
    apiJson<JobState>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/pipeline/panels/render`,
      { method: 'POST', body: JSON.stringify(payload) },
    ),

  pipelinePostprocess: (
    projectId: string,
    payload: {
      action: 'reletter' | 'screentone' | 'ink_normalize' | 'bg_dedetail';
      pages?: number[];
      panel_ids?: string[];
      screentone_lpi?: number;
      screentone_contrast?: number;
      screentone_preset?: string;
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
      overrides?: Record<string, unknown>;
    },
  ) =>
    apiJson<{
      project_id: string;
      action: string;
      affected_panels: string[];
      skipped_panels?: { panel_id: string; page: number; fg_ratio: number; skip_reason: string; message: string }[];
      affected_pages: number[];
      pdf_url?: string | null;
      pipeline_status: PipelineStatusPayload;
    }>(`/api/workbench/projects/${encodeURIComponent(projectId)}/pipeline/postprocess`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  pipelineQaValidate: (projectId: string) =>
    apiJson<PipelineQaReport>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/pipeline/qa/validate`,
      { method: 'POST', body: '{}' },
    ),

  pipelineExport: (projectId: string, payload: { export_render_queue?: boolean } = {}) =>
    apiJson<{
      project_id: string;
      pdf_url: string | null;
      desu_zip: string | null;
      desu_zip_url: string | null;
      render_queue_url: string | null;
      pages: number;
      pipeline_status: PipelineStatusPayload;
    }>(`/api/workbench/projects/${encodeURIComponent(projectId)}/pipeline/export`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  continueProjectPages: (projectId: string, payload: Record<string, unknown>) =>
    apiJson<JobState>(`/api/workbench/projects/${encodeURIComponent(projectId)}/continue`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  regenerateProjectPages: (projectId: string, payload: Record<string, unknown>) =>
    apiJson<JobState>(`/api/workbench/projects/${encodeURIComponent(projectId)}/pages/generate`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getPageScene: (projectId: string, pageNum: number) =>
    apiJson<CanvasScenePayload>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/pages/${pageNum}/scene`,
    ),

  putPageScene: (
    projectId: string,
    pageNum: number,
    bubbles: SceneBubble[],
    stickers: SceneSticker[],
    baseRevision: number,
  ) =>
    apiJson<{ ok: boolean; revision: number; bubbles: SceneBubble[]; stickers: SceneSticker[] }>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/pages/${pageNum}/scene`,
      {
        method: 'PUT',
        body: JSON.stringify({ bubbles, stickers, base_revision: baseRevision }),
      },
    ),

  savePagePng: (projectId: string, pageNum: number, imageDataUrl: string) =>
    apiJson<{ saved: string; url: string; width: number; height: number }>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/pages/${pageNum}/save`,
      {
        method: 'POST',
        body: JSON.stringify({ image_data_url: imageDataUrl }),
      },
    ),

  composeProject: (projectId: string) =>
    apiJson<{ project_id: string; desu_zip: string | null; pdf_url: string | null; pages: number }>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/compose`,
      { method: 'POST', body: '{}' },
    ),

  reletterProject: (projectId: string) =>
    apiJson<{ project_id: string; status: string; updated_panels: number; pages: number }>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/reletter`,
      { method: 'POST', body: '{}' },
    ),

  updateProjectStyle: (
    projectId: string,
    styleOverrides: { enable_pop_out?: boolean; bg_focus_strength?: number },
  ) =>
    apiJson<{ project_id: string; style: Record<string, unknown> }>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/style`,
      {
        method: 'POST',
        body: JSON.stringify({ style_overrides: styleOverrides }),
      },
    ),

  savePanelParams: (projectId: string, panelId: string, params: Partial<PanelGenerationParams>) =>
    apiJson<{ panel_id: string; generation_params: PanelGenerationParams }>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/panels/${encodeURIComponent(panelId)}/params`,
      {
        method: 'POST',
        body: JSON.stringify(params),
      },
    ),

  rollbackPanel: (projectId: string, panelId: string, version: number) =>
    apiJson<{
      panel_id: string;
      version: number;
      image_data_url: string;
      image_url: string;
      restored: Record<string, unknown>;
    }>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/panels/${encodeURIComponent(panelId)}/rollback`,
      {
        method: 'POST',
        body: JSON.stringify({ version }),
      },
    ),

  bgDedetailPanel: (
    projectId: string,
    panelId: string,
    overrides: {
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
    } = {},
  ) =>
    apiJson<PanelBgDedetailResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/panels/${encodeURIComponent(panelId)}/bg-dedetail`,
      {
        method: 'POST',
        body: JSON.stringify(overrides),
      },
    ),

  generatePanel: (payload: Record<string, unknown>) =>
    apiJson<{
      status: 'done';
      provider: string;
      model?: string;
      panel_id: string;
      project_id: string;
      seed?: number;
      width?: number;
      height?: number;
      image_data_url?: string;
      image_url?: string;
      generation_params?: PanelGenerationParams;
    }>('/api/workbench/panels/generate', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  uploadFiles: async (files: FileList | File[], category: 'novel' | 'comic' | 'reference' | 'auto') => {
    const fd = new FormData();
    fd.append('category', category);
    Array.from(files).forEach((f) => fd.append('files', f, f.name));
    return apiJson<{
      batch_id: string;
      category: string;
      files: { name: string; path: string; size_bytes: number }[];
      inspection: NovelInspection | ComicInspection | { kind: 'reference'; path: string; paths: string[] };
    }>(`/api/workbench/uploads?category=${encodeURIComponent(category)}`, {
      method: 'POST',
      body: fd,
    });
  },

  inspectSource: (path: string, kind: 'novel' | 'comic' | 'auto' = 'auto') =>
    apiJson<NovelInspection | ComicInspection>('/api/workbench/inspect-source', {
      method: 'POST',
      body: JSON.stringify({ path, kind }),
    }),

  previewNovel: (path: string, selection: NovelSelection) =>
    apiJson<{ story: string }>('/api/workbench/inspect-source', {
      method: 'POST',
      body: JSON.stringify({ kind: 'novel', path, preview_excerpt: true, ...selection }),
    }),

  startJob: (payload: Record<string, unknown> & RedrawOptions) =>
    apiJson<JobState>('/api/workbench/jobs', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getJob: (jobId: string) => apiJson<JobState>(`/api/workbench/jobs/${encodeURIComponent(jobId)}`),

  cancelJob: (jobId: string) =>
    apiJson<{ status: string }>(`/api/workbench/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: 'POST',
      body: '{}',
    }),

  getToolsSchema: (format: 'all' | 'openai' | 'gemini' | 'mcp' = 'all') =>
    apiJson<{
      format: string;
      count?: number;
      openai?: unknown[];
      gemini?: unknown[];
      mcp?: { name: string; description: string; inputSchema: Record<string, unknown> }[];
      tools?: unknown[];
    }>(`/api/workbench/tools/schema?format=${format}`),

  // Character Template Library (人设模板库)
  listCharacterTemplates: (params?: {
    q?: string;
    tag?: string;
    tags?: string[];
    tag_mode?: 'all' | 'any';
  }) => {
    const qs = new URLSearchParams();
    if (params?.q) qs.set('q', params.q);
    if (params?.tag) qs.set('tag', params.tag);
    if (params?.tags && params.tags.length > 0) qs.set('tags', params.tags.join(','));
    if (params?.tag_mode) qs.set('tag_mode', params.tag_mode);
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    return apiJson<CharacterTemplatesListResponse>(`/api/workbench/character-templates${suffix}`);
  },

  createCharacterTemplate: (payload: Record<string, unknown>) =>
    apiJson<CharacterTemplate>('/api/workbench/character-templates', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getCharacterTemplate: (tplId: string) =>
    apiJson<CharacterTemplate>(`/api/workbench/character-templates/${encodeURIComponent(tplId)}`),

  updateCharacterTemplate: (tplId: string, patch: Record<string, unknown>) =>
    apiJson<CharacterTemplate>(`/api/workbench/character-templates/${encodeURIComponent(tplId)}`, {
      method: 'PUT',
      body: JSON.stringify(patch),
    }),

  deleteCharacterTemplate: (tplId: string) =>
    apiJson<{ ok: boolean; deleted: string }>(
      `/api/workbench/character-templates/${encodeURIComponent(tplId)}`,
      { method: 'DELETE' },
    ),

  uploadCharacterTemplateImage: async (
    tplId: string,
    file: File,
    opts?: { kind?: CharacterTemplateImageKind; label?: string; set_primary?: boolean },
  ) => {
    const fd = new FormData();
    fd.append('image', file, file.name);
    if (opts?.kind) fd.append('kind', opts.kind);
    if (opts?.label !== undefined) fd.append('label', opts.label);
    if (opts?.set_primary) fd.append('set_primary', 'true');
    return apiJson<{ image: CharacterTemplateImage; template: CharacterTemplate }>(
      `/api/workbench/character-templates/${encodeURIComponent(tplId)}/images`,
      { method: 'POST', body: fd },
    );
  },

  deleteCharacterTemplateImage: (tplId: string, imgId: string) =>
    apiJson<CharacterTemplate>(
      `/api/workbench/character-templates/${encodeURIComponent(tplId)}/images/${encodeURIComponent(imgId)}`,
      { method: 'DELETE' },
    ),

  setPrimaryCharacterTemplateImage: (tplId: string, imgId: string) =>
    apiJson<CharacterTemplate>(
      `/api/workbench/character-templates/${encodeURIComponent(tplId)}/images/${encodeURIComponent(imgId)}/primary`,
      { method: 'POST', body: '{}' },
    ),

  applyCharacterTemplate: (
    tplId: string,
    payload: {
      project_id: string;
      target_character_id?: string;
      mode?: 'add' | 'overwrite';
      apply_generation_params?: boolean;
    },
  ) =>
    apiJson<CharacterTemplateApplyResponse>(
      `/api/workbench/character-templates/${encodeURIComponent(tplId)}/apply`,
      { method: 'POST', body: JSON.stringify(payload) },
    ),

  compileCharacterTemplatePrompt: (tplId: string, payload: Record<string, unknown>) =>
    apiJson<CharacterTemplateCompiledPrompt>(
      `/api/workbench/character-templates/${encodeURIComponent(tplId)}/compile-prompt`,
      { method: 'POST', body: JSON.stringify(payload) },
    ),

  regenerateCharacterTemplate: (tplId: string, payload: Record<string, unknown>) =>
    apiJson<CharacterTemplateRegenerateResponse>(
      `/api/workbench/character-templates/${encodeURIComponent(tplId)}/regenerate`,
      { method: 'POST', body: JSON.stringify(payload) },
    ),

  // 4-Domain Visual QA & 1-Click Auto-Repair
  visualQaPanel: (payload: {
    project_id: string;
    panel_id: string;
    audit_scope?: 'full' | 'face' | 'body' | 'scene';
    persist_qa?: boolean;
  }) =>
    apiJson<PanelVisualQaReport>('/api/workbench/visual-qa/panel', {
      method: 'POST',
      body: JSON.stringify({ audit_scope: 'full', persist_qa: true, ...payload }),
    }),

  visualQaPage: (payload: {
    project_id: string;
    page: number;
    audit_scope?: 'full' | 'face' | 'body' | 'scene';
    persist_qa?: boolean;
  }) =>
    apiJson<PageVisualQaReport>('/api/workbench/visual-qa/page', {
      method: 'POST',
      body: JSON.stringify({ audit_scope: 'full', persist_qa: true, ...payload }),
    }),

  visualQaRepair: (payload: {
    project_id: string;
    panel_id: string;
    defects?: unknown[];
    audit_scope?: 'full' | 'face' | 'body' | 'scene';
    max_rounds?: number;
    min_severity?: 'low' | 'medium' | 'high';
    auto_rollback_on_regression?: boolean;
    seed?: number;
  }) =>
    apiJson<PanelVisualQaRepairResponse>('/api/workbench/visual-qa/repair', {
      method: 'POST',
      body: JSON.stringify({
        audit_scope: 'full',
        max_rounds: 2,
        min_severity: 'medium',
        auto_rollback_on_regression: true,
        ...payload,
      }),
    }),

  // Anti-Micro-Drift Linter (project / draft / template)
  driftLintCharacters: (payload: {
    project_id?: string;
    character_id?: string;
    template_id?: string;
    character?: Record<string, unknown>;
    characters?: Record<string, unknown>[];
    apply_clean?: boolean;
  }) =>
    apiJson<DriftLintResponse>('/api/workbench/characters/drift-lint', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  // Curated Commercial Pro Style Presets
  listProPresets: () => apiJson<ProPresetsListResponse>('/api/workbench/pro-presets'),

  applyProPreset: (
    projectId: string,
    payload: {
      preset_id: string;
      apply_fonts?: boolean;
      recompile_prompts?: boolean;
      recompose?: boolean;
    },
  ) =>
    apiJson<ApplyProPresetResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/apply-pro-preset`,
      { method: 'POST', body: JSON.stringify({ apply_fonts: true, ...payload }) },
    ),

  // Multi-Format Pro Publishing Export Suite (PDF / Webtoon PNG / CBZ / HTML5 Animatic + Language Edition)
  exportProjectFormats: (
    projectId: string,
    payload: {
      allow_draft?: boolean;
      formats?: ('pdf' | 'webtoon' | 'cbz' | 'animatic_html')[];
      format?: 'pdf' | 'webtoon' | 'cbz' | 'animatic_html' | 'all';
      language?: string;
      aspect?: '16:9' | '9:16';
      webtoon_width?: number;
      webtoon_gutter?: number;
      webtoon_max_height?: number;
      recompose?: boolean;
      export_render_queue?: boolean;
    },
  ) =>
    apiJson<ProjectExportResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/export`,
      { method: 'POST', body: JSON.stringify(payload) },
    ),

  // Milestone 2: Starter Stories, Whole-Book Visual QA, Smart Bubbles, Batch Page Repair
  listStarterStories: () => apiJson<StarterStoriesResponse>('/api/workbench/starter-stories'),

  visualQaProject: (payload: { project_id: string; audit_scope?: 'full' | 'face' | 'body' | 'scene' }) =>
    apiJson<ProjectVisualQaReport>('/api/workbench/visual-qa/project', {
      method: 'POST',
      body: JSON.stringify({ audit_scope: 'full', ...payload }),
    }),

  smartLayoutBubbles: (
    projectId: string,
    pageNum: number,
    payload: { force_all?: boolean; bubble_id?: string; recompose?: boolean } = {},
  ) =>
    apiJson<SmartBubblesResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/pages/${pageNum}/smart-bubbles`,
      { method: 'POST', body: JSON.stringify({ recompose: true, ...payload }) },
    ),

  visualQaPageRepair: (payload: {
    project_id: string;
    page: number;
    max_panels?: number;
    auto_rollback_on_regression?: boolean;
  }) =>
    apiJson<PageAutoRepairResponse>('/api/workbench/visual-qa/page-repair', {
      method: 'POST',
      body: JSON.stringify({ auto_rollback_on_regression: true, ...payload }),
    }),

  // Milestone 3: Studio Doctor Self-Diagnostic (read-only)
  getStudioDoctor: (comfyUrl?: string) => {
    const qs = comfyUrl ? `?comfy_url=${encodeURIComponent(comfyUrl)}` : '';
    return apiJson<StudioDoctorResponse>(`/api/workbench/doctor${qs}`);
  },

  // Milestone 4 Wave A: Visual Juice Studio, Layout Director, Director Chips & A/B Compare
  getSfxPresets: () => apiJson<SfxPresetsCatalog>('/api/workbench/sfx-presets'),

  setPanelFx: (
    projectId: string,
    panelId: string,
    payload: { fx_layers: PanelFxLayer[]; page?: number; recompose?: boolean },
  ) =>
    apiJson<{
      ok: boolean;
      project_id: string;
      page: number;
      panel_id: string;
      fx_layers: PanelFxLayer[];
      scene: PageScene;
      page_image_url?: string;
    }>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/panels/${encodeURIComponent(panelId)}/fx`,
      { method: 'POST', body: JSON.stringify({ recompose: true, ...payload }) },
    ),

  addPageSticker: (
    projectId: string,
    pageNum: number,
    payload: {
      kind: string;
      panel_id?: string;
      x?: number;
      y?: number;
      pos_x?: number;
      pos_y?: number;
      size?: number;
      rotation?: number;
      color?: string;
      opacity?: number;
      recompose?: boolean;
    },
  ) =>
    apiJson<{
      ok: boolean;
      project_id: string;
      page: number;
      sticker: SceneSticker;
      total_stickers: number;
      scene: PageScene;
      page_image_url?: string;
    }>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/pages/${pageNum}/stickers`,
      { method: 'POST', body: JSON.stringify({ recompose: true, ...payload }) },
    ),

  deletePageSticker: (projectId: string, pageNum: number, stickerId: string) =>
    apiJson<{
      ok: boolean;
      project_id: string;
      page: number;
      deleted_sticker_id: string;
      remaining_stickers: number;
      scene: PageScene;
      page_image_url?: string;
    }>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/pages/${pageNum}/stickers/${encodeURIComponent(stickerId)}`,
      { method: 'DELETE' },
    ),

  getPageTemplates: () =>
    apiJson<{ templates: PageTemplateOption[]; count?: number }>('/api/workbench/page-templates'),

  applyPageLayoutTemplate: (projectId: string, pageNum: number, templateId: string, recompose = true) =>
    apiJson<{
      ok: boolean;
      project_id: string;
      page: number;
      template_id: string;
      panels_count: number;
      scene: PageScene;
      page_image_url?: string;
    }>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/pages/${pageNum}/layout-template`,
      { method: 'POST', body: JSON.stringify({ template_id: templateId, recompose }) },
    ),

  swapPagePanels: (projectId: string, pageNum: number, panelAId: string, panelBId: string, recompose = true) =>
    apiJson<{
      ok: boolean;
      project_id: string;
      page: number;
      panel_a_id: string;
      panel_b_id: string;
      scene: PageScene;
      page_image_url?: string;
    }>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/pages/${pageNum}/swap-panels`,
      { method: 'POST', body: JSON.stringify({ panel_a_id: panelAId, panel_b_id: panelBId, recompose }) },
    ),

  updatePageStyle: (
    projectId: string,
    pageNum: number,
    payload: {
      page_mood?: PageMoodId;
      border_width?: number;
      gutter_scale?: number;
      panel_bleed_map?: Record<string, boolean>;
      recompose?: boolean;
    },
  ) =>
    apiJson<{
      ok: boolean;
      project_id: string;
      page: number;
      page_mood: PageMoodId;
      border_width: number;
      gutter_scale: number;
      panel_bleed_map: Record<string, boolean>;
      scene: PageScene;
      page_image_url?: string;
    }>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/pages/${pageNum}/style`,
      { method: 'POST', body: JSON.stringify({ recompose: true, ...payload }) },
    ),

  getDirectorChips: () => apiJson<DirectorChipsCatalog>('/api/workbench/director-chips'),

  applyPanelDirectorChips: (projectId: string, panelId: string, chips: string[]) =>
    apiJson<{
      ok: boolean;
      project_id: string;
      panel_id: string;
      chips: string[];
      role: string;
      prompt_natural: string;
      prompt_danbooru: string;
      generation_params: PanelGenerationParams;
    }>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/panels/${encodeURIComponent(panelId)}/director-chips`,
      { method: 'POST', body: JSON.stringify({ chips }) },
    ),

  comparePanelVersions: (projectId: string, panelId: string, versionA: number, versionB: number) =>
    apiJson<PanelCompareVersionsResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/panels/${encodeURIComponent(panelId)}/compare-versions`,
      { method: 'POST', body: JSON.stringify({ version_a: versionA, version_b: versionB }) },
    ),

  // Milestone 4 Wave B: Dynamic Animatic Player & Multi-Language Global Localization
  getAnimaticTimeline: (
    projectId: string,
    opts?: { language?: string; pages?: number[] },
  ) => {
    const qs = new URLSearchParams();
    if (opts?.language) qs.set('language', opts.language);
    if (opts?.pages && opts.pages.length > 0) qs.set('pages', opts.pages.join(','));
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    return apiJson<AnimaticTimelineResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/animatic-timeline${suffix}`,
    );
  },

  getProjectLocalization: (projectId: string) =>
    apiJson<LocalizationStatusResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/localization`,
    ),

  localizeProjectPages: (
    projectId: string,
    payload: {
      target_lang: LocalizationLangCode | string;
      pages?: number[];
      use_llm?: boolean;
      glossary?: Record<string, string>;
      activate?: boolean;
      recompose?: boolean;
    },
  ) =>
    apiJson<LocalizePagesResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/localize`,
      { method: 'POST', body: JSON.stringify({ use_llm: true, activate: true, recompose: true, ...payload }) },
    ),

  setProjectLanguage: (projectId: string, language: LocalizationLangCode | string, recompose = true) =>
    apiJson<SetProjectLanguageResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/language`,
      { method: 'POST', body: JSON.stringify({ language, recompose }) },
    ),

  updateBubbleTranslation: (
    projectId: string,
    pageNum: number,
    bubbleId: string,
    payload: { language: LocalizationLangCode | string; text: string; recompose?: boolean },
  ) =>
    apiJson<UpdateTranslationResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/pages/${pageNum}/translations/${encodeURIComponent(bubbleId)}`,
      { method: 'PUT', body: JSON.stringify({ recompose: true, ...payload }) },
    ),

  // ============================================================================
  // Milestone 5: GPU VRAM Guard, Zero-VRAM Real MP4 + AI Voiceover, Single-Shot gflow Video
  // ============================================================================
  getVramStatus: () => apiJson<VramStatusResponse>('/api/workbench/vram/status'),

  releaseVram: () =>
    apiJson<VramReleaseResponse>('/api/workbench/vram/release', {
      method: 'POST',
      body: JSON.stringify({}),
    }),

  setVramPolicy: (payload: { auto_release_enabled: boolean; idle_timeout_sec: number }) =>
    apiJson<VramPolicyResponse>('/api/workbench/vram/policy', {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),

  getGflowStatus: () => apiJson<GflowStatusResponse>('/api/workbench/gflow/status'),

  getAnimaticVoices: (projectId: string, lang?: string) => {
    const qs = lang ? `?lang=${encodeURIComponent(lang)}` : '';
    return apiJson<AnimaticVoicesResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/animatic/voices${qs}`,
    );
  },

  setAnimaticVoices: (
    projectId: string,
    payload: {
      lang?: string;
      language?: string;
      voices: Record<string, { voice: string; rate?: string; pitch?: string }>;
    },
  ) =>
    apiJson<AnimaticVoicesResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/animatic/voices`,
      { method: 'PUT', body: JSON.stringify(payload) },
    ),

  exportAnimaticMp4: (projectId: string, payload: AnimaticMp4ExportRequest) =>
    apiJson<AnimaticExportMp4StartResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/export/animatic-mp4`,
      { method: 'POST', body: JSON.stringify(payload) },
    ),

  listAnimaticClips: (projectId: string) =>
    apiJson<AnimaticClipsResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/animatic/clips`,
    ),

  runBeatGflowVideo: (projectId: string, payload: BeatGflowVideoRequest) =>
    apiJson<BeatGflowVideoResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/animatic/beat-gflow-video`,
      { method: 'POST', body: JSON.stringify(payload) },
    ),

  listLivingPanels: (projectId: string) =>
    apiJson<LivingPanelsResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/animatic/living-panels`,
    ),

  setLivingPanel: (
    projectId: string,
    payload: {
      page: number;
      panel_id: string;
      mode: LivingPanelMode;
      preset?: LivingPanelPresetId | string;
      atmosphere?: string;
      sfx_cue?: string;
      intensity?: number;
      loop?: boolean;
    },
  ) =>
    apiJson<LivingPanelsResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/animatic/living-panel`,
      { method: 'PUT', body: JSON.stringify(payload) },
    ),

  autoPopulateLivingPanels: (
    projectId: string,
    payload: { overwrite?: boolean; max_per_page?: 1 | 2; target_ratio?: number } = {},
  ) =>
    apiJson<LivingPanelsResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/animatic/living-panels/auto-populate`,
      {
        method: 'POST',
        body: JSON.stringify({ overwrite: false, max_per_page: 1, target_ratio: 0.18, ...payload }),
      },
    ),

  // Milestone 8: True 2.5D Panel Layer Separation (0-VRAM CPU) & Procedural Comic SFX Catalog
  getPanelLayers: (projectId: string, panelId: string, options?: { force?: boolean }) =>
    options?.force
      ? apiJson<PanelLayersResponse>(
          `/api/workbench/projects/${encodeURIComponent(projectId)}/animatic/panel-layers/${encodeURIComponent(panelId)}`,
          { method: 'POST', body: JSON.stringify({ force: true }) },
        )
      : apiJson<PanelLayersResponse>(
          `/api/workbench/projects/${encodeURIComponent(projectId)}/animatic/panel-layers/${encodeURIComponent(panelId)}`,
        ),

  getSfxCatalog: () => apiJson<SfxCatalogResponse>('/api/workbench/sfx/catalog'),

  // Milestone 6: Comic Source Page Preview & Original ↔ Redrawn Source Compare
  getComicSourcePreviewUrl: (sourcePath: string, pageNum: number, width = 240) =>
    `/api/workbench/comic-source/preview?path=${encodeURIComponent(sourcePath)}&page=${Math.max(1, pageNum)}&w=${width}`,

  getProjectSourcePageUrl: (projectId: string, pageNum: number, width?: number) =>
    `/api/workbench/projects/${encodeURIComponent(projectId)}/source-page/${Math.max(1, pageNum)}${width ? `?w=${width}` : ''}`,

  // Milestone 7: Built-in Procedural Manga BGM Studio & 2100 Project Telemetry
  getBgmCatalog: () => apiJson<BgmCatalogResponse>('/api/workbench/bgm/catalog'),

  getProjectTelemetry: (projectId: string) =>
    apiJson<ProjectTelemetryResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/telemetry`,
    ),

  getPageWaveform: (projectId: string, pageNum: number, lang = 'zh', bins = 24) =>
    apiJson<PageAudioWaveformResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/pages/${Math.max(1, pageNum)}/waveform?lang=${encodeURIComponent(lang)}&bins=${bins}`,
    ),

  exportCollectorBundle: (projectId: string, payload: { include_pages_png?: boolean; include_source_pages?: boolean } = {}) =>
    apiJson<CollectorBundleResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/export/collector-bundle`,
      { method: 'POST', body: JSON.stringify(payload) },
    ),

  // Milestone 10: Style Lock v2, 0-VRAM Style Coherence Audit & Ink-Protected CIELAB Tone Harmonizer
  getStyleLock: (projectId: string) =>
    apiJson<StyleLockResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/style-lock`,
    ),

  updateStyleLock: (projectId: string, patch: StyleLockUpdateRequest) =>
    apiJson<StyleLockResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/style-lock`,
      { method: 'POST', body: JSON.stringify(patch) },
    ),

  runStyleCoherenceAudit: (projectId: string) =>
    apiJson<StyleCoherenceAuditResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/style-coherence-audit`,
      { method: 'POST', body: JSON.stringify({}) },
    ),

  harmonizeSceneTone: (projectId: string, opts: HarmonizeSceneToneRequest = {}) =>
    apiJson<HarmonizeSceneToneResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/harmonize-scene-tone`,
      { method: 'POST', body: JSON.stringify(opts) },
    ),

  polishProject: (projectId: string, opts: CommercialPolishRequest = {}) =>
    apiJson<CommercialPolishResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/polish`,
      { method: 'POST', body: JSON.stringify(opts) },
    ),

  // R7: Human-in-the-Loop (HIL) Confirmation Gates & Agent Interactive Protocol
  getWorkflowGuide: (params?: { mode?: 'all' | 'novel2manga' | 'manga2manga'; pages?: number }) => {
    const qs = new URLSearchParams();
    if (params?.mode) qs.set('mode', params.mode);
    if (typeof params?.pages === 'number' && params.pages > 0) qs.set('pages', String(params.pages));
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    return apiJson<WorkflowGuideResponse>(`/api/workbench/workflow/guide${suffix}`);
  },

  getProjectWorkflowGates: (projectId: string) =>
    apiJson<ProjectWorkflowGatesResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/workflow/gates`,
    ),

  updateProjectWorkflowGates: (projectId: string, patch: ProjectWorkflowGatesUpdateRequest) =>
    apiJson<ProjectWorkflowGatesResponse>(
      `/api/workbench/projects/${encodeURIComponent(projectId)}/workflow/gates`,
      { method: 'POST', body: JSON.stringify(patch) },
    ),

  // R9: Mainstream Comic & Custom Style Templates Library (画风模板库)
  listStyleTemplates: (params?: {
    category?: string;
    architecture?: string;
    color_mode?: string;
    search?: string;
  }) => {
    const qs = new URLSearchParams();
    if (params?.category) qs.set('category', params.category);
    if (params?.architecture) qs.set('architecture', params.architecture);
    if (params?.color_mode) qs.set('color_mode', params.color_mode);
    if (params?.search) qs.set('search', params.search);
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    return apiJson<StyleTemplatesListResponse>(`/api/workbench/style-templates${suffix}`);
  },

  getStyleTemplate: (tplId: string) =>
    apiJson<{ ok?: boolean; template: StyleTemplate } | StyleTemplate>(
      `/api/workbench/style-templates/${encodeURIComponent(tplId)}`,
    ),

  createStyleTemplate: (payload: Record<string, unknown>) =>
    apiJson<{ ok?: boolean; template: StyleTemplate } | StyleTemplate>('/api/workbench/style-templates', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  updateStyleTemplate: (tplId: string, patch: Record<string, unknown>) =>
    apiJson<{ ok?: boolean; template: StyleTemplate } | StyleTemplate>(
      `/api/workbench/style-templates/${encodeURIComponent(tplId)}`,
      { method: 'PUT', body: JSON.stringify(patch) },
    ),

  deleteStyleTemplate: (tplId: string) =>
    apiJson<{ ok: boolean; deleted?: string; template_id?: string }>(
      `/api/workbench/style-templates/${encodeURIComponent(tplId)}`,
      { method: 'DELETE' },
    ),

  cloneStyleTemplate: (tplId: string, payload: { name?: string; id?: string } = {}) =>
    apiJson<{ ok?: boolean; template: StyleTemplate } | StyleTemplate>(
      `/api/workbench/style-templates/${encodeURIComponent(tplId)}/clone`,
      { method: 'POST', body: JSON.stringify(payload) },
    ),

  saveStyleTemplateFromProject: (
    projectId: string,
    payload: { name?: string; category?: string; tagline?: string; tags?: string[] } = {},
  ) =>
    apiJson<{ ok?: boolean; template: StyleTemplate } | StyleTemplate>(
      `/api/workbench/style-templates/from-project/${encodeURIComponent(projectId)}`,
      { method: 'POST', body: JSON.stringify(payload) },
    ),

  applyStyleTemplateToProject: (
    tplId: string,
    payload: { project_id: string; recompile_prompts?: boolean; recompose?: boolean },
  ) =>
    apiJson<StyleTemplateApplyResponse>(
      `/api/workbench/style-templates/${encodeURIComponent(tplId)}/apply`,
      { method: 'POST', body: JSON.stringify(payload) },
    ),
};

export {
  getDesktopInfoSafe,
  getDesktopRuntime,
  hasDesktopBridge,
  openInExplorerNative,
  pickBgmFileNative,
  pickComicFilesNative,
  pickNovelFileNative,
  pickStyleImagesNative,
  saveDataUrlNative,
} from './desktopBridge';
