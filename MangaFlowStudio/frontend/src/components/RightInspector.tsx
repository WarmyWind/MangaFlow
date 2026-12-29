import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  BookOpen,
  Check,
  ChevronDown,
  ChevronRight,
  Cloud,
  Columns2,
  Dices,
  Download,
  Globe2,
  History,
  Image as ImageIcon,
  Layers,
  Loader2,
  MapPin,
  MessageCircle,
  MessageSquareDashed,
  Paintbrush,
  Plus,
  RefreshCw,
  RotateCcw,
  Save,
  ShieldCheck,
  Sliders,
  Sparkles,
  Square,
  Trash2,
  Type,
  Users,
  Wand2,
  Zap,
} from 'lucide-react';
import { PanelVisualQaCard } from './VisualQaPanel';
import { DirectorChipsCard } from './DirectorChipsCard';
import { LivingPanelCard } from './LivingPanelCard';
import { StyleLockStudioCard } from './StyleLockStudioCard';
import { LiquidTabs } from './LiquidTabs';
import { VisualJuiceStudioCard } from './VisualJuiceStudioCard';
import { LayoutDirectorControls } from './LayoutDirectorPopover';
import { LANG_META_FALLBACK } from './LocalizationModal';
import { ANIMA_DEFAULTS, MOSS_IMAGE_DEFAULTS, normalizeProviderId } from '../utils/formatters';
import {
  ensureFontSpecLoaded,
  findMatchingStudioFont,
  groupStudioFonts,
  resolveCanvasFontFamily,
} from '../utils/studioFonts';
import type {
  BackendCapabilities,
  BubbleKind,
  ComfyArchitecture,
  DirectorChipsCatalog,
  LoraBinding,
  PageMoodId,
  PageScene,
  PageTemplateOption,
  PanelFxLayer,
  PanelGenerationParams,
  PanelVisualQaReport,
  ProjectDetail,
  ProjectLetteringFonts,
  ProviderId,
  SceneBubble,
  SfxPresetsCatalog,
  StudioFontItem,
  StudioMode,
  StyleBibleConfig,
} from '../types/studio';

export type InspectorTab = 'params' | 'lettering' | 'pages';

interface RightInspectorProps {
  activeTab: InspectorTab;
  onTabChange: (tab: InspectorTab) => void;
  studioMode: StudioMode;
  backends: BackendCapabilities | null;
  project: ProjectDetail | null;
  scene: PageScene | null;
  currentPage: number;
  selectedPanelId: string | null;
  selectedBubble: SceneBubble | null;
  busyAction: string | null;
  panelQaReport?: PanelVisualQaReport | null;
  busyPanelQa?: boolean;
  busyPageQa?: boolean;
  busyRepair?: boolean;
  hasRepairComparison?: boolean;
  repairRollbackVersion?: number | null;
  onRunPanelQa?: (panelId: string) => Promise<void> | void;
  onRunPageQa?: () => Promise<void> | void;
  onRunAutoRepair?: (panelId: string) => Promise<void> | void;
  onOpenRepairComparison?: () => void;
  onOpenExportModal?: () => void;
  onSelectPanel: (panelId: string) => void;
  onSelectPage: (page: number) => void;
  onSaveParams: (panelId: string, params: PanelGenerationParams) => Promise<void>;
  onRegeneratePanel: (
    panelId: string,
    params: PanelGenerationParams,
    mode: 't2i' | 'i2i',
    editInstruction?: string,
  ) => Promise<void>;
  onOpenInpaint: (panelId: string) => void;
  onRollbackPanel: (panelId: string, version: number) => Promise<void>;
  onBgDedetailPanel?: (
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
    },
  ) => Promise<void>;
  onAddBubble: (kind: BubbleKind) => void;
  onUpdateBubble: (bubbleId: string, patch: Partial<SceneBubble>) => void;
  onDeleteBubble: (bubbleId: string) => void;
  onReletter: () => Promise<void>;
  onSavePagePng: () => Promise<void>;
  onComposePdf: () => Promise<void>;
  fonts?: StudioFontItem[];
  defaultFonts?: { speech_font: string; narration_font: string; sfx_font: string };
  onApplyLetteringFont?: (payload: {
    speech_font?: string;
    narration_font?: string;
    sfx_font?: string;
    scope: 'project' | 'page';
    page?: number;
    recompose?: boolean;
  }) => Promise<void>;
  onRefreshBackends?: () => Promise<void> | void;
  onOpenLoraHub?: (ctx?: { architecture?: string }) => void;
  onOpenStyleTemplates?: (opts?: { initialTemplateId?: string | null; action?: 'browse' | 'create' | 'save_from_project' }) => void;
  // Milestone 4 Wave A: Visual Juice Studio, Layout Director, Director Chips & A/B Compare
  sfxCatalog?: SfxPresetsCatalog | null;
  directorChipsCatalog?: DirectorChipsCatalog | null;
  pageTemplates?: PageTemplateOption[];
  swapSourcePanelId?: string | null;
  waveABusy?: boolean;
  onInsertStyledSfx?: (text: string, sfxStyle: string) => void;
  onApplySfxStyle?: (bubbleId: string, sfxStyle: string) => void;
  onSetPanelFx?: (panelId: string, layers: PanelFxLayer[]) => void;
  onAddSticker?: (kind: string, color?: string, size?: number) => void;
  onDeleteSticker?: (stickerId: string) => void;
  onApplyLayoutTemplate?: (templateId: string) => void;
  onToggleSwapMode?: () => void;
  onUpdatePageStyle?: (patch: {
    page_mood?: PageMoodId;
    border_width?: number;
    gutter_scale?: number;
    panel_bleed_map?: Record<string, boolean>;
  }) => void;
  onApplyDirectorChips?: (panelId: string, chips: string[], alsoRegenerate: boolean) => Promise<void> | void;
  onCompareVersions?: (panelId: string, versionA: number, versionB: number) => Promise<void> | void;
  // Milestone 4 Wave B: Multi-Language Localization Track Switcher
  activeLanguage?: string;
  availableLanguages?: string[];
  onSwitchLanguage?: (lang: 'zh' | 'en' | 'ja' | 'ko') => Promise<void> | void;
  onOpenLocalizationModal?: (targetLang?: 'zh' | 'en' | 'ja' | 'ko') => void;
  onJumpToPagePanel?: (page: number, panelId: string) => void;
  onReloadCurrentPage?: () => Promise<void> | void;
  onBatchSetBubbleOrientation?: (orientation: 'vertical' | 'horizontal') => void;
  onToast?: (msg: string, kind?: 'info' | 'success' | 'error') => void;
}

const DEFAULT_ARCHITECTURES: { id: ComfyArchitecture; label: string }[] = [
  { id: 'anima', label: 'Anima DiT (主力日漫默认)' },
  { id: 'moss_image', label: 'MOSS-Image (长文本/多主体/整页)' },
  { id: 'sdxl', label: 'SDXL / Illustrious / Pony' },
  { id: 'flux', label: 'Flux.1 / Flux.2' },
  { id: 'custom', label: '自定义工作流 (Custom)' },
];

const QUICK_PRESET_LABELS: Record<string, string> = {
  mature_anima_v1: 'Anima 1.0',
  anima_turbo_v11: 'Anima Turbo',
  anima_aesthetic_v11: 'Anima 排线',
  moss_image_sft_int8: 'MOSS-Image',
};

const FALLBACK_FONT_OPTIONS = [
  { label: '寒蝉半圆体 (日漫常规对白)', value: '"MF_ChillRound", "Noto Sans SC", "Microsoft YaHei", sans-serif' },
  { label: '霞鹜文楷 Medium (旁白/回忆)', value: '"MF_LXGWWenKai", "KaiTi", "Noto Serif SC", serif' },
  { label: '得意黑 (呐喊/拟声/标题)', value: '"MF_SmileySans", "Noto Sans SC", "SimHei", sans-serif' },
  { label: '思源宋体 (出版级明朝体)', value: '"MF_NotoSerifSC", "Noto Serif SC", "SimSun", serif' },
];

const BUBBLE_KINDS: { id: BubbleKind; label: string }[] = [
  { id: 'speech', label: '对白气泡' },
  { id: 'shout', label: '呐喊尖刺' },
  { id: 'thought', label: '内心云朵' },
  { id: 'whisper', label: '低语虚线' },
  { id: 'narration', label: '旁白方框' },
  { id: 'system_ui', label: '系统面板' },
  { id: 'sfx', label: '拟声词 SFX' },
  { id: 'title', label: '标题字' },
];

const PANEL_ROLE_ZH: Record<string, string> = {
  establishing: '远景建立',
  full: '全身镜头',
  medium: '中景对话',
  closeup: '情绪特写',
  impact: '冲击高潮',
  insert: '细节插入',
  scenery: '静默空镜',
  cover: '扉页封面',
};

const SWATCH_PRESETS = ['#111827', '#ffffff', '#dc2626', '#2563eb'];

function parseLoraDisplay(rawName: string): { folder: string; stem: string } {
  const norm = rawName.replace(/\\/g, '/');
  const parts = norm.split('/').filter(Boolean);
  const file = parts[parts.length - 1] || rawName;
  const stem = file.replace(/\.(safetensors|ckpt|pt|bin)$/i, '');
  const folder = parts.length >= 2 ? parts[parts.length - 2] : '';
  return { folder, stem };
}

function isLocalCheckpointModel(model: string, availableModels: string[]): boolean {
  if (!model) return false;
  if (availableModels.includes(model)) return true;
  return /\.(safetensors|ckpt|gguf|pt)$/i.test(model);
}

const StudioColorSwatch: React.FC<{
  label: string;
  value: string;
  onChange: (hex: string) => void;
}> = ({ label, value, onChange }) => {
  const hex = (value || '#ffffff').toLowerCase();
  return (
    <div className="space-y-1.5">
      <div className="text-[10.5px] text-studio-muted">{label}</div>
      <div className="flex items-center gap-1.5">
        <label className="relative h-7 flex-1 rounded-md bg-studio-panel border border-studio-border hover:border-studio-borderStrong px-2 flex items-center gap-1.5 cursor-pointer transition">
          <span
            className="w-3.5 h-3.5 rounded-sm border border-black/25 shrink-0"
            style={{ backgroundColor: hex }}
          />
          <span className="text-[10.5px] font-mono text-studio-text uppercase">{hex}</span>
          <input
            type="color"
            value={hex}
            onChange={(e) => onChange(e.target.value)}
            className="sr-only"
          />
        </label>
      </div>
      <div className="flex items-center gap-1">
        {SWATCH_PRESETS.map((sw) => (
          <button
            key={sw}
            type="button"
            title={sw}
            onClick={() => onChange(sw)}
            className={`w-5 h-5 rounded border flex items-center justify-center transition ${
              hex === sw ? 'border-indigo-500 ring-1 ring-indigo-500/40 scale-105' : 'border-studio-borderStrong'
            }`}
            style={{ backgroundColor: sw }}
          >
            {hex === sw && (
              <Check className={`w-2.5 h-2.5 ${sw === '#ffffff' ? 'text-slate-900' : 'text-white'}`} />
            )}
          </button>
        ))}
      </div>
    </div>
  );
};

export const RightInspector: React.FC<RightInspectorProps> = ({
  activeTab,
  onTabChange,
  studioMode,
  backends,
  project,
  scene,
  currentPage,
  selectedPanelId,
  selectedBubble,
  busyAction,
  panelQaReport = null,
  busyPanelQa = false,
  busyPageQa = false,
  busyRepair = false,
  hasRepairComparison = false,
  repairRollbackVersion = null,
  onRunPanelQa,
  onRunPageQa,
  onRunAutoRepair,
  onOpenRepairComparison,
  onOpenExportModal,
  onSelectPanel,
  onSelectPage,
  onSaveParams,
  onRegeneratePanel,
  onOpenInpaint,
  onRollbackPanel,
  onBgDedetailPanel,
  onAddBubble,
  onUpdateBubble,
  onDeleteBubble,
  onReletter,
  onSavePagePng,
  onComposePdf,
  fonts = [],
  defaultFonts,
  onApplyLetteringFont,
  onRefreshBackends,
  onOpenLoraHub,
  onOpenStyleTemplates,
  sfxCatalog = null,
  directorChipsCatalog = null,
  pageTemplates = [],
  swapSourcePanelId = null,
  waveABusy = false,
  onInsertStyledSfx,
  onApplySfxStyle,
  onSetPanelFx,
  onAddSticker,
  onDeleteSticker,
  onApplyLayoutTemplate,
  onToggleSwapMode,
  onUpdatePageStyle,
  onApplyDirectorChips,
  onCompareVersions,
  activeLanguage = 'zh',
  availableLanguages = ['zh'],
  onSwitchLanguage,
  onOpenLocalizationModal,
  onJumpToPagePanel,
  onReloadCurrentPage,
  onBatchSetBubbleOrientation,
  onToast,
}) => {
  const activePanel =
    scene?.panels.find((p) => p.id === selectedPanelId) ?? scene?.panels[0] ?? null;

  const [draft, setDraft] = useState<PanelGenerationParams | null>(null);
  const [promptTab, setPromptTab] = useState<'danbooru' | 'natural'>('danbooru');
  const [selectedLoraToAdd, setSelectedLoraToAdd] = useState<string>('');
  const [quickEditText, setQuickEditText] = useState<string>('');
  const [easyAdvancedOpen, setEasyAdvancedOpen] = useState<boolean>(false);
  const [schemeSpeechFont, setSchemeSpeechFont] = useState<string>('chill_round');
  const [schemeNarrationFont, setSchemeNarrationFont] = useState<string>('lxgw_wenkai');
  const [compareVerA, setCompareVerA] = useState<number>(1);
  const [compareVerB, setCompareVerB] = useState<number>(2);
  const [styleBible, setStyleBible] = useState<StyleBibleConfig | null>(null);

  useEffect(() => {
    setStyleBible(null);
  }, [project?.id]);

  const isEasy = studioMode === 'easy';
  const fontGroups = groupStudioFonts(fonts);

  // Sync lettering font scheme selectors with active project's saved `workbench_meta.lettering_fonts`
  useEffect(() => {
    const savedLf = (project?.workbench_meta?.lettering_fonts || {}) as ProjectLetteringFonts;
    const spSpec = savedLf.speech_font || defaultFonts?.speech_font || 'chill_round';
    const nrSpec = savedLf.narration_font || defaultFonts?.narration_font || 'lxgw_wenkai';
    const matchedSp = findMatchingStudioFont(spSpec, fonts);
    const matchedNr = findMatchingStudioFont(nrSpec, fonts);
    setSchemeSpeechFont(matchedSp?.id || spSpec);
    setSchemeNarrationFont(matchedNr?.id || nrSpec);
  }, [project?.id, project?.workbench_meta?.lettering_fonts, defaultFonts, fonts]);

  // Sync draft when active panel or its params change
  useEffect(() => {
    if (!activePanel) {
      setDraft(null);
      return;
    }
    const gp = activePanel.generation_params;
    const normProv = normalizeProviderId(gp.provider, {
      api_key: gp.api_key,
      base_url: gp.base_url,
      model: gp.model,
    });
    setDraft({
      ...gp,
      provider: normProv,
      loras: (gp.loras ?? []).map((l) => ({
        name: l.name,
        strength: Number(l.strength ?? 0.7),
        enabled: l.enabled !== false,
        trigger: l.trigger,
      })),
      references: gp.references ?? [],
      versions: gp.versions ?? [],
      enable_pop_out:
        gp.enable_pop_out ??
        gp.style_overrides?.enable_pop_out ??
        project?.style?.enable_pop_out ??
        true,
      bg_focus_strength:
        gp.bg_focus_strength ??
        gp.style_overrides?.bg_focus_strength ??
        project?.style?.bg_focus_strength ??
        0.65,
      bg_dedetail_enabled: Boolean(gp.bg_dedetail_enabled ?? false),
      bg_dedetail_denoise:
        typeof gp.bg_dedetail_denoise === 'number' ? gp.bg_dedetail_denoise : 0.68,
      bg_dedetail_tweaker_lora:
        gp.bg_dedetail_tweaker_lora ??
        'MOSS\\Style\\moss_context_detaile_tweaker_20261018_rank2.safetensors',
      bg_dedetail_tweaker_strength:
        typeof gp.bg_dedetail_tweaker_strength === 'number' ? gp.bg_dedetail_tweaker_strength : -0.95,
      bg_dedetail_style_lora:
        gp.bg_dedetail_style_lora ?? 'MOSS\\Style\\dayama_MOSS_LoKr_v2.safetensors',
      bg_dedetail_style_strength:
        typeof gp.bg_dedetail_style_strength === 'number' ? gp.bg_dedetail_style_strength : 0.5,
      bg_dedetail_fg_expand:
        typeof gp.bg_dedetail_fg_expand === 'number' ? gp.bg_dedetail_fg_expand : 8,
      bg_dedetail_feather:
        typeof gp.bg_dedetail_feather === 'number' ? gp.bg_dedetail_feather : 6.0,
      bg_dedetail_steps:
        typeof gp.bg_dedetail_steps === 'number' ? gp.bg_dedetail_steps : 18,
      bg_dedetail_cfg:
        typeof gp.bg_dedetail_cfg === 'number' ? gp.bg_dedetail_cfg : 2.4,
      bg_dedetail_prompt: gp.bg_dedetail_prompt ?? '',
    });
    if (normProv !== 'comfyui' || gp.architecture === 'moss_image' || gp.architecture === 'flux') {
      setPromptTab('natural');
    } else {
      setPromptTab('danbooru');
    }
  }, [activePanel, project?.style?.enable_pop_out, project?.style?.bg_focus_strength]);

  const comfy = backends?.comfyui;
  const architectures = comfy?.architectures?.length ? comfy.architectures : DEFAULT_ARCHITECTURES;
  const availableModels = comfy ? [...(comfy.unets || []), ...(comfy.checkpoints || [])] : [];
  const availableLoras = comfy?.loras || [];

  const updateDraft = <K extends keyof PanelGenerationParams>(key: K, val: PanelGenerationParams[K]) => {
    setDraft((prev) => (prev ? { ...prev, [key]: val } : prev));
  };

  const handleSwitchProvider = (nextProvider: ProviderId) => {
    if (!draft) return;
    if (nextProvider === 'comfyui') {
      const validArchs: string[] = ['anima', 'moss_image', 'sdxl', 'flux', 'custom'];
      const nextArch = (validArchs.includes(String(draft.architecture)) ? draft.architecture : 'anima') as ComfyArchitecture;
      const fallbackModel =
        nextArch === 'moss_image'
          ? MOSS_IMAGE_DEFAULTS.model
          : availableModels[0] || ANIMA_DEFAULTS.model;
      const nextModel = isLocalCheckpointModel(draft.model, availableModels) ? draft.model : fallbackModel;
      setDraft({ ...draft, provider: 'comfyui', model: nextModel, architecture: nextArch });
      setPromptTab(nextArch === 'moss_image' || nextArch === 'flux' ? 'natural' : 'danbooru');
    } else {
      const apiType = draft.api_type || 'nano_banana';
      const fallbackModel = apiType === 'openai_compat' ? 'gpt-image-1' : 'gemini-3.1-flash-image';
      const nextModel =
        isLocalCheckpointModel(draft.model, availableModels) || draft.model.startsWith('agy-')
          ? fallbackModel
          : draft.model || fallbackModel;
      setDraft({
        ...draft,
        provider: 'external_api',
        api_type: apiType,
        protocol: draft.protocol || 'interactions',
        model: nextModel,
      });
      setPromptTab('natural');
    }
  };

  const handleSwitchArchitecture = (nextArch: ComfyArchitecture) => {
    if (!draft) return;
    if (nextArch === 'moss_image') {
      setDraft({
        ...draft,
        architecture: 'moss_image',
        model: MOSS_IMAGE_DEFAULTS.model,
        clip_name: MOSS_IMAGE_DEFAULTS.clip_name,
        vae_name: MOSS_IMAGE_DEFAULTS.vae_name,
        steps: MOSS_IMAGE_DEFAULTS.steps,
        cfg: MOSS_IMAGE_DEFAULTS.cfg,
        sampler_name: MOSS_IMAGE_DEFAULTS.sampler_name,
        scheduler: MOSS_IMAGE_DEFAULTS.scheduler,
        flow_shift: MOSS_IMAGE_DEFAULTS.flow_shift,
      });
      setPromptTab('natural');
    } else if (nextArch === 'anima') {
      setDraft({
        ...draft,
        architecture: 'anima',
        model: draft.model.toLowerCase().includes('moss') ? ANIMA_DEFAULTS.model : draft.model || ANIMA_DEFAULTS.model,
        clip_name: ANIMA_DEFAULTS.clip_name,
        vae_name: ANIMA_DEFAULTS.vae_name,
        steps: ANIMA_DEFAULTS.steps,
        cfg: ANIMA_DEFAULTS.cfg,
        sampler_name: ANIMA_DEFAULTS.sampler_name,
        scheduler: ANIMA_DEFAULTS.scheduler,
        flow_shift: null,
      });
      setPromptTab('danbooru');
    } else {
      setDraft({ ...draft, architecture: nextArch });
      if (nextArch === 'flux') setPromptTab('natural');
    }
  };

  const applyPreset = (presetId: string) => {
    const preset = comfy?.presets.find((p) => p.id === presetId);
    if (!preset || !draft) return;
    const arch = preset.architecture || 'anima';
    setDraft({
      ...draft,
      provider: 'comfyui',
      architecture: arch,
      model: preset.unet_name,
      clip_name: preset.clip_name,
      vae_name: preset.vae_name,
      steps: preset.steps,
      cfg: preset.cfg,
      sampler_name: preset.sampler_name,
      scheduler: preset.scheduler,
    });
    if (arch === 'moss_image') setPromptTab('natural');
  };

  const addLoraToStack = () => {
    if (!draft) return;
    const target = selectedLoraToAdd || availableLoras[0]?.name;
    if (!target) return;
    const cur = draft.loras ?? [];
    if (cur.some((l) => l.name === target)) return;
    updateDraft('loras', [...cur, { name: target, strength: 0.7, enabled: true }]);
  };

  const updateLoraAt = (idx: number, patch: Partial<LoraBinding>) => {
    if (!draft) return;
    updateDraft(
      'loras',
      (draft.loras ?? []).map((item, i) => (i === idx ? { ...item, ...patch } : item)),
    );
  };

  const removeLoraAt = (idx: number) => {
    if (!draft) return;
    updateDraft(
      'loras',
      (draft.loras ?? []).filter((_, i) => i !== idx),
    );
  };

  const buildPayloadWithStyle = (d: PanelGenerationParams): PanelGenerationParams => ({
    ...d,
    loras: d.loras ?? [],
    references: d.references ?? [],
    versions: d.versions ?? [],
    style_overrides: {
      ...(d.style_overrides || {}),
      enable_pop_out: d.enable_pop_out,
      bg_focus_strength: d.bg_focus_strength,
    },
  });

  const isBusy = Boolean(busyAction);
  const safeLoras = draft?.loras ?? [];
  const safeRefs = draft?.references ?? [];
  const safeVersions = draft?.versions ?? [];

  return (
    <aside className="w-[348px] xl:w-[376px] shrink-0 spatial-glass border-l border-studio-border flex flex-col min-h-0 z-10">
      {/* Segmented 3-Tab Liquid Spring Header */}
      <div className="h-11 px-2.5 border-b border-studio-border flex items-center shrink-0">
        <LiquidTabs<InspectorTab>
          value={activeTab}
          onChange={onTabChange}
          fullWidth
          className="h-8 bg-studio-surface/80"
          buttonClassName="h-full px-1.5 text-[12px] font-medium gap-1.5"
          pillClassName="bg-indigo-600 shadow-sm shadow-indigo-500/30"
          options={[
            {
              id: 'params',
              testId: 'inspector-tab-params',
              label: isEasy ? '画面与质检' : '生图参数',
              icon: isEasy ? <ShieldCheck className="w-3.5 h-3.5 shrink-0" /> : <Sliders className="w-3.5 h-3.5 shrink-0" />,
            },
            {
              id: 'lettering',
              testId: 'inspector-tab-lettering',
              label: isEasy ? '气泡文字' : '嵌字微调',
              icon: <Type className="w-3.5 h-3.5 shrink-0" />,
            },
            {
              id: 'pages',
              testId: 'inspector-tab-pages',
              label: isEasy ? '页面与版式' : '页面设定',
              icon: <Layers className="w-3.5 h-3.5 shrink-0" />,
            },
          ]}
        />
      </div>

      {/* Single Smooth Scrollable Body */}
      <div className="flex-1 min-h-0 overflow-y-auto studio-scroll p-3 space-y-3.5">
        {/* ================= TAB 1: GENERATION PARAMS ================= */}
        {activeTab === 'params' && (
          <>
            {!scene || !draft || !activePanel ? (
              <div className="py-16 text-center text-xs text-studio-muted">
                请先打开一个项目并在画布上点击任意分格图片查看完整生图参数。
              </div>
            ) : (
              <>
                {/* Panel Selector Header */}
                <div className="rounded-xl bg-studio-surface border border-studio-border p-2.5 flex items-center gap-2">
                  <div className="w-10 h-10 rounded-lg bg-studio-app border border-studio-border overflow-hidden shrink-0 flex items-center justify-center">
                    {activePanel.image_url ? (
                      <img src={activePanel.image_url} alt="" className="w-full h-full object-cover" />
                    ) : (
                      <ImageIcon className="w-4 h-4 text-studio-muted" />
                    )}
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center justify-between gap-1.5">
                      <select
                        data-testid="panel-selector"
                        value={activePanel.id}
                        onChange={(e) => onSelectPanel(e.target.value)}
                        className="studio-select h-7 px-2 text-xs font-mono font-semibold flex-1 min-w-0"
                      >
                        {scene.panels.map((p) => (
                          <option key={p.id} value={p.id}>
                            #{p.index_in_page} {p.id} ({isEasy ? PANEL_ROLE_ZH[p.role] || p.role : p.role})
                          </option>
                        ))}
                      </select>
                      {!isEasy && (
                        <span className="text-[10.5px] font-mono text-studio-muted shrink-0">
                          {draft.width}×{draft.height}
                        </span>
                      )}
                    </div>
                    {draft.beat_summary && (!isEasy || /[\u4e00-\u9fff]/.test(draft.beat_summary)) && (
                      <p className="text-[10.5px] text-studio-muted truncate mt-1">{draft.beat_summary}</p>
                    )}
                    {styleBible && (
                      <button
                        type="button"
                        data-testid="panel-style-lock-badges"
                        onClick={() =>
                          document
                            .getElementById('style-lock-studio-card')
                            ?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
                        }
                        title="点击查看或调整 Style Lock v2 画风一致性护盾"
                        className="mt-1.5 flex items-center gap-1 flex-wrap text-left"
                      >
                        {styleBible.enable_style_anchor_ref && styleBible.master_style_anchor_path && (
                          <span className="px-1.5 py-0.2 rounded-full studio-badge-indigo text-[9px] font-semibold">
                            锚点已锁 ({styleBible.style_anchor_size || 512}px)
                          </span>
                        )}
                        {styleBible.enforce_gender_shields && styleBible.strict_style_lock && (
                          <span className="px-1.5 py-0.2 rounded-full studio-badge-emerald text-[9px] font-semibold">
                            性别+画风护盾
                          </span>
                        )}
                        {styleBible.opaque_core_birefnet_guard &&
                          styleBible.auto_skip_bg_dedetail_on_inpaint && (
                            <span className="px-1.5 py-0.2 rounded-full studio-badge-emerald text-[9px] font-semibold">
                              防透明核心锁
                            </span>
                          )}
                      </button>
                    )}
                  </div>
                </div>

                {/* 4-Domain Visual QA & 1-Click Auto-Repair Card (Always Front & Center!) */}
                <PanelVisualQaCard
                  panelId={activePanel.id}
                  score={draft.qa_score ?? null}
                  domainScores={draft.qa_domain_scores ?? null}
                  defects={draft.qa_defects ?? []}
                  summary={draft.qa_feedback || ''}
                  unverifiedDimensions={draft.qa_unverified_dimensions}
                  passed={draft.qa_passed}
                  report={panelQaReport}
                  busyPanelQa={busyPanelQa}
                  busyPageQa={busyPageQa}
                  busyRepair={busyRepair}
                  hasRepairComparison={hasRepairComparison}
                  rollbackVersion={repairRollbackVersion}
                  onRunPanelQa={() => onRunPanelQa && void onRunPanelQa(activePanel.id)}
                  onRunPageQa={() => onRunPageQa && void onRunPageQa()}
                  onRunAutoRepair={() => onRunAutoRepair && void onRunAutoRepair(activePanel.id)}
                  onOpenComparison={onOpenRepairComparison}
                  onQuickRollback={
                    repairRollbackVersion
                      ? () => void onRollbackPanel(activePanel.id, repairRollbackVersion)
                      : undefined
                  }
                />

                {/* Visual Director Chips (Shot / Angle / Lighting / Emotion) — Visible in BOTH Easy & Pro Modes! */}
                {onApplyDirectorChips && (
                  <DirectorChipsCard
                    panelId={activePanel.id}
                    catalog={directorChipsCatalog}
                    initialChips={draft.director_chips || []}
                    busy={isBusy || waveABusy}
                    onApplyChips={onApplyDirectorChips}
                  />
                )}

                {/* Milestone 5 (#93): Living Motion Manga Panel Quick Card (Static | 2.5D 演出 | 云端 AI 活画格) */}
                {project && (
                  <LivingPanelCard
                    project={project}
                    panel={activePanel}
                    currentPage={currentPage}
                    onToast={onToast}
                  />
                )}

                {/* Milestone 10 (#306): Style Lock v2 Studio Card (Anchor + 4 Shields + 0-VRAM Coherence Audit + Ink-Protected Harmonizer) */}
                {project && (
                  <StyleLockStudioCard
                    project={project}
                    activePanel={activePanel}
                    currentPage={currentPage}
                    isEasy={isEasy}
                    styleBible={styleBible}
                    onStyleBibleChange={setStyleBible}
                    onOpenStyleTemplates={onOpenStyleTemplates}
                    onJumpToPanel={(pg, pid) => {
                      if (onJumpToPagePanel) onJumpToPagePanel(pg, pid);
                      else {
                        onSelectPage(pg);
                        onSelectPanel(pid);
                      }
                    }}
                    onPageHarmonized={onReloadCurrentPage}
                    onToast={onToast}
                  />
                )}

                {/* Easy Mode Plain-Chinese Quick Edit Box + Collapsible Advanced Drawer Trigger */}
                {isEasy && (
                  <>
                    <div
                      data-testid="easy-panel-quick-edit-card"
                      data-glow-card=""
                      className="rounded-xl spatial-inspector-card border border-studio-border p-3 space-y-2"
                    >
                      <div className="flex items-center gap-1.5 text-[11.5px] font-semibold text-studio-text">
                        <Wand2 className="w-3.5 h-3.5 studio-accent-text" />
                        <span>自然语言精修此格</span>
                      </div>
                      <p className="text-[10.5px] text-studio-muted leading-snug">
                        不用写英文词或调步数，直接描述想改的地方，AI 自动帮你优化！
                      </p>
                      <input
                        type="text"
                        data-testid="easy-quick-edit-input"
                        value={quickEditText}
                        onChange={(e) => setQuickEditText(e.target.value)}
                        placeholder="描述想调整的表情、光影或细节…"
                        className="studio-input w-full h-8 px-2.5 text-xs"
                      />
                      <button
                        type="button"
                        data-testid="easy-quick-edit-run-btn"
                        disabled={!quickEditText.trim() || isBusy}
                        onClick={() => {
                          if (quickEditText.trim()) {
                            void onRegeneratePanel(
                              activePanel.id,
                              buildPayloadWithStyle(draft),
                              'i2i',
                              quickEditText.trim(),
                            );
                          }
                        }}
                        className="w-full h-8 rounded-lg studio-soft-indigo-btn text-xs font-semibold flex items-center justify-center gap-1.5 disabled:opacity-45 transition"
                      >
                        <Sparkles className="w-3.5 h-3.5" />
                        <span>按这句话微调当前分格</span>
                      </button>
                    </div>

                    <button
                      type="button"
                      data-testid="easy-advanced-params-toggle"
                      onClick={() => setEasyAdvancedOpen((v) => !v)}
                      className="w-full h-9 px-3 rounded-xl bg-studio-surface/70 hover:bg-studio-surface border border-studio-border flex items-center justify-between text-xs font-medium text-studio-secondary hover:text-studio-text transition"
                    >
                      <span className="flex items-center gap-1.5">
                        <Sliders className="w-3.5 h-3.5 studio-accent-text" />
                        <span>高级参数（模型 / LoRA / CFG / 采样器）</span>
                      </span>
                      {easyAdvancedOpen ? (
                        <ChevronDown className="w-4 h-4 shrink-0" />
                      ) : (
                        <ChevronRight className="w-4 h-4 shrink-0" />
                      )}
                    </button>
                  </>
                )}

                {(!isEasy || easyAdvancedOpen) && (
                  <div className="space-y-3.5">
                {/* Provider Segmented Selector (LiquidTabs) */}
                <div className="space-y-1.5">
                  <label className="text-[11px] font-semibold text-studio-secondary" title="Image Generation Provider">
                    绘画引擎
                  </label>
                  <LiquidTabs<ProviderId>
                    value={draft.provider}
                    onChange={handleSwitchProvider}
                    fullWidth
                    buttonClassName="h-7 text-[11.5px] font-medium"
                    options={[
                      { id: 'comfyui', testId: 'inspector-provider-comfyui', label: '本地 ComfyUI' },
                      { id: 'external_api', testId: 'inspector-provider-external_api', label: '外部生图 API' },
                    ]}
                  />
                </div>

                {/* ComfyUI Specific Controls */}
                {draft.provider === 'comfyui' && (
                  <div className="space-y-2.5 rounded-xl bg-studio-surface/75 border border-studio-border p-2.5">
                    {backends && !backends.comfyui.online && (
                      <div
                        data-testid="inspector-comfy-offline-banner"
                        className="p-2 rounded-lg studio-badge-amber text-[11px] space-y-1.5"
                      >
                        <div className="flex items-center gap-1.5 font-semibold">
                          <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                          <span>ComfyUI 当前未连接</span>
                        </div>
                        <div className="flex items-center gap-1.5">
                          {onRefreshBackends && (
                            <button
                              type="button"
                              onClick={() => void onRefreshBackends()}
                              className="h-6 px-2 rounded bg-studio-panel border border-studio-border text-studio-text text-[10.5px] font-medium flex items-center gap-1 hover:bg-studio-hover"
                            >
                              <RefreshCw className="w-3 h-3" />
                              <span>重新检测</span>
                            </button>
                          )}
                          <button
                            type="button"
                            onClick={() => handleSwitchProvider('external_api')}
                            className="h-6 px-2 rounded bg-indigo-600 text-white text-[10.5px] font-medium hover:bg-indigo-500"
                          >
                            切换至外部 API
                          </button>
                        </div>
                      </div>
                    )}
                    {/* Architecture Dropdown */}
                    <div className="space-y-1">
                      <label className="text-[11px] font-medium text-studio-secondary">模型架构 (Architecture)</label>
                      <select
                        data-testid="inspector-architecture-select"
                        value={draft.architecture || 'anima'}
                        onChange={(e) => handleSwitchArchitecture(e.target.value as ComfyArchitecture)}
                        className="studio-select w-full h-8 px-2 text-xs"
                      >
                        {architectures.map((a) => (
                          <option key={a.id} value={a.id}>
                            {a.label}
                          </option>
                        ))}
                      </select>
                    </div>

                    {/* Symmetrical 2x2 Quick Presets */}
                    {comfy?.presets && comfy.presets.length > 0 && (
                      <div className="space-y-1">
                        <div className="text-[10.5px] text-studio-muted">快速套用预设</div>
                        <div className="grid grid-cols-2 gap-1.5">
                          {comfy.presets.slice(0, 4).map((pr) => {
                            const isActive = draft.model === pr.unet_name;
                            return (
                              <button
                                key={pr.id}
                                type="button"
                                onClick={() => applyPreset(pr.id)}
                                title={pr.label}
                                className={`h-7 px-2 rounded-md text-[11px] font-medium truncate transition ${
                                  isActive
                                    ? 'studio-badge-indigo'
                                    : 'bg-studio-panel border border-studio-border text-studio-secondary hover:text-studio-text hover:border-studio-borderStrong'
                                }`}
                              >
                                {QUICK_PRESET_LABELS[pr.id] || pr.label.split(' ')[0]}
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    )}

                    {/* Model Dropdown */}
                    <div className="space-y-1">
                      <label className="text-[11px] font-medium text-studio-secondary">主模型 (UNET / Checkpoint)</label>
                      {availableModels.length > 0 ? (
                        <select
                          data-testid="inspector-model-select"
                          value={draft.model}
                          onChange={(e) => updateDraft('model', e.target.value)}
                          className="studio-select w-full h-8 px-2 text-xs font-mono"
                        >
                          {!availableModels.includes(draft.model) && draft.model && (
                            <option value={draft.model}>{draft.model}</option>
                          )}
                          {comfy?.unets && comfy.unets.length > 0 && (
                            <optgroup label="Diffusion Models (UNET)">
                              {comfy.unets.map((m) => (
                                <option key={m} value={m}>
                                  {m}
                                </option>
                              ))}
                            </optgroup>
                          )}
                          {comfy?.checkpoints && comfy.checkpoints.length > 0 && (
                            <optgroup label="Checkpoints (SDXL)">
                              {comfy.checkpoints.map((m) => (
                                <option key={m} value={m}>
                                  {m}
                                </option>
                              ))}
                            </optgroup>
                          )}
                        </select>
                      ) : (
                        <input
                          type="text"
                          value={draft.model}
                          onChange={(e) => updateDraft('model', e.target.value)}
                          className="studio-input w-full h-8 px-2 text-xs font-mono"
                          placeholder="oneObsessionBranch_matureAnimaV1.safetensors"
                        />
                      )}
                    </div>

                    {/* LoRA Stack Manager */}
                    <div className="space-y-2 pt-1.5 border-t border-studio-border">
                      <div className="flex items-center justify-between gap-1.5">
                        <span className="text-[11px] font-semibold text-studio-secondary">
                          LoRA 挂载栈 ({safeLoras.length})
                        </span>
                        {onOpenLoraHub ? (
                          <button
                            type="button"
                            data-testid="inspector-open-lora-hub-btn"
                            onClick={() => onOpenLoraHub({ architecture: String(draft.architecture || 'anima') })}
                            className="h-6 px-2 rounded-md studio-soft-indigo-btn text-[10.5px] font-medium flex items-center gap-1 shrink-0"
                            title="打开 LoRA 智能推荐与自动下载中心"
                          >
                            <Sparkles className="w-3 h-3" />
                            <span>推荐/下载 LoRA</span>
                          </button>
                        ) : (
                          <span className="text-[10px] text-studio-muted">支持多 LoRA 权重微调</span>
                        )}
                      </div>

                      <div className="flex gap-1.5">
                        <select
                          data-testid="inspector-lora-picker"
                          value={selectedLoraToAdd}
                          onChange={(e) => setSelectedLoraToAdd(e.target.value)}
                          className="studio-select flex-1 min-w-0 h-7 px-2 text-[11px]"
                        >
                          <option value="">
                            {availableLoras.length > 0 ? '从 ComfyUI 选择 LoRA…' : '暂无在线 LoRA 列表'}
                          </option>
                          {availableLoras.map((l) => (
                            <option key={l.name} value={l.name}>
                              [{l.family}] {l.display_name}
                            </option>
                          ))}
                        </select>
                        <button
                          type="button"
                          data-testid="inspector-add-lora-btn"
                          onClick={addLoraToStack}
                          disabled={availableLoras.length === 0}
                          className="h-7 px-2.5 rounded-md studio-soft-indigo-btn text-[11px] font-medium flex items-center gap-1 disabled:opacity-40 shrink-0"
                        >
                          <Plus className="w-3 h-3" />
                          <span>挂载</span>
                        </button>
                      </div>

                      {safeLoras.length > 0 && (
                        <div className="space-y-1.5">
                          {safeLoras.map((lora, idx) => {
                            const { folder, stem } = parseLoraDisplay(lora.name);
                            return (
                              <div
                                key={`${lora.name}-${idx}`}
                                className="rounded-lg bg-studio-panel border border-studio-border p-2 space-y-1.5"
                              >
                                <div className="flex items-center gap-1.5 min-w-0">
                                  <input
                                    type="checkbox"
                                    checked={lora.enabled !== false}
                                    onChange={(e) => updateLoraAt(idx, { enabled: e.target.checked })}
                                    className="accent-indigo-500 rounded shrink-0"
                                  />
                                  {folder && (
                                    <span className="px-1.5 py-0.5 rounded text-[9.5px] font-medium studio-badge-indigo shrink-0">
                                      {folder}
                                    </span>
                                  )}
                                  <span
                                    title={lora.name}
                                    className="text-[11px] font-mono text-studio-text truncate flex-1"
                                  >
                                    {stem}
                                  </span>
                                  <button
                                    type="button"
                                    onClick={() => removeLoraAt(idx)}
                                    className="text-studio-muted hover:text-rose-500 transition shrink-0"
                                  >
                                    <Trash2 className="w-3.5 h-3.5" />
                                  </button>
                                </div>
                                <div className="flex items-center gap-2">
                                  <input
                                    type="range"
                                    min={-2}
                                    max={2}
                                    step={0.05}
                                    value={lora.strength}
                                    onChange={(e) =>
                                      updateLoraAt(idx, { strength: parseFloat(e.target.value) })
                                    }
                                    className="studio-range flex-1"
                                  />
                                  <input
                                    type="number"
                                    step={0.05}
                                    min={-2}
                                    max={2}
                                    value={lora.strength}
                                    onChange={(e) =>
                                      updateLoraAt(idx, { strength: parseFloat(e.target.value) || 0 })
                                    }
                                    className="studio-input w-[68px] h-6 px-1.5 text-[11px] font-mono text-right"
                                  />
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {/* External API Controls */}
                {draft.provider === 'external_api' && (
                  <div
                    data-testid="inspector-external-api-card"
                    className="space-y-2 rounded-xl bg-studio-surface/75 border border-studio-border p-2.5"
                  >
                    <div className="grid grid-cols-2 gap-1.5">
                      <select
                        data-testid="inspector-api-type-select"
                        value={draft.api_type || 'nano_banana'}
                        onChange={(e) => {
                          const next = e.target.value as 'nano_banana' | 'openai_compat';
                          updateDraft('api_type', next);
                          updateDraft(
                            'model',
                            next === 'nano_banana' ? 'gemini-3.1-flash-image' : 'gpt-image-1',
                          );
                        }}
                        className="studio-select h-8 px-2 text-xs"
                      >
                        <option value="nano_banana">Gemini / Nano Banana</option>
                        <option value="openai_compat">OpenAI 兼容接口</option>
                      </select>
                      <select
                        value={draft.model}
                        onChange={(e) => updateDraft('model', e.target.value)}
                        className="studio-select h-8 px-2 text-xs"
                      >
                        {(draft.api_type === 'openai_compat'
                          ? backends?.external_api.openai_models || []
                          : backends?.external_api.nano_banana_models || []
                        ).map((m) => (
                          <option key={m.id} value={m.id}>
                            {m.label}
                          </option>
                        ))}
                      </select>
                    </div>
                    {(draft.api_type || 'nano_banana') === 'nano_banana' && (
                      <select
                        value={draft.protocol || 'interactions'}
                        onChange={(e) => updateDraft('protocol', e.target.value)}
                        className="studio-select w-full h-7 px-2 text-[11px]"
                      >
                        <option value="interactions">协议：Gemini Interactions API</option>
                        <option value="generate_content">协议：Gemini GenerateContent</option>
                        <option value="vertex_ai">协议：Vertex AI</option>
                        <option value="openai_compat">协议：OpenAI 兼容网关</option>
                      </select>
                    )}
                    <input
                      type="text"
                      value={draft.base_url || ''}
                      onChange={(e) => updateDraft('base_url', e.target.value)}
                      placeholder="Base URL（留空使用官方默认地址）"
                      className="studio-input w-full h-7 px-2 text-xs font-mono"
                    />
                    <input
                      type="password"
                      value={draft.api_key || ''}
                      onChange={(e) => updateDraft('api_key', e.target.value)}
                      placeholder="API Key（留空自动读取环境变量）"
                      className="studio-input w-full h-7 px-2 text-xs font-mono"
                    />
                  </div>
                )}

                {/* Style Overrides (clean Chinese copy; technical key in tooltip only) */}
                <div className="rounded-xl bg-studio-surface/75 border border-studio-border p-2.5 space-y-2.5">
                  <div className="text-[11px] font-semibold text-studio-secondary">画面演出与风格控制</div>
                  <label
                    title="技术参数: enable_pop_out — 允许冲击格角色肢体或武器突破格框"
                    className="flex items-center justify-between gap-2 cursor-pointer"
                  >
                    <div>
                      <div className="text-xs text-studio-text">主体破框张力</div>
                      <div className="text-[10.5px] text-studio-muted">高潮冲击格人物突破边框增强张力</div>
                    </div>
                    <input
                      type="checkbox"
                      data-testid="inspector-pop-out-toggle"
                      checked={Boolean(draft.enable_pop_out)}
                      onChange={(e) => updateDraft('enable_pop_out', e.target.checked)}
                      className="w-4 h-4 accent-indigo-500 rounded"
                    />
                  </label>

                  <div
                    title="技术参数: bg_focus_strength (0.0–1.0) — 彩漫背景景深虚化与主焦点突出"
                    className="space-y-1"
                  >
                    <div className="flex items-center justify-between text-[11px]">
                      <span className="text-studio-text">背景景深虚化</span>
                      <span className="font-mono font-semibold studio-accent-text">
                        {(draft.bg_focus_strength ?? 0.65).toFixed(2)}
                      </span>
                    </div>
                    <input
                      type="range"
                      data-testid="inspector-bg-focus-slider"
                      min={0}
                      max={1}
                      step={0.05}
                      value={draft.bg_focus_strength ?? 0.65}
                      onChange={(e) => updateDraft('bg_focus_strength', parseFloat(e.target.value))}
                      className="studio-range w-full"
                    />
                  </div>
                </div>

                {/* BiRefNet Foreground-Protected Background-Only De-detailing */}
                <div
                  data-testid="inspector-bg-dedetail-card"
                  className="rounded-xl bg-studio-surface/75 border border-studio-border p-2.5 space-y-2.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5 min-w-0">
                      <ShieldCheck className="w-3.5 h-3.5 text-emerald-500 shrink-0" />
                      <span className="text-[11px] font-semibold text-studio-text truncate">
                        仅背景降细节（BiRefNet 角色保护）
                      </span>
                    </div>
                    <span className="px-1.5 py-0.5 rounded studio-badge-emerald text-[9.5px] font-medium shrink-0">
                      前景零污染
                    </span>
                  </div>

                  <label
                    title="技术参数: bg_dedetail_enabled — MOSS-Image 重绘/生图完成后自动用 BiRefNet 保护人物并简化背景"
                    className="flex items-center justify-between gap-2 cursor-pointer"
                  >
                    <div>
                      <div className="text-xs text-studio-text">生图后自动仅背景降细节</div>
                      <div className="text-[10.5px] text-studio-muted">
                        开启后每次重绘/生图自动简化背景，人物零影响
                      </div>
                    </div>
                    <input
                      type="checkbox"
                      data-testid="inspector-bg-dedetail-toggle"
                      checked={Boolean(draft.bg_dedetail_enabled)}
                      onChange={(e) => updateDraft('bg_dedetail_enabled', e.target.checked)}
                      className="w-4 h-4 accent-indigo-500 rounded shrink-0"
                    />
                  </label>

                  <div className="space-y-2 pt-0.5">
                    <div className="space-y-1">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="text-studio-muted">背景重绘幅度 (Denoise)</span>
                        <span className="font-mono font-semibold studio-accent-text">
                          {(draft.bg_dedetail_denoise ?? 0.68).toFixed(2)}
                        </span>
                      </div>
                      <input
                        type="range"
                        data-testid="inspector-bg-dedetail-denoise-slider"
                        min={0.3}
                        max={0.85}
                        step={0.01}
                        value={draft.bg_dedetail_denoise ?? 0.68}
                        onChange={(e) => updateDraft('bg_dedetail_denoise', parseFloat(e.target.value))}
                        className="studio-range w-full"
                      />
                    </div>

                    <div className="space-y-1">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="text-studio-muted">Detail Tweaker 负权重</span>
                        <span className="font-mono font-semibold studio-accent-text">
                          {(draft.bg_dedetail_tweaker_strength ?? -0.95).toFixed(2)}
                        </span>
                      </div>
                      <input
                        type="range"
                        data-testid="inspector-bg-dedetail-tweaker-slider"
                        min={-1.5}
                        max={0}
                        step={0.05}
                        value={draft.bg_dedetail_tweaker_strength ?? -0.95}
                        onChange={(e) =>
                          updateDraft('bg_dedetail_tweaker_strength', parseFloat(e.target.value))
                        }
                        className="studio-range w-full"
                      />
                    </div>

                    <div className="space-y-1">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="text-studio-muted">背景手绘 LoRA 强度</span>
                        <span className="font-mono font-semibold studio-accent-text">
                          {(draft.bg_dedetail_style_strength ?? 0.5).toFixed(2)}
                        </span>
                      </div>
                      <input
                        type="range"
                        data-testid="inspector-bg-dedetail-style-slider"
                        min={0}
                        max={1}
                        step={0.05}
                        value={draft.bg_dedetail_style_strength ?? 0.5}
                        onChange={(e) =>
                          updateDraft('bg_dedetail_style_strength', parseFloat(e.target.value))
                        }
                        className="studio-range w-full"
                      />
                    </div>
                  </div>

                  <button
                    type="button"
                    data-testid="inspector-bg-dedetail-run-btn"
                    disabled={!activePanel.image_url || isBusy || !onBgDedetailPanel}
                    onClick={() =>
                      onBgDedetailPanel &&
                      void onBgDedetailPanel(activePanel.id, {
                        bg_dedetail_denoise: draft.bg_dedetail_denoise ?? 0.68,
                        bg_dedetail_tweaker_lora: draft.bg_dedetail_tweaker_lora,
                        bg_dedetail_tweaker_strength: draft.bg_dedetail_tweaker_strength ?? -0.95,
                        bg_dedetail_style_lora: draft.bg_dedetail_style_lora,
                        bg_dedetail_style_strength: draft.bg_dedetail_style_strength ?? 0.5,
                        bg_dedetail_fg_expand: draft.bg_dedetail_fg_expand ?? 8,
                        bg_dedetail_feather: draft.bg_dedetail_feather ?? 6.0,
                        bg_dedetail_steps: draft.bg_dedetail_steps ?? 18,
                        bg_dedetail_cfg: draft.bg_dedetail_cfg ?? 2.4,
                        bg_dedetail_prompt: draft.bg_dedetail_prompt ?? '',
                      })
                    }
                    className="w-full h-8 px-2.5 rounded-lg studio-soft-indigo-btn text-[11.5px] font-semibold flex items-center justify-center gap-1.5 disabled:opacity-45 transition"
                  >
                    {busyAction === 'bg_dedetail' ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <ShieldCheck className="w-3.5 h-3.5" />
                    )}
                    <span>仅对当前格背景降细节（保留角色）</span>
                  </button>
                  <div className="text-[10px] text-studio-muted text-center">
                    不重画人物 · 约 35s 优化背景 · 自动留档可回滚
                  </div>
                </div>

                {/* Prompts */}
                <div className="space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-semibold text-studio-secondary">正向提示词 (Prompt)</span>
                    <div className="flex bg-studio-surface p-0.5 rounded-md border border-studio-border text-[10.5px]">
                      <button
                        type="button"
                        onClick={() => setPromptTab('danbooru')}
                        className={`px-2 py-0.5 rounded ${
                          promptTab === 'danbooru'
                            ? 'bg-indigo-600 text-white'
                            : 'text-studio-muted hover:text-studio-text'
                        }`}
                      >
                        Danbooru
                      </button>
                      <button
                        type="button"
                        onClick={() => setPromptTab('natural')}
                        className={`px-2 py-0.5 rounded ${
                          promptTab === 'natural'
                            ? 'bg-indigo-600 text-white'
                            : 'text-studio-muted hover:text-studio-text'
                        }`}
                      >
                        自然语言
                      </button>
                    </div>
                  </div>
                  <textarea
                    rows={4}
                    value={promptTab === 'danbooru' ? draft.prompt_danbooru : draft.prompt_natural}
                    onChange={(e) =>
                      updateDraft(
                        promptTab === 'danbooru' ? 'prompt_danbooru' : 'prompt_natural',
                        e.target.value,
                      )
                    }
                    className="studio-input w-full p-2 text-[11.5px] font-mono leading-relaxed resize-y"
                    placeholder="输入画面提示词…"
                  />
                  <div className="space-y-1">
                    <label className="text-[11px] font-medium text-studio-muted">负向提示词 (Negative)</label>
                    <textarea
                      rows={2}
                      value={draft.negative_prompt}
                      onChange={(e) => updateDraft('negative_prompt', e.target.value)}
                      className="studio-input w-full p-2 text-[11px] font-mono leading-relaxed resize-y"
                    />
                  </div>
                </div>

                {/* Sampling & Size Parameters Grid */}
                <div className="space-y-2 rounded-xl bg-studio-surface/75 border border-studio-border p-2.5">
                  <div className="text-[11px] font-semibold text-studio-secondary">采样与画幅参数</div>
                  <div className="grid grid-cols-2 gap-2">
                    <div>
                      <label className="text-[10.5px] text-studio-muted block mb-1">步数 Steps</label>
                      <input
                        type="number"
                        min={1}
                        max={100}
                        value={draft.steps}
                        onChange={(e) => updateDraft('steps', parseInt(e.target.value, 10) || 28)}
                        className="studio-input w-full h-7 px-2 text-xs font-mono"
                      />
                    </div>
                    <div>
                      <label className="text-[10.5px] text-studio-muted block mb-1">CFG 引导</label>
                      <input
                        type="number"
                        step={0.5}
                        min={0.5}
                        max={30}
                        value={draft.cfg}
                        onChange={(e) => updateDraft('cfg', parseFloat(e.target.value) || 4.5)}
                        className="studio-input w-full h-7 px-2 text-xs font-mono"
                      />
                    </div>
                    <div>
                      <label className="text-[10.5px] text-studio-muted block mb-1">采样器 Sampler</label>
                      <select
                        value={draft.sampler_name}
                        onChange={(e) => updateDraft('sampler_name', e.target.value)}
                        className="studio-select w-full h-7 px-1.5 text-[11.5px] font-mono"
                      >
                        {(comfy?.samplers || ['er_sde', 'euler', 'euler_ancestral', 'dpmpp_2m']).map((s) => (
                          <option key={s} value={s}>
                            {s}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="text-[10.5px] text-studio-muted block mb-1">调度器 Scheduler</label>
                      <select
                        value={draft.scheduler}
                        onChange={(e) => updateDraft('scheduler', e.target.value)}
                        className="studio-select w-full h-7 px-1.5 text-[11.5px] font-mono"
                      >
                        {(comfy?.schedulers || ['simple', 'normal', 'sgm_uniform', 'karras']).map((s) => (
                          <option key={s} value={s}>
                            {s}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>

                  {/* Seed + Random */}
                  <div>
                    <label className="text-[10.5px] text-studio-muted block mb-1">随机种子 Seed (-1 随机)</label>
                    <div className="flex gap-1.5">
                      <input
                        type="number"
                        value={draft.seed}
                        onChange={(e) => updateDraft('seed', parseInt(e.target.value, 10))}
                        className="studio-input flex-1 h-7 px-2 text-xs font-mono"
                      />
                      <button
                        type="button"
                        title="生成随机种子"
                        onClick={() => updateDraft('seed', Math.floor(Math.random() * 2147483647))}
                        className="h-7 px-2 rounded-md bg-studio-panel border border-studio-border hover:bg-studio-hover text-studio-secondary hover:text-studio-text transition"
                      >
                        <Dices className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>

                  {/* Size + Bucket Quick Pick */}
                  <div className="grid grid-cols-2 gap-2">
                    <div>
                      <label className="text-[10.5px] text-studio-muted block mb-1">宽度 Width</label>
                      <input
                        type="number"
                        step={64}
                        value={draft.width}
                        onChange={(e) => updateDraft('width', parseInt(e.target.value, 10) || 1024)}
                        className="studio-input w-full h-7 px-2 text-xs font-mono"
                      />
                    </div>
                    <div>
                      <label className="text-[10.5px] text-studio-muted block mb-1">高度 Height</label>
                      <input
                        type="number"
                        step={64}
                        value={draft.height}
                        onChange={(e) => updateDraft('height', parseInt(e.target.value, 10) || 1024)}
                        className="studio-input w-full h-7 px-2 text-xs font-mono"
                      />
                    </div>
                  </div>

                  {backends?.buckets && (
                    <select
                      value=""
                      onChange={(e) => {
                        const b = backends.buckets.find((x) => x.label === e.target.value);
                        if (b) {
                          updateDraft('width', b.width);
                          updateDraft('height', b.height);
                        }
                      }}
                      className="studio-select w-full h-7 px-2 text-[11px] text-studio-secondary"
                    >
                      <option value="">快速套用标准漫画画幅…</option>
                      {backends.buckets.map((b) => (
                        <option key={b.label} value={b.label}>
                          {b.label}
                        </option>
                      ))}
                    </select>
                  )}

                  {/* Denoise Slider */}
                  <div className="space-y-1 pt-0.5">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-studio-muted">重绘幅度 Denoise (I2I / 局部重绘)</span>
                      <span className="font-mono font-semibold studio-accent-text">{draft.denoise.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={0.05}
                      max={1.0}
                      step={0.05}
                      value={draft.denoise}
                      onChange={(e) => updateDraft('denoise', parseFloat(e.target.value))}
                      className="studio-range w-full"
                    />
                  </div>
                </div>
                  </div>
                )}

                {/* Bound References */}
                {safeRefs.length > 0 && (
                  <div className="space-y-1.5">
                    <div className="text-[11px] font-semibold text-studio-secondary">
                      绑定参考图 ({safeRefs.length})
                    </div>
                    <div className="flex gap-2 overflow-x-auto studio-scroll pb-1">
                      {safeRefs.map((r, i) => (
                        <div
                          key={`${r.path}-${i}`}
                          className="w-16 shrink-0 rounded-lg bg-studio-surface border border-studio-border overflow-hidden"
                        >
                          <div className="w-16 h-16 bg-studio-app flex items-center justify-center">
                            {r.url ? (
                              <img src={r.url} alt={r.name} className="w-full h-full object-cover" />
                            ) : (
                              <ImageIcon className="w-4 h-4 text-studio-muted" />
                            )}
                          </div>
                          <div className="px-1 py-0.5 text-[9.5px] text-studio-muted truncate text-center">
                            {r.name}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Render History Version Strip (80x80 cards + active badge + Any-Two-Version A/B Compare!) */}
                {safeVersions.length > 0 && (
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between gap-2 text-[11px] font-semibold text-studio-secondary">
                      <span className="flex items-center gap-1.5">
                        <History className="w-3.5 h-3.5" />
                        <span>渲染历史版本 ({safeVersions.length})</span>
                      </span>
                      {safeVersions.length >= 2 && onCompareVersions && (
                        <div className="flex items-center gap-1">
                          <select
                            data-testid="inspector-ab-ver-a"
                            value={
                              safeVersions.some((v) => v.version === compareVerA)
                                ? compareVerA
                                : safeVersions[0].version
                            }
                            onChange={(e) => setCompareVerA(Number(e.target.value))}
                            className="studio-select h-6 px-1 text-[10px] font-mono"
                          >
                            {safeVersions.map((v) => (
                              <option key={v.version} value={v.version}>
                                v{v.version}
                              </option>
                            ))}
                          </select>
                          <span className="text-[10px] text-studio-muted">vs</span>
                          <select
                            data-testid="inspector-ab-ver-b"
                            value={
                              safeVersions.some((v) => v.version === compareVerB)
                                ? compareVerB
                                : safeVersions[safeVersions.length - 1].version
                            }
                            onChange={(e) => setCompareVerB(Number(e.target.value))}
                            className="studio-select h-6 px-1 text-[10px] font-mono"
                          >
                            {safeVersions.map((v) => (
                              <option key={v.version} value={v.version}>
                                v{v.version}
                              </option>
                            ))}
                          </select>
                          <button
                            type="button"
                            data-testid="inspector-ab-compare-btn"
                            disabled={isBusy || waveABusy}
                            onClick={() => {
                              const va = safeVersions.some((v) => v.version === compareVerA)
                                ? compareVerA
                                : safeVersions[0].version;
                              const vb = safeVersions.some((v) => v.version === compareVerB)
                                ? compareVerB
                                : safeVersions[safeVersions.length - 1].version;
                              void onCompareVersions(activePanel.id, va, vb);
                            }}
                            className="h-6 px-1.5 rounded studio-soft-indigo-btn text-[10px] font-semibold flex items-center gap-1 whitespace-nowrap disabled:opacity-45"
                            title="用滑块对比任意两个历史版本的画面与参数差异"
                          >
                            <Columns2 className="w-3 h-3" />
                            <span>A/B 对比</span>
                          </button>
                        </div>
                      )}
                    </div>
                    <div className="flex gap-2 overflow-x-auto studio-scroll pb-1">
                      {safeVersions.map((ver) => {
                        const isActiveVer =
                          (draft.active_version ?? safeVersions[safeVersions.length - 1]?.version) ===
                          ver.version;
                        return (
                          <button
                            key={ver.version}
                            type="button"
                            disabled={isBusy}
                            onClick={() => onRollbackPanel(activePanel.id, ver.version)}
                            title={`点击回滚到 v${ver.version} (seed=${ver.seed ?? '-'})`}
                            className={`group w-20 shrink-0 rounded-lg bg-studio-surface border overflow-hidden text-left transition ${
                              isActiveVer
                                ? 'border-indigo-500 ring-2 ring-indigo-500/35'
                                : 'border-studio-border hover:border-indigo-500'
                            }`}
                          >
                            <div className="relative w-20 h-20 bg-studio-app flex items-center justify-center">
                              {ver.image_url ? (
                                <img src={ver.image_url} alt="" className="w-full h-full object-cover" />
                              ) : (
                                <span className="text-[10px] text-studio-muted">v{ver.version}</span>
                              )}
                              {isActiveVer && (
                                <span className="absolute top-1 left-1 px-1.5 py-0.5 rounded bg-indigo-600 text-white text-[9px] font-semibold shadow-sm">
                                  当前
                                </span>
                              )}
                              <div className="absolute inset-0 bg-indigo-600/75 opacity-0 group-hover:opacity-100 flex items-center justify-center transition">
                                <RotateCcw className="w-4 h-4 text-white" />
                              </div>
                            </div>
                            <div className="px-1.5 py-1 flex items-center justify-center gap-1 text-[10px] text-studio-secondary whitespace-nowrap">
                              <span className="font-mono font-semibold text-studio-text">v{ver.version}</span>
                              <span className="text-studio-muted">·</span>
                              <span className="text-studio-muted truncate">
                                {(() => {
                                  const a = (ver.action || 'generate').toLowerCase();
                                  if (a === 'initial' || a === 'generate' || a === 'gen') return '生图';
                                  if (a === 'inpaint') return '局绘';
                                  if (a === 'bg_dedetail') return '降细';
                                  if (a === 'i2i' || a === 'edit') return '微调';
                                  if (a === 'regenerate' || a === 't2i' || a === 'redraw') return '重绘';
                                  return a;
                                })()}
                              </span>
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}
              </>
            )}
          </>
        )}

        {/* ================= TAB 2: LETTERING & LOCALIZED EDIT ================= */}
        {activeTab === 'lettering' && (
          <>
            {/* Multi-Language Global Localization Track Switcher (中 | EN | 日 | 한) */}
            {onOpenLocalizationModal && (
              <div
                data-testid="lettering-language-card"
                className="rounded-xl bg-studio-surface/90 border border-studio-border p-3 space-y-2"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 min-w-0">
                    <Globe2 className="w-3.5 h-3.5 studio-accent-text shrink-0" />
                    <span className="text-[11.5px] font-semibold text-studio-text truncate">
                      多语出海音轨 (中/EN/日/한)
                    </span>
                  </div>
                  <button
                    type="button"
                    data-testid="open-localization-modal-btn"
                    onClick={() => onOpenLocalizationModal('en')}
                    className="h-6 px-2 rounded-md studio-soft-indigo-btn text-[10.5px] font-semibold flex items-center gap-1 shrink-0"
                  >
                    <Sparkles className="w-3 h-3" />
                    <span>一键多语出海</span>
                  </button>
                </div>

                <div className="grid grid-cols-4 gap-1 bg-studio-panel p-0.5 rounded-lg border border-studio-border">
                  {LANG_META_FALLBACK.map((lang) => {
                    const isActive = activeLanguage === lang.code;
                    const isReady = availableLanguages.includes(lang.code) || lang.code === 'zh';
                    return (
                      <button
                        key={lang.code}
                        type="button"
                        data-testid={`lang-track-${lang.code}`}
                        disabled={isBusy || waveABusy}
                        onClick={() => {
                          if (isReady && onSwitchLanguage) {
                            void onSwitchLanguage(lang.code);
                          } else {
                            onOpenLocalizationModal(lang.code);
                          }
                        }}
                        title={
                          isReady
                            ? `无损切换画布为 ${lang.label} (${lang.orientHint})`
                            : `尚未翻译 ${lang.label} — 点击打开多语出海一键翻译`
                        }
                        className={`h-7 rounded text-[11px] font-semibold flex items-center justify-center gap-1 transition disabled:opacity-45 ${
                          isActive
                            ? 'bg-indigo-600 text-white shadow-sm'
                            : isReady
                              ? 'text-studio-text hover:bg-studio-surface'
                              : 'text-studio-muted hover:text-studio-text hover:bg-studio-surface'
                        }`}
                      >
                        <span>{lang.short}</span>
                        {isReady && !isActive && (
                          <span className="w-1.5 h-1.5 rounded-full bg-emerald-500" />
                        )}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {/* Commercial Manga Font Scheme Switcher (Always visible!) */}
            <div
              data-testid="lettering-font-scheme-card"
              className="rounded-xl bg-studio-surface/85 border border-studio-border p-3 space-y-2.5"
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 min-w-0">
                  <Type className="w-3.5 h-3.5 studio-accent-text shrink-0" />
                  <span className="text-[11.5px] font-semibold text-studio-text truncate">
                    漫画字体方案（一键切换）
                  </span>
                </div>
                <span className="px-1.5 py-0.5 rounded studio-badge-emerald text-[9.5px] font-medium shrink-0">
                  导出一致
                </span>
              </div>

              {/* Speech Dialogue Font */}
              <div className="space-y-1">
                <label className="text-[10.5px] text-studio-muted block">对白气泡字体</label>
                <select
                  data-testid="scheme-speech-font-select"
                  value={schemeSpeechFont}
                  onChange={(e) => {
                    const nextId = e.target.value;
                    setSchemeSpeechFont(nextId);
                    void ensureFontSpecLoaded(nextId, fonts);
                  }}
                  className="studio-select w-full h-7 px-2 text-xs"
                >
                  {fonts.length === 0 ? (
                    <option value={schemeSpeechFont}>寒蝉半圆体</option>
                  ) : (
                    <>
                      {fontGroups.bundled.length > 0 && (
                        <optgroup label="内置可商用漫画字体">
                          {fontGroups.bundled.map((f) => (
                            <option key={f.id} value={f.id}>
                              {f.name} · {f.category === 'dialogue' ? '对白推荐' : f.category === 'narration' ? '旁白推荐' : '呐喊/拟声'}
                            </option>
                          ))}
                        </optgroup>
                      )}
                      {fontGroups.user.length > 0 && (
                        <optgroup label="用户自定义字体">
                          {fontGroups.user.map((f) => (
                            <option key={f.id} value={f.id}>
                              {f.name}
                            </option>
                          ))}
                        </optgroup>
                      )}
                      {fontGroups.system.length > 0 && (
                        <optgroup label="本机中文 / 日文字体">
                          {fontGroups.system.map((f) => (
                            <option key={f.id} value={f.id}>
                              {f.name}
                            </option>
                          ))}
                        </optgroup>
                      )}
                    </>
                  )}
                </select>
                <div
                  data-testid="scheme-speech-font-preview"
                  style={{ fontFamily: resolveCanvasFontFamily(schemeSpeechFont, fonts) }}
                  className="px-2.5 py-1.5 rounded-md bg-studio-panel border border-studio-border text-[13px] text-studio-text truncate"
                >
                  求求你，不要扔掉我。
                </div>
              </div>

              {/* Narration / Monologue Font */}
              <div className="space-y-1">
                <label className="text-[10.5px] text-studio-muted block">旁白 / 独白字体</label>
                <select
                  data-testid="scheme-narration-font-select"
                  value={schemeNarrationFont}
                  onChange={(e) => {
                    const nextId = e.target.value;
                    setSchemeNarrationFont(nextId);
                    void ensureFontSpecLoaded(nextId, fonts);
                  }}
                  className="studio-select w-full h-7 px-2 text-xs"
                >
                  {fonts.length === 0 ? (
                    <option value={schemeNarrationFont}>霞鹜文楷 Medium</option>
                  ) : (
                    <>
                      {fontGroups.bundled.length > 0 && (
                        <optgroup label="内置可商用漫画字体">
                          {fontGroups.bundled.map((f) => (
                            <option key={f.id} value={f.id}>
                              {f.name} · {f.category === 'narration' ? '旁白推荐' : f.category === 'dialogue' ? '对白推荐' : '呐喊/拟声'}
                            </option>
                          ))}
                        </optgroup>
                      )}
                      {fontGroups.user.length > 0 && (
                        <optgroup label="用户自定义字体">
                          {fontGroups.user.map((f) => (
                            <option key={f.id} value={f.id}>
                              {f.name}
                            </option>
                          ))}
                        </optgroup>
                      )}
                      {fontGroups.system.length > 0 && (
                        <optgroup label="本机中文 / 日文字体">
                          {fontGroups.system.map((f) => (
                            <option key={f.id} value={f.id}>
                              {f.name}
                            </option>
                          ))}
                        </optgroup>
                      )}
                    </>
                  )}
                </select>
                <div
                  data-testid="scheme-narration-font-preview"
                  style={{ fontFamily: resolveCanvasFontFamily(schemeNarrationFont, fonts) }}
                  className="px-2.5 py-1.5 rounded-md bg-studio-panel border border-studio-border text-[13px] text-studio-text truncate"
                >
                  雨夜的巷口，路灯微微闪烁。
                </div>
              </div>

              {/* Apply Scope Action Buttons */}
              <div className="grid grid-cols-12 gap-1.5 pt-0.5">
                <button
                  type="button"
                  data-testid="apply-font-page-btn"
                  disabled={!project || !scene || isBusy || !onApplyLetteringFont}
                  onClick={() =>
                    onApplyLetteringFont &&
                    void onApplyLetteringFont({
                      speech_font: schemeSpeechFont,
                      narration_font: schemeNarrationFont,
                      scope: 'page',
                      page: currentPage,
                      recompose: true,
                    })
                  }
                  className="col-span-5 h-8 px-2 rounded-lg bg-studio-panel hover:bg-studio-hover border border-studio-border text-[11px] font-medium text-studio-text flex items-center justify-center gap-1 disabled:opacity-40 transition whitespace-nowrap"
                >
                  {busyAction === 'font_page' ? (
                    <Loader2 className="w-3 h-3 animate-spin" />
                  ) : (
                    <Check className="w-3 h-3 studio-emerald-text" />
                  )}
                  <span>应用到本页</span>
                </button>
                <button
                  type="button"
                  data-testid="apply-font-project-btn"
                  disabled={!project || isBusy || !onApplyLetteringFont}
                  onClick={() =>
                    onApplyLetteringFont &&
                    void onApplyLetteringFont({
                      speech_font: schemeSpeechFont,
                      narration_font: schemeNarrationFont,
                      scope: 'project',
                      recompose: true,
                    })
                  }
                  className="col-span-7 h-8 px-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-[11px] font-semibold flex items-center justify-center gap-1 shadow-sm disabled:opacity-40 transition whitespace-nowrap"
                >
                  {busyAction === 'font_project' ? (
                    <Loader2 className="w-3 h-3 animate-spin" />
                  ) : (
                    <Sparkles className="w-3 h-3" />
                  )}
                  <span>应用到全项目并重排合页</span>
                </button>
              </div>
            </div>

            {/* Page-Wide Lettering Quick Actions (Vertical/Horizontal + Smart Face-Avoid Reletter) */}
            <div className="rounded-xl bg-studio-surface/75 border border-studio-border p-2.5 space-y-2">
              <div className="text-[11px] font-semibold text-studio-secondary">整页排版快捷操作</div>
              <div className="grid grid-cols-3 gap-1.5">
                <button
                  type="button"
                  data-testid="batch-bubbles-vertical-btn"
                  disabled={!scene || !onBatchSetBubbleOrientation}
                  onClick={() => onBatchSetBubbleOrientation && onBatchSetBubbleOrientation('vertical')}
                  title="将当前页全部对白/旁白切换为日漫传统竖排"
                  className="h-8 px-1.5 rounded-lg bg-studio-panel hover:bg-studio-hover border border-studio-border text-[11px] font-medium text-studio-text disabled:opacity-40 transition whitespace-nowrap"
                >
                  整页竖排
                </button>
                <button
                  type="button"
                  data-testid="batch-bubbles-horizontal-btn"
                  disabled={!scene || !onBatchSetBubbleOrientation}
                  onClick={() => onBatchSetBubbleOrientation && onBatchSetBubbleOrientation('horizontal')}
                  title="将当前页全部对白/旁白切换为条漫横排"
                  className="h-8 px-1.5 rounded-lg bg-studio-panel hover:bg-studio-hover border border-studio-border text-[11px] font-medium text-studio-text disabled:opacity-40 transition whitespace-nowrap"
                >
                  整页横排
                </button>
                <button
                  type="button"
                  data-testid="smart-reletter-quick-btn"
                  disabled={!scene || isBusy}
                  onClick={() => void onReletter()}
                  title="一键避脸避主体智能重排当前页全部气泡"
                  className="h-8 px-1.5 rounded-lg studio-soft-indigo-btn text-[11px] font-semibold disabled:opacity-40 transition whitespace-nowrap"
                >
                  避脸重排
                </button>
              </div>
            </div>

            {/* Quick Add Bubbles Grid */}
            <div className="space-y-1.5">
              <div className="text-[11px] font-semibold text-studio-secondary">一键添加气泡 / 拟声词</div>
              <div className="grid grid-cols-3 gap-1.5">
                {(
                  [
                    { kind: 'speech', label: '对白', icon: <MessageCircle className="w-3.5 h-3.5" /> },
                    { kind: 'shout', label: '呐喊', icon: <Zap className="w-3.5 h-3.5" /> },
                    { kind: 'thought', label: '内心', icon: <Cloud className="w-3.5 h-3.5" /> },
                    { kind: 'whisper', label: '低语', icon: <MessageSquareDashed className="w-3.5 h-3.5" /> },
                    { kind: 'narration', label: '旁白', icon: <Square className="w-3.5 h-3.5" /> },
                    { kind: 'sfx', label: '拟声词', icon: <Type className="w-3.5 h-3.5" /> },
                  ] as { kind: BubbleKind; label: string; icon: React.ReactNode }[]
                ).map((btn) => (
                  <button
                    key={btn.kind}
                    type="button"
                    disabled={!scene}
                    onClick={() => onAddBubble(btn.kind)}
                    className="h-9 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs text-studio-text flex items-center justify-center gap-1.5 disabled:opacity-40 transition"
                  >
                    <span className="studio-accent-text">{btn.icon}</span>
                    <span>{btn.label}</span>
                  </button>
                ))}
              </div>
            </div>

            {/* Selected Bubble Editor */}
            <div className="rounded-xl bg-studio-surface/75 border border-studio-border p-3 space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="text-[11.5px] font-semibold text-studio-text">
                  {selectedBubble
                    ? `当前气泡 · ${BUBBLE_KINDS.find((k) => k.id === selectedBubble.kind)?.label || '对白气泡'}`
                    : '气泡文字属性'}
                </span>
                {selectedBubble && (
                  <button
                    type="button"
                    data-testid="delete-bubble-btn"
                    onClick={() => onDeleteBubble(selectedBubble.id)}
                    className="h-6 px-2 rounded studio-danger-btn text-[11px] font-medium flex items-center gap-1"
                  >
                    <Trash2 className="w-3 h-3" />
                    <span>删除</span>
                  </button>
                )}
              </div>

              {!selectedBubble ? (
                <div className="py-5 text-center text-xs text-studio-muted leading-relaxed">
                  点击画布上的气泡即可编辑文字、字号、竖排/横排和造型；双击气泡可直接原位编辑。
                </div>
              ) : (
                <>
                  <textarea
                    rows={3}
                    data-testid="bubble-text-input"
                    value={selectedBubble.text}
                    onChange={(e) => onUpdateBubble(selectedBubble.id, { text: e.target.value })}
                    className="studio-input w-full p-2 text-xs leading-relaxed resize-y"
                  />

                  <div className="grid grid-cols-2 gap-2">
                    <div>
                      <label className="text-[10.5px] text-studio-muted block mb-1">气泡样式</label>
                      <select
                        value={selectedBubble.kind}
                        onChange={(e) =>
                          onUpdateBubble(selectedBubble.id, { kind: e.target.value as BubbleKind })
                        }
                        className="studio-select w-full h-7 px-2 text-xs"
                      >
                        {BUBBLE_KINDS.map((k) => (
                          <option key={k.id} value={k.id}>
                            {k.label}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="text-[10.5px] text-studio-muted block mb-1">排布方向</label>
                      <div className="grid grid-cols-2 gap-1 bg-studio-panel p-0.5 rounded-md border border-studio-border h-7">
                        <button
                          type="button"
                          onClick={() => onUpdateBubble(selectedBubble.id, { orientation: 'vertical' })}
                          className={`rounded text-[11px] font-medium ${
                            selectedBubble.orientation === 'vertical'
                              ? 'bg-indigo-600 text-white'
                              : 'text-studio-secondary'
                          }`}
                        >
                          竖排
                        </button>
                        <button
                          type="button"
                          onClick={() => onUpdateBubble(selectedBubble.id, { orientation: 'horizontal' })}
                          className={`rounded text-[11px] font-medium ${
                            selectedBubble.orientation === 'horizontal'
                              ? 'bg-indigo-600 text-white'
                              : 'text-studio-secondary'
                          }`}
                        >
                          横排
                        </button>
                      </div>
                    </div>
                  </div>

                  {(selectedBubble.kind === 'speech' ||
                    selectedBubble.kind === 'whisper' ||
                    selectedBubble.kind === 'shout' ||
                    selectedBubble.kind === 'thought') && (
                    <div>
                      <label className="text-[10.5px] text-studio-muted block mb-1">
                        8 向气泡尖尾方向（与画布罗盘同步）
                      </label>
                      <div className="grid grid-cols-3 gap-1 bg-studio-panel p-1 rounded-lg border border-studio-border">
                        {(
                          [
                            { id: 'tl', label: '↖ 左上' },
                            { id: 't', label: '↑ 正上' },
                            { id: 'tr', label: '↗ 右上' },
                            { id: 'l', label: '← 正左' },
                            { id: 'none', label: '• 无尾' },
                            { id: 'r', label: '→ 正右' },
                            { id: 'bl', label: '↙ 左下' },
                            { id: 'b', label: '↓ 正下' },
                            { id: 'br', label: '↘ 右下' },
                          ] as const
                        ).map((opt) => {
                          const curDir = selectedBubble.tail_dir || 'none';
                          const active = curDir === opt.id || (opt.id === 'none' && !selectedBubble.tail_dir);
                          return (
                            <button
                              key={opt.id}
                              type="button"
                              data-testid={`bubble-tail-dir-${opt.id}`}
                              onClick={() =>
                                onUpdateBubble(selectedBubble.id, {
                                  tail_dir: opt.id === 'none' ? '' : opt.id,
                                  tail_style: opt.id === 'none' ? 'none' : 'auto',
                                })
                              }
                              className={`h-6.5 py-0.5 rounded text-[10.5px] font-medium transition ${
                                active
                                  ? 'bg-indigo-600 text-white shadow-sm'
                                  : 'bg-studio-surface/60 text-studio-secondary hover:text-studio-text hover:bg-studio-hover'
                              }`}
                            >
                              {opt.label}
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  <div>
                    <label className="text-[10.5px] text-studio-muted block mb-1">字体族</label>
                    {(() => {
                      const matchedCur = findMatchingStudioFont(selectedBubble.font_family, fonts);
                      const selectVal = matchedCur ? matchedCur.fallback_stack : selectedBubble.font_family;
                      const inList =
                        fonts.length > 0
                          ? fonts.some((f) => f.fallback_stack === selectVal)
                          : FALLBACK_FONT_OPTIONS.some((f) => f.value === selectVal);
                      return (
                        <select
                          data-testid="bubble-font-select"
                          value={selectVal}
                          onChange={(e) => {
                            const nextStack = e.target.value;
                            void ensureFontSpecLoaded(nextStack, fonts);
                            onUpdateBubble(selectedBubble.id, { font_family: nextStack });
                          }}
                          className="studio-select w-full h-7 px-2 text-xs"
                        >
                          {!inList && selectVal && <option value={selectVal}>{selectVal}</option>}
                          {fonts.length > 0 ? (
                            <>
                              {fontGroups.bundled.length > 0 && (
                                <optgroup label="内置可商用漫画字体">
                                  {fontGroups.bundled.map((f) => (
                                    <option key={f.id} value={f.fallback_stack}>
                                      {f.name}
                                    </option>
                                  ))}
                                </optgroup>
                              )}
                              {fontGroups.user.length > 0 && (
                                <optgroup label="用户自定义字体">
                                  {fontGroups.user.map((f) => (
                                    <option key={f.id} value={f.fallback_stack}>
                                      {f.name}
                                    </option>
                                  ))}
                                </optgroup>
                              )}
                              {fontGroups.system.length > 0 && (
                                <optgroup label="本机中文 / 日文字体">
                                  {fontGroups.system.map((f) => (
                                    <option key={f.id} value={f.fallback_stack}>
                                      {f.name}
                                    </option>
                                  ))}
                                </optgroup>
                              )}
                            </>
                          ) : (
                            FALLBACK_FONT_OPTIONS.map((f) => (
                              <option key={f.value} value={f.value}>
                                {f.label}
                              </option>
                            ))
                          )}
                        </select>
                      );
                    })()}
                  </div>

                  <div className="space-y-1">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-studio-muted">字号大小</span>
                      <span className="font-mono font-semibold studio-accent-text">
                        {selectedBubble.font_size}px
                      </span>
                    </div>
                    <input
                      type="range"
                      min={14}
                      max={120}
                      value={selectedBubble.font_size}
                      onChange={(e) =>
                        onUpdateBubble(selectedBubble.id, { font_size: parseInt(e.target.value, 10) })
                      }
                      className="studio-range w-full"
                    />
                  </div>

                  {/* Custom Studio Color Swatch Pickers + Invert */}
                  <div className="grid grid-cols-2 gap-2.5 pt-1">
                    <StudioColorSwatch
                      label="气泡底色"
                      value={selectedBubble.fill || '#ffffff'}
                      onChange={(hex) => onUpdateBubble(selectedBubble.id, { fill: hex })}
                    />
                    <StudioColorSwatch
                      label="描边颜色"
                      value={selectedBubble.stroke || '#111111'}
                      onChange={(hex) => onUpdateBubble(selectedBubble.id, { stroke: hex })}
                    />
                  </div>

                  <div className="flex items-center justify-between pt-1 border-t border-studio-border">
                    <span className="text-[11px] text-studio-secondary">黑底白字反色模式</span>
                    <button
                      type="button"
                      onClick={() => {
                        const nextInv = !selectedBubble.inverted;
                        onUpdateBubble(selectedBubble.id, {
                          inverted: nextInv,
                          fill: nextInv ? '#111111' : '#ffffff',
                          stroke: nextInv ? '#ffffff' : '#111111',
                        });
                      }}
                      className={`h-7 px-3 rounded-md text-[11px] font-medium transition ${
                        selectedBubble.inverted
                          ? 'bg-zinc-900 border border-indigo-500 text-white'
                          : 'bg-studio-panel border border-studio-border text-studio-secondary hover:text-studio-text'
                      }`}
                    >
                      {selectedBubble.inverted ? '已开启反色' : '标准白底'}
                    </button>
                  </div>
                </>
              )}
            </div>

            {/* Manga Visual Juice Studio: Expressive SFX Art, Procedural Panel FX & Emotion Stickers */}
            {onInsertStyledSfx &&
              onApplySfxStyle &&
              onSetPanelFx &&
              onAddSticker &&
              onDeleteSticker && (
                <VisualJuiceStudioCard
                  catalog={sfxCatalog}
                  activePanel={activePanel}
                  selectedBubble={selectedBubble}
                  stickers={scene?.stickers || []}
                  busy={isBusy || waveABusy}
                  onInsertStyledSfx={onInsertStyledSfx}
                  onApplySfxStyle={onApplySfxStyle}
                  onSetPanelFx={onSetPanelFx}
                  onAddSticker={onAddSticker}
                  onDeleteSticker={onDeleteSticker}
                />
              )}

            {/* One-Sentence Localized Retouch */}
            <div className="rounded-xl bg-studio-surface/75 border border-studio-border p-3 space-y-2">
              <div className="flex items-center gap-1.5 text-[11.5px] font-semibold text-studio-text">
                <Wand2 className="w-3.5 h-3.5 studio-accent-text" />
                <span>一句话微调当前分格画面</span>
              </div>
              <input
                type="text"
                value={quickEditText}
                onChange={(e) => setQuickEditText(e.target.value)}
                placeholder="例：给主角加上微弱的雨滴反光、加深眼神阴影…"
                className="studio-input w-full h-8 px-2.5 text-xs"
              />
              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  disabled={!activePanel || !draft || !quickEditText.trim() || isBusy}
                  onClick={() => {
                    if (activePanel && draft && quickEditText.trim()) {
                      void onRegeneratePanel(
                        activePanel.id,
                        buildPayloadWithStyle(draft),
                        'i2i',
                        quickEditText.trim(),
                      );
                    }
                  }}
                  className="h-8 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium flex items-center justify-center gap-1.5 disabled:opacity-40 transition"
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  <span>执行图生图微调</span>
                </button>
                <button
                  type="button"
                  disabled={!activePanel}
                  onClick={() => activePanel && onOpenInpaint(activePanel.id)}
                  className="h-8 rounded-lg studio-danger-btn text-xs font-medium flex items-center justify-center gap-1.5 disabled:opacity-40"
                >
                  <Paintbrush className="w-3.5 h-3.5" />
                  <span>涂抹局部重绘</span>
                </button>
              </div>
            </div>

            {/* Page & Export Actions */}
            <div className="space-y-1.5 pt-1">
              <div className="text-[11px] font-semibold text-studio-secondary">整页排版与出版导出</div>
              <button
                type="button"
                disabled={!project || isBusy}
                onClick={() => void onReletter()}
                className="w-full h-8 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs font-medium text-studio-text flex items-center justify-center gap-1.5 disabled:opacity-40 transition"
              >
                <RefreshCw className="w-3.5 h-3.5 studio-accent-text" />
                <span>智能离线避脸重排嵌字</span>
              </button>
              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  disabled={!scene || isBusy}
                  onClick={() => void onSavePagePng()}
                  className="h-8 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs font-medium text-studio-text flex items-center justify-center gap-1.5 disabled:opacity-40 transition"
                >
                  <Save className="w-3.5 h-3.5 studio-emerald-text" />
                  <span>保存页面 PNG</span>
                </button>
                <button
                  type="button"
                  disabled={!project || isBusy}
                  onClick={() => (onOpenExportModal ? onOpenExportModal() : void onComposePdf())}
                  className="h-8 rounded-lg studio-soft-indigo-btn text-xs font-medium flex items-center justify-center gap-1.5 disabled:opacity-40"
                >
                  <BookOpen className="w-3.5 h-3.5" />
                  <span>多格式发布导出</span>
                </button>
              </div>
            </div>
          </>
        )}

        {/* ================= TAB 3: PAGES & BIBLE ================= */}
        {activeTab === 'pages' && (
          <>
            {!project ? (
              <div className="py-16 text-center text-xs text-studio-muted">尚未加载工程</div>
            ) : (
              <div className="space-y-4">
                {/* Synchronized On-Canvas Layout Director & Page Mood Controls */}
                {scene && onApplyLayoutTemplate && onToggleSwapMode && onUpdatePageStyle && (
                  <div className="rounded-xl bg-studio-surface/75 border border-studio-border p-3">
                    <LayoutDirectorControls
                      scene={scene}
                      selectedPanelId={activePanel?.id || null}
                      templates={pageTemplates}
                      busy={isBusy || waveABusy}
                      swapSourcePanelId={swapSourcePanelId}
                      compact
                      onApplyTemplate={onApplyLayoutTemplate}
                      onToggleSwapMode={onToggleSwapMode}
                      onUpdatePageStyle={onUpdatePageStyle}
                    />
                  </div>
                )}

                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-studio-text">
                    全部页面 ({project.pages.length})
                  </span>
                  <div className="flex items-center gap-2">
                    {onOpenExportModal && (
                      <button
                        type="button"
                        onClick={onOpenExportModal}
                        className="text-[11px] studio-emerald-text hover:underline flex items-center gap-1 font-medium"
                      >
                        <Download className="w-3 h-3" />
                        <span>PDF / 条漫 / CBZ</span>
                      </button>
                    )}
                    {!onOpenExportModal && project.pdf_url && (
                      <a
                        href={project.pdf_url}
                        target="_blank"
                        rel="noreferrer"
                        className="text-[11px] studio-accent-text hover:underline flex items-center gap-1 font-medium"
                      >
                        <Download className="w-3 h-3" />
                        <span>下载 PDF</span>
                      </a>
                    )}
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2">
                  {project.pages.map((pg) => {
                    const active = pg.page === currentPage;
                    return (
                      <button
                        key={pg.page}
                        type="button"
                        onClick={() => onSelectPage(pg.page)}
                        className={`rounded-lg p-1.5 border text-left transition ${
                          active
                            ? 'studio-badge-indigo'
                            : 'bg-studio-surface border-studio-border hover:border-studio-borderStrong'
                        }`}
                      >
                        <div className="aspect-[210/297] rounded bg-white overflow-hidden border border-black/15 mb-1.5 flex items-center justify-center">
                          {pg.preview_url ? (
                            <img
                              src={pg.preview_url}
                              alt={`P${pg.page}`}
                              loading="lazy"
                              className="w-full h-full object-contain"
                            />
                          ) : (
                            <ImageIcon className="w-5 h-5 text-slate-400" />
                          )}
                        </div>
                        <div className="flex items-center justify-between text-[11px] px-0.5">
                          <span className="font-semibold text-studio-text">P{pg.page}</span>
                          <span className="font-mono text-[10px] text-studio-muted">
                            {pg.completed_panels}/{pg.total_panels}
                          </span>
                        </div>
                      </button>
                    );
                  })}
                </div>

                {/* Characters */}
                <div>
                  <div className="flex items-center gap-1.5 text-[11px] font-semibold text-studio-secondary mb-2">
                    <Users className="w-3.5 h-3.5" />
                    <span>角色视觉圣经 ({project.characters.length})</span>
                  </div>
                  <div className="space-y-1.5">
                    {project.characters.map((ch) => (
                      <div
                        key={ch.id}
                        className="rounded-lg bg-studio-surface border border-studio-border p-2 flex items-center gap-2.5"
                      >
                        <div className="w-11 h-11 rounded bg-studio-app border border-studio-border overflow-hidden shrink-0 flex items-center justify-center">
                          {ch.ref_url ? (
                            <img src={ch.ref_url} alt={ch.name} className="w-full h-full object-cover" />
                          ) : (
                            <ImageIcon className="w-4 h-4 text-studio-muted" />
                          )}
                        </div>
                        <div className="min-w-0 flex-1">
                          <div className="text-xs font-semibold text-studio-text truncate">{ch.name}</div>
                          <div className="text-[10.5px] text-studio-muted truncate">{ch.role_summary}</div>
                          {ch.lora_name && (
                            <div className="text-[10px] font-mono studio-accent-text truncate mt-0.5">
                              {ch.lora_name} ({ch.lora_strength})
                            </div>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Locations */}
                {project.locations.length > 0 && (
                  <div>
                    <div className="flex items-center gap-1.5 text-[11px] font-semibold text-studio-secondary mb-2">
                      <MapPin className="w-3.5 h-3.5" />
                      <span>场景设定 ({project.locations.length})</span>
                    </div>
                    <div className="space-y-1.5">
                      {project.locations.map((loc) => (
                        <div
                          key={loc.id}
                          className="rounded-lg bg-studio-surface border border-studio-border p-2"
                        >
                          {loc.ref_url ? (
                            <img
                              src={loc.ref_url}
                              alt={loc.name}
                              className="w-full h-24 object-cover rounded mb-1.5"
                            />
                          ) : (
                            <div className="w-full h-20 rounded bg-studio-app border border-studio-border mb-1.5 flex items-center justify-center">
                              <ImageIcon className="w-4 h-4 text-studio-muted" />
                            </div>
                          )}
                          <div className="text-xs font-medium text-studio-text">{loc.name}</div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </>
        )}
      </div>

      {/* Sticky Footer Action Bar for Tab 1 (Easy Mode: 2 ultra-clear CTAs; Pro Mode: all 4 precision CTAs) */}
      {activeTab === 'params' && activePanel && draft && (
        <div className="p-2.5 border-t border-studio-border bg-studio-panel space-y-1.5 shrink-0">
          {isEasy ? (
            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                data-testid="regen-t2i-btn"
                disabled={isBusy}
                onClick={() => void onRegeneratePanel(activePanel.id, buildPayloadWithStyle(draft), 't2i')}
                className="h-9 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold flex items-center justify-center gap-1.5 shadow-sm disabled:opacity-45 transition"
              >
                {busyAction === 'regen' ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Sparkles className="w-3.5 h-3.5" />
                )}
                <span>重新生成这格</span>
              </button>
              <button
                type="button"
                data-testid="open-inpaint-btn"
                disabled={isBusy}
                onClick={() => onOpenInpaint(activePanel.id)}
                className="h-9 rounded-lg studio-danger-btn text-xs font-semibold flex items-center justify-center gap-1.5 disabled:opacity-45"
              >
                <Paintbrush className="w-3.5 h-3.5" />
                <span>涂抹局部精修</span>
              </button>
            </div>
          ) : (
            <>
              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  data-testid="save-params-btn"
                  disabled={isBusy}
                  onClick={() => void onSaveParams(activePanel.id, buildPayloadWithStyle(draft))}
                  className="h-8 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs font-medium text-studio-text flex items-center justify-center gap-1.5 disabled:opacity-45 transition"
                >
                  <Save className="w-3.5 h-3.5 studio-emerald-text" />
                  <span>保存参数</span>
                </button>
                <button
                  type="button"
                  data-testid="regen-t2i-btn"
                  disabled={isBusy}
                  onClick={() => void onRegeneratePanel(activePanel.id, buildPayloadWithStyle(draft), 't2i')}
                  className="h-8 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium flex items-center justify-center gap-1.5 shadow-sm disabled:opacity-45 transition"
                >
                  {busyAction === 'regen' ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <Sparkles className="w-3.5 h-3.5" />
                  )}
                  <span>修改并重新生成</span>
                </button>
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  data-testid="regen-i2i-btn"
                  disabled={isBusy}
                  onClick={() => void onRegeneratePanel(activePanel.id, buildPayloadWithStyle(draft), 'i2i')}
                  className="h-8 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs font-medium text-studio-secondary hover:text-studio-text flex items-center justify-center gap-1.5 disabled:opacity-45 transition"
                >
                  <RefreshCw className="w-3.5 h-3.5 studio-accent-text" />
                  <span>图生图微调</span>
                </button>
                <button
                  type="button"
                  data-testid="open-inpaint-btn"
                  disabled={isBusy}
                  onClick={() => onOpenInpaint(activePanel.id)}
                  className="h-8 rounded-lg studio-danger-btn text-xs font-medium flex items-center justify-center gap-1.5 disabled:opacity-45"
                >
                  <Paintbrush className="w-3.5 h-3.5" />
                  <span>涂抹局部重绘</span>
                </button>
              </div>
            </>
          )}
        </div>
      )}
    </aside>
  );
};
