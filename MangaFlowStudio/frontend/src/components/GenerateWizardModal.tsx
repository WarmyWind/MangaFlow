import React, { useEffect, useRef, useState } from 'react';
import {
  BookOpen,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Cpu,
  FileText,
  FolderOpen,
  Globe,
  Image as ImageIcon,
  Loader2,
  Palette,
  Plus,
  ShieldCheck,
  Sliders,
  Sparkles,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import {
  hasDesktopBridge,
  pickComicFilesNative,
  pickNovelFileNative,
  pickStyleImagesNative,
  studioApi,
} from '../api/client';
import { BUILTIN_PRO_STYLE_PRESETS, ProStylePresetsGrid } from './ProStylePresetsGrid';
import { LiquidTabs } from './LiquidTabs';
import { StarterStoriesStrip } from './StarterStoriesStrip';
import { ANIMA_DEFAULTS, MOSS_IMAGE_DEFAULTS } from '../utils/formatters';
import type {
  BackendCapabilities,
  ComicInspection,
  ComfyArchitecture,
  LoraBinding,
  NovelInspection,
  PacingMode,
  ProStylePreset,
  ProviderId,
  StarterStoryItem,
  StudioMode,
  StylePreset,
  WorkspaceSource,
} from '../types/studio';

interface GenerateWizardModalProps {
  open: boolean;
  initialMode?: 'novel2manga' | 'manga2manga';
  studioMode?: StudioMode;
  backends: BackendCapabilities | null;
  styles: StylePreset[];
  proPresets?: ProStylePreset[];
  starterStories?: StarterStoryItem[];
  initialStarterStory?: StarterStoryItem | null;
  workspaceSources: { novels: WorkspaceSource[]; comics: WorkspaceSource[] };
  onClose: () => void;
  onJobStarted: (jobId: string) => void;
}

const COMMERCIAL_REDRAW_MODES: {
  id: string;
  title: string;
  badge: string;
  desc: string;
  fidelityDefault: number;
}[] = [
  {
    id: 'webcomic_to_anime_color',
    title: '草稿转全彩精绘',
    badge: '村田精绘',
    desc: '如一拳超人原作→村田精绘级全彩画质，自动净化水印与旧字',
    fidelityDefault: 35,
  },
  {
    id: 'bw_to_full_color',
    title: '黑白漫全彩上色',
    badge: '商业彩漫',
    desc: '保留原版构图与分镜张力，日漫赛璐珞/水彩上色',
    fidelityDefault: 75,
  },
  {
    id: 'bw_remaster_hd',
    title: '经典黑白超清重制',
    badge: '出版重制',
    desc: '强化墨线锐度、网点层次与人物五官精修',
    fidelityDefault: 80,
  },
  {
    id: 'style_transfer_2d',
    title: '跨画风 / 3D 转 2D',
    badge: '画风重构',
    desc: '统一全本二次元手绘画风与角色造型',
    fidelityDefault: 55,
  },
];

const DEFAULT_ARCHITECTURES: { id: ComfyArchitecture; label: string }[] = [
  { id: 'anima', label: 'Anima DiT (主力日漫默认)' },
  { id: 'moss_image', label: 'MOSS-Image (长文本/多主体/整页)' },
  { id: 'sdxl', label: 'SDXL / Illustrious / Pony' },
  { id: 'flux', label: 'Flux.1 / Flux.2' },
  { id: 'custom', label: '自定义工作流 (Custom)' },
];

const STYLE_TITLE_OVERRIDES: Record<string, string> = {
  noir_graphic_novel: '硬汉黑白红 · 暗黑侦探漫',
  seinen_gritty_realistic: '硬派写实青年漫',
  franco_belgian_ligne_claire: '欧漫清晰线彩绘',
  color_to_screentone: '彩绘转超级网点黑白',
};

function styleVisualMeta(style: StylePreset): {
  label: string;
  badgeClass: string;
  swatches: string[];
} {
  switch (style.color_mode) {
    case 'monochrome':
      return {
        label: '黑白网点',
        badgeClass: 'studio-badge-neutral',
        swatches: ['#0f172a', '#64748b', '#cbd5e1', '#ffffff'],
      };
    case 'color_to_screentone':
      return {
        label: '彩转网点',
        badgeClass: 'studio-badge-neutral',
        swatches: ['#1e293b', '#475569', '#94a3b8', '#f8fafc'],
      };
    case 'full_color':
      return {
        label: '全彩精绘',
        badgeClass: 'studio-badge-indigo',
        swatches: ['#4f46e5', '#06b6d4', '#f59e0b', '#ec4899'],
      };
    case 'watercolor':
      return {
        label: '水彩淡彩',
        badgeClass: 'studio-badge-pink',
        swatches: ['#f472b6', '#93c5fd', '#fde68a', '#fef2f2'],
      };
    case 'duotone':
      return {
        label: '双色专印',
        badgeClass: 'studio-badge-rose',
        swatches: ['#09090b', '#dc2626', '#71717a', '#fafafa'],
      };
    case 'ink_wash':
      return {
        label: '古风水墨',
        badgeClass: 'studio-badge-cyan',
        swatches: ['#1c1917', '#57534e', '#0d9488', '#e7e5e4'],
      };
    default:
      return {
        label: style.color_mode || '自定义',
        badgeClass: 'studio-badge-neutral',
        swatches: ['#4f46e5', '#64748b', '#cbd5e1'],
      };
  }
}

export const GenerateWizardModal: React.FC<GenerateWizardModalProps> = ({
  open,
  initialMode = 'novel2manga',
  studioMode = 'easy',
  backends,
  styles,
  proPresets = [],
  starterStories = [],
  initialStarterStory = null,
  workspaceSources,
  onClose,
  onJobStarted,
}) => {
  const isEasy = studioMode === 'easy';
  const [mode, setMode] = useState<'novel2manga' | 'manga2manga'>(initialMode);

  useEffect(() => {
    if (open) setMode(initialMode);
  }, [initialMode, open]);
  const [title, setTitle] = useState('');
  const [selectedStoryId, setSelectedStoryId] = useState<string>('');
  const [selectedProPresetId, setSelectedProPresetId] = useState<string>('healing_watercolor_moss');
  const [autoVisualQa, setAutoVisualQa] = useState<boolean>(true);
  const [easyAdvancedOpen, setEasyAdvancedOpen] = useState<boolean>(false);

  // Novel state
  const [novelInfo, setNovelInfo] = useState<NovelInspection | null>(null);
  const [chapter, setChapter] = useState<string>('');
  const [storyText, setStoryText] = useState('');
  const [pages, setPages] = useState(3);
  const [pacingMode, setPacingMode] = useState<PacingMode>('auto');
  const [includeCover, setIncludeCover] = useState(false);
  const [coverFullColor, setCoverFullColor] = useState(false);

  // Comic state
  const [comicInfo, setComicInfo] = useState<ComicInspection | null>(null);
  const [redrawMode, setRedrawMode] = useState('webcomic_to_anime_color');
  const [redrawFidelity, setRedrawFidelity] = useState<number>(35);
  const [comicPageStart, setComicPageStart] = useState<number>(1);
  const [comicPageEnd, setComicPageEnd] = useState<number>(10);
  const [thumbWindowStart, setThumbWindowStart] = useState<number>(1);
  const [rangePickTarget, setRangePickTarget] = useState<'start' | 'end'>('end');
  const [layoutMode, setLayoutMode] = useState('preserve');
  const [styleRefPaths, setStyleRefPaths] = useState<string[]>([]);

  // Style & overrides
  const [styleId, setStyleId] = useState('monochrome_seinen');
  const [enablePopOut, setEnablePopOut] = useState<boolean>(true);
  const [bgFocusStrength, setBgFocusStrength] = useState<number>(0.65);

  // Backend state
  const [provider, setProvider] = useState<ProviderId>('comfyui');
  const [architecture, setArchitecture] = useState<ComfyArchitecture>('anima');
  const [model, setModel] = useState('oneObsessionBranch_matureAnimaV1.safetensors');
  const [loras, setLoras] = useState<LoraBinding[]>([]);
  const [loraToAdd, setLoraToAdd] = useState('');
  const [steps, setSteps] = useState(28);
  const [cfg, setCfg] = useState(4.5);
  const [samplerName, setSamplerName] = useState('er_sde');
  const [scheduler, setScheduler] = useState('simple');
  const [denoise, setDenoise] = useState(0.65);
  const [apiType, setApiType] = useState<'nano_banana' | 'openai_compat'>('nano_banana');
  const [apiProtocol, setApiProtocol] = useState('interactions');
  const [apiBaseUrl, setApiBaseUrl] = useState('');
  const [apiKey, setApiKey] = useState('');
  const [plannerMode, setPlannerMode] = useState<'auto' | 'offline' | 'llm'>('auto');

  const [dragOver, setDragOver] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');

  const novelFileRef = useRef<HTMLInputElement>(null);
  const comicFileRef = useRef<HTMLInputElement>(null);
  const styleRefInputRef = useRef<HTMLInputElement>(null);

  const applyStarterStory = (st: StarterStoryItem) => {
    setMode('novel2manga');
    setSelectedStoryId(st.id);
    setTitle(st.title);
    setStoryText(st.story);
    setNovelInfo(null);
    setChapter('');
    if (st.recommended_pages) setPages(st.recommended_pages);
    const catalog = proPresets.length > 0 ? proPresets : BUILTIN_PRO_STYLE_PRESETS;
    const matchedPreset = catalog.find((p) => p.id === st.pro_preset_id);
    if (matchedPreset) {
      setSelectedProPresetId(matchedPreset.id);
      setStyleId(matchedPreset.style_preset);
      if (matchedPreset.generation_defaults?.architecture) {
        setArchitecture(matchedPreset.generation_defaults.architecture as ComfyArchitecture);
      }
      if (matchedPreset.generation_defaults?.model) {
        setModel(matchedPreset.generation_defaults.model);
      }
      if (typeof matchedPreset.style_overrides?.enable_pop_out === 'boolean') {
        setEnablePopOut(matchedPreset.style_overrides.enable_pop_out);
      }
    }
  };

  useEffect(() => {
    if (open && initialStarterStory) {
      applyStarterStory(initialStarterStory);
    }
  }, [open, initialStarterStory]);

  if (!open) return null;

  const comfy = backends?.comfyui;
  const architectures = comfy?.architectures?.length ? comfy.architectures : DEFAULT_ARCHITECTURES;
  const availableModels = comfy ? [...(comfy.unets || []), ...(comfy.checkpoints || [])] : [];
  const availableLoras = comfy?.loras || [];

  const handleSwitchProvider = (next: ProviderId) => {
    setProvider(next);
    if (next === 'comfyui') {
      const isLocal = availableModels.includes(model) || /\.(safetensors|ckpt|gguf|pt)$/i.test(model);
      if (!isLocal) {
        setModel(
          architecture === 'moss_image'
            ? MOSS_IMAGE_DEFAULTS.model
            : availableModels[0] || ANIMA_DEFAULTS.model,
        );
      }
    } else {
      setModel(apiType === 'openai_compat' ? 'gpt-image-1' : 'gemini-3.1-flash-image');
    }
  };

  const handlePickNovel = async () => {
    setErrorMsg('');
    if (hasDesktopBridge()) {
      try {
        const res = await pickNovelFileNative();
        if (res) {
          setNovelInfo(res);
          if (!title.trim()) setTitle(res.name.replace(/\.(txt|md)$/i, ''));
          setChapter(res.chapters.length > 0 ? String(res.chapters[0].index) : '');
        }
        return;
      } catch {
        // fallback
      }
    }
    novelFileRef.current?.click();
  };

  const handleNovelUpload = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setUploading(true);
    setErrorMsg('');
    try {
      const res = await studioApi.uploadFiles(files, 'novel');
      const insp = res.inspection as NovelInspection;
      setNovelInfo(insp);
      if (!title.trim()) setTitle(insp.name.replace(/\.(txt|md)$/i, ''));
      setChapter(insp.chapters.length > 0 ? String(insp.chapters[0].index) : '');
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setUploading(false);
    }
  };

  const handleInspectWorkspaceNovel = async (src: WorkspaceSource) => {
    setUploading(true);
    setErrorMsg('');
    try {
      const insp = (await studioApi.inspectSource(src.path, 'novel')) as NovelInspection;
      setNovelInfo(insp);
      setTitle(src.name.replace(/\.(txt|md)$/i, ''));
      setChapter(insp.chapters.length > 0 ? String(insp.chapters[0].index) : '');
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setUploading(false);
    }
  };

  const handlePickComic = async () => {
    setErrorMsg('');
    if (hasDesktopBridge()) {
      try {
        const res = await pickComicFilesNative();
        if (res) {
          setComicInfo(res);
          const sDef = res.suggested_range?.page_start ?? 1;
          const eDef = res.suggested_range?.page_end ?? Math.min(Math.max(1, res.page_count || 1), 16);
          setComicPageStart(sDef);
          setComicPageEnd(eDef);
          setThumbWindowStart(sDef);
          setPages(Math.max(1, eDef - sDef + 1));
          if (!title.trim()) setTitle(`${res.name.replace(/\.[^.]+$/, '')}_重绘`);
        }
        return;
      } catch {
        // fallback
      }
    }
    comicFileRef.current?.click();
  };

  const handleComicUpload = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setUploading(true);
    setErrorMsg('');
    try {
      const res = await studioApi.uploadFiles(files, 'comic');
      const insp = res.inspection as ComicInspection;
      setComicInfo(insp);
      const sDef = insp.suggested_range?.page_start ?? 1;
      const eDef = insp.suggested_range?.page_end ?? Math.min(Math.max(1, insp.page_count || 1), 16);
      setComicPageStart(sDef);
      setComicPageEnd(eDef);
      setThumbWindowStart(sDef);
      setPages(Math.max(1, eDef - sDef + 1));
      if (!title.trim()) setTitle(`${insp.name.replace(/\.[^.]+$/, '')}_重绘`);
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setUploading(false);
    }
  };

  const handleInspectWorkspaceComic = async (src: WorkspaceSource) => {
    setUploading(true);
    setErrorMsg('');
    try {
      const insp = (await studioApi.inspectSource(src.path, 'comic')) as ComicInspection;
      setComicInfo(insp);
      const sDef = insp.suggested_range?.page_start ?? 1;
      const eDef = insp.suggested_range?.page_end ?? Math.min(Math.max(1, insp.page_count || 1), 16);
      setComicPageStart(sDef);
      setComicPageEnd(eDef);
      setThumbWindowStart(sDef);
      setPages(Math.max(1, eDef - sDef + 1));
      setTitle(`${src.name.replace(/\.[^.]+$/, '').replace(/\s*\(.+\)$/, '')}_重绘`);
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setUploading(false);
    }
  };

  const handlePickStyleRefs = async () => {
    if (hasDesktopBridge()) {
      try {
        const paths = await pickStyleImagesNative();
        if (paths.length) setStyleRefPaths(paths.slice(0, 3));
        return;
      } catch {
        // fallback
      }
    }
    styleRefInputRef.current?.click();
  };

  const handleStyleRefsUpload = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setUploading(true);
    try {
      const res = await studioApi.uploadFiles(files, 'reference');
      setStyleRefPaths(res.files.map((f) => f.path).slice(0, 3));
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setUploading(false);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    const files = e.dataTransfer?.files;
    if (!files || files.length === 0) return;
    if (mode === 'novel2manga') void handleNovelUpload(files);
    else void handleComicUpload(files);
  };

  const handleSubmit = async () => {
    setErrorMsg('');
    if (mode === 'novel2manga' && !novelInfo?.path && !storyText.trim()) {
      setErrorMsg('请先拖入或选择参考小说文件，或在文本框中输入故事内容。');
      return;
    }
    if (mode === 'manga2manga' && (!comicInfo || comicInfo.paths.length === 0)) {
      setErrorMsg('请先拖入或选择参考漫画文件（PDF / MOBI / CBZ / EPUB / 图片）。');
      return;
    }

    setSubmitting(true);
    try {
      const payload: Record<string, unknown> = {
        mode,
        title: title.trim() || (mode === 'novel2manga' ? '小说漫改新作' : '漫画重绘新作'),
        pages,
        style: styleId,
        enable_pop_out: enablePopOut,
        bg_focus_strength: bgFocusStrength,
        style_overrides: {
          enable_pop_out: enablePopOut,
          bg_focus_strength: bgFocusStrength,
        },
        provider,
        architecture: provider === 'comfyui' ? architecture : provider,
        model:
          provider === 'external_api' && /\.(safetensors|ckpt)$/i.test(model)
            ? apiType === 'nano_banana'
              ? 'gemini-3.1-flash-image'
              : 'gpt-image-1'
            : model,
        loras: provider === 'comfyui' ? loras : [],
        steps,
        cfg,
        sampler_name: samplerName,
        scheduler,
        denoise,
        planner_mode: plannerMode,
        auto_visual_qa: autoVisualQa,
      };

      if (mode === 'novel2manga') {
        if (novelInfo?.path) payload.source_path = novelInfo.path;
        if (chapter) payload.chapter = parseInt(chapter, 10);
        if (storyText.trim()) payload.story = storyText.trim();
        payload.pacing_mode = pacingMode;
        payload.cover = includeCover;
        payload.cover_full_color = coverFullColor;
      } else {
        const totalSrcPages = Math.max(1, comicInfo?.page_count || 1);
        const safeStart = Math.max(1, Math.min(totalSrcPages, comicPageStart || 1));
        const safeEnd = Math.max(safeStart, Math.min(totalSrcPages, comicPageEnd || safeStart));
        payload.inputs = comicInfo?.paths || [];
        payload.redraw_mode = redrawMode;
        payload.redraw_layout_mode = layoutMode;
        payload.fidelity = Math.round(redrawFidelity) / 100;
        payload.redraw_fidelity = Math.round(redrawFidelity) / 100;
        payload.page_start = safeStart;
        payload.page_end = safeEnd;
        payload.page_range = `${safeStart}-${safeEnd}`;
        payload.pages = safeEnd - safeStart + 1;
        if (styleRefPaths.length > 0) payload.style_reference_paths = styleRefPaths;
      }

      if (provider === 'external_api') {
        payload.api_type = apiType;
        payload.protocol = apiProtocol;
        if (apiBaseUrl.trim()) payload.base_url = apiBaseUrl.trim();
        if (apiKey.trim()) payload.api_key = apiKey.trim();
      }

      const job = await studioApi.startJob(payload);
      onJobStarted(job.id);
      onClose();
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      data-testid="generate-wizard-modal"
      className="fixed inset-0 z-50 flex items-center justify-center p-3 lg:p-5 spatial-modal-backdrop"
    >
      <div className="w-full max-w-6xl max-h-[90vh] rounded-2xl border border-studio-borderStrong flex flex-col overflow-hidden spatial-modal-sheet">
        {/* Header */}
        <div className="h-14 px-5 border-b border-studio-border flex items-center justify-between gap-4 shrink-0">
          <div className="flex items-center gap-2.5 shrink-0">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-indigo-500 to-violet-600 flex items-center justify-center shadow-sm">
              <Sparkles className="w-4 h-4 text-white" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-studio-text">一键生成商业漫画向导</h2>
              <p className="text-[11px] text-studio-muted">
                参考小说漫改 · 参考漫画重绘/上色/风格化 · 全后端无缝驱动
              </p>
            </div>
          </div>

          {/* Mode Segmented Liquid Switcher right in header for instant above-the-fold density */}
          <LiquidTabs<'novel2manga' | 'manga2manga'>
            value={mode}
            onChange={(m) => {
              setMode(m);
              setErrorMsg('');
              if (m === 'manga2manga') {
                if (styleId === 'monochrome_seinen' && redrawMode !== 'bw_remaster_hd') {
                  setStyleId('full_color_anime');
                }
                if (comicInfo) {
                  const span = Math.max(1, Math.min(20, comicPageEnd - comicPageStart + 1));
                  setPages(span);
                }
              } else {
                const catalog = proPresets.length > 0 ? proPresets : BUILTIN_PRO_STYLE_PRESETS;
                const matched = catalog.find((p) => p.id === selectedProPresetId);
                if (matched) setStyleId(matched.style_preset);
              }
            }}
            className="rounded-xl p-1"
            buttonClassName="h-8 px-3.5 rounded-lg text-xs font-semibold gap-1.5"
            options={[
              {
                id: 'novel2manga',
                testId: 'wizard-mode-novel',
                icon: <FileText className="w-3.5 h-3.5" />,
                label: '参考小说 → 漫改',
                pillClassName: 'bg-indigo-600 shadow-sm shadow-indigo-500/30',
              },
              {
                id: 'manga2manga',
                testId: 'wizard-mode-comic',
                icon: <BookOpen className="w-3.5 h-3.5" />,
                label: '参考漫画 → 重绘/上色',
                pillClassName: 'bg-amber-600 shadow-sm shadow-amber-500/30',
              },
            ]}
          />

          <button
            type="button"
            onClick={onClose}
            className="w-8 h-8 rounded-lg hover:bg-studio-surface flex items-center justify-center text-studio-muted hover:text-studio-text transition shrink-0"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* 2-Column Commercial Studio Body */}
        <div className="flex-1 min-h-0 overflow-y-auto studio-scroll p-5">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            {/* LEFT COLUMN (5/12): Starter Stories + Source Dropzone + Settings */}
            <div className="lg:col-span-5 space-y-4">
              {mode === 'novel2manga' && (
                <StarterStoriesStrip
                  stories={starterStories}
                  selectedStoryId={selectedStoryId}
                  onSelectStory={applyStarterStory}
                />
              )}

              {/* Title & Pages */}
              <div className="grid grid-cols-3 gap-2.5">
                <div className="col-span-2">
                  <label className="text-[11px] font-semibold text-studio-secondary block mb-1">作品标题</label>
                  <input
                    type="text"
                    data-testid="wizard-title-input"
                    value={title}
                    onChange={(e) => setTitle(e.target.value)}
                    placeholder={mode === 'novel2manga' ? '输入标题（导入小说自动填充）' : '输入重绘后的漫画标题'}
                    className="studio-input w-full h-9 px-3 text-xs"
                  />
                </div>
                <div>
                  <label className="text-[11px] font-semibold text-studio-secondary block mb-1">页数 (1–20)</label>
                  <input
                    type="number"
                    min={1}
                    max={20}
                    value={pages}
                    onChange={(e) => setPages(Math.max(1, Math.min(20, parseInt(e.target.value, 10) || 2)))}
                    className="studio-input w-full h-9 px-3 text-xs font-mono"
                  />
                </div>
              </div>

              {/* Tactile Drag-and-Drop Dropzone */}
              <input
                ref={novelFileRef}
                type="file"
                accept=".txt,.md"
                className="hidden"
                onChange={(e) => void handleNovelUpload(e.target.files)}
              />
              <input
                ref={comicFileRef}
                type="file"
                multiple
                accept=".pdf,.mobi,.cbz,.epub,.zip,.png,.jpg,.jpeg,.webp"
                className="hidden"
                onChange={(e) => void handleComicUpload(e.target.files)}
              />
              <input
                ref={styleRefInputRef}
                type="file"
                multiple
                accept=".png,.jpg,.jpeg,.webp"
                className="hidden"
                onChange={(e) => void handleStyleRefsUpload(e.target.files)}
              />

              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragOver(true);
                }}
                onDragLeave={() => setDragOver(false)}
                onDrop={handleDrop}
                onClick={() => void (mode === 'novel2manga' ? handlePickNovel() : handlePickComic())}
                className={`rounded-xl border-2 border-dashed p-5 text-center cursor-pointer transition ${
                  dragOver
                    ? 'border-indigo-500 bg-indigo-500/10'
                    : 'border-studio-borderStrong bg-studio-surface/65 hover:border-indigo-500/60 hover:bg-studio-surface'
                }`}
              >
                <div className="w-10 h-10 mx-auto rounded-xl studio-badge-indigo flex items-center justify-center mb-2.5">
                  {uploading ? (
                    <Loader2 className="w-5 h-5 animate-spin" />
                  ) : (
                    <Upload className="w-5 h-5" />
                  )}
                </div>
                <div className="text-xs font-semibold text-studio-text">
                  {uploading
                    ? mode === 'novel2manga'
                      ? '正在读取小说编码与智能分章…'
                      : '正在解析漫画源文件并生成章节切片预览…'
                    : mode === 'novel2manga'
                      ? '拖入参考小说文件，或点击选择本地文件'
                      : '拖入参考漫画文件/图集，或点击选择'}
                </div>
                <div className="mt-2 flex items-center justify-center flex-wrap gap-1.5">
                  {(mode === 'novel2manga'
                    ? ['.txt', '.md']
                    : ['.pdf', '.mobi', '.cbz', '.epub', 'PNG/JPG']
                  ).map((ext) => (
                    <span key={ext} className="px-1.5 py-0.5 rounded text-[10px] font-mono studio-badge-neutral">
                      {ext}
                    </span>
                  ))}
                </div>
              </div>

              {/* Workspace Quick-Pick Pills */}
              {(mode === 'novel2manga' ? workspaceSources.novels : workspaceSources.comics).length > 0 && (
                <div className="space-y-1.5">
                  <div className="text-[11px] font-medium text-studio-muted">工作区素材快速导入：</div>
                  <div className="flex flex-wrap gap-1.5">
                    {(mode === 'novel2manga' ? workspaceSources.novels : workspaceSources.comics).map((src) => {
                      const active =
                        mode === 'novel2manga' ? novelInfo?.path === src.path : comicInfo?.path === src.path;
                      return (
                        <button
                          key={src.path}
                          type="button"
                          onClick={() =>
                            void (mode === 'novel2manga'
                              ? handleInspectWorkspaceNovel(src)
                              : handleInspectWorkspaceComic(src))
                          }
                          className={`h-7 px-2.5 rounded-lg text-[11px] flex items-center gap-1.5 transition ${
                            active
                              ? mode === 'novel2manga'
                                ? 'studio-badge-indigo font-semibold'
                                : 'studio-badge-amber font-semibold'
                              : 'bg-studio-surface border border-studio-border text-studio-secondary hover:text-studio-text'
                          }`}
                        >
                          <FolderOpen className="w-3 h-3 shrink-0" />
                          <span className="max-w-[175px] truncate">{src.name}</span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Mode-Specific Controls */}
              {mode === 'novel2manga' ? (
                <div className="space-y-3">
                  {novelInfo && (
                    <div className="rounded-xl studio-badge-indigo p-3 space-y-2">
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-semibold truncate">{novelInfo.name}</span>
                        <span className="font-mono text-[10.5px] shrink-0">
                          {novelInfo.total_chars.toLocaleString()} 字 · {novelInfo.chapter_count} 章
                        </span>
                      </div>
                      {novelInfo.chapters.length > 0 && (
                        <select
                          value={chapter}
                          onChange={(e) => setChapter(e.target.value)}
                          className="studio-select w-full h-8 px-2 text-xs"
                        >
                          <option value="">全文自动截取前段</option>
                          {novelInfo.chapters.map((ch) => (
                            <option key={ch.index} value={ch.index}>
                              第 {ch.number} 章 · {ch.title} ({ch.char_count}字)
                            </option>
                          ))}
                        </select>
                      )}
                    </div>
                  )}

                  <div>
                    <label className="text-[11px] font-medium text-studio-secondary block mb-1">
                      或直接粘贴小说 / 剧本片段
                    </label>
                    <textarea
                      rows={4}
                      data-testid="wizard-story-textarea"
                      value={storyText}
                      onChange={(e) => setStoryText(e.target.value)}
                      placeholder="雨夜的站台上，林晓握紧了怀中的旧怀表。「我们一定还会再见的！」她轻声说道…"
                      className="studio-input w-full p-2.5 text-xs leading-relaxed resize-y"
                    />
                  </div>

                  <div className="rounded-xl bg-studio-surface/75 border border-studio-border p-3 space-y-2">
                    <label className="flex items-center justify-between text-xs text-studio-text cursor-pointer">
                      <span>第 1 页生成章节扉页封面</span>
                      <input
                        type="checkbox"
                        checked={includeCover}
                        onChange={(e) => setIncludeCover(e.target.checked)}
                        className="w-4 h-4 accent-indigo-500 rounded"
                      />
                    </label>
                    <label className="flex items-center justify-between text-xs text-studio-text cursor-pointer">
                      <span className={!includeCover ? 'opacity-45' : ''}>扉页封面采用全彩精绘</span>
                      <input
                        type="checkbox"
                        disabled={!includeCover}
                        checked={coverFullColor}
                        onChange={(e) => setCoverFullColor(e.target.checked)}
                        className="w-4 h-4 accent-indigo-500 rounded"
                      />
                    </label>
                  </div>
                </div>
              ) : (
                <div className="space-y-3">
                  {/* Chapter / Page-Range Slicer + Live Original Manga Thumbnail Strip */}
                  {comicInfo && (
                    <div
                      data-testid="wizard-comic-range-panel"
                      className="rounded-xl bg-studio-surface/90 border border-studio-borderStrong p-3 space-y-2.5"
                    >
                      <div className="flex items-center justify-between gap-2 text-xs">
                        <span className="font-semibold text-studio-text truncate flex items-center gap-1.5">
                          <BookOpen className="w-3.5 h-3.5 studio-amber-text shrink-0" />
                          <span className="truncate">{comicInfo.name}</span>
                        </span>
                        <span className="px-2 py-0.5 rounded-full studio-badge-amber font-mono text-[10.5px] font-semibold shrink-0">
                          {comicInfo.format.toUpperCase()} · 共 {comicInfo.page_count} 页
                        </span>
                      </div>

                      {/* Page Range Inputs + Quick Chapter Slice Chips */}
                      <div className="flex items-center justify-between gap-2 flex-wrap text-[11px]">
                        <div className="flex items-center gap-1.5">
                          <span className="text-studio-muted font-medium">重绘页码：</span>
                          <input
                            type="number"
                            data-testid="wizard-comic-page-start"
                            min={1}
                            max={Math.max(1, comicInfo.page_count)}
                            value={comicPageStart}
                            onChange={(e) => {
                              const nextS = Math.max(
                                1,
                                Math.min(comicInfo.page_count || 1, Number(e.target.value) || 1),
                              );
                              setComicPageStart(nextS);
                              if (nextS > comicPageEnd) setComicPageEnd(nextS);
                              setThumbWindowStart(nextS);
                              setPages(Math.max(1, Math.max(nextS, comicPageEnd) - nextS + 1));
                            }}
                            className="studio-input w-14 h-7 px-1.5 text-xs font-mono text-center"
                          />
                          <span className="text-studio-muted">~</span>
                          <input
                            type="number"
                            data-testid="wizard-comic-page-end"
                            min={comicPageStart}
                            max={Math.max(1, comicInfo.page_count)}
                            value={comicPageEnd}
                            onChange={(e) => {
                              const nextE = Math.max(
                                comicPageStart,
                                Math.min(comicInfo.page_count || 1, Number(e.target.value) || comicPageStart),
                              );
                              setComicPageEnd(nextE);
                              setPages(Math.max(1, nextE - comicPageStart + 1));
                            }}
                            className="studio-input w-14 h-7 px-1.5 text-xs font-mono text-center"
                          />
                          <span className="text-[10.5px] font-mono studio-accent-text font-semibold">
                            (共 {Math.max(1, comicPageEnd - comicPageStart + 1)} 页)
                          </span>
                        </div>

                        <div className="flex items-center gap-1 flex-wrap">
                          {[
                            { label: '前10页', s: 1, e: Math.min(10, comicInfo.page_count || 1) },
                            { label: '第1话(1-18)', s: 1, e: Math.min(18, comicInfo.page_count || 1) },
                            { label: `全本(${comicInfo.page_count})`, s: 1, e: comicInfo.page_count || 1 },
                          ].map((q) => (
                            <button
                              key={q.label}
                              type="button"
                              onClick={() => {
                                setComicPageStart(q.s);
                                setComicPageEnd(q.e);
                                setThumbWindowStart(q.s);
                                setPages(Math.max(1, q.e - q.s + 1));
                              }}
                              className="h-6 px-2 rounded-md bg-studio-panel hover:bg-studio-hover border border-studio-border text-[10px] font-medium text-studio-secondary hover:text-studio-text"
                            >
                              {q.label}
                            </button>
                          ))}
                        </div>
                      </div>

                      {/* Real-time Original Manga Thumbnail Strip (12-page window for 100+ page volumes!) */}
                      {comicInfo.page_count > 0 && comicInfo.path && (
                        <div className="space-y-1.5 pt-1 border-t border-studio-border/60">
                          <div className="flex items-center justify-between gap-2 text-[10.5px]">
                            <div className="flex items-center gap-1.5">
                              <span className="text-studio-muted">点击缩略图设为：</span>
                              <button
                                type="button"
                                onClick={() => setRangePickTarget('start')}
                                className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                                  rangePickTarget === 'start'
                                    ? 'bg-indigo-600 text-white'
                                    : 'bg-studio-panel border border-studio-border text-studio-muted'
                                }`}
                              >
                                起始页
                              </button>
                              <button
                                type="button"
                                onClick={() => setRangePickTarget('end')}
                                className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                                  rangePickTarget === 'end'
                                    ? 'bg-amber-600 text-white'
                                    : 'bg-studio-panel border border-studio-border text-studio-muted'
                                }`}
                              >
                                结束页
                              </button>
                            </div>
                            <div className="flex items-center gap-1">
                              <button
                                type="button"
                                disabled={thumbWindowStart <= 1}
                                onClick={() => setThumbWindowStart((s) => Math.max(1, s - 8))}
                                className="w-6 h-6 rounded bg-studio-panel hover:bg-studio-hover border border-studio-border flex items-center justify-center text-studio-secondary disabled:opacity-35"
                                title="上一批原漫预览"
                              >
                                <ChevronLeft className="w-3.5 h-3.5" />
                              </button>
                              <span className="font-mono text-[10px] text-studio-muted">
                                P{thumbWindowStart}–{Math.min(comicInfo.page_count, thumbWindowStart + 7)}
                              </span>
                              <button
                                type="button"
                                disabled={thumbWindowStart + 8 > comicInfo.page_count}
                                onClick={() =>
                                  setThumbWindowStart((s) => Math.min(comicInfo.page_count, s + 8))
                                }
                                className="w-6 h-6 rounded bg-studio-panel hover:bg-studio-hover border border-studio-border flex items-center justify-center text-studio-secondary disabled:opacity-35"
                                title="下一批原漫预览"
                              >
                                <ChevronRight className="w-3.5 h-3.5" />
                              </button>
                            </div>
                          </div>

                          <div
                            data-testid="wizard-comic-thumb-strip"
                            className="flex items-center gap-1.5 overflow-x-auto studio-scroll pb-1"
                          >
                            {Array.from(
                              {
                                length: Math.min(
                                  8,
                                  Math.max(0, comicInfo.page_count - thumbWindowStart + 1),
                                ),
                              },
                              (_, idx) => thumbWindowStart + idx,
                            ).map((pg) => {
                              const inRange = pg >= comicPageStart && pg <= comicPageEnd;
                              const isEdge = pg === comicPageStart || pg === comicPageEnd;
                              return (
                                <button
                                  key={pg}
                                  type="button"
                                  data-testid={`wizard-comic-thumb-${pg}`}
                                  onClick={() => {
                                    if (rangePickTarget === 'start') {
                                      setComicPageStart(pg);
                                      if (pg > comicPageEnd) setComicPageEnd(pg);
                                      setPages(Math.max(1, Math.max(pg, comicPageEnd) - pg + 1));
                                      setRangePickTarget('end');
                                    } else {
                                      if (pg < comicPageStart) {
                                        setComicPageStart(pg);
                                        setPages(Math.max(1, comicPageEnd - pg + 1));
                                      } else {
                                        setComicPageEnd(pg);
                                        setPages(Math.max(1, pg - comicPageStart + 1));
                                      }
                                    }
                                  }}
                                  className={`relative w-14 aspect-[210/297] rounded-md overflow-hidden shrink-0 border-2 bg-studio-app transition ${
                                    isEdge
                                      ? 'border-amber-500 ring-2 ring-amber-500/35'
                                      : inRange
                                        ? 'border-indigo-500'
                                        : 'border-studio-border opacity-60 hover:opacity-100'
                                  }`}
                                >
                                  <img
                                    src={studioApi.getComicSourcePreviewUrl(comicInfo.path, pg)}
                                    alt={`原漫 P${pg}`}
                                    loading="lazy"
                                    className="w-full h-full object-cover bg-white"
                                  />
                                  <span
                                    className={`absolute bottom-0 inset-x-0 text-[9.5px] font-mono font-bold text-center py-0.5 ${
                                      isEdge
                                        ? 'bg-amber-600/90 text-white'
                                        : inRange
                                          ? 'bg-indigo-600/85 text-white'
                                          : 'bg-slate-950/75 text-slate-200'
                                    }`}
                                  >
                                    P{pg}
                                  </span>
                                </button>
                              );
                            })}
                          </div>
                        </div>
                      )}
                    </div>
                  )}

                  {/* 4 Commercial Comic-Redraw Mode Cards */}
                  <div className="space-y-2 rounded-xl bg-studio-surface/75 border border-studio-border p-3">
                    <div className="text-[11px] font-semibold text-studio-text flex items-center justify-between">
                      <span>4 大商业漫画重绘模式</span>
                      <span className="text-[10px] text-studio-muted">一键匹配上色与构图管线</span>
                    </div>
                    <div data-testid="wizard-redraw-modes-grid" className="grid grid-cols-1 sm:grid-cols-2 gap-1.5">
                      {COMMERCIAL_REDRAW_MODES.map((rm) => {
                        const active = redrawMode === rm.id;
                        return (
                          <button
                            key={rm.id}
                            type="button"
                            data-glow-card=""
                            data-testid={`wizard-redraw-mode-${rm.id}`}
                            onClick={() => {
                              setRedrawMode(rm.id);
                              setRedrawFidelity(rm.fidelityDefault);
                              if (rm.fidelityDefault >= 70) setLayoutMode('faithful');
                              else if (rm.fidelityDefault >= 35) setLayoutMode('hybrid');
                              else setLayoutMode('cinematic');
                            }}
                            className={`rounded-xl border p-2.5 text-left transition active:scale-[0.98] flex flex-col gap-1 ${
                              active
                                ? 'bg-indigo-600/15 border-indigo-500 ring-1 ring-indigo-500/40'
                                : 'bg-studio-panel/80 hover:bg-studio-hover border-studio-border'
                            }`}
                          >
                            <div className="flex items-center justify-between gap-1">
                              <span
                                className={`px-1.5 py-0.5 rounded-full text-[9px] font-semibold shrink-0 ${
                                  active ? 'bg-indigo-600 text-white' : 'studio-badge-neutral'
                                }`}
                              >
                                {rm.badge}
                              </span>
                            </div>
                            <span className="text-[11.5px] font-bold text-studio-text leading-snug truncate">
                              {rm.title}
                            </span>
                            <p className="text-[10px] text-studio-muted leading-snug line-clamp-2">{rm.desc}</p>
                          </button>
                        );
                      })}
                    </div>

                    {/* Original Fidelity Slider (忠实分格 ↔ 导演重构) */}
                    <div className="pt-2 border-t border-studio-border space-y-1.5">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="font-semibold text-studio-text">原作忠实度</span>
                        <span className="font-mono font-bold studio-accent-text">
                          {redrawFidelity}% ·{' '}
                          {redrawFidelity >= 70
                            ? '忠实原版分格'
                            : redrawFidelity >= 35
                              ? '平衡精修'
                              : '导演自由重构'}
                        </span>
                      </div>
                      <input
                        type="range"
                        data-testid="wizard-redraw-fidelity-slider"
                        min={10}
                        max={100}
                        step={5}
                        value={redrawFidelity}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setRedrawFidelity(v);
                          if (v >= 70) setLayoutMode('faithful');
                          else if (v >= 35) setLayoutMode('hybrid');
                          else setLayoutMode('cinematic');
                        }}
                        className="studio-range w-full"
                      />
                      <div className="flex items-center justify-between text-[10px] text-studio-muted">
                        <span>← 导演重构 (动态大格)</span>
                        <span>忠实分格 (1:1还原) →</span>
                      </div>
                    </div>

                    {!isEasy && (backends?.redraw_modes?.length || 0) > 0 && (
                      <div className="pt-1.5 border-t border-studio-border grid grid-cols-2 gap-2">
                        <div>
                          <label className="text-[10.5px] font-medium text-studio-secondary block mb-0.5">
                            高级重绘模式
                          </label>
                          <select
                            value={redrawMode}
                            onChange={(e) => setRedrawMode(e.target.value)}
                            className="studio-select w-full h-7 px-1.5 text-[11px]"
                          >
                            {COMMERCIAL_REDRAW_MODES.map((rm) => (
                              <option key={rm.id} value={rm.id}>
                                {rm.title}
                              </option>
                            ))}
                            {(backends?.redraw_modes || [])
                              .filter((m) => !COMMERCIAL_REDRAW_MODES.some((c) => c.id === m.id))
                              .map((rm) => (
                                <option key={rm.id} value={rm.id}>
                                  {rm.label}
                                </option>
                              ))}
                          </select>
                        </div>
                        <div>
                          <label className="text-[10.5px] font-medium text-studio-secondary block mb-0.5">
                            分格排版策略
                          </label>
                          <select
                            value={layoutMode}
                            onChange={(e) => setLayoutMode(e.target.value)}
                            className="studio-select w-full h-7 px-1.5 text-[11px]"
                          >
                            {(backends?.redraw_layout_modes || []).map((lm) => (
                              <option key={lm.id} value={lm.id}>
                                {lm.label}
                              </option>
                            ))}
                          </select>
                        </div>
                      </div>
                    )}

                    <div className="flex items-center justify-between pt-1.5 border-t border-studio-border">
                      <div className="text-xs text-studio-secondary flex items-center gap-1.5">
                        <ImageIcon className="w-3.5 h-3.5 text-studio-muted" />
                        <span>
                          画风参考图：{styleRefPaths.length > 0 ? `已选 ${styleRefPaths.length} 张` : '可选 1–3 张'}
                        </span>
                      </div>
                      <button
                        type="button"
                        onClick={() => void handlePickStyleRefs()}
                        className="h-7 px-2.5 rounded-md bg-studio-panel hover:bg-studio-hover border border-studio-border text-[11px] font-medium text-studio-text"
                      >
                        选择图片
                      </button>
                    </div>
                  </div>
                </div>
              )}

              {/* Auto Visual QA Guard Toggle + Style Tweaks */}
              <div className="rounded-xl bg-studio-surface/75 border border-studio-border p-3 space-y-2.5">
                <label className="flex items-center justify-between gap-3 cursor-pointer">
                  <div>
                    <div className="text-xs font-semibold text-studio-text flex items-center gap-1.5">
                      <ShieldCheck className="w-3.5 h-3.5 text-emerald-500" />
                      <span>出图后自动运行 AI 四维视觉质检</span>
                    </div>
                    <div className="text-[10.5px] text-studio-muted">
                      自动检查每格的面部、关节、服饰与光影，有问题自动高亮提示
                    </div>
                  </div>
                  <input
                    type="checkbox"
                    data-testid="wizard-auto-qa-toggle"
                    checked={autoVisualQa}
                    onChange={(e) => setAutoVisualQa(e.target.checked)}
                    className="w-4 h-4 accent-emerald-500 rounded shrink-0"
                  />
                </label>

                {!isEasy && (
                  <div className="flex items-center justify-between gap-2 pt-1.5 border-t border-studio-border">
                    <span className="text-[11px] font-semibold text-studio-secondary">分镜导演规划模式</span>
                    <select
                      value={plannerMode}
                      onChange={(e) => setPlannerMode(e.target.value as 'auto' | 'offline' | 'llm')}
                      className="studio-select h-7 px-2 text-[11px]"
                    >
                      <option value="auto">智能自动 (LLM / 离线兜底)</option>
                      <option value="offline">极速离线规划 (零 API)</option>
                      <option value="llm">强制 LLM 导演规划</option>
                    </select>
                  </div>
                )}

                <label
                  title="技术参数: enable_pop_out — 允许冲击格主角肢体/武器突破格框"
                  className="flex items-center justify-between gap-3 pt-1.5 border-t border-studio-border cursor-pointer"
                >
                  <div>
                    <div className="text-xs font-medium text-studio-text">主体破框张力</div>
                    <div className="text-[10.5px] text-studio-muted">高潮冲击格人物突破格框增强动感</div>
                  </div>
                  <input
                    type="checkbox"
                    data-testid="wizard-pop-out-toggle"
                    checked={enablePopOut}
                    onChange={(e) => setEnablePopOut(e.target.checked)}
                    className="w-4 h-4 accent-indigo-500 rounded"
                  />
                </label>

                {!isEasy && (
                  <div
                    title="技术参数: bg_focus_strength (0.0–1.0) — 彩漫背景景深虚化强度"
                    className="space-y-1"
                  >
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-studio-text">背景景深虚化</span>
                      <span className="font-mono font-semibold studio-accent-text">
                        {bgFocusStrength.toFixed(2)}
                      </span>
                    </div>
                    <input
                      type="range"
                      data-testid="wizard-bg-focus-slider"
                      min={0}
                      max={1}
                      step={0.05}
                      value={bgFocusStrength}
                      onChange={(e) => setBgFocusStrength(parseFloat(e.target.value))}
                      className="studio-range w-full"
                    />
                  </div>
                )}
              </div>
            </div>

            {/* RIGHT COLUMN (7/12): Pro Style Presets Hero + (Easy: Collapsible Advanced / Pro: Full Engine & 14 Styles) */}
            <div className="lg:col-span-7 space-y-4">
              {/* Curated Commercial Pro Style Presets (Beginner-First Hero!) */}
              <section className="rounded-xl bg-studio-surface/75 border border-studio-border p-3.5 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-studio-text">
                    <Sparkles className="w-4 h-4 studio-accent-text" />
                    <span>精选商业漫画画风预设（自动匹配字体与分镜节奏）</span>
                  </div>
                  <span className="px-2 py-0.5 rounded-full qa-pill-green text-[10px] font-semibold">
                    一键配置
                  </span>
                </div>
                <ProStylePresetsGrid
                  presets={proPresets}
                  selectedPresetId={selectedProPresetId}
                  selectedStyleId={styleId}
                  compact={true}
                  onSelectPreset={(pr) => {
                    setSelectedProPresetId(pr.id);
                    setStyleId(pr.style_preset);
                    if (pr.generation_defaults?.architecture) {
                      setArchitecture(pr.generation_defaults.architecture as ComfyArchitecture);
                    }
                    if (pr.generation_defaults?.model) {
                      setModel(pr.generation_defaults.model);
                    }
                    if (typeof pr.style_overrides?.enable_pop_out === 'boolean') {
                      setEnablePopOut(pr.style_overrides.enable_pop_out);
                    }
                  }}
                />
              </section>

              {/* Milestone 9: Narrative Pacing & Koma-wari (叙事节奏与分格张力) Selector */}
              {mode === 'novel2manga' && (
                <section
                  data-testid="wizard-pacing-mode-group"
                  className="rounded-xl bg-studio-surface/75 border border-studio-border p-3 space-y-2"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-studio-text flex items-center gap-1.5">
                      <BookOpen className="w-3.5 h-3.5 studio-accent-text" />
                      <span>叙事节奏与分格切法 (コマ割り · 留白控制)</span>
                    </span>
                    <span className="text-[10px] text-studio-muted">支持斜切/梯形突袭与艺术留白</span>
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5">
                    {(
                      [
                        { id: 'auto', label: '智能匹配', desc: '随画风自动选节奏' },
                        { id: 'lyrical', label: '抒情留白', desc: '无字远景开篇+终幕大场景' },
                        { id: 'balanced', label: '均衡连载', desc: '张弛有度+高潮斜切格' },
                        { id: 'action', label: '热血疾走', desc: '高频斜切/梯形冲击格' },
                      ] as const
                    ).map((opt) => {
                      const active = pacingMode === opt.id;
                      return (
                        <button
                          key={opt.id}
                          type="button"
                          data-testid={`wizard-pacing-${opt.id}`}
                          onClick={() => setPacingMode(opt.id)}
                          className={`px-2 py-1.5 rounded-lg border text-left transition ${
                            active
                              ? 'studio-badge-indigo'
                              : 'bg-studio-panel hover:bg-studio-hover border-studio-border text-studio-secondary hover:text-studio-text'
                          }`}
                        >
                          <div className="text-[11px] font-semibold leading-tight">{opt.label}</div>
                          <div className="text-[9.5px] opacity-80 leading-tight mt-0.5 truncate">
                            {opt.desc}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </section>
              )}

              {isEasy && (
                <button
                  type="button"
                  data-testid="wizard-easy-advanced-toggle"
                  onClick={() => setEasyAdvancedOpen((v) => !v)}
                  className="w-full h-9 px-3.5 rounded-xl bg-studio-surface/75 hover:bg-studio-surface border border-studio-border flex items-center justify-between text-xs font-medium text-studio-secondary hover:text-studio-text transition"
                >
                  <span className="flex items-center gap-1.5">
                    <Sliders className="w-3.5 h-3.5 studio-accent-text" />
                    <span>高级参数（底层模型 / LoRA / CFG / 采样器 / 14种细分画风）</span>
                  </span>
                  {easyAdvancedOpen ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
                </button>
              )}

              {(!isEasy || easyAdvancedOpen) && (
                <div className="space-y-4">
              {/* Image Generation Backend (Prominently Above the Fold in Pro Mode!) */}
              <section className="rounded-xl bg-studio-surface/75 border border-studio-border p-3.5 space-y-3">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-studio-text">
                    <Cpu className="w-4 h-4 studio-accent-text" />
                    <span>图像生成引擎 & 架构配置</span>
                  </div>
                </div>

                <LiquidTabs<ProviderId>
                  value={provider}
                  onChange={handleSwitchProvider}
                  fullWidth
                  className="bg-studio-panel rounded-xl p-1"
                  buttonClassName="h-8 rounded-lg text-xs font-medium gap-1.5"
                  options={[
                    {
                      id: 'comfyui',
                      testId: 'wizard-provider-comfyui',
                      icon: <Cpu className="w-3.5 h-3.5" />,
                      label: '本地 ComfyUI',
                    },
                    {
                      id: 'external_api',
                      testId: 'wizard-provider-external_api',
                      icon: <Globe className="w-3.5 h-3.5" />,
                      label: '外部生图 API',
                    },
                  ]}
                />

                {provider === 'comfyui' && (
                  <div className="space-y-2.5">
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                      <div>
                        <label className="text-[11px] font-medium text-studio-secondary block mb-1">
                          模型架构 (Architecture)
                        </label>
                        <select
                          data-testid="wizard-architecture-select"
                          value={architecture}
                          onChange={(e) => {
                            const nextArch = e.target.value as ComfyArchitecture;
                            setArchitecture(nextArch);
                            if (nextArch === 'moss_image') {
                              setModel(MOSS_IMAGE_DEFAULTS.model);
                              setSteps(MOSS_IMAGE_DEFAULTS.steps);
                              setCfg(MOSS_IMAGE_DEFAULTS.cfg);
                              setSamplerName(MOSS_IMAGE_DEFAULTS.sampler_name);
                              setScheduler(MOSS_IMAGE_DEFAULTS.scheduler);
                            } else if (nextArch === 'anima' && model.includes('moss')) {
                              setModel(ANIMA_DEFAULTS.model);
                              setSteps(ANIMA_DEFAULTS.steps);
                              setCfg(ANIMA_DEFAULTS.cfg);
                              setSamplerName(ANIMA_DEFAULTS.sampler_name);
                              setScheduler(ANIMA_DEFAULTS.scheduler);
                            }
                          }}
                          className="studio-select w-full h-8 px-2 text-xs"
                        >
                          {architectures.map((arch) => (
                            <option key={arch.id} value={arch.id}>
                              {arch.label}
                            </option>
                          ))}
                        </select>
                      </div>
                      <div className="min-w-0">
                        <label className="text-[11px] font-medium text-studio-secondary block mb-1">
                          主模型 (UNET / Checkpoint)
                        </label>
                        {availableModels.length > 0 ? (
                          <select
                            data-testid="wizard-model-select"
                            value={model}
                            title={model}
                            onChange={(e) => setModel(e.target.value)}
                            className="studio-select w-full h-8 pl-2 pr-7 text-xs font-mono truncate"
                          >
                            {!availableModels.includes(model) && <option value={model}>{model}</option>}
                            {availableModels.map((m) => (
                              <option key={m} value={m}>
                                {m.replace(/\.(safetensors|ckpt|gguf)$/i, '')}
                              </option>
                            ))}
                          </select>
                        ) : (
                          <input
                            type="text"
                            value={model}
                            onChange={(e) => setModel(e.target.value)}
                            className="studio-input w-full h-8 px-2 text-xs font-mono"
                          />
                        )}
                      </div>
                    </div>

                    <div className="grid grid-cols-5 gap-2">
                      <div>
                        <label className="text-[10px] text-studio-muted block mb-1">Steps</label>
                        <input
                          type="number"
                          value={steps}
                          onChange={(e) => setSteps(parseInt(e.target.value, 10) || 28)}
                          className="studio-input w-full h-7 px-2 text-xs font-mono"
                        />
                      </div>
                      <div>
                        <label className="text-[10px] text-studio-muted block mb-1">CFG</label>
                        <input
                          type="number"
                          step={0.5}
                          value={cfg}
                          onChange={(e) => setCfg(parseFloat(e.target.value) || 4.5)}
                          className="studio-input w-full h-7 px-2 text-xs font-mono"
                        />
                      </div>
                      <div>
                        <label className="text-[10px] text-studio-muted block mb-1">Sampler</label>
                        <select
                          value={samplerName}
                          onChange={(e) => setSamplerName(e.target.value)}
                          className="studio-select w-full h-7 px-1.5 text-[11px] font-mono"
                        >
                          {(comfy?.samplers || ['er_sde', 'euler', 'euler_ancestral']).map((s) => (
                            <option key={s} value={s}>
                              {s}
                            </option>
                          ))}
                        </select>
                      </div>
                      <div>
                        <label className="text-[10px] text-studio-muted block mb-1">Scheduler</label>
                        <select
                          value={scheduler}
                          onChange={(e) => setScheduler(e.target.value)}
                          className="studio-select w-full h-7 px-1.5 text-[11px] font-mono"
                        >
                          {(comfy?.schedulers || ['simple', 'normal', 'sgm_uniform']).map((s) => (
                            <option key={s} value={s}>
                              {s}
                            </option>
                          ))}
                        </select>
                      </div>
                      <div>
                        <label className="text-[10px] text-studio-muted block mb-1">Denoise</label>
                        <input
                          type="number"
                          step={0.05}
                          min={0.05}
                          max={1}
                          value={denoise}
                          onChange={(e) => setDenoise(parseFloat(e.target.value) || 0.65)}
                          className="studio-input w-full h-7 px-2 text-xs font-mono"
                        />
                      </div>
                    </div>

                    {/* LoRA Quick Stack */}
                    <div className="space-y-1.5">
                      <div className="flex items-center gap-2">
                        <select
                          value={loraToAdd}
                          onChange={(e) => setLoraToAdd(e.target.value)}
                          className="studio-select flex-1 h-7 px-2 text-[11.5px]"
                        >
                          <option value="">
                            {availableLoras.length > 0 ? '可选：从 ComfyUI 挂载画风 / 角色 LoRA…' : '暂无在线 LoRA'}
                          </option>
                          {availableLoras.map((l) => (
                            <option key={l.name} value={l.name}>
                              [{l.family}] {l.display_name}
                            </option>
                          ))}
                        </select>
                        <button
                          type="button"
                          disabled={availableLoras.length === 0}
                          onClick={() => {
                            const target = loraToAdd || availableLoras[0]?.name;
                            if (target && !loras.some((x) => x.name === target)) {
                              setLoras([...loras, { name: target, strength: 0.7, enabled: true }]);
                            }
                          }}
                          className="h-7 px-2.5 rounded-md studio-soft-indigo-btn text-[11px] font-medium flex items-center gap-1 disabled:opacity-40"
                        >
                          <Plus className="w-3 h-3" />
                          <span>挂载 LoRA</span>
                        </button>
                      </div>
                      {loras.length > 0 && (
                        <div className="flex flex-wrap gap-1.5">
                          {loras.map((l, idx) => (
                            <div
                              key={l.name}
                              className="px-2 py-1 rounded-md bg-studio-panel border border-studio-border flex items-center gap-1.5 text-[11px]"
                            >
                              <span className="font-mono max-w-[140px] truncate">
                                {l.name.replace(/\\/g, '/').split('/').pop()?.replace(/\.safetensors$/i, '')}
                              </span>
                              <input
                                type="number"
                                step={0.05}
                                value={l.strength}
                                onChange={(e) =>
                                  setLoras(
                                    loras.map((x, i) =>
                                      i === idx ? { ...x, strength: parseFloat(e.target.value) || 0.7 } : x,
                                    ),
                                  )
                                }
                                className="studio-input w-12 h-5 px-1 text-[10.5px] font-mono text-center"
                              />
                              <button
                                type="button"
                                onClick={() => setLoras(loras.filter((_, i) => i !== idx))}
                                className="text-studio-muted hover:text-rose-500"
                              >
                                <Trash2 className="w-3 h-3" />
                              </button>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {provider === 'external_api' && (
                  <div className="space-y-2">
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                      <select
                        value={apiType}
                        onChange={(e) => {
                          const next = e.target.value as 'nano_banana' | 'openai_compat';
                          setApiType(next);
                          setModel(next === 'nano_banana' ? 'gemini-3.1-flash-image' : 'gpt-image-1');
                        }}
                        className="studio-select h-8 px-2 text-xs"
                      >
                        <option value="nano_banana">Gemini / Nano Banana API</option>
                        <option value="openai_compat">OpenAI 兼容接口 (/v1/images)</option>
                      </select>
                      <select
                        value={model}
                        onChange={(e) => setModel(e.target.value)}
                        className="studio-select h-8 px-2 text-xs"
                      >
                        {(apiType === 'nano_banana'
                          ? backends?.external_api.nano_banana_models || []
                          : backends?.external_api.openai_models || []
                        ).map((m) => (
                          <option key={m.id} value={m.id}>
                            {m.label}
                          </option>
                        ))}
                      </select>
                    </div>
                    {apiType === 'nano_banana' && (
                      <select
                        value={apiProtocol}
                        onChange={(e) => setApiProtocol(e.target.value)}
                        className="studio-select w-full h-8 px-2 text-xs"
                      >
                        <option value="interactions">协议：Gemini Interactions API</option>
                        <option value="generate_content">协议：Gemini GenerateContent</option>
                        <option value="vertex_ai">协议：Vertex AI</option>
                        <option value="openai_compat">协议：OpenAI 兼容网关</option>
                      </select>
                    )}
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                      <input
                        type="text"
                        value={apiBaseUrl}
                        onChange={(e) => setApiBaseUrl(e.target.value)}
                        placeholder="Base URL（留空使用官方默认地址）"
                        className="studio-input h-8 px-2.5 text-xs font-mono"
                      />
                      <input
                        type="password"
                        value={apiKey}
                        onChange={(e) => setApiKey(e.target.value)}
                        placeholder="API Key（留空自动读取环境变量）"
                        className="studio-input h-8 px-2.5 text-xs font-mono"
                      />
                    </div>
                  </div>
                )}
              </section>

              {/* 14 Visual Style Preset Cards with Miniature Palette Swatches */}
              <section className="space-y-2">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-studio-text">
                    <Palette className="w-4 h-4 studio-accent-text" />
                    <span>漫画画风预设 ({styles.length} 种商业风格)</span>
                  </div>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                  {styles.map((st) => {
                    const selected = styleId === st.id;
                    const vis = styleVisualMeta(st);
                    const displayTitle = STYLE_TITLE_OVERRIDES[st.id] || st.name.split(' (')[0];
                    return (
                      <button
                        key={st.id}
                        type="button"
                        onClick={() => setStyleId(st.id)}
                        className={`p-2.5 rounded-xl border text-left transition relative flex flex-col justify-between gap-2 ${
                          selected
                            ? 'studio-badge-indigo ring-1 ring-indigo-500/40'
                            : 'bg-studio-surface/75 border-studio-border hover:border-studio-borderStrong'
                        }`}
                      >
                        {selected && (
                          <span className="absolute top-2 right-2 w-4 h-4 rounded-full bg-indigo-600 flex items-center justify-center">
                            <Check className="w-2.5 h-2.5 text-white" />
                          </span>
                        )}
                        <div className="text-[11.5px] font-semibold text-studio-text pr-5 leading-snug">
                          {displayTitle}
                        </div>
                        <div className="flex items-center justify-between gap-1.5">
                          <span className={`text-[10px] px-1.5 py-0.5 rounded font-medium ${vis.badgeClass}`}>
                            {vis.label}
                          </span>
                          <div className="flex items-center gap-0.5 shrink-0">
                            {vis.swatches.map((hex, i) => (
                              <span
                                key={i}
                                className="w-2.5 h-2.5 rounded-full border border-black/20"
                                style={{ backgroundColor: hex }}
                              />
                            ))}
                          </div>
                        </div>
                      </button>
                    );
                  })}
                </div>
              </section>
                </div>
              )}
            </div>
          </div>

          {errorMsg && (
            <div className="mt-4 rounded-xl studio-error-banner px-3.5 py-2.5 text-xs font-medium">
              {errorMsg}
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="h-14 px-5 border-t border-studio-border flex items-center justify-between shrink-0 bg-studio-panel">
          <span className="text-[11px] text-studio-muted">
            生成期间可随时在实时进度面板点击任意已绘制页面进入画布精修。
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onClose}
              className="h-9 px-4 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs font-medium text-studio-secondary transition"
            >
              取消
            </button>
            <button
              type="button"
              data-testid="wizard-launch-btn"
              disabled={submitting}
              onClick={() => void handleSubmit()}
              className="spatial-cta-energy h-9 px-5 rounded-lg bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 text-white text-xs font-semibold flex items-center gap-1.5 shadow-sm disabled:opacity-50 active:scale-[0.985] transition"
            >
              {submitting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
              <span>开始一键生成漫画</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
