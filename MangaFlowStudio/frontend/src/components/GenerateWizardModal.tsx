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
import { STYLE_CATEGORY_LABELS } from './StyleTemplatesPanel';
import { LiquidTabs } from './LiquidTabs';
import { StarterStoriesStrip } from './StarterStoriesStrip';
import { ANIMA_DEFAULTS, MOSS_IMAGE_DEFAULTS } from '../utils/formatters';
import {
  FALLBACK_GENRE_RECOMMENDATIONS,
  getDefaultPauseGates,
  PAUSABLE_GATE_IDS,
  WORKFLOW_GATE_META,
} from '../utils/workflowGates';
import type {
  JobState,
  NovelSelection,
  RedrawLayoutMode,
  RedrawOptions,
  BackendCapabilities,
  ComicInspection,
  ComfyArchitecture,
  GenreRecommendationItem,
  LoraBinding,
  NovelInspection,
  PacingMode,
  ProStylePreset,
  ProviderId,
  StarterStoryItem,
  StudioMode,
  StylePreset,
  StyleTemplate,
  WorkflowGateId,
  WorkspaceSource,
} from '../types/studio';

interface GenerateWizardModalProps {
  open: boolean;
  initialMode?: 'novel2manga' | 'manga2manga';
  studioMode?: StudioMode;
  backends: BackendCapabilities | null;
  styles: StylePreset[];
  proPresets?: ProStylePreset[];
  styleTemplates?: StyleTemplate[];
  starterStories?: StarterStoryItem[];
  initialStarterStory?: StarterStoryItem | null;
  workspaceSources: { novels: WorkspaceSource[]; comics: WorkspaceSource[] };
  onClose: () => void;
  onJobStarted: (job: JobState) => void;
  onOpenAiBridge?: () => void;
  onOpenStyleTemplates?: (opts?: { initialTemplateId?: string | null; action?: 'browse' | 'create' | 'save_from_project' }) => void;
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

function selectedChapters(start: string, end: string): NovelSelection {
  if (!start) return {};
  return Number(end) > Number(start) ? { chapter_range: `${start}-${end}` } : { chapter: Number(start) };
}

function StoryPreview({ story, source, pending }: { story: string; source: string; pending: boolean }) {
  const text = story.trim();
  // Chapter titles are part of the submitted text, but the preview should show the prose.
  const prose = text.replace(/^(?:第[零〇一二两三四五六七八九十百千万\d]+[章回卷节]|chapter\s+\d+)[^\n。！？]*\n+/iu, '');
  const sentences = prose.match(/[^。！？!?\n]+[。！？!?…]*[”」』"]*/gu) ?? [];
  const first = sentences[0]?.trim();
  const last = sentences.at(-1)?.trim();
  return (
    <div data-testid="wizard-story-preview" aria-live="polite"
      className="min-w-0 flex-1 text-[13px] leading-5 text-studio-text border-l-2 border-indigo-400 pl-3">
      <div className="flex items-center gap-2 font-semibold">
        <span className="shrink-0 studio-accent-text">生效正文</span>
        <span className="truncate" title={source}>{pending ? '正在读取正文…' : source}</span>
        <span className="shrink-0 tabular-nums">{Array.from(text).length.toLocaleString('zh-CN')} 字</span>
      </div>
      {text ? (
        <div className="grid grid-cols-2 gap-3 text-studio-secondary">
          <span className="truncate" title={first}>首句 · {first || text}</span>
          <span className="truncate" title={last}>尾句 · {last && last.length > 24 ? '…' + last.slice(-24) : last || text}</span>
        </div>
      ) : !pending && <span className="text-studio-secondary">请导入小说、选用示例或粘贴正文</span>}
    </div>
  );
}

export const GenerateWizardModal: React.FC<GenerateWizardModalProps> = ({
  open,
  initialMode = 'novel2manga',
  studioMode = 'easy',
  backends,
  styles,
  proPresets = [],
  styleTemplates = [],
  starterStories = [],
  initialStarterStory = null,
  workspaceSources,
  onClose,
  onJobStarted,
  onOpenAiBridge,
  onOpenStyleTemplates,
}) => {
  const isEasy = studioMode === 'easy';
  const [mode, setMode] = useState<'novel2manga' | 'manga2manga'>(initialMode);

  useEffect(() => {
    if (open) setMode(initialMode);
  }, [initialMode, open]);
  const [title, setTitle] = useState('');
  const [selectedStoryId, setSelectedStoryId] = useState<string>('');
  const [selectedProPresetId, setSelectedProPresetId] = useState<string>('healing_watercolor_moss');
  const [selectedStyleTemplateId, setSelectedStyleTemplateId] = useState<string>('');
  const [wizardStyleCat, setWizardStyleCat] = useState<string>('all');
  const [autoVisualQa, setAutoVisualQa] = useState<boolean>(true);
  const [easyAdvancedOpen, setEasyAdvancedOpen] = useState<boolean>(false);
  const [hilAutoApprove, setHilAutoApprove] = useState<boolean>(false);
  const [pauseGates, setPauseGates] = useState<WorkflowGateId[]>(() => getDefaultPauseGates(initialMode, 3));
  const [gatesTouched, setGatesTouched] = useState<boolean>(false);
  const [genreRecommendations, setGenreRecommendations] = useState<GenreRecommendationItem[]>(
    FALLBACK_GENRE_RECOMMENDATIONS,
  );
  const [selectedGenreId, setSelectedGenreId] = useState<string>('healing_scifi_watercolor');

  // Novel state
  const [novelInfo, setNovelInfo] = useState<NovelInspection | null>(null);
  const [chapter, setChapter] = useState<string>('');
  const [chapterEnd, setChapterEnd] = useState('');
  const [novelOrigin, setNovelOrigin] = useState('');
  const [readingNovel, setReadingNovel] = useState(false);
  const novelRequest = useRef(0);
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
  const [layoutMode, setLayoutMode] = useState<RedrawLayoutMode>('preserve');
  const [panelsPerPage, setPanelsPerPage] = useState(4);
  const sourceCount = comicInfo ? Math.max(0, comicPageEnd - comicPageStart + 1) : 0;
  const targetPages = layoutMode === 'preserve' ? sourceCount : Math.ceil(sourceCount / panelsPerPage);
  const looseImages = comicInfo?.kind === 'comic_images' || comicInfo?.format === 'images';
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

  const recommendation = backends?.comfyui.recommended_default;
  const engineChosen = useRef(false);
  const configureEngine = (arch: ComfyArchitecture, preferred?: string) => {
    setArchitecture(arch);
    if (arch === 'moss_image' || arch === 'anima') {
      const defaults = arch === 'moss_image' ? MOSS_IMAGE_DEFAULTS : ANIMA_DEFAULTS;
      setModel(preferred || defaults.model);
      setSteps(defaults.steps);
      setCfg(defaults.cfg);
      setSamplerName(defaults.sampler_name);
      setScheduler(defaults.scheduler);
    } else if (preferred) setModel(preferred);
  };

  useEffect(() => {
    if (recommendation && provider === 'comfyui' && !engineChosen.current) {
      configureEngine(recommendation.architecture, recommendation.model);
    }
  }, [recommendation?.architecture, recommendation?.model, provider]);

  const setDirectStory = (text: string, storyId = '') => {
    novelRequest.current++;
    setReadingNovel(false);
    setErrorMsg('');
    setNovelInfo(null);
    setChapter('');
    setChapterEnd('');
    setSelectedStoryId(storyId);
    setStoryText(text);
  };

  const applyStarterStory = (st: StarterStoryItem) => {
    setMode('novel2manga');
    setDirectStory(st.story, st.id);
    setTitle(st.title);
    if (st.recommended_pages) setPages(st.recommended_pages);
    const catalog = proPresets.length > 0 ? proPresets : BUILTIN_PRO_STYLE_PRESETS;
    const matchedPreset = catalog.find((p) => p.id === st.pro_preset_id);
    if (matchedPreset) {
      setSelectedProPresetId(matchedPreset.id);
      setStyleId(matchedPreset.style_preset);
      const defaults = matchedPreset.generation_defaults;
      if (!recommendation && !engineChosen.current && provider === 'comfyui' && defaults?.architecture) {
        configureEngine(defaults.architecture as ComfyArchitecture, defaults.model);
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

  const effectivePagesCount = mode === 'manga2manga' ? Math.max(1, targetPages || 1) : Math.max(1, pages || 1);

  useEffect(() => {
    if (!open) return;
    setGatesTouched(false);
    let cancelled = false;
    void studioApi
      .getWorkflowGuide({ mode: 'all', pages: 4 })
      .then((guide) => {
        if (!cancelled && Array.isArray(guide?.genre_recommendations) && guide.genre_recommendations.length > 0) {
          setGenreRecommendations(guide.genre_recommendations);
        }
      })
      .catch(() => {
        // graceful local fallback stays active
      });
    return () => {
      cancelled = true;
    };
  }, [open]);

  useEffect(() => {
    if (!gatesTouched) {
      setPauseGates(getDefaultPauseGates(mode, effectivePagesCount));
    }
  }, [mode, effectivePagesCount, gatesTouched]);

  // Keep selected genre recommendation aligned when switching between Novel and Redraw tabs
  useEffect(() => {
    const modeRecs = genreRecommendations.filter(
      (g) => !g.mode || g.mode === mode || (mode === 'manga2manga' && Boolean(g.redraw_mode)),
    );
    if (modeRecs.length > 0 && !modeRecs.some((g) => g.genre_id === selectedGenreId)) {
      setSelectedGenreId(modeRecs[0].genre_id);
    }
  }, [mode, genreRecommendations, selectedGenreId]);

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
        setModel(architecture === recommendation?.architecture && recommendation.model
          ? recommendation.model
          : architecture === 'moss_image' ? MOSS_IMAGE_DEFAULTS.model : ANIMA_DEFAULTS.model);
      }
    } else {
      setModel(apiType === 'openai_compat' ? 'gpt-image-1' : 'gemini-3.1-flash-image');
    }
  };

  // Keep the displayed excerpt and the exact chapter selection used by the job together.
  const readNovel = async (
    inspect: () => Promise<NovelInspection>,
    origin: string,
    range?: { start: string; end: string },
  ) => {
    const request = ++novelRequest.current;
    setReadingNovel(true);
    setSelectedStoryId('');
    setStoryText('');
    setErrorMsg('');
    if (!range) setNovelInfo(null);
    try {
      const info = await inspect();
      if (request !== novelRequest.current) return;
      const start = range?.start ?? String(info.chapters[0]?.index ?? '');
      const end = range?.end ?? start;
      setNovelInfo(info);
      setNovelOrigin(origin);
      setChapter(start);
      setChapterEnd(end);
      if (!range) setTitle(info.name.replace(/\.(txt|md)$/i, ''));
      const { story } = await studioApi.previewNovel(info.path, selectedChapters(start, end));
      if (request !== novelRequest.current) return;
      if (!story?.trim()) throw new Error('所选范围没有正文，请重新选择章节。');
      setStoryText(story);
    } catch (e) {
      if (request === novelRequest.current) setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      if (request === novelRequest.current) setReadingNovel(false);
    }
  };

  const handlePickNovel = async () => {
    if (hasDesktopBridge()) {
      try {
        const res = await pickNovelFileNative();
        if (res) await readNovel(async () => res, '本地文件');
        return;
      } catch {
        // Fall back to the browser picker.
      }
    }
    novelFileRef.current?.click();
  };

  const handleNovelUpload = (files: FileList | null) => {
    const file = files?.[0];
    if (!file) return;
    return readNovel(async () => {
      const { inspection } = await studioApi.uploadFiles([file], 'novel');
      if (inspection.kind !== 'novel') throw new Error('请上传 TXT 或 Markdown 小说文件。');
      return { ...inspection, name: file.name };
    }, '本地文件');
  };

  const handleInspectWorkspaceNovel = (src: WorkspaceSource) =>
    readNovel(async () => await studioApi.inspectSource(src.path, 'novel') as NovelInspection, '工作区书籍');

  const chapterLabel = !chapter ? '全文前段' : chapter === chapterEnd
    ? `第 ${chapter} 章` : `第 ${chapter}–${chapterEnd} 章`;
  const storySource = novelInfo ? `${novelOrigin} · ${novelInfo.name}（${chapterLabel}）`
    : selectedStoryId ? '示例故事' : '手动输入';

  const handlePickComic = async () => {
    setErrorMsg('');
    if (hasDesktopBridge()) {
      try {
        const res = await pickComicFilesNative();
        if (res) {
          setComicInfo(res);
          const sDef = res.suggested_range?.page_start ?? 1;
          const eDef = res.suggested_range?.page_end ?? Math.min(Math.max(1, res.page_count || 1), 4);
          setComicPageStart(sDef);
          setComicPageEnd(eDef);
          setThumbWindowStart(sDef);
          if (!title.trim()) setTitle(`${res.name.replace(/\.[^.]+$/, '')}_重绘`);
        }
        return;
      } catch {
        // fallback
      }
    }
    comicFileRef.current?.click();
  };

  const handleComicUpload = async (files: FileList | File[] | null) => {
    if (!files || files.length === 0) return;
    setUploading(true);
    setErrorMsg('');
    try {
      const res = await studioApi.uploadFiles(files, 'comic');
      const insp = res.inspection as ComicInspection;
      setComicInfo(insp);
      const sDef = insp.suggested_range?.page_start ?? 1;
      const eDef = insp.suggested_range?.page_end ?? Math.min(Math.max(1, insp.page_count || 1), 4);
      setComicPageStart(sDef);
      setComicPageEnd(eDef);
      setThumbWindowStart(sDef);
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
      const eDef = insp.suggested_range?.page_end ?? Math.min(Math.max(1, insp.page_count || 1), 4);
      setComicPageStart(sDef);
      setComicPageEnd(eDef);
      setThumbWindowStart(sDef);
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
    if (mode === 'novel2manga' && !storyText.trim()) {
      setErrorMsg('请先拖入或选择参考小说文件，或在文本框中输入故事内容。');
      return;
    }
    if (mode === 'manga2manga' && (!comicInfo || comicInfo.paths.length === 0)) {
      setErrorMsg('请先拖入或选择参考漫画文件（PDF / MOBI / CBZ / EPUB / 图片）。');
      return;
    }

    setSubmitting(true);
    try {
      const payload: Record<string, unknown> & RedrawOptions = {
        mode,
        title: title.trim() || (mode === 'novel2manga' ? '小说漫改新作' : '漫画重绘新作'),
        pages,
        style: styleId,
        ...(selectedStyleTemplateId ? { style_template_id: selectedStyleTemplateId } : {}),
        enable_pop_out: enablePopOut,
        bg_focus_strength: bgFocusStrength,
        style_overrides: {
          enable_pop_out: enablePopOut,
          bg_focus_strength: bgFocusStrength,
        },
        provider,
        architecture: provider === 'comfyui' ? architecture : provider,
        ...(provider === 'comfyui' && recommendation?.architecture === architecture && {
          clip_name: recommendation.clip_name, vae_name: recommendation.vae_name,
        }),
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
        workflow_gates: {
          auto_approve: hilAutoApprove,
          pause_at_gates: hilAutoApprove ? [] : pauseGates,
          confirmed_gates: ['gate_1_scope', 'gate_2_style_model_lora'],
        },
      };

      if (mode === 'novel2manga') {
        if (novelInfo) {
          payload.source_path = novelInfo.path;
          Object.assign(payload, selectedChapters(chapter, chapterEnd));
        } else {
          payload.story = storyText.trim();
        }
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
        payload.panels_per_page = panelsPerPage;
        payload.pages = targetPages;
        if (styleRefPaths.length > 0) payload.style_reference_paths = styleRefPaths;
      }

      if (provider === 'external_api') {
        payload.api_type = apiType;
        payload.protocol = apiProtocol;
        if (apiBaseUrl.trim()) payload.base_url = apiBaseUrl.trim();
        if (apiKey.trim()) payload.api_key = apiKey.trim();
      }

      const job = await studioApi.startJob(payload);
      onJobStarted(job);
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
                  <label className="text-[12px] font-semibold text-studio-secondary block mb-1">
                    {mode === 'manga2manga' ? '目标页数（自动）' : '页数 (1–20)'}
                  </label>
                  <input
                    readOnly={mode === 'manga2manga'}
                    type="number"
                    min={1}
                    max={mode === 'novel2manga' ? 20 : undefined}
                    value={mode === 'manga2manga' ? targetPages || '' : pages}
                    onChange={(e) => setPages(Math.max(1, Math.min(20, parseInt(e.target.value, 10) || 2)))}
                    className="studio-input w-full h-9 px-3 text-xs font-mono"
                  />
                </div>
              </div>

              {/* Tactile Drag-and-Drop Dropzone */}
              <input
                ref={novelFileRef}
                data-testid="wizard-novel-file"
                type="file"
                accept=".txt,.md"
                className="hidden"
                onChange={(e) => { void handleNovelUpload(e.target.files); e.target.value = ''; }}
              />
              <input
                ref={comicFileRef}
                data-testid="wizard-comic-file"
                type="file"
                multiple
                accept=".pdf,.mobi,.cbz,.epub,.zip,.png,.jpg,.jpeg,.webp"
                className="hidden"
                onChange={(e) => { void handleComicUpload(Array.from(e.target.files || [])); e.target.value = ''; }}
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
                  {uploading || readingNovel ? (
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
                        <div className="grid grid-cols-2 gap-2">
                          <select
                            aria-label="起始章节"
                            data-testid="wizard-chapter-start"
                            value={chapter}
                            onChange={(e) => {
                              const start = e.target.value;
                              void readNovel(async () => novelInfo, novelOrigin, { start, end: start });
                            }}
                            className="studio-select w-full h-9 px-2 text-[13px]"
                          >
                            <option value="">全文自动截取前段</option>
                            {novelInfo.chapters.map((ch) => (
                              <option key={ch.index} value={ch.index}>第 {ch.number} 章 · {ch.title}</option>
                            ))}
                          </select>
                          <select
                            aria-label="结束章节"
                            data-testid="wizard-chapter-end"
                            value={chapterEnd}
                            disabled={!chapter}
                            onChange={(e) => void readNovel(async () => novelInfo, novelOrigin, {
                              start: chapter, end: e.target.value,
                            })}
                            className="studio-select w-full h-9 px-2 text-[13px]"
                          >
                            {!chapter && <option value="">自动截取</option>}
                            {novelInfo.chapters.filter((ch) => ch.index >= Number(chapter)).map((ch) => (
                              <option key={ch.index} value={ch.index}>至第 {ch.number} 章 · {ch.title}</option>
                            ))}
                          </select>
                        </div>
                      )}
                    </div>
                  )}

                  <div>
                    <label className="text-[11px] font-medium text-studio-secondary block mb-1">
                      {novelInfo ? '生效正文（最多 6,000 字，编辑后改用手动输入）' : '直接输入或粘贴小说 / 剧本片段'}
                    </label>
                    <textarea
                      rows={4}
                      data-testid="wizard-story-textarea"
                      value={storyText}
                      onChange={(e) => setDirectStory(e.target.value)}
                      placeholder="雨夜的站台上，林晓握紧了怀中的旧怀表。「我们一定还会再见的！」她轻声说道…"
                      className="studio-input w-full p-2.5 text-[13px] leading-relaxed resize-y"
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
                  <section className="rounded-xl bg-studio-surface/80 border border-studio-border p-3 space-y-2 text-[13px]">
                    <label className="flex items-center justify-between gap-2 font-medium text-studio-text">
                      分格排版
                      <select data-testid="wizard-redraw-layout-mode" value={layoutMode}
                        onChange={(e) => setLayoutMode(e.target.value as RedrawLayoutMode)}
                        className="studio-select h-9 px-2 min-w-0">
                        <option value="preserve">保留原分格</option>
                        <option value="repanel">多帧重排拼页</option>
                        <option value="recompose">电影感斜切重构</option>
                      </select>
                    </label>
                    <p className="text-studio-secondary">
                      {layoutMode === 'preserve' ? '一张源图对应一页，沿用原有分格。'
                        : layoutMode === 'repanel' ? '按素材顺序拼页，每张源图占一格。' : '按素材顺序拼页，以斜切分格强化镜头动势。'}
                    </p>
                    {layoutMode !== 'preserve' && (
                      <div role="group" aria-label="每页格数" data-testid="wizard-panels-per-page" className="flex items-center gap-2">
                        每页格数
                        {[2, 3, 4, 5].map((count) => (
                          <button key={count} type="button" aria-pressed={panelsPerPage === count}
                            className={`flex-1 h-9 rounded-lg border font-semibold ${panelsPerPage === count
                              ? 'studio-badge-indigo' : 'border-studio-border hover:bg-studio-hover text-studio-text'}`}
                            onClick={() => setPanelsPerPage(count)}>{count}</button>
                        ))}
                      </div>
                    )}
                    {sourceCount > 0 && (
                      <div data-testid="wizard-page-mapping" role="status" className="rounded-lg studio-badge-indigo px-3 py-2 font-semibold">
                        {sourceCount} {looseImages ? '张源图' : '页原书'} → {targetPages} 页
                        {layoutMode === 'preserve' ? '（保留原分格）' : ` · ${panelsPerPage} 格/页`}
                        {layoutMode !== 'preserve' && sourceCount % panelsPerPage > 0 && `（末页 ${sourceCount % panelsPerPage} 格）`}
                      </div>
                    )}
                    {layoutMode === 'preserve' && looseImages && sourceCount > 1 && (
                      <div className="text-studio-secondary">
                        多张散图若为连续单帧，建议拼成 {Math.ceil(sourceCount / panelsPerPage)} 页
                        <div className="flex gap-3 mt-1">
                          <button type="button" data-testid="wizard-suggest-repanel" onClick={() => setLayoutMode('repanel')}
                            className="studio-accent-text font-semibold hover:underline py-1">多帧重排拼页</button>
                          <button type="button" onClick={() => setLayoutMode('recompose')}
                            className="studio-accent-text font-semibold hover:underline py-1">电影感斜切重构</button>
                        </div>
                      </div>
                    )}
                  </section>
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
                          <span className="text-studio-muted font-medium">素材范围：</span>
                          <input
                            type="number"
                            data-testid="wizard-comic-page-start"
                            min={1}
                            max={Math.max(1, comicInfo.page_count)}
                            value={comicPageStart}
                            onChange={(e) => {
                              const nextS = Math.max(
                                1,
                                Math.min(comicInfo.page_count || 1, Math.trunc(Number(e.target.value)) || 1),
                              );
                              setComicPageStart(nextS);
                              if (nextS > comicPageEnd) setComicPageEnd(nextS);
                              setThumbWindowStart(nextS);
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
                                Math.min(comicInfo.page_count || 1, Math.trunc(Number(e.target.value)) || comicPageStart),
                              );
                              setComicPageEnd(nextE);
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
                                      setRangePickTarget('end');
                                    } else {
                                      if (pg < comicPageStart) {
                                        setComicPageStart(pg);
                                      } else {
                                        setComicPageEnd(pg);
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
                            ? '忠实原画'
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
                        }}
                        className="studio-range w-full"
                      />
                      <div className="flex items-center justify-between text-[10px] text-studio-muted">
                        <span>← 导演重构 (动态大格)</span>
                        <span>忠实分格 (1:1还原) →</span>
                      </div>
                    </div>

                    {!isEasy && (backends?.redraw_modes?.length || 0) > 0 && (
                      <div className="pt-1.5 border-t border-studio-border">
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
                    setSelectedStyleTemplateId(
                      styleTemplates.some((t) => t.id === pr.id) ? pr.id : '',
                    );
                    setStyleId(pr.style_preset);
                    if (!recommendation && !engineChosen.current && provider === 'comfyui' && pr.generation_defaults?.architecture) {
                      configureEngine(pr.generation_defaults.architecture as ComfyArchitecture, pr.generation_defaults.model);
                    }
                    if (typeof pr.style_overrides?.enable_pop_out === 'boolean') {
                      setEnablePopOut(pr.style_overrides.enable_pop_out);
                    }
                  }}
                />

                {/* R9: Full 12+ Mainstream & Custom Style Templates Picker */}
                {styleTemplates.length > 0 && (
                  <div
                    data-testid="wizard-style-templates-section"
                    className="pt-3 border-t border-studio-border/70 space-y-2"
                  >
                    <div className="flex items-center justify-between gap-2 flex-wrap">
                      <span className="text-[11px] font-semibold text-studio-text flex items-center gap-1.5">
                        <Palette className="w-3.5 h-3.5 text-violet-500" />
                        <span>全主流漫风 & 自定义画风模板 ({styleTemplates.length} 套)</span>
                      </span>
                      {onOpenStyleTemplates && (
                        <button
                          type="button"
                          data-testid="wizard-open-style-templates-btn"
                          onClick={() =>
                            onOpenStyleTemplates({
                              initialTemplateId: selectedStyleTemplateId || null,
                              action: 'browse',
                            })
                          }
                          className="text-[11px] font-medium studio-accent-text hover:underline"
                        >
                          管理 / 新建画风模板
                        </button>
                      )}
                    </div>

                    <div className="flex flex-wrap gap-1">
                      {(['all', 'jp_bw', 'full_color_webtoon', 'guofeng_watercolor', 'western_euro', 'scifi_dark', 'fantasy_cute', 'custom'] as const)
                        .filter((cid) =>
                          cid === 'all' ||
                          (cid === 'custom'
                            ? styleTemplates.some((t) => !t.is_builtin)
                            : styleTemplates.some((t) => t.category === cid)),
                        )
                        .map((cid) => {
                          const active = wizardStyleCat === cid;
                          return (
                            <button
                              key={cid}
                              type="button"
                              data-testid={`wizard-style-cat-${cid}`}
                              onClick={() => setWizardStyleCat(cid)}
                              className={`h-6 px-2 rounded-md text-[10px] font-medium border transition ${
                                active
                                  ? 'studio-badge-indigo border-indigo-500/50 font-semibold'
                                  : 'bg-studio-panel hover:bg-studio-hover border-studio-border text-studio-secondary'
                              }`}
                            >
                              {STYLE_CATEGORY_LABELS[cid] || cid}
                            </button>
                          );
                        })}
                    </div>

                    <div className="grid grid-cols-2 sm:grid-cols-3 gap-1.5 max-h-40 overflow-y-auto studio-scroll pr-0.5">
                      {styleTemplates
                        .filter((t) =>
                          wizardStyleCat === 'all'
                            ? true
                            : wizardStyleCat === 'custom'
                              ? !t.is_builtin
                              : t.category === wizardStyleCat,
                        )
                        .map((tpl) => {
                          const active = selectedStyleTemplateId === tpl.id;
                          return (
                            <button
                              key={tpl.id}
                              type="button"
                              data-testid={`wizard-style-tpl-${tpl.id}`}
                              aria-pressed={active}
                              onClick={() => {
                                setSelectedStyleTemplateId(tpl.id);
                                setSelectedProPresetId(tpl.id);
                                setStyleId(tpl.base_style_preset || 'full_color_anime');
                                if (typeof tpl.enable_pop_out === 'boolean') {
                                  setEnablePopOut(tpl.enable_pop_out);
                                }
                                if (provider === 'comfyui' && tpl.architecture) {
                                  const nextArch = tpl.architecture as ComfyArchitecture;
                                  engineChosen.current = true;
                                  const preferredModel =
                                    nextArch === recommendation?.architecture && recommendation.model
                                      ? recommendation.model
                                      : availableModels.find((m) =>
                                          m.toLowerCase().includes((tpl.model || '').toLowerCase()),
                                        ) || tpl.model;
                                  configureEngine(nextArch, preferredModel);
                                  if (typeof tpl.steps === 'number') setSteps(tpl.steps);
                                  if (typeof tpl.cfg === 'number') setCfg(tpl.cfg);
                                  if (tpl.sampler_name) setSamplerName(tpl.sampler_name);
                                  if (tpl.scheduler) setScheduler(tpl.scheduler);
                                  // Mount matching local LoRAs from template
                                  const matchedLoras: LoraBinding[] = [];
                                  for (const tl of tpl.loras || []) {
                                    if (tl.enabled === false) continue;
                                    const stem = tl.name
                                      .replace(/\\/g, '/')
                                      .split('/')
                                      .pop()
                                      ?.replace(/\.safetensors$/i, '')
                                      .toLowerCase();
                                    const hit = availableLoras.find(
                                      (al) =>
                                        al.name.toLowerCase() === tl.name.toLowerCase() ||
                                        (stem && al.name.toLowerCase().includes(stem)),
                                    );
                                    if (hit) {
                                      matchedLoras.push({
                                        name: hit.name,
                                        strength: Number(tl.strength ?? 0.4),
                                        enabled: true,
                                        ...(tl.trigger ? { trigger: tl.trigger } : {}),
                                      });
                                    }
                                  }
                                  setLoras(matchedLoras);
                                }
                              }}
                              className={`p-2 rounded-lg border text-left transition flex flex-col gap-1 ${
                                active
                                  ? 'studio-badge-indigo ring-1 ring-indigo-500/45'
                                  : 'bg-studio-panel/85 hover:bg-studio-hover border-studio-border'
                              }`}
                            >
                              <div className="flex items-center justify-between gap-1">
                                <span className="text-[11px] font-semibold text-studio-text truncate">
                                  {tpl.name}
                                </span>
                                {!tpl.is_builtin && (
                                  <span className="px-1 py-0.2 rounded studio-badge-emerald text-[8.5px] shrink-0">
                                    自定义
                                  </span>
                                )}
                              </div>
                              <div className="flex items-center justify-between gap-1">
                                <span className="text-[9.5px] font-mono text-studio-muted truncate">
                                  {tpl.architecture === 'moss_image'
                                    ? 'MOSS'
                                    : tpl.architecture === 'anima'
                                      ? 'Anima'
                                      : tpl.architecture.toUpperCase()}
                                  {tpl.loras?.length ? ` · ${tpl.loras.length}LoRA` : ''}
                                </span>
                                <div className="flex items-center gap-0.5 shrink-0">
                                  {(tpl.palette || []).slice(0, 3).map((hex, i) => (
                                    <span
                                      key={i}
                                      className="w-2 h-2 rounded-full border border-black/20"
                                      style={{ backgroundColor: hex }}
                                    />
                                  ))}
                                </div>
                              </div>
                            </button>
                          );
                        })}
                    </div>
                  </div>
                )}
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

              {provider === 'comfyui' && recommendation && (
                <div data-testid="wizard-engine-recommendation" className="text-[13px] leading-5 space-y-1">
                  <div className="flex items-center gap-2 text-studio-text font-semibold">
                    <span className="studio-badge-indigo rounded-md px-2 py-0.5">推荐</span>
                    {recommendation.architecture === 'moss_image' ? 'MOSS-Image' : 'Anima'}
                    {architecture !== recommendation.architecture && <span>· 当前使用 {architecture}</span>}
                  </div>
                  <p className="text-studio-secondary">{recommendation.reason}</p>
                  <p className="truncate text-studio-secondary" title={model}>当前模型 · {model}</p>
                </div>
              )}

              {/* R7 Pre-Flight Confirmation Summary + Human-in-the-Loop (HIL) Confirmation Gates */}
              {(() => {
                const presetCatalog = proPresets.length > 0 ? proPresets : BUILTIN_PRO_STYLE_PRESETS;
                const activeProPreset =
                  presetCatalog.find((p) => p.id === selectedProPresetId) ||
                  presetCatalog.find((p) => p.style_preset === styleId) ||
                  null;
                const activeStyleTpl =
                  (selectedStyleTemplateId && styleTemplates.find((t) => t.id === selectedStyleTemplateId)) || null;
                const activeStyleObj = styles.find((s) => s.id === styleId);
                const activeStyleLabel =
                  activeStyleTpl?.name ||
                  activeProPreset?.name ||
                  (activeStyleObj ? STYLE_TITLE_OVERRIDES[activeStyleObj.id] || activeStyleObj.name.split(' (')[0] : styleId);
                const activeRedrawMeta = COMMERCIAL_REDRAW_MODES.find((r) => r.id === redrawMode);
                const archDisplay =
                  provider === 'external_api'
                    ? `外部 API (${apiType === 'nano_banana' ? 'Gemini / Nano Banana' : 'OpenAI 兼容'})`
                    : architecture === 'moss_image'
                      ? 'MOSS-Image'
                      : architecture === 'anima'
                        ? 'Anima DiT'
                        : architecture.toUpperCase();
                const shortModel = model.replace(/\.(safetensors|ckpt|gguf)$/i, '');
                const FONT_ZH: Record<string, string> = {
                  chill_round: '寒蝉半圆体',
                  lxgw_wenkai: '霞鹜文楷',
                  smiley_sans: '得意黑',
                  noto_serif_sc: '思源宋体',
                  noto_sans_sc: '思源黑体',
                };
                const lf = activeProPreset?.lettering_fonts;
                const fontSummary = lf
                  ? [lf.speech_font, lf.narration_font, lf.sfx_font]
                      .filter(Boolean)
                      .map((f) => FONT_ZH[String(f)] || String(f))
                      .filter((v, i, arr) => arr.indexOf(v) === i)
                      .join(' · ')
                  : '寒蝉半圆体 · 霞鹜文楷 · 得意黑';
                const activeLoras = loras.filter((l) => l.enabled !== false);
                const modeGenreRecs = genreRecommendations.filter((g) => {
                  if (mode === 'manga2manga') {
                    return g.mode === 'manga2manga' || Boolean(g.redraw_mode);
                  }
                  return !g.mode || g.mode === 'novel2manga';
                });
                const activeGenreRec =
                  modeGenreRecs.find((g) => g.genre_id === selectedGenreId) || modeGenreRecs[0] || null;

                const applyGenreRecommendation = (rec: GenreRecommendationItem) => {
                  setSelectedGenreId(rec.genre_id);
                  const matchedPreset = presetCatalog.find(
                    (p) => p.id === rec.recommended_preset || p.style_preset === rec.style_preset,
                  );
                  if (matchedPreset) {
                    setSelectedProPresetId(matchedPreset.id);
                    setStyleId(rec.style_preset || matchedPreset.style_preset);
                    if (typeof matchedPreset.style_overrides?.enable_pop_out === 'boolean') {
                      setEnablePopOut(matchedPreset.style_overrides.enable_pop_out);
                    }
                  } else if (rec.style_preset) {
                    setStyleId(rec.style_preset);
                  }
                  const matchedRedrawId =
                    rec.redraw_mode ||
                    (COMMERCIAL_REDRAW_MODES.some((r) => r.id === rec.recommended_preset)
                      ? rec.recommended_preset
                      : undefined);
                  if (mode === 'manga2manga' && matchedRedrawId) {
                    setRedrawMode(matchedRedrawId);
                    const rm = COMMERCIAL_REDRAW_MODES.find((r) => r.id === matchedRedrawId);
                    if (rm) setRedrawFidelity(rm.fidelityDefault);
                  }
                  if (provider === 'comfyui' && rec.architecture) {
                    const arch = rec.architecture as ComfyArchitecture;
                    engineChosen.current = true;
                    const preferredModel =
                      arch === recommendation?.architecture && recommendation.model
                        ? recommendation.model
                        : availableModels.find((m) => m.toLowerCase().includes((rec.model || '').toLowerCase())) ||
                          rec.model ||
                          undefined;
                    configureEngine(arch, preferredModel);
                    // Auto-mount any recommended LoRAs that exist locally in ComfyUI
                    if (Array.isArray(rec.loras)) {
                      const matchedLoras: LoraBinding[] = [];
                      for (const rl of rec.loras) {
                        const needle = String(rl.name || '').toLowerCase().replace(/\.safetensors$/i, '');
                        const hit = availableLoras.find(
                          (al) =>
                            al.name.toLowerCase().includes(needle) ||
                            al.display_name.toLowerCase().includes(needle),
                        );
                        if (hit) {
                          matchedLoras.push({
                            name: hit.name,
                            strength: Number(rl.weight ?? rl.strength ?? 0.38),
                            enabled: true,
                          });
                        }
                      }
                      if (matchedLoras.length > 0 || rec.loras.length === 0) {
                        setLoras(matchedLoras);
                      }
                    }
                  }
                };

                const toggleGate = (gateId: WorkflowGateId) => {
                  setGatesTouched(true);
                  setPauseGates((prev) =>
                    prev.includes(gateId) ? prev.filter((g) => g !== gateId) : [...prev, gateId],
                  );
                };

                const altChoiceText =
                  typeof activeGenreRec?.alternative_choice === 'string'
                    ? activeGenreRec.alternative_choice
                    : activeGenreRec?.alternative_choice?.summary ||
                      activeGenreRec?.alternative_choice?.label ||
                      '';
                const examplesText = Array.isArray(activeGenreRec?.best_for_examples)
                  ? activeGenreRec.best_for_examples.join(' · ')
                  : String(activeGenreRec?.best_for_examples || '');

                return (
                  <section
                    data-testid="wizard-hil-gates-section"
                    className="rounded-xl bg-studio-surface/85 border border-studio-borderStrong p-3.5 space-y-3"
                  >
                    <div className="flex items-center justify-between gap-2 flex-wrap">
                      <div className="flex items-center gap-1.5 text-xs font-semibold text-studio-text">
                        <ShieldCheck className="w-4 h-4 text-indigo-500" />
                        <span>事前确认清单（题材推荐 · 创作闸口）</span>
                      </div>
                      <div className="flex items-center gap-2.5">
                        {onOpenAiBridge && (
                          <button
                            type="button"
                            data-testid="wizard-open-agent-template-btn"
                            onClick={onOpenAiBridge}
                            className="text-[11px] font-medium studio-emerald-text hover:underline"
                          >
                            复制 Agent 模板
                          </button>
                        )}
                        <button
                          type="button"
                          data-testid="wizard-preflight-tweak-btn"
                          onClick={() => setEasyAdvancedOpen(true)}
                          className="text-[11px] font-medium studio-accent-text hover:underline"
                        >
                          调整模型 / LoRA / 画风
                        </button>
                      </div>
                    </div>

                    {/* R7 Consultative Genre -> Model / LoRA / Style Recommendation Chips */}
                    {modeGenreRecs.length > 0 && (
                      <div className="space-y-2">
                        <div className="flex items-center justify-between gap-2 text-[11px]">
                          <span className="font-semibold text-studio-secondary">
                            按题材智能推荐（1 键匹配模型 · LoRA · 画风）
                          </span>
                          <span className="text-[10px] text-studio-muted">点击题材即可套用并查看效果示例</span>
                        </div>
                        <div data-testid="wizard-genre-reco-bar" className="flex flex-wrap gap-1.5">
                          {modeGenreRecs.map((rec) => {
                            const selected = activeGenreRec?.genre_id === rec.genre_id;
                            return (
                              <button
                                key={rec.genre_id}
                                type="button"
                                data-testid={`wizard-genre-chip-${rec.genre_id}`}
                                aria-pressed={selected}
                                onClick={() => applyGenreRecommendation(rec)}
                                className={`h-7 px-2.5 rounded-lg text-[11px] font-medium border transition ${
                                  selected
                                    ? 'studio-badge-indigo border-indigo-500/50 font-semibold'
                                    : 'bg-studio-panel hover:bg-studio-hover border-studio-border text-studio-secondary hover:text-studio-text'
                                }`}
                              >
                                {rec.label}
                              </button>
                            );
                          })}
                        </div>

                        {activeGenreRec && (
                          <div
                            data-testid="wizard-genre-reco-card"
                            className="rounded-lg bg-indigo-500/5 border border-indigo-500/25 p-2.5 space-y-1.5 text-[11px]"
                          >
                            <div className="flex items-center justify-between gap-2 flex-wrap">
                              <span className="font-semibold text-studio-text">
                                推荐理由 · {activeGenreRec.label}
                              </span>
                              <span className="text-[10px] font-mono studio-accent-text">
                                {String(activeGenreRec.architecture).toUpperCase()} · {activeGenreRec.recommended_preset}
                              </span>
                            </div>
                            <p className="text-studio-text leading-relaxed">
                              <span className="font-semibold studio-accent-text">预期画面效果：</span>
                              {activeGenreRec.expected_visual_effect}
                            </p>
                            {activeGenreRec.loras && activeGenreRec.loras.length > 0 && (
                              <div className="space-y-0.5">
                                <div className="text-[10.5px] font-semibold text-studio-secondary">
                                  推荐 LoRA 与作用：
                                </div>
                                {activeGenreRec.loras.map((rl, idx) => {
                                  const needle = String(rl.name || '').toLowerCase().replace(/\.safetensors$/i, '');
                                  const installed =
                                    rl.installed ??
                                    availableLoras.some(
                                      (al) =>
                                        al.name.toLowerCase().includes(needle) ||
                                        al.display_name.toLowerCase().includes(needle),
                                    );
                                  const w = rl.weight ?? rl.strength;
                                  return (
                                    <div key={`${rl.name}-${idx}`} className="flex items-center gap-1.5 flex-wrap text-[10.5px]">
                                      <span className="px-1.5 py-0.5 rounded bg-studio-panel border border-studio-border font-mono text-studio-text">
                                        {rl.name}
                                        {typeof w === 'number' ? ` × ${w}` : ''}
                                      </span>
                                      {installed && (
                                        <span className="px-1 py-0.2 rounded studio-badge-emerald text-[9.5px] font-semibold">
                                          已装
                                        </span>
                                      )}
                                      <span className="text-studio-secondary">{rl.reason || rl.role || ''}</span>
                                    </div>
                                  );
                                })}
                              </div>
                            )}
                            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-1 text-[10.5px] text-studio-secondary pt-0.5 border-t border-indigo-500/15">
                              {examplesText && (
                                <span className="truncate" title={examplesText}>
                                  <strong className="text-studio-text">适用示例：</strong>
                                  {examplesText}
                                </span>
                              )}
                              {altChoiceText && (
                                <span className="truncate" title={altChoiceText}>
                                  <strong className="text-studio-text">备选建议：</strong>
                                  {altChoiceText}
                                </span>
                              )}
                            </div>
                          </div>
                        )}
                      </div>
                    )}

                    {/* Gate 1+2 Pre-Flight Summary Card */}
                    <div
                      data-testid="wizard-preflight-summary"
                      className="rounded-lg bg-studio-panel border border-studio-border p-2.5 grid grid-cols-1 sm:grid-cols-2 gap-2 text-[11px]"
                    >
                      <div className="min-w-0">
                        <div className="text-[10px] text-studio-muted">画风预设{mode === 'manga2manga' ? ' & 重绘模式' : ''}</div>
                        <div className="font-semibold text-studio-text truncate" title={activeStyleLabel}>
                          {activeStyleLabel}
                          {mode === 'manga2manga' && activeRedrawMeta
                            ? ` · ${activeRedrawMeta.title} (${redrawFidelity}%)`
                            : ''}
                        </div>
                      </div>
                      <div className="min-w-0">
                        <div className="text-[10px] text-studio-muted">基模架构 & 主模型</div>
                        <div className="font-mono font-semibold text-studio-text truncate" title={`${archDisplay} · ${shortModel}`}>
                          {archDisplay} · {shortModel}
                        </div>
                      </div>
                      <div className="min-w-0">
                        <div className="text-[10px] text-studio-muted">LoRA 组合与权重</div>
                        <div className="font-mono text-studio-secondary truncate">
                          {activeLoras.length > 0
                            ? activeLoras
                                .map(
                                  (l) =>
                                    `${l.name.replace(/\\/g, '/').split('/').pop()?.replace(/\.safetensors$/i, '')}×${l.strength}`,
                                )
                                .join(' + ')
                            : '默认内置配方（可点右上角挂载）'}
                        </div>
                      </div>
                      <div className="min-w-0">
                        <div className="text-[10px] text-studio-muted">商用字体套件</div>
                        <div className="text-studio-secondary truncate" title={fontSummary}>
                          {fontSummary}
                        </div>
                      </div>
                    </div>

                    {/* Execution Policy Mode Toggle */}
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                      <button
                        type="button"
                        data-testid="wizard-gate-mode-confirm"
                        aria-pressed={!hilAutoApprove}
                        onClick={() => setHilAutoApprove(false)}
                        className={`px-3 py-2 rounded-lg border text-left transition ${
                          !hilAutoApprove
                            ? 'studio-badge-indigo ring-1 ring-indigo-500/40'
                            : 'bg-studio-panel hover:bg-studio-hover border-studio-border text-studio-secondary'
                        }`}
                      >
                        <div className="text-[11.5px] font-semibold leading-tight">
                          关键节点暂停确认（推荐）
                        </div>
                        <div className="text-[10px] opacity-80 mt-0.5">
                          在勾选节点暂停核对，确认满意后再继续烧卡
                        </div>
                      </button>
                      <button
                        type="button"
                        data-testid="wizard-gate-mode-auto"
                        aria-pressed={hilAutoApprove}
                        onClick={() => setHilAutoApprove(true)}
                        className={`px-3 py-2 rounded-lg border text-left transition ${
                          hilAutoApprove
                            ? 'studio-badge-emerald ring-1 ring-emerald-500/40'
                            : 'bg-studio-panel hover:bg-studio-hover border-studio-border text-studio-secondary'
                        }`}
                      >
                        <div className="text-[11.5px] font-semibold leading-tight">
                          无需确认 · 全自动一键直出
                        </div>
                        <div className="text-[10px] opacity-80 mt-0.5">
                          跳过中间人工暂停，直出 + 自动 90+ 质量闸口自愈
                        </div>
                      </button>
                    </div>

                    {/* Interactive Gate Checkboxes */}
                    {!hilAutoApprove && (
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 pt-0.5">
                        {PAUSABLE_GATE_IDS.map((gateId) => {
                          const meta = WORKFLOW_GATE_META[gateId];
                          const checked = pauseGates.includes(gateId);
                          const isRedrawSkip = mode === 'manga2manga' && gateId === 'gate_5_storyboard';
                          const pillText =
                            gateId === 'gate_6_page1_anchor'
                              ? effectivePagesCount >= 6
                                ? '长篇推荐'
                                : '≥6页自动勾选'
                              : mode === 'novel2manga'
                                ? gateId === 'gate_3_bible' || gateId === 'gate_4_references'
                                  ? '必选推荐'
                                  : '可选'
                                : isRedrawSkip
                                  ? '重绘可跳过'
                                  : '重绘可选';
                          return (
                            <label
                              key={gateId}
                              className={`flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg border text-[11px] cursor-pointer transition ${
                                checked
                                  ? 'bg-indigo-500/10 border-indigo-500/50 text-studio-text'
                                  : 'bg-studio-panel/70 border-studio-border text-studio-secondary hover:border-studio-borderStrong'
                              } ${isRedrawSkip ? 'opacity-65' : ''}`}
                            >
                              <span className="flex items-center gap-1.5 min-w-0">
                                <input
                                  type="checkbox"
                                  data-testid={`wizard-gate-checkbox-${gateId}`}
                                  checked={checked}
                                  onChange={() => toggleGate(gateId)}
                                  className="w-3.5 h-3.5 accent-indigo-500 rounded shrink-0"
                                />
                                <span className="font-medium truncate">{meta?.shortLabel || gateId}</span>
                              </span>
                              <span className="text-[9.5px] px-1.5 py-0.5 rounded studio-badge-neutral shrink-0">
                                {pillText}
                              </span>
                            </label>
                          );
                        })}
                      </div>
                    )}
                  </section>
                );
              })()}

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
                            engineChosen.current = true;
                            configureEngine(nextArch, nextArch === recommendation?.architecture ? recommendation.model : undefined);
                          }}
                          className="studio-select w-full h-8 px-2 text-xs"
                        >
                          {architectures.map((arch) => (
                            <option key={arch.id} value={arch.id}>
                              {arch.label}{arch.id === recommendation?.architecture ? ' · 推荐' : ''}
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
                            onChange={(e) => { engineChosen.current = true; setModel(e.target.value); }}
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
                            onChange={(e) => { engineChosen.current = true; setModel(e.target.value); }}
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
          <div className="sticky bottom-0 pointer-events-none h-7 -mx-5 -mb-5 bg-gradient-to-t from-studio-panel via-studio-panel/80 to-transparent flex items-end justify-center pb-0.5">
            <span className="text-[10px] text-studio-muted/85 tracking-wide">↓ 向下滚动查看更多引擎与重绘模式选项</span>
          </div>
        </div>

        {/* Footer */}
        <div className="py-3 px-5 border-t border-studio-border flex flex-col sm:flex-row sm:items-center justify-between gap-3 shrink-0 bg-studio-panel">
          {mode === 'novel2manga' ? (
            <div className="flex items-center gap-2.5 flex-wrap">
              <StoryPreview story={storyText} source={storySource} pending={readingNovel} />
              <span
                data-testid="wizard-eta-badge"
                className="px-2 py-0.5 rounded-full studio-badge-neutral text-[11px] font-mono tabular-nums"
              >
                预计约 {Math.max(1, Math.round(pages * 2.2))}–{Math.max(2, Math.round(pages * 3.5))} 分钟
              </span>
            </div>
          ) : (
            <div className="flex items-center gap-2.5 flex-wrap">
              <span className="text-[13px] text-studio-secondary">
                {sourceCount ? `已选 ${sourceCount} 张源图 → ${targetPages} 页 · ${layoutMode === 'preserve' ? '保留原分格' : panelsPerPage + ' 格/页'}` : '选择素材后可预览拼页结果'}
              </span>
              {targetPages > 0 && (
                <span
                  data-testid="wizard-eta-badge"
                  className="px-2 py-0.5 rounded-full studio-badge-amber text-[11px] font-mono tabular-nums"
                >
                  预计约 {Math.max(1, Math.round(targetPages * 2.0))}–{Math.max(2, Math.round(targetPages * 3.2))} 分钟
                </span>
              )}
            </div>
          )}
          <div className="flex items-center gap-2 shrink-0 self-end sm:self-auto">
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
              disabled={submitting || uploading || (mode === 'novel2manga' && (readingNovel || (novelInfo !== null && !storyText.trim())))}
              onClick={() => void handleSubmit()}
              className="spatial-cta-energy h-9 px-5 rounded-lg bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 text-white text-[14px] font-semibold flex items-center gap-1.5 shadow-sm disabled:opacity-50 active:scale-[0.985] transition"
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
