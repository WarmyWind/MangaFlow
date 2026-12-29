import { SceneSaveQueue } from './utils/sceneSync';
import { confirmLanguageUse } from './utils/languageQuality';
import { isActiveGeneration } from './utils/formatters';
import React, { useCallback, useEffect, useRef, useState } from 'react';
import { AlertTriangle, CheckCircle2, FolderPlus, Loader2, Sparkles, X } from 'lucide-react';
import { getDesktopInfoSafe, hasDesktopBridge, studioApi } from './api/client';
import {
  ensureFontSpecLoaded,
  loadStudioFontsCatalog,
  resolveCanvasFontFamily,
} from './utils/studioFonts';
import { useStudioWs } from './hooks/useStudioWs';
import { useGlobalSpatialOptics } from './hooks/usePointerGlow';
import { StudioErrorBoundary } from './components/ErrorBoundary';
import { TopBar } from './components/TopBar';
import { LeftToolRail } from './components/LeftToolRail';
import { LeftPagesDrawer } from './components/LeftPagesDrawer';
import { MangaCanvas, type MangaCanvasHandle } from './components/MangaCanvas';
import { CanvasFloatingBar } from './components/CanvasFloatingBar';
import { RightInspector, type InspectorTab } from './components/RightInspector';
import { GenerateWizardModal } from './components/GenerateWizardModal';
import { ProjectSettingsModal } from './components/ProjectSettingsModal';
import { ContinuePagesModal } from './components/ContinuePagesModal';
import { LiveProgressDrawer, type ProgressDrawerTab } from './components/LiveProgressDrawer';
import { InpaintModal } from './components/InpaintModal';
import { AiBridgeModal } from './components/AiBridgeModal';
import { LoraHubModal } from './components/LoraHubModal';
import { CharacterTemplatesModal } from './components/CharacterTemplatesModal';
import { ExportPublishModal } from './components/ExportPublishModal';
import { BeforeAfterCompareModal } from './components/BeforeAfterCompareModal';
import { ShortcutsModal } from './components/ShortcutsModal';
import { FilmstripWallModal } from './components/FilmstripWallModal';
import { MangaReaderModal } from './components/MangaReaderModal';
import { LocalizationModal } from './components/LocalizationModal';
import { CharacterPinboardDock } from './components/CharacterPinboardDock';
import { BubbleQuickToolbar } from './components/BubbleQuickToolbar';
import { LayoutDirectorPopover } from './components/LayoutDirectorPopover';
import { SourceCompareOverlay } from './components/SourceCompareOverlay';
import { CommandPaletteModal } from './components/CommandPaletteModal';
import { FALLBACK_SFX_STYLES } from './components/VisualJuiceStudioCard';
import { SpotlightTourOverlay } from './components/SpotlightTourOverlay';
import { PageQaHealthBar } from './components/VisualQaPanel';
import { PipelineWorkspace } from './components/pipeline/PipelineWorkspace';
import {
  AiDirectorOrb,
  DirectorTimelineStrip,
  SpatialZenPill,
  inferAtmosphereKind,
  normalizeLivingArchetype,
  playGlassTick,
  playLivingChime,
  playPageSwoosh,
} from './components/spatial2100';
import type {
  BackendCapabilities,
  BubbleKind,
  DaemonInfo,
  DesktopInfo,
  DirectorChipsCatalog,
  InpaintRunResult,
  InpaintTarget,
  JobState,
  LivingPanelEntry,
  LivingPanelPresetId,
  LocalizationLangCode,
  PageMoodId,
  PageScene,
  PageTemplateOption,
  PageVisualQaReport,
  PanelFxLayer,
  PanelGenerationParams,
  PanelVisualQaReport,
  PipelineStepId,
  ProStylePreset,
  ProjectDetail,
  ProjectLetteringFonts,
  ProjectSummary,
  ProjectVisualQaReport,
  SceneBubble,
  SceneSticker,
  SfxPresetsCatalog,
  StarterStoryItem,
  StudioFontItem,
  StudioMode,
  StudioTool,
  StudioWsEvent,
  StylePreset,
  StyleTemplate,
  ThemeMode,
  VisualQaRepairComparison,
  WorkspaceMode,
  WorkspaceSource,
} from './types/studio';

interface HistoryEntry {
  label: string;
  origin: 'human' | 'ai';
  bubbles: SceneBubble[];
  stickers: SceneSticker[];
  panelImageOverrides: Record<string, string>;
  panelVersions: Record<string, number>;
}

interface ToastItem {
  id: number;
  kind: 'info' | 'success' | 'error';
  message: string;
}

function cloneBubbles(list: SceneBubble[]): SceneBubble[] {
  return list.map((b) => ({
    ...b,
    pos: [b.pos[0], b.pos[1]],
    tail_target: b.tail_target ? [b.tail_target[0], b.tail_target[1]] : null,
  }));
}

function cloneStickers(list?: SceneSticker[]): SceneSticker[] {
  return (list || []).map((s) => ({ ...s }));
}

function mergePanelParams(
  existing: PanelGenerationParams,
  incoming?: Partial<PanelGenerationParams> | null,
): PanelGenerationParams {
  if (!incoming) return existing;
  return {
    ...existing,
    ...incoming,
    loras: incoming.loras ?? existing.loras ?? [],
    references: incoming.references ?? existing.references ?? [],
    versions: incoming.versions ?? existing.versions ?? [],
    style_overrides: incoming.style_overrides ?? existing.style_overrides,
  };
}

function extractPanelVersionMap(sc: PageScene): Record<string, number> {
  const map: Record<string, number> = {};
  for (const p of sc.panels) {
    const gp = p.generation_params;
    const activeV =
      gp?.active_version ??
      (gp?.versions && gp.versions.length > 0 ? gp.versions[gp.versions.length - 1].version : undefined);
    if (typeof activeV === 'number' && activeV >= 1) {
      map[p.id] = activeV;
    }
  }
  return map;
}

const NAV_STORAGE_KEY = 'mangaflow_studio_nav_state';

interface StoredNavState {
  workspaceMode?: WorkspaceMode;
  studioMode?: StudioMode;
  projectId?: string;
  pipelineStep?: PipelineStepId;
}

function readStoredNavState(): StoredNavState {
  try {
    const raw = window.localStorage.getItem(NAV_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as StoredNavState;
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch {
    return {};
  }
}

function writeStoredNavState(patch: StoredNavState): void {
  try {
    const cur = readStoredNavState();
    window.localStorage.setItem(NAV_STORAGE_KEY, JSON.stringify({ ...cur, ...patch }));
  } catch {
    // ignore storage quota / private mode
  }
}

const BUBBLE_KIND_LABEL_ZH: Record<BubbleKind, string> = {
  speech: '对白气泡',
  shout: '呐喊气泡',
  thought: '内心气泡',
  whisper: '低语气泡',
  narration: '旁白方框',
  system_ui: '系统面板',
  sfx: '拟声词',
  title: '标题字',
};

const StudioWorkspace: React.FC = () => {
  const initialNav = useRef<StoredNavState>(readStoredNavState());

  // Core studio data
  const [bootstrapping, setBootstrapping] = useState(true);
  const [theme, setTheme] = useState<ThemeMode>('dark');
  const [daemon, setDaemon] = useState<DaemonInfo | null>(null);
  const [desktopInfo, setDesktopInfo] = useState<DesktopInfo | null>(null);
  const [backends, setBackends] = useState<BackendCapabilities | null>(null);
  const [styles, setStyles] = useState<StylePreset[]>([]);
  const [proPresets, setProPresets] = useState<ProStylePreset[]>([]);
  const [styleTemplates, setStyleTemplates] = useState<StyleTemplate[]>([]);
  const [starterStories, setStarterStories] = useState<StarterStoryItem[]>([]);
  const [wizardStarterStory, setWizardStarterStory] = useState<StarterStoryItem | null>(null);
  const [studioFonts, setStudioFonts] = useState<StudioFontItem[]>([]);
  const [defaultFonts, setDefaultFonts] = useState<{
    speech_font: string;
    narration_font: string;
    sfx_font: string;
  }>({ speech_font: 'chill_round', narration_font: 'lxgw_wenkai', sfx_font: 'smiley_sans' });
  const [fontsRevision, setFontsRevision] = useState<number>(0);
  const [workspaceSources, setWorkspaceSources] = useState<{
    novels: WorkspaceSource[];
    comics: WorkspaceSource[];
  }>({ novels: [], comics: [] });
  const [projects, setProjects] = useState<ProjectSummary[]>([]);

  // Active workspace state (persisted across reload! BB-QA-R1-11)
  const [activeProject, setActiveProject] = useState<ProjectDetail | null>(null);
  const [currentPage, setCurrentPage] = useState<number>(1);
  const [scene, setScene] = useState<PageScene | null>(null);
  const [panelImageOverrides, setPanelImageOverrides] = useState<Record<string, string>>({});
  const [selectedPanelId, setSelectedPanelId] = useState<string | null>(null);
  const [selectedBubbleId, setSelectedBubbleId] = useState<string | null>(null);
  const [selectedStickerId, setSelectedStickerId] = useState<string | null>(null);
  const [sfxCatalog, setSfxCatalog] = useState<SfxPresetsCatalog | null>(null);
  const [pageTemplates, setPageTemplates] = useState<PageTemplateOption[]>([]);
  const [directorChipsCatalog, setDirectorChipsCatalog] = useState<DirectorChipsCatalog | null>(null);
  const [layoutDirectorOpen, setLayoutDirectorOpen] = useState(false);
  const [swapSourcePanelId, setSwapSourcePanelId] = useState<string | null>(null);
  const [waveABusy, setWaveABusy] = useState(false);
  const waveAInFlightRef = useRef<number>(0);
  const suppressWaveAWsUntilRef = useRef<number>(0);
  const bubbleMutationSeqRef = useRef<number>(0);
  const [activeTool, setActiveTool] = useState<StudioTool>('select');
  const [workspaceMode, setWorkspaceModeState] = useState<WorkspaceMode>(
    initialNav.current.workspaceMode === 'pipeline' ? 'pipeline' : 'canvas',
  );
  const [studioMode, setStudioModeState] = useState<StudioMode>(
    initialNav.current.studioMode === 'pro' ? 'pro' : 'easy',
  );
  const [pipelineStep, setPipelineStepState] = useState<PipelineStepId>(
    initialNav.current.pipelineStep || 'source',
  );
  const [pipelineRefreshToken, setPipelineRefreshToken] = useState<number>(0);
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>('params');
  const [zoom, setZoom] = useState<number>(0.55);

  // Panels, Drawers & Modals
  const [pagesDrawerOpen, setPagesDrawerOpen] = useState(false);
  // Project 2100 global 60fps cursor spotlight & 3D tilt optics
  useGlobalSpatialOptics();

  const [wizardOpen, setWizardOpen] = useState(false);
  const [wizardInitialMode, setWizardInitialMode] = useState<'novel2manga' | 'manga2manga'>('novel2manga');
  const [commandPaletteOpen, setCommandPaletteOpen] = useState(false);
  const [zenMode, setZenMode] = useState(false);
  const [livingPanelsMap, setLivingPanelsMap] = useState<Record<string, LivingPanelEntry>>({});
  const [pageWaveformMap, setPageWaveformMap] = useState<Record<string, number[]>>({});
  const [projectSettingsOpen, setProjectSettingsOpen] = useState(false);
  const [projectSettingsMode, setProjectSettingsMode] = useState<'edit' | 'create'>('edit');
  const [quickNewOpen, setQuickNewOpen] = useState(false);
  const [quickNewTitle, setQuickNewTitle] = useState('');
  const [quickNewMode, setQuickNewMode] = useState<'novel2manga' | 'manga2manga'>('novel2manga');
  const [quickNewBusy, setQuickNewBusy] = useState(false);
  const [continueModalOpen, setContinueModalOpen] = useState(false);
  const [continueInitialTab, setContinueInitialTab] = useState<'continue' | 'regenerate'>('continue');
  const [continueRegenPages, setContinueRegenPages] = useState<number[]>([]);
  const [progressOpen, setProgressOpen] = useState(false);
  const [progressTab, setProgressTab] = useState<ProgressDrawerTab>('pages');
  const [aiBridgeOpen, setAiBridgeOpen] = useState(false);
  const [exportModalOpen, setExportModalOpen] = useState(false);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [filmstripOpen, setFilmstripOpen] = useState(false);
  const [readerOpen, setReaderOpen] = useState(false);
  const [localizationOpen, setLocalizationOpen] = useState(false);
  const [localizationInitLang, setLocalizationInitLang] = useState<LocalizationLangCode>('en');
  const [pinboardOpen, setPinboardOpen] = useState(false);
  const [sourceCompareOpen, setSourceCompareOpen] = useState(false);
  const [sourceCompareSnapshot, setSourceCompareSnapshot] = useState<string>('');
  const [spotlightTourOpen, setSpotlightTourOpen] = useState(false);

  useEffect(() => {
    setSourceCompareSnapshot('');
  }, [currentPage, activeProject?.id]);
  const [smartBubblesBusy, setSmartBubblesBusy] = useState(false);
  const [projectQaReport, setProjectQaReport] = useState<ProjectVisualQaReport | null>(null);
  const [charTemplatesOpen, setCharTemplatesOpen] = useState(false);
  const [charTemplatesInitialId, setCharTemplatesInitialId] = useState<string | null>(null);
  const [templateLibTab, setTemplateLibTab] = useState<'characters' | 'styles'>('characters');
  const [styleTemplateInitialId, setStyleTemplateInitialId] = useState<string | null>(null);
  const [styleTemplateInitialAction, setStyleTemplateInitialAction] = useState<
    'browse' | 'create' | 'save_from_project'
  >('browse');
  const openStyleTemplatesModal = useCallback(
    (opts?: {
      initialTemplateId?: string | null;
      action?: 'browse' | 'create' | 'save_from_project';
    }) => {
      setTemplateLibTab('styles');
      setStyleTemplateInitialId(opts?.initialTemplateId ?? null);
      setStyleTemplateInitialAction(opts?.action ?? 'browse');
      setCharTemplatesOpen(true);
    },
    [],
  );
  const [loraHubCtx, setLoraHubCtx] = useState<{
    target: 'project' | 'panel';
    architecture: string;
    stylePreset: string;
    panelId?: string | null;
  } | null>(null);
  const [inpaintTarget, setInpaintTarget] = useState<InpaintTarget | null>(null);
  const [activeJob, setActiveJob] = useState<JobState | null>(null);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [savingPage, setSavingPage] = useState(false);

  // 4-Domain Visual QA & Interactive Before/After Repair State
  const [pageQaReports, setPageQaReports] = useState<Record<number, PageVisualQaReport>>({});
  const [panelQaReports, setPanelQaReports] = useState<Record<string, PanelVisualQaReport>>({});
  const [repairComparison, setRepairComparison] = useState<VisualQaRepairComparison | null>(null);
  const [lastRepairByPanel, setLastRepairByPanel] = useState<Record<string, VisualQaRepairComparison>>({});
  const [busyQaKey, setBusyQaKey] = useState<string | null>(null);

  const setStudioMode = useCallback((next: StudioMode | ((prev: StudioMode) => StudioMode)) => {
    setStudioModeState((prev) => {
      const val = typeof next === 'function' ? next(prev) : next;
      writeStoredNavState({ studioMode: val });
      return val;
    });
  }, []);

  const setWorkspaceMode = useCallback((next: WorkspaceMode | ((prev: WorkspaceMode) => WorkspaceMode)) => {
    setWorkspaceModeState((prev) => {
      const val = typeof next === 'function' ? next(prev) : next;
      writeStoredNavState({ workspaceMode: val });
      return val;
    });
  }, []);

  const setPipelineStep = useCallback((step: PipelineStepId) => {
    setPipelineStepState(step);
    writeStoredNavState({ pipelineStep: step });
  }, []);

  // Unified Human + AI Undo/Redo Stack (includes panelVersions for disk-persisted image undo!)
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [historyIdx, setHistoryIdx] = useState<number>(-1);
  const historyRef = useRef<HistoryEntry[]>([]);
  const historyIdxRef = useRef<number>(-1);
  historyRef.current = history;
  historyIdxRef.current = historyIdx;

  // Toasts
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const toastSeqRef = useRef(0);

  const canvasRef = useRef<MangaCanvasHandle>(null);
  const loadSequence = useRef(0);
  const activeProjectRef = useRef<ProjectDetail | null>(null);
  const currentPageRef = useRef<number>(1);
  const sceneRef = useRef<PageScene | null>(null);
  const overridesRef = useRef<Record<string, string>>({});

  activeProjectRef.current = activeProject;
  currentPageRef.current = currentPage;
  sceneRef.current = scene;
  overridesRef.current = panelImageOverrides;

  const pushToast = useCallback((message: string, kind: ToastItem['kind'] = 'info') => {
    const id = ++toastSeqRef.current;
    // Keep at most 2 concise toasts (and replace any prior info toast cleanly so rapid toggles never stack a tower!)
    setToasts((prev) => {
      const filtered = kind === 'info' ? prev.filter((t) => t.kind !== 'info') : prev;
      return [...filtered.slice(-1), { id, kind, message }];
    });
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, kind === 'info' ? 2200 : 3200);
  }, []);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    // Sync native Windows 11 DWM Obsidian / Porcelain titlebar in Tauri 2 / pywebview desktop shells
    const dark = theme === 'dark';
    try {
      const tauriInvoke = window.__TAURI__?.core?.invoke || window.__TAURI__?.invoke || window.__TAURI_INTERNALS__?.invoke;
      if (typeof tauriInvoke === 'function') {
        void tauriInvoke('set_window_theme', { dark }).catch(() => {});
      } else {
        const pyApi = window.pywebview?.api as unknown as { set_window_theme?: (dark: boolean) => Promise<unknown> } | undefined;
        if (typeof pyApi?.set_window_theme === 'function') {
          void pyApi.set_window_theme(dark).catch(() => {});
        }
      }
    } catch {
      // ignore in standard browser preview
    }
  }, [theme]);

  // Keep Living Panels & Real Audio Waveform Envelope synced for the Canvas DirectorTimelineStrip
  useEffect(() => {
    if (!activeProject?.id || !activeProject.pages || activeProject.pages.length === 0) {
      setLivingPanelsMap({});
      setPageWaveformMap({});
      return;
    }
    let cancelled = false;
    void Promise.all([
      studioApi.listLivingPanels(activeProject.id).catch(() => null),
      studioApi
        .getPageWaveform(activeProject.id, currentPage || 1, activeProject.active_language || 'zh', 16)
        .catch(() => null),
    ]).then(([livingRes, wfRes]) => {
      if (cancelled) return;
      if (livingRes?.panels) setLivingPanelsMap(livingRes.panels);
      if (wfRes?.panels) {
        const nextWf: Record<string, number[]> = {};
        for (const item of wfRes.panels) {
          if (item.panel_id && Array.isArray(item.peaks)) {
            nextWf[item.panel_id] = item.peaks;
          }
        }
        setPageWaveformMap(nextWf);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [activeProject?.id, activeProject?.pages?.length, activeProject?.active_language, currentPage]);

  // Bootstrap Commercial Manga Font Library (`<style id="mf-studio-fonts">` + canvas redraw on `document.fonts.ready`)
  useEffect(() => {
    let cancelled = false;
    void loadStudioFontsCatalog(() => {
      if (!cancelled) setFontsRevision((n) => n + 1);
    })
      .then((catalog) => {
        if (cancelled) return;
        setStudioFonts(catalog.fonts || []);
        if (catalog.defaults) {
          setDefaultFonts(catalog.defaults);
        }
        setFontsRevision((n) => n + 1);
      })
      .catch(() => {
        // non-fatal: fallback CSS font stacks remain active
      });

    const onLoadingDone = () => {
      if (!cancelled) setFontsRevision((n) => n + 1);
    };
    if (typeof document !== 'undefined' && 'fonts' in document) {
      document.fonts.addEventListener?.('loadingdone', onLoadingDone);
    }
    return () => {
      cancelled = true;
      if (typeof document !== 'undefined' && 'fonts' in document) {
        document.fonts.removeEventListener?.('loadingdone', onLoadingDone);
      }
    };
  }, []);

  const [saves] = useState(() => new SceneSaveQueue((saved) => {
    const current = sceneRef.current;
    if (!current || current.project_id !== saved.project_id || current.page !== saved.page) return;
    const next = { ...current, revision: saved.revision, bubbles: saved.bubbles, stickers: saved.stickers };
    sceneRef.current = next;
    setScene(next);
  }, (message) => pushToast(message, 'error')));

  useEffect(() => {
    const guard = (event: BeforeUnloadEvent) => {
      if (!saves.dirty) return;
      event.preventDefault();
      event.returnValue = true;
    };
    window.addEventListener('beforeunload', guard);
    return () => window.removeEventListener('beforeunload', guard);
  }, [saves]);

  const scheduleSceneSync = useCallback(
    (projectId: string, pageNum: number, bubbles: SceneBubble[], stickers?: SceneSticker[]) => {
      const current = sceneRef.current;
      if (!current || current.project_id !== projectId || current.page !== pageNum) return;
      saves.schedule(current, { bubbles, stickers: stickers ?? current.stickers ?? [] });
    }, [saves],
  );

  const flushPendingSceneSync = useCallback(
    (_projectId?: string, _pageNum?: number) => saves.flush(), [saves],
  );
  const openExport = () => {
    void saves.flush().then(() => setExportModalOpen(true)).catch(() => { /* keep editing */ });
  };

  const pushHistoryEntry = useCallback(
    (
      nextBubbles: SceneBubble[],
      nextOverrides: Record<string, string>,
      label: string,
      origin: 'human' | 'ai',
      panelVersionsOverride?: Record<string, number>,
      nextStickers?: SceneSticker[],
    ) => {
      const prevVersions = historyRef.current[historyIdxRef.current]?.panelVersions || {};
      const entry: HistoryEntry = {
        label,
        origin,
        bubbles: cloneBubbles(nextBubbles),
        stickers: cloneStickers(nextStickers !== undefined ? nextStickers : sceneRef.current?.stickers),
        panelImageOverrides: { ...nextOverrides },
        panelVersions: panelVersionsOverride ? { ...prevVersions, ...panelVersionsOverride } : { ...prevVersions },
      };
      const base = historyRef.current.slice(0, historyIdxRef.current + 1);
      const trimmed = [...base, entry].slice(-40);
      setHistory(trimmed);
      setHistoryIdx(trimmed.length - 1);
    },
    [],
  );

  const refreshProjectsList = useCallback(async () => {
    try {
      const res = await studioApi.listProjects();
      setProjects(res.projects);
    } catch {
      // ignore
    }
  }, []);

  const handleRefreshBackends = useCallback(async () => {
    try {
      const boot = await studioApi.bootstrap();
      setBackends(boot.backends);
      pushToast(
        boot.backends.comfyui.online
          ? 'ComfyUI 本地服务连接成功！'
          : 'ComfyUI 当前仍未连接，可先启动本地服务或切换至「外部生图 API」',
        boot.backends.comfyui.online ? 'success' : 'info',
      );
    } catch (e) {
      pushToast(`引擎检测失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    }
  }, [pushToast]);

  // Memoized callback passed to LiveProgressDrawer (prevents SSE reconnect storms!)
  const handleJobUpdate = useCallback(
    (j: JobState) => {
      setActiveJob((current) => current?.id === j.id ? j : current);
      if (j.status === 'done' || j.status === 'completed') {
        void refreshProjectsList();
        setPipelineRefreshToken((n) => n + 1);
      }
    },
    [refreshProjectsList],
  );

  // Load one page's canonical scene graph & reset Undo baseline
  const loadPage = useCallback(
    async (projectId: string, pageNum: number) => {
      try {
        const request = ++loadSequence.current;
        await saves.flush();
        if (request !== loadSequence.current) return;
        const res = await studioApi.getPageScene(projectId, pageNum);
        if (request !== loadSequence.current || activeProjectRef.current?.id !== projectId) return;
        if (saves.dirty) {
          await saves.flush();
          if (request !== loadSequence.current) return;
          if (sceneRef.current?.project_id === projectId && sceneRef.current.page === pageNum) return;
        }
        // P0 belt-and-suspenders: ALWAYS canonicalize scene.project_id to the live requested projectId
        // (protects copied/renamed project folders whose disk scene/page_XX.json held an older project_id)
        const canonicalScene: PageScene = { ...res.scene, project_id: projectId };
        setCurrentPage(pageNum);
        sceneRef.current = canonicalScene;
        setScene(canonicalScene);
        setPanelImageOverrides({});
        setSelectedBubbleId(null);
        setSelectedPanelId(canonicalScene.panels[0]?.id ?? null);

        // P2: Pre-hydrate PageQaHealthBar & PanelVisualQaCard from cached panel QA metadata on page load
        const detailPage = activeProjectRef.current?.pages.find((pg) => pg.page === pageNum);
        const cachedPanelReports: PanelVisualQaReport[] = [];
        for (const pnl of canonicalScene.panels) {
          const gp = pnl.generation_params;
          const detailPnl = detailPage?.panels.find((dp) => dp.panel_id === pnl.id);
          const rawScore =
            typeof gp?.qa_score === 'number'
              ? gp.qa_score
              : typeof detailPnl?.qa_score === 'number'
                ? detailPnl.qa_score
                : null;
          if (rawScore === null) continue;
          const s = Math.round(rawScore);
          const rawDom = gp?.qa_domain_scores;
          const domScores = rawDom
            ? {
                face_head: Math.round(rawDom.face_head ?? s),
                body_cybernetics: Math.round(rawDom.body_cybernetics ?? s),
                costume_props: Math.round(rawDom.costume_props ?? s),
                scene_environment: Math.round(rawDom.scene_environment ?? s),
              }
            : {
                face_head: s,
                body_cybernetics: s,
                costume_props: s,
                scene_environment: s,
              };
          const defs = Array.isArray(gp?.qa_defects)
            ? gp.qa_defects
            : Array.isArray(detailPnl?.qa_defects)
              ? detailPnl.qa_defects.map((d) => ({
                  panel_id: pnl.id,
                  domain: 'scene_environment',
                  defect_type: 'cached_note',
                  severity: 'medium',
                  description: String(d),
                }))
              : [];
          cachedPanelReports.push({
            project_id: projectId,
            panel_id: pnl.id,
            page: pageNum,
            passed: gp?.qa_passed ?? detailPnl?.qa_passed ?? false,
            unverified_dimensions: gp?.qa_unverified_dimensions ?? detailPnl?.qa_unverified_dimensions,
            score: s,
            health_level: s >= 90 ? 'green' : s >= 75 ? 'amber' : 'red',
            domain_scores: domScores,
            defects: defs,
            summary: gp?.qa_feedback || '',
          });
        }
        if (cachedPanelReports.length > 0) {
          const avg = Math.round(
            cachedPanelReports.reduce((acc, r) => acc + r.score, 0) / cachedPanelReports.length,
          );
          const avgDomain = (key: 'face_head' | 'body_cybernetics' | 'costume_props' | 'scene_environment') =>
            Math.round(
              cachedPanelReports.reduce((acc, r) => acc + (r.domain_scores[key] ?? r.score), 0) /
                cachedPanelReports.length,
            );
          const allDefs = cachedPanelReports.flatMap((r) =>
            (r.defects || []).map((d) => ({ ...d, panel_id: d.panel_id || r.panel_id })),
          );
          const cachedPageRep: PageVisualQaReport = {
            project_id: projectId,
            page: pageNum,
            panels_audited: cachedPanelReports.length,
            passed: cachedPanelReports.length === canonicalScene.panels.length && cachedPanelReports.every((r) => r.passed) && cachedPanelReports.length === canonicalScene.panels.length,
            unverified_dimensions: [...new Set(cachedPanelReports.flatMap((r) => r.unverified_dimensions ?? []))],
            score: avg,
            average_score: avg,
            health_level: avg >= 90 ? 'green' : avg >= 75 ? 'amber' : 'red',
            domain_scores: {
              face_head: avgDomain('face_head'),
              body_cybernetics: avgDomain('body_cybernetics'),
              costume_props: avgDomain('costume_props'),
              scene_environment: avgDomain('scene_environment'),
            },
            total_defects: allDefs.length,
            defects: allDefs,
            summary: `已载入第 ${pageNum} 页历史四维质检缓存（均分 ${avg} 分）`,
            panel_reports: cachedPanelReports,
          };
          setPageQaReports((prev) => (prev[pageNum] ? prev : { ...prev, [pageNum]: cachedPageRep }));
          setPanelQaReports((prev) => {
            const next = { ...prev };
            for (const pr of cachedPanelReports) {
              if (!next[pr.panel_id]) next[pr.panel_id] = pr;
            }
            return next;
          });
        }

        const baseline: HistoryEntry = {
          label: '初始页面状态',
          origin: 'human',
          bubbles: cloneBubbles(canonicalScene.bubbles),
          stickers: cloneStickers(canonicalScene.stickers),
          panelImageOverrides: {},
          panelVersions: extractPanelVersionMap(canonicalScene),
        };
        setSelectedStickerId(null);
        setSwapSourcePanelId(null);
        setHistory([baseline]);
        setHistoryIdx(0);
      } catch (e) {
        pushToast(`加载第 ${pageNum} 页失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
      }
    },
    [pushToast],
  );

  const openProject = useCallback(
    async (projectId: string, pageNum = 1) => {
      try {
        const request = ++loadSequence.current;
        await saves.flush();
        const isSwitchingProject = activeProjectRef.current?.id !== projectId;
        const detail = await studioApi.getProjectDetail(projectId);
        await saves.flush();
        if (request !== loadSequence.current) return;
        activeProjectRef.current = detail;
        setActiveProject(detail);
        writeStoredNavState({ projectId: detail.id });
        if (isSwitchingProject) {
          setPageQaReports({});
          setPanelQaReports({});
          setLastRepairByPanel({});
          setProjectQaReport(null);
        }
        const targetPage = Math.max(1, Math.min(detail.pages.length || 1, pageNum));
        if (detail.pages.length > 0) {
          await loadPage(projectId, targetPage);
        } else {
          setScene(null);
        }
      } catch (e) {
        pushToast(`打开工程失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
      }
    },
    [loadPage, pushToast],
  );

  // Bootstrap on mount (restores persisted project/mode/step cleanly with zero welcome flash!)
  useEffect(() => {
    let cancelled = false;
    const init = async () => {
      try {
        const [boot, dInfo] = await Promise.all([studioApi.bootstrap(), getDesktopInfoSafe()]);
        if (cancelled) return;
        setDaemon(boot.daemon);
        setDesktopInfo(dInfo);
        setBackends(boot.backends);
        setStyles(boot.styles);
        if (boot.style_templates) {
          const stList = Array.isArray(boot.style_templates)
            ? boot.style_templates
            : Array.isArray(boot.style_templates.templates)
              ? boot.style_templates.templates
              : [];
          if (stList.length > 0) setStyleTemplates(stList);
        }
        if (boot.pro_presets && boot.pro_presets.length > 0) {
          setProPresets(boot.pro_presets);
        } else {
          void studioApi
            .listProPresets()
            .then((pr) => {
              if (!cancelled && pr.presets?.length) setProPresets(pr.presets);
            })
            .catch(() => {
              // fallback to built-in pro presets
            });
        }
        if (boot.starter_stories && boot.starter_stories.length > 0) {
          setStarterStories(boot.starter_stories);
        } else {
          void studioApi
            .listStarterStories()
            .then((sr) => {
              if (!cancelled && sr.stories?.length) setStarterStories(sr.stories);
            })
            .catch(() => {
              // fallback to built-in starter stories
            });
        }
        if (boot.sfx_presets) {
          setSfxCatalog(boot.sfx_presets);
        } else {
          void studioApi
            .getSfxPresets()
            .then((cat) => {
              if (!cancelled && cat) setSfxCatalog(cat);
            })
            .catch(() => {});
        }
        if (boot.page_templates && boot.page_templates.length > 0) {
          setPageTemplates(boot.page_templates);
        } else {
          void studioApi
            .getPageTemplates()
            .then((res) => {
              if (!cancelled && res.templates?.length) setPageTemplates(res.templates);
            })
            .catch(() => {});
        }
        if (boot.director_chips) {
          setDirectorChipsCatalog(boot.director_chips);
        } else {
          void studioApi
            .getDirectorChips()
            .then((cat) => {
              if (!cancelled && cat) setDirectorChipsCatalog(cat);
            })
            .catch(() => {});
        }
        setWorkspaceSources(boot.workspace_sources);
        setProjects(boot.projects);
        if (boot.jobs.length > 0) {
          const jobs = boot.jobs.filter((j) => j.mode !== 'animatic_mp4' && j.provider !== 'cpu_ffmpeg');
          setActiveJob(jobs.find(isActiveGeneration) ?? jobs[0] ?? null);
        }

        const params = new URLSearchParams(window.location.search);
        const requestedProj = params.get('project');
        const storedProj = initialNav.current.projectId;
        if (requestedProj && boot.projects.some((p) => p.id === requestedProj)) {
          await openProject(requestedProj, 1);
        } else if (storedProj && boot.projects.some((p) => p.id === storedProj)) {
          await openProject(storedProj, 1);
        } else if (boot.projects.length > 0) {
          await openProject(boot.projects[0].id, 1);
        }
      } catch (e) {
        pushToast(`初始化连接守护进程失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
      } finally {
        if (!cancelled) setBootstrapping(false);
      }
    };
    void init();
    return () => {
      cancelled = true;
    };
  }, [openProject, pushToast]);

  // Sync panel image version rollback on disk when Undo/Redo changes a panel's version!
  const syncPanelVersionDelta = useCallback(
    (projectId: string, fromVersions: Record<string, number>, toVersions: Record<string, number>) => {
      for (const [pid, targetVer] of Object.entries(toVersions)) {
        if (fromVersions[pid] !== targetVer && targetVer >= 1) {
          void studioApi
            .rollbackPanel(projectId, pid, targetVer)
            .then((res) => {
              const latestSc = sceneRef.current;
              if (!latestSc || latestSc.project_id !== projectId) return;
              setScene({
                ...latestSc,
                panels: latestSc.panels.map((p) =>
                  p.id === pid
                    ? {
                        ...p,
                        generation_params: mergePanelParams(
                          p.generation_params,
                          (res as unknown as { generation_params?: Partial<PanelGenerationParams> })
                            .generation_params,
                        ),
                      }
                    : p,
                ),
              });
            })
            .catch(() => {
              // ignore if version snapshot isn't on disk
            });
        }
      }
    },
    [],
  );

  // Unified Undo / Redo / Time-Travel Jump (handles Human + AI bubbles, stickers & server-synced panel rollbacks!)
  const handleJumpHistory = useCallback(
    (targetIdx: number) => {
      const curIdx = historyIdxRef.current;
      const sc = sceneRef.current;
      if (!sc || targetIdx < 0 || targetIdx >= historyRef.current.length || targetIdx === curIdx) return;
      const current = historyRef.current[curIdx];
      const target = historyRef.current[targetIdx];
      const pid = activeProjectRef.current?.id || sc.project_id;
      setHistoryIdx(targetIdx);
      const restoredBubbles = cloneBubbles(target.bubbles);
      const restoredStickers = cloneStickers(target.stickers);
      setScene({ ...sc, project_id: pid, bubbles: restoredBubbles, stickers: restoredStickers });
      setPanelImageOverrides({ ...target.panelImageOverrides });
      scheduleSceneSync(pid, sc.page, restoredBubbles, restoredStickers);
      syncPanelVersionDelta(pid, current.panelVersions, target.panelVersions);
      pushToast(`已跳转历史节点 #${targetIdx + 1}：${target.label}`, 'info');
    },
    [pushToast, scheduleSceneSync, syncPanelVersionDelta],
  );

  const handleUndo = useCallback(() => {
    const idx = historyIdxRef.current;
    const sc = sceneRef.current;
    if (idx <= 0 || !sc) return;
    const target = historyRef.current[idx - 1];
    const undone = historyRef.current[idx];
    setHistoryIdx(idx - 1);
    const restoredBubbles = cloneBubbles(target.bubbles);
    const restoredStickers = cloneStickers(target.stickers);
    const pid = activeProjectRef.current?.id || sc.project_id;
    setScene({ ...sc, project_id: pid, bubbles: restoredBubbles, stickers: restoredStickers });
    setPanelImageOverrides({ ...target.panelImageOverrides });
    scheduleSceneSync(pid, sc.page, restoredBubbles, restoredStickers);
    syncPanelVersionDelta(pid, undone.panelVersions, target.panelVersions);
    pushToast(`已撤销：${undone.origin === 'ai' ? '[AI] ' : ''}${undone.label}`, 'info');
  }, [pushToast, scheduleSceneSync, syncPanelVersionDelta]);

  const handleRedo = useCallback(() => {
    const idx = historyIdxRef.current;
    const sc = sceneRef.current;
    if (idx >= historyRef.current.length - 1 || !sc) return;
    const current = historyRef.current[idx];
    const target = historyRef.current[idx + 1];
    const pid = activeProjectRef.current?.id || sc.project_id;
    setHistoryIdx(idx + 1);
    const restoredBubbles = cloneBubbles(target.bubbles);
    const restoredStickers = cloneStickers(target.stickers);
    setScene({ ...sc, project_id: pid, bubbles: restoredBubbles, stickers: restoredStickers });
    setPanelImageOverrides({ ...target.panelImageOverrides });
    scheduleSceneSync(pid, sc.page, restoredBubbles, restoredStickers);
    syncPanelVersionDelta(pid, current.panelVersions, target.panelVersions);
    pushToast(`已重做：${target.origin === 'ai' ? '[AI] ' : ''}${target.label}`, 'info');
  }, [pushToast, scheduleSceneSync, syncPanelVersionDelta]);

  // Live WebSocket Sync from MCP / CLI / Daemon -> Canvas + Unified Undo Stack
  const handleWsEvent = useCallback(
    (evt: StudioWsEvent) => {
      const data = evt.data || {};
      const curProj = activeProjectRef.current;
      const curPage = currentPageRef.current;
      const sc = sceneRef.current;

      if (evt.type === 'project_opened' && typeof data.project_id === 'string') {
        void openProject(data.project_id, Number(data.page || 1));
        pushToast(`AI 打开了工程 ${String(data.title || data.project_id)}`, 'info');
        return;
      }

      if (evt.type === 'job_event' && data.job) {
        const job = data.job as JobState;
        // Animatic MP4 export jobs have their own inline 3-stage progress & <video> player inside ExportPublishModal!
        if (job.mode === 'animatic_mp4' || job.provider === 'cpu_ffmpeg') {
          return;
        }
        setActiveJob(job);
        setProgressTab('pages');
        setProgressOpen(true);
        return;
      }

      if (!curProj || !sc) return;
      if (data.project_id && data.project_id !== curProj.id) return;

      if (evt.type === 'bubble_added' && Number(data.page || curPage) === curPage && data.bubble) {
        const b = data.bubble as SceneBubble;
        const next = [...sc.bubbles.filter((x) => x.id !== b.id), b];
        const updatedScene = { ...sc, revision: Number(data.revision || sc.revision + 1), bubbles: next };
        sceneRef.current = updatedScene;
        saves.syncRemote(updatedScene);
        setScene(updatedScene);
        pushHistoryEntry(next, overridesRef.current, `AI 添加气泡「${b.text.slice(0, 8)}」`, 'ai');
        pushToast(`AI 已实时添加气泡：${b.text.slice(0, 14)}`, 'success');
      } else if (
        (evt.type === 'bubble_updated' || evt.type === 'bubble_moved') &&
        Number(data.page || curPage) === curPage &&
        data.bubble
      ) {
        const b = data.bubble as SceneBubble;
        const next = sc.bubbles.map((x) => (x.id === b.id ? b : x));
        const updatedScene = { ...sc, revision: Number(data.revision || sc.revision + 1), bubbles: next };
        sceneRef.current = updatedScene;
        saves.syncRemote(updatedScene);
        setScene(updatedScene);
        pushHistoryEntry(
          next,
          overridesRef.current,
          evt.type === 'bubble_moved' ? 'AI 移动气泡' : 'AI 修改气泡文字/样式',
          'ai',
        );
      } else if (evt.type === 'bubble_deleted' && Number(data.page || curPage) === curPage) {
        const bid = String(data.bubble_id || '');
        const next = sc.bubbles.filter((x) => x.id !== bid);
        const updatedScene = { ...sc, revision: Number(data.revision || sc.revision + 1), bubbles: next };
        sceneRef.current = updatedScene;
        saves.syncRemote(updatedScene);
        setScene(updatedScene);
        if (selectedBubbleId === bid) setSelectedBubbleId(null);
        pushHistoryEntry(next, overridesRef.current, 'AI 删除气泡', 'ai');
      } else if (evt.type === 'panel_params_updated' && data.panel_id && data.generation_params) {
        const pid = String(data.panel_id);
        const gp = data.generation_params as Partial<PanelGenerationParams>;
        setScene({
          ...sc,
          panels: sc.panels.map((p) =>
            p.id === pid ? { ...p, generation_params: mergePanelParams(p.generation_params, gp) } : p,
          ),
        });
      } else if (evt.type === 'panel_updated' && data.panel_id) {
        // Skip duplicate history push for our own desktop-origin broadcasts (already handled locally!)
        if (evt.origin === 'desktop') return;
        const pid = String(data.panel_id);
        const imgSrc = String(data.image_data_url || data.image_url || '');
        if (imgSrc) {
          const nextOv = { ...overridesRef.current, [pid]: imgSrc };
          setPanelImageOverrides(nextOv);
          const incomingGp = data.generation_params as Partial<PanelGenerationParams> | undefined;
          setScene({
            ...sc,
            panels: sc.panels.map((p) =>
              p.id === pid
                ? { ...p, generation_params: mergePanelParams(p.generation_params, incomingGp) }
                : p,
            ),
          });
          const nextVer =
            incomingGp?.active_version ??
            (incomingGp?.versions && incomingGp.versions.length > 0
              ? incomingGp.versions[incomingGp.versions.length - 1].version
              : undefined);
          pushHistoryEntry(
            sc.bubbles,
            nextOv,
            `AI 重绘分格 ${pid}`,
            'ai',
            typeof nextVer === 'number' ? { [pid]: nextVer } : undefined,
          );
          pushToast(`AI 已更新分格 ${pid} 画面 (可 Ctrl+Z 撤销)`, 'success');
        }
      } else if (evt.type === 'scene_patch' && (data.reload_page || data.reload_project)) {
        if (
          data.reason === 'panel_auto_repair' ||
          data.reason === 'smart_bubbles' ||
          data.reason === 'page_auto_repair_panel' ||
          data.reason === 'page_auto_repair_complete' ||
          data.reason === 'living_panel_updated' ||
          data.reason === 'living_panels_auto_populated' ||
          (evt.origin === 'desktop' && data.reason === 'panel_bg_dedetail') ||
          ((waveAInFlightRef.current > 0 ||
            Date.now() < suppressWaveAWsUntilRef.current ||
            saves.dirty) &&
            (data.reason === 'panel_fx_updated' ||
              data.reason === 'sticker_added' ||
              data.reason === 'sticker_deleted' ||
              data.reason === 'layout_template_applied' ||
              data.reason === 'panels_swapped' ||
              data.reason === 'page_style_updated' ||
              data.reason === 'project_localized' ||
              data.reason === 'language_switched' ||
              data.reason === 'translation_updated'))
        ) {
          // Local handlers reconcile scene, versions, bubbles, FX, stickers, and 4-domain QA cleanly without clobbering unsaved edits!
          return;
        }
        if (data.reload_project) {
          void openProject(curProj.id, curPage);
          void refreshProjectsList();
          pushToast('已同步最新项目配置', 'info');
        } else {
          void loadPage(curProj.id, curPage);
          pushToast('已同步最新重排结果', 'info');
        }
      }
    },
    [loadPage, openProject, pushHistoryEntry, pushToast, refreshProjectsList, selectedBubbleId],
  );

  const { connected: wsConnected, lastAiEventLabel } = useStudioWs(handleWsEvent);

  // Human bubble & sticker operations
  const handleBubblesModified = useCallback(
    (nextBubbles: SceneBubble[], label: string) => {
      const sc = sceneRef.current;
      if (!sc) return;
      const pid = activeProjectRef.current?.id || sc.project_id;
      bubbleMutationSeqRef.current += 1;
      setScene({ ...sc, project_id: pid, bubbles: nextBubbles });
      pushHistoryEntry(nextBubbles, overridesRef.current, label, 'human');
      scheduleSceneSync(pid, sc.page, nextBubbles, sc.stickers);
    },
    [pushHistoryEntry, scheduleSceneSync],
  );

  const handleStickersModified = useCallback(
    (nextStickers: SceneSticker[], label: string) => {
      const sc = sceneRef.current;
      if (!sc) return;
      const pid = activeProjectRef.current?.id || sc.project_id;
      setScene({ ...sc, project_id: pid, stickers: nextStickers });
      pushHistoryEntry(sc.bubbles, overridesRef.current, label, 'human', undefined, nextStickers);
      scheduleSceneSync(pid, sc.page, sc.bubbles, nextStickers);
    },
    [pushHistoryEntry, scheduleSceneSync],
  );

  // Milestone 4 Wave A Handlers (Rank #1 Visual Juice, Rank #2 Layout Director, Rank #5 Director Chips & A/B Compare)
  const handleInsertStyledSfx = useCallback(
    (text: string, sfxStyle: string) => {
      const sc = sceneRef.current;
      if (!sc) return;
      const panel = sc.panels.find((p) => p.id === selectedPanelId) ?? sc.panels[0];
      const [rx, ry, rw, rh] = panel ? panel.rect : [44, 44, sc.canvas_width - 88, sc.canvas_height - 88];
      const styles = sfxCatalog?.sfx_styles?.length ? sfxCatalog.sfx_styles : FALLBACK_SFX_STYLES;
      const preset = styles.find((s) => s.id === sfxStyle) || styles[0];
      const cx = Math.round(rx + rw * 0.5);
      const cy = Math.round(ry + rh * 0.28);
      const newBubble: SceneBubble = {
        id: `sfx_${Date.now().toString(36).slice(-6)}`,
        panel_id: panel?.id || '',
        kind: 'sfx',
        speaker: '',
        text,
        pos: [0.5, 0.28],
        tail_target: null,
        x: cx,
        y: cy,
        width: Math.min(280, Math.max(150, text.length * 46 + 40)),
        height: 92,
        font_size: 56,
        font_family: resolveCanvasFontFamily(
          defaultFonts.sfx_font,
          studioFonts,
          '"MF_SmileySans", "Noto Sans SC", "SimHei", sans-serif',
        ),
        font_weight: 900,
        orientation: 'horizontal',
        rotation: preset?.skew_deg ? Math.round(preset.skew_deg * 0.6) : -6,
        inverted: false,
        fill: preset?.fill || '#ef4444',
        stroke: preset?.outline || '#ffffff',
        stroke_width: 4,
        tail_style: 'none',
        reading_order: sc.bubbles.length + 1,
        sfx_style: sfxStyle,
        sfx_outline_color: preset?.outline || '#ffffff',
        sfx_shadow: true,
        sfx_scale_y: preset?.scale_y || 1.12,
      };
      const next = [...sc.bubbles, newBubble];
      handleBubblesModified(next, `插入艺术拟声词「${text}」`);
      setSelectedBubbleId(newBubble.id);
      setInspectorTab('lettering');
    },
    [defaultFonts.sfx_font, handleBubblesModified, selectedPanelId, sfxCatalog, studioFonts],
  );

  const handleSetPanelFx = useCallback(
    async (panelId: string, fxLayers: PanelFxLayer[]) => {
      const proj = activeProjectRef.current;
      const sc = sceneRef.current;
      if (!proj || !sc) return;
      setWaveABusy(true);
      waveAInFlightRef.current += 1;
      try {
        await flushPendingSceneSync(proj.id, sc.page);
        const bSeq = bubbleMutationSeqRef.current;
        const res = await studioApi.setPanelFx(proj.id, panelId, {
          fx_layers: fxLayers,
          page: sc.page,
          recompose: true,
        });
        if (res.scene) {
          const keepLocalBubbles = bubbleMutationSeqRef.current !== bSeq && sceneRef.current?.bubbles;
          const nextSc: PageScene = {
            ...res.scene,
            project_id: proj.id,
            bubbles: keepLocalBubbles ? sceneRef.current!.bubbles : res.scene.bubbles,
          };
          setScene(nextSc);
          if (keepLocalBubbles) scheduleSceneSync(proj.id, sc.page, nextSc.bubbles, nextSc.stickers);
          pushHistoryEntry(
            nextSc.bubbles,
            overridesRef.current,
            fxLayers.length > 0 ? `叠加画格特效 (${fxLayers.map((f) => f.type).join('+')})` : `清空 ${panelId} 特效`,
            'human',
            undefined,
            nextSc.stickers,
          );
        }
        pushToast(
          fxLayers.length > 0 ? `已更新分格 ${panelId} 漫感特效（画布与导出实时同步）` : `已清空分格 ${panelId} 特效`,
          'success',
        );
      } catch (e) {
        pushToast(`设置画格特效失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
      } finally {
        waveAInFlightRef.current = Math.max(0, waveAInFlightRef.current - 1);
        suppressWaveAWsUntilRef.current = Date.now() + 2000;
        setWaveABusy(false);
      }
    },
    [flushPendingSceneSync, pushHistoryEntry, pushToast, scheduleSceneSync],
  );

  const handleAddSticker = useCallback(
    async (kind: string, color?: string, size?: number) => {
      const proj = activeProjectRef.current;
      const sc = sceneRef.current;
      if (!proj || !sc) return;
      const panel = sc.panels.find((p) => p.id === selectedPanelId) ?? sc.panels[0];
      const existingCount = (sc.stickers || []).length;
      const stickerSlots: [number, number][] = [
        [0.78, 0.24],
        [0.22, 0.24],
        [0.78, 0.72],
        [0.22, 0.72],
        [0.5, 0.2],
      ];
      const [slotX, slotY] = stickerSlots[existingCount % stickerSlots.length];
      setWaveABusy(true);
      waveAInFlightRef.current += 1;
      try {
        await flushPendingSceneSync(proj.id, sc.page);
        const bSeq = bubbleMutationSeqRef.current;
        const res = await studioApi.addPageSticker(proj.id, sc.page, {
          kind,
          panel_id: panel?.id,
          pos_x: slotX,
          pos_y: slotY,
          size: size || 64,
          color: color || '',
          recompose: true,
        });
        if (res.scene) {
          const keepLocalBubbles = bubbleMutationSeqRef.current !== bSeq && sceneRef.current?.bubbles;
          const nextSc: PageScene = {
            ...res.scene,
            project_id: proj.id,
            bubbles: keepLocalBubbles ? sceneRef.current!.bubbles : res.scene.bubbles,
          };
          setScene(nextSc);
          if (keepLocalBubbles) scheduleSceneSync(proj.id, sc.page, nextSc.bubbles, nextSc.stickers);
          if (res.sticker?.id && !keepLocalBubbles) setSelectedStickerId(res.sticker.id);
          pushHistoryEntry(nextSc.bubbles, overridesRef.current, `添加情绪贴纸 (${kind})`, 'human', undefined, nextSc.stickers);
        }
        pushToast('已添加矢量情绪贴纸（可在画布直接拖拽缩放）', 'success');
      } catch (e) {
        pushToast(`添加贴纸失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
      } finally {
        waveAInFlightRef.current = Math.max(0, waveAInFlightRef.current - 1);
        suppressWaveAWsUntilRef.current = Date.now() + 2000;
        setWaveABusy(false);
      }
    },
    [flushPendingSceneSync, pushHistoryEntry, pushToast, scheduleSceneSync, selectedPanelId],
  );

  const handleDeleteSticker = useCallback(
    async (stickerId: string) => {
      const proj = activeProjectRef.current;
      const sc = sceneRef.current;
      if (!proj || !sc) return;
      setWaveABusy(true);
      waveAInFlightRef.current += 1;
      try {
        await flushPendingSceneSync(proj.id, sc.page);
        const bSeq = bubbleMutationSeqRef.current;
        const res = await studioApi.deletePageSticker(proj.id, sc.page, stickerId);
        if (res.scene) {
          const keepLocalBubbles = bubbleMutationSeqRef.current !== bSeq && sceneRef.current?.bubbles;
          const nextSc: PageScene = {
            ...res.scene,
            project_id: proj.id,
            bubbles: keepLocalBubbles ? sceneRef.current!.bubbles : res.scene.bubbles,
          };
          setScene(nextSc);
          if (keepLocalBubbles) scheduleSceneSync(proj.id, sc.page, nextSc.bubbles, nextSc.stickers);
          pushHistoryEntry(nextSc.bubbles, overridesRef.current, '删除情绪贴纸', 'human', undefined, nextSc.stickers);
        }
        if (selectedStickerId === stickerId) setSelectedStickerId(null);
      } catch (e) {
        pushToast(`删除贴纸失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
      } finally {
        waveAInFlightRef.current = Math.max(0, waveAInFlightRef.current - 1);
        suppressWaveAWsUntilRef.current = Date.now() + 2000;
        setWaveABusy(false);
      }
    },
    [flushPendingSceneSync, pushHistoryEntry, pushToast, scheduleSceneSync, selectedStickerId],
  );

  const handleApplyLayoutTemplate = useCallback(
    async (templateId: string) => {
      const proj = activeProjectRef.current;
      const sc = sceneRef.current;
      if (!proj || !sc) return;
      setWaveABusy(true);
      waveAInFlightRef.current += 1;
      try {
        await flushPendingSceneSync(proj.id, sc.page);
        const res = await studioApi.applyPageLayoutTemplate(proj.id, sc.page, templateId, true);
        if (res.scene) {
          const nextSc: PageScene = { ...res.scene, project_id: proj.id };
          setScene(nextSc);
          setPanelImageOverrides({});
          pushHistoryEntry(nextSc.bubbles, {}, `切换版式 ${templateId}`, 'human', undefined, nextSc.stickers);
        }
        void studioApi.getProjectDetail(proj.id).then(setActiveProject).catch(() => {});
        pushToast(`已无损切换至版式「${templateId}」（原有画面与气泡已自动重排）`, 'success');
      } catch (e) {
        pushToast(`切换版式失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
      } finally {
        waveAInFlightRef.current = Math.max(0, waveAInFlightRef.current - 1);
        suppressWaveAWsUntilRef.current = Date.now() + 2200;
        setWaveABusy(false);
      }
    },
    [flushPendingSceneSync, pushHistoryEntry, pushToast],
  );

  const handleSwapPanels = useCallback(
    async (panelAId: string, panelBId: string) => {
      const proj = activeProjectRef.current;
      const sc = sceneRef.current;
      if (!proj || !sc || panelAId === panelBId) return;
      setWaveABusy(true);
      waveAInFlightRef.current += 1;
      try {
        await flushPendingSceneSync(proj.id, sc.page);
        const res = await studioApi.swapPagePanels(proj.id, sc.page, panelAId, panelBId, true);
        if (res.scene) {
          const nextSc: PageScene = { ...res.scene, project_id: proj.id };
          setScene(nextSc);
          setPanelImageOverrides({});
          pushHistoryEntry(nextSc.bubbles, {}, `互换画格 ${panelAId} ↔ ${panelBId}`, 'human', undefined, nextSc.stickers);
        }
        setSwapSourcePanelId(null);
        void studioApi.getProjectDetail(proj.id).then(setActiveProject).catch(() => {});
        pushToast(`已完成画格互换：${panelAId} ↔ ${panelBId}（画面、参数与气泡同步交换）`, 'success');
      } catch (e) {
        pushToast(`互换画格失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
      } finally {
        waveAInFlightRef.current = Math.max(0, waveAInFlightRef.current - 1);
        suppressWaveAWsUntilRef.current = Date.now() + 2200;
        setWaveABusy(false);
      }
    },
    [flushPendingSceneSync, pushHistoryEntry, pushToast],
  );

  const handleUpdatePageStyle = useCallback(
    async (patch: {
      page_mood?: PageMoodId;
      border_width?: number;
      gutter_scale?: number;
      panel_bleed_map?: Record<string, boolean>;
    }) => {
      const proj = activeProjectRef.current;
      const sc = sceneRef.current;
      if (!proj || !sc) return;
      setWaveABusy(true);
      waveAInFlightRef.current += 1;
      try {
        await flushPendingSceneSync(proj.id, sc.page);
        const bSeq = bubbleMutationSeqRef.current;
        const res = await studioApi.updatePageStyle(proj.id, sc.page, { ...patch, recompose: true });
        if (res.scene) {
          const keepLocalBubbles = bubbleMutationSeqRef.current !== bSeq && sceneRef.current?.bubbles;
          const nextSc: PageScene = {
            ...res.scene,
            project_id: proj.id,
            bubbles: keepLocalBubbles ? sceneRef.current!.bubbles : res.scene.bubbles,
          };
          setScene(nextSc);
          if (keepLocalBubbles) scheduleSceneSync(proj.id, sc.page, nextSc.bubbles, nextSc.stickers);
          const label = patch.page_mood
            ? `切换页氛围 (${patch.page_mood})`
            : patch.panel_bleed_map
              ? '切换分格满出血破框'
              : '调整页框线与格距';
          pushHistoryEntry(nextSc.bubbles, overridesRef.current, label, 'human', undefined, nextSc.stickers);
        }
        if (patch.page_mood) {
          const zh =
            patch.page_mood === 'flashback'
              ? '回忆黑底'
              : patch.page_mood === 'time_bridge'
                ? '跨时代暗金'
                : '日常白底';
          pushToast(`已切换页氛围为「${zh}」`, 'success');
        }
      } catch (e) {
        pushToast(`更新页面样式失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
      } finally {
        waveAInFlightRef.current = Math.max(0, waveAInFlightRef.current - 1);
        suppressWaveAWsUntilRef.current = Date.now() + 2000;
        setWaveABusy(false);
      }
    },
    [flushPendingSceneSync, pushHistoryEntry, pushToast, scheduleSceneSync],
  );

  const handleApplyDirectorChips = useCallback(
    async (panelId: string, chips: string[], alsoRegenerate: boolean) => {
      const proj = activeProjectRef.current;
      const sc = sceneRef.current;
      if (!proj || !sc) return;
      setWaveABusy(true);
      try {
        const res = await studioApi.applyPanelDirectorChips(proj.id, panelId, chips);
        setScene((prev) =>
          prev
            ? {
                ...prev,
                panels: prev.panels.map((p) =>
                  p.id === panelId
                    ? {
                        ...p,
                        role: res.role || p.role,
                        generation_params: mergePanelParams(p.generation_params, {
                          ...res.generation_params,
                          role: res.role || p.role,
                          prompt_natural: res.prompt_natural,
                          prompt_danbooru: res.prompt_danbooru,
                          director_chips: res.chips,
                        }),
                      }
                    : p,
                ),
              }
            : prev,
        );
        pushToast(`已将 ${chips.length} 项镜头与情绪导演设定写入 ${panelId} 双语提示词`, 'success');
        if (alsoRegenerate && res.generation_params) {
          await handleRegeneratePanel(panelId, res.generation_params, 't2i');
        }
      } catch (e) {
        pushToast(`应用导演标签失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
      } finally {
        setWaveABusy(false);
      }
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [pushToast],
  );

  const handleCompareVersions = useCallback(
    async (panelId: string, versionA: number, versionB: number) => {
      const proj = activeProjectRef.current;
      if (!proj) return;
      setWaveABusy(true);
      try {
        const res = await studioApi.comparePanelVersions(proj.id, panelId, versionA, versionB);
        setRepairComparison({
          panelId,
          label: `${panelId} · v${res.version_a.version} vs v${res.version_b.version}`,
          beforeTitle: `版本 v${res.version_a.version} (A)`,
          afterTitle: `版本 v${res.version_b.version} (B)`,
          beforeImageUrl: res.version_a.image_url,
          afterImageUrl: res.version_b.image_url,
          rollbackVersion: res.version_a.version,
          summary: `拖动滑块像素级对比 v${res.version_a.version} 与 v${res.version_b.version} 的画质与参数差异`,
          paramDiffs: (res.diffs || []).map((d) => ({
            field: d.field,
            label: d.label_zh || d.field,
            before: String(d.before ?? ''),
            after: String(d.after ?? ''),
          })),
        });
      } catch (e) {
        pushToast(`版本对比失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
      } finally {
        setWaveABusy(false);
      }
    },
    [pushToast],
  );

  // Smart Spawn Offset so new bubbles NEVER overlap existing bubbles or clip panel borders!
  const handleAddBubble = useCallback(
    (kind: BubbleKind) => {
      const sc = sceneRef.current;
      if (!sc) {
        pushToast('请先打开一个漫画工程', 'info');
        return;
      }
      const panel = sc.panels.find((p) => p.id === selectedPanelId) ?? sc.panels[0];
      const [rx, ry, rw, rh] = panel ? panel.rect : [44, 44, sc.canvas_width - 88, sc.canvas_height - 88];
      const isHoriz = kind === 'sfx' || kind === 'title';
      const bw = Math.min(isHoriz ? 220 : 156, Math.max(96, rw - 40));
      const bh = Math.min(isHoriz ? 88 : 196, Math.max(72, rh - 40));

      // Candidate anchors inside the panel, preferring unoccupied slots
      const existingInPanel = sc.bubbles.filter(
        (b) => b.panel_id === (panel?.id || '') || (b.x >= rx && b.x <= rx + rw && b.y >= ry && b.y <= ry + rh),
      );
      const candidates: [number, number][] = [
        [0.72, 0.28],
        [0.28, 0.28],
        [0.50, 0.50],
        [0.72, 0.72],
        [0.28, 0.72],
        [0.50, 0.28],
      ];
      let chosenX = rx + rw * 0.5;
      let chosenY = ry + rh * 0.35;
      let foundClear = false;
      for (const [fx, fy] of candidates) {
        const tx = Math.max(rx + 16 + bw / 2, Math.min(rx + rw - 16 - bw / 2, rx + rw * fx));
        const ty = Math.max(ry + 16 + bh / 2, Math.min(ry + rh - 16 - bh / 2, ry + rh * fy));
        const overlaps = existingInPanel.some(
          (b) => Math.abs(b.x - tx) < (b.width + bw) * 0.42 && Math.abs(b.y - ty) < (b.height + bh) * 0.42,
        );
        if (!overlaps) {
          chosenX = tx;
          chosenY = ty;
          foundClear = true;
          break;
        }
      }
      if (!foundClear) {
        const idx = existingInPanel.length;
        const offsetX = ((idx % 4) - 1.5) * 44;
        const offsetY = (Math.floor(idx / 4) % 3) * 44;
        chosenX = Math.max(rx + 16 + bw / 2, Math.min(rx + rw - 16 - bw / 2, rx + rw * 0.5 + offsetX));
        chosenY = Math.max(ry + 16 + bh / 2, Math.min(ry + rh - 16 - bh / 2, ry + rh * 0.35 + offsetY));
      }

      const defaultText: Record<BubbleKind, string> = {
        speech: '双击输入对白…',
        shout: '什么！？',
        thought: '（心里默念…）',
        whisper: '轻声细语…',
        narration: '那一刻，风停了下来。',
        system_ui: '【系统提示】',
        sfx: '轰隆!!',
        title: '章节标题',
      };
      const savedLf = (activeProjectRef.current?.workbench_meta?.lettering_fonts || {}) as ProjectLetteringFonts;
      const preferredSpec =
        kind === 'shout' || kind === 'sfx' || kind === 'title' || kind === 'system_ui'
          ? savedLf.sfx_font || defaultFonts.sfx_font
          : kind === 'narration'
            ? savedLf.narration_font || defaultFonts.narration_font
            : savedLf.speech_font || defaultFonts.speech_font;
      const newBubble: SceneBubble = {
        id: `b_${Date.now().toString(36).slice(-6)}`,
        panel_id: panel?.id || '',
        kind,
        speaker: '',
        text: defaultText[kind],
        pos: [
          Math.round(((chosenX - rx) / Math.max(1, rw)) * 10000) / 10000,
          Math.round(((chosenY - ry) / Math.max(1, rh)) * 10000) / 10000,
        ],
        tail_target: null,
        x: Math.round(chosenX),
        y: Math.round(chosenY),
        width: bw,
        height: bh,
        font_size: kind === 'sfx' ? 54 : kind === 'title' ? 60 : 28,
        font_family: resolveCanvasFontFamily(
          preferredSpec,
          studioFonts,
          kind === 'shout' || kind === 'sfx' || kind === 'system_ui'
            ? '"MF_SmileySans", "Noto Sans SC", "SimHei", sans-serif'
            : kind === 'narration'
              ? '"MF_LXGWWenKai", "KaiTi", "Noto Serif SC", serif'
              : '"MF_ChillRound", "Noto Serif SC", "SimSun", serif',
        ),
        font_weight: kind === 'sfx' ? 900 : kind === 'shout' ? 800 : 600,
        orientation: isHoriz ? 'horizontal' : 'vertical',
        rotation: 0,
        inverted: false,
        fill: '#ffffff',
        stroke: '#111111',
        stroke_width: kind === 'whisper' ? 2 : 3,
        tail_style: 'auto',
        reading_order: sc.bubbles.length + 1,
      };
      const next = [...sc.bubbles, newBubble];
      handleBubblesModified(next, `添加${BUBBLE_KIND_LABEL_ZH[kind] || '气泡'}`);
      setSelectedBubbleId(newBubble.id);
      setInspectorTab('lettering');
    },
    [defaultFonts, handleBubblesModified, pushToast, selectedPanelId, studioFonts],
  );

  const handleUpdateBubble = useCallback(
    (bubbleId: string, patch: Partial<SceneBubble>) => {
      const sc = sceneRef.current;
      if (!sc) return;
      if (patch.font_family) {
        void ensureFontSpecLoaded(patch.font_family, studioFonts).then(() => {
          setFontsRevision((n) => n + 1);
        });
      }
      const next = sc.bubbles.map((b) => (b.id === bubbleId ? { ...b, ...patch } : b));
      handleBubblesModified(next, '修改气泡属性');
    },
    [handleBubblesModified, studioFonts],
  );

  const handleDeleteBubble = useCallback(
    (bubbleId: string) => {
      const sc = sceneRef.current;
      if (!sc) return;
      const next = sc.bubbles.filter((b) => b.id !== bubbleId);
      handleBubblesModified(next, '删除气泡');
      if (selectedBubbleId === bubbleId) setSelectedBubbleId(null);
    },
    [handleBubblesModified, selectedBubbleId],
  );

  // Panel generation, save, rollback, inpaint — all defensively merge full generation_params!
  const handleSaveParams = async (panelId: string, params: PanelGenerationParams) => {
    if (!activeProject || !scene) return;
    setBusyAction('save_params');
    try {
      const res = await studioApi.savePanelParams(activeProject.id, panelId, params);
      setScene((prev) =>
        prev
          ? {
              ...prev,
              panels: prev.panels.map((p) =>
                p.id === panelId
                  ? { ...p, generation_params: mergePanelParams(p.generation_params, res.generation_params || params) }
                  : p,
              ),
            }
          : prev,
      );
      pushToast(`已保存分格 ${panelId} 的生图参数`, 'success');
    } catch (e) {
      pushToast(`保存参数失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyAction(null);
    }
  };

  const handleRegeneratePanel = async (
    panelId: string,
    params: PanelGenerationParams,
    mode: 't2i' | 'i2i',
    editInstruction?: string,
  ) => {
    if (!activeProject || !scene) return;
    if (params.provider === 'comfyui' && backends && !backends.comfyui.online) {
      pushToast('ComfyUI 当前未连接：请先启动本地 ComfyUI 服务，或切换至「外部生图 API」继续创作。', 'error');
      return;
    }
    setBusyAction('regen');
    try {
      const res = await studioApi.generatePanel({
        ...params,
        project_id: activeProject.id,
        panel_id: panelId,
        mode,
        edit_instruction: editInstruction || '',
      });
      if (res.image_data_url) {
        const nextOv = { ...overridesRef.current, [panelId]: res.image_data_url };
        setPanelImageOverrides(nextOv);
        const incomingGp = res.generation_params;
        // Ensure baseline v1 is recorded in previous history entry if it had none yet
        const prevEntry = historyRef.current[historyIdxRef.current];
        if (prevEntry && !prevEntry.panelVersions[panelId] && incomingGp?.versions && incomingGp.versions.length >= 2) {
          prevEntry.panelVersions[panelId] = incomingGp.versions[incomingGp.versions.length - 2].version;
        }
        setScene((prev) =>
          prev
            ? {
                ...prev,
                panels: prev.panels.map((p) =>
                  p.id === panelId
                    ? { ...p, generation_params: mergePanelParams(p.generation_params, incomingGp) }
                    : p,
                ),
              }
            : prev,
        );
        const newVer =
          incomingGp?.active_version ??
          (incomingGp?.versions && incomingGp.versions.length > 0
            ? incomingGp.versions[incomingGp.versions.length - 1].version
            : undefined);
        pushHistoryEntry(
          scene.bubbles,
          nextOv,
          `重绘分格 ${panelId}`,
          'human',
          typeof newVer === 'number' ? { [panelId]: newVer } : undefined,
        );
        pushToast(`分格 ${panelId} 生成完成 (seed=${res.seed})`, 'success');
      }
    } catch (e) {
      pushToast(`生图失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyAction(null);
    }
  };

  const openPanelInpaintById = useCallback(
    (pid: string, initialTool: 'brush' | 'eraser' = 'brush') => {
      const pnl = sceneRef.current?.panels.find((p) => p.id === pid);
      const proj = activeProjectRef.current;
      if (!proj || !pnl) {
        setInpaintTarget({
          kind: 'standalone',
          projectId: '_scratch',
          targetId: 'standalone',
          label: '任意本地图像',
          imageUrl: '',
          initialParams: null,
          initialTool,
        });
        return;
      }
      setInpaintTarget({
        kind: 'panel',
        projectId: proj.id,
        targetId: pid,
        label: `P${sceneRef.current?.page ?? 1} 分格 ${pid}`,
        imageUrl: overridesRef.current[pid] || pnl.image_url || '',
        initialParams: pnl.generation_params || null,
        initialTool,
      });
    },
    [],
  );

  const handleInpaintComplete = useCallback(
    (res: InpaintRunResult) => {
      if (res.target_kind === 'panel' && res.image_data_url && res.panel_id && sceneRef.current) {
        const pid = res.panel_id;
        const nextOv = { ...overridesRef.current, [pid]: res.image_data_url };
        setPanelImageOverrides(nextOv);
        const incomingGp = res.generation_params;
        const prevEntry = historyRef.current[historyIdxRef.current];
        if (prevEntry && !prevEntry.panelVersions[pid] && incomingGp?.versions && incomingGp.versions.length >= 2) {
          prevEntry.panelVersions[pid] = incomingGp.versions[incomingGp.versions.length - 2].version;
        }
        setScene((prev) =>
          prev
            ? {
                ...prev,
                panels: prev.panels.map((p) =>
                  p.id === pid
                    ? { ...p, generation_params: mergePanelParams(p.generation_params, incomingGp) }
                    : p,
                ),
              }
            : prev,
        );
        const newVer =
          incomingGp?.active_version ??
          (incomingGp?.versions && incomingGp.versions.length > 0
            ? incomingGp.versions[incomingGp.versions.length - 1].version
            : undefined);
        pushHistoryEntry(
          sceneRef.current.bubbles,
          nextOv,
          `局部重绘 ${pid}`,
          'human',
          typeof newVer === 'number' ? { [pid]: newVer } : undefined,
        );
        setPipelineRefreshToken((n) => n + 1);
        pushToast(`分格 ${pid} 局部重绘无痕融合完成`, 'success');
      } else if (res.target_kind === 'standalone') {
        pushToast(`任意图像局部重绘完成 (seed=${res.seed ?? '-'})，可拖拽对比并下载 PNG`, 'success');
      } else {
        if (activeProjectRef.current) {
          void openProject(activeProjectRef.current.id, currentPageRef.current);
        }
        setPipelineRefreshToken((n) => n + 1);
        pushToast(`目标 ${res.target_id} 局部重绘无痕融合完成`, 'success');
      }
    },
    [openProject, pushHistoryEntry, pushToast],
  );

  const handleRollbackPanel = async (panelId: string, version: number, propagateError = false) => {
    if (!activeProject) return;
    setBusyAction('rollback');
    try {
      const res = (await studioApi.rollbackPanel(activeProject.id, panelId, version)) as {
        image_data_url: string;
        generation_params?: Partial<PanelGenerationParams>;
      };
      const nextOv = { ...overridesRef.current, [panelId]: res.image_data_url };
      setPanelImageOverrides(nextOv);
      const curScene = sceneRef.current;
      if (curScene) {
        setScene((prev) =>
          prev
            ? {
                ...prev,
                panels: prev.panels.map((p) =>
                  p.id === panelId
                    ? {
                        ...p,
                        generation_params: mergePanelParams(p.generation_params, {
                          ...(res.generation_params || {}),
                          active_version: version,
                        }),
                      }
                    : p,
                ),
              }
            : prev,
        );
        pushHistoryEntry(curScene.bubbles, nextOv, `回滚 ${panelId} 到 v${version}`, 'human', { [panelId]: version });
      }
      // Refresh project detail, pipeline status & live 4-domain page QA after rollback (P1 #2 + QA-V2-R1-10)
      void studioApi.getProjectDetail(activeProject.id).then(setActiveProject).catch(() => {});
      void refreshPageQaQuietly(activeProject.id, currentPageRef.current);
      setPipelineRefreshToken((n) => n + 1);
      pushToast(`已回滚分格 ${panelId} 至历史版本 v${version}（画面与参数均已还原）`, 'success');
    } catch (e) {
      pushToast(`回滚失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
      if (propagateError) throw e;
    } finally {
      setBusyAction(null);
    }
  };

  const handleBgDedetailPanel = async (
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
  ) => {
    if (!activeProject || !scene) return;
    if (backends && !backends.comfyui.online) {
      pushToast('ComfyUI 当前未连接：仅背景降细节（BiRefNet + MOSS-Image）需要本地 ComfyUI 服务运行。', 'error');
      return;
    }
    setBusyAction('bg_dedetail');
    try {
      const res = await studioApi.bgDedetailPanel(activeProject.id, panelId, overrides);
      if (res.skipped) {
        pushToast(
          res.message || `已跳过 ${panelId}（前景占比 ${(res.fg_ratio * 100).toFixed(1)}%）`,
          'info',
        );
        return;
      }
      const imgSrc = res.image_data_url || res.image_url;
      if (imgSrc) {
        const nextOv = { ...overridesRef.current, [panelId]: imgSrc };
        setPanelImageOverrides(nextOv);
        const incomingGp = res.generation_params;
        const prevEntry = historyRef.current[historyIdxRef.current];
        if (prevEntry && !prevEntry.panelVersions[panelId] && incomingGp?.versions && incomingGp.versions.length >= 2) {
          prevEntry.panelVersions[panelId] = incomingGp.versions[incomingGp.versions.length - 2].version;
        }
        setScene((prev) =>
          prev
            ? {
                ...prev,
                panels: prev.panels.map((p) =>
                  p.id === panelId
                    ? {
                        ...p,
                        image_url: res.image_url || p.image_url,
                        generation_params: mergePanelParams(p.generation_params, incomingGp),
                      }
                    : p,
                ),
              }
            : prev,
        );
        const newVer =
          res.active_version ??
          incomingGp?.active_version ??
          (incomingGp?.versions && incomingGp.versions.length > 0
            ? incomingGp.versions[incomingGp.versions.length - 1].version
            : undefined);
        pushHistoryEntry(
          scene.bubbles,
          nextOv,
          `仅背景降细节 ${panelId}`,
          'human',
          typeof newVer === 'number' ? { [panelId]: newVer } : undefined,
        );
      }
      void studioApi.getProjectDetail(activeProject.id).then(setActiveProject).catch(() => {});
      setPipelineRefreshToken((n) => n + 1);
      pushToast(
        `分格 ${panelId} 仅背景降细节完成（角色保护 ${(res.fg_ratio * 100).toFixed(0)}%，已存档 v${res.active_version ?? '-'} 可回滚）`,
        'success',
      );
    } catch (e) {
      pushToast(`仅背景降细节失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyAction(null);
    }
  };

  const handleSavePagePng = useCallback(async () => {
    if (!activeProject || !scene || !canvasRef.current) return;
    setSavingPage(true);
    try {
      await saves.flush();
      const dataUrl = canvasRef.current.exportPagePngDataUrl();
      if (!dataUrl) throw new Error('画布尚未就绪');
      await studioApi.savePagePng(activeProject.id, scene.page, dataUrl);
      pushToast(`第 ${scene.page} 页高分辨率 PNG 已保存`, 'success');
    } catch (e) {
      pushToast(`保存页面失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setSavingPage(false);
    }
  }, [activeProject, pushToast, scene]);

  const handleReletter = async () => {
    if (!activeProject) return;
    setBusyAction('reletter');
    try {
      await saves.flush();
      await studioApi.reletterProject(activeProject.id);
      await loadPage(activeProject.id, currentPage);
      pushToast('智能离线避脸重排嵌字完成', 'success');
    } catch (e) {
      pushToast(`重排失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyAction(null);
    }
  };

  const handleApplyLetteringFont = useCallback(
    async (payload: {
      speech_font?: string;
      narration_font?: string;
      sfx_font?: string;
      scope: 'project' | 'page';
      page?: number;
      recompose?: boolean;
    }) => {
      const proj = activeProjectRef.current;
      if (!proj) return;
      setBusyAction(payload.scope === 'page' ? 'font_page' : 'font_project');
      try {
        await Promise.all([
          ensureFontSpecLoaded(payload.speech_font, studioFonts),
          ensureFontSpecLoaded(payload.narration_font, studioFonts),
          ensureFontSpecLoaded(payload.sfx_font, studioFonts),
        ]);
        const res = await studioApi.applyLetteringFont(proj.id, payload);
        const [updatedDetail] = await Promise.all([
          studioApi.getProjectDetail(proj.id),
          loadPage(proj.id, currentPageRef.current),
        ]);
        setActiveProject(updatedDetail);
        setFontsRevision((n) => n + 1);
        setPipelineRefreshToken((n) => n + 1);
        pushToast(
          payload.scope === 'page'
            ? `已将第 ${payload.page ?? currentPageRef.current} 页气泡切换为新字体并重绘（${res.updated_bubbles} 个气泡）`
            : `已将全项目 ${res.affected_pages.length} 页切换为新字体并重新合页（${res.updated_bubbles} 个气泡）`,
          'success',
        );
      } catch (e) {
        pushToast(`切换字体失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
      } finally {
        setBusyAction(null);
      }
    },
    [loadPage, pushToast, studioFonts],
  );

  const handleComposePdf = async () => {
    if (!activeProject) return;
    setBusyAction('compose');
    try {
      await saves.flush();
      const res = await studioApi.composeProject(activeProject.id);
      const updated = await studioApi.getProjectDetail(activeProject.id);
      setActiveProject(updated);
      pushToast(res.pdf_url ? '合页与出版级 PDF 导出完成！' : '合页完成！', 'success');
    } catch (e) {
      pushToast(`合页导出失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyAction(null);
    }
  };

  // 4-Domain Visual QA & 1-Click Auto-Repair Handlers
  const applyPageQaReportToState = useCallback((projectId: string, pg: number, rep: PageVisualQaReport) => {
    if (activeProjectRef.current?.id !== projectId) return;
    setPageQaReports((prev) => ({ ...prev, [pg]: rep }));
    const nextPanelMap: Record<string, PanelVisualQaReport> = {};
    for (const pr of rep.panel_reports || []) {
      nextPanelMap[pr.panel_id] = pr;
    }
    setPanelQaReports((prev) => ({ ...prev, ...nextPanelMap }));
    setScene((prev) =>
      prev && prev.project_id === projectId && prev.page === pg
        ? {
            ...prev,
            panels: prev.panels.map((p) => {
              const pr = nextPanelMap[p.id];
              if (!pr) return p;
              return {
                ...p,
                generation_params: {
                  ...p.generation_params,
                  qa_score: pr.score,
                  qa_feedback: pr.summary,
                  qa_domain_scores: pr.domain_scores,
                  qa_defects: pr.defects,
                  qa_unverified_dimensions: pr.unverified_dimensions,
                  qa_passed: pr.passed,
                },
              };
            }),
          }
        : prev,
    );
  }, []);

  const refreshPageQaQuietly = useCallback(
    async (projectId: string, pageNum: number) => {
      try {
        const rep = await studioApi.visualQaPage({
          project_id: projectId,
          page: pageNum,
          persist_qa: true,
        });
        applyPageQaReportToState(projectId, pageNum, rep);
      } catch {
        // non-fatal background QA refresh
      }
    },
    [applyPageQaReportToState],
  );

  const handleRunPanelQa = useCallback(
    async (panelId: string) => {
      const proj = activeProjectRef.current;
      if (!proj) return;
      setBusyQaKey(`panel:${panelId}`);
      try {
        const rep = await studioApi.visualQaPanel({
          project_id: proj.id,
          panel_id: panelId,
        });
        setPanelQaReports((prev) => ({ ...prev, [panelId]: rep }));
        setScene((prev) =>
          prev
            ? {
                ...prev,
                panels: prev.panels.map((p) =>
                  p.id === panelId
                    ? {
                        ...p,
                        generation_params: {
                          ...p.generation_params,
                          qa_score: rep.score,
                          qa_feedback: rep.summary,
                          qa_domain_scores: rep.domain_scores,
                          qa_defects: rep.defects,
                          qa_unverified_dimensions: rep.unverified_dimensions,
                          qa_passed: rep.passed,
                        },
                      }
                    : p,
                ),
              }
            : prev,
        );
        pushToast(
          `分格 ${panelId} 四维质检完成：${Math.round(rep.score)} 分（${rep.defects.length} 项建议修复）`,
          rep.passed ? 'success' : 'info',
        );
      } catch (e) {
        pushToast(`单格质检失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
      } finally {
        setBusyQaKey(null);
      }
    },
    [pushToast],
  );

  const handleRunPageQa = useCallback(async () => {
    const proj = activeProjectRef.current;
    const pg = currentPageRef.current;
    if (!proj) return;
    setBusyQaKey(`page:${pg}`);
    try {
      const rep = await studioApi.visualQaPage({
        project_id: proj.id,
        page: pg,
      });
      applyPageQaReportToState(proj.id, pg, rep);
      pushToast(
        `第 ${pg} 页全页四维质检完成：综合 ${Math.round(rep.score ?? rep.average_score)} 分（发现 ${rep.total_defects} 处待优化）`,
        rep.passed ? 'success' : 'info',
      );
    } catch (e) {
      pushToast(`全页质检失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setBusyQaKey(null);
    }
  }, [applyPageQaReportToState, pushToast]);

  const handleRunAutoRepair = useCallback(
    async (panelId: string) => {
      const proj = activeProjectRef.current;
      const sc = sceneRef.current;
      if (!proj) return;
      const prevPanel = sc?.panels.find((p) => p.id === panelId);
      const beforeUrlFallback = overridesRef.current[panelId] || prevPanel?.image_url || '';
      setBusyQaKey(`repair:${panelId}`);
      try {
        const res = await studioApi.visualQaRepair({
          project_id: proj.id,
          panel_id: panelId,
        });
        const afterUrl = res.after_image_url || res.image_url || beforeUrlFallback;
        const beforeUrl = res.before_image_url || beforeUrlFallback;
        if (afterUrl && sc) {
          const nextOv = { ...overridesRef.current, [panelId]: afterUrl };
          setPanelImageOverrides(nextOv);
          setScene((prev) =>
            prev
              ? {
                  ...prev,
                  panels: prev.panels.map((p) =>
                    p.id === panelId
                      ? {
                          ...p,
                          image_url: afterUrl,
                          generation_params: mergePanelParams(p.generation_params, {
                            ...(res.generation_params || {}),
                            qa_score: res.score_after,
                            qa_domain_scores: res.domain_scores_after || p.generation_params.qa_domain_scores,
                            qa_defects: res.defects_after ?? p.generation_params.qa_defects,
                            versions: res.versions || p.generation_params.versions,
                            active_version: res.after_version ?? p.generation_params.active_version,
                          }),
                        }
                      : p,
                  ),
                }
              : prev,
          );
          if (res.repaired && !res.rolled_back) {
            pushHistoryEntry(
              sc.bubbles,
              nextOv,
              `AI 定向修复 ${panelId}`,
              'ai',
              typeof res.after_version === 'number' ? { [panelId]: res.after_version } : undefined,
            );
          }
        }
        const repairedPage = res.page || currentPageRef.current;
        if (res.domain_scores_after) {
          const updatedPanelRep: PanelVisualQaReport = {
            project_id: proj.id,
            panel_id: panelId,
            page: repairedPage,
            passed: res.score_after >= 80,
            score: res.score_after,
            health_level: res.score_after >= 90 ? 'green' : res.score_after >= 75 ? 'amber' : 'red',
            domain_scores: res.domain_scores_after,
            defects: res.defects_after || [],
            summary:
              res.status === 'clean'
                ? '已测基础项无需修复，请结合原稿抽检'
                : res.rolled_back
                  ? '修复结果未优于原图，已自动回滚原版'
                  : `AI 定向修复完成 (${Math.round(res.score_before)} → ${Math.round(res.score_after)} 分)`,
          };
          setPanelQaReports((prev) => ({ ...prev, [panelId]: updatedPanelRep }));
          // Synchronously recompute Top PageQaHealthBar so it NEVER stays stale after repair! (P1 #2)
          setPageQaReports((prev) => {
            const existing = prev[repairedPage];
            if (!existing) return prev;
            const nextReports = existing.panel_reports.some((r) => r.panel_id === panelId)
              ? existing.panel_reports.map((r) => (r.panel_id === panelId ? updatedPanelRep : r))
              : [...existing.panel_reports, updatedPanelRep];
            const count = Math.max(1, nextReports.length);
            const avgScore = Math.round(
              nextReports.reduce((s, r) => s + (Number(r.score) || 0), 0) / count,
            );
            const avgDomain = (key: keyof typeof updatedPanelRep.domain_scores) =>
              Math.round(
                nextReports.reduce((s, r) => s + (Number(r.domain_scores?.[key]) || 100), 0) / count,
              );
            const mergedDefects = nextReports.flatMap((r) =>
              (r.defects || []).map((d) => ({ ...d, panel_id: d.panel_id || r.panel_id })),
            );
            return {
              ...prev,
              [repairedPage]: {
                ...existing,
                score: avgScore,
                average_score: avgScore,
                passed: nextReports.every((r) => r.passed) && mergedDefects.length === 0,
                health_level: avgScore >= 90 ? 'green' : avgScore >= 75 ? 'amber' : 'red',
                domain_scores: {
                  face_head: avgDomain('face_head'),
                  body_cybernetics: avgDomain('body_cybernetics'),
                  costume_props: avgDomain('costume_props'),
                  scene_environment: avgDomain('scene_environment'),
                  artifact_hygiene: avgDomain('artifact_hygiene'),
                },
                total_defects: mergedDefects.length,
                defects: mergedDefects,
                panel_reports: nextReports,
              },
            };
          });
        }
        if (beforeUrl && afterUrl && res.status !== 'clean') {
          const cmp: VisualQaRepairComparison = {
            panelId,
            label: `P${repairedPage} 分格 ${panelId}`,
            beforeImageUrl: beforeUrl,
            afterImageUrl: afterUrl,
            beforeScore: res.score_before,
            afterScore: res.score_after,
            rollbackVersion: res.before_version ?? null,
            summary: res.rolled_back
              ? '修复后得分未提升，系统已自动回滚保护原图'
              : `四维质检评分 ${Math.round(res.score_before)} → ${Math.round(res.score_after)} 分`,
            repairedDefects: (res.defects_before || []).map((d) => d.description).slice(0, 4),
          };
          setLastRepairByPanel((prev) => ({ ...prev, [panelId]: cmp }));
          setRepairComparison(cmp);
        }
        void studioApi.getProjectDetail(proj.id).then(setActiveProject).catch(() => {});
        void refreshPageQaQuietly(proj.id, repairedPage);
        setPipelineRefreshToken((n) => n + 1);
        pushToast(
          res.status === 'clean'
            ? `分格 ${panelId} 四维质检已达标 (${Math.round(res.score_after)} 分)，无需修复`
            : res.rolled_back
              ? `分格 ${panelId} 修复未优于原图，已自动回滚至原版`
              : `分格 ${panelId} AI 一键定向修复完成（${Math.round(res.score_before)} → ${Math.round(res.score_after)} 分）`,
          res.rolled_back ? 'info' : 'success',
        );
      } catch (e) {
        pushToast(`AI 定向修复失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
      } finally {
        setBusyQaKey(null);
      }
    },
    [pushHistoryEntry, pushToast, refreshPageQaQuietly],
  );

  const handleSmartLayoutBubbles = useCallback(async () => {
    const proj = activeProjectRef.current;
    const sc = sceneRef.current;
    if (!proj || !sc) return;
    setSmartBubblesBusy(true);
    try {
      await saves.flush();
      const res = await studioApi.smartLayoutBubbles(proj.id, sc.page, { recompose: true });
      if (res.scene && Array.isArray(res.scene.bubbles)) {
        const canonicalNext: PageScene = { ...res.scene, project_id: proj.id };
        setScene(canonicalNext);
        pushHistoryEntry(canonicalNext.bubbles, overridesRef.current, '一键避让人脸重排气泡', 'ai');
      }
      pushToast(
        res.relocated_count > 0
          ? `已完成智能避脸重排：自动调整了 ${res.relocated_count} 个气泡避开面部区域`
          : '本页气泡当前位置已避开人物面部，无需挪动！',
        'success',
      );
    } catch (e) {
      pushToast(`智能避脸重排失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setSmartBubblesBusy(false);
    }
  }, [pushHistoryEntry, pushToast]);

  const handleSwitchLanguage = useCallback(
    async (lang: LocalizationLangCode) => {
      const proj = activeProjectRef.current;
      const sc = sceneRef.current;
      if (!proj || !sc) return;
      setWaveABusy(true);
      waveAInFlightRef.current += 1;
      try {
        await flushPendingSceneSync(proj.id, sc.page);
        if (!await confirmLanguageUse(proj.id, lang, '预览')) return;
        const res = await studioApi.setProjectLanguage(proj.id, lang, true);
        const [det] = await Promise.all([
          studioApi.getProjectDetail(proj.id),
          loadPage(proj.id, currentPageRef.current),
        ]);
        activeProjectRef.current = det;
        setActiveProject(det);
        setPipelineRefreshToken((n) => n + 1);
        pushToast(`已无损切换至 ${res.active_language.toUpperCase()} 音轨`, 'success');
      } catch (e) {
        pushToast(`切换语言音轨失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
      } finally {
        waveAInFlightRef.current = Math.max(0, waveAInFlightRef.current - 1);
        suppressWaveAWsUntilRef.current = Date.now() + 2000;
        setWaveABusy(false);
      }
    },
    [flushPendingSceneSync, loadPage, pushToast],
  );

  const handleOpenLocalization = useCallback(
    async (lang?: LocalizationLangCode) => {
      const proj = activeProjectRef.current;
      const sc = sceneRef.current;
      if (proj && sc) {
        try {
          await flushPendingSceneSync(proj.id, sc.page);
        } catch {
          return;
        }
      }
      setLocalizationInitLang(lang || 'en');
      setLocalizationOpen(true);
    },
    [flushPendingSceneSync],
  );

  const handleOpenReader = useCallback(async () => {
    const proj = activeProjectRef.current;
    if (!proj || proj.pages.length === 0) return;
    const sc = sceneRef.current;
    if (sc) {
      try {
        await flushPendingSceneSync(proj.id, sc.page);
      } catch {
        // non-fatal
      }
    }
    setReaderOpen(true);
  }, [flushPendingSceneSync]);

  const anyModalOpen =
    Boolean(inpaintTarget) ||
    Boolean(loraHubCtx) ||
    Boolean(repairComparison) ||
    commandPaletteOpen ||
    charTemplatesOpen ||
    exportModalOpen ||
    filmstripOpen ||
    readerOpen ||
    localizationOpen ||
    shortcutsOpen ||
    wizardOpen ||
    projectSettingsOpen ||
    continueModalOpen ||
    aiBridgeOpen ||
    quickNewOpen;

  // Global Studio Keyboard Shortcuts — strictly scoped (ZERO background Canvas leak when any modal is open!)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      // Project 2100: Ctrl+K / ⌘K toggles Spatial Command Deck from anywhere!
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setCommandPaletteOpen((v) => {
          if (!v) playLivingChime();
          return !v;
        });
        return;
      }

      // Centralized top-most Escape dismissal stack (InpaintModal, CommandPaletteModal & BeforeAfterCompareModal handle their own Escape on capture!)
      if (e.key === 'Escape' && !inpaintTarget && !repairComparison && !commandPaletteOpen) {
        if (shortcutsOpen) {
          e.preventDefault();
          setShortcutsOpen(false);
          return;
        }
        if (readerOpen) {
          e.preventDefault();
          setReaderOpen(false);
          return;
        }
        if (localizationOpen) {
          e.preventDefault();
          setLocalizationOpen(false);
          return;
        }
        if (filmstripOpen) {
          e.preventDefault();
          setFilmstripOpen(false);
          return;
        }
        if (exportModalOpen) {
          e.preventDefault();
          setExportModalOpen(false);
          return;
        }
        if (charTemplatesOpen) {
          e.preventDefault();
          setCharTemplatesOpen(false);
          return;
        }
        if (loraHubCtx) {
          e.preventDefault();
          setLoraHubCtx(null);
          return;
        }
        if (quickNewOpen) {
          e.preventDefault();
          setQuickNewOpen(false);
          return;
        }
        if (aiBridgeOpen) {
          e.preventDefault();
          setAiBridgeOpen(false);
          return;
        }
        if (continueModalOpen) {
          e.preventDefault();
          setContinueModalOpen(false);
          return;
        }
        if (projectSettingsOpen) {
          e.preventDefault();
          setProjectSettingsOpen(false);
          return;
        }
        if (wizardOpen) {
          e.preventDefault();
          setWizardOpen(false);
          return;
        }
        if (progressOpen) {
          e.preventDefault();
          setProgressOpen(false);
          return;
        }
        if (swapSourcePanelId !== null) {
          e.preventDefault();
          setSwapSourcePanelId(null);
          return;
        }
        if (sourceCompareOpen) {
          e.preventDefault();
          setSourceCompareOpen(false);
          return;
        }
        if (layoutDirectorOpen) {
          e.preventDefault();
          setLayoutDirectorOpen(false);
          return;
        }
        if (zenMode) {
          e.preventDefault();
          setZenMode(false);
          return;
        }
      }

      const tag = (e.target as HTMLElement)?.tagName;
      const inInput = tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';

      // Cinema Zen Focus Mode toggle (Tab) when in Canvas with an active scene
      if (e.key === 'Tab' && !inInput && !anyModalOpen && workspaceMode === 'canvas' && sceneRef.current) {
        e.preventDefault();
        playGlassTick(0.95);
        setZenMode((v) => !v);
        return;
      }

      // `?` toggles Keyboard Shortcuts & Guide Modal from anywhere (outside text inputs & other modals!)
      if (e.key === '?' && !inInput && (!anyModalOpen || shortcutsOpen)) {
        e.preventDefault();
        setShortcutsOpen((v) => !v);
        return;
      }

      // Immediately bail out of ALL Canvas hotkeys while ANY modal is open!
      if (anyModalOpen) return;

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z' && !inInput) {
        if (workspaceMode !== 'canvas') return;
        e.preventDefault();
        if (e.shiftKey) handleRedo();
        else handleUndo();
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y' && !inInput) {
        if (workspaceMode !== 'canvas') return;
        e.preventDefault();
        handleRedo();
        return;
      }
      if (inInput || workspaceMode !== 'canvas') return;

      const k = e.key.toLowerCase();
      if (k === 'g' && activeProjectRef.current) {
        e.preventDefault();
        setFilmstripOpen((v) => !v);
      } else if (k === 'r' && activeProjectRef.current) {
        e.preventDefault();
        setPinboardOpen((v) => !v);
      } else if (k === 'v' && activeProjectRef.current && activeProjectRef.current.pages.length > 0) {
        e.preventDefault();
        setReaderOpen((v) => !v);
      } else if (k === 's') setActiveTool('select');
      else if (k === 'h') setActiveTool('pan');
      else if (k === '1') {
        e.preventDefault();
        canvasRef.current?.zoomFit();
      } else if (k === '2') {
        e.preventDefault();
        canvasRef.current?.zoom100();
      } else if (k === '3') {
        e.preventDefault();
        canvasRef.current?.zoomTo(1.5);
      } else if (k === 'b' || k === 'i') {
        const pid = selectedPanelId || sceneRef.current?.panels[0]?.id || null;
        if (pid) openPanelInpaintById(pid, 'brush');
        else
          setInpaintTarget({
            kind: 'standalone',
            projectId: '_scratch',
            targetId: 'standalone',
            label: '任意本地图像',
            imageUrl: '',
            initialParams: null,
            initialTool: 'brush',
          });
      } else if (k === 'e') {
        const pid = selectedPanelId || sceneRef.current?.panels[0]?.id || null;
        if (pid) openPanelInpaintById(pid, 'eraser');
        else
          setInpaintTarget({
            kind: 'standalone',
            projectId: '_scratch',
            targetId: 'standalone',
            label: '任意本地图像',
            imageUrl: '',
            initialParams: null,
            initialTool: 'eraser',
          });
      } else if ((e.key === 'Delete' || e.key === 'Backspace') && selectedBubbleId) {
        e.preventDefault();
        handleDeleteBubble(selectedBubbleId);
      } else if ((e.key === 'Delete' || e.key === 'Backspace') && selectedStickerId) {
        e.preventDefault();
        void handleDeleteSticker(selectedStickerId);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    aiBridgeOpen,
    anyModalOpen,
    charTemplatesOpen,
    continueModalOpen,
    exportModalOpen,
    filmstripOpen,
    readerOpen,
    localizationOpen,
    layoutDirectorOpen,
    swapSourcePanelId,
    handleDeleteBubble,
    handleDeleteSticker,
    handleRedo,
    handleUndo,
    inpaintTarget,
    loraHubCtx,
    openPanelInpaintById,
    progressOpen,
    projectSettingsOpen,
    quickNewOpen,
    repairComparison,
    selectedBubbleId,
    selectedStickerId,
    selectedPanelId,
    shortcutsOpen,
    wizardOpen,
    workspaceMode,
    zenMode,
  ]);

  const handleQuickCreateBlankProject = async () => {
    const cleanTitle = quickNewTitle.trim() || '新建分步漫画工程';
    setQuickNewBusy(true);
    try {
      const created = await studioApi.createProject({
        title: cleanTitle,
        mode: quickNewMode,
        style_preset: 'monochrome_seinen',
        generation_defaults: {
          provider: 'comfyui',
          architecture: 'anima',
          model: 'oneObsessionBranch_matureAnimaV1.safetensors',
        },
      });
      await refreshProjectsList();
      await openProject(created.project_id, 1);
      setWorkspaceMode('pipeline');
      setPipelineStep('source');
      setPipelineRefreshToken((n) => n + 1);
      setQuickNewOpen(false);
      setQuickNewTitle('');
      pushToast(`已创建分步工程「${created.title}」`, 'success');
    } catch (e) {
      pushToast(`创建失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
    } finally {
      setQuickNewBusy(false);
    }
  };

  const handleOpenLoraHub = useCallback(
    (opts: { target: 'project' | 'panel'; architecture?: string; stylePreset?: string; panelId?: string | null }) => {
      const proj = activeProjectRef.current;
      const sc = sceneRef.current;
      const activePnl =
        opts.target === 'panel'
          ? sc?.panels.find((p) => p.id === (opts.panelId || selectedPanelId)) ?? sc?.panels[0] ?? null
          : null;
      const fallbackArch =
        activePnl?.generation_params?.architecture ||
        (proj?.workbench_meta?.defaults as { architecture?: string } | undefined)?.architecture ||
        'moss_image';
      setLoraHubCtx({
        target: opts.target,
        architecture: String(opts.architecture || fallbackArch || 'moss_image'),
        stylePreset: String(opts.stylePreset || proj?.style?.preset || ''),
        panelId: activePnl?.id || opts.panelId || null,
      });
    },
    [selectedPanelId],
  );

  const handleApplyLoraFromHub = useCallback(
    async (comfyRelPath: string, recommendedWeight: number, triggerWords: string[]) => {
      const proj = activeProjectRef.current;
      const ctx = loraHubCtx;
      if (!proj) {
        pushToast('请先打开或创建一个漫画项目后再装配 LoRA', 'info');
        return;
      }
      const normKey = (s: string) => s.replace(/\\/g, '/').toLowerCase();
      const triggerText = triggerWords.filter(Boolean).join(', ');

      if (ctx?.target === 'panel' && sceneRef.current) {
        const sc = sceneRef.current;
        const pnl =
          sc.panels.find((p) => p.id === (ctx.panelId || selectedPanelId)) ?? sc.panels[0] ?? null;
        if (pnl) {
          const curLoras = pnl.generation_params.loras || [];
          const exists = curLoras.some((l) => normKey(l.name) === normKey(comfyRelPath));
          const nextLoras = exists
            ? curLoras.map((l) =>
                normKey(l.name) === normKey(comfyRelPath)
                  ? { ...l, strength: recommendedWeight, enabled: true, trigger: triggerWords[0] || l.trigger }
                  : l,
              )
            : [
                ...curLoras,
                {
                  name: comfyRelPath,
                  strength: recommendedWeight,
                  enabled: true,
                  trigger: triggerWords[0] || '',
                },
              ];
          try {
            const res = await studioApi.savePanelParams(proj.id, pnl.id, { loras: nextLoras });
            setScene((prev) =>
              prev
                ? {
                    ...prev,
                    panels: prev.panels.map((p) =>
                      p.id === pnl.id
                        ? {
                            ...p,
                            generation_params: mergePanelParams(
                              p.generation_params,
                              res.generation_params || { loras: nextLoras },
                            ),
                          }
                        : p,
                    ),
                  }
                : prev,
            );
            pushToast(
              `已装配 LoRA 到分格 ${pnl.id}（权重 ${recommendedWeight.toFixed(2)}${triggerText ? ` · 触发词: ${triggerText}` : ''}）`,
              'success',
            );
          } catch (e) {
            pushToast(`装配 LoRA 失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
          }
          return;
        }
      }

      // Default: apply to active project's generation_defaults.loras
      try {
        const cfg = await studioApi.getProjectConfig(proj.id);
        const curLoras = cfg.generation_defaults.loras || [];
        const exists = curLoras.some((l) => normKey(l.name) === normKey(comfyRelPath));
        const nextLoras = exists
          ? curLoras.map((l) =>
              normKey(l.name) === normKey(comfyRelPath)
                ? { ...l, strength: recommendedWeight, enabled: true, trigger: triggerWords[0] || l.trigger }
                : l,
            )
          : [
              ...curLoras,
              {
                name: comfyRelPath,
                strength: recommendedWeight,
                enabled: true,
                trigger: triggerWords[0] || '',
              },
            ];
        await studioApi.updateProjectConfig(proj.id, {
          generation_defaults: {
            loras: nextLoras,
          },
        });
        setPipelineRefreshToken((n) => n + 1);
        void studioApi.getProjectDetail(proj.id).then(setActiveProject).catch(() => {});
        pushToast(
          `已装配 LoRA 到项目「${proj.title}」默认配置（权重 ${recommendedWeight.toFixed(2)}${triggerText ? ` · 触发词: ${triggerText}` : ''}）`,
          'success',
        );
      } catch (e) {
        pushToast(`装配项目 LoRA 失败: ${e instanceof Error ? e.message : String(e)}`, 'error');
      }
    },
    [loraHubCtx, pushToast, selectedPanelId],
  );

  const selectedBubble = scene?.bubbles.find((b) => b.id === selectedBubbleId) ?? null;
  const selectionLabel = selectedBubble
    ? `气泡: ${selectedBubble.text.slice(0, 10)}`
    : selectedPanelId
      ? `分格: ${selectedPanelId}`
      : '';

  return (
    <div className="h-screen w-screen overflow-hidden flex flex-col bg-studio-app text-studio-text select-none">
      {/* Top Studio Bar (cleanly slides away in Cinema Zen Focus Mode) */}
      {!zenMode && (
      <TopBar
        daemon={daemon}
        isDesktop={hasDesktopBridge() || Boolean(desktopInfo?.is_desktop)}
        backends={backends}
        wsConnected={wsConnected}
        projects={projects}
        activeProject={activeProject}
        currentPage={currentPage}
        workspaceMode={workspaceMode}
        studioMode={studioMode}
        activeJob={activeJob}
        theme={theme}
        onChangeWorkspaceMode={(m) => {
          setWorkspaceMode(m);
          if (m === 'pipeline') {
            setPipelineRefreshToken((n) => n + 1);
          } else if (m === 'canvas' && activeProject) {
            void studioApi
              .getProjectDetail(activeProject.id)
              .then((det) => setActiveProject(det))
              .catch(() => {});
            void loadPage(activeProject.id, currentPage || 1);
          }
        }}
        onChangeStudioMode={(m) => {
          setStudioMode(m);
          pushToast(
            m === 'easy'
              ? '已切换至「新手引导模式」：已折叠底层参数，专注 5 步轻松创作漫画'
              : '已切换至「专业工作台模式」：已展开全参数精修、7 步管线与 MCP 命令总线',
            'info',
          );
        }}
        onSelectProject={(pid) => {
          void openProject(pid, 1);
        }}
        onSelectPage={(pg) => {
          if (activeProject) {
            playPageSwoosh(pg >= currentPage ? 'next' : 'prev');
            void loadPage(activeProject.id, pg);
          }
        }}
        onCreateProject={() => {
          setProjectSettingsMode('create');
          setProjectSettingsOpen(true);
        }}
        onOpenProjectSettings={() => {
          setProjectSettingsMode('edit');
          setProjectSettingsOpen(true);
        }}
        onOpenCharacterTemplates={() => {
          setTemplateLibTab('characters');
          setCharTemplatesInitialId(null);
          setCharTemplatesOpen(true);
        }}
        onOpenContinuePages={() => {
          setContinueInitialTab('continue');
          setContinueRegenPages([]);
          setContinueModalOpen(true);
        }}
        onOpenWizard={() => {
          setWizardInitialMode('novel2manga');
          setWizardOpen(true);
        }}
        onOpenProgress={() => {
          setProgressTab('pages');
          setProgressOpen(true);
        }}
        onOpenExportModal={openExport}
        onOpenReader={() => void handleOpenReader()}
        onOpenLocalization={() => void handleOpenLocalization('en')}
        onOpenAiBridge={() => setAiBridgeOpen(true)}
        onOpenCommandPalette={() => {
          playLivingChime();
          setCommandPaletteOpen(true);
        }}
        onOpenShortcuts={() => setShortcutsOpen(true)}
        onToggleTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
        onGoHome={() => {
          setActiveProject(null);
          setScene(null);
          setSourceCompareOpen(false);
          setWorkspaceMode('canvas');
        }}
        onRefreshBackends={handleRefreshBackends}
        onToast={pushToast}
      />
      )}

      {/* Main Studio Workspace */}
      <div className="flex-1 min-h-0 flex overflow-hidden relative">
        {!zenMode && (
        <LeftToolRail
          activeTool={activeTool}
          workspaceMode={workspaceMode}
          studioMode={studioMode}
          pagesDrawerOpen={pagesDrawerOpen}
          pinboardOpen={pinboardOpen}
          onSelectTool={(t) => {
            setActiveTool(t);
            if (workspaceMode !== 'canvas') setWorkspaceMode('canvas');
          }}
          onToggleWorkspaceMode={() => {
            const nextMode = workspaceMode === 'canvas' ? 'pipeline' : 'canvas';
            setWorkspaceMode(nextMode);
            if (nextMode === 'pipeline') {
              setPipelineRefreshToken((n) => n + 1);
            } else if (activeProject) {
              void studioApi
                .getProjectDetail(activeProject.id)
                .then((det) => setActiveProject(det))
                .catch(() => {});
              void loadPage(activeProject.id, currentPage || 1);
            }
          }}
          onAddBubble={(kind) => {
            if (workspaceMode !== 'canvas') setWorkspaceMode('canvas');
            handleAddBubble(kind);
          }}
          onOpenInpaint={() => {
            const pid = selectedPanelId || scene?.panels[0]?.id || null;
            if (pid) openPanelInpaintById(pid);
            else
              setInpaintTarget({
                kind: 'standalone',
                projectId: '_scratch',
                targetId: 'standalone',
                label: '任意本地图像',
                imageUrl: '',
                initialParams: null,
              });
          }}
          onOpenStandaloneInpaint={() =>
            setInpaintTarget({
              kind: 'standalone',
              projectId: '_scratch',
              targetId: 'standalone',
              label: '任意本地图像',
              imageUrl: '',
              initialParams: null,
            })
          }
          onTogglePagesDrawer={() => setPagesDrawerOpen((v) => !v)}
          onOpenReader={() => void handleOpenReader()}
          onOpenFilmstripWall={() => activeProject && setFilmstripOpen(true)}
          onTogglePinboard={() => setPinboardOpen((v) => !v)}
          onOpenWizard={() => {
            setWizardStarterStory(null);
            setWizardOpen(true);
          }}
          onOpenProgress={() => setProgressOpen(true)}
          onOpenAiBridge={() => setAiBridgeOpen(true)}
          onOpenShortcuts={() => setShortcutsOpen(true)}
        />
        )}

        {bootstrapping ? (
          <div className="flex-1 min-w-0 flex items-center justify-center studio-dot-grid">
            <div className="rounded-2xl bg-studio-panel border border-studio-border px-6 py-4 shadow-float flex items-center gap-3 text-xs text-studio-secondary">
              <Loader2 className="w-4 h-4 animate-spin studio-accent-text" />
              <span>正在连接 MangaFlowStudio 工作台…</span>
            </div>
          </div>
        ) : workspaceMode === 'pipeline' ? (
          <PipelineWorkspace
            projectId={activeProject?.id || null}
            studioMode={studioMode}
            refreshToken={pipelineRefreshToken}
            initialStep={pipelineStep}
            onStepChange={setPipelineStep}
            backends={backends}
            styles={styles}
            proPresets={proPresets}
            fonts={studioFonts}
            defaultFonts={defaultFonts}
            workspaceSources={workspaceSources}
            onSwitchToCanvas={(pg, pid) => {
              setWorkspaceMode('canvas');
              if (activeProject) {
                const targetPg = pg || currentPage || 1;
                void studioApi
                  .getProjectDetail(activeProject.id)
                  .then((det) => setActiveProject(det))
                  .catch(() => {});
                void loadPage(activeProject.id, targetPg).then(() => {
                  if (pid) setSelectedPanelId(pid);
                });
              } else if (pid) {
                setSelectedPanelId(pid);
              }
            }}
            onOpenInpaintTarget={(t) => setInpaintTarget(t)}
            onShowRepairComparison={(cmp) => {
              setLastRepairByPanel((prev) => ({ ...prev, [cmp.panelId]: cmp }));
              setRepairComparison(cmp);
            }}
            onOpenExportModal={openExport}
            onJobStarted={(jobId) => {
              void studioApi.getJob(jobId).then((job) => {
                setActiveJob(job);
                setProgressTab('pages');
                setProgressOpen(true);
                void refreshProjectsList();
              });
            }}
            onOpenProgress={() => setProgressOpen(true)}
            onCreateNewProject={() => {
              setQuickNewTitle('');
              setQuickNewMode('novel2manga');
              setQuickNewOpen(true);
            }}
            onProjectMutated={async () => {
              await refreshProjectsList();
              if (activeProjectRef.current) {
                await openProject(activeProjectRef.current.id, currentPageRef.current);
              }
            }}
            onRefreshBackends={handleRefreshBackends}
            onOpenLoraHub={(ctx) =>
              handleOpenLoraHub({
                target: 'project',
                architecture: ctx?.architecture,
                stylePreset: ctx?.stylePreset,
              })
            }
            onOpenCharacterTemplates={(tplId) => {
              setTemplateLibTab('characters');
              setCharTemplatesInitialId(tplId || null);
              setCharTemplatesOpen(true);
            }}
            onToast={pushToast}
          />
        ) : (
          <>
            <LeftPagesDrawer
              open={pagesDrawerOpen}
              project={activeProject}
              currentPage={currentPage}
              onSelectPage={(pg) => {
          if (activeProject) {
            playPageSwoosh(pg >= currentPage ? 'next' : 'prev');
            void loadPage(activeProject.id, pg);
          }
        }}
              onContinuePages={() => {
                setContinueInitialTab('continue');
                setContinueRegenPages([]);
                setContinueModalOpen(true);
              }}
              onRegeneratePage={(pg) => {
                setContinueInitialTab('regenerate');
                setContinueRegenPages([pg]);
                setContinueModalOpen(true);
              }}
              onOpenProjectSettings={() => {
                setProjectSettingsMode('edit');
                setProjectSettingsOpen(true);
              }}
              onClose={() => setPagesDrawerOpen(false)}
            />

            {/* Center Column: Full-Width Page 4-Domain QA Bar above [Character Pinboard Dock + Canvas Stage] */}
            <main className="relative flex-1 min-w-0 flex flex-col overflow-hidden">
              {activeProject && scene && !zenMode && (
                <PageQaHealthBar
                  pageNum={currentPage}
                  totalPages={activeProject.pages.length || 1}
                  pageReport={pageQaReports[currentPage] || null}
                  busyPageQa={busyQaKey === `page:${currentPage}`}
                  busyRepair={Boolean(busyQaKey?.startsWith('repair:'))}
                  hasFlaggedPanel={Boolean(
                    pageQaReports[currentPage]?.defects?.length ||
                      (selectedPanelId && panelQaReports[selectedPanelId]?.defects?.length),
                  )}
                  pinboardOpen={pinboardOpen}
                  livingCount={
                    Object.values(livingPanelsMap).filter(
                      (e) => e.page === currentPage && e.mode !== 'static',
                    ).length
                  }
                  totalPanels={scene.panels.length}
                  onRunPageQa={() => void handleRunPageQa()}
                  onOpenReader={() => void handleOpenReader()}
                  onOpenFilmstripWall={() => setFilmstripOpen(true)}
                  onTogglePinboard={() => setPinboardOpen((v) => !v)}
                  onOpenExportModal={openExport}
                  onRepairFlaggedPanel={() => {
                    const firstDefPanel =
                      pageQaReports[currentPage]?.defects?.[0]?.panel_id ||
                      selectedPanelId ||
                      scene.panels[0]?.id;
                    if (firstDefPanel) void handleRunAutoRepair(firstDefPanel);
                  }}
                />
              )}

              <div className="relative flex-1 min-h-0 flex overflow-hidden">
                {/* Floating Character Reference Pinboard Dock (shortcut R) */}
                <CharacterPinboardDock
                  open={pinboardOpen && Boolean(activeProject)}
                  project={activeProject}
                  scene={scene}
                  refreshToken={pipelineRefreshToken}
                  onClose={() => setPinboardOpen(false)}
                />

                <div className="relative flex-1 min-w-0 min-h-0 flex overflow-hidden">
                  <BubbleQuickToolbar
                    bubble={selectedBubble}
                    smartLayoutBusy={smartBubblesBusy}
                    sfxStyles={sfxCatalog?.sfx_styles}
                    onUpdateBubble={handleUpdateBubble}
                    onSmartLayoutPage={() => void handleSmartLayoutBubbles()}
                  />

                  <MangaCanvas
                  ref={canvasRef}
                  scene={scene}
                  panelImageOverrides={panelImageOverrides}
                  selectedPanelId={selectedPanelId}
                  selectedBubbleId={selectedBubbleId}
                  selectedStickerId={selectedStickerId}
                  swapSourcePanelId={swapSourcePanelId}
                  activeTool={activeTool}
                  theme={theme}
                  modalsOpen={anyModalOpen}
                  fonts={studioFonts}
                  fontsRevision={fontsRevision}
                  sfxStyles={sfxCatalog?.sfx_styles}
                  starterStories={starterStories}
                  projects={projects}
                  recentProject={projects.find((p) => p.pages_count > 0) || projects[0] || null}
                  onOpenRecentProject={(pid) => void openProject(pid, 1)}
                  onSelectPanel={(pid) => {
                    if (swapSourcePanelId !== null) {
                      if (!swapSourcePanelId) {
                        setSwapSourcePanelId(pid);
                        pushToast(`已选择第 1 个画格 ${pid}，请再点击目标画格完成互换`, 'info');
                      } else if (swapSourcePanelId === pid) {
                        setSwapSourcePanelId(null);
                      } else {
                        void handleSwapPanels(swapSourcePanelId, pid);
                      }
                      return;
                    }
                    setSelectedPanelId(pid);
                    setInspectorTab('params');
                  }}
                  onSelectBubble={(bid) => {
                    setSelectedBubbleId(bid);
                    if (bid) setInspectorTab('lettering');
                  }}
                  onSelectSticker={(sid) => {
                    setSelectedStickerId(sid);
                    if (sid) setInspectorTab('lettering');
                  }}
                  onBubblesModified={handleBubblesModified}
                  onStickersModified={handleStickersModified}
                  onCancelSwapMode={() => setSwapSourcePanelId(null)}
                  onZoomChange={setZoom}
                  onOpenWizard={() => {
                    setWizardStarterStory(null);
                    setWizardOpen(true);
                  }}
                  onSelectStarterStory={(st) => {
                    setWizardStarterStory(st);
                    setWizardOpen(true);
                  }}
                  onStartSpotlightTour={() => setSpotlightTourOpen(true)}
                  onOpenGuidedPipeline={() => {
                    setWorkspaceMode('pipeline');
                    setPipelineStep('source');
                  }}
                />

                {scene && (
                  <>
                    <SourceCompareOverlay
                      open={sourceCompareOpen}
                      pageNum={currentPage}
                      origin={scene.source_page_numbers?.length || scene.source_page_number
                        ? scene : activeProject?.pages.find((p) => p.page === currentPage)}
                      sourceImageUrl={
                        scene.source_page_url ||
                        activeProject?.pages.find((p) => p.page === currentPage)?.source_page_url ||
                        (activeProject ? studioApi.getProjectSourcePageUrl(activeProject.id, currentPage) : '')
                      }
                      redrawnImageUrl={
                        sourceCompareSnapshot ||
                        activeProject?.pages.find((p) => p.page === currentPage)?.composed_url ||
                        activeProject?.pages.find((p) => p.page === currentPage)?.preview_url ||
                        ''
                      }
                      onClose={() => setSourceCompareOpen(false)}
                    />

                    <LayoutDirectorPopover
                      open={layoutDirectorOpen}
                      scene={scene}
                      selectedPanelId={selectedPanelId}
                      templates={pageTemplates}
                      busy={waveABusy}
                      swapSourcePanelId={swapSourcePanelId}
                      onApplyTemplate={(tplId) => void handleApplyLayoutTemplate(tplId)}
                      onToggleSwapMode={() => {
                        setSwapSourcePanelId((prev) => {
                          if (prev !== null) return null;
                          setLayoutDirectorOpen(false);
                          const startId = selectedPanelId || '';
                          pushToast(
                            startId
                              ? `互换模式：已选 ${startId}，请点击另一画格互换（Esc 取消）`
                              : '互换模式：请依次点击两个画格（Esc 取消）',
                            'info',
                          );
                          return startId;
                        });
                      }}
                      onUpdatePageStyle={(patch) => void handleUpdatePageStyle(patch)}
                      onClose={() => setLayoutDirectorOpen(false)}
                    />

                    {/* Project 2100 Director Beat & Living-Panel Micro-Timeline above Floating Dock */}
                    {scene.panels.length > 0 && !sourceCompareOpen && (
                      <div className="pointer-events-none absolute bottom-[62px] left-1/2 -translate-x-1/2 z-20 max-w-[calc(100%-130px)] flex justify-center">
                        <div className="pointer-events-auto">
                          <DirectorTimelineStrip
                            panels={scene.panels.map((p, idx) => ({ ...p, index_in_page: idx }))}
                            livingMap={livingPanelsMap}
                            waveformMap={pageWaveformMap}
                            selectedPanelId={selectedPanelId}
                            pageNumber={currentPage}
                            compact
                            theme={theme}
                            onSelectPanel={(pid) => {
                              playGlassTick(1.04);
                              setSelectedPanelId(pid);
                            }}
                            onToggleLiving={(pid, nextActive, suggestedPreset: LivingPanelPresetId) => {
                              if (!activeProject) return;
                              playLivingChime();
                              const normArchetype = normalizeLivingArchetype(suggestedPreset);
                              const presetToSend =
                                normArchetype === 'static' || normArchetype === 'gflow_ai_living'
                                  ? 'parallax_dolly'
                                  : normArchetype;
                              void studioApi
                                .setLivingPanel(activeProject.id, {
                                  page: currentPage || 1,
                                  panel_id: pid,
                                  mode: nextActive ? 'living_fx' : 'static',
                                  preset: presetToSend,
                                  atmosphere:
                                    presetToSend === 'atmosphere_depth'
                                      ? inferAtmosphereKind(undefined, suggestedPreset)
                                      : undefined,
                                  intensity: 0.72,
                                  loop: true,
                                })
                                .then((res) => {
                                  if (res.panels) setLivingPanelsMap(res.panels);
                                  pushToast(
                                    nextActive
                                      ? `分格 ${pid} 已启用 2.5D 动态演出`
                                      : `分格 ${pid} 已切回静态原画`,
                                    'success',
                                  );
                                })
                                .catch((e) =>
                                  pushToast(`切换动态分格失败: ${e instanceof Error ? e.message : String(e)}`, 'error'),
                                );
                            }}
                          />
                        </div>
                      </div>
                    )}

                    {/* Project 2100 AI Director Liquid-Light Plasma Companion Orb — docked cleanly bottom-left away from RightInspector */}
                    {!sourceCompareOpen && (
                      <div className="absolute bottom-[68px] left-4 z-30">
                        <AiDirectorOrb
                          busy={Boolean(busyAction || busyQaKey || activeJob?.status === 'running')}
                          theme={theme}
                          placement="top-right"
                          onAutoLiving={() => {
                            if (!activeProject) return;
                            void studioApi
                              .autoPopulateLivingPanels(activeProject.id, {
                                overwrite: false,
                                max_per_page: 1,
                                target_ratio: 0.18,
                              })
                              .then((res) => {
                                if (res.panels) setLivingPanelsMap(res.panels);
                                pushToast(
                                  `已按黄金稀疏法则精选 ${res.configured_living_count ?? ''} 个 2.5D 高光动态格（零抖动）！`,
                                  'success',
                                );
                              })
                              .catch((e) =>
                                pushToast(`智能分配动态格失败: ${e instanceof Error ? e.message : String(e)}`, 'error'),
                              );
                          }}
                          onOpenReader={() => void handleOpenReader()}
                          onOpenCommandDeck={() => setCommandPaletteOpen(true)}
                          onReleaseVram={() => {
                            void studioApi
                              .releaseVram()
                              .then((res) => pushToast(res.message || '已释放本地 GPU 显存', 'success'))
                              .catch((e) =>
                                pushToast(`释放显存失败: ${e instanceof Error ? e.message : String(e)}`, 'error'),
                              );
                          }}
                        />
                      </div>
                    )}

                <CanvasFloatingBar
                  zoom={zoom}
                  canUndo={historyIdx > 0}
                  canRedo={historyIdx < history.length - 1}
                  undoLabel={history[historyIdx]?.label || ''}
                  redoLabel={history[historyIdx + 1]?.label || ''}
                  historyEntries={history.map((h, i) => ({ index: i, label: h.label, origin: h.origin }))}
                  historyIdx={historyIdx}
                  selectionLabel={selectionLabel}
                  saving={savingPage}
                  layoutDirectorOpen={layoutDirectorOpen}
                  swapModeActive={swapSourcePanelId !== null}
                  hasSourcePage={Boolean(
                    scene.has_source_page ||
                      scene.source_page_url ||
                      activeProject?.pages.find((p) => p.page === currentPage)?.has_source_page ||
                      activeProject?.pages.find((p) => p.page === currentPage)?.source_page_url,
                  )}
                  sourceCompareOpen={sourceCompareOpen}
                  zenMode={zenMode}
                  onZoomIn={() => canvasRef.current?.zoomIn()}
                  onZoomOut={() => canvasRef.current?.zoomOut()}
                  onZoomFit={() => canvasRef.current?.zoomFit()}
                  onZoom100={() => canvasRef.current?.zoom100()}
                  onUndo={handleUndo}
                  onRedo={handleRedo}
                  onJumpHistory={handleJumpHistory}
                  onToggleLayoutDirector={() => setLayoutDirectorOpen((v) => !v)}
                  onToggleSourceCompare={() => {
                    setSourceCompareOpen((openNow) => {
                      if (!openNow) {
                        const snap = canvasRef.current?.exportPagePngDataUrl() || '';
                        setSourceCompareSnapshot(snap);
                      }
                      return !openNow;
                    });
                  }}
                  onToggleZenMode={() => setZenMode((v) => !v)}
                  onSavePagePng={() => void handleSavePagePng()}
                />
              </>
            )}
            </div>
          </div>
        </main>

        {/* Right Tabbed Inspector — cleanly hidden during Empty Welcome Launchpad & Zen Focus Mode so the 2100 stage breathes panoramically! */}
        {Boolean(scene) && !zenMode && (
        <RightInspector
              activeTab={inspectorTab}
              onTabChange={setInspectorTab}
              studioMode={studioMode}
              backends={backends}
              project={activeProject}
              scene={scene}
              currentPage={currentPage}
              selectedPanelId={selectedPanelId}
              selectedBubble={selectedBubble}
              busyAction={busyAction}
              panelQaReport={
                selectedPanelId
                  ? panelQaReports[selectedPanelId] || null
                  : scene?.panels[0]
                    ? panelQaReports[scene.panels[0].id] || null
                    : null
              }
              busyPanelQa={Boolean(busyQaKey?.startsWith('panel:'))}
              busyPageQa={Boolean(busyQaKey?.startsWith('page:'))}
              busyRepair={Boolean(busyQaKey?.startsWith('repair:'))}
              hasRepairComparison={Boolean(
                selectedPanelId ? lastRepairByPanel[selectedPanelId] : false,
              )}
              repairRollbackVersion={
                selectedPanelId ? lastRepairByPanel[selectedPanelId]?.rollbackVersion ?? null : null
              }
              onRunPanelQa={handleRunPanelQa}
              onRunPageQa={handleRunPageQa}
              onRunAutoRepair={handleRunAutoRepair}
              onOpenRepairComparison={() => {
                if (selectedPanelId && lastRepairByPanel[selectedPanelId]) {
                  setRepairComparison(lastRepairByPanel[selectedPanelId]);
                }
              }}
              onOpenExportModal={openExport}
              onSelectPanel={(pid) => setSelectedPanelId(pid)}
              onSelectPage={(pg) => {
          if (activeProject) {
            playPageSwoosh(pg >= currentPage ? 'next' : 'prev');
            void loadPage(activeProject.id, pg);
          }
        }}
              onSaveParams={handleSaveParams}
              onRegeneratePanel={handleRegeneratePanel}
              onOpenInpaint={openPanelInpaintById}
              onRollbackPanel={handleRollbackPanel}
              onBgDedetailPanel={handleBgDedetailPanel}
              onAddBubble={handleAddBubble}
              onUpdateBubble={handleUpdateBubble}
              onDeleteBubble={handleDeleteBubble}
              onReletter={handleReletter}
              onSavePagePng={handleSavePagePng}
              onComposePdf={handleComposePdf}
              fonts={studioFonts}
              defaultFonts={defaultFonts}
              onApplyLetteringFont={handleApplyLetteringFont}
              onRefreshBackends={handleRefreshBackends}
              onOpenLoraHub={(ctx) =>
                handleOpenLoraHub({
                  target: 'panel',
                  architecture: ctx?.architecture,
                  panelId: selectedPanelId,
                })
              }
              onOpenStyleTemplates={openStyleTemplatesModal}
              sfxCatalog={sfxCatalog}
              directorChipsCatalog={directorChipsCatalog}
              pageTemplates={pageTemplates}
              swapSourcePanelId={swapSourcePanelId}
              waveABusy={waveABusy}
              onInsertStyledSfx={handleInsertStyledSfx}
              onApplySfxStyle={(bid, styleId) => {
                const styles = sfxCatalog?.sfx_styles?.length ? sfxCatalog.sfx_styles : FALLBACK_SFX_STYLES;
                const st = styles.find((s) => s.id === styleId);
                handleUpdateBubble(bid, {
                  sfx_style: styleId,
                  fill: st?.fill || '#ef4444',
                  sfx_outline_color: st?.outline || '#ffffff',
                  sfx_shadow: true,
                  sfx_scale_y: st?.scale_y || 1.12,
                });
              }}
              onSetPanelFx={(pid, layers) => void handleSetPanelFx(pid, layers)}
              onAddSticker={(kind, color, size) => void handleAddSticker(kind, color, size)}
              onDeleteSticker={(sid) => void handleDeleteSticker(sid)}
              onApplyLayoutTemplate={(tplId) => void handleApplyLayoutTemplate(tplId)}
              onToggleSwapMode={() => {
                setSwapSourcePanelId((prev) => {
                  if (prev !== null) return null;
                  const startId = selectedPanelId || '';
                  pushToast(
                    startId
                      ? `互换模式：已选 ${startId}，请点击另一画格互换（Esc 取消）`
                      : '互换模式：请依次点击两个画格（Esc 取消）',
                    'info',
                  );
                  return startId;
                });
              }}
              onUpdatePageStyle={(patch) => void handleUpdatePageStyle(patch)}
              onApplyDirectorChips={handleApplyDirectorChips}
              onCompareVersions={handleCompareVersions}
              activeLanguage={scene?.active_language || activeProject?.active_language || 'zh'}
              availableLanguages={
                scene?.available_languages || activeProject?.available_languages || ['zh']
              }
              onSwitchLanguage={handleSwitchLanguage}
              onOpenLocalizationModal={(lang) => void handleOpenLocalization(lang || 'en')}
              onJumpToPagePanel={(pg, pid) => {
                if (!activeProject) return;
                if (pg !== currentPage) {
                  playPageSwoosh(pg >= currentPage ? 'next' : 'prev');
                  void loadPage(activeProject.id, pg).then(() => {
                    if (pid) {
                      setSelectedPanelId(pid);
                      setInspectorTab('params');
                    }
                  });
                } else if (pid) {
                  setSelectedPanelId(pid);
                  setInspectorTab('params');
                }
              }}
              onBatchSetBubbleOrientation={(orient) => {
                if (!scene) return;
                const nextBubbles = scene.bubbles.map((b) =>
                  b.kind === 'sfx' || b.kind === 'title' ? b : { ...b, orientation: orient },
                );
                handleBubblesModified(nextBubbles, orient === 'vertical' ? '整页切换为竖排' : '整页切换为横排');
                pushToast(
                  orient === 'vertical' ? '已将本页全部对白切换为竖排' : '已将本页全部对白切换为横排',
                  'success',
                );
              }}
              onReloadCurrentPage={async () => {
                if (!activeProject) return;
                await loadPage(activeProject.id, currentPage || 1);
              }}
              onToast={pushToast}
            />
        )}
          </>
        )}
      </div>

      {/* Modals & Drawers */}
      <ProjectSettingsModal
        open={projectSettingsOpen}
        mode={projectSettingsMode}
        projectId={activeProject?.id || null}
        backends={backends}
        styles={styles}
        workspaceSources={workspaceSources}
        onClose={() => setProjectSettingsOpen(false)}
        onSaved={(cfg, created) => {
          void refreshProjectsList();
          void openProject(cfg.project_id, created ? 1 : currentPage).then(() => {
            if (!created) setPipelineRefreshToken((n) => n + 1);
          });
          pushToast(
            created
              ? `已创建漫画项目「${cfg.title}」，可进入「分步流程」逐步创作或点击「续写 / 绘页」`
              : `已保存「${cfg.title}」的项目设定与默认配置`,
            'success',
          );
        }}
      />

      <ContinuePagesModal
        open={continueModalOpen}
        projectId={activeProject?.id || null}
        initialTab={continueInitialTab}
        initialRegenPages={continueRegenPages}
        backends={backends}
        onClose={() => setContinueModalOpen(false)}
        onOpenSettings={() => {
          setProjectSettingsMode('edit');
          setProjectSettingsOpen(true);
        }}
        onJobStarted={(jobId) => {
          void studioApi.getJob(jobId).then((job) => {
            setActiveJob(job);
            setProgressTab('pages');
            setProgressOpen(true);
            void refreshProjectsList();
          });
        }}
      />

      <GenerateWizardModal
        open={wizardOpen}
        initialMode={wizardInitialMode}
        studioMode={studioMode}
        backends={backends}
        styles={styles}
        proPresets={proPresets}
        styleTemplates={styleTemplates}
        starterStories={starterStories}
        initialStarterStory={wizardStarterStory}
        workspaceSources={workspaceSources}
        onClose={() => {
          setWizardOpen(false);
          setWizardStarterStory(null);
        }}
        onJobStarted={(job) => {
          setActiveJob(job);
          setProgressTab('pages');
          setProgressOpen(true);
          void refreshProjectsList();
        }}
        onOpenAiBridge={() => setAiBridgeOpen(true)}
        onOpenStyleTemplates={openStyleTemplatesModal}
      />

      <LiveProgressDrawer
        open={progressOpen}
        job={activeJob}
        activeTab={progressTab}
        onTabChange={setProgressTab}
        onJobUpdate={handleJobUpdate}
        onOpenProjectPage={(pid, pg) => {
          setWorkspaceMode('canvas');
          void openProject(pid, pg);
        }}
        onJumpToGateReview={(pid, gateId) => {
          if (gateId === 'gate_6_page1_anchor') {
            setWorkspaceMode('canvas');
            void openProject(pid, 1);
          } else if (gateId === 'gate_5_storyboard') {
            setWorkspaceMode('pipeline');
            setPipelineStep('storyboard');
            void openProject(pid, 1);
          } else {
            setWorkspaceMode('pipeline');
            setPipelineStep('bible');
            void openProject(pid, 1);
          }
        }}
        onClose={() => setProgressOpen(false)}
      />

      {activeJob &&
        !progressOpen &&
        (activeJob.status === 'paused' ||
          activeJob.phase === 'awaiting_confirmation' ||
          Boolean(activeJob.awaiting_gate)) && (
          <button
            type="button"
            data-testid="floating-paused-gate-pill"
            onClick={() => setProgressOpen(true)}
            className="fixed bottom-5 left-5 z-40 px-3.5 py-2 rounded-full bg-amber-500 text-slate-950 font-semibold text-xs shadow-lg hover:bg-amber-400 flex items-center gap-2 transition"
          >
            <span className="w-2 h-2 rounded-full bg-slate-950 animate-pulse" />
            <span>已暂停等待确认 · 点击返回继续生成</span>
          </button>
        )}

      {inpaintTarget && (
        <InpaintModal
          key={`${inpaintTarget.kind}:${inpaintTarget.targetId}:${inpaintTarget.imageUrl}`}
          open={true}
          studioMode={studioMode}
          target={inpaintTarget}
          projectDetail={activeProject}
          backends={backends}
          onClose={() => setInpaintTarget(null)}
          onInpaintComplete={handleInpaintComplete}
          onRollbackPanel={async (_projId, panelId, ver) => {
            await handleRollbackPanel(panelId, ver, true);
          }}
          onRefreshBackends={handleRefreshBackends}
        />
      )}

      <ExportPublishModal
        open={exportModalOpen}
        project={activeProject}
        currentPage={currentPage}
        onClose={() => setExportModalOpen(false)}
        onExported={async () => {
          if (activeProjectRef.current) {
            const det = await studioApi.getProjectDetail(activeProjectRef.current.id);
            setActiveProject(det);
            setPipelineRefreshToken((n) => n + 1);
          }
        }}
        onToast={pushToast}
      />

      <BeforeAfterCompareModal
        open={Boolean(repairComparison)}
        comparison={repairComparison}
        rollingBack={busyAction === 'rollback'}
        onKeep={() => setRepairComparison(null)}
        onRollback={async (panelId, version) => {
          await handleRollbackPanel(panelId, version);
          setRepairComparison(null);
        }}
        onClose={() => setRepairComparison(null)}
      />

      <ShortcutsModal
        open={shortcutsOpen}
        studioMode={studioMode}
        onToggleStudioMode={() => setStudioMode((m) => (m === 'easy' ? 'pro' : 'easy'))}
        onStartSpotlightTour={() => setSpotlightTourOpen(true)}
        onClose={() => setShortcutsOpen(false)}
      />

      <FilmstripWallModal
        open={filmstripOpen}
        project={activeProject}
        currentPage={currentPage}
        projectQaReport={projectQaReport}
        onUpdateProjectQa={(rep) => setProjectQaReport(rep)}
        onJumpToPagePanel={(pg, pid) => {
          setWorkspaceMode('canvas');
          if (activeProject) {
            void loadPage(activeProject.id, pg).then(() => {
              if (pid) {
                setSelectedPanelId(pid);
                setInspectorTab('params');
              }
            });
          }
        }}
        onPageRepaired={async (res) => {
          if (activeProjectRef.current) {
            const pid = activeProjectRef.current.id;
            if (res.page_qa_after) {
              applyPageQaReportToState(pid, res.page, res.page_qa_after);
            }
            const det = await studioApi.getProjectDetail(pid);
            setActiveProject(det);
            if (res.page === currentPageRef.current) {
              await loadPage(pid, res.page);
            }
            setPipelineRefreshToken((n) => n + 1);
          }
        }}
        onOpenReader={() => {
          setFilmstripOpen(false);
          void handleOpenReader();
        }}
        onClose={() => setFilmstripOpen(false)}
        onToast={pushToast}
      />

      <MangaReaderModal
        open={readerOpen}
        project={activeProject}
        initialPage={currentPage}
        onEditPageInCanvas={(pg) => {
          setWorkspaceMode('canvas');
          if (activeProject) {
            void loadPage(activeProject.id, pg);
          }
        }}
        onClose={() => setReaderOpen(false)}
        onToast={pushToast}
      />

      <LocalizationModal
        open={localizationOpen}
        project={activeProject}
        currentPage={currentPage}
        initialTargetLang={localizationInitLang}
        onLanguageChanged={async () => {
          if (activeProjectRef.current) {
            const pid = activeProjectRef.current.id;
            suppressWaveAWsUntilRef.current = Date.now() + 2000;
            const [det] = await Promise.all([
              studioApi.getProjectDetail(pid),
              loadPage(pid, currentPageRef.current),
            ]);
            activeProjectRef.current = det;
            setActiveProject(det);
            setPipelineRefreshToken((n) => n + 1);
          }
        }}
        onClose={() => setLocalizationOpen(false)}
        onToast={pushToast}
      />

      <SpotlightTourOverlay
        open={spotlightTourOpen}
        toolsCount={daemon?.tools_count}
        onClose={() => setSpotlightTourOpen(false)}
        onFinish={() => {
          setSpotlightTourOpen(false);
          pushToast('4 步功能导览已完成，随时按 ? 或 Ctrl+K 唤出空间指令台！', 'success');
        }}
      />

      <CommandPaletteModal
        open={commandPaletteOpen}
        projects={projects}
        activeProject={activeProject}
        currentPage={currentPage}
        studioMode={studioMode}
        workspaceMode={workspaceMode}
        theme={theme}
        hasSourcePage={Boolean(
          scene?.has_source_page ||
            scene?.source_page_url ||
            activeProject?.pages.find((p) => p.page === currentPage)?.has_source_page ||
            activeProject?.pages.find((p) => p.page === currentPage)?.source_page_url,
        )}
        onClose={() => setCommandPaletteOpen(false)}
        onSelectProject={(pid) => void openProject(pid, 1)}
        onSelectPage={(pg) => {
          setWorkspaceMode('canvas');
          if (activeProject) void loadPage(activeProject.id, pg);
        }}
        onOpenWizard={() => {
          setWizardStarterStory(null);
          setWizardInitialMode('novel2manga');
          setWizardOpen(true);
        }}
        onOpenWizardRedraw={() => {
          setWizardStarterStory(null);
          setWizardInitialMode('manga2manga');
          setWizardOpen(true);
        }}
        onToggleWorkspaceMode={() =>
          setWorkspaceMode((m) => (m === 'canvas' ? 'pipeline' : 'canvas'))
        }
        onToggleStudioMode={() => setStudioMode((m) => (m === 'easy' ? 'pro' : 'easy'))}
        onToggleTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
        onOpenReader={() => void handleOpenReader()}
        onOpenFilmstripWall={() => activeProject && setFilmstripOpen(true)}
        onTogglePinboard={() => setPinboardOpen((v) => !v)}
        onToggleSourceCompare={() => {
          setSourceCompareOpen((openNow) => {
            if (!openNow) {
              const snap = canvasRef.current?.exportPagePngDataUrl() || '';
              setSourceCompareSnapshot(snap);
            }
            return !openNow;
          });
        }}
        onOpenExportModal={openExport}
        onOpenLocalization={() => void handleOpenLocalization('en')}
        onRunPageQa={() => void handleRunPageQa()}
        onAutoPopulateLiving={() => {
          if (!activeProject) return;
          void studioApi
            .autoPopulateLivingPanels(activeProject.id, {
              overwrite: false,
              max_per_page: 1,
              target_ratio: 0.18,
            })
            .then((res) =>
              pushToast(
                `已按黄金稀疏法则精选 ${res.configured_living_count ?? 0} 个 2.5D 高光动态格！`,
                'success',
              ),
            )
            .catch((e) =>
              pushToast(`自动分配动态格失败: ${e instanceof Error ? e.message : String(e)}`, 'error'),
            );
        }}
        onReleaseVram={() => {
          void studioApi
            .releaseVram()
            .then((res) =>
              pushToast(
                res.freed_mib > 0
                  ? `已释放 ${res.freed_mib} MiB GPU 显存（当前 ${res.after_mib} MiB）`
                  : res.message || '已发送显存释放指令',
                'success',
              ),
            )
            .catch((e) =>
              pushToast(`释放显存失败: ${e instanceof Error ? e.message : String(e)}`, 'error'),
            );
        }}
        onOpenProjectSettings={() => {
          setProjectSettingsMode('edit');
          setProjectSettingsOpen(true);
        }}
        onOpenCharacterTemplates={() => {
          setTemplateLibTab('characters');
          setCharTemplatesInitialId(null);
          setCharTemplatesOpen(true);
        }}
        onOpenStyleTemplates={() => openStyleTemplatesModal({ action: 'browse' })}
        onOpenAiBridge={() => setAiBridgeOpen(true)}
        onOpenShortcuts={() => setShortcutsOpen(true)}
        onOpenInpaint={() => {
          const pid = selectedPanelId || scene?.panels[0]?.id || null;
          if (pid) openPanelInpaintById(pid);
        }}
      />

      <AiBridgeModal
        open={aiBridgeOpen}
        daemon={daemon}
        desktopInfo={desktopInfo}
        wsConnected={wsConnected}
        lastAiEventLabel={lastAiEventLabel}
        onClose={() => setAiBridgeOpen(false)}
      />

      <LoraHubModal
        open={Boolean(loraHubCtx)}
        architecture={loraHubCtx?.architecture || 'moss_image'}
        stylePreset={loraHubCtx?.stylePreset || String(activeProject?.style?.preset || '')}
        styleName={
          styles.find((s) => s.id === (loraHubCtx?.stylePreset || activeProject?.style?.preset))?.name ||
          String(activeProject?.style?.name || '')
        }
        activeTargetLabel={
          loraHubCtx?.target === 'panel' && loraHubCtx.panelId
            ? `当前分格 ${loraHubCtx.panelId}`
            : activeProject
              ? `项目默认 (${activeProject.title})`
              : '全局 ComfyUI 目录'
        }
        onClose={() => setLoraHubCtx(null)}
        onApplyLora={handleApplyLoraFromHub}
        onRefreshBackends={handleRefreshBackends}
        onToast={pushToast}
      />

      <CharacterTemplatesModal
        open={charTemplatesOpen}
        initialTab={templateLibTab}
        initialTemplateId={charTemplatesInitialId}
        initialStyleTemplateId={styleTemplateInitialId}
        initialStyleAction={styleTemplateInitialAction}
        activeProject={activeProject}
        backends={backends}
        onClose={() => setCharTemplatesOpen(false)}
        onApplied={async (projId) => {
          await refreshProjectsList();
          if (activeProjectRef.current?.id === projId) {
            await openProject(projId, currentPageRef.current);
          }
          setPipelineRefreshToken((n) => n + 1);
        }}
        onStyleTemplateApplied={async (projId) => {
          await refreshProjectsList();
          if (activeProjectRef.current?.id === projId) {
            await openProject(projId, currentPageRef.current);
          }
          setPipelineRefreshToken((n) => n + 1);
        }}
        onStyleTemplatesChanged={(list) => setStyleTemplates(list)}
        onOpenLoraHub={(ctx) => {
          setCharTemplatesOpen(false);
          handleOpenLoraHub({
            target: 'project',
            architecture: ctx?.architecture,
          });
        }}
        onToast={pushToast}
      />

      {/* Lightweight Quick Blank Project Creation Modal (BB-UX-R1-16) */}
      {quickNewOpen && (
        <div
          data-testid="quick-new-project-modal"
          className="fixed inset-0 z-50 bg-black/65 backdrop-blur-sm flex items-center justify-center p-4"
        >
          <div className="w-full max-w-md rounded-2xl bg-studio-panel border border-studio-borderStrong shadow-float overflow-hidden">
            <div className="h-12 px-4 border-b border-studio-border flex items-center justify-between">
              <div className="flex items-center gap-2">
                <FolderPlus className="w-4 h-4 studio-accent-text" />
                <h3 className="text-sm font-semibold text-studio-text">快速新建分步漫画工程</h3>
              </div>
              <button
                type="button"
                onClick={() => setQuickNewOpen(false)}
                className="w-7 h-7 rounded-lg hover:bg-studio-surface flex items-center justify-center text-studio-secondary hover:text-studio-text"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="p-4 space-y-3.5">
              <div>
                <label className="text-xs font-medium text-studio-secondary block mb-1">作品标题</label>
                <input
                  type="text"
                  autoFocus
                  data-testid="quick-new-title-input"
                  value={quickNewTitle}
                  onChange={(e) => setQuickNewTitle(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && !quickNewBusy) void handleQuickCreateBlankProject();
                  }}
                  placeholder="例如：星海铁道第一话 / 都市夜雨重绘…"
                  className="studio-input w-full h-9 px-3 text-xs"
                />
              </div>
              <div>
                <label className="text-xs font-medium text-studio-secondary block mb-1.5">创作模式</label>
                <div className="grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    onClick={() => setQuickNewMode('novel2manga')}
                    className={`h-9 rounded-lg border text-xs font-medium transition ${
                      quickNewMode === 'novel2manga'
                        ? 'bg-indigo-600 border-indigo-500 text-white shadow-sm'
                        : 'bg-studio-surface border-studio-border text-studio-secondary hover:text-studio-text'
                    }`}
                  >
                    小说漫改
                  </button>
                  <button
                    type="button"
                    onClick={() => setQuickNewMode('manga2manga')}
                    className={`h-9 rounded-lg border text-xs font-medium transition ${
                      quickNewMode === 'manga2manga'
                        ? 'bg-indigo-600 border-indigo-500 text-white shadow-sm'
                        : 'bg-studio-surface border-studio-border text-studio-secondary hover:text-studio-text'
                    }`}
                  >
                    漫画重绘 / 上色
                  </button>
                </div>
              </div>
            </div>
            <div className="px-4 py-3 border-t border-studio-border flex items-center justify-end gap-2">
              <button
                type="button"
                onClick={() => setQuickNewOpen(false)}
                className="h-8 px-3 rounded-lg bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs text-studio-secondary"
              >
                取消
              </button>
              <button
                type="button"
                data-testid="quick-new-create-btn"
                disabled={quickNewBusy}
                onClick={() => void handleQuickCreateBlankProject()}
                className="h-8 px-4 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold flex items-center gap-1.5 disabled:opacity-50"
              >
                {quickNewBusy && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                <span>创建并进入步骤 1</span>
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Project 2100 Cinema Zen Focus Mode Corner Exit Pill */}
      <SpatialZenPill
        active={zenMode}
        onExit={() => setZenMode(false)}
        pageLabel={activeProject ? `P${currentPage}/${Math.max(1, activeProject.pages.length)}` : undefined}
        theme={theme}
      />

      {/* Project 2100 Dynamic Island Floating Status Pills — docked cleanly at top-[54px] below TopBar (never covers TopBar buttons or manga page!) */}
      <div
        data-testid="studio-toast-stack"
        className={`fixed left-1/2 -translate-x-1/2 z-[85] flex flex-col items-center gap-1.5 pointer-events-none w-auto max-w-[490px] px-3 ${
          readerOpen
            ? 'top-[58px]'
            : 'top-[54px]'
        }`}
      >
        {(anyModalOpen || (selectedBubbleId && workspaceMode === 'canvas') ? toasts.slice(-1) : toasts).map((t) => (
          <div
            key={t.id}
            data-testid="dynamic-island-toast"
            className="pointer-events-auto pl-3 pr-2.5 py-2 rounded-full dynamic-island-toast border border-studio-borderStrong text-studio-text text-xs font-medium flex items-center gap-2.5"
          >
            <span
              className={`w-5 h-5 rounded-full flex items-center justify-center shrink-0 ${
                t.kind === 'error'
                  ? 'bg-rose-500/20 text-rose-400 ring-1 ring-rose-500/40'
                  : t.kind === 'success'
                    ? 'bg-emerald-500/20 text-emerald-400 ring-1 ring-emerald-500/40'
                    : 'bg-indigo-500/20 text-indigo-400 ring-1 ring-indigo-500/40'
              }`}
            >
              {t.kind === 'error' ? (
                <AlertTriangle className="w-3 h-3" />
              ) : t.kind === 'success' ? (
                <CheckCircle2 className="w-3 h-3" />
              ) : (
                <Sparkles className="w-3 h-3" />
              )}
            </span>
            <span className="leading-snug">{t.message}</span>
            <button
              type="button"
              onClick={() => setToasts((prev) => prev.filter((item) => item.id !== t.id))}
              className="ml-0.5 p-1 rounded-full hover:bg-studio-surface text-studio-muted hover:text-studio-text shrink-0 transition"
              title="关闭通知"
            >
              <X className="w-3 h-3" />
            </button>
            <span
              aria-hidden="true"
              className={`dynamic-island-progress ${
                t.kind === 'error'
                  ? 'bg-rose-500/70'
                  : t.kind === 'success'
                    ? 'bg-emerald-500/70'
                    : 'bg-indigo-500/70'
              }`}
            />
          </div>
        ))}
      </div>
    </div>
  );
};

export const App: React.FC = () => (
  <StudioErrorBoundary>
    <StudioWorkspace />
  </StudioErrorBoundary>
);

export default App;
