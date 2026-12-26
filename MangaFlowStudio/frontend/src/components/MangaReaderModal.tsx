import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeftRight,
  BookOpen,
  ChevronLeft,
  ChevronRight,
  Cloud,
  Columns2,
  Film,
  Image as ImageIcon,
  Monitor,
  Paintbrush,
  Pause,
  Play,
  Smartphone,
  Sparkles,
  Square,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import { studioApi } from '../api/client';
import { AmbientBackdrop } from './AmbientBackdrop';
import { GflowBeatUpgradePanel } from './GflowBeatUpgradePanel';
import { LiquidTabs } from './LiquidTabs';
import {
  CinemaTimelineScrubber,
  HoloGeneratingVeil,
  LIVING_ARCHETYPE_CATALOG,
  LivingPanelStage,
  QuantumCanvasField,
  SpatialBookSpine,
  inferAtmosphereKind,
  normalizeLivingArchetype,
  playPageSwoosh,
} from './spatial2100';
import type {
  AnimaticBeat,
  AnimaticCloudClip,
  AnimaticTimelineResponse,
  LivingPanelEntry,
  PanelLayersResponse,
  ProjectDetail,
  ProjectPageInfo,
} from '../types/studio';

type ReaderViewMode = 'spread' | 'single' | 'webtoon' | 'animatic';
type ReadingDirection = 'rtl' | 'ltr';

interface MangaReaderModalProps {
  open: boolean;
  project: ProjectDetail | null;
  initialPage: number;
  onEditPageInCanvas: (page: number) => void;
  onClose: () => void;
  onToast?: (msg: string, kind?: 'info' | 'success' | 'error') => void;
}

interface ReaderPageImageProps {
  page: ProjectPageInfo;
  livingPanels?: LivingPanelEntry[];
  panelLayersMap?: Record<string, PanelLayersResponse>;
  livingEnabled?: boolean;
  className?: string;
  imgClassName?: string;
  eager?: boolean;
}

const ReaderPageImage: React.FC<ReaderPageImageProps> = ({
  page,
  livingPanels = [],
  panelLayersMap = {},
  livingEnabled = true,
  className = '',
  imgClassName = '',
  eager = true,
}) => {
  const src = page.composed_url || page.preview_url || '';
  const [loadedSrc, setLoadedSrc] = useState<string>('');
  const imgRef = useRef<HTMLImageElement | null>(null);
  const isLoaded = Boolean(src) && loadedSrc === src;

  useEffect(() => {
    if (imgRef.current && imgRef.current.complete && imgRef.current.naturalWidth > 0 && src) {
      setLoadedSrc(src);
    }
  }, [src]);

  if (!src) {
    return (
      <div
        className={`bg-slate-900/90 border border-white/10 flex flex-col items-center justify-center gap-2 text-slate-400 ${className}`}
      >
        <ImageIcon className="w-8 h-8 opacity-40" />
        <span className="text-xs font-mono">第 {page.page} 页尚未合成整页图</span>
      </div>
    );
  }

  return (
    <div className={`relative overflow-visible bg-slate-900 ${className}`}>
      <div className="relative w-full h-full overflow-hidden rounded-[inherit]">
        {!isLoaded && (
          <div
            aria-hidden="true"
            className="absolute inset-0 bg-gradient-to-br from-slate-800 via-slate-900 to-slate-800 animate-pulse flex items-center justify-center"
          >
            <span className="text-[11px] font-mono text-slate-500">P{page.page} 加载中…</span>
          </div>
        )}
        <img
          ref={imgRef}
          src={src}
          alt={`第 ${page.page} 页`}
          loading={eager ? 'eager' : 'lazy'}
          onLoad={() => setLoadedSrc(src)}
          onError={() => setLoadedSrc(src)}
          className={`${imgClassName} transition-opacity duration-200 ${isLoaded ? 'opacity-100' : 'opacity-0'}`}
        />
      </div>

      {/* Milestone 8: True 4-Plane 2.5D LivingPanelStage pinned to each hero panel's bbox_norm (ZERO jitter!) */}
      {isLoaded &&
        livingEnabled &&
        livingPanels.map((lp) => {
          const [nx, ny, nw, nh] = lp.bbox_norm || [0, 0, 0, 0];
          if (nw <= 0.02 || nh <= 0.02) return null;
          const isCloudVideo = lp.mode === 'gflow_video' && Boolean(lp.clip_url);
          const archetype = isCloudVideo
            ? 'gflow_ai_living'
            : normalizeLivingArchetype(lp.archetype || lp.preset);
          if (archetype === 'static') return null;
          const atmosphere = lp.atmosphere || inferAtmosphereKind(undefined, lp.preset);
          const layer = panelLayersMap[lp.panel_id];
          const isFrameBreak = archetype === 'frame_break_pop';
          const meta =
            LIVING_ARCHETYPE_CATALOG[archetype as Exclude<typeof archetype, 'static'>];

          return (
            <div
              key={`living-${lp.panel_id}`}
              data-testid={`reader-living-overlay-${lp.panel_id}`}
              style={{
                left: `${nx * 100}%`,
                top: `${ny * 100}%`,
                width: `${nw * 100}%`,
                height: `${nh * 100}%`,
              }}
              className={`absolute pointer-events-auto overflow-visible ${isFrameBreak ? 'z-20' : 'z-10'}`}
            >
              <LivingPanelStage
                panelId={lp.panel_id}
                archetype={archetype}
                atmosphere={atmosphere}
                layers={{
                  bgUrl: layer?.bg_url ?? lp.bg_url ?? null,
                  fgUrl: layer?.fg_url ?? lp.fg_url ?? null,
                  glowMaskUrl: layer?.glow_mask_url ?? lp.glow_mask_url ?? null,
                  panelUrl:
                    layer?.panel_url ?? layer?.panel_image_url ?? lp.panel_image_url ?? null,
                }}
                polygonNorm={lp.polygon_norm ?? null}
                bboxNorm={lp.bbox_norm ?? null}
                frameBreakSafe={
                  typeof layer?.frame_break_safe === 'boolean' ? layer.frame_break_safe : undefined
                }
                parallaxSafe={
                  typeof layer?.parallax_safe === 'boolean' ? layer.parallax_safe : undefined
                }
                popDir={layer?.recommended_pop_dir ?? undefined}
                clipUrl={isCloudVideo ? lp.clip_url : null}
                active={livingEnabled}
                intensity={Math.max(0.35, Math.min(1, lp.intensity || 0.72))}
                sfxStampText={lp.sfx_text || null}
                interactiveParallax={true}
                showReplayTrigger={true}
                className="w-full h-full"
              >
                <span className="pointer-events-none absolute top-1.5 right-1.5 z-[25] px-1.5 py-0.5 rounded-full bg-slate-950/65 border border-white/20 text-[9px] font-semibold text-indigo-100 flex items-center gap-0.5 backdrop-blur-md opacity-80 group-hover:opacity-100 transition-opacity">
                  <Sparkles className="w-2.5 h-2.5 text-amber-300" />
                  <span>{meta?.shortLabel || (isCloudVideo ? 'AI活画格' : '2.5D格')}</span>
                </span>
              </LivingPanelStage>
            </div>
          );
        })}
    </div>
  );
};

export const MangaReaderModal: React.FC<MangaReaderModalProps> = ({
  open,
  project,
  initialPage,
  onEditPageInCanvas,
  onClose,
  onToast,
}) => {
  const [viewMode, setViewMode] = useState<ReaderViewMode>('spread');
  const [direction, setDirection] = useState<ReadingDirection>('rtl');
  const [activePage, setActivePage] = useState<number>(Math.max(1, initialPage));
  const webtoonContainerRef = useRef<HTMLDivElement | null>(null);
  const webtoonPageRefs = useRef<Record<number, HTMLDivElement | null>>({});

  // Milestone 4 Wave B + Milestone 5: Living Motion Manga / Animatic Guided-View Player + gflow Cloud Upgrade state
  const [animaticData, setAnimaticData] = useState<AnimaticTimelineResponse | null>(null);
  const [animaticLoading, setAnimaticLoading] = useState(false);
  const [beatIdx, setBeatIdx] = useState<number>(0);
  const [animaticPlaying, setAnimaticPlaying] = useState<boolean>(false);
  const [animaticAspect, setAnimaticAspect] = useState<'16:9' | '9:16'>('16:9');
  const [animaticSpeed, setAnimaticSpeed] = useState<0.75 | 1 | 1.5>(1);
  const [ttsEnabled, setTtsEnabled] = useState<boolean>(false);
  const [gflowDrawerOpen, setGflowDrawerOpen] = useState<boolean>(false);
  const [cloudClips, setCloudClips] = useState<AnimaticCloudClip[]>([]);
  const [livingEnabled, setLivingEnabled] = useState<boolean>(true);
  const [livingPanelsMap, setLivingPanelsMap] = useState<Record<string, LivingPanelEntry>>({});
  const [autoHeroIds, setAutoHeroIds] = useState<string[]>([]);
  const [panelLayersMap, setPanelLayersMap] = useState<Record<string, PanelLayersResponse>>({});
  const layersInFlightRef = useRef<Set<string>>(new Set());

  // Reset cached 2.5D split layers when switching project
  useEffect(() => {
    setPanelLayersMap({});
    layersInFlightRef.current.clear();
  }, [project?.id]);

  // Load Living Motion Manga panel specs whenever Reader opens
  useEffect(() => {
    if (!open || !project) return;
    let cancelled = false;
    void studioApi
      .listLivingPanels(project.id)
      .then((res) => {
        if (cancelled) return;
        setLivingPanelsMap(res.panels || {});
        setAutoHeroIds(res.auto_hero_panels || []);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [open, project?.id]);

  // Compute active living panels per page (explicit non-static panels, or auto-hero fallback!)
  const livingByPage = useMemo(() => {
    const allEntries = Object.values(livingPanelsMap);
    const hasExplicit = allEntries.some((e) => e.mode !== 'static');
    const byPage: Record<number, LivingPanelEntry[]> = {};
    for (const entry of allEntries) {
      const active =
        entry.mode !== 'static' ||
        (!hasExplicit && (entry.is_auto_hero || autoHeroIds.includes(entry.panel_id)));
      if (!active) continue;
      const effective: LivingPanelEntry =
        entry.mode !== 'static'
          ? entry
          : { ...entry, mode: 'living_fx', preset: entry.preset || 'parallax_dolly' };
      if (!byPage[effective.page]) byPage[effective.page] = [];
      byPage[effective.page].push(effective);
    }
    return byPage;
  }, [autoHeroIds, livingPanelsMap]);

  // Milestone 8: Lazily fetch & cache 0-VRAM 2.5D split layers (`bg_url`, `fg_url`, `glow_mask_url`)
  // for active living panels on the visible page(s) so LivingPanelStage renders real 4-plane depth!
  useEffect(() => {
    if (!open || !project || !livingEnabled || viewMode === 'animatic') return;
    const candidatePages = new Set<number>();
    if (viewMode === 'spread') {
      const startPage = Math.floor((Math.max(1, activePage) - 1) / 2) * 2 + 1;
      candidatePages.add(startPage);
      candidatePages.add(startPage + 1);
    } else if (viewMode === 'webtoon') {
      for (let p = Math.max(1, activePage - 1); p <= activePage + 3; p += 1) {
        candidatePages.add(p);
      }
    } else {
      candidatePages.add(Math.max(1, activePage));
    }

    const toFetch: LivingPanelEntry[] = [];
    for (const pgNum of candidatePages) {
      for (const lp of livingByPage[pgNum] || []) {
        if (lp.mode === 'gflow_video' && lp.clip_url) continue;
        if (panelLayersMap[lp.panel_id]) continue;
        if (layersInFlightRef.current.has(lp.panel_id)) continue;
        toFetch.push(lp);
      }
    }
    if (toFetch.length === 0) return;

    let cancelled = false;
    for (const lp of toFetch) {
      layersInFlightRef.current.add(lp.panel_id);
      void studioApi
        .getPanelLayers(project.id, lp.panel_id)
        .then((res) => {
          if (cancelled) return;
          setPanelLayersMap((prev) => ({ ...prev, [lp.panel_id]: res }));
        })
        .catch(() => {
          // Graceful fallback: underlying manga page remains 100% crisp
        })
        .finally(() => {
          layersInFlightRef.current.delete(lp.panel_id);
        });
    }
    return () => {
      cancelled = true;
    };
  }, [open, project, livingEnabled, viewMode, activePage, livingByPage, panelLayersMap]);

  const pages = project?.pages || [];
  const totalPages = pages.length;
  const beats: AnimaticBeat[] = animaticData?.beats || [];
  const currentBeat: AnimaticBeat | null = beats[beatIdx] || beats[0] || null;
  const currentCloudClip = useMemo(
    () => (currentBeat ? cloudClips.find((c) => c.panel_id === currentBeat.panel_id) || null : null),
    [cloudClips, currentBeat],
  );

  // Fetch animatic timeline & upgraded cloud clips on entering Animatic mode
  useEffect(() => {
    if (!open || !project || viewMode !== 'animatic') return;
    let cancelled = false;
    setAnimaticLoading(true);
    void Promise.all([
      studioApi
        .getAnimaticTimeline(project.id, { language: project.active_language || undefined })
        .catch(() => null),
      studioApi.listAnimaticClips(project.id).catch(() => ({ project_id: project.id, clips: [] })),
    ])
      .then(([res, clipsRes]) => {
        if (cancelled) return;
        setAnimaticData(res);
        setCloudClips(clipsRes?.clips || []);
        if (res) {
          const startIdx = (res.beats || []).findIndex((b) => b.page === activePage);
          setBeatIdx(startIdx >= 0 ? startIdx : 0);
        }
      })
      .finally(() => {
        if (!cancelled) setAnimaticLoading(false);
      });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, project?.id, project?.active_language, viewMode]);

  // Stop playback, close gflow drawer & cancel TTS cleanly on close or mode exit
  useEffect(() => {
    if (!open || viewMode !== 'animatic') {
      setAnimaticPlaying(false);
      setGflowDrawerOpen(false);
      try {
        if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
          window.speechSynthesis.cancel();
        }
      } catch {
        // safe no-op in headless/unsupported browsers
      }
    }
  }, [open, viewMode]);

  // Auto-advance timer when Animatic is playing
  useEffect(() => {
    if (!open || viewMode !== 'animatic' || !animaticPlaying || beats.length === 0) return;
    const dur = Math.max(900, Math.round((currentBeat?.duration_ms || 3200) / animaticSpeed));
    const t = window.setTimeout(() => {
      setBeatIdx((prev) => {
        if (prev >= beats.length - 1) {
          setAnimaticPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, dur);
    return () => window.clearTimeout(t);
  }, [open, viewMode, animaticPlaying, beatIdx, beats.length, currentBeat?.duration_ms, animaticSpeed]);

  // Sync activePage with current Animatic beat so "回到画布精修此页" lands on exact beat's page!
  useEffect(() => {
    if (viewMode === 'animatic' && currentBeat?.page) {
      setActivePage(currentBeat.page);
    }
  }, [viewMode, currentBeat?.page]);

  // Optional Browser Web Speech TTS Narration (safe no-op if unavailable)
  useEffect(() => {
    if (!open || viewMode !== 'animatic' || !ttsEnabled || !currentBeat?.caption_text) return;
    try {
      if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
        window.speechSynthesis.cancel();
        const utter = new SpeechSynthesisUtterance(currentBeat.caption_text);
        const lang = animaticData?.language || project?.active_language || 'zh';
        utter.lang = lang === 'en' ? 'en-US' : lang === 'ja' ? 'ja-JP' : lang === 'ko' ? 'ko-KR' : 'zh-CN';
        utter.rate = animaticSpeed;
        window.speechSynthesis.speak(utter);
      }
    } catch {
      // ignore unsupported TTS engines
    }
  }, [open, viewMode, ttsEnabled, beatIdx, currentBeat?.caption_text, animaticData?.language, project?.active_language, animaticSpeed]);

  // Sync active page & detect project reading_direction when opening
  useEffect(() => {
    if (!open || !project) return;
    const clamped = Math.max(1, Math.min(Math.max(1, project.pages.length), initialPage || 1));
    setActivePage(clamped);
    let cancelled = false;
    void studioApi
      .getProjectConfig(project.id)
      .then((cfg) => {
        if (cancelled) return;
        const rd = String(cfg?.style?.reading_direction || '').toLowerCase();
        if (rd === 'ltr' || rd === 'left_to_right' || rd === 'webtoon') {
          setDirection('ltr');
        } else {
          setDirection('rtl');
        }
      })
      .catch(() => {
        if (!cancelled) setDirection('rtl');
      });
    return () => {
      cancelled = true;
    };
  }, [open, project?.id, initialPage]);

  // Compute pair of pages for Spread mode: (1,2), (3,4), ...
  const spreadPair = useMemo(() => {
    if (totalPages === 0) return { first: null as ProjectPageInfo | null, second: null as ProjectPageInfo | null };
    const startIdx = Math.floor((Math.max(1, activePage) - 1) / 2) * 2;
    const first = pages[startIdx] || pages[0] || null;
    const second = pages[startIdx + 1] || null;
    return { first, second };
  }, [activePage, pages, totalPages]);

  const currentSinglePage = useMemo(() => {
    if (totalPages === 0) return null;
    return pages.find((p) => p.page === activePage) || pages[0] || null;
  }, [activePage, pages, totalPages]);

  const stepSize = viewMode === 'spread' ? 2 : 1;

  const goPrev = () => {
    if (totalPages <= 1) return;
    playPageSwoosh('prev');
    if (viewMode === 'spread') {
      const startPage = Math.floor((activePage - 1) / 2) * 2 + 1;
      setActivePage(Math.max(1, startPage - 2));
    } else {
      setActivePage((p) => Math.max(1, p - 1));
    }
  };

  const goNext = () => {
    if (totalPages <= 1) return;
    playPageSwoosh('next');
    if (viewMode === 'spread') {
      const startPage = Math.floor((activePage - 1) / 2) * 2 + 1;
      setActivePage(Math.min(totalPages, startPage + 2));
    } else {
      setActivePage((p) => Math.min(totalPages, p + 1));
    }
  };

  const canPrev =
    viewMode === 'spread'
      ? Math.floor((activePage - 1) / 2) > 0
      : activePage > 1;
  const canNext =
    viewMode === 'spread'
      ? Math.floor((activePage - 1) / 2) * 2 + 2 < totalPages
      : activePage < totalPages;

  // Scroll target page into view when switching into Webtoon mode or scrubbing slider
  const scrollToWebtoonPage = (pg: number) => {
    setActivePage(pg);
    if (viewMode === 'webtoon') {
      const el = webtoonPageRefs.current[pg];
      if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  };

  // When entering Webtoon mode from Spread/Single, jump immediately to the current activePage!
  useEffect(() => {
    if (!open || viewMode !== 'webtoon') return;
    const raf = window.requestAnimationFrame(() => {
      const el = webtoonPageRefs.current[activePage];
      if (el) el.scrollIntoView({ behavior: 'auto', block: 'start' });
    });
    return () => window.cancelAnimationFrame(raf);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, viewMode]);

  // Track active page while scrolling Webtoon continuous strip
  const handleWebtoonScroll = () => {
    const container = webtoonContainerRef.current;
    if (!container) return;
    const cRect = container.getBoundingClientRect();
    const midY = cRect.top + cRect.height * 0.35;
    let closestPage = activePage;
    let bestDist = Infinity;
    for (const pg of pages) {
      const node = webtoonPageRefs.current[pg.page];
      if (!node) continue;
      const r = node.getBoundingClientRect();
      const dist = Math.abs(r.top - midY);
      if (dist < bestDist) {
        bestDist = dist;
        closestPage = pg.page;
      }
    }
    if (closestPage !== activePage) setActivePage(closestPage);
  };

  // Capture-phase keyboard navigation (Esc / Space / Left / Right — safe when typing in gflow inputs!)
  useEffect(() => {
    if (!open) return;
    const onKeyCapture = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        if (gflowDrawerOpen) {
          setGflowDrawerOpen(false);
        } else {
          onClose();
        }
        return;
      }
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.key === ' ' && viewMode === 'animatic') {
        e.preventDefault();
        e.stopPropagation();
        setAnimaticPlaying((p) => !p);
        return;
      }
      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        e.stopPropagation();
        if (viewMode === 'animatic') {
          setBeatIdx((i) => Math.max(0, i - 1));
        } else if (viewMode === 'spread' && direction === 'rtl') {
          goNext();
        } else {
          goPrev();
        }
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        e.stopPropagation();
        if (viewMode === 'animatic') {
          setBeatIdx((i) => Math.min(Math.max(0, beats.length - 1), i + 1));
        } else if (viewMode === 'spread' && direction === 'rtl') {
          goPrev();
        } else {
          goNext();
        }
      }
    };
    window.addEventListener('keydown', onKeyCapture, true);
    return () => window.removeEventListener('keydown', onKeyCapture, true);
  });

  if (!open || !project) return null;

  // In RTL Japanese manga spread, earlier page sits on the RIGHT and next page sits on the LEFT!
  const leftSpreadPage = direction === 'rtl' ? spreadPair.second : spreadPair.first;
  const rightSpreadPage = direction === 'rtl' ? spreadPair.first : spreadPair.second;

  const spreadLabel =
    viewMode === 'animatic' && beats.length > 0
      ? `第 ${beatIdx + 1}/${beats.length} 镜 · P${currentBeat?.page || activePage}`
      : viewMode === 'spread' && spreadPair.first
        ? spreadPair.second
          ? `P${spreadPair.first.page}–P${spreadPair.second.page} / ${totalPages}`
          : `P${spreadPair.first.page} / ${totalPages}`
        : `P${activePage} / ${totalPages}`;

  const ambientImageUrl =
    viewMode === 'animatic'
      ? currentBeat?.panel_image_url || currentBeat?.page_image_url || null
      : viewMode === 'spread'
        ? spreadPair.first?.composed_url || spreadPair.first?.preview_url || null
        : currentSinglePage?.composed_url || currentSinglePage?.preview_url || null;

  return (
    <div
      data-testid="manga-reader-modal"
      className="fixed inset-0 z-[65] bg-[#06080f] text-slate-100 flex flex-col select-none overflow-hidden"
    >
      {/* Project 2100: Adaptive Artwork-Sampled Ambient Cinema Halo + Subtle Quantum Light Filaments behind Reader Stage */}
      <AmbientBackdrop imageUrl={ambientImageUrl} variant="reader" />
      <QuantumCanvasField theme="dark" density="subtle" />

      {/* Top Dark Reading Room Header */}
      <header className="relative z-20 h-13 px-4 border-b border-white/10 bg-[#0b0f19]/85 backdrop-blur-xl flex items-center justify-between gap-3 shrink-0 shadow-[0_1px_0_rgba(255,255,255,0.06)]">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="w-8 h-8 rounded-xl bg-indigo-500/20 border border-indigo-400/35 text-indigo-300 flex items-center justify-center shrink-0">
            <BookOpen className="w-4 h-4" />
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <h2 className="text-sm font-semibold text-white truncate">
                沉浸阅读模式 · {project.title}
              </h2>
              <span
                data-testid="reader-page-indicator"
                className="px-2 py-0.5 rounded-full bg-white/10 border border-white/15 text-[11px] font-mono tabular-nums font-semibold text-indigo-200 shrink-0"
              >
                {spreadLabel}
              </span>
            </div>
          </div>
        </div>

        {/* Center 4 View Mode Switcher: Liquid Spring Pill (Spread | Single | Webtoon | Dynamic Animatic) */}
        <LiquidTabs<ReaderViewMode>
          value={viewMode}
          onChange={setViewMode}
          className="bg-white/5 border-white/10 rounded-xl p-1 shrink-0"
          buttonClassName="h-7 px-2.5 text-xs"
          activeTextClassName="text-white font-semibold"
          inactiveTextClassName="text-slate-300 hover:text-white"
          pillClassName="bg-indigo-600 shadow-[0_2px_12px_rgba(99,102,241,0.45)]"
          options={[
            {
              id: 'spread',
              testId: 'reader-mode-spread',
              icon: <Columns2 className="w-3.5 h-3.5 shrink-0" />,
              label: (
                <>
                  <span className="hidden xl:inline">实体</span>双页<span className="hidden 2xl:inline">对开</span>
                </>
              ),
            },
            {
              id: 'single',
              testId: 'reader-mode-single',
              icon: <Square className="w-3.5 h-3.5 shrink-0" />,
              label: (
                <>
                  单页<span className="hidden xl:inline">精读</span>
                </>
              ),
            },
            {
              id: 'webtoon',
              testId: 'reader-mode-webtoon',
              icon: <Smartphone className="w-3.5 h-3.5 shrink-0" />,
              label: (
                <>
                  <span className="hidden xl:inline">手机</span>条漫<span className="hidden 2xl:inline">预览</span>
                </>
              ),
            },
            {
              id: 'animatic',
              testId: 'reader-mode-animatic',
              icon: <Film className="w-3.5 h-3.5 shrink-0" />,
              label: '动态漫画',
              pillClassName:
                'bg-gradient-to-r from-rose-600 to-indigo-600 shadow-[0_2px_12px_rgba(225,29,72,0.45)]',
            },
          ]}
        />

        {/* Right Controls: Living Panels Toggle / Reading Direction / Aspect Ratio + Edit in Canvas + Close */}
        <div className="flex items-center gap-2 shrink-0">
          {viewMode !== 'animatic' && (
            <button
              type="button"
              data-testid="reader-living-panels-toggle"
              onClick={() => setLivingEnabled((v) => !v)}
              title="开启/关闭动态漫画原位动态格子（保留静态分格，仅让动态格在原位运转）"
              className={`h-8 px-2.5 rounded-lg border text-[11.5px] font-semibold flex items-center gap-1 whitespace-nowrap transition ${
                livingEnabled
                  ? 'bg-indigo-600/90 hover:bg-indigo-500 border-indigo-400/60 text-white shadow-sm'
                  : 'bg-white/6 hover:bg-white/12 border-white/15 text-slate-300'
              }`}
            >
              <Sparkles className="w-3.5 h-3.5 text-amber-300 shrink-0" />
              <span>动态格:{livingEnabled ? '开' : '关'}</span>
            </button>
          )}
          {viewMode === 'animatic' && (
            <button
              type="button"
              data-testid="animatic-aspect-toggle"
              onClick={() => setAnimaticAspect((a) => (a === '16:9' ? '9:16' : '16:9'))}
              title="切换动态漫画播放画幅（16:9 横屏 ↔ 9:16 竖屏）"
              className="h-8 px-2.5 rounded-lg bg-white/8 hover:bg-white/14 border border-white/15 text-[11.5px] font-medium text-slate-100 flex items-center gap-1.5 whitespace-nowrap transition"
            >
              {animaticAspect === '16:9' ? (
                <Monitor className="w-3.5 h-3.5 text-rose-300" />
              ) : (
                <Smartphone className="w-3.5 h-3.5 text-indigo-300" />
              )}
              <span>{animaticAspect === '16:9' ? '16:9 横屏' : '9:16 竖屏'}</span>
            </button>
          )}
          {viewMode === 'spread' && (
            <button
              type="button"
              data-testid="reader-direction-toggle"
              onClick={() => setDirection((d) => (d === 'rtl' ? 'ltr' : 'rtl'))}
              title="切换实体书翻页方向（日漫从右向左 ↔ 条漫/国漫从左向右）"
              className="h-8 px-2.5 rounded-lg bg-white/8 hover:bg-white/12 border border-white/15 text-[11.5px] font-medium text-slate-200 flex items-center gap-1.5 whitespace-nowrap transition"
            >
              <ArrowLeftRight className="w-3.5 h-3.5 text-indigo-300" />
              <span>{direction === 'rtl' ? '日漫 右→左' : '左→右 翻页'}</span>
            </button>
          )}

          <button
            type="button"
            data-testid="reader-edit-page-btn"
            onClick={() => {
              onEditPageInCanvas(activePage);
              onClose();
            }}
            className="h-8 px-3 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold flex items-center gap-1.5 shadow-sm whitespace-nowrap transition"
          >
            <Paintbrush className="w-3.5 h-3.5" />
            <span>回到画布精修此页</span>
          </button>

          <button
            type="button"
            data-testid="reader-close-btn"
            onClick={onClose}
            title="退出沉浸阅读 (Esc)"
            className="w-8 h-8 rounded-lg bg-white/5 hover:bg-white/12 border border-white/10 flex items-center justify-center text-slate-300 hover:text-white transition"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      </header>

      {/* Main Reading Stage */}
      <div className="relative z-10 flex-1 min-h-0 overflow-hidden flex items-center justify-center">
        {totalPages === 0 ? (
          <div className="text-center space-y-2 text-slate-400">
            <BookOpen className="w-10 h-10 mx-auto opacity-40" />
            <div className="text-sm font-medium text-slate-200">当前工程还没有可阅读的漫画页面</div>
          </div>
        ) : viewMode === 'spread' ? (
          /* 1) Physical Double-Page Book Spread View */
          <div
            data-testid="reader-spread-stage"
            className="w-full h-full flex items-center justify-center px-14 py-4 relative"
          >
            {/* Left Screen Edge Turn Button */}
            <button
              type="button"
              aria-label={direction === 'rtl' ? '下一页' : '上一页'}
              disabled={direction === 'rtl' ? !canNext : !canPrev}
              onClick={direction === 'rtl' ? goNext : goPrev}
              className="absolute left-3 top-1/2 -translate-y-1/2 w-10 h-16 rounded-xl bg-white/8 hover:bg-white/15 border border-white/15 flex items-center justify-center text-white disabled:opacity-20 transition z-20"
            >
              <ChevronLeft className="w-5 h-5" />
            </button>

            <div
              key={`spread-${spreadPair.first?.page || 0}-${spreadPair.second?.page || 0}-${direction}`}
              className="spatial-page-glide relative h-full max-h-[calc(100vh-140px)] flex items-center justify-center shadow-[0_28px_72px_rgba(0,0,0,0.8)] rounded-xl overflow-visible border border-white/15 bg-slate-950"
            >
              {leftSpreadPage && rightSpreadPage && <SpatialBookSpine direction={direction} />}
              {leftSpreadPage && (
                <div className="relative h-full aspect-[210/297] max-w-[44vw] group">
                  <ReaderPageImage
                    page={leftSpreadPage}
                    livingPanels={livingByPage[leftSpreadPage.page] || []}
                    panelLayersMap={panelLayersMap}
                    livingEnabled={livingEnabled}
                    className="w-full h-full"
                    imgClassName="w-full h-full object-contain bg-white"
                  />
                  {/* Physical Multi-Stop Book Spine Crease Shadow on Right Edge of Left Page */}
                  {rightSpreadPage && (
                    <div
                      aria-hidden="true"
                      className="pointer-events-none absolute inset-y-0 right-0 w-10 bg-gradient-to-l from-black/50 via-black/18 to-transparent"
                    />
                  )}
                  <button
                    type="button"
                    onClick={() => {
                      onEditPageInCanvas(leftSpreadPage.page);
                      onClose();
                    }}
                    className="absolute bottom-2.5 left-2.5 opacity-0 group-hover:opacity-100 transition px-2 py-1 rounded-lg bg-slate-950/85 border border-white/20 text-white text-[11px] font-medium flex items-center gap-1 backdrop-blur-md"
                  >
                    <Paintbrush className="w-3 h-3 text-emerald-400" />
                    <span>精修 P{leftSpreadPage.page}</span>
                  </button>
                  <span className="absolute top-2 left-2 px-1.5 py-0.5 rounded bg-slate-950/80 text-slate-200 text-[10px] font-mono border border-white/15">
                    P{leftSpreadPage.page}
                  </span>
                </div>
              )}

              {rightSpreadPage && (
                <div className="relative h-full aspect-[210/297] max-w-[44vw] group border-l border-black/40">
                  <ReaderPageImage
                    page={rightSpreadPage}
                    livingPanels={livingByPage[rightSpreadPage.page] || []}
                    panelLayersMap={panelLayersMap}
                    livingEnabled={livingEnabled}
                    className="w-full h-full"
                    imgClassName="w-full h-full object-contain bg-white"
                  />
                  {/* Physical Multi-Stop Book Spine Crease Shadow on Left Edge of Right Page */}
                  {leftSpreadPage && (
                    <div
                      aria-hidden="true"
                      className="pointer-events-none absolute inset-y-0 left-0 w-10 bg-gradient-to-r from-black/50 via-black/18 to-transparent"
                    />
                  )}
                  <button
                    type="button"
                    onClick={() => {
                      onEditPageInCanvas(rightSpreadPage.page);
                      onClose();
                    }}
                    className="absolute bottom-2.5 right-2.5 opacity-0 group-hover:opacity-100 transition px-2 py-1 rounded-lg bg-slate-950/85 border border-white/20 text-white text-[11px] font-medium flex items-center gap-1 backdrop-blur-md"
                  >
                    <Paintbrush className="w-3 h-3 text-emerald-400" />
                    <span>精修 P{rightSpreadPage.page}</span>
                  </button>
                  <span className="absolute top-2 right-2 px-1.5 py-0.5 rounded bg-slate-950/80 text-slate-200 text-[10px] font-mono border border-white/15">
                    P{rightSpreadPage.page}
                  </span>
                </div>
              )}
            </div>

            {/* Right Screen Edge Turn Button */}
            <button
              type="button"
              aria-label={direction === 'rtl' ? '上一页' : '下一页'}
              disabled={direction === 'rtl' ? !canPrev : !canNext}
              onClick={direction === 'rtl' ? goPrev : goNext}
              className="absolute right-3 top-1/2 -translate-y-1/2 w-10 h-16 rounded-xl bg-white/8 hover:bg-white/15 border border-white/15 flex items-center justify-center text-white disabled:opacity-20 transition z-20"
            >
              <ChevronRight className="w-5 h-5" />
            </button>
          </div>
        ) : viewMode === 'single' ? (
          /* 2) Single-Page High-Res View */
          <div
            data-testid="reader-single-stage"
            className="w-full h-full flex items-center justify-center px-14 py-4 relative"
          >
            <button
              type="button"
              disabled={!canPrev}
              onClick={goPrev}
              className="absolute left-3 top-1/2 -translate-y-1/2 w-10 h-16 rounded-xl bg-white/8 hover:bg-white/15 border border-white/15 flex items-center justify-center text-white disabled:opacity-20 transition z-20"
            >
              <ChevronLeft className="w-5 h-5" />
            </button>

            {currentSinglePage && (
              <div
                key={`single-${currentSinglePage.page}`}
                className="spatial-page-glide relative h-full max-h-[calc(100vh-140px)] aspect-[210/297] max-w-[88vw] rounded-xl overflow-visible shadow-[0_28px_72px_rgba(0,0,0,0.8)] border border-white/15"
              >
                <ReaderPageImage
                  page={currentSinglePage}
                  livingPanels={livingByPage[currentSinglePage.page] || []}
                  panelLayersMap={panelLayersMap}
                  livingEnabled={livingEnabled}
                  className="w-full h-full rounded-xl"
                  imgClassName="w-full h-full object-contain bg-white"
                />
              </div>
            )}

            <button
              type="button"
              disabled={!canNext}
              onClick={goNext}
              className="absolute right-3 top-1/2 -translate-y-1/2 w-10 h-16 rounded-xl bg-white/8 hover:bg-white/15 border border-white/15 flex items-center justify-center text-white disabled:opacity-20 transition z-20"
            >
              <ChevronRight className="w-5 h-5" />
            </button>
          </div>
        ) : viewMode === 'animatic' ? (
          /* 4) Interactive Living Motion Manga / Animatic Guided-View Player (Ken Burns + Captions + 16:9 / 9:16) */
          <div
            data-testid="reader-animatic-stage"
            className="w-full h-full flex flex-col items-center justify-center p-4 lg:p-6 relative overflow-hidden"
          >
            {animaticLoading && beats.length === 0 ? (
              <div className="relative w-full max-w-md h-48 rounded-2xl overflow-hidden border border-white/15 bg-white/[0.04]">
                <HoloGeneratingVeil
                  visible
                  stageLabel="正在编排动态漫画分格时间线…"
                  subLabel="同步角色对白、动态格运镜与音画节拍"
                  theme="dark"
                />
              </div>
            ) : !currentBeat ? (
              <div className="text-center space-y-2 text-slate-400 text-xs">
                <Film className="w-8 h-8 mx-auto opacity-45" />
                <div>暂无可播放的分镜镜头</div>
              </div>
            ) : (
              <div
                className={`relative rounded-2xl overflow-hidden border border-white/15 shadow-[0_28px_72px_rgba(0,0,0,0.85)] bg-black transition-all duration-300 ${
                  animaticAspect === '16:9'
                    ? 'w-full max-w-[1040px] aspect-video max-h-[calc(100vh-176px)]'
                    : 'h-full max-h-[calc(100vh-168px)] aspect-[9/16] max-w-[92vw]'
                }`}
              >
                {/* Animated Ken Burns Camera Frame — or Live Upgraded Cloud AI Video Clip! */}
                {currentCloudClip?.clip_url ? (
                  <video
                    key={`clip-${currentCloudClip.panel_id}-${currentCloudClip.clip_url}`}
                    data-testid="animatic-cloud-video"
                    src={currentCloudClip.clip_url}
                    autoPlay
                    loop
                    muted
                    playsInline
                    className="w-full h-full object-cover bg-black"
                  />
                ) : (
                  <div
                    key={`${currentBeat.beat_index}-${currentBeat.panel_id}-${animaticAspect}`}
                    className={`w-full h-full relative overflow-hidden mf-kb-${
                      ['zoom_in', 'pan_lr', 'impact_shake', 'slow_drift'].includes(currentBeat.pan_preset)
                        ? currentBeat.pan_preset
                        : 'zoom_in'
                    }`}
                  >
                    {currentBeat.panel_image_url ? (
                      <img
                        src={currentBeat.panel_image_url}
                        alt={`P${currentBeat.page} ${currentBeat.panel_id}`}
                        className="w-full h-full object-cover"
                      />
                    ) : currentBeat.page_image_url ? (
                      <img
                        src={currentBeat.page_image_url}
                        alt={`P${currentBeat.page}`}
                        className="w-full h-full object-contain bg-slate-950"
                      />
                    ) : (
                      <div className="w-full h-full flex items-center justify-center text-slate-500 font-mono text-xs">
                        P{currentBeat.page} · {currentBeat.panel_id}
                      </div>
                    )}
                  </div>
                )}

                {/* Subtle Top Cinematic Vignette & Beat Badge */}
                <div className="pointer-events-none absolute inset-x-0 top-0 h-20 bg-gradient-to-b from-black/75 via-black/25 to-transparent flex items-start justify-between p-3.5">
                  <div className="flex items-center gap-1.5 flex-wrap">
                    <span
                      data-testid="animatic-beat-counter"
                      className="px-2.5 py-0.5 rounded-full bg-slate-950/85 border border-white/20 text-[11px] font-mono font-semibold text-white backdrop-blur-md"
                    >
                      第 {beatIdx + 1} / {beats.length} 镜 · P{currentBeat.page} ({currentBeat.panel_id})
                    </span>
                    <span className="px-2 py-0.5 rounded-full bg-indigo-600/80 text-white text-[10px] font-semibold backdrop-blur-md">
                      {currentCloudClip
                        ? '云端 AI 动态镜头'
                        : currentBeat.pan_preset === 'impact_shake'
                          ? '冲击震动'
                          : currentBeat.pan_preset === 'pan_lr'
                            ? '横移推镜'
                            : currentBeat.pan_preset === 'slow_drift'
                              ? '情绪缓推'
                              : '焦点拉近'}
                    </span>
                    {currentCloudClip && (
                      <span
                        data-testid="reader-beat-ai-clip-badge"
                        className="px-2 py-0.5 rounded-full bg-emerald-600/90 border border-white/25 text-white text-[10px] font-semibold flex items-center gap-1 backdrop-blur-md"
                      >
                        <Sparkles className="w-2.5 h-2.5" />
                        <span>AI动态镜头已就绪</span>
                      </span>
                    )}
                  </div>

                  {currentBeat.sfx_text && (
                    <span className="px-3 py-1 rounded-xl bg-rose-600/90 border border-white/30 text-white text-sm font-black tracking-wide shadow-lg -rotate-3">
                      {currentBeat.sfx_text}
                    </span>
                  )}
                </div>

                {/* Animated Bottom Dialogue Caption Bar */}
                <div
                  key={`cap-${currentBeat.beat_index}`}
                  data-testid="animatic-caption-bar"
                  className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/95 via-black/75 to-transparent pt-10 pb-4 px-5 flex flex-col items-center text-center gap-1.5 mf-caption-in"
                >
                  {currentBeat.speaker && (
                    <span
                      className={`px-2.5 py-0.5 rounded-full text-[11px] font-bold shadow-sm ${
                        currentBeat.kind === 'shout'
                          ? 'bg-rose-600 text-white'
                          : currentBeat.kind === 'thought'
                            ? 'bg-sky-600 text-white'
                            : currentBeat.kind === 'narration'
                              ? 'bg-slate-700 text-slate-100'
                              : 'bg-indigo-600 text-white'
                      }`}
                    >
                      {currentBeat.speaker}
                    </span>
                  )}
                  <p
                    data-testid="animatic-caption-text"
                    className="text-sm sm:text-base font-semibold text-white leading-relaxed max-w-2xl drop-shadow-[0_2px_6px_rgba(0,0,0,0.9)]"
                  >
                    {currentBeat.caption_text || `（第 ${currentBeat.page} 页 · ${currentBeat.panel_id} 无声镜头）`}
                  </p>
                </div>
              </div>
            )}

            {/* Single-Shot gflow Cloud AI Video Upgrade Drawer inside Animatic Reader */}
            {gflowDrawerOpen && project && (
              <div
                data-testid="reader-gflow-drawer"
                className="absolute inset-x-4 bottom-3 z-30 max-w-4xl mx-auto shadow-2xl"
                onClick={(e) => e.stopPropagation()}
              >
                <div className="relative rounded-2xl bg-studio-panel border border-studio-borderStrong p-1.5 shadow-float">
                  <GflowBeatUpgradePanel
                    project={project}
                    beats={beats}
                    initialPage={currentBeat?.page || activePage}
                    initialPanelId={currentBeat?.panel_id}
                    defaultAspect={animaticAspect}
                    compact
                    onClipsChanged={setCloudClips}
                    onClose={() => setGflowDrawerOpen(false)}
                    onToast={(m, k) => onToast?.(m, k)}
                  />
                </div>
              </div>
            )}
          </div>
        ) : (
          /* 3) Mobile Webtoon Continuous Vertical Scroll Preview (420px phone width) */
          <div
            ref={webtoonContainerRef}
            onScroll={handleWebtoonScroll}
            data-testid="reader-webtoon-stage"
            className="w-full h-full overflow-y-auto studio-scroll py-5 flex justify-center"
          >
            <div className="w-[420px] max-w-[94vw] flex flex-col shrink-0">
              <div className="px-3 py-2 rounded-t-2xl bg-[#111623] border border-b-0 border-white/15 flex items-center justify-between text-[11px] text-slate-300">
                <span className="flex items-center gap-1.5 font-medium">
                  <Smartphone className="w-3.5 h-3.5 text-indigo-400" />
                  <span>手机条漫连续预览视口 (420px)</span>
                </span>
                <span className="font-mono text-slate-400">共 {totalPages} 页</span>
              </div>
              <div className="rounded-b-2xl overflow-hidden border border-white/15 shadow-[0_20px_60px_rgba(0,0,0,0.75)] bg-white">
                {pages.map((pg) => (
                  <div
                    key={pg.page}
                    ref={(el) => {
                      webtoonPageRefs.current[pg.page] = el;
                    }}
                    className="relative group"
                  >
                    <ReaderPageImage
                      page={pg}
                      livingPanels={livingByPage[pg.page] || []}
                      panelLayersMap={panelLayersMap}
                      livingEnabled={livingEnabled}
                      eager={pg.page <= 12}
                      className="w-full aspect-[210/297]"
                      imgClassName="w-full h-full object-contain bg-white block"
                    />
                    <button
                      type="button"
                      onClick={() => {
                        onEditPageInCanvas(pg.page);
                        onClose();
                      }}
                      className="absolute top-2.5 right-2.5 opacity-0 group-hover:opacity-100 transition px-2 py-1 rounded-lg bg-slate-950/85 border border-white/20 text-white text-[10.5px] font-medium flex items-center gap-1 backdrop-blur-md"
                    >
                      <Paintbrush className="w-3 h-3 text-emerald-400" />
                      <span>精修 P{pg.page}</span>
                    </button>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Bottom Scrubber & Navigation Bar (Adapts cleanly between Book Scrubber and Animatic Transport Controls!) */}
      {viewMode === 'animatic' ? (
        <footer
          data-testid="animatic-controls-bar"
          className="relative z-20 h-14 px-5 border-t border-white/10 bg-[#0b0f19]/85 backdrop-blur-xl flex items-center justify-between gap-3 shrink-0"
        >
          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              data-testid="animatic-prev-btn"
              disabled={beatIdx <= 0}
              onClick={() => setBeatIdx((i) => Math.max(0, i - 1))}
              className="h-8 px-2.5 rounded-lg bg-white/8 hover:bg-white/14 border border-white/12 text-xs font-medium text-slate-200 flex items-center gap-1 disabled:opacity-35 transition"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
              <span>上一镜</span>
            </button>
            <button
              type="button"
              data-testid="animatic-play-btn"
              disabled={beats.length === 0}
              onClick={() => {
                if (beatIdx >= beats.length - 1 && !animaticPlaying) setBeatIdx(0);
                setAnimaticPlaying((p) => !p);
              }}
              className="spatial-cta-energy h-8 px-3.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold flex items-center gap-1.5 shadow-sm disabled:opacity-40 active:scale-[0.98] transition"
            >
              {animaticPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5 fill-current" />}
              <span>{animaticPlaying ? '暂停 (Space)' : '播放动态漫画'}</span>
            </button>
            <button
              type="button"
              data-testid="animatic-next-btn"
              disabled={beatIdx >= beats.length - 1}
              onClick={() => setBeatIdx((i) => Math.min(Math.max(0, beats.length - 1), i + 1))}
              className="h-8 px-2.5 rounded-lg bg-white/8 hover:bg-white/14 border border-white/12 text-xs font-medium text-slate-200 flex items-center gap-1 disabled:opacity-35 transition"
            >
              <span>下一镜</span>
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>

          {/* Beat Progress Scrubber — 2100 Optical Cinema Timeline */}
          <div className="flex-1 max-w-lg flex items-center gap-2.5">
            <span className="text-[11px] font-mono tabular-nums text-slate-400 shrink-0">#{beatIdx + 1}</span>
            <input
              type="range"
              data-testid="animatic-beat-slider"
              min={0}
              max={Math.max(0, beats.length - 1)}
              step={1}
              value={beatIdx}
              style={{
                '--range-pct': `${beats.length > 1 ? Math.round((beatIdx / (beats.length - 1)) * 100) : 0}%`,
              } as React.CSSProperties}
              onChange={(e) => setBeatIdx(Number(e.target.value))}
              className="spatial-cinema-range flex-1"
            />
            <span className="text-[11px] font-mono tabular-nums text-slate-400 shrink-0">#{Math.max(1, beats.length)}</span>
          </div>

          {/* Speed Pills (LiquidTabs) + Optional TTS Toggle */}
          <div className="flex items-center gap-1.5 shrink-0">
            <LiquidTabs<string>
              value={String(animaticSpeed)}
              onChange={(v) => setAnimaticSpeed(Number(v) as 0.75 | 1 | 1.5)}
              className="bg-white/5 border-white/10"
              buttonClassName="h-6 px-2 text-[11px] font-mono font-semibold"
              inactiveTextClassName="text-slate-300 hover:text-white"
              options={([0.75, 1, 1.5] as const).map((sp) => ({
                id: String(sp),
                testId: `animatic-speed-${sp}`,
                label: `${sp}x`,
              }))}
            />
            <button
              type="button"
              data-testid="reader-gflow-upgrade-btn"
              onClick={() => {
                setAnimaticPlaying(false);
                setGflowDrawerOpen((v) => !v);
              }}
              title="将当前分镜单镜升级为 Google Flow 云端 AI 动态视频（0 本地显存，二次确认防误扣）"
              className={`h-7 px-2.5 rounded-lg border text-[11px] font-semibold flex items-center gap-1 whitespace-nowrap transition ${
                gflowDrawerOpen
                  ? 'bg-sky-600 border-sky-400 text-white shadow-sm'
                  : 'bg-white/8 hover:bg-white/14 border-white/15 text-sky-200'
              }`}
            >
              <Cloud className="w-3.5 h-3.5 shrink-0" />
              <span>AI 动态镜头</span>
              {cloudClips.length > 0 && (
                <span className="px-1 rounded-full bg-emerald-500/30 text-emerald-200 font-mono text-[10px]">
                  {cloudClips.length}
                </span>
              )}
            </button>
            <button
              type="button"
              data-testid="animatic-tts-toggle"
              onClick={() => setTtsEnabled((v) => !v)}
              title="开启/关闭浏览器语音朗读对白（Web Speech API）"
              className={`h-7 px-2 rounded-lg border text-[11px] font-medium flex items-center gap-1 transition ${
                ttsEnabled
                  ? 'bg-emerald-600 border-emerald-500 text-white'
                  : 'bg-white/6 hover:bg-white/12 border-white/12 text-slate-300'
              }`}
            >
              {ttsEnabled ? <Volume2 className="w-3.5 h-3.5" /> : <VolumeX className="w-3.5 h-3.5" />}
              <span className="hidden lg:inline">{ttsEnabled ? '朗读开' : '静音'}</span>
            </button>
          </div>
        </footer>
      ) : (
        <footer
          data-testid="reader-scrubber-bar"
          className="relative z-20 h-14 px-5 border-t border-white/10 bg-[#0b0f19]/85 backdrop-blur-xl flex items-center justify-between gap-4 shrink-0"
        >
        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            data-testid="reader-prev-btn"
            disabled={!canPrev && viewMode !== 'webtoon'}
            onClick={() => {
              if (viewMode === 'webtoon') scrollToWebtoonPage(Math.max(1, activePage - 1));
              else goPrev();
            }}
            className="h-8 px-2.5 rounded-lg bg-white/8 hover:bg-white/14 border border-white/12 text-xs font-medium text-slate-200 flex items-center gap-1 disabled:opacity-35 active:scale-[0.97] transition"
          >
            <ChevronLeft className="w-3.5 h-3.5" />
            <span>上一页</span>
          </button>
          <button
            type="button"
            data-testid="reader-next-btn"
            disabled={!canNext && viewMode !== 'webtoon'}
            onClick={() => {
              if (viewMode === 'webtoon') scrollToWebtoonPage(Math.min(totalPages, activePage + 1));
              else goNext();
            }}
            className="h-8 px-2.5 rounded-lg bg-white/8 hover:bg-white/14 border border-white/12 text-xs font-medium text-slate-200 flex items-center gap-1 disabled:opacity-35 active:scale-[0.97] transition"
          >
            <span>下一页</span>
            <ChevronRight className="w-3.5 h-3.5" />
          </button>
        </div>

        {/* Project 2100 Optical Cinema Timeline Scrubber with Living-Panel Micro-Notches & Anchored Hover Preview */}
        <CinemaTimelineScrubber
          min={1}
          max={Math.max(1, totalPages)}
          value={activePage}
          onChange={scrollToWebtoonPage}
          startLabel="P1"
          endLabel={`P${Math.max(1, totalPages)}`}
          pages={pages.map((p) => ({
            page: p.page,
            previewUrl: p.composed_url || p.preview_url || null,
            livingCount: (livingByPage[p.page] || []).length,
          }))}
          className="flex-1 max-w-xl"
        />

        <div className="hidden md:flex items-center gap-2 text-[11px] text-slate-400 shrink-0">
          <span>
            {viewMode === 'spread' && direction === 'rtl'
              ? '← 下跨页 · → 上跨页'
              : `← 上${stepSize > 1 ? '跨' : '一'}页 · → 下${stepSize > 1 ? '跨' : '一'}页`}
          </span>
          <span>·</span>
          <span>Esc 退出阅读</span>
        </div>
        </footer>
      )}
    </div>
  );
};
