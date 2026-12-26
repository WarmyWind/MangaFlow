import React, { useEffect, useState } from 'react';
import { BookOpen, Check, Layers, Music2, RefreshCw, Sparkles } from 'lucide-react';
import type { ThemeMode } from '../../types/studio';
import { playGlassTick } from './TactileSoundEngine';

export interface ProjectGalleryItem {
  id: string;
  title: string;
  mode?: string;
  style?: string;
  color_mode?: string;
  pages_count?: number;
  total_panels?: number;
  completed_panels?: number;
  thumb_url?: string | null;
  cover_url?: string | null;
  living_panels_count?: number;
  has_source_pages?: boolean;
  bgm_preset?: string | null;
  mtime?: number;
}

export interface ProjectGalleryDeckProps {
  /** Projects list from `GET /api/workbench/projects` (supports enriched `cover_url`, `living_panels_count`, `has_source_pages`, `bgm_preset`). */
  projects: ProjectGalleryItem[];
  /** Currently open project ID (renders luminous active optical ring). */
  activeProjectId?: string | null;
  /** Invoked on 1-click project open (or keyboard Enter/Space). */
  onOpenProject: (projectId: string) => void;
  /** Optional max items to display (default 8; pass 0 to show all). */
  maxItems?: number;
  /** Display layout: horizontal cinema `'shelf'` or adaptive `'grid'` (default `'shelf'`). */
  layout?: 'shelf' | 'grid';
  /** Optional section header title; pass `null` to hide header row. */
  heading?: string | null;
  /** Optional right-side header action slot. */
  headerAction?: React.ReactNode;
  /** Optional hover callback for viewport ambient aurora sync. */
  onHoverProject?: (project: ProjectGalleryItem | null) => void;
  /** Optional explicit theme override; auto-detects `data-theme` when omitted. */
  theme?: ThemeMode;
  className?: string;
}

const BGM_SHORT_LABELS: Record<string, string> = {
  sunset_melancholy: '暮光钢琴',
  rain_noir: '雨夜微光',
  cyber_holo: '霓虹全息',
  shonen_impact: '燃魂决战',
  comedy_deadpan: '日常吐槽',
  nostalgia_box: '时光八音盒',
};

const CARD_ACCENTS = ['#6366f1', '#0ea5e9', '#f59e0b', '#ec4899', '#10b981', '#8b5cf6'];

function detectTheme(override?: ThemeMode): ThemeMode {
  if (override) return override;
  if (typeof document === 'undefined') return 'dark';
  return document.documentElement.getAttribute('data-theme') === 'light' ? 'light' : 'dark';
}

function accentForProject(project: ProjectGalleryItem, index: number): string {
  if (project.has_source_pages || project.mode === 'manga2manga') return '#f59e0b';
  if (project.bgm_preset === 'rain_noir' || project.bgm_preset === 'cyber_holo') return '#0ea5e9';
  if (project.bgm_preset === 'shonen_impact') return '#f43f5e';
  if (project.bgm_preset === 'nostalgia_box') return '#a855f7';
  return CARD_ACCENTS[index % CARD_ACCENTS.length];
}

interface GalleryCardProps {
  project: ProjectGalleryItem;
  index: number;
  isActive: boolean;
  isLight: boolean;
  layout: 'shelf' | 'grid';
  onOpen: (id: string) => void;
  onHover?: (project: ProjectGalleryItem | null) => void;
}

const GalleryCoverCard: React.FC<GalleryCardProps> = ({
  project,
  index,
  isActive,
  isLight,
  layout,
  onOpen,
  onHover,
}) => {
  const [imgBroken, setImgBroken] = useState(false);
  const coverSrc = project.cover_url || project.thumb_url || null;
  const showImage = Boolean(coverSrc) && !imgBroken;
  const livingCount = project.living_panels_count ?? 0;
  const isRedraw = Boolean(project.has_source_pages) || project.mode === 'manga2manga';
  const accent = accentForProject(project, index);
  const bgmLabel = project.bgm_preset ? BGM_SHORT_LABELS[project.bgm_preset] || '已配乐' : null;

  useEffect(() => {
    setImgBroken(false);
  }, [coverSrc]);

  const handleActivate = () => {
    playGlassTick(1.14);
    onOpen(project.id);
  };

  return (
    <button
      type="button"
      data-testid={`project-gallery-card-${project.id}`}
      data-glow-card=""
      data-tilt-card=""
      data-active={isActive ? '1' : '0'}
      onClick={handleActivate}
      onMouseEnter={() => {
        playGlassTick(0.96 + (index % 6) * 0.035);
        onHover?.(project);
      }}
      onMouseLeave={() => onHover?.(null)}
      onFocus={() => onHover?.(project)}
      onBlur={() => onHover?.(null)}
      aria-label={`打开作品 ${project.title}`}
      className={`group relative text-left rounded-2xl border overflow-hidden transition-all duration-200 outline-none focus-visible:ring-2 focus-visible:ring-indigo-400/85 active:scale-[0.985] ${
        layout === 'shelf' ? 'w-[156px] sm:w-[166px] shrink-0' : 'w-full'
      }`}
      style={{
        aspectRatio: '210 / 286',
        backgroundColor: isLight ? 'rgba(255, 255, 255, 0.88)' : 'rgba(15, 20, 34, 0.86)',
        borderColor: isActive
          ? isLight
            ? 'rgba(79, 70, 229, 0.68)'
            : 'rgba(129, 140, 248, 0.78)'
          : isLight
            ? 'rgba(15, 23, 42, 0.12)'
            : 'rgba(255, 255, 255, 0.13)',
        boxShadow: isActive
          ? `0 0 0 1.5px ${accent}99, 0 16px 34px rgba(0, 0, 0, ${isLight ? 0.14 : 0.48})`
          : isLight
            ? '0 10px 26px rgba(15, 23, 42, 0.10), inset 0 1px 0 rgba(255, 255, 255, 0.96)'
            : '0 14px 34px rgba(0, 0, 0, 0.46), inset 0 1px 0 rgba(255, 255, 255, 0.14)',
      }}
    >
      {/* Holographic Specular Foil Glint (driven automatically by global 3D tilt optics) */}
      <div className="tilt-foil" aria-hidden="true" />

      {/* Cover Artwork OR Art-Directed Typographic Cover Fallback */}
      {showImage ? (
        <img
          src={coverSrc ?? undefined}
          alt={project.title}
          loading="lazy"
          draggable={false}
          onError={() => setImgBroken(true)}
          className="absolute inset-0 w-full h-full object-cover transition-transform duration-500 ease-out group-hover:scale-[1.04]"
        />
      ) : (
        <div
          className="absolute inset-0 flex flex-col justify-between p-3.5"
          style={{
            background: `radial-gradient(circle at 22% 20%, ${accent}48, transparent 58%), radial-gradient(circle at 85% 80%, rgba(56,189,248,0.24), transparent 56%), ${
              isLight
                ? 'linear-gradient(155deg, #f8fafc 0%, #e2e8f0 100%)'
                : 'linear-gradient(155deg, #141a2e 0%, #090c17 100%)'
            }`,
          }}
        >
          <span
            className="w-7 h-7 rounded-xl flex items-center justify-center border"
            style={{
              backgroundColor: `${accent}26`,
              borderColor: `${accent}66`,
              color: isLight ? '#1e1b4b' : '#e0e7ff',
            }}
          >
            <BookOpen className="w-3.5 h-3.5" />
          </span>
          <div className="my-auto">
            <div
              className={`text-xs font-bold line-clamp-3 leading-snug ${
                isLight ? 'text-slate-900' : 'text-white'
              }`}
            >
              {project.title}
            </div>
          </div>
          <div className="h-0.5 w-8 rounded-full" style={{ backgroundColor: accent }} />
        </div>
      )}

      {/* Subtle Tankobon Left Spine Crease */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-y-0 left-0 w-3 z-[3]"
        style={{
          background:
            'linear-gradient(90deg, rgba(0,0,0,0.38) 0%, rgba(255,255,255,0.22) 28%, rgba(0,0,0,0.18) 58%, transparent 100%)',
        }}
      />

      {/* Top Telemetry Badge Row (Dark frosted pills guarantee >= 8:1 WCAG AA contrast over bright cover corners) */}
      <div className="pointer-events-none absolute top-2 inset-x-2 z-[7] flex items-start justify-between gap-1">
        <div className="flex flex-col gap-1 items-start min-w-0">
          {isRedraw && (
            <span
              data-testid={`project-gallery-redraw-${project.id}`}
              className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[9px] font-semibold backdrop-blur-md border"
              style={{
                backgroundColor: 'rgba(12, 16, 28, 0.82)',
                borderColor: 'rgba(251, 191, 36, 0.55)',
                color: '#fde68a',
              }}
            >
              <RefreshCw className="w-2.5 h-2.5 shrink-0" />
              <span>原漫重绘</span>
            </span>
          )}
          {livingCount > 0 && (
            <span
              data-testid={`project-gallery-living-${project.id}`}
              className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[9px] font-semibold tabular-nums backdrop-blur-md border"
              style={{
                backgroundColor: 'rgba(12, 16, 28, 0.84)',
                borderColor: 'rgba(129, 140, 248, 0.65)',
                color: '#e0e7ff',
                boxShadow: '0 0 10px rgba(99, 102, 241, 0.35)',
              }}
            >
              <Sparkles className="w-2.5 h-2.5 text-amber-300 shrink-0" />
              <span>{livingCount} 动态格</span>
            </span>
          )}
        </div>

        {isActive && (
          <span
            className="w-5 h-5 rounded-full flex items-center justify-center border shrink-0"
            style={{
              backgroundColor: 'rgba(79, 70, 229, 0.92)',
              borderColor: 'rgba(255, 255, 255, 0.72)',
              color: '#ffffff',
              boxShadow: '0 0 12px rgba(99, 102, 241, 0.75)',
            }}
            title="当前打开的作品"
          >
            <Check className="w-3 h-3 stroke-[2.6]" />
          </span>
        )}
      </div>

      {/* Bottom Frosted Glass Title & Metadata Plate */}
      <div
        className="pointer-events-none absolute inset-x-0 bottom-0 z-[7] px-2.5 pt-6 pb-2.5"
        style={{
          background:
            'linear-gradient(to top, rgba(6, 9, 17, 0.94) 0%, rgba(10, 14, 26, 0.78) 64%, rgba(10, 14, 26, 0.0) 100%)',
        }}
      >
        <div className="text-[12px] font-bold text-white leading-tight truncate drop-shadow-sm">
          {project.title}
        </div>
        <div className="flex items-center gap-1.5 mt-1.5 flex-wrap">
          {typeof project.pages_count === 'number' && (
            <span className="inline-flex items-center gap-0.5 px-1.5 py-[1px] rounded bg-white/14 border border-white/18 text-[9px] font-mono font-semibold text-slate-100 tabular-nums">
              <Layers className="w-2.5 h-2.5 opacity-80" />
              {project.pages_count}P
            </span>
          )}
          {bgmLabel && (
            <span className="inline-flex items-center gap-0.5 px-1.5 py-[1px] rounded bg-indigo-500/25 border border-indigo-300/35 text-[9px] font-medium text-indigo-100 truncate max-w-[82px]">
              <Music2 className="w-2.5 h-2.5 shrink-0" />
              <span className="truncate">{bgmLabel}</span>
            </span>
          )}
        </div>
      </div>
    </button>
  );
};

/**
 * ProjectGalleryDeck — Year-2100 VisionOS 3D Collectible Manga Cover Shelf.
 *
 * Displays user manga projects directly from enriched `GET /api/workbench/projects`
 * (`cover_url`, `living_panels_count`, `has_source_pages`, `bgm_preset`) with zero N+1 fetches,
 * cursor-tracked 3D tilt + holographic foil glint, tactile glass soundscapes, and 1-click open.
 */
export const ProjectGalleryDeck: React.FC<ProjectGalleryDeckProps> = ({
  projects,
  activeProjectId = null,
  onOpenProject,
  maxItems = 8,
  layout = 'shelf',
  heading = '最近作品典藏架',
  headerAction,
  onHoverProject,
  theme,
  className = '',
}) => {
  const [resolvedTheme, setResolvedTheme] = useState<ThemeMode>(() => detectTheme(theme));

  useEffect(() => {
    if (theme) {
      setResolvedTheme(theme);
      return;
    }
    setResolvedTheme(detectTheme());
    if (typeof document === 'undefined' || typeof MutationObserver === 'undefined') return;
    const obs = new MutationObserver(() => setResolvedTheme(detectTheme()));
    obs.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    return () => obs.disconnect();
  }, [theme]);

  if (!projects || projects.length === 0) {
    return null;
  }

  const visibleProjects = maxItems > 0 ? projects.slice(0, maxItems) : projects;
  const isLight = resolvedTheme === 'light';

  return (
    <section
      data-testid="project-gallery-deck"
      className={`w-full space-y-2.5 select-none ${className}`}
    >
      {heading !== null && (
        <div className="flex items-center justify-between gap-2 px-0.5">
          <div className="flex items-center gap-2 min-w-0">
            <span className="text-xs font-bold tracking-wide text-studio-text truncate">
              {heading}
            </span>
            <span className="px-1.5 py-0.5 rounded-full studio-badge-neutral text-[9.5px] font-mono tabular-nums shrink-0">
              {projects.length} 部
            </span>
          </div>
          {headerAction && <div className="shrink-0">{headerAction}</div>}
        </div>
      )}

      {layout === 'shelf' ? (
        <div className="flex items-stretch gap-3 overflow-x-auto studio-scroll px-1 py-2 -mx-1">
          {visibleProjects.map((project, idx) => (
            <GalleryCoverCard
              key={project.id}
              project={project}
              index={idx}
              isActive={activeProjectId === project.id}
              isLight={isLight}
              layout="shelf"
              onOpen={onOpenProject}
              onHover={onHoverProject}
            />
          ))}
        </div>
      ) : (
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-3 p-1">
          {visibleProjects.map((project, idx) => (
            <GalleryCoverCard
              key={project.id}
              project={project}
              index={idx}
              isActive={activeProjectId === project.id}
              isLight={isLight}
              layout="grid"
              onOpen={onOpenProject}
              onHover={onHoverProject}
            />
          ))}
        </div>
      )}
    </section>
  );
};
