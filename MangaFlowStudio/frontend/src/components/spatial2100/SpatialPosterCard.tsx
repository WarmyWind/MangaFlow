import React, { useEffect, useState } from 'react';
import {
  Archive,
  Download,
  ExternalLink,
  Image as ImageIcon,
  Loader2,
  Moon,
  Sparkles,
  Sun,
} from 'lucide-react';
import type { ThemeMode } from '../../types/studio';
import { HoloGeneratingVeil } from './HoloGeneratingVeil';
import { SpatialExportReveal } from './SpatialExportReveal';
import { playGlassTick, playSuccessAura } from './TactileSoundEngine';

export type SharePosterTheme = 'obsidian' | 'porcelain';

export interface SharePosterResult {
  ok?: boolean;
  width?: number;
  height?: number;
  filename?: string;
  download_url?: string;
  file_url?: string;
  size_bytes?: number;
  palette?: string[];
}

export interface CollectorBundleResult {
  ok?: boolean;
  filename?: string;
  download_url?: string;
  file_url?: string;
  size_bytes?: number;
  included_count?: number;
  included_formats?: string[];
  missing_formats?: string[];
  files_included?: string[];
  cover_url?: string;
  pages?: number;
  living_panels_count?: number;
}

export interface SpatialPosterCardProps {
  /** Active project ID used for `POST /api/workbench/projects/{id}/export/share-poster` & `/collector-bundle`. */
  projectId: string;
  /** Project display title. */
  title: string;
  /** Optional cover artwork URL for live pre-render 3:4 poster preview. */
  coverUrl?: string | null;
  /** Optional page number to feature on the share poster (default `1`). */
  page?: number;
  /** Optional page count metadata. */
  pageCount?: number;
  /** Optional active Living Panels count. */
  livingCount?: number;
  /** Optional custom poster generator overriding the built-in fetch to `/export/share-poster`. */
  onGeneratePoster?: (opts: {
    page: number;
    theme: SharePosterTheme;
    tagline?: string;
  }) => Promise<SharePosterResult>;
  /** Optional custom collector bundle generator overriding the built-in fetch to `/export/collector-bundle`. */
  onGenerateBundle?: () => Promise<CollectorBundleResult>;
  /** Optional native Explorer reveal callback. */
  onOpenInExplorer?: (urlOrPath?: string) => void;
  /** Optional toast feedback callback. */
  onToast?: (message: string, kind?: 'info' | 'success' | 'error') => void;
  /** Compact density for tight export modal folds (default false). */
  compact?: boolean;
  /** Optional explicit UI theme override; auto-detects `data-theme` when omitted. */
  theme?: ThemeMode;
  className?: string;
}

function detectTheme(override?: ThemeMode): ThemeMode {
  if (override) return override;
  if (typeof document === 'undefined') return 'dark';
  return document.documentElement.getAttribute('data-theme') === 'light' ? 'light' : 'dark';
}

function formatSize(bytes?: number | null): string | null {
  if (typeof bytes !== 'number' || !Number.isFinite(bytes) || bytes <= 0) return null;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

async function postJson<T>(url: string, body: Record<string, unknown>): Promise<T> {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  const text = await res.text();
  let parsed: unknown = {};
  try {
    parsed = text ? JSON.parse(text) : {};
  } catch {
    throw new Error(text || `HTTP ${res.status}`);
  }
  if (!res.ok) {
    const err = parsed as { error?: string };
    throw new Error(err?.error || `请求失败 (${res.status})`);
  }
  return parsed as T;
}

/**
 * SpatialPosterCard — Year-2100 3D Collectible Release Poster Previewer & Collector Bundle Packer.
 *
 * Pairs an interactive 3D-tilted `1200×1600` (3:4) social share poster stage (`Obsidian 曜石暗金` /
 * `Porcelain 瓷釉浅光` theme switcher) with 1-click Poster Export & 1-click Collector Edition `.ZIP`
 * Bundle packaging crowned by `<SpatialExportReveal />`.
 */
export const SpatialPosterCard: React.FC<SpatialPosterCardProps> = ({
  projectId,
  title,
  coverUrl,
  page = 1,
  pageCount,
  livingCount = 0,
  onGeneratePoster,
  onGenerateBundle,
  onOpenInExplorer,
  onToast,
  compact = false,
  theme,
  className = '',
}) => {
  const [uiTheme, setUiTheme] = useState<ThemeMode>(() => detectTheme(theme));
  const [posterTheme, setPosterTheme] = useState<SharePosterTheme>('obsidian');
  const [tagline, setTagline] = useState('');
  const [posterLoading, setPosterLoading] = useState(false);
  const [posterResult, setPosterResult] = useState<SharePosterResult | null>(null);
  const [posterVersion, setPosterVersion] = useState(0);

  const [bundleLoading, setBundleLoading] = useState(false);
  const [bundleResult, setBundleResult] = useState<CollectorBundleResult | null>(null);
  const [revealOpen, setRevealOpen] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    if (theme) {
      setUiTheme(theme);
      return;
    }
    setUiTheme(detectTheme());
    if (typeof document === 'undefined' || typeof MutationObserver === 'undefined') return;
    const obs = new MutationObserver(() => setUiTheme(detectTheme()));
    obs.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    return () => obs.disconnect();
  }, [theme]);

  const handleGeneratePoster = async () => {
    if (!projectId || posterLoading) return;
    playGlassTick(1.06);
    setErrorMsg(null);
    setPosterLoading(true);
    try {
      const res = onGeneratePoster
        ? await onGeneratePoster({
            page,
            theme: posterTheme,
            tagline: tagline.trim() || undefined,
          })
        : await postJson<SharePosterResult>(
            `/api/workbench/projects/${encodeURIComponent(projectId)}/export/share-poster`,
            {
              page,
              theme: posterTheme,
              tagline: tagline.trim(),
            },
          );
      setPosterResult(res);
      setPosterVersion((v) => v + 1);
      playSuccessAura();
      onToast?.(
        `已生成 ${res.width || 1200}×${res.height || 1600} 商业宣发海报 (${
          posterTheme === 'obsidian' ? '曜石暗金' : '瓷釉浅光'
        })`,
        'success',
      );
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      setErrorMsg(msg);
      onToast?.(`生成宣发海报失败: ${msg}`, 'error');
    } finally {
      setPosterLoading(false);
    }
  };

  const handleGenerateBundle = async () => {
    if (!projectId || bundleLoading) return;
    playGlassTick(1.1);
    setErrorMsg(null);
    setBundleLoading(true);
    try {
      const res = onGenerateBundle
        ? await onGenerateBundle()
        : await postJson<CollectorBundleResult>(
            `/api/workbench/projects/${encodeURIComponent(projectId)}/export/collector-bundle`,
            {},
          );
      setBundleResult(res);
      setRevealOpen(true);
      onToast?.(
        `典藏合集打包完成（内含 ${res.included_count ?? res.files_included?.length ?? 1} 项成品）`,
        'success',
      );
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      setErrorMsg(msg);
      onToast?.(`打包典藏合集失败: ${msg}`, 'error');
    } finally {
      setBundleLoading(false);
    }
  };

  const isLight = uiTheme === 'light';
  const posterPreviewRaw = posterResult?.file_url || posterResult?.download_url || null;
  const posterPreviewUrl = posterPreviewRaw
    ? `${posterPreviewRaw}${posterPreviewRaw.includes('?') ? '&' : '?'}v=${posterVersion}`
    : null;
  const posterDownloadUrl = posterResult?.download_url || posterResult?.file_url || null;
  const isPosterObsidian = posterTheme === 'obsidian';

  return (
    <div
      data-testid="spatial-poster-card"
      data-glow-card=""
      className={`rounded-2xl border backdrop-blur-xl transition-colors space-y-3 ${
        compact ? 'p-3' : 'p-4'
      } ${className}`}
      style={{
        backgroundColor: isLight ? 'rgba(255, 255, 255, 0.86)' : 'rgba(15, 20, 34, 0.84)',
        borderColor: isLight ? 'rgba(15, 23, 42, 0.11)' : 'rgba(255, 255, 255, 0.12)',
        boxShadow: isLight
          ? '0 12px 30px rgba(15, 23, 42, 0.09), inset 0 1px 0 rgba(255, 255, 255, 0.96)'
          : '0 16px 38px rgba(0, 0, 0, 0.44), inset 0 1px 0 rgba(255, 255, 255, 0.12)',
      }}
    >
      <div className="flex flex-col sm:flex-row items-center sm:items-stretch gap-4">
        {/* Left: Interactive 3D-Tilted Collectible 3:4 Poster Stage */}
        <div
          data-testid="spatial-poster-preview-stage"
          data-tilt-card=""
          className={`relative shrink-0 rounded-xl border overflow-hidden select-none ${
            compact ? 'w-[126px]' : 'w-[152px]'
          }`}
          style={{
            aspectRatio: '3 / 4',
            backgroundColor: isPosterObsidian ? '#090c17' : '#f4f6fb',
            borderColor: isPosterObsidian
              ? 'rgba(255, 255, 255, 0.16)'
              : 'rgba(15, 23, 42, 0.14)',
            boxShadow: isPosterObsidian
              ? '0 16px 34px rgba(0, 0, 0, 0.55), inset 0 1px 0 rgba(255,255,255,0.22)'
              : '0 14px 30px rgba(15, 23, 42, 0.16), inset 0 1px 0 rgba(255,255,255,0.96)',
          }}
        >
          <div className="tilt-foil" aria-hidden="true" />

          {posterPreviewUrl ? (
            <img
              src={posterPreviewUrl}
              alt={`${title} 宣发海报`}
              data-testid="spatial-poster-rendered-img"
              draggable={false}
              className="w-full h-full object-cover"
            />
          ) : (
            /* Live Interactive Pre-Render 3:4 Poster Preview matching Obsidian / Porcelain aesthetic */
            <div
              className="relative w-full h-full flex flex-col justify-between p-2.5"
              style={{
                background: isPosterObsidian
                  ? 'radial-gradient(circle at 22% 18%, rgba(245,158,11,0.32), transparent 55%), radial-gradient(circle at 80% 82%, rgba(99,102,241,0.34), transparent 58%), linear-gradient(160deg, #11162a 0%, #070a13 100%)'
                  : 'radial-gradient(circle at 22% 18%, rgba(79,70,229,0.18), transparent 56%), radial-gradient(circle at 82% 84%, rgba(236,72,153,0.14), transparent 56%), linear-gradient(160deg, #ffffff 0%, #eaf0f9 100%)',
              }}
            >
              <div className="flex items-center justify-between text-[8px] font-mono tracking-wider uppercase">
                <span className={isPosterObsidian ? 'text-amber-300' : 'text-indigo-700'}>
                  3:4 · 1200×1600
                </span>
                <span className={isPosterObsidian ? 'text-slate-400' : 'text-slate-500'}>
                  P{page}
                </span>
              </div>

              <div className="relative flex-1 my-1.5 rounded-lg overflow-hidden border border-white/15 shadow-lg bg-slate-900/40">
                {coverUrl ? (
                  <img
                    src={coverUrl}
                    alt={title}
                    draggable={false}
                    className="w-full h-full object-cover"
                  />
                ) : (
                  <div className="w-full h-full flex items-center justify-center">
                    <ImageIcon
                      className={`w-6 h-6 ${
                        isPosterObsidian ? 'text-indigo-300/60' : 'text-indigo-500/50'
                      }`}
                    />
                  </div>
                )}
              </div>

              <div className="space-y-0.5 text-center">
                <div
                  className={`text-[10px] font-bold truncate ${
                    isPosterObsidian ? 'text-white' : 'text-slate-900'
                  }`}
                >
                  {title}
                </div>
                <div
                  className={`text-[7.5px] font-mono tracking-[0.14em] uppercase ${
                    isPosterObsidian ? 'text-slate-400' : 'text-slate-500'
                  }`}
                >
                  MangaFlowStudio 2100
                </div>
              </div>
            </div>
          )}

          {/* Holographic Photonic Scan Veil while rendering poster */}
          <HoloGeneratingVeil
            visible={posterLoading}
            compact
            blocking
            stageLabel="渲染海报中…"
            accentColor={isPosterObsidian ? '#f59e0b' : '#4f46e5'}
          />
        </div>

        {/* Right: Theme Switcher, Poster Generator & 1-Click Collector Bundle */}
        <div className="flex-1 min-w-0 flex flex-col justify-between gap-3">
          <div className="space-y-2.5">
            {/* Title & Resolution Spec Badge */}
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <div className="flex items-center gap-1.5 min-w-0">
                <Sparkles className="w-3.5 h-3.5 studio-amber-text shrink-0" />
                <span className="text-xs font-bold text-studio-text truncate">
                  商业宣发海报 & 典藏合集包
                </span>
              </div>
              <span className="px-2 py-0.5 rounded-full studio-badge-neutral text-[9.5px] font-mono tabular-nums shrink-0">
                1200×1600 · 0显存
              </span>
            </div>

            <p className="text-[11px] text-studio-muted leading-snug">
              一键生成适配小红书 / B站 / X 的 3:4 商业发布海报，或将全套成品打包为典藏合集 `.ZIP`。
            </p>

            {/* Obsidian / Porcelain Theme Switcher */}
            <div className="flex items-center gap-1.5 flex-wrap">
              <button
                type="button"
                data-testid="poster-theme-obsidian"
                data-selected={isPosterObsidian ? '1' : '0'}
                onClick={() => {
                  playGlassTick(0.98);
                  setPosterTheme('obsidian');
                }}
                className={`h-7 px-2.5 rounded-full border text-[11px] font-semibold inline-flex items-center gap-1.5 transition active:scale-[0.97] ${
                  isPosterObsidian
                    ? 'studio-badge-amber'
                    : 'bg-studio-surface/75 hover:bg-studio-hover border-studio-border text-studio-secondary'
                }`}
              >
                <Moon className="w-3 h-3 shrink-0" />
                <span>曜石暗金</span>
              </button>

              <button
                type="button"
                data-testid="poster-theme-porcelain"
                data-selected={!isPosterObsidian ? '1' : '0'}
                onClick={() => {
                  playGlassTick(1.08);
                  setPosterTheme('porcelain');
                }}
                className={`h-7 px-2.5 rounded-full border text-[11px] font-semibold inline-flex items-center gap-1.5 transition active:scale-[0.97] ${
                  !isPosterObsidian
                    ? 'studio-badge-indigo'
                    : 'bg-studio-surface/75 hover:bg-studio-hover border-studio-border text-studio-secondary'
                }`}
              >
                <Sun className="w-3 h-3 shrink-0" />
                <span>瓷釉浅光</span>
              </button>

              {posterResult?.size_bytes && (
                <span className="text-[10px] font-mono text-studio-muted tabular-nums ml-auto">
                  {formatSize(posterResult.size_bytes)}
                </span>
              )}
            </div>

            {!compact && (
              <input
                type="text"
                data-testid="poster-tagline-input"
                value={tagline}
                onChange={(e) => setTagline(e.target.value)}
                placeholder="可选海报副标题 / 宣传语（留空自动生成）"
                className="studio-input w-full h-7 px-2.5 text-[11px]"
              />
            )}

            {errorMsg && (
              <div className="rounded-lg studio-error-banner px-2.5 py-1.5 text-[10.5px]">
                {errorMsg}
              </div>
            )}
          </div>

          {/* Action Row: Generate Poster + Download Poster + Pack Collector Bundle */}
          <div className="flex flex-wrap items-center gap-2 pt-0.5">
            <button
              type="button"
              data-testid="poster-generate-btn"
              disabled={posterLoading}
              onClick={() => void handleGeneratePoster()}
              className="h-8 px-3 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-55 text-white text-[11.5px] font-semibold inline-flex items-center gap-1.5 shadow-sm transition active:scale-[0.97]"
            >
              {posterLoading ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <ImageIcon className="w-3.5 h-3.5" />
              )}
              <span>{posterPreviewUrl ? '重新生成海报' : '生成宣发海报'}</span>
            </button>

            {posterDownloadUrl && (
              <a
                href={posterDownloadUrl}
                download={posterResult?.filename || `${projectId}_poster.png`}
                target="_blank"
                rel="noopener noreferrer"
                data-testid="poster-download-link"
                onClick={() => playGlassTick(1.12)}
                className="h-8 px-2.5 rounded-xl bg-studio-surface hover:bg-studio-hover border border-studio-borderStrong text-[11.5px] font-medium text-studio-text inline-flex items-center gap-1 transition active:scale-[0.97]"
              >
                <Download className="w-3.5 h-3.5 studio-accent-text" />
                <span>下载 PNG</span>
              </a>
            )}

            {posterPreviewUrl && (
              <a
                href={posterPreviewUrl}
                target="_blank"
                rel="noopener noreferrer"
                title="新标签页查看 1200×1600 原图"
                className="h-8 w-8 rounded-xl bg-studio-surface hover:bg-studio-hover border border-studio-border text-studio-secondary hover:text-studio-text inline-flex items-center justify-center transition"
              >
                <ExternalLink className="w-3.5 h-3.5" />
              </a>
            )}

            <button
              type="button"
              data-testid="collector-bundle-btn"
              disabled={bundleLoading}
              onClick={() => void handleGenerateBundle()}
              className="h-8 px-3 rounded-xl studio-soft-amber-btn disabled:opacity-55 text-[11.5px] font-semibold inline-flex items-center gap-1.5 transition active:scale-[0.97]"
            >
              {bundleLoading ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Archive className="w-3.5 h-3.5" />
              )}
              <span>打包典藏合集 (.ZIP)</span>
            </button>
          </div>
        </div>
      </div>

      {/* Collector Edition Bundle Celebration Reveal */}
      {revealOpen && bundleResult && (
        <SpatialExportReveal
          open={revealOpen}
          variant="banner"
          title={title}
          subtitle={
            bundleResult.included_formats && bundleResult.included_formats.length > 0
              ? `内含：${bundleResult.included_formats.join(' · ')}`
              : `典藏合集已打包 (${bundleResult.included_count ?? 1} 项成品)`
          }
          coverUrl={bundleResult.cover_url || posterPreviewUrl || coverUrl}
          formatLabel="典藏合集 ZIP"
          fileSizeBytes={bundleResult.size_bytes}
          pageCount={bundleResult.pages ?? pageCount}
          livingCount={bundleResult.living_panels_count ?? livingCount}
          accentColor="#f59e0b"
          downloadUrl={bundleResult.download_url || bundleResult.file_url}
          downloadFilename={bundleResult.filename}
          onOpenInExplorer={
            onOpenInExplorer
              ? () => onOpenInExplorer(bundleResult.download_url || bundleResult.file_url)
              : undefined
          }
          onDismiss={() => setRevealOpen(false)}
          theme={uiTheme}
        />
      )}
    </div>
  );
};
