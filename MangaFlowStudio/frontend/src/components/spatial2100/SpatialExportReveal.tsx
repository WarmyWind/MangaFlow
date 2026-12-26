import React, { useEffect, useRef, useState } from 'react';
import {
  CheckCircle2,
  Clock,
  Download,
  ExternalLink,
  FileBox,
  FolderOpen,
  Layers,
  Sparkles,
  X,
} from 'lucide-react';
import type { ThemeMode } from '../../types/studio';
import { HolographicBookShowcase } from './HolographicBookShowcase';
import { playGlassTick, playSuccessAura } from './TactileSoundEngine';

export interface SpatialExportRevealProps {
  /** Controls visibility (default true so component can also be conditionally mounted). */
  open?: boolean;
  /** Book/project title displayed on the 3D Tankobon and celebration header. */
  title: string;
  /** Optional subtitle (e.g. "第 1 话 · 商业漫画典藏版"). */
  subtitle?: string;
  /** Optional cover artwork URL passed straight into `<HolographicBookShowcase size="sm" />`. */
  coverUrl?: string | null;
  /** Format badge text (e.g. "动态漫画 MP4 · 1080p", "高清印刷 PDF", "互动漫画书 HTML5"). */
  formatLabel?: string;
  /** File size in bytes (formatted cleanly into KB/MB) or pass `fileSizeLabel` directly. */
  fileSizeBytes?: number | null;
  /** Optional pre-formatted file size label (e.g. "28.4 MB"). */
  fileSizeLabel?: string;
  /** Optional duration in seconds for MP4 / Animatic exports (formatted as `mm:ss`). */
  durationSec?: number | null;
  /** Optional page count shown on the 3D Tankobon and telemetry chips. */
  pageCount?: number;
  /** Optional active Living Panels count. */
  livingCount?: number;
  /** Primary accent hex color for crystalline aurora & 3D spine (default `'#6366f1'`). */
  accentColor?: string;
  /** Optional direct download URL (`<a download>` or invokes `onDownload`). */
  downloadUrl?: string | null;
  /** Optional filename hint for browser download attribute. */
  downloadFilename?: string;
  /** Optional custom download click handler. */
  onDownload?: () => void;
  /** Optional "Open in Explorer" / folder reveal handler. */
  onOpenInExplorer?: () => void;
  /** Optional preview URL or handler when clicking the 3D book or preview button. */
  previewUrl?: string | null;
  onPreview?: () => void;
  /** Dismiss handler. */
  onDismiss?: () => void;
  /** Layout variant: `'banner'` (inline luxury card inside modal) or `'modal'` (floating celebratory sheet). */
  variant?: 'banner' | 'modal';
  /** Automatically play `playSuccessAura()` when revealed (default true). */
  autoPlaySound?: boolean;
  /** Optional explicit theme override; auto-detects `data-theme` when omitted. */
  theme?: ThemeMode;
  className?: string;
}

function detectTheme(override?: ThemeMode): ThemeMode {
  if (override) return override;
  if (typeof document === 'undefined') return 'dark';
  return document.documentElement.getAttribute('data-theme') === 'light' ? 'light' : 'dark';
}

function formatBytes(bytes: number | null | undefined): string | null {
  if (typeof bytes !== 'number' || !Number.isFinite(bytes) || bytes <= 0) return null;
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatDuration(sec: number | null | undefined): string | null {
  if (typeof sec !== 'number' || !Number.isFinite(sec) || sec <= 0) return null;
  const total = Math.round(sec);
  const mins = Math.floor(total / 60);
  const rem = total % 60;
  return `${String(mins).padStart(2, '0')}:${String(rem).padStart(2, '0')}`;
}

/**
 * SpatialExportReveal — Year-2100 Collector's Edition Export Complete Celebration.
 *
 * Pairs an interactive `<HolographicBookShowcase size="sm" />` with crystalline aurora lighting,
 * tabular format/size/duration telemetry chips, `playSuccessAura()` harmonic chime, and crisp
 * Download / Open-in-Explorer / Dismiss actions. Supports both inline `banner` and floating `modal`.
 */
export const SpatialExportReveal: React.FC<SpatialExportRevealProps> = ({
  open = true,
  title,
  subtitle,
  coverUrl,
  formatLabel = '漫画成品已导出',
  fileSizeBytes,
  fileSizeLabel,
  durationSec,
  pageCount,
  livingCount = 0,
  accentColor = '#6366f1',
  downloadUrl,
  downloadFilename,
  onDownload,
  onOpenInExplorer,
  previewUrl,
  onPreview,
  onDismiss,
  variant = 'banner',
  autoPlaySound = true,
  theme,
  className = '',
}) => {
  const [resolvedTheme, setResolvedTheme] = useState<ThemeMode>(() => detectTheme(theme));
  const playedForOpenRef = useRef(false);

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

  // Play warm ascending fifth harmonic chime once when reveal opens
  useEffect(() => {
    if (open && autoPlaySound && !playedForOpenRef.current) {
      playedForOpenRef.current = true;
      playSuccessAura();
    } else if (!open) {
      playedForOpenRef.current = false;
    }
  }, [open, autoPlaySound]);

  // Escape dismisses when rendered as a modal overlay
  useEffect(() => {
    if (!open || variant !== 'modal' || !onDismiss || typeof window === 'undefined') return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        onDismiss();
      }
    };
    window.addEventListener('keydown', onKeyDown, true);
    return () => window.removeEventListener('keydown', onKeyDown, true);
  }, [open, variant, onDismiss]);

  if (!open) return null;

  const isLight = resolvedTheme === 'light';
  const resolvedSize = fileSizeLabel || formatBytes(fileSizeBytes);
  const resolvedDuration = formatDuration(durationSec);

  const handleBookOpen = () => {
    if (onPreview) {
      onPreview();
    } else if (previewUrl && typeof window !== 'undefined') {
      window.open(previewUrl, '_blank', 'noopener,noreferrer');
    } else if (onDownload) {
      onDownload();
    } else if (downloadUrl && typeof window !== 'undefined') {
      window.open(downloadUrl, '_blank', 'noopener,noreferrer');
    }
  };

  const card = (
    <div
      data-testid="spatial-export-reveal"
      className={`relative overflow-hidden rounded-2xl border backdrop-blur-2xl ${
        variant === 'modal' ? 'w-full max-w-xl p-5 spatial-modal-sheet' : 'w-full p-4'
      } ${className}`}
      style={{
        backgroundColor: isLight
          ? 'rgba(255, 255, 255, 0.92)'
          : 'rgba(13, 18, 32, 0.90)',
        borderColor: isLight
          ? 'rgba(15, 23, 42, 0.12)'
          : 'rgba(255, 255, 255, 0.16)',
        boxShadow: isLight
          ? '0 22px 54px rgba(15, 23, 42, 0.15), inset 0 1px 0 rgba(255, 255, 255, 0.98)'
          : '0 26px 68px rgba(0, 0, 0, 0.62), inset 0 1px 0 rgba(255, 255, 255, 0.16)',
      }}
    >
      {/* Subtle Crystalline Aurora Glow Backdrop (strictly pointer-events: none) */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0"
        style={{
          background: isLight
            ? `radial-gradient(64% 90% at 14% 50%, ${accentColor}26 0%, transparent 66%), radial-gradient(50% 70% at 92% 14%, rgba(16, 185, 129, 0.14) 0%, transparent 64%)`
            : `radial-gradient(64% 90% at 14% 50%, ${accentColor}38 0%, transparent 68%), radial-gradient(50% 70% at 92% 14%, rgba(52, 211, 153, 0.18) 0%, transparent 64%)`,
        }}
      />

      {/* Top Optical Specular Crest */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-x-10 top-0 h-[1.5px]"
        style={{
          background: `linear-gradient(90deg, transparent, ${accentColor}, rgba(255,255,255,0.85), ${accentColor}, transparent)`,
          opacity: isLight ? 0.65 : 0.85,
        }}
      />

      {/* Dismiss Button */}
      {onDismiss && (
        <button
          type="button"
          data-testid="spatial-export-reveal-dismiss"
          aria-label="关闭导出完成卡片"
          onClick={() => {
            playGlassTick(0.86);
            onDismiss();
          }}
          className="absolute top-3 right-3 z-20 w-7 h-7 rounded-lg flex items-center justify-center text-studio-muted hover:text-studio-text hover:bg-studio-hover/80 transition"
        >
          <X className="w-4 h-4" />
        </button>
      )}

      {/* Main Content Layout: 3D Collector Book (Left) + Telemetry & Actions (Right) */}
      <div className="relative z-10 flex flex-col sm:flex-row items-center gap-4">
        <div className="shrink-0 -my-3">
          <HolographicBookShowcase
            size="sm"
            coverUrl={coverUrl}
            title={title}
            subtitle={subtitle || formatLabel}
            pageCount={pageCount}
            livingCount={livingCount}
            accentColor={accentColor}
            badge="COLLECTOR"
            theme={resolvedTheme}
            onOpen={onPreview || previewUrl || onDownload || downloadUrl ? handleBookOpen : undefined}
          />
        </div>

        <div className="flex-1 min-w-0 space-y-3 text-center sm:text-left pr-2">
          {/* Status Header Pill */}
          <div className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full studio-badge-emerald text-[10.5px] font-semibold">
            <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
            <span>典藏成品导出完成</span>
          </div>

          {/* Title & Subtitle */}
          <div className="space-y-0.5">
            <h3 className="text-base font-bold text-studio-text leading-snug truncate">
              {title}
            </h3>
            {subtitle && (
              <p className="text-xs text-studio-secondary truncate">{subtitle}</p>
            )}
          </div>

          {/* Format / Size / Duration / Page Telemetry Chips */}
          <div className="flex flex-wrap items-center justify-center sm:justify-start gap-1.5">
            {formatLabel && (
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full studio-badge-indigo text-[10.5px] font-semibold">
                <FileBox className="w-3 h-3 shrink-0" />
                <span>{formatLabel}</span>
              </span>
            )}
            {resolvedSize && (
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full studio-badge-neutral text-[10.5px] font-mono tabular-nums">
                {resolvedSize}
              </span>
            )}
            {resolvedDuration && (
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full studio-badge-cyan text-[10.5px] font-mono tabular-nums">
                <Clock className="w-3 h-3 shrink-0" />
                <span>{resolvedDuration}</span>
              </span>
            )}
            {typeof pageCount === 'number' && pageCount > 0 && (
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full studio-badge-neutral text-[10.5px] font-mono tabular-nums">
                <Layers className="w-3 h-3 shrink-0" />
                <span>{pageCount}P</span>
              </span>
            )}
            {livingCount > 0 && (
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full studio-badge-amber text-[10.5px] font-semibold tabular-nums">
                <Sparkles className="w-3 h-3 shrink-0" />
                <span>{livingCount} 动态格</span>
              </span>
            )}
          </div>

          {/* Action Row: Download + Open in Explorer + Preview */}
          <div className="flex flex-wrap items-center justify-center sm:justify-start gap-2 pt-1">
            {downloadUrl && !onDownload ? (
              <a
                href={downloadUrl}
                download={downloadFilename || true}
                target="_blank"
                rel="noopener noreferrer"
                data-testid="spatial-export-reveal-download"
                onClick={() => playGlassTick(1.12)}
                className="h-8 px-3.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold inline-flex items-center gap-1.5 shadow-sm transition active:scale-[0.97]"
              >
                <Download className="w-3.5 h-3.5" />
                <span>下载成品</span>
              </a>
            ) : onDownload ? (
              <button
                type="button"
                data-testid="spatial-export-reveal-download"
                onClick={() => {
                  playGlassTick(1.12);
                  onDownload();
                }}
                className="h-8 px-3.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold inline-flex items-center gap-1.5 shadow-sm transition active:scale-[0.97]"
              >
                <Download className="w-3.5 h-3.5" />
                <span>下载成品</span>
              </button>
            ) : null}

            {onOpenInExplorer && (
              <button
                type="button"
                data-testid="spatial-export-reveal-explorer"
                onClick={() => {
                  playGlassTick(1.02);
                  onOpenInExplorer();
                }}
                className="h-8 px-3 rounded-xl bg-studio-surface hover:bg-studio-hover border border-studio-borderStrong text-xs font-medium text-studio-text inline-flex items-center gap-1.5 transition active:scale-[0.97]"
              >
                <FolderOpen className="w-3.5 h-3.5 studio-accent-text" />
                <span>打开所在文件夹</span>
              </button>
            )}

            {(onPreview || previewUrl) && (
              <button
                type="button"
                data-testid="spatial-export-reveal-preview"
                onClick={() => {
                  playGlassTick(1.06);
                  handleBookOpen();
                }}
                className="h-8 px-3 rounded-xl bg-studio-surface hover:bg-studio-hover border border-studio-border text-xs font-medium text-studio-secondary hover:text-studio-text inline-flex items-center gap-1.5 transition active:scale-[0.97]"
              >
                <ExternalLink className="w-3.5 h-3.5" />
                <span>立即预览</span>
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );

  if (variant === 'modal') {
    return (
      <div
        data-testid="spatial-export-reveal-backdrop"
        className="fixed inset-0 z-[75] spatial-modal-backdrop flex items-center justify-center p-4"
        onClick={() => onDismiss?.()}
      >
        <div onClick={(e) => e.stopPropagation()} className="w-full max-w-xl">
          {card}
        </div>
      </div>
    );
  }

  return card;
};
