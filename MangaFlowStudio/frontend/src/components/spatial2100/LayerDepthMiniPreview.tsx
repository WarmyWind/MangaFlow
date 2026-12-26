import React, { useEffect, useState } from 'react';
import { Eye, Layers, RefreshCw, Sparkles, Sun, User } from 'lucide-react';
import type { ThemeMode } from '../../types/studio';
import { HoloGeneratingVeil } from './HoloGeneratingVeil';
import { playGlassTick } from './TactileSoundEngine';

export interface LayerDepthMiniPreviewProps {
  /** Hole-filled clean background layer URL (`bg_url`). */
  bgUrl?: string | null;
  /** Anti-aliased RGBA foreground character cutout URL (`fg_url`). */
  fgUrl?: string | null;
  /** Emissive luminance glow mask URL (`glow_mask_url`). */
  glowMaskUrl?: string | null;
  /** Optional fallback intact panel URL before split layers are generated. */
  panelUrl?: string | null;
  /** Matting method string returned by backend (e.g. `"birefnet_cpu_512"`, `"onnx_matting"`, `"fallback_soft_depth"`). */
  method?: string | null;
  /** Foreground coverage ratio `0..1` returned by `/panel-layers/{panel_id}`. */
  fgCoverage?: number | null;
  /** Loading state while CPU 2.5D layer split is executing. */
  loading?: boolean;
  /** Optional trigger to generate or re-split the 2.5D layers on demand. */
  onRegenerate?: () => void;
  /** Optional explicit theme override; auto-detects `data-theme` when omitted. */
  theme?: ThemeMode;
  className?: string;
}

type LayerKey = 'bg' | 'fg' | 'glow';

function detectTheme(override?: ThemeMode): ThemeMode {
  if (override) return override;
  if (typeof document === 'undefined') return 'dark';
  return document.documentElement.getAttribute('data-theme') === 'light' ? 'light' : 'dark';
}

function methodLabel(method: string | null | undefined): string {
  const m = (method || '').toLowerCase();
  if (m.includes('birefnet')) return 'BiRefNet 精抠';
  if (m.includes('onnx') || m.includes('rmbg') || m.includes('isnet')) return 'ONNX 精抠';
  if (m.includes('fallback')) return '快速分层';
  return '2.5D 分层';
}

/**
 * LayerDepthMiniPreview — Year-2100 3-Card Stacked Isometric 2.5D X-Ray Preview.
 *
 * Visualizes a Living Panel's real separated `BG` (hole-filled background), `FG` (transparent
 * RGBA character cutout over alpha grid), and `GLOW` (zero-face-leak emissive mask) in an
 * interactive isometric 3D stack so creators can immediately inspect the true 2.5D depth planes.
 */
export const LayerDepthMiniPreview: React.FC<LayerDepthMiniPreviewProps> = ({
  bgUrl,
  fgUrl,
  glowMaskUrl,
  panelUrl,
  method,
  fgCoverage,
  loading = false,
  onRegenerate,
  theme,
  className = '',
}) => {
  const [resolvedTheme, setResolvedTheme] = useState<ThemeMode>(() => detectTheme(theme));
  const [exploded, setExploded] = useState(true);
  const [focusedLayer, setFocusedLayer] = useState<LayerKey | null>(null);
  const [failed, setFailed] = useState<Record<LayerKey, boolean>>({
    bg: false,
    fg: false,
    glow: false,
  });

  useEffect(() => {
    setFailed({ bg: false, fg: false, glow: false });
  }, [bgUrl, fgUrl, glowMaskUrl]);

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

  const isLight = resolvedTheme === 'light';
  const hasRealLayers = Boolean(bgUrl || fgUrl || glowMaskUrl);

  const cards: {
    key: LayerKey;
    short: string;
    label: string;
    url: string | null | undefined;
    accent: string;
    icon: React.ReactNode;
    zOffset: number;
    xOffset: number;
    yOffset: number;
  }[] = [
    {
      key: 'bg',
      short: 'BG',
      label: '背景补全',
      url: (!failed.bg && bgUrl) || panelUrl,
      accent: '#6366f1',
      icon: <Layers className="w-2.5 h-2.5 shrink-0" />,
      zOffset: -20,
      xOffset: -44,
      yOffset: 6,
    },
    {
      key: 'fg',
      short: 'FG',
      label: '前景人物',
      url: !failed.fg ? fgUrl : null,
      accent: '#f59e0b',
      icon: <User className="w-2.5 h-2.5 shrink-0" />,
      zOffset: 6,
      xOffset: 0,
      yOffset: 0,
    },
    {
      key: 'glow',
      short: 'GLOW',
      label: '能量掩码',
      url: !failed.glow ? glowMaskUrl : null,
      accent: '#22d3ee',
      icon: <Sun className="w-2.5 h-2.5 shrink-0" />,
      zOffset: 30,
      xOffset: 44,
      yOffset: -6,
    },
  ];

  const handleToggleLayer = (key: LayerKey) => {
    playGlassTick(key === 'bg' ? 0.94 : key === 'fg' ? 1.06 : 1.16);
    setFocusedLayer((cur) => (cur === key ? null : key));
  };

  return (
    <div
      data-testid="layer-depth-mini-preview"
      data-has-layers={hasRealLayers ? '1' : '0'}
      data-exploded={exploded ? '1' : '0'}
      className={`relative rounded-xl border overflow-hidden select-none p-2.5 space-y-2 ${className}`}
      style={{
        backgroundColor: isLight ? 'rgba(248, 250, 255, 0.88)' : 'rgba(12, 16, 28, 0.78)',
        borderColor: isLight ? 'rgba(15, 23, 42, 0.10)' : 'rgba(255, 255, 255, 0.10)',
        boxShadow: isLight
          ? 'inset 0 1px 0 rgba(255, 255, 255, 0.95)'
          : 'inset 0 1px 0 rgba(255, 255, 255, 0.08)',
      }}
    >
      {/* Header Row */}
      <div className="flex items-center justify-between gap-1.5">
        <div className="flex items-center gap-1.5 min-w-0">
          <Sparkles className="w-3 h-3 studio-accent-text shrink-0" />
          <span className="text-[10.5px] font-bold text-studio-text truncate">
            2.5D 分层透视
          </span>
          {hasRealLayers && (
            <span className="px-1.5 py-[1px] rounded-full studio-badge-indigo text-[9px] font-semibold shrink-0">
              {methodLabel(method)}
            </span>
          )}
          {typeof fgCoverage === 'number' && Number.isFinite(fgCoverage) && fgCoverage > 0 && (
            <span className="text-[9px] font-mono text-studio-muted tabular-nums shrink-0">
              前景 {Math.round(fgCoverage * 100)}%
            </span>
          )}
        </div>

        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            data-testid="layer-depth-explode-toggle"
            onClick={() => {
              playGlassTick(exploded ? 0.92 : 1.08);
              setExploded((v) => !v);
            }}
            title={exploded ? '合拢预览叠加效果' : '展开查看三层 2.5D 深度分解'}
            className="h-5 px-1.5 rounded-md border border-studio-border bg-studio-surface hover:bg-studio-hover text-[9.5px] font-medium text-studio-secondary hover:text-studio-text inline-flex items-center gap-1 transition"
          >
            <Eye className="w-2.5 h-2.5" />
            <span>{exploded ? '合拢' : '展开'}</span>
          </button>

          {onRegenerate && (
            <button
              type="button"
              data-testid="layer-depth-regenerate-btn"
              disabled={loading}
              onClick={() => {
                playGlassTick(1.1);
                onRegenerate();
              }}
              title="重新生成 0 显存 CPU 2.5D 分层"
              className="h-5 w-5 rounded-md border border-studio-border bg-studio-surface hover:bg-studio-hover text-studio-secondary hover:text-studio-text inline-flex items-center justify-center disabled:opacity-45 transition"
            >
              <RefreshCw className={`w-2.5 h-2.5 ${loading ? 'animate-spin' : ''}`} />
            </button>
          )}
        </div>
      </div>

      {/* Isometric 3-Plane 2.5D X-Ray Stage */}
      <div
        className="relative h-[108px] w-full flex items-center justify-center overflow-hidden rounded-lg"
        style={{
          perspective: '760px',
          background: isLight
            ? 'radial-gradient(circle at 50% 50%, rgba(99,102,241,0.09), rgba(226,232,240,0.45) 75%)'
            : 'radial-gradient(circle at 50% 50%, rgba(99,102,241,0.16), rgba(7,10,19,0.72) 78%)',
        }}
      >
        <div
          className="relative w-[84px] h-[84px]"
          style={{
            transformStyle: 'preserve-3d',
            transform: exploded
              ? 'rotateY(-20deg) rotateX(10deg)'
              : 'rotateY(-6deg) rotateX(4deg)',
            transition: 'transform 360ms cubic-bezier(0.22, 1, 0.36, 1)',
          }}
        >
          {cards.map((card) => {
            const isFocused = focusedLayer === card.key;
            const isDimmed = focusedLayer !== null && !isFocused;
            const tx = exploded ? card.xOffset : 0;
            const ty = exploded ? card.yOffset : 0;
            const tz = exploded ? card.zOffset : card.key === 'bg' ? 0 : card.key === 'fg' ? 2 : 4;

            return (
              <div
                key={card.key}
                data-testid={`layer-depth-card-${card.key}`}
                onClick={() => handleToggleLayer(card.key)}
                title={`${card.label} (${card.short})`}
                className="absolute inset-0 rounded-lg border overflow-hidden cursor-pointer"
                style={{
                  transform: `translate3d(${tx}px, ${ty}px, ${tz}px) scale(${
                    isFocused ? 1.09 : 1
                  })`,
                  opacity: isDimmed ? 0.22 : card.key === 'glow' && !exploded ? 0.72 : 1,
                  transition:
                    'transform 340ms cubic-bezier(0.22, 1, 0.36, 1), opacity 220ms ease, border-color 200ms ease',
                  borderColor: isFocused ? card.accent : `${card.accent}88`,
                  boxShadow: isFocused
                    ? `0 0 18px ${card.accent}66, 0 10px 22px rgba(0,0,0,0.42)`
                    : '0 8px 18px rgba(0, 0, 0, 0.34)',
                  backgroundColor:
                    card.key === 'glow'
                      ? '#05070e'
                      : card.key === 'fg'
                        ? isLight
                          ? '#f1f5f9'
                          : '#111827'
                        : '#0f172a',
                  backgroundImage:
                    card.key === 'fg'
                      ? 'linear-gradient(45deg, rgba(148,163,184,0.22) 25%, transparent 25%), linear-gradient(-45deg, rgba(148,163,184,0.22) 25%, transparent 25%), linear-gradient(45deg, transparent 75%, rgba(148,163,184,0.22) 75%), linear-gradient(-45deg, transparent 75%, rgba(148,163,184,0.22) 75%)'
                      : undefined,
                  backgroundSize: card.key === 'fg' ? '10px 10px' : undefined,
                  backgroundPosition:
                    card.key === 'fg' ? '0 0, 0 5px, 5px -5px, -5px 0px' : undefined,
                }}
              >
                {card.url ? (
                  <img
                    src={card.url}
                    alt={card.label}
                    draggable={false}
                    onError={() =>
                      setFailed((prev) => ({
                        ...prev,
                        [card.key]: true,
                      }))
                    }
                    className="w-full h-full object-cover block"
                    style={{
                      mixBlendMode: card.key === 'glow' && !exploded ? 'screen' : 'normal',
                    }}
                  />
                ) : (
                  <div className="w-full h-full flex flex-col items-center justify-center gap-0.5 text-[9px] font-mono text-slate-400">
                    {card.icon}
                    <span>{card.short}</span>
                  </div>
                )}

                {/* Crisp Layer Corner Tag */}
                <span
                  className="pointer-events-none absolute top-1 left-1 px-1 py-[0.5px] rounded text-[7.5px] font-mono font-bold tracking-wider"
                  style={{
                    backgroundColor: 'rgba(8, 11, 20, 0.82)',
                    color: '#f8fafc',
                    border: `1px solid ${card.accent}88`,
                  }}
                >
                  {card.short}
                </span>
              </div>
            );
          })}
        </div>

        {/* Photonic Loading Veil while Splitting */}
        <HoloGeneratingVeil
          visible={loading}
          compact
          blocking
          stageLabel="0显存分层中…"
        />
      </div>

      {/* Bottom 3-Layer Interactive Selector Pills */}
      <div className="grid grid-cols-3 gap-1">
        {cards.map((card) => {
          const selected = focusedLayer === card.key;
          return (
            <button
              key={card.key}
              type="button"
              data-testid={`layer-depth-pill-${card.key}`}
              onClick={() => handleToggleLayer(card.key)}
              className="h-6 px-1.5 rounded-lg border text-[9.5px] font-semibold inline-flex items-center justify-center gap-1 transition active:scale-[0.97]"
              style={{
                backgroundColor: selected
                  ? `${card.accent}24`
                  : isLight
                    ? 'rgba(255, 255, 255, 0.85)'
                    : 'rgba(23, 29, 45, 0.72)',
                borderColor: selected ? card.accent : 'var(--border)',
                color: selected
                  ? isLight
                    ? '#0f172a'
                    : '#f8fafc'
                  : 'var(--text-secondary)',
              }}
            >
              <span style={{ color: card.accent }}>{card.icon}</span>
              <span className="truncate">{card.label}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
};
