import React, { useEffect, useState } from 'react';
import type { ThemeMode } from '../../types/studio';

export interface HoloGeneratingVeilProps {
  /** Controls visibility (default true). */
  visible?: boolean;
  /** Primary live stage telemetry caption (default `'正在精密绘制中…'`). */
  stageLabel?: string;
  /** Optional secondary detail line (e.g. `'第 2 页 · 分格 3/4'`). */
  subLabel?: string;
  /** Optional determinate progress percentage (0..100); omit for continuous optical sweep. */
  progressPct?: number | null;
  /** Primary photonic accent hex (default `'#6366f1'`). */
  accentColor?: string;
  /** Compact density for smaller preview tiles or cards (default false). */
  compact?: boolean;
  /** Whether the veil captures pointer events (`true` for full loading state, `false` -> `pointer-events: none`). */
  blocking?: boolean;
  /** Optional explicit theme override; auto-detects `data-theme` when omitted. */
  theme?: ThemeMode;
  className?: string;
}

const HOLO_VEIL_STYLE_ID = 'spatial2100-holo-veil-keyframes';

function ensureHoloVeilKeyframes(): void {
  if (typeof document === 'undefined') return;
  if (document.getElementById(HOLO_VEIL_STYLE_ID)) return;
  const style = document.createElement('style');
  style.id = HOLO_VEIL_STYLE_ID;
  style.textContent = `
    @keyframes s2100HoloBeamSweep {
      0% { transform: translate3d(0, -115%, 0); opacity: 0; }
      14% { opacity: 1; }
      86% { opacity: 1; }
      100% { transform: translate3d(0, 215%, 0); opacity: 0; }
    }
    @keyframes s2100ReticleSpin {
      0% { transform: rotate(0deg); }
      100% { transform: rotate(360deg); }
    }
    @keyframes s2100ReticleSpinReverse {
      0% { transform: rotate(360deg); }
      100% { transform: rotate(0deg); }
    }
    @keyframes s2100CorePulse {
      0%, 100% { transform: scale(0.88); opacity: 0.72; }
      50% { transform: scale(1.16); opacity: 1; }
    }
    .s2100-holo-beam {
      animation: s2100HoloBeamSweep 2.6s cubic-bezier(0.4, 0, 0.2, 1) infinite;
    }
    .s2100-reticle-spin {
      animation: s2100ReticleSpin 14s linear infinite;
    }
    .s2100-reticle-spin-rev {
      animation: s2100ReticleSpinReverse 9s linear infinite;
    }
    .s2100-core-pulse {
      animation: s2100CorePulse 2.1s ease-in-out infinite;
    }
    @media (prefers-reduced-motion: reduce) {
      .s2100-holo-beam,
      .s2100-reticle-spin,
      .s2100-reticle-spin-rev,
      .s2100-core-pulse {
        animation: none !important;
      }
    }
  `;
  document.head.appendChild(style);
}

function detectTheme(override?: ThemeMode): ThemeMode {
  if (override) return override;
  if (typeof document === 'undefined') return 'dark';
  return document.documentElement.getAttribute('data-theme') === 'light' ? 'light' : 'dark';
}

/**
 * HoloGeneratingVeil — Year-2100 Translucent Photonic Scan-Beam & Optical Calibration Reticle.
 *
 * Replaces plain gray spinners & skeletons on Canvas generation, Reader Animatic loading, and
 * Pipeline stages with a refined VisionOS frosted photonic veil, sweeping laser scan curtain,
 * precision dual-ring calibration reticle, and live stage telemetry pill. Fully `prefers-reduced-motion` compliant.
 */
export const HoloGeneratingVeil: React.FC<HoloGeneratingVeilProps> = ({
  visible = true,
  stageLabel = '正在精密生成中…',
  subLabel,
  progressPct = null,
  accentColor = '#6366f1',
  compact = false,
  blocking = false,
  theme,
  className = '',
}) => {
  const [resolvedTheme, setResolvedTheme] = useState<ThemeMode>(() => detectTheme(theme));

  useEffect(() => {
    ensureHoloVeilKeyframes();
  }, []);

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

  if (!visible) return null;

  const isLight = resolvedTheme === 'light';
  const hasProgress = typeof progressPct === 'number' && Number.isFinite(progressPct);
  const clampedPct = hasProgress ? Math.max(0, Math.min(100, Math.round(progressPct))) : null;

  const reticleSize = compact ? 50 : 68;
  const ringR = 23;
  const ringCirc = 2 * Math.PI * ringR;
  const dashOffset = clampedPct !== null ? ringCirc * (1 - clampedPct / 100) : ringCirc * 0.68;

  return (
    <div
      data-testid="holo-generating-veil"
      role="status"
      aria-live="polite"
      aria-label={stageLabel}
      className={`absolute inset-0 z-20 overflow-hidden rounded-[inherit] flex flex-col items-center justify-center select-none ${
        blocking ? 'pointer-events-auto' : 'pointer-events-none'
      } ${className}`}
      style={{
        backgroundColor: isLight
          ? 'rgba(241, 245, 253, 0.66)'
          : 'rgba(7, 10, 19, 0.60)',
        backdropFilter: 'blur(8px) saturate(145%)',
        WebkitBackdropFilter: 'blur(8px) saturate(145%)',
      }}
    >
      {/* Subtle Optical Micro-Grid Texture */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0"
        style={{
          backgroundImage: isLight
            ? 'radial-gradient(rgba(15, 23, 42, 0.08) 1px, transparent 1px)'
            : 'radial-gradient(rgba(165, 180, 252, 0.10) 1px, transparent 1px)',
          backgroundSize: compact ? '14px 14px' : '20px 20px',
          opacity: 0.75,
        }}
      />

      {/* Sweeping Photonic Scan-Beam Curtain */}
      <div
        aria-hidden="true"
        className="s2100-holo-beam pointer-events-none absolute inset-x-0 top-0 h-[42%]"
        style={{
          background: isLight
            ? `linear-gradient(180deg, transparent 0%, ${accentColor}12 42%, ${accentColor}38 50%, rgba(14,165,233,0.16) 56%, transparent 100%)`
            : `linear-gradient(180deg, transparent 0%, ${accentColor}16 42%, rgba(255,255,255,0.42) 49.5%, ${accentColor}66 51.5%, rgba(56,189,248,0.18) 58%, transparent 100%)`,
        }}
      >
        {/* Crisp Laser Scan Edge Hairline */}
        <div
          className="absolute inset-x-0 top-1/2 h-[1.5px]"
          style={{
            background: `linear-gradient(90deg, transparent 4%, ${accentColor} 28%, rgba(255,255,255,0.92) 50%, #38bdf8 72%, transparent 96%)`,
            boxShadow: `0 0 14px ${accentColor}`,
          }}
        />
      </div>

      {/* Minimal Four-Corner Optical Calibration Registration Brackets */}
      {!compact && (
        <div aria-hidden="true" className="pointer-events-none absolute inset-4">
          <span
            className="absolute top-0 left-0 w-3.5 h-3.5 border-t-[1.5px] border-l-[1.5px] rounded-tl-sm"
            style={{ borderColor: isLight ? `${accentColor}77` : 'rgba(165, 180, 252, 0.45)' }}
          />
          <span
            className="absolute top-0 right-0 w-3.5 h-3.5 border-t-[1.5px] border-r-[1.5px] rounded-tr-sm"
            style={{ borderColor: isLight ? `${accentColor}77` : 'rgba(165, 180, 252, 0.45)' }}
          />
          <span
            className="absolute bottom-0 left-0 w-3.5 h-3.5 border-b-[1.5px] border-l-[1.5px] rounded-bl-sm"
            style={{ borderColor: isLight ? `${accentColor}77` : 'rgba(165, 180, 252, 0.45)' }}
          />
          <span
            className="absolute bottom-0 right-0 w-3.5 h-3.5 border-b-[1.5px] border-r-[1.5px] rounded-br-sm"
            style={{ borderColor: isLight ? `${accentColor}77` : 'rgba(165, 180, 252, 0.45)' }}
          />
        </div>
      )}

      {/* Center Precision Optical Calibration Reticle + Live Stage Telemetry Pill */}
      <div className={`relative z-10 flex flex-col items-center ${compact ? 'gap-2 px-3' : 'gap-3.5 px-5'}`}>
        {/* Dual-Ring Optical Reticle */}
        <div
          aria-hidden="true"
          className="relative flex items-center justify-center"
          style={{ width: reticleSize, height: reticleSize }}
        >
          {/* Ambient radial glow */}
          <div
            className="absolute inset-0 rounded-full blur-xl"
            style={{
              background: `radial-gradient(circle, ${accentColor}55 0%, transparent 72%)`,
              opacity: isLight ? 0.45 : 0.72,
            }}
          />

          <svg
            viewBox="0 0 64 64"
            className="w-full h-full overflow-visible"
            fill="none"
          >
            {/* Outer slowly rotating optical degree ring */}
            <g className="s2100-reticle-spin" style={{ transformOrigin: '32px 32px' }}>
              <circle
                cx="32"
                cy="32"
                r="29"
                stroke={isLight ? 'rgba(79, 70, 229, 0.30)' : 'rgba(165, 180, 252, 0.32)'}
                strokeWidth="1"
                strokeDasharray="3 5"
              />
              <line
                x1="32"
                y1="1"
                x2="32"
                y2="5.5"
                stroke={accentColor}
                strokeWidth="1.5"
                strokeLinecap="round"
              />
              <line
                x1="32"
                y1="58.5"
                x2="32"
                y2="63"
                stroke="#38bdf8"
                strokeWidth="1.5"
                strokeLinecap="round"
              />
            </g>

            {/* Static base track */}
            <circle
              cx="32"
              cy="32"
              r={ringR}
              stroke={isLight ? 'rgba(15, 23, 42, 0.10)' : 'rgba(255, 255, 255, 0.12)'}
              strokeWidth="2"
            />

            {/* Progress or orbital luminous arc */}
            <g
              className={clampedPct === null ? 's2100-reticle-spin-rev' : undefined}
              style={{ transformOrigin: '32px 32px' }}
            >
              <circle
                cx="32"
                cy="32"
                r={ringR}
                stroke={accentColor}
                strokeWidth="2.2"
                strokeLinecap="round"
                strokeDasharray={ringCirc}
                strokeDashoffset={dashOffset}
                transform="rotate(-90 32 32)"
                style={{
                  transition: 'stroke-dashoffset 280ms cubic-bezier(0.22, 1, 0.36, 1)',
                  filter: `drop-shadow(0 0 6px ${accentColor})`,
                }}
              />
            </g>

            {/* Inner minimal crosshair hairline */}
            <line
              x1="24"
              y1="32"
              x2="27.5"
              y2="32"
              stroke={isLight ? 'rgba(15,23,42,0.28)' : 'rgba(255,255,255,0.34)'}
              strokeWidth="1"
            />
            <line
              x1="36.5"
              y1="32"
              x2="40"
              y2="32"
              stroke={isLight ? 'rgba(15,23,42,0.28)' : 'rgba(255,255,255,0.34)'}
              strokeWidth="1"
            />
          </svg>

          {/* Radiant Core Pearl / Percentage Readout */}
          {clampedPct !== null ? (
            <span
              className={`absolute font-mono font-bold tabular-nums ${
                compact ? 'text-[10px]' : 'text-[11px]'
              }`}
              style={{ color: isLight ? '#1e1b4b' : '#f8fafc' }}
            >
              {clampedPct}%
            </span>
          ) : (
            <span
              className="s2100-core-pulse absolute w-2.5 h-2.5 rounded-full"
              style={{
                backgroundColor: isLight ? accentColor : '#ffffff',
                boxShadow: `0 0 12px ${accentColor}, 0 0 4px rgba(255,255,255,0.9)`,
              }}
            />
          )}
        </div>

        {/* Frosted Live Stage Telemetry Pill */}
        <div
          data-testid="holo-generating-telemetry-pill"
          className={`relative overflow-hidden rounded-full border backdrop-blur-2xl flex items-center gap-2 max-w-[280px] ${
            compact ? 'px-3 py-1' : 'px-4 py-1.5'
          }`}
          style={{
            backgroundColor: isLight
              ? 'rgba(255, 255, 255, 0.92)'
              : 'rgba(12, 16, 29, 0.88)',
            borderColor: isLight
              ? 'rgba(15, 23, 42, 0.12)'
              : 'rgba(255, 255, 255, 0.16)',
            boxShadow: isLight
              ? '0 10px 28px rgba(15, 23, 42, 0.12), inset 0 1px 0 rgba(255, 255, 255, 0.98)'
              : '0 14px 36px rgba(0, 0, 0, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.14)',
          }}
        >
          <span
            aria-hidden="true"
            className="w-2 h-2 rounded-full shrink-0"
            style={{
              backgroundColor: accentColor,
              boxShadow: `0 0 10px ${accentColor}`,
            }}
          />
          <div className="min-w-0 text-left leading-tight">
            <div
              className={`font-semibold truncate ${
                compact ? 'text-[11px]' : 'text-xs'
              } text-studio-text`}
            >
              {stageLabel}
            </div>
            {subLabel && (
              <div className="text-[10px] text-studio-muted truncate mt-0.5 tabular-nums">
                {subLabel}
              </div>
            )}
          </div>
          {clampedPct !== null && (
            <span className="text-[10.5px] font-mono font-bold tabular-nums studio-accent-text shrink-0 pl-1 border-l border-studio-border">
              {clampedPct}%
            </span>
          )}

          {/* Bottom Luminous Progress Hairline */}
          {clampedPct !== null && (
            <div
              aria-hidden="true"
              className="pointer-events-none absolute bottom-0 left-3 right-3 h-[2px] rounded-full overflow-hidden"
              style={{
                backgroundColor: isLight
                  ? 'rgba(15, 23, 42, 0.08)'
                  : 'rgba(255, 255, 255, 0.08)',
              }}
            >
              <div
                className="h-full rounded-full transition-[width] duration-300"
                style={{
                  width: `${clampedPct}%`,
                  background: `linear-gradient(90deg, ${accentColor}, #38bdf8)`,
                }}
              />
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
