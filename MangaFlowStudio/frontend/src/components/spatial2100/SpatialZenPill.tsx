import React, { useEffect, useState } from 'react';
import { Minimize2 } from 'lucide-react';
import type { ThemeMode } from '../../types/studio';
import { playGlassTick } from './TactileSoundEngine';

export interface SpatialZenPillProps {
  /** Only renders when Cinema Zen Focus Mode (`Tab`) is active. */
  active: boolean;
  /** Exits Cinema Zen Focus Mode cleanly. */
  onExit: () => void;
  /** Optional compact page telemetry tag (e.g. `"P1/24"`). */
  pageLabel?: string;
  /** Corner anchor inside the studio stage (default `'top-right'`). */
  position?: 'top-right' | 'top-left' | 'bottom-right' | 'bottom-left';
  /** Delay in ms before gently dimming to idle translucency (default `2200`). */
  idleFadeDelayMs?: number;
  /** Optional explicit theme override; auto-detects `data-theme` when omitted. */
  theme?: ThemeMode;
  className?: string;
}

function detectTheme(override?: ThemeMode): ThemeMode {
  if (override) return override;
  if (typeof document === 'undefined') return 'dark';
  return document.documentElement.getAttribute('data-theme') === 'light' ? 'light' : 'dark';
}

/**
 * SpatialZenPill — Ultra-minimal VisionOS floating corner badge for Cinema Zen Focus Mode (`Tab`).
 *
 * Shown only when `active={true}`. Appears crisp briefly so the user sees the exit cue
 * (`禅意专注模式 · 按 Tab 退出`), then gently settles to `opacity-35` and lifts smoothly to
 * `opacity-100` on hover or keyboard focus.
 */
export const SpatialZenPill: React.FC<SpatialZenPillProps> = ({
  active,
  onExit,
  pageLabel,
  position = 'top-right',
  idleFadeDelayMs = 2200,
  theme,
  className = '',
}) => {
  const [resolvedTheme, setResolvedTheme] = useState<ThemeMode>(() => detectTheme(theme));
  const [dimmed, setDimmed] = useState(false);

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

  // Brief crisp entrance followed by gentle idle dimming so artwork remains undisturbed
  useEffect(() => {
    if (!active || typeof window === 'undefined') {
      setDimmed(false);
      return;
    }
    setDimmed(false);
    const tid = window.setTimeout(() => setDimmed(true), Math.max(400, idleFadeDelayMs));
    return () => window.clearTimeout(tid);
  }, [active, idleFadeDelayMs]);

  if (!active) return null;

  const isLight = resolvedTheme === 'light';

  const positionClass =
    position === 'top-left'
      ? 'top-3 left-3'
      : position === 'bottom-left'
        ? 'bottom-3 left-3'
        : position === 'bottom-right'
          ? 'bottom-3 right-3'
          : 'top-3 right-3';

  return (
    <button
      type="button"
      data-testid="spatial-zen-pill"
      data-dimmed={dimmed ? '1' : '0'}
      aria-label="禅意专注模式，点击或按 Tab 退出"
      title="点击或按 Tab 退出禅意专注模式"
      onClick={() => {
        playGlassTick(0.92);
        onExit();
      }}
      className={`fixed ${positionClass} z-50 h-8 px-3 rounded-full border backdrop-blur-xl inline-flex items-center gap-2 select-none transition-all duration-300 hover:opacity-100 focus-visible:opacity-100 active:scale-[0.97] outline-none focus-visible:ring-2 focus-visible:ring-indigo-400/80 ${
        dimmed ? 'opacity-35' : 'opacity-100'
      } ${className}`}
      style={{
        backgroundColor: isLight
          ? 'rgba(255, 255, 255, 0.86)'
          : 'rgba(13, 18, 32, 0.84)',
        borderColor: isLight
          ? 'rgba(15, 23, 42, 0.14)'
          : 'rgba(255, 255, 255, 0.16)',
        boxShadow: isLight
          ? '0 10px 28px rgba(15, 23, 42, 0.12), inset 0 1px 0 rgba(255, 255, 255, 0.96)'
          : '0 12px 32px rgba(0, 0, 0, 0.48), inset 0 1px 0 rgba(255, 255, 255, 0.15)',
      }}
    >
      <span
        aria-hidden="true"
        className="w-1.5 h-1.5 rounded-full bg-indigo-400 shadow-[0_0_8px_rgba(129,140,248,0.9)] shrink-0"
      />
      <span className="text-[11px] font-semibold text-studio-text whitespace-nowrap">
        禅意专注模式
      </span>
      {pageLabel && (
        <span className="text-[10px] font-mono tabular-nums text-studio-muted border-l border-studio-border pl-1.5">
          {pageLabel}
        </span>
      )}
      <span className="inline-flex items-center gap-1 text-[10.5px] text-studio-secondary border-l border-studio-border pl-2">
        <span>按</span>
        <kbd className="spatial-kbd">Tab</kbd>
        <span>退出</span>
      </span>
      <Minimize2 className="w-3 h-3 text-studio-muted shrink-0" />
    </button>
  );
};
