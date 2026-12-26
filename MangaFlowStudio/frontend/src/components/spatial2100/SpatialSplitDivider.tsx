import React, { useCallback, useEffect, useRef, useState } from 'react';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import type { ThemeMode } from '../../types/studio';
import { playGlassTick } from './TactileSoundEngine';

export interface SpatialSplitDividerProps {
  /** Current split reveal percentage (0..100). */
  value: number;
  /** Called with updated percentage (0..100) during pointer drag or keyboard navigation. */
  onChange: (nextPct: number) => void;
  /** Optional ref to the enclosing comparison stage container (falls back to `parentElement`). */
  stageRef?: React.RefObject<HTMLElement | null>;
  /** Optional external dragging state flag to synchronize highlight halo. */
  dragging?: boolean;
  /** Arrow key step percentage (default 5; Shift+Arrow uses 1). */
  step?: number;
  /** Accessible slider label. */
  ariaLabel?: string;
  /** Show compact floating glass percentage readout while dragging/focused (default true). */
  showReadout?: boolean;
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
 * SpatialSplitDivider — Year-2100 Luminous Optical Laser Hairline & Frosted Dual-Chevron Handle.
 *
 * Drops directly inside `SourceCompareOverlay` (`原漫 ↔ 重绘`), featuring a specular photonic
 * laser divider, frosted glass orb grip with subtle optical halo, live percentage telemetry pill,
 * direct pointer drag capture, and full `0–100%` keyboard accessible ARIA slider support.
 */
export const SpatialSplitDivider: React.FC<SpatialSplitDividerProps> = ({
  value,
  onChange,
  stageRef,
  dragging: externalDragging = false,
  step = 5,
  ariaLabel = '原作与重绘分屏对比滑块',
  showReadout = true,
  theme,
  className = '',
}) => {
  const dividerRef = useRef<HTMLDivElement | null>(null);
  const localDraggingRef = useRef(false);

  const [localDragging, setLocalDragging] = useState(false);
  const [focused, setFocused] = useState(false);
  const [hovered, setHovered] = useState(false);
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

  const clampedPct = Math.max(0, Math.min(100, Number.isFinite(value) ? value : 50));
  const isActive = externalDragging || localDragging || focused;
  const isLight = resolvedTheme === 'light';

  const updateFromClientX = useCallback(
    (clientX: number) => {
      const container = stageRef?.current ?? dividerRef.current?.parentElement ?? null;
      if (!container) return;
      const rect = container.getBoundingClientRect();
      if (rect.width <= 0) return;
      const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
      onChange(Math.round(pct * 10) / 10);
    },
    [onChange, stageRef],
  );

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.stopPropagation();
    localDraggingRef.current = true;
    setLocalDragging(true);
    playGlassTick(1.08);
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // Ignore synthetic events
    }
    updateFromClientX(e.clientX);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!localDraggingRef.current) return;
    e.stopPropagation();
    updateFromClientX(e.clientX);
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!localDraggingRef.current) return;
    localDraggingRef.current = false;
    setLocalDragging(false);
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      // Ignore if not captured
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const delta = e.shiftKey ? 1 : step;
    if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') {
      e.preventDefault();
      e.stopPropagation();
      playGlassTick(0.95);
      onChange(Math.max(0, Math.round((clampedPct - delta) * 10) / 10));
    } else if (e.key === 'ArrowRight' || e.key === 'ArrowUp') {
      e.preventDefault();
      e.stopPropagation();
      playGlassTick(1.08);
      onChange(Math.min(100, Math.round((clampedPct + delta) * 10) / 10));
    } else if (e.key === 'Home') {
      e.preventDefault();
      e.stopPropagation();
      playGlassTick(0.88);
      onChange(0);
    } else if (e.key === 'End') {
      e.preventDefault();
      e.stopPropagation();
      playGlassTick(1.16);
      onChange(100);
    }
  };

  return (
    <div
      ref={dividerRef}
      role="slider"
      tabIndex={0}
      data-testid="spatial-split-divider"
      aria-label={ariaLabel}
      aria-orientation="horizontal"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(clampedPct)}
      aria-valuetext={`${Math.round(clampedPct)}%`}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
      onPointerEnter={() => setHovered(true)}
      onPointerLeave={() => setHovered(false)}
      onFocus={() => setFocused(true)}
      onBlur={() => setFocused(false)}
      onKeyDown={handleKeyDown}
      className={`group absolute inset-y-0 z-20 w-8 -translate-x-1/2 flex items-center justify-center cursor-ew-resize select-none outline-none ${className}`}
      style={{ left: `${clampedPct}%` }}
    >
      {/* Ambient Photonic Bloom Aura Along Laser Line */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-y-0 left-1/2 -translate-x-1/2 transition-opacity duration-200"
        style={{
          width: isActive ? 14 : hovered ? 10 : 8,
          opacity: isActive ? 0.95 : hovered ? 0.72 : 0.48,
          background:
            'linear-gradient(180deg, transparent 0%, rgba(129, 140, 248, 0.34) 18%, rgba(255, 255, 255, 0.45) 50%, rgba(56, 189, 248, 0.34) 82%, transparent 100%)',
          filter: 'blur(4px)',
        }}
      />

      {/* Precision Luminous Optical Laser Hairline */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-y-0 left-1/2 -translate-x-1/2 w-[2px]"
        style={{
          background:
            'linear-gradient(180deg, rgba(129, 140, 248, 0.22) 0%, #818cf8 16%, #ffffff 50%, #38bdf8 84%, rgba(56, 189, 248, 0.22) 100%)',
          boxShadow: isActive
            ? '0 0 18px rgba(129, 140, 248, 0.98), 0 0 6px rgba(255, 255, 255, 0.95)'
            : '0 0 12px rgba(129, 140, 248, 0.80), 0 0 4px rgba(255, 255, 255, 0.75)',
        }}
      />

      {/* Floating Glass Percentage Telemetry Chip (visible on drag/focus/hover) */}
      {showReadout && (isActive || hovered) && (
        <div
          aria-hidden="true"
          className="pointer-events-none absolute top-1/2 -translate-y-12 px-2 py-0.5 rounded-full text-[10px] font-mono font-bold tabular-nums backdrop-blur-xl border whitespace-nowrap transition-opacity duration-150"
          style={{
            backgroundColor: isLight
              ? 'rgba(15, 23, 42, 0.82)'
              : 'rgba(11, 15, 28, 0.88)',
            borderColor: 'rgba(255, 255, 255, 0.26)',
            color: '#f8fafc',
            boxShadow: '0 8px 20px rgba(0, 0, 0, 0.36)',
          }}
        >
          {Math.round(clampedPct)}%
        </div>
      )}

      {/* Frosted Glass Dual-Chevron Orb Handle */}
      <div
        aria-hidden="true"
        className="relative w-10 h-10 rounded-full flex items-center justify-center backdrop-blur-xl transition-transform duration-150"
        style={{
          transform: isActive ? 'scale(1.12)' : hovered ? 'scale(1.06)' : 'scale(1)',
          background: isLight
            ? 'radial-gradient(circle at 32% 28%, rgba(255, 255, 255, 0.92) 0%, rgba(224, 231, 255, 0.84) 55%, rgba(79, 70, 229, 0.78) 100%)'
            : 'radial-gradient(circle at 32% 28%, rgba(165, 180, 252, 0.44) 0%, rgba(30, 41, 76, 0.84) 52%, rgba(15, 23, 42, 0.92) 100%)',
          border: `1.5px solid ${
            isActive ? 'rgba(255, 255, 255, 0.95)' : 'rgba(255, 255, 255, 0.68)'
          }`,
          boxShadow: isActive
            ? '0 0 0 4px rgba(129, 140, 248, 0.32), 0 0 28px rgba(99, 102, 241, 0.85), inset 0 1px 0 rgba(255, 255, 255, 0.75)'
            : '0 8px 24px rgba(0, 0, 0, 0.45), 0 0 18px rgba(99, 102, 241, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.55)',
          color: isLight ? '#1e1b4b' : '#ffffff',
        }}
      >
        <ChevronLeft className="w-3.5 h-3.5 -mr-0.5 stroke-[2.4]" />
        <span
          className="w-[1.5px] h-3.5 rounded-full mx-[1px]"
          style={{
            backgroundColor: isLight
              ? 'rgba(30, 27, 75, 0.35)'
              : 'rgba(255, 255, 255, 0.45)',
          }}
        />
        <ChevronRight className="w-3.5 h-3.5 -ml-0.5 stroke-[2.4]" />
      </div>
    </div>
  );
};
