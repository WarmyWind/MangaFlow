import React, { useCallback, useMemo, useRef, useState } from 'react';
import { Sparkles } from 'lucide-react';
import { playGlassTick } from './TactileSoundEngine';

export interface CinemaScrubberPageMeta {
  page: number;
  previewUrl?: string | null;
  label?: string;
  livingCount?: number;
}

export interface CinemaTimelineScrubberProps {
  /** Minimum value (default 1 for pages, 0 for animatic beat indices). */
  min?: number;
  /** Maximum value (e.g. `totalPages` or `beats.length - 1`). */
  max: number;
  /** Current active value (page number or beat index). */
  value: number;
  /** Invoked when user clicks, drags, or presses arrow keys. */
  onChange: (nextValue: number) => void;
  /** Optional per-page preview thumbnails & metadata for anchored hover preview card. */
  pages?: CinemaScrubberPageMeta[];
  /** Optional page numbers (or indices) that contain active Living Panels (amber shimmer notches!). */
  livingPages?: number[] | Set<number>;
  /** Visual accent mode: `'cinema'` (indigo-violet-cyan) or `'animatic'` (rose-indigo). */
  variant?: 'cinema' | 'animatic';
  /** Leading endpoint label (e.g. "P1" or "#1"). */
  startLabel?: string;
  /** Trailing endpoint label (e.g. "P24" or "#16"). */
  endLabel?: string;
  /** Preserves Playwright `data-testid` on the interactive slider element (default `'reader-page-slider'`). */
  sliderTestId?: string;
  /** Preserves Playwright `data-testid` on the hover preview card (default `'reader-scrubber-preview'`). */
  previewTestId?: string;
  /** Optional ARIA label. */
  ariaLabel?: string;
  className?: string;
}

/**
 * CinemaTimelineScrubber — Year-2100 Luminous Optical Timeline Rail for Immersive Reader.
 *
 * Replaces raw HTML `<input type="range">` with a gradient luminous progress rail, per-page
 * micro-notches (amber shimmer notches for Living Panel pages), frosted glass orb thumb,
 * anchored spring hover thumbnail preview (`reader-scrubber-preview`), and full keyboard
 * `←`/`→` + ARIA slider accessibility (`reader-page-slider`).
 */
export const CinemaTimelineScrubber: React.FC<CinemaTimelineScrubberProps> = ({
  min = 1,
  max,
  value,
  onChange,
  pages,
  livingPages,
  variant = 'cinema',
  startLabel,
  endLabel,
  sliderTestId = 'reader-page-slider',
  previewTestId = 'reader-scrubber-preview',
  ariaLabel = '阅读进度时间轴',
  className = '',
}) => {
  const railRef = useRef<HTMLDivElement | null>(null);
  const draggingRef = useRef(false);
  const lastCommittedRef = useRef<number>(value);

  const [dragging, setDragging] = useState(false);
  const [hoverState, setHoverState] = useState<{ val: number; pct: number } | null>(null);

  const safeMax = Math.max(min, max);
  const span = Math.max(1, safeMax - min);
  const clampedValue = Math.max(min, Math.min(safeMax, value));
  const progressPct = safeMax === min ? 100 : ((clampedValue - min) / span) * 100;

  const livingSet = useMemo(() => {
    const s = new Set<number>();
    if (livingPages) {
      for (const n of livingPages) s.add(n);
    }
    if (pages) {
      for (const p of pages) {
        if ((p.livingCount ?? 0) > 0) s.add(p.page);
      }
    }
    return s;
  }, [livingPages, pages]);

  const pageMetaByNum = useMemo(() => {
    const map = new Map<number, CinemaScrubberPageMeta>();
    if (pages) {
      for (const p of pages) map.set(p.page, p);
    }
    return map;
  }, [pages]);

  const notches = useMemo(() => {
    const totalCount = safeMax - min + 1;
    if (totalCount <= 1) return [] as { val: number; pct: number; isLiving: boolean }[];
    // Show every page notch cleanly up to 36 items; subsample evenly beyond that while ALWAYS keeping Living pages
    const stride = totalCount > 36 ? Math.ceil(totalCount / 28) : 1;
    const list: { val: number; pct: number; isLiving: boolean }[] = [];
    for (let v = min; v <= safeMax; v += 1) {
      const isLiving = livingSet.has(v);
      if (v === min || v === safeMax || isLiving || (v - min) % stride === 0) {
        list.push({
          val: v,
          pct: ((v - min) / span) * 100,
          isLiving,
        });
      }
    }
    return list;
  }, [min, safeMax, span, livingSet]);

  const clientXToValue = useCallback(
    (clientX: number): { val: number; pct: number } | null => {
      const el = railRef.current;
      if (!el) return null;
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0) return null;
      const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
      const val =
        safeMax === min
          ? min
          : Math.max(min, Math.min(safeMax, Math.round(min + ratio * (safeMax - min))));
      return { val, pct: ratio * 100 };
    },
    [min, safeMax],
  );

  const commitValue = useCallback(
    (nextVal: number) => {
      const clamped = Math.max(min, Math.min(safeMax, nextVal));
      if (clamped !== lastCommittedRef.current) {
        lastCommittedRef.current = clamped;
        const ratio = safeMax === min ? 0.5 : (clamped - min) / span;
        playGlassTick(0.9 + ratio * 0.25);
        onChange(clamped);
      }
    },
    [min, safeMax, span, onChange],
  );

  lastCommittedRef.current = clampedValue;

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    draggingRef.current = true;
    setDragging(true);
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // Ignore synthetic events without pointer capture support
    }
    const res = clientXToValue(e.clientX);
    if (res) {
      setHoverState(res);
      commitValue(res.val);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const res = clientXToValue(e.clientX);
    if (!res) return;
    setHoverState(res);
    if (draggingRef.current) {
      commitValue(res.val);
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (draggingRef.current) {
      draggingRef.current = false;
      setDragging(false);
      try {
        e.currentTarget.releasePointerCapture(e.pointerId);
      } catch {
        // Ignore if not captured
      }
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') {
      e.preventDefault();
      e.stopPropagation();
      commitValue(clampedValue - 1);
    } else if (e.key === 'ArrowRight' || e.key === 'ArrowUp') {
      e.preventDefault();
      e.stopPropagation();
      commitValue(clampedValue + 1);
    } else if (e.key === 'Home') {
      e.preventDefault();
      e.stopPropagation();
      commitValue(min);
    } else if (e.key === 'End') {
      e.preventDefault();
      e.stopPropagation();
      commitValue(safeMax);
    } else if (e.key === 'PageDown') {
      e.preventDefault();
      e.stopPropagation();
      commitValue(clampedValue - Math.max(2, Math.round(span * 0.1)));
    } else if (e.key === 'PageUp') {
      e.preventDefault();
      e.stopPropagation();
      commitValue(clampedValue + Math.max(2, Math.round(span * 0.1)));
    }
  };

  const hoverMeta = hoverState ? pageMetaByNum.get(hoverState.val) ?? null : null;
  const hoverIsLiving = hoverState ? livingSet.has(hoverState.val) : false;

  const progressGradient =
    variant === 'animatic'
      ? 'linear-gradient(90deg, #f43f5e 0%, #8b5cf6 58%, #38bdf8 100%)'
      : 'linear-gradient(90deg, #6366f1 0%, #a855f7 56%, #38bdf8 100%)';

  const thumbGlow =
    variant === 'animatic'
      ? '0 0 0 3px rgba(244, 63, 94, 0.28), 0 0 18px rgba(244, 63, 94, 0.85)'
      : '0 0 0 3px rgba(129, 140, 248, 0.30), 0 0 18px rgba(99, 102, 241, 0.85)';

  return (
    <div className={`flex items-center gap-3 w-full select-none ${className}`}>
      {startLabel !== undefined && (
        <span className="text-[11px] font-mono tabular-nums text-slate-300/80 shrink-0">
          {startLabel}
        </span>
      )}

      {/* Interactive Luminous Optical Timeline Track */}
      <div
        ref={railRef}
        role="slider"
        tabIndex={0}
        data-testid={sliderTestId}
        aria-label={ariaLabel}
        aria-valuemin={min}
        aria-valuemax={safeMax}
        aria-valuenow={clampedValue}
        aria-valuetext={hoverMeta?.label || `第 ${clampedValue} 页`}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onPointerLeave={() => {
          if (!draggingRef.current) setHoverState(null);
        }}
        onKeyDown={handleKeyDown}
        className="group relative flex-1 h-8 flex items-center cursor-pointer outline-none focus-visible:ring-2 focus-visible:ring-indigo-400/75 rounded-full"
      >
        {/* Anchored Floating Hover Thumbnail Preview Card */}
        {hoverState && pages && pages.length > 0 && (
          <div
            data-testid={previewTestId}
            style={{ left: `${Math.max(8, Math.min(92, hoverState.pct))}%` }}
            className="pointer-events-none absolute bottom-full mb-2.5 -translate-x-1/2 z-30 w-[98px] rounded-xl bg-[#0c101d]/95 backdrop-blur-2xl border border-white/20 shadow-[0_18px_42px_rgba(0,0,0,0.78),inset_0_1px_0_rgba(255,255,255,0.22)] p-1.5 flex flex-col items-center gap-1 transition-[left] duration-75 ease-out"
          >
            <div className="relative w-full aspect-[210/297] rounded-lg overflow-hidden bg-slate-900 border border-white/10">
              {hoverMeta?.previewUrl ? (
                <img
                  src={hoverMeta.previewUrl}
                  alt={hoverMeta.label || `P${hoverState.val}`}
                  draggable={false}
                  className="w-full h-full object-cover"
                />
              ) : (
                <div className="w-full h-full flex items-center justify-center text-[10px] font-mono text-slate-400">
                  P{hoverState.val}
                </div>
              )}
              {hoverIsLiving && (
                <span className="absolute top-1 right-1 px-1 py-[1px] rounded bg-amber-400/95 text-slate-950 text-[8px] font-bold inline-flex items-center gap-0.5 shadow">
                  <Sparkles className="w-2 h-2" />
                  动态
                </span>
              )}
            </div>
            <span className="text-[10px] font-mono tabular-nums font-bold text-indigo-200 leading-tight">
              {hoverMeta?.label || `第 ${hoverState.val} 页`}
            </span>
          </div>
        )}

        {/* Base Recessed Optical Channel */}
        <div className="relative w-full h-[5px] rounded-full bg-white/[0.12] shadow-[inset_0_1px_2px_rgba(0,0,0,0.65)] overflow-visible">
          {/* Luminous Gradient Energy Progress Fill */}
          <div
            aria-hidden="true"
            className="absolute inset-y-0 left-0 rounded-full transition-[width] duration-75"
            style={{
              width: `${progressPct}%`,
              background: progressGradient,
              boxShadow:
                variant === 'animatic'
                  ? '0 0 12px rgba(244, 63, 94, 0.55)'
                  : '0 0 12px rgba(99, 102, 241, 0.55)',
            }}
          />

          {/* Hover Ghost Cursor Trace */}
          {hoverState && (
            <div
              aria-hidden="true"
              className="pointer-events-none absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-[2px] h-3.5 rounded-full bg-white/65 shadow-[0_0_8px_rgba(255,255,255,0.8)]"
              style={{ left: `${hoverState.pct}%` }}
            />
          )}

          {/* Per-Page Micro-Notches (Amber Shimmer Crests for Living Panel Pages) */}
          {notches.map((notch) => {
            const passed = notch.val <= clampedValue;
            return (
              <span
                key={notch.val}
                aria-hidden="true"
                className="pointer-events-none absolute top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full transition-opacity"
                style={{
                  left: `${notch.pct}%`,
                  width: notch.isLiving ? 3.5 : 2,
                  height: notch.isLiving ? 10 : 6,
                  backgroundColor: notch.isLiving
                    ? '#fbbf24'
                    : passed
                      ? 'rgba(255, 255, 255, 0.72)'
                      : 'rgba(255, 255, 255, 0.28)',
                  boxShadow: notch.isLiving
                    ? '0 0 8px rgba(251, 191, 36, 0.92)'
                    : 'none',
                }}
              />
            );
          })}

          {/* Glowing Frosted Glass Orb Thumb */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full flex items-center justify-center transition-transform duration-150"
            style={{
              left: `${progressPct}%`,
              width: 16,
              height: 16,
              transform: `translate(-50%, -50%) scale(${dragging ? 1.2 : 1})`,
              background:
                'radial-gradient(circle at 35% 30%, rgba(255,255,255,0.98) 0%, rgba(224,231,255,0.92) 52%, rgba(129,140,248,0.85) 100%)',
              border: '1.5px solid rgba(255, 255, 255, 0.92)',
              boxShadow: thumbGlow,
            }}
          >
            <span
              className="w-1.5 h-1.5 rounded-full"
              style={{
                backgroundColor: variant === 'animatic' ? '#e11d48' : '#4f46e5',
              }}
            />
          </div>
        </div>
      </div>

      {endLabel !== undefined && (
        <span className="text-[11px] font-mono tabular-nums text-slate-300/80 shrink-0">
          {endLabel}
        </span>
      )}
    </div>
  );
};
