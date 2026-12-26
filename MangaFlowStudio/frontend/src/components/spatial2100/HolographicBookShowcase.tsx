import React, { useEffect, useRef, useState } from 'react';
import { BookOpen, Layers, Sparkles } from 'lucide-react';
import type { ThemeMode } from '../../types/studio';
import { playGlassTick } from './TactileSoundEngine';

export interface HolographicBookShowcaseProps {
  coverUrl?: string | null;
  title: string;
  subtitle?: string;
  pageCount?: number;
  livingCount?: number;
  accentColor?: string;
  onOpen?: () => void;
  /** Optional collector edition badge label (default '2100 EDITION'). */
  badge?: string;
  /** Visual scale preset (default 'md'). */
  size?: 'sm' | 'md' | 'lg';
  /** Optional explicit theme override; auto-detects `data-theme` when omitted. */
  theme?: ThemeMode;
  /** Disable pointer 3D tracking if desired (default true). */
  interactive?: boolean;
  className?: string;
}

const BOOK_DIMENSIONS: Record<'sm' | 'md' | 'lg', { w: number; h: number; d: number }> = {
  sm: { w: 148, h: 208, d: 20 },
  md: { w: 186, h: 262, d: 26 },
  lg: { w: 222, h: 314, d: 30 },
};

const KEYFRAMES_STYLE_ID = 'spatial2100-book-keyframes';

function ensureBookKeyframes(): void {
  if (typeof document === 'undefined') return;
  if (document.getElementById(KEYFRAMES_STYLE_ID)) return;
  const style = document.createElement('style');
  style.id = KEYFRAMES_STYLE_ID;
  style.textContent = `
    @keyframes s2100BookFloat {
      0%, 100% { transform: translate3d(0, 0px, 0); }
      50% { transform: translate3d(0, -7px, 0); }
    }
    @keyframes s2100BookFoilIdle {
      0% { background-position: 0% 50%; }
      50% { background-position: 100% 50%; }
      100% { background-position: 0% 50%; }
    }
    .s2100-book-float {
      animation: s2100BookFloat 5.6s ease-in-out infinite;
    }
    .s2100-book-foil-idle {
      animation: s2100BookFoilIdle 7.5s ease-in-out infinite;
    }
    @media (prefers-reduced-motion: reduce) {
      .s2100-book-float,
      .s2100-book-foil-idle {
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
 * HolographicBookShowcase — Year-2100 Interactive 3D Floating Manga Tankobon Collector's Book.
 *
 * Real CSS 3D geometry: angled front cover + extruded anodized metallic spine + recessed stacked
 * luminous paper edges + dynamic floating floor shadow + cursor-tracked 3D pitch/yaw +
 * prismatic holographic foil sweep. Drops cleanly into Welcome Launchpad & Export Celebration.
 */
export const HolographicBookShowcase: React.FC<HolographicBookShowcaseProps> = ({
  coverUrl,
  title,
  subtitle,
  pageCount,
  livingCount = 0,
  accentColor = '#6366f1',
  onOpen,
  badge = 'COLLECTOR · 2100',
  size = 'md',
  theme,
  interactive = true,
  className = '',
}) => {
  const stageRef = useRef<HTMLDivElement | null>(null);
  const bookRef = useRef<HTMLDivElement | null>(null);
  const foilRef = useRef<HTMLDivElement | null>(null);
  const shadowRef = useRef<HTMLDivElement | null>(null);

  const [imgFailed, setImgFailed] = useState(false);
  const [hovered, setHovered] = useState(false);
  const [resolvedTheme, setResolvedTheme] = useState<ThemeMode>(() => detectTheme(theme));

  useEffect(() => {
    ensureBookKeyframes();
  }, []);

  useEffect(() => {
    setImgFailed(false);
  }, [coverUrl]);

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

  // Smooth RAF spring cursor tracking (zero React re-renders during pointer move!)
  useEffect(() => {
    const stage = stageRef.current;
    const book = bookRef.current;
    if (!stage || !book || typeof window === 'undefined') return;

    const reducedMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false;
    const restRx = 6.5;
    const restRy = -21;

    let currentRx = restRx;
    let currentRy = restRy;
    let targetRx = restRx;
    let targetRy = restRy;
    let targetGx = 32;
    let targetGy = 28;
    let currentGx = 32;
    let currentGy = 28;
    let rafId: number | null = null;

    const applyPose = () => {
      book.style.transform = `rotateX(${currentRx.toFixed(2)}deg) rotateY(${currentRy.toFixed(2)}deg)`;
      if (foilRef.current) {
        foilRef.current.style.backgroundPosition = `${currentGx.toFixed(1)}% ${currentGy.toFixed(1)}%`;
      }
      if (shadowRef.current) {
        const shiftX = (-currentRy * 0.55).toFixed(1);
        const shiftY = (currentRx * 0.45).toFixed(1);
        const scaleX = (1 + Math.abs(currentRy) * 0.004).toFixed(3);
        shadowRef.current.style.transform = `translate3d(${shiftX}px, ${shiftY}px, 0) scaleX(${scaleX})`;
      }
    };

    applyPose();
    if (!interactive || reducedMotion) return;

    const animate = () => {
      const k = 0.14;
      currentRx += (targetRx - currentRx) * k;
      currentRy += (targetRy - currentRy) * k;
      currentGx += (targetGx - currentGx) * k;
      currentGy += (targetGy - currentGy) * k;
      applyPose();

      const settled =
        Math.abs(targetRx - currentRx) < 0.04 &&
        Math.abs(targetRy - currentRy) < 0.04 &&
        Math.abs(targetGx - currentGx) < 0.2;

      if (!settled) {
        rafId = window.requestAnimationFrame(animate);
      } else {
        rafId = null;
      }
    };

    const kick = () => {
      if (rafId === null) {
        rafId = window.requestAnimationFrame(animate);
      }
    };

    const onPointerMove = (e: PointerEvent) => {
      const rect = stage.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const nx = Math.max(-0.5, Math.min(0.5, (e.clientX - rect.left) / rect.width - 0.5));
      const ny = Math.max(-0.5, Math.min(0.5, (e.clientY - rect.top) / rect.height - 0.5));

      // Interactive hero showcase tilt: yaw swings from -34deg to +16deg, pitch from -14deg to +18deg
      targetRy = -10 + nx * 46;
      targetRx = 4 - ny * 28;
      targetGx = (nx + 0.5) * 100;
      targetGy = (ny + 0.5) * 100;
      kick();
    };

    const onPointerEnter = () => {
      setHovered(true);
      kick();
    };

    const onPointerLeave = () => {
      setHovered(false);
      targetRx = restRx;
      targetRy = restRy;
      targetGx = 32;
      targetGy = 28;
      kick();
    };

    stage.addEventListener('pointermove', onPointerMove, { passive: true });
    stage.addEventListener('pointerenter', onPointerEnter);
    stage.addEventListener('pointerleave', onPointerLeave);

    return () => {
      if (rafId !== null) window.cancelAnimationFrame(rafId);
      stage.removeEventListener('pointermove', onPointerMove);
      stage.removeEventListener('pointerenter', onPointerEnter);
      stage.removeEventListener('pointerleave', onPointerLeave);
    };
  }, [interactive]);

  const { w, h, d } = BOOK_DIMENSIONS[size];
  const halfD = d / 2;
  const isLight = resolvedTheme === 'light';
  const effectiveCoverUrl = coverUrl || '/art/launchpad_book_cover.webp';
  const showCoverImage = Boolean(effectiveCoverUrl) && !imgFailed;

  const handleActivate = () => {
    if (!onOpen) return;
    playGlassTick(1.14);
    onOpen();
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (!onOpen) return;
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      handleActivate();
    }
  };

  return (
    <div
      ref={stageRef}
      data-testid="holographic-book-showcase"
      role={onOpen ? 'button' : undefined}
      tabIndex={onOpen ? 0 : undefined}
      aria-label={onOpen ? `打开作品 ${title}` : title}
      onClick={onOpen ? handleActivate : undefined}
      onKeyDown={onOpen ? handleKeyDown : undefined}
      className={`group relative inline-flex flex-col items-center justify-center select-none outline-none focus-visible:ring-2 focus-visible:ring-indigo-400/80 rounded-2xl ${
        onOpen ? 'cursor-pointer' : ''
      } ${className}`}
      style={{
        width: w + 64,
        paddingTop: 18,
        paddingBottom: 38,
        perspective: '1150px',
      }}
    >
      {/* Subtle Ambient Aura Halo Behind Floating Book */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-x-4 top-6 bottom-10 rounded-full blur-2xl transition-opacity duration-500"
        style={{
          background: `radial-gradient(circle at 50% 45%, ${accentColor}, transparent 70%)`,
          opacity: hovered ? (isLight ? 0.24 : 0.36) : isLight ? 0.14 : 0.22,
        }}
      />

      {/* Levitation Wrapper */}
      <div
        className="s2100-book-float relative"
        style={{
          width: w,
          height: h,
          transformStyle: 'preserve-3d',
        }}
      >
        {/* 3D Tankobon Solid Book Assembly */}
        <div
          ref={bookRef}
          style={{
            position: 'relative',
            width: w,
            height: h,
            transformStyle: 'preserve-3d',
            willChange: 'transform',
          }}
        >
          {/* 1) FRONT COVER */}
          <div
            style={{
              position: 'absolute',
              inset: 0,
              transform: `translateZ(${halfD}px)`,
              backfaceVisibility: 'hidden',
              borderRadius: '3px 10px 10px 3px',
              overflow: 'hidden',
              background: isLight
                ? 'linear-gradient(145deg, #ffffff 0%, #eef2ff 55%, #e2e8f0 100%)'
                : 'linear-gradient(145deg, #161b2e 0%, #0d111d 60%, #1c1635 100%)',
              boxShadow: isLight
                ? `inset 0 0 0 1px rgba(255,255,255,0.85), 0 0 0 1px rgba(15,23,42,0.12)`
                : `inset 0 0 0 1px rgba(255,255,255,0.18), 0 0 0 1px rgba(0,0,0,0.6)`,
            }}
          >
            {showCoverImage ? (
              <img
                src={effectiveCoverUrl}
                alt={title}
                draggable={false}
                onError={() => setImgFailed(true)}
                className="w-full h-full object-cover"
              />
            ) : (
              /* Art-directed collector placeholder cover when no coverUrl is provided */
              <div
                className="w-full h-full relative flex flex-col justify-between p-4"
                style={{
                  background: `radial-gradient(circle at 25% 22%, ${accentColor}55, transparent 58%), radial-gradient(circle at 85% 78%, rgba(56,189,248,0.32), transparent 55%), ${
                    isLight
                      ? 'linear-gradient(160deg, #f8fafc 0%, #e0e7ff 100%)'
                      : 'linear-gradient(160deg, #111629 0%, #090c16 100%)'
                  }`,
                }}
              >
                <div
                  className="pointer-events-none absolute inset-0 opacity-20"
                  style={{
                    backgroundImage:
                      'radial-gradient(rgba(255,255,255,0.5) 1px, transparent 1px)',
                    backgroundSize: '12px 12px',
                  }}
                />
                <div className="relative z-10 flex items-center justify-between">
                  <span
                    className="w-7 h-7 rounded-lg flex items-center justify-center border"
                    style={{
                      backgroundColor: `${accentColor}26`,
                      borderColor: `${accentColor}66`,
                      color: isLight ? '#312e81' : '#e0e7ff',
                    }}
                  >
                    <BookOpen className="w-3.5 h-3.5" />
                  </span>
                  <span className="text-[8.5px] font-mono tracking-[0.16em] uppercase opacity-75">
                    VOL.01
                  </span>
                </div>
                <div className="relative z-10 space-y-1 my-auto">
                  <div
                    className={`font-bold leading-snug line-clamp-3 ${
                      size === 'sm' ? 'text-xs' : 'text-sm'
                    } ${isLight ? 'text-slate-900' : 'text-white'}`}
                  >
                    {title}
                  </div>
                  {subtitle && (
                    <div
                      className={`text-[10px] line-clamp-2 ${
                        isLight ? 'text-slate-600' : 'text-slate-300/80'
                      }`}
                    >
                      {subtitle}
                    </div>
                  )}
                </div>
                <div className="relative z-10 h-0.5 w-10 rounded-full" style={{ backgroundColor: accentColor }} />
              </div>
            )}

            {/* Authentic Japanese Tankobon Spine Hinge Crease */}
            <div
              aria-hidden="true"
              className="pointer-events-none absolute inset-y-0 left-0 w-4"
              style={{
                background:
                  'linear-gradient(90deg, rgba(0,0,0,0.42) 0%, rgba(255,255,255,0.22) 22%, rgba(0,0,0,0.22) 48%, rgba(255,255,255,0.14) 68%, transparent 100%)',
              }}
            />

            {/* Top Collector Foil Seal */}
            <div className="pointer-events-none absolute top-2.5 right-2.5 z-20">
              <span
                className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[8.5px] font-mono font-semibold tracking-wider uppercase backdrop-blur-md border"
                style={{
                  backgroundColor: 'rgba(9, 12, 22, 0.74)',
                  borderColor: 'rgba(255, 255, 255, 0.26)',
                  color: '#f8fafc',
                  boxShadow: 'inset 0 1px 0 rgba(255,255,255,0.22)',
                }}
              >
                <span
                  className="w-1.5 h-1.5 rounded-full"
                  style={{
                    backgroundColor: accentColor,
                    boxShadow: `0 0 8px ${accentColor}`,
                  }}
                />
                {badge}
              </span>
            </div>

            {/* Holographic Prismatic Foil Sweep Overlay */}
            <div
              ref={foilRef}
              aria-hidden="true"
              className={`pointer-events-none absolute inset-0 z-10 transition-opacity duration-300 ${
                hovered ? '' : 's2100-book-foil-idle'
              }`}
              style={{
                opacity: hovered ? 0.82 : 0.42,
                backgroundImage: `linear-gradient(
                  118deg,
                  transparent 18%,
                  rgba(255, 255, 255, 0.08) 34%,
                  rgba(165, 180, 252, 0.36) 44%,
                  rgba(255, 255, 255, 0.54) 50%,
                  rgba(56, 189, 248, 0.32) 56%,
                  rgba(244, 114, 182, 0.24) 64%,
                  transparent 80%
                )`,
                backgroundSize: '240% 240%',
                mixBlendMode: 'overlay',
              }}
            />

            {/* Top Specular Edge Glint */}
            <div
              aria-hidden="true"
              className="pointer-events-none absolute inset-0 z-10 rounded-[inherit]"
              style={{
                boxShadow:
                  'inset 0 1px 0 rgba(255,255,255,0.36), inset -1px 0 0 rgba(255,255,255,0.16), inset 0 -1px 0 rgba(0,0,0,0.32)',
              }}
            />

            {/* Frosted Collector's Obi Band (Bottom Title & Telemetry) */}
            <div
              className="pointer-events-none absolute inset-x-0 bottom-0 z-20 px-3 py-2.5 backdrop-blur-md"
              style={{
                background:
                  'linear-gradient(to top, rgba(7, 10, 18, 0.90) 0%, rgba(11, 15, 28, 0.72) 74%, rgba(11, 15, 28, 0.0) 100%)',
                borderTop: '1px solid rgba(255, 255, 255, 0.14)',
              }}
            >
              <div className="text-[12px] font-bold text-white leading-tight truncate drop-shadow-sm">
                {title}
              </div>
              {subtitle && (
                <div className="text-[9.5px] text-slate-200/80 truncate mt-0.5">{subtitle}</div>
              )}
              {(typeof pageCount === 'number' || livingCount > 0) && (
                <div className="flex items-center gap-1.5 mt-1.5 flex-wrap">
                  {typeof pageCount === 'number' && (
                    <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-white/10 border border-white/15 text-[9px] font-mono text-slate-100 tabular-nums">
                      <Layers className="w-2.5 h-2.5 opacity-80" />
                      {pageCount}P
                    </span>
                  )}
                  {livingCount > 0 && (
                    <span
                      className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[9px] font-semibold tabular-nums border"
                      style={{
                        backgroundColor: 'rgba(9, 12, 22, 0.78)',
                        borderColor: accentColor,
                        color: '#f8fafc',
                      }}
                    >
                      <Sparkles className="w-2.5 h-2.5" style={{ color: accentColor }} />
                      {livingCount} 动态格
                    </span>
                  )}
                </div>
              )}
            </div>
          </div>

          {/* 2) BACK COVER */}
          <div
            aria-hidden="true"
            style={{
              position: 'absolute',
              inset: 0,
              transform: `rotateY(180deg) translateZ(${halfD}px)`,
              borderRadius: '10px 3px 3px 10px',
              background: isLight
                ? 'linear-gradient(160deg, #cbd5e1 0%, #94a3b8 100%)'
                : 'linear-gradient(160deg, #0b0f1c 0%, #151b2e 100%)',
              boxShadow: 'inset 0 0 0 1px rgba(255,255,255,0.10)',
            }}
          />

          {/* 3) EXTRUDED METALLIC SPINE (LEFT FACE, sits at x=0 spanning z ∈ [-halfD, +halfD]) */}
          <div
            aria-hidden="true"
            style={{
              position: 'absolute',
              top: 0,
              left: -halfD,
              width: d,
              height: h,
              transform: 'rotateY(-90deg)',
              borderRadius: '2px',
              overflow: 'hidden',
              background: `linear-gradient(90deg, rgba(8,10,18,0.92) 0%, ${accentColor} 38%, rgba(255,255,255,0.52) 52%, ${accentColor} 66%, rgba(8,10,18,0.92) 100%)`,
              boxShadow:
                'inset 0 1px 0 rgba(255,255,255,0.35), inset 0 -1px 0 rgba(0,0,0,0.45)',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'space-between',
              padding: '10px 0',
            }}
          >
            <div className="w-2.5 h-0.5 rounded-full bg-white/70" />
            <span
              className="text-[8.5px] font-bold tracking-[0.18em] text-white/95 uppercase truncate max-h-[65%] drop-shadow"
              style={{
                writingMode: 'vertical-rl',
                textOrientation: 'mixed',
              }}
            >
              {title}
            </span>
            <div className="w-1.5 h-1.5 rounded-full bg-white/80 shadow-[0_0_6px_rgba(255,255,255,0.9)]" />
          </div>

          {/* 4) STACKED LUMINOUS PAPER EDGE (RIGHT FORE-EDGE, recessed 2px under covers) */}
          <div
            aria-hidden="true"
            style={{
              position: 'absolute',
              top: 3,
              left: w - halfD - 2,
              width: d - 4,
              height: h - 6,
              transform: 'rotateY(90deg)',
              backgroundImage: `
                linear-gradient(180deg, rgba(15,23,42,0.12) 0%, transparent 10%, transparent 90%, rgba(15,23,42,0.16) 100%),
                repeating-linear-gradient(
                  90deg,
                  #f8fafc 0px,
                  #e2e8f0 1px,
                  #ffffff 2px,
                  #cbd5e1 3px
                )
              `,
              boxShadow: `inset 0 0 10px ${accentColor}33`,
            }}
          />

          {/* 5) TOP PAPER EDGE */}
          <div
            aria-hidden="true"
            style={{
              position: 'absolute',
              top: 3 - (d - 4) / 2,
              left: 2,
              width: w - 4,
              height: d - 4,
              transform: 'rotateX(90deg)',
              backgroundImage: `repeating-linear-gradient(
                0deg,
                #f8fafc 0px,
                #e2e8f0 1px,
                #ffffff 2px,
                #cbd5e1 3px
              )`,
              boxShadow: 'inset 0 0 6px rgba(15,23,42,0.14)',
            }}
          />

          {/* 6) BOTTOM PAPER EDGE */}
          <div
            aria-hidden="true"
            style={{
              position: 'absolute',
              top: h - 3 - (d - 4) / 2,
              left: 2,
              width: w - 4,
              height: d - 4,
              transform: 'rotateX(-90deg)',
              backgroundImage: `repeating-linear-gradient(
                0deg,
                #e2e8f0 0px,
                #cbd5e1 1px,
                #f1f5f9 2px,
                #94a3b8 3px
              )`,
            }}
          />
        </div>
      </div>

      {/* Dynamic Hovering Floor Shadow & Tinted Optical Caustic */}
      <div
        ref={shadowRef}
        aria-hidden="true"
        className="pointer-events-none absolute bottom-3 left-1/2 -ml-[42%] w-[84%] h-7 transition-opacity duration-300"
        style={{
          willChange: 'transform',
          opacity: hovered ? 0.92 : 0.72,
        }}
      >
        {/* Core contact shadow */}
        <div
          className="w-full h-full rounded-full blur-xl"
          style={{
            background: isLight
              ? 'radial-gradient(ellipse at center, rgba(15,23,42,0.28) 0%, rgba(15,23,42,0.08) 52%, transparent 76%)'
              : 'radial-gradient(ellipse at center, rgba(0,0,0,0.78) 0%, rgba(0,0,0,0.34) 50%, transparent 76%)',
          }}
        />
        {/* Tinted holographic caustic reflection */}
        <div
          className="absolute inset-x-4 top-1 h-4 rounded-full blur-md"
          style={{
            background: `radial-gradient(ellipse at center, ${accentColor}66 0%, transparent 72%)`,
            opacity: isLight ? 0.45 : 0.72,
          }}
        />
      </div>
    </div>
  );
};
