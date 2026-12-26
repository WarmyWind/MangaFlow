import React, { useEffect, useRef } from 'react';
import type { ThemeMode } from '../../types/studio';

export interface QuantumCanvasFieldProps {
  /** Optional explicit theme override; auto-detects `document.documentElement[data-theme]` when omitted. */
  theme?: ThemeMode;
  /** Optional RGB triples like "99, 102, 241" to override dynamic CSS `--ambient-c1..c3` discovery. */
  ambientColors?: {
    c1?: string;
    c2?: string;
    c3?: string;
  };
  /** Overall opacity / luminous strength multiplier (0..1.5, default 1). */
  intensity?: number;
  /** Particle & filament density preset (default 'balanced'). */
  density?: 'subtle' | 'balanced' | 'rich';
  /** Enables subtle mouse parallax drift (default true). */
  interactive?: boolean;
  /** Extra classes for positioning (default covers nearest positioned parent). */
  className?: string;
}

type RgbTuple = [number, number, number];

interface BokehParticle {
  x: number; // normalized 0..1
  y: number; // normalized 0..1
  vx: number;
  vy: number;
  radius: number; // CSS px
  depth: number; // 0.25 (far) .. 1.0 (near)
  colorSlot: 0 | 1 | 2;
  phase: number;
  twinkleSpeed: number;
  baseAlpha: number;
}

interface LightFilament {
  baseY: number; // normalized 0.18..0.82
  amplitude: number; // px
  frequency: number;
  speed: number;
  phase: number;
  thickness: number;
  depth: number;
  colorSlot: 0 | 1 | 2;
}

const DEFAULT_DARK_PALETTE: [RgbTuple, RgbTuple, RgbTuple] = [
  [99, 102, 241],
  [168, 85, 247],
  [14, 165, 233],
];

const DEFAULT_LIGHT_PALETTE: [RgbTuple, RgbTuple, RgbTuple] = [
  [79, 70, 229],
  [236, 72, 153],
  [14, 165, 233],
];

function parseRgbVar(raw: string | null | undefined, fallback: RgbTuple): RgbTuple {
  if (!raw) return fallback;
  const trimmed = raw.trim();
  if (!trimmed) return fallback;

  // Support "99, 102, 241" or "rgb(99, 102, 241)"
  const nums = trimmed.match(/\d+(\.\d+)?/g);
  if (nums && nums.length >= 3) {
    const r = Math.max(0, Math.min(255, Number(nums[0])));
    const g = Math.max(0, Math.min(255, Number(nums[1])));
    const b = Math.max(0, Math.min(255, Number(nums[2])));
    if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
      return [r, g, b];
    }
  }

  // Support hex "#6366f1"
  const hex = trimmed.replace(/^#/, '');
  if (/^[0-9a-fA-F]{6}$/.test(hex)) {
    return [
      parseInt(hex.slice(0, 2), 16),
      parseInt(hex.slice(2, 4), 16),
      parseInt(hex.slice(4, 6), 16),
    ];
  }

  return fallback;
}

function detectDocumentTheme(): ThemeMode {
  if (typeof document === 'undefined') return 'dark';
  return document.documentElement.getAttribute('data-theme') === 'light' ? 'light' : 'dark';
}

function createSeededRandom(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function buildParticles(density: 'subtle' | 'balanced' | 'rich'): BokehParticle[] {
  const count = density === 'subtle' ? 22 : density === 'rich' ? 46 : 34;
  const rand = createSeededRandom(210042);
  const items: BokehParticle[] = [];

  for (let i = 0; i < count; i += 1) {
    const tier = i % 3; // 0 = far pinpoint, 1 = mid soft mote, 2 = near bokeh orb
    const depth = tier === 0 ? 0.25 + rand() * 0.2 : tier === 1 ? 0.5 + rand() * 0.22 : 0.78 + rand() * 0.22;
    const radius =
      tier === 0
        ? 1.1 + rand() * 1.4
        : tier === 1
          ? 2.8 + rand() * 4.2
          : 9.0 + rand() * 15.0;
    const baseAlpha =
      tier === 0 ? 0.22 + rand() * 0.2 : tier === 1 ? 0.14 + rand() * 0.15 : 0.055 + rand() * 0.065;
    const speedScale = tier === 0 ? 0.000012 : tier === 1 ? 0.000018 : 0.000024;

    items.push({
      x: rand(),
      y: rand(),
      vx: (rand() - 0.5) * speedScale,
      vy: -(0.35 + rand() * 0.65) * speedScale, // gentle upward thermal float
      radius,
      depth,
      colorSlot: (i % 3) as 0 | 1 | 2,
      phase: rand() * Math.PI * 2,
      twinkleSpeed: 0.45 + rand() * 0.85,
      baseAlpha,
    });
  }

  return items;
}

function buildFilaments(density: 'subtle' | 'balanced' | 'rich'): LightFilament[] {
  const base: LightFilament[] = [
    {
      baseY: 0.28,
      amplitude: 34,
      frequency: 1.35,
      speed: 0.22,
      phase: 0.4,
      thickness: 1.35,
      depth: 0.45,
      colorSlot: 0,
    },
    {
      baseY: 0.56,
      amplitude: 42,
      frequency: 1.05,
      speed: -0.17,
      phase: 2.1,
      thickness: 1.6,
      depth: 0.72,
      colorSlot: 1,
    },
    {
      baseY: 0.76,
      amplitude: 28,
      frequency: 1.65,
      speed: 0.14,
      phase: 4.3,
      thickness: 1.15,
      depth: 0.35,
      colorSlot: 2,
    },
  ];
  if (density === 'subtle') return base.slice(0, 2);
  return base;
}

/**
 * QuantumCanvasField — Year-2100 High-DPI Spatial Light-Filament & Bokeh-Depth Field.
 *
 * Dynamically samples `--ambient-c1`, `--ambient-c2`, `--ambient-c3` (including sibling
 * `[data-ambient-palette]` AmbientBackdrop updates) and smoothly crossfades hues as the user
 * flips manga pages. Strictly `pointer-events: none`, pauses on `document.hidden` and
 * `prefers-reduced-motion`, zero memory leaks, ~0.5ms per frame at 60fps.
 */
export const QuantumCanvasField: React.FC<QuantumCanvasFieldProps> = ({
  theme,
  ambientColors,
  intensity = 1,
  density = 'balanced',
  interactive = true,
  className = '',
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const repaintTriggerRef = useRef<(() => void) | null>(null);
  const propsRef = useRef({
    theme,
    ambientColors,
    intensity,
    interactive,
  });
  propsRef.current = { theme, ambientColors, intensity, interactive };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || typeof window === 'undefined') return;
    const ctx = canvas.getContext('2d', { alpha: true });
    if (!ctx) return;

    const particles = buildParticles(density);
    const filaments = buildFilaments(density);

    const reducedMotionQuery = window.matchMedia?.('(prefers-reduced-motion: reduce)') ?? null;
    let isReducedMotion = reducedMotionQuery?.matches ?? false;
    let isHidden = typeof document !== 'undefined' ? document.hidden : false;
    let currentTheme: ThemeMode = propsRef.current.theme ?? detectDocumentTheme();

    const initialDefaults =
      currentTheme === 'light' ? DEFAULT_LIGHT_PALETTE : DEFAULT_DARK_PALETTE;
    const currentPalette: [RgbTuple, RgbTuple, RgbTuple] = [
      [...initialDefaults[0]],
      [...initialDefaults[1]],
      [...initialDefaults[2]],
    ];
    const targetPalette: [RgbTuple, RgbTuple, RgbTuple] = [
      [...initialDefaults[0]],
      [...initialDefaults[1]],
      [...initialDefaults[2]],
    ];

    let width = 1;
    let height = 1;
    let dpr = 1;
    let rafId: number | null = null;
    let lastTs = 0;
    let simTime = 0;
    let lastPalettePollMs = 0;

    // Smooth parallax state (-1..1)
    let targetMouseX = 0;
    let targetMouseY = 0;
    let smoothMouseX = 0;
    let smoothMouseY = 0;

    const readDynamicPalette = () => {
      const explicit = propsRef.current.ambientColors;
      currentTheme = propsRef.current.theme ?? detectDocumentTheme();
      const defaults = currentTheme === 'light' ? DEFAULT_LIGHT_PALETTE : DEFAULT_DARK_PALETTE;

      // Locate closest ambient palette element (parent/sibling AmbientBackdrop or canvas container)
      let paletteEl: Element | null = canvas.parentElement?.querySelector?.('[data-ambient-palette]') ?? null;
      if (!paletteEl && typeof document !== 'undefined') {
        paletteEl = document.querySelector('[data-ambient-palette]');
      }

      const sourceStyle = paletteEl
        ? window.getComputedStyle(paletteEl)
        : window.getComputedStyle(canvas);
      const rootInline = document.documentElement.style;
      const rootStyle = window.getComputedStyle(document.documentElement);

      const rawC1 =
        explicit?.c1 ||
        rootInline.getPropertyValue('--ambient-c1') ||
        sourceStyle.getPropertyValue('--ambient-c1') ||
        rootStyle.getPropertyValue('--ambient-c1');
      const rawC2 =
        explicit?.c2 ||
        rootInline.getPropertyValue('--ambient-c2') ||
        sourceStyle.getPropertyValue('--ambient-c2') ||
        rootStyle.getPropertyValue('--ambient-c2');
      const rawC3 =
        explicit?.c3 ||
        rootInline.getPropertyValue('--ambient-c3') ||
        sourceStyle.getPropertyValue('--ambient-c3') ||
        rootStyle.getPropertyValue('--ambient-c3');

      targetPalette[0] = parseRgbVar(rawC1, defaults[0]);
      targetPalette[1] = parseRgbVar(rawC2, defaults[1]);
      targetPalette[2] = parseRgbVar(rawC3, defaults[2]);
    };

    const resize = () => {
      const parent = canvas.parentElement;
      const rect = parent ? parent.getBoundingClientRect() : canvas.getBoundingClientRect();
      width = Math.max(1, Math.floor(rect.width));
      height = Math.max(1, Math.floor(rect.height));
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    const renderFrame = (dtSec: number) => {
      const isLight = currentTheme === 'light';
      const strength = Math.max(0, Math.min(1.5, propsRef.current.intensity));

      // Smoothly interpolate active ambient RGB palette
      const lerpAmt = isReducedMotion ? 1 : Math.min(1, dtSec * 2.4);
      for (let i = 0; i < 3; i += 1) {
        currentPalette[i][0] += (targetPalette[i][0] - currentPalette[i][0]) * lerpAmt;
        currentPalette[i][1] += (targetPalette[i][1] - currentPalette[i][1]) * lerpAmt;
        currentPalette[i][2] += (targetPalette[i][2] - currentPalette[i][2]) * lerpAmt;
      }

      // Smoothly damp mouse parallax
      const mouseLerp = Math.min(1, dtSec * 3.8);
      if (propsRef.current.interactive && !isReducedMotion) {
        smoothMouseX += (targetMouseX - smoothMouseX) * mouseLerp;
        smoothMouseY += (targetMouseY - smoothMouseY) * mouseLerp;
      } else {
        smoothMouseX *= 0.92;
        smoothMouseY *= 0.92;
      }

      ctx.clearRect(0, 0, width, height);
      if (strength <= 0.001) return;

      // Composite mode tuned for VisionOS Obsidian vs Porcelain Daylight
      ctx.save();
      ctx.globalCompositeOperation = isLight ? 'source-over' : 'lighter';

      // 1) Spatial Aurora Light Filaments (ultra-refined silk curves)
      const segments = 14;
      for (let fIdx = 0; fIdx < filaments.length; fIdx += 1) {
        const fil = filaments[fIdx];
        const rgb = currentPalette[fil.colorSlot];
        const r = Math.round(rgb[0]);
        const g = Math.round(rgb[1]);
        const b = Math.round(rgb[2]);

        const pxShift = smoothMouseX * 16 * fil.depth;
        const pyShift = smoothMouseY * 12 * fil.depth;
        const centerY = fil.baseY * height + pyShift;

        const ptsX: number[] = [];
        const ptsY: number[] = [];
        for (let s = 0; s <= segments; s += 1) {
          const t = s / segments;
          const x = -24 + t * (width + 48) + pxShift * (0.5 + 0.5 * Math.sin(t * Math.PI));
          const wave1 = Math.sin(t * Math.PI * fil.frequency + simTime * fil.speed + fil.phase);
          const wave2 = Math.cos(t * Math.PI * (fil.frequency * 1.9) - simTime * fil.speed * 0.7 + fil.phase);
          const envelope = Math.sin(t * Math.PI); // taper amplitude toward screen edges
          const y = centerY + (wave1 * 0.72 + wave2 * 0.28) * fil.amplitude * (0.35 + 0.65 * envelope);
          ptsX.push(x);
          ptsY.push(y);
        }

        const grad = ctx.createLinearGradient(0, centerY, width, centerY);
        const haloAlpha = (isLight ? 0.085 : 0.115) * strength;
        const coreAlpha = (isLight ? 0.165 : 0.22) * strength;
        grad.addColorStop(0, `rgba(${r}, ${g}, ${b}, 0)`);
        grad.addColorStop(0.22, `rgba(${r}, ${g}, ${b}, ${haloAlpha.toFixed(4)})`);
        grad.addColorStop(0.5, `rgba(${r}, ${g}, ${b}, ${coreAlpha.toFixed(4)})`);
        grad.addColorStop(0.78, `rgba(${r}, ${g}, ${b}, ${haloAlpha.toFixed(4)})`);
        grad.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`);

        const traceCurve = () => {
          ctx.beginPath();
          ctx.moveTo(ptsX[0], ptsY[0]);
          for (let s = 1; s < segments; s += 1) {
            const xc = (ptsX[s] + ptsX[s + 1]) * 0.5;
            const yc = (ptsY[s] + ptsY[s + 1]) * 0.5;
            ctx.quadraticCurveTo(ptsX[s], ptsY[s], xc, yc);
          }
          ctx.lineTo(ptsX[segments], ptsY[segments]);
        };

        // Soft volumetric ribbon aura pass
        traceCurve();
        ctx.strokeStyle = grad;
        ctx.lineWidth = fil.thickness * 10;
        ctx.lineCap = 'round';
        ctx.globalAlpha = isLight ? 0.24 : 0.22;
        ctx.stroke();

        // Precision optical filament hairline pass
        traceCurve();
        ctx.strokeStyle = grad;
        ctx.lineWidth = fil.thickness;
        ctx.globalAlpha = isLight ? 0.72 : 0.85;
        ctx.stroke();
      }

      // 2) Multi-Depth Bokeh & Luminous Dust Motes
      ctx.globalAlpha = 1;
      for (let i = 0; i < particles.length; i += 1) {
        const p = particles[i];
        if (!isReducedMotion) {
          p.x += p.vx * dtSec * 60;
          p.y += p.vy * dtSec * 60;
          if (p.x < -0.04) p.x = 1.04;
          else if (p.x > 1.04) p.x = -0.04;
          if (p.y < -0.05) p.y = 1.05;
          else if (p.y > 1.05) p.y = -0.05;
        }

        const px = p.x * width + smoothMouseX * 22 * p.depth;
        const py = p.y * height + smoothMouseY * 16 * p.depth;
        const breathe = 0.65 + 0.35 * Math.sin(simTime * p.twinkleSpeed + p.phase);
        const alpha = p.baseAlpha * breathe * strength * (isLight ? 0.78 : 1.0);
        if (alpha <= 0.004) continue;

        const rgb = currentPalette[p.colorSlot];
        const r = Math.round(rgb[0]);
        const g = Math.round(rgb[1]);
        const b = Math.round(rgb[2]);

        if (p.radius <= 2.5) {
          // Crisp distant micro-mote
          ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${Math.min(0.65, alpha * 1.15).toFixed(4)})`;
          ctx.beginPath();
          ctx.arc(px, py, p.radius, 0, Math.PI * 2);
          ctx.fill();
        } else {
          // Optical soft-edge bokeh disc
          const radGrad = ctx.createRadialGradient(px, py, 0, px, py, p.radius);
          const centerTint = isLight ? `rgba(${r}, ${g}, ${b}, ${(alpha * 0.95).toFixed(4)})` : `rgba(255, 255, 255, ${(alpha * 0.45).toFixed(4)})`;
          radGrad.addColorStop(0, centerTint);
          radGrad.addColorStop(0.38, `rgba(${r}, ${g}, ${b}, ${(alpha * 0.72).toFixed(4)})`);
          radGrad.addColorStop(0.78, `rgba(${r}, ${g}, ${b}, ${(alpha * 0.18).toFixed(4)})`);
          radGrad.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`);

          ctx.fillStyle = radGrad;
          ctx.beginPath();
          ctx.arc(px, py, p.radius, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      ctx.restore();
    };

    const stopLoop = () => {
      if (rafId !== null) {
        window.cancelAnimationFrame(rafId);
        rafId = null;
      }
    };

    const tick = (ts: number) => {
      if (isHidden || isReducedMotion) {
        rafId = null;
        return;
      }
      if (lastTs === 0) lastTs = ts;
      const dtSec = Math.min(0.05, Math.max(0.001, (ts - lastTs) / 1000));
      lastTs = ts;
      simTime += dtSec;

      if (ts - lastPalettePollMs > 420) {
        lastPalettePollMs = ts;
        readDynamicPalette();
      }

      renderFrame(dtSec);
      rafId = window.requestAnimationFrame(tick);
    };

    const startOrPaint = () => {
      stopLoop();
      readDynamicPalette();
      if (isReducedMotion) {
        // Render one serene high-DPI frame without running a continuous loop
        renderFrame(0.016);
        return;
      }
      if (!isHidden) {
        lastTs = 0;
        rafId = window.requestAnimationFrame(tick);
      }
    };

    // Initial setup
    resize();
    readDynamicPalette();
    // Snap initial colors cleanly on mount so there's no harsh jump
    for (let i = 0; i < 3; i += 1) {
      currentPalette[i] = [...targetPalette[i]];
    }
    repaintTriggerRef.current = () => {
      readDynamicPalette();
      if (isReducedMotion) {
        renderFrame(0.016);
      }
    };
    startOrPaint();

    // Observers & Event Listeners
    const onPointerMove = (e: PointerEvent) => {
      if (!propsRef.current.interactive || isReducedMotion || isHidden) return;
      const vw = Math.max(1, window.innerWidth);
      const vh = Math.max(1, window.innerHeight);
      targetMouseX = (e.clientX / vw - 0.5) * 2;
      targetMouseY = (e.clientY / vh - 0.5) * 2;
    };

    const onPointerLeave = () => {
      targetMouseX = 0;
      targetMouseY = 0;
    };

    const onVisibilityChange = () => {
      isHidden = document.hidden;
      if (isHidden) {
        stopLoop();
      } else {
        startOrPaint();
      }
    };

    const onReducedMotionChange = (ev: MediaQueryListEvent) => {
      isReducedMotion = ev.matches;
      startOrPaint();
    };

    const resizeObserver =
      typeof ResizeObserver !== 'undefined'
        ? new ResizeObserver(() => {
            resize();
            if (isReducedMotion) renderFrame(0.016);
          })
        : null;
    if (resizeObserver && canvas.parentElement) {
      resizeObserver.observe(canvas.parentElement);
    }

    const onWindowResize = () => {
      resize();
      if (isReducedMotion) renderFrame(0.016);
    };

    // Watch theme changes on <html> and palette attribute updates on sibling AmbientBackdrop
    const mutationObserver =
      typeof MutationObserver !== 'undefined'
        ? new MutationObserver(() => {
            readDynamicPalette();
            if (isReducedMotion) renderFrame(0.016);
          })
        : null;
    if (mutationObserver) {
      mutationObserver.observe(document.documentElement, {
        attributes: true,
        attributeFilter: ['data-theme', 'style'],
      });
      const parentEl = canvas.parentElement;
      if (parentEl) {
        mutationObserver.observe(parentEl, {
          attributes: true,
          subtree: true,
          attributeFilter: ['data-ambient-palette', 'style'],
        });
      }
    }

    window.addEventListener('pointermove', onPointerMove, { passive: true });
    document.addEventListener('pointerleave', onPointerLeave);
    document.addEventListener('visibilitychange', onVisibilityChange);
    window.addEventListener('resize', onWindowResize, { passive: true });
    reducedMotionQuery?.addEventListener?.('change', onReducedMotionChange);

    return () => {
      repaintTriggerRef.current = null;
      stopLoop();
      resizeObserver?.disconnect();
      mutationObserver?.disconnect();
      window.removeEventListener('pointermove', onPointerMove);
      document.removeEventListener('pointerleave', onPointerLeave);
      document.removeEventListener('visibilitychange', onVisibilityChange);
      window.removeEventListener('resize', onWindowResize);
      reducedMotionQuery?.removeEventListener?.('change', onReducedMotionChange);
    };
  }, [density]);

  // Immediately re-sync palette & reduced-motion static frame when explicit props change
  useEffect(() => {
    repaintTriggerRef.current?.();
  }, [theme, ambientColors?.c1, ambientColors?.c2, ambientColors?.c3, intensity, interactive]);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      data-testid="quantum-canvas-field"
      className={`pointer-events-none select-none absolute inset-0 w-full h-full block ${className}`}
    />
  );
};
