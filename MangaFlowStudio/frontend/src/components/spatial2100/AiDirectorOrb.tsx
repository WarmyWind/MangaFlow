import React, { useEffect, useMemo, useRef, useState } from 'react';
import { BookOpen, Command, Cpu, Sparkles, X } from 'lucide-react';
import type { ThemeMode } from '../../types/studio';
import { playGlassTick, playLivingChime } from './TactileSoundEngine';

export interface AiDirectorOrbAction {
  id: string;
  label: string;
  hint?: string;
  shortcut?: string;
  icon?: React.ReactNode;
  accent?: 'indigo' | 'amber' | 'emerald' | 'cyan';
  disabled?: boolean;
  onSelect: () => void;
}

export interface AiDirectorOrbProps {
  /** Pulses energetically with sonar waves when studio AI / export / QA is actively working. */
  busy?: boolean;
  /** Optional busy status caption displayed in the action fan header. */
  busyLabel?: string;
  /** Built-in quick action callback: ✨ 智能全本动态格 */
  onAutoLiving?: () => void;
  /** Built-in quick action callback: 🎬 沉浸阅读 */
  onOpenReader?: () => void;
  /** Built-in quick action callback: ⌘K 指令舱 */
  onOpenCommandDeck?: () => void;
  /** Built-in quick action callback: ⚡ 释放显存 */
  onReleaseVram?: () => void;
  /** Optional custom actions list (overrides built-in 4 actions when provided). */
  actions?: AiDirectorOrbAction[];
  /** Popover expansion direction relative to the 44px orb (default `'top-left'`). */
  placement?: 'top-left' | 'top-right' | 'bottom-left' | 'bottom-right';
  /** Optional explicit RGB triples ("99, 102, 241") overriding dynamic `--ambient-c1..c3` sync. */
  ambientColors?: {
    c1?: string;
    c2?: string;
    c3?: string;
  };
  /** Optional explicit theme override; auto-detects `data-theme` when omitted. */
  theme?: ThemeMode;
  className?: string;
}

type RgbTuple = [number, number, number];

const DEFAULT_ORB_RGB: [RgbTuple, RgbTuple, RgbTuple] = [
  [99, 102, 241],
  [168, 85, 247],
  [14, 165, 233],
];

const ORB_SIZE = 44;

function detectTheme(override?: ThemeMode): ThemeMode {
  if (override) return override;
  if (typeof document === 'undefined') return 'dark';
  return document.documentElement.getAttribute('data-theme') === 'light' ? 'light' : 'dark';
}

function parseRgb(raw: string | null | undefined, fallback: RgbTuple): RgbTuple {
  if (!raw) return fallback;
  const nums = raw.match(/\d+(\.\d+)?/g);
  if (nums && nums.length >= 3) {
    const r = Math.max(0, Math.min(255, Number(nums[0])));
    const g = Math.max(0, Math.min(255, Number(nums[1])));
    const b = Math.max(0, Math.min(255, Number(nums[2])));
    if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
      return [r, g, b];
    }
  }
  return fallback;
}

/**
 * AiDirectorOrb — Year-2100 VisionOS Liquid-Light Plasma Glass Companion (`44px`).
 *
 * Pure high-DPI Canvas2D layered light refraction synced dynamically to `--ambient-c1..c3`.
 * Calm slow breathing at rest; energetic plasma pulses when `busy={true}`; clicking expands
 * a frosted floating action fan (`✨ 智能全本动态格` / `🎬 沉浸阅读` / `⌘K 指令舱` / `⚡ 释放显存`)
 * with `playLivingChime()` haptics. Pauses cleanly on `document.hidden` & `prefers-reduced-motion`.
 */
export const AiDirectorOrb: React.FC<AiDirectorOrbProps> = ({
  busy = false,
  busyLabel = 'AI 导演引擎运转中',
  onAutoLiving,
  onOpenReader,
  onOpenCommandDeck,
  onReleaseVram,
  actions,
  placement = 'top-left',
  ambientColors,
  theme,
  className = '',
}) => {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [open, setOpen] = useState(false);
  const [resolvedTheme, setResolvedTheme] = useState<ThemeMode>(() => detectTheme(theme));

  const stateRef = useRef({
    busy,
    open,
    isLight: resolvedTheme === 'light',
    ambientColors,
  });
  stateRef.current = {
    busy,
    open,
    isLight: resolvedTheme === 'light',
    ambientColors,
  };

  // Sync theme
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

  // Outside click & Escape dismissal when fan menu is open
  useEffect(() => {
    if (!open || typeof window === 'undefined') return;
    const onPointerDown = (e: PointerEvent) => {
      const target = e.target as Node | null;
      if (rootRef.current && target && !rootRef.current.contains(target)) {
        setOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        setOpen(false);
      }
    };
    window.addEventListener('pointerdown', onPointerDown, true);
    window.addEventListener('keydown', onKeyDown, true);
    return () => {
      window.removeEventListener('pointerdown', onPointerDown, true);
      window.removeEventListener('keydown', onKeyDown, true);
    };
  }, [open]);

  // 60fps High-DPI Canvas2D Liquid-Light Plasma Orb Renderer
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || typeof window === 'undefined') return;
    const ctx = canvas.getContext('2d', { alpha: true });
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.floor(ORB_SIZE * dpr);
    canvas.height = Math.floor(ORB_SIZE * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const reducedMotionQuery = window.matchMedia?.('(prefers-reduced-motion: reduce)') ?? null;
    let isReducedMotion = reducedMotionQuery?.matches ?? false;
    let isHidden = typeof document !== 'undefined' ? document.hidden : false;
    let rafId: number | null = null;
    let lastTs = 0;
    let simTime = 0;
    let lastPalettePoll = 0;

    const currentRgb: [RgbTuple, RgbTuple, RgbTuple] = [
      [...DEFAULT_ORB_RGB[0]],
      [...DEFAULT_ORB_RGB[1]],
      [...DEFAULT_ORB_RGB[2]],
    ];
    const targetRgb: [RgbTuple, RgbTuple, RgbTuple] = [
      [...DEFAULT_ORB_RGB[0]],
      [...DEFAULT_ORB_RGB[1]],
      [...DEFAULT_ORB_RGB[2]],
    ];

    const readAmbient = () => {
      const explicit = stateRef.current.ambientColors;
      const paletteEl = document.querySelector('[data-ambient-palette]');
      const palStyle = paletteEl ? window.getComputedStyle(paletteEl) : null;
      const rootInline = document.documentElement.style;
      const rootStyle = window.getComputedStyle(document.documentElement);

      targetRgb[0] = parseRgb(
        explicit?.c1 ||
          rootInline.getPropertyValue('--ambient-c1') ||
          palStyle?.getPropertyValue('--ambient-c1') ||
          rootStyle.getPropertyValue('--ambient-c1'),
        DEFAULT_ORB_RGB[0],
      );
      targetRgb[1] = parseRgb(
        explicit?.c2 ||
          rootInline.getPropertyValue('--ambient-c2') ||
          palStyle?.getPropertyValue('--ambient-c2') ||
          rootStyle.getPropertyValue('--ambient-c2'),
        DEFAULT_ORB_RGB[1],
      );
      targetRgb[2] = parseRgb(
        explicit?.c3 ||
          rootInline.getPropertyValue('--ambient-c3') ||
          palStyle?.getPropertyValue('--ambient-c3') ||
          rootStyle.getPropertyValue('--ambient-c3'),
        DEFAULT_ORB_RGB[2],
      );
    };

    const drawOrb = (dtSec: number) => {
      const { busy: isBusy, open: isOpen, isLight } = stateRef.current;
      const lerpAmt = isReducedMotion ? 1 : Math.min(1, dtSec * 3.0);
      for (let i = 0; i < 3; i += 1) {
        currentRgb[i][0] += (targetRgb[i][0] - currentRgb[i][0]) * lerpAmt;
        currentRgb[i][1] += (targetRgb[i][1] - currentRgb[i][1]) * lerpAmt;
        currentRgb[i][2] += (targetRgb[i][2] - currentRgb[i][2]) * lerpAmt;
      }

      const cx = ORB_SIZE / 2;
      const cy = ORB_SIZE / 2;
      const r = ORB_SIZE * 0.43;

      ctx.clearRect(0, 0, ORB_SIZE, ORB_SIZE);

      // Clip cleanly inside the spherical glass lens
      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.clip();

      // Base obsidian / porcelain optical core backdrop
      const baseGrad = ctx.createRadialGradient(cx, cy, 2, cx, cy, r);
      if (isLight) {
        baseGrad.addColorStop(0, 'rgba(255, 255, 255, 0.96)');
        baseGrad.addColorStop(0.65, 'rgba(232, 238, 252, 0.92)');
        baseGrad.addColorStop(1, 'rgba(203, 213, 225, 0.92)');
      } else {
        baseGrad.addColorStop(0, 'rgba(18, 24, 44, 0.96)');
        baseGrad.addColorStop(0.7, 'rgba(10, 14, 26, 0.96)');
        baseGrad.addColorStop(1, 'rgba(5, 8, 16, 0.98)');
      }
      ctx.fillStyle = baseGrad;
      ctx.fillRect(0, 0, ORB_SIZE, ORB_SIZE);

      // 3 Orbiting Liquid-Light Plasma Lobes synced to --ambient-c1..c3
      ctx.globalCompositeOperation = isLight ? 'multiply' : 'screen';
      const speed = isBusy ? 2.5 : isOpen ? 1.35 : 0.72;
      const breathe = isReducedMotion
        ? 1
        : 0.9 + 0.14 * Math.sin(simTime * (isBusy ? 4.4 : 1.7));

      for (let i = 0; i < 3; i += 1) {
        const angle = simTime * speed * (i === 1 ? -0.82 : 1) + (i * Math.PI * 2) / 3;
        const orbitR = r * (isBusy ? 0.36 : 0.28);
        const lx = cx + Math.cos(angle) * orbitR;
        const ly = cy + Math.sin(angle * 1.15) * orbitR;
        const lobeR = r * (0.76 + (i % 2) * 0.16) * breathe;

        const [cr, cg, cb] = currentRgb[i];
        const grad = ctx.createRadialGradient(lx, ly, 0.5, lx, ly, lobeR);
        const peakAlpha = isLight ? (isBusy ? 0.62 : 0.46) : isBusy ? 0.88 : 0.66;
        grad.addColorStop(0, `rgba(${Math.round(cr)}, ${Math.round(cg)}, ${Math.round(cb)}, ${peakAlpha})`);
        grad.addColorStop(0.55, `rgba(${Math.round(cr)}, ${Math.round(cg)}, ${Math.round(cb)}, ${(peakAlpha * 0.42).toFixed(3)})`);
        grad.addColorStop(1, `rgba(${Math.round(cr)}, ${Math.round(cg)}, ${Math.round(cb)}, 0)`);

        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(lx, ly, lobeR, 0, Math.PI * 2);
        ctx.fill();
      }

      // Luminous Inner Core Pearl + Specular VisionOS Glass Dome Crescent
      ctx.globalCompositeOperation = 'source-over';
      const pearlR = r * (isBusy ? 0.34 * breathe : 0.28);
      const pearlGrad = ctx.createRadialGradient(cx, cy, 0, cx, cy, pearlR);
      pearlGrad.addColorStop(0, 'rgba(255, 255, 255, 0.92)');
      pearlGrad.addColorStop(0.5, 'rgba(224, 231, 255, 0.45)');
      pearlGrad.addColorStop(1, 'rgba(255, 255, 255, 0)');
      ctx.fillStyle = pearlGrad;
      ctx.beginPath();
      ctx.arc(cx, cy, pearlR, 0, Math.PI * 2);
      ctx.fill();

      // Top-left specular glass refraction crescent
      const glintGrad = ctx.createRadialGradient(
        cx - r * 0.34,
        cy - r * 0.38,
        0.5,
        cx - r * 0.24,
        cy - r * 0.28,
        r * 0.72,
      );
      glintGrad.addColorStop(0, 'rgba(255, 255, 255, 0.72)');
      glintGrad.addColorStop(0.35, 'rgba(255, 255, 255, 0.18)');
      glintGrad.addColorStop(1, 'rgba(255, 255, 255, 0)');
      ctx.fillStyle = glintGrad;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.fill();

      ctx.restore();

      // Outer Machined Glass Lens Rim & Busy Sonar Wave
      const [r1, g1, b1] = currentRgb[0];
      if (isBusy && !isReducedMotion) {
        const wave = (simTime * 1.15) % 1;
        const pulseR = r + wave * 4.5;
        ctx.strokeStyle = `rgba(${Math.round(r1)}, ${Math.round(g1)}, ${Math.round(b1)}, ${(
          (1 - wave) *
          0.7
        ).toFixed(3)})`;
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.arc(cx, cy, pulseR, 0, Math.PI * 2);
        ctx.stroke();
      }

      ctx.strokeStyle = isLight ? 'rgba(255, 255, 255, 0.92)' : 'rgba(255, 255, 255, 0.34)';
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.stroke();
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

      if (ts - lastPalettePoll > 500) {
        lastPalettePoll = ts;
        readAmbient();
      }

      drawOrb(dtSec);
      rafId = window.requestAnimationFrame(tick);
    };

    const startOrPaint = () => {
      stopLoop();
      readAmbient();
      for (let i = 0; i < 3; i += 1) {
        currentRgb[i] = [...targetRgb[i]];
      }
      if (isReducedMotion) {
        drawOrb(0.016);
        return;
      }
      if (!isHidden) {
        lastTs = 0;
        rafId = window.requestAnimationFrame(tick);
      }
    };

    startOrPaint();

    const onVis = () => {
      isHidden = document.hidden;
      if (isHidden) stopLoop();
      else startOrPaint();
    };
    const onRm = (ev: MediaQueryListEvent) => {
      isReducedMotion = ev.matches;
      startOrPaint();
    };
    const obs =
      typeof MutationObserver !== 'undefined'
        ? new MutationObserver(() => {
            readAmbient();
            if (isReducedMotion) drawOrb(0.016);
          })
        : null;
    if (obs) {
      obs.observe(document.documentElement, {
        attributes: true,
        attributeFilter: ['data-theme', 'style'],
      });
    }

    document.addEventListener('visibilitychange', onVis);
    reducedMotionQuery?.addEventListener?.('change', onRm);

    return () => {
      stopLoop();
      obs?.disconnect();
      document.removeEventListener('visibilitychange', onVis);
      reducedMotionQuery?.removeEventListener?.('change', onRm);
    };
  }, [busy, open, resolvedTheme, ambientColors?.c1, ambientColors?.c2, ambientColors?.c3]);

  const menuActions = useMemo<AiDirectorOrbAction[]>(() => {
    if (actions && actions.length > 0) return actions;
    const defaults: AiDirectorOrbAction[] = [];
    if (onAutoLiving) {
      defaults.push({
        id: 'auto-living',
        label: '智能全本动态格',
        hint: '0显存一键点亮高光分格',
        icon: <Sparkles className="w-3.5 h-3.5" />,
        accent: 'indigo',
        onSelect: onAutoLiving,
      });
    }
    if (onOpenReader) {
      defaults.push({
        id: 'open-reader',
        label: '沉浸阅读',
        hint: '双页/条漫/动态漫画阅读',
        shortcut: 'V',
        icon: <BookOpen className="w-3.5 h-3.5" />,
        accent: 'cyan',
        onSelect: onOpenReader,
      });
    }
    if (onOpenCommandDeck) {
      defaults.push({
        id: 'command-deck',
        label: '指令舱',
        hint: '全局瞬达 90+ 工作台指令',
        shortcut: '⌘K',
        icon: <Command className="w-3.5 h-3.5" />,
        accent: 'amber',
        onSelect: onOpenCommandDeck,
      });
    }
    if (onReleaseVram) {
      defaults.push({
        id: 'release-vram',
        label: '释放显存',
        hint: '安全卸载闲置模型缓存',
        icon: <Cpu className="w-3.5 h-3.5" />,
        accent: 'emerald',
        onSelect: onReleaseVram,
      });
    }
    return defaults;
  }, [actions, onAutoLiving, onOpenReader, onOpenCommandDeck, onReleaseVram]);

  const isLight = resolvedTheme === 'light';

  const menuPositionClass =
    placement === 'top-right'
      ? 'bottom-full left-0 mb-2.5'
      : placement === 'bottom-left'
        ? 'top-full right-0 mt-2.5'
        : placement === 'bottom-right'
          ? 'top-full left-0 mt-2.5'
          : 'bottom-full right-0 mb-2.5';

  const handleToggle = () => {
    if (!open) {
      playLivingChime();
    } else {
      playGlassTick(0.86);
    }
    setOpen((v) => !v);
  };

  return (
    <div
      ref={rootRef}
      data-testid="ai-director-orb"
      data-busy={busy ? '1' : '0'}
      data-open={open ? '1' : '0'}
      className={`relative inline-flex items-center justify-center select-none ${className}`}
    >
      {/* Frosted Floating Action Fan */}
      {open && (
        <div
          data-testid="ai-director-orb-menu"
          role="menu"
          aria-label="AI 导演快捷指令舱"
          className={`absolute ${menuPositionClass} z-50 w-60 rounded-2xl border p-2 backdrop-blur-2xl spatial-popover`}
          style={{
            backgroundColor: isLight
              ? 'rgba(255, 255, 255, 0.94)'
              : 'rgba(13, 18, 32, 0.92)',
            borderColor: isLight
              ? 'rgba(15, 23, 42, 0.12)'
              : 'rgba(255, 255, 255, 0.15)',
            boxShadow: isLight
              ? '0 20px 48px rgba(15, 23, 42, 0.16), inset 0 1px 0 rgba(255, 255, 255, 0.98)'
              : '0 22px 54px rgba(0, 0, 0, 0.62), inset 0 1px 0 rgba(255, 255, 255, 0.15)',
          }}
        >
          <div className="flex items-center justify-between px-2 py-1 mb-1 border-b border-studio-border">
            <div className="flex items-center gap-1.5 min-w-0">
              <span
                className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                  busy ? 'bg-amber-400 animate-pulse' : 'bg-emerald-400'
                }`}
              />
              <span className="text-[10.5px] font-semibold text-studio-text truncate">
                {busy ? busyLabel : 'AI 导演光球 · 2100'}
              </span>
            </div>
            <button
              type="button"
              aria-label="收起指令扇"
              onClick={() => {
                playGlassTick(0.84);
                setOpen(false);
              }}
              className="w-5 h-5 rounded-md flex items-center justify-center text-studio-muted hover:text-studio-text hover:bg-studio-hover transition"
            >
              <X className="w-3 h-3" />
            </button>
          </div>

          <div className="space-y-1">
            {menuActions.map((act) => {
              const badgeClass =
                act.accent === 'emerald'
                  ? 'studio-badge-emerald'
                  : act.accent === 'amber'
                    ? 'studio-badge-amber'
                    : act.accent === 'cyan'
                      ? 'studio-badge-cyan'
                      : 'studio-badge-indigo';
              return (
                <button
                  key={act.id}
                  type="button"
                  role="menuitem"
                  data-testid={`ai-director-action-${act.id}`}
                  disabled={act.disabled}
                  onClick={() => {
                    playGlassTick(1.1);
                    setOpen(false);
                    act.onSelect();
                  }}
                  className="w-full px-2 py-1.5 rounded-xl flex items-center justify-between gap-2 text-left transition-all active:scale-[0.98] disabled:opacity-45 hover:bg-studio-hover/80"
                >
                  <div className="flex items-center gap-2 min-w-0">
                    <span
                      className={`w-7 h-7 rounded-lg flex items-center justify-center shrink-0 ${badgeClass}`}
                    >
                      {act.icon ?? <Sparkles className="w-3.5 h-3.5" />}
                    </span>
                    <div className="min-w-0">
                      <div className="text-[11.5px] font-semibold text-studio-text truncate leading-tight">
                        {act.label}
                      </div>
                      {act.hint && (
                        <div className="text-[9.5px] text-studio-muted truncate mt-0.5">
                          {act.hint}
                        </div>
                      )}
                    </div>
                  </div>
                  {act.shortcut && (
                    <span className="spatial-kbd shrink-0">{act.shortcut}</span>
                  )}
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* 44px Machined VisionOS Plasma Glass Orb Trigger */}
      <button
        type="button"
        data-testid="ai-director-orb-trigger"
        aria-label={open ? '关闭 AI 导演快捷指令' : '打开 AI 导演快捷指令'}
        aria-expanded={open}
        aria-haspopup="menu"
        onClick={handleToggle}
        title={busy ? busyLabel : 'AI 导演光球 · 点击展开快捷指令'}
        className="group relative rounded-full flex items-center justify-center transition-transform duration-200 hover:scale-105 active:scale-95 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400"
        style={{
          width: ORB_SIZE,
          height: ORB_SIZE,
          boxShadow: isLight
            ? open || busy
              ? '0 10px 26px rgba(79, 70, 229, 0.28), 0 0 0 1px rgba(79, 70, 229, 0.35)'
              : '0 8px 22px rgba(15, 23, 42, 0.16), 0 0 0 1px rgba(15, 23, 42, 0.08)'
            : open || busy
              ? '0 10px 30px rgba(99, 102, 241, 0.52), 0 0 0 1px rgba(165, 180, 252, 0.45)'
              : '0 10px 26px rgba(0, 0, 0, 0.52), 0 0 0 1px rgba(255, 255, 255, 0.14)',
        }}
      >
        <canvas
          ref={canvasRef}
          aria-hidden="true"
          className="pointer-events-none block rounded-full"
          style={{ width: ORB_SIZE, height: ORB_SIZE }}
        />
        {busy && (
          <span
            aria-hidden="true"
            className="pointer-events-none absolute -top-0.5 -right-0.5 w-2.5 h-2.5 rounded-full bg-amber-400 border-2 border-studio-panel shadow-[0_0_8px_rgba(251,191,36,0.9)]"
          />
        )}
      </button>
    </div>
  );
};
