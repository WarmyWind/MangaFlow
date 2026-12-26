import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { RotateCcw } from 'lucide-react';
import { playGlassTick } from './TactileSoundEngine';

export type LivingArchetype =
  | 'static'
  | 'parallax_dolly'
  | 'frame_break_pop'
  | 'energy_pulse_mask'
  | 'atmosphere_depth'
  | 'kinetic_impact'
  | 'gflow_ai_living';

export type AtmosphereVfxKind = 'sunset' | 'rain' | 'embers' | 'sakura' | 'ash';

export interface LivingPanelLayers {
  /** Clean hole-filled background layer URL (`bg.png`). */
  bgUrl?: string | null;
  /** Anti-aliased RGBA foreground character cutout URL (`fg.png`). */
  fgUrl?: string | null;
  /** Luminance/saturation emissive glow mask URL (`glow_mask.png`). */
  glowMaskUrl?: string | null;
  /** Original intact panel image URL (graceful fallback if split layers aren't generated yet). */
  panelUrl?: string | null;
}

export interface LivingPanelStageProps {
  /** Unique panel identifier (e.g. `"p4_1"`). */
  panelId: string;
  /** True 2.5D archetype OR legacy living_fx preset name (auto-normalized cleanly). */
  archetype: LivingArchetype | string;
  /** Optional atmosphere sub-flavor (`'sunset' | 'rain' | 'embers' | 'sakura' | 'ash'`). */
  atmosphere?: AtmosphereVfxKind | string;
  /** 2.5D split layer URLs from `/api/workbench/projects/{id}/animatic/panel-layers/{panel_id}`. */
  layers: LivingPanelLayers;
  /** Optional cloud AI video clip URL for `gflow_ai_living` mode. */
  clipUrl?: string | null;
  /** Whether this panel's choreography is currently active (default `true`). Inactive panels hold cleanly at rest. */
  active?: boolean;
  /** Subtle strength scaling `0.2..1.0` (default `0.72`). */
  intensity?: number;
  /** Monotonic one-way glide duration in ms for `parallax_dolly` / `frame_break_pop` (default `2400`). */
  durationMs?: number;
  /** Optional 1-shot kinetic SFX text stamp (e.g. `"轰——！！"` / `"咔哒"`). */
  sfxStampText?: string | null;
  /** Changing this value cleanly replays the one-way glide / one-shot impact impulse. */
  triggerKey?: number | string;
  /** Enables silky interactive cursor 2.5D depth parallax in Reader/Canvas (default `true`). */
  interactiveParallax?: boolean;
  /** Shows discreet hover-only replay micro-trigger on `kinetic_impact` / `frame_break_pop` (default `true`). */
  showReplayTrigger?: boolean;
  /** Applies subtle optical background softness on `parallax_dolly` when split layers exist (default `true`). */
  softDepthBg?: boolean;
  /** Optional diagonal/irregular polygon vertices `[[x, y], ...]` (panel-local `0..1`, or page-normalized when `bboxNorm` is also provided). Clips BG + Mid-VFX + Glow while leaving safe `frame_break_pop` FG unclipped! */
  polygonNorm?: number[][] | null;
  /** Optional page-normalized `[x, y, w, h]` bbox used to convert page-space `polygonNorm` vertices into panel-local coordinates automatically. */
  bboxNorm?: [number, number, number, number] | null;
  /** Anti-Guillotine Guard from `/animatic/panel-layers/{panel_id}` (`top_edge_crop_ratio <= 0.08`). When `false`, automatically downgrades `frame_break_pop` to gentle `parallax_dolly`. */
  frameBreakSafe?: boolean;
  /** Partial-Subject Split Guard from `/animatic/panel-layers/{panel_id}`. When `false`, locks FG/BG spatial delta to `0px` (never sliding a detached scalp). */
  parallaxSafe?: boolean;
  /** Optional breach direction for safe `frame_break_pop` (`'top' | 'left' | 'right'`, default `'top'`). */
  popDir?: 'top' | 'left' | 'right' | string;
  /** Optional callback fired when a one-shot impact/pop impulse starts. */
  onImpulse?: (archetype: LivingArchetype) => void;
  /** Optional Plane-3 overlays (e.g. crisp speech bubbles or reader beacons) kept 100% sharp above VFX. */
  children?: React.ReactNode;
  className?: string;
  style?: React.CSSProperties;
}

export interface LivingArchetypeMeta {
  id: LivingArchetype;
  label: string;
  shortLabel: string;
  description: string;
  accentHex: string;
  glowRgb: string;
}

export const LIVING_ARCHETYPE_CATALOG: Record<Exclude<LivingArchetype, 'static'>, LivingArchetypeMeta> = {
  parallax_dolly: {
    id: 'parallax_dolly',
    label: '2.5D 景深推镜',
    shortLabel: '景深推镜',
    description: '前景角色与补全背景分层单向缓动推进，零晃动真立体感',
    accentHex: '#6366f1',
    glowRgb: '99, 102, 241',
  },
  frame_break_pop: {
    id: 'frame_break_pop',
    label: '破格而出',
    shortLabel: '破格而出',
    description: '高光主角/出拳突破黑色漫格边框，在留白处投射立体阴影',
    accentHex: '#f59e0b',
    glowRgb: '245, 158, 11',
  },
  energy_pulse_mask: {
    id: 'energy_pulse_mask',
    label: '局部能量流光',
    shortLabel: '局部流光',
    description: '仅火焰/闪电/全息高光区柔缓呼吸，人物脸部与线条纹丝不动',
    accentHex: '#22d3ee',
    glowRgb: '34, 211, 238',
  },
  atmosphere_depth: {
    id: 'atmosphere_depth',
    label: '景深氛围穿插',
    shortLabel: '景深氛围',
    description: '雨丝/火星/落樱严格穿行于前景角色背后，绝不糊脸',
    accentHex: '#0ea5e9',
    glowRgb: '14, 165, 233',
  },
  kinetic_impact: {
    id: 'kinetic_impact',
    label: '一击震撼演出',
    shortLabel: '一击震撼',
    description: '140ms 单次受击阻尼回弹 + 拟声词炸裂定格，绝不循环乱晃',
    accentHex: '#f43f5e',
    glowRgb: '244, 63, 94',
  },
  gflow_ai_living: {
    id: 'gflow_ai_living',
    label: '云端 AI 活画格',
    shortLabel: 'AI 活画格',
    description: '0 本地显存云端锁定机位真动态（发丝/披风/火焰平滑循环）',
    accentHex: '#10b981',
    glowRgb: '16, 185, 129',
  },
};

/**
 * Normalizes both new Milestone 8 spatial archetypes and legacy living_fx presets cleanly.
 */
export function normalizeLivingArchetype(raw: string | null | undefined): LivingArchetype {
  const key = (raw || '').trim().toLowerCase();
  switch (key) {
    case 'parallax_dolly':
    case 'breathe':
      return 'parallax_dolly';
    case 'frame_break_pop':
    case 'pop_out':
      return 'frame_break_pop';
    case 'energy_pulse_mask':
    case 'neon_flicker':
      return 'energy_pulse_mask';
    case 'atmosphere_depth':
    case 'sunset_shimmer':
    case 'rain_drift':
    case 'sakura_snow':
      return 'atmosphere_depth';
    case 'kinetic_impact':
    case 'speed_pulse':
      return 'kinetic_impact';
    case 'gflow_ai_living':
    case 'gflow_video':
      return 'gflow_ai_living';
    case 'static':
    case '':
    default:
      return 'static';
  }
}

export function inferAtmosphereKind(
  atmosphere: string | undefined,
  rawArchetype: string | undefined,
): AtmosphereVfxKind {
  const hint = `${atmosphere || ''} ${rawArchetype || ''}`.toLowerCase();
  if (hint.includes('rain')) return 'rain';
  if (hint.includes('ember') || hint.includes('fire') || hint.includes('flame')) return 'embers';
  if (hint.includes('sakura') || hint.includes('petal') || hint.includes('snow')) return 'sakura';
  if (hint.includes('ash')) return 'ash';
  return 'sunset';
}

interface MidParticle {
  x: number; // 0..1
  y: number; // 0..1
  vx: number;
  vy: number;
  size: number;
  alpha: number;
  phase: number;
  tilt: number;
}

function seededRand(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function buildMidParticles(kind: AtmosphereVfxKind, count: number): MidParticle[] {
  const rand = seededRand(kind.charCodeAt(0) * 9973 + count * 31);
  const items: MidParticle[] = [];
  for (let i = 0; i < count; i += 1) {
    if (kind === 'rain') {
      items.push({
        x: rand(),
        y: rand(),
        vx: -0.0042 - rand() * 0.0022,
        vy: 0.022 + rand() * 0.014,
        size: 14 + rand() * 18,
        alpha: 0.22 + rand() * 0.28,
        phase: rand() * Math.PI * 2,
        tilt: -0.22,
      });
    } else if (kind === 'embers') {
      items.push({
        x: rand(),
        y: rand(),
        vx: (rand() - 0.35) * 0.0018,
        vy: -(0.0032 + rand() * 0.0046),
        size: 1.8 + rand() * 3.2,
        alpha: 0.38 + rand() * 0.44,
        phase: rand() * Math.PI * 2,
        tilt: 0,
      });
    } else if (kind === 'sakura' || kind === 'ash') {
      items.push({
        x: rand(),
        y: rand(),
        vx: 0.0012 + rand() * 0.0018,
        vy: 0.0018 + rand() * 0.0026,
        size: kind === 'sakura' ? 3.2 + rand() * 3.4 : 1.6 + rand() * 2.4,
        alpha: 0.34 + rand() * 0.42,
        phase: rand() * Math.PI * 2,
        tilt: rand() * Math.PI,
      });
    } else {
      // sunset warm volumetric motes
      items.push({
        x: rand(),
        y: rand(),
        vx: (rand() - 0.5) * 0.0007,
        vy: -(0.0008 + rand() * 0.0013),
        size: 2.4 + rand() * 5.2,
        alpha: 0.22 + rand() * 0.34,
        phase: rand() * Math.PI * 2,
        tilt: 0,
      });
    }
  }
  return items;
}

/** Monotonic cubic ease-out `u(t) = 1 - (1 - p)^3` — strictly ONE-WAY, ZERO oscillating bounce! */
function easeOutCubic(p: number): number {
  const c = Math.max(0, Math.min(1, p));
  const inv = 1 - c;
  return 1 - inv * inv * inv;
}

/**
 * Converts polygon vertices `[[x, y], ...]` (panel-local `0..1`, or page-normalized when `bboxNorm`
 * is provided) into a CSS `polygon(...)` string, returning `undefined` for trivial full rectangles.
 */
function buildPolygonClipPath(
  polygonNorm?: number[][] | null,
  bboxNorm?: [number, number, number, number] | null,
): string | undefined {
  if (!polygonNorm || polygonNorm.length < 3) return undefined;

  const hasBbox =
    Array.isArray(bboxNorm) &&
    bboxNorm.length === 4 &&
    Number.isFinite(bboxNorm[2]) &&
    Number.isFinite(bboxNorm[3]) &&
    bboxNorm[2] > 1e-4 &&
    bboxNorm[3] > 1e-4;

  const pts: [number, number][] = [];
  for (const raw of polygonNorm) {
    if (!Array.isArray(raw) || raw.length < 2) continue;
    const vx = Number(raw[0]);
    const vy = Number(raw[1]);
    if (!Number.isFinite(vx) || !Number.isFinite(vy)) continue;

    const lx = hasBbox ? (vx - bboxNorm[0]) / bboxNorm[2] : vx;
    const ly = hasBbox ? (vy - bboxNorm[1]) / bboxNorm[3] : vy;
    const clampedX = Math.max(0, Math.min(1, lx));
    const clampedY = Math.max(0, Math.min(1, ly));
    pts.push([clampedX, clampedY]);
  }

  if (pts.length < 3) return undefined;

  // Skip trivial axis-aligned full rectangle (0,0)-(1,0)-(1,1)-(0,1)
  if (pts.length === 4) {
    const isCorner = (x: number, y: number) =>
      (x < 0.005 || x > 0.995) && (y < 0.005 || y > 0.995);
    if (pts.every(([x, y]) => isCorner(x, y))) {
      return undefined;
    }
  }

  const parts = pts.map(([x, y]) => `${(x * 100).toFixed(2)}% ${(y * 100).toFixed(2)}%`);
  return `polygon(${parts.join(', ')})`;
}

/**
 * LivingPanelStage — Milestone 8 True 2.5D 4-Plane Dynamic Manga Renderer.
 *
 * Strictly obeys the Anti-Jitter Cinematography Ruleset (`#234`, `#235`, `#237`):
 * - ZERO oscillating zoompan wobble, ZERO continuous looping shake, ZERO margin layout reflow!
 * - Strict 4-Plane Z-Sandwich:
 *   - `Plane 0 (BG)`: Hole-filled `bg.png` clipped to panel border, smooth monotonic ease-out drift.
 *   - `Plane 1 (Mid-VFX)`: Atmospheric rain/embers/sunrays/petals rendered STRICTLY BEHIND `fg.png`.
 *   - `Plane 2 (FG Cutout)`: Independent RGBA character `fg.png` with counter-parallax + interactive
 *     cursor 2.5D parallax; in `frame_break_pop` escapes `overflow: visible` past the black manga
 *     panel border with volumetric drop-shadow cast onto the white gutter!
 *   - `Plane 3 (Emissive Glow + 1-Shot Impact + Crisp Bubbles)`: Masked `glow_mask.png` screen bloom
 *     (faces & ink 100% motionless) + 140ms critically-damped 1-shot impact & elastic SFX stamp!
 */
export const LivingPanelStage: React.FC<LivingPanelStageProps> = ({
  panelId,
  archetype,
  atmosphere,
  layers,
  clipUrl = null,
  active = true,
  intensity = 0.72,
  durationMs = 2400,
  sfxStampText = null,
  triggerKey = 0,
  interactiveParallax = true,
  showReplayTrigger = true,
  softDepthBg = true,
  polygonNorm = null,
  bboxNorm = null,
  frameBreakSafe = true,
  parallaxSafe = true,
  popDir = 'top',
  onImpulse,
  children,
  className = '',
  style,
}) => {
  const requestedArchetype = normalizeLivingArchetype(archetype);
  const frameBreakDowngraded = requestedArchetype === 'frame_break_pop' && frameBreakSafe === false;
  const resolvedArchetype: LivingArchetype = frameBreakDowngraded
    ? 'parallax_dolly'
    : requestedArchetype;
  const resolvedAtmosphere = inferAtmosphereKind(atmosphere, archetype);
  const parallaxLocked = parallaxSafe === false;
  const resolvedPopDir: 'top' | 'left' | 'right' =
    popDir === 'left' || popDir === 'right' ? popDir : 'top';

  const polygonClipPath = useMemo(
    () => buildPolygonClipPath(polygonNorm, bboxNorm),
    [polygonNorm, bboxNorm],
  );

  const rootRef = useRef<HTMLDivElement | null>(null);
  const bgLayerRef = useRef<HTMLDivElement | null>(null);
  const fgLayerRef = useRef<HTMLDivElement | null>(null);
  const glowLayerRef = useRef<HTMLDivElement | null>(null);
  const flashLayerRef = useRef<HTMLDivElement | null>(null);
  const sfxStampRef = useRef<HTMLDivElement | null>(null);
  const midCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  const [bgFailed, setBgFailed] = useState(false);
  const [fgFailed, setFgFailed] = useState(false);
  const [glowFailed, setGlowFailed] = useState(false);
  const [replayNonce, setReplayNonce] = useState(0);
  const [videoReady, setVideoReady] = useState(false);

  // Reset image error guards when layer URLs update
  useEffect(() => {
    setBgFailed(false);
  }, [layers.bgUrl, layers.panelUrl]);
  useEffect(() => {
    setFgFailed(false);
  }, [layers.fgUrl]);
  useEffect(() => {
    setGlowFailed(false);
  }, [layers.glowMaskUrl]);
  useEffect(() => {
    setVideoReady(false);
  }, [clipUrl]);

  const effectiveBgUrl = (!bgFailed && layers.bgUrl) || layers.panelUrl || null;
  const hasFgCutout = Boolean(layers.fgUrl) && !fgFailed;
  const hasGlowMask = Boolean(layers.glowMaskUrl) && !glowFailed;
  const isFrameBreak =
    resolvedArchetype === 'frame_break_pop' && hasFgCutout && !parallaxLocked;
  const showMidCanvas =
    resolvedArchetype === 'atmosphere_depth' ||
    (resolvedArchetype === 'frame_break_pop' && hasFgCutout && !parallaxLocked) ||
    (resolvedArchetype === 'parallax_dolly' && ((hasFgCutout && !parallaxLocked) || Boolean(atmosphere)));

  // Keep dynamic props accessible inside the 60fps RAF loop with zero restarts on minor updates
  const cfgRef = useRef({
    archetype: resolvedArchetype,
    atmosphere: resolvedAtmosphere,
    active,
    intensity: Math.max(0.2, Math.min(1, Number.isFinite(intensity) ? intensity : 0.72)),
    durationSec: Math.max(0.8, durationMs / 1000),
    hasFgCutout,
    hasGlowMask,
    interactiveParallax: interactiveParallax && !parallaxLocked,
    parallaxLocked,
    popDir: resolvedPopDir,
    onImpulse,
  });
  cfgRef.current = {
    archetype: resolvedArchetype,
    atmosphere: resolvedAtmosphere,
    active,
    intensity: Math.max(0.2, Math.min(1, Number.isFinite(intensity) ? intensity : 0.72)),
    durationSec: Math.max(0.8, durationMs / 1000),
    hasFgCutout,
    hasGlowMask,
    interactiveParallax: interactiveParallax && !parallaxLocked,
    parallaxLocked,
    popDir: resolvedPopDir,
    onImpulse,
  };

  // Interactive cursor 2.5D parallax coordinates (-1..1), updated passively with zero React rerenders
  const mouseTargetRef = useRef({ x: 0, y: 0 });
  const mouseSmoothRef = useRef({ x: 0, y: 0 });

  const handleReplayClick = useCallback(
    (e: React.MouseEvent<HTMLButtonElement>) => {
      e.stopPropagation();
      playGlassTick(1.12);
      setReplayNonce((n) => n + 1);
    },
    [],
  );

  // Seamless `<video>` crossfade loop envelope for `gflow_ai_living`
  useEffect(() => {
    const vid = videoRef.current;
    if (!vid || resolvedArchetype !== 'gflow_ai_living' || !clipUrl) return;
    const reducedMotion =
      typeof window !== 'undefined' &&
      (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false);

    if (!active || reducedMotion) {
      vid.pause();
      return;
    }

    const onTimeUpdate = () => {
      const dur = vid.duration;
      if (!Number.isFinite(dur) || dur <= 0.8) return;
      const cur = vid.currentTime;
      const fade = 0.35;
      let op = 1;
      if (cur < fade) op = cur / fade;
      else if (dur - cur < fade) op = Math.max(0.15, (dur - cur) / fade);
      vid.style.opacity = op.toFixed(3);
    };

    vid.addEventListener('timeupdate', onTimeUpdate);
    void vid.play().catch(() => {
      // Silently ignore autoplay lock if triggered before user gesture
    });

    return () => {
      vid.removeEventListener('timeupdate', onTimeUpdate);
      vid.pause();
    };
  }, [resolvedArchetype, clipUrl, active, triggerKey, replayNonce]);

  // Master 60fps Anti-Jitter 4-Plane Choreography & Plane-1 Mid-VFX Engine
  useEffect(() => {
    if (typeof window === 'undefined') return;
    const rootEl = rootRef.current;
    if (!rootEl) return;

    const reducedMotionQuery = window.matchMedia?.('(prefers-reduced-motion: reduce)') ?? null;
    let isReducedMotion = reducedMotionQuery?.matches ?? false;
    let isHidden = typeof document !== 'undefined' ? document.hidden : false;

    const particles = showMidCanvas
      ? buildMidParticles(
          resolvedAtmosphere,
          resolvedAtmosphere === 'rain' ? 38 : resolvedAtmosphere === 'embers' ? 26 : 22,
        )
      : [];

    let rafId: number | null = null;
    let startTs = 0;
    let lastTs = 0;
    let elapsedSec = 0;
    let impulseNotified = false;
    let canvasW = 1;
    let canvasH = 1;

    const syncCanvasSize = () => {
      const c = midCanvasRef.current;
      if (!c) return;
      const rect = rootEl.getBoundingClientRect();
      canvasW = Math.max(1, Math.floor(rect.width));
      canvasH = Math.max(1, Math.floor(rect.height));
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      c.width = Math.floor(canvasW * dpr);
      c.height = Math.floor(canvasH * dpr);
      const ctx = c.getContext('2d', { alpha: true });
      ctx?.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    syncCanvasSize();

    const drawMidVfx = (dtSec: number, simSec: number) => {
      const c = midCanvasRef.current;
      if (!c || !showMidCanvas) return;
      const ctx = c.getContext('2d', { alpha: true });
      if (!ctx) return;

      const { intensity: amp, atmosphere: atm, archetype: arch } = cfgRef.current;
      ctx.clearRect(0, 0, canvasW, canvasH);
      if (!cfgRef.current.active && isReducedMotion) return;

      const mx = mouseSmoothRef.current.x;
      const my = mouseSmoothRef.current.y;

    // Subtle behind-character volumetric depth rim light for sunset / frame_break_pop / parallax_dolly
      if (atm === 'sunset' || arch === 'frame_break_pop' || arch === 'parallax_dolly') {
        ctx.save();
        const beamGrad = ctx.createLinearGradient(0, 0, canvasW * 0.85, canvasH * 0.9);
        const beamAlpha =
          (arch === 'parallax_dolly' ? 0.11 : arch === 'frame_break_pop' ? 0.16 : 0.2) * amp;
        beamGrad.addColorStop(
          0,
          arch === 'parallax_dolly'
            ? `rgba(199, 210, 254, ${beamAlpha.toFixed(3)})`
            : `rgba(253, 224, 71, ${beamAlpha.toFixed(3)})`,
        );
        beamGrad.addColorStop(
          0.45,
          arch === 'parallax_dolly'
            ? `rgba(129, 140, 248, ${(beamAlpha * 0.45).toFixed(3)})`
            : `rgba(251, 146, 60, ${(beamAlpha * 0.52).toFixed(3)})`,
        );
        beamGrad.addColorStop(1, 'rgba(251, 146, 60, 0)');
        ctx.fillStyle = beamGrad;
        ctx.beginPath();
        const sway = isReducedMotion ? 0 : Math.sin(simSec * 0.55) * 14;
        ctx.moveTo(canvasW * 0.08 + sway + mx * 4, 0);
        ctx.lineTo(canvasW * 0.52 + sway + mx * 4, 0);
        ctx.lineTo(canvasW * 0.92 + mx * 6, canvasH);
        ctx.lineTo(canvasW * 0.34 + mx * 6, canvasH);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }

      if (arch === 'parallax_dolly' && !atmosphere) return;
      if (arch === 'frame_break_pop' && !atmosphere) return;

      ctx.save();
      for (let i = 0; i < particles.length; i += 1) {
        const p = particles[i];
        if (!isReducedMotion && cfgRef.current.active) {
          p.x += p.vx * dtSec * 60;
          p.y += p.vy * dtSec * 60;
          if (p.x < -0.08) p.x = 1.08;
          else if (p.x > 1.08) p.x = -0.08;
          if (p.y < -0.08) p.y = 1.08;
          else if (p.y > 1.08) p.y = -0.08;
        }

        const px = p.x * canvasW + mx * 5;
        const py = p.y * canvasH + my * 4;
        const breathe = 0.65 + 0.35 * Math.sin(simSec * 1.8 + p.phase);
        const alpha = Math.min(0.88, p.alpha * breathe * (0.55 + amp * 0.55));

        if (atm === 'rain') {
          ctx.strokeStyle = `rgba(191, 233, 255, ${alpha.toFixed(3)})`;
          ctx.lineWidth = 1.15;
          ctx.lineCap = 'round';
          ctx.beginPath();
          ctx.moveTo(px, py);
          ctx.lineTo(px + p.size * p.tilt, py + p.size);
          ctx.stroke();
        } else if (atm === 'embers') {
          const g = ctx.createRadialGradient(px, py, 0, px, py, p.size * 2.1);
          g.addColorStop(0, `rgba(255, 247, 214, ${alpha.toFixed(3)})`);
          g.addColorStop(0.45, `rgba(251, 146, 60, ${(alpha * 0.82).toFixed(3)})`);
          g.addColorStop(1, 'rgba(244, 63, 94, 0)');
          ctx.fillStyle = g;
          ctx.beginPath();
          ctx.arc(px, py, p.size * 2.1, 0, Math.PI * 2);
          ctx.fill();
        } else if (atm === 'sakura' || atm === 'ash') {
          ctx.save();
          ctx.translate(px, py);
          ctx.rotate(p.tilt + (isReducedMotion ? 0 : Math.sin(simSec * 1.4 + p.phase) * 0.6));
          ctx.fillStyle =
            atm === 'sakura'
              ? `rgba(255, 216, 232, ${alpha.toFixed(3)})`
              : `rgba(226, 232, 240, ${(alpha * 0.8).toFixed(3)})`;
          ctx.beginPath();
          ctx.ellipse(0, 0, p.size, p.size * 0.52, 0, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        } else {
          // Warm sunset bokeh motes drifting behind foreground cutout
          const g = ctx.createRadialGradient(px, py, 0, px, py, p.size);
          g.addColorStop(0, `rgba(255, 250, 224, ${(alpha * 0.95).toFixed(3)})`);
          g.addColorStop(0.55, `rgba(251, 191, 36, ${(alpha * 0.55).toFixed(3)})`);
          g.addColorStop(1, 'rgba(251, 146, 60, 0)');
          ctx.fillStyle = g;
          ctx.beginPath();
          ctx.arc(px, py, p.size, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.restore();
    };

    const applyTransforms = (simSec: number, dtSec: number) => {
      const {
        archetype: arch,
        active: isActive,
        intensity: amp,
        durationSec,
        hasFgCutout: hasFg,
        hasGlowMask: hasGlow,
        interactiveParallax: allowParallax,
        parallaxLocked: lockParallax,
        popDir: activePopDir,
      } = cfgRef.current;

      // Smooth cursor 2.5D parallax damping (zero React rerenders)
      const mouseLerp = Math.min(1, dtSec * 7.5);
      if (allowParallax && !lockParallax && !isReducedMotion) {
        mouseSmoothRef.current.x += (mouseTargetRef.current.x - mouseSmoothRef.current.x) * mouseLerp;
        mouseSmoothRef.current.y += (mouseTargetRef.current.y - mouseSmoothRef.current.y) * mouseLerp;
      } else {
        mouseSmoothRef.current.x = 0;
        mouseSmoothRef.current.y = 0;
      }

      const mx = mouseSmoothRef.current.x;
      const my = mouseSmoothRef.current.y;

      const bgEl = bgLayerRef.current;
      const fgEl = fgLayerRef.current;
      const glowEl = glowLayerRef.current;
      const flashEl = flashLayerRef.current;
      const stampEl = sfxStampRef.current;

      // Monotonic one-way ease-out `u ∈ [0, 1]` (settles cleanly at 1.0 and HOLDS — ZERO reversal!)
      const u = isReducedMotion ? 1 : isActive ? easeOutCubic(simSec / durationSec) : 0;

      // Default neutral poses (when parallaxLocked, keep BG & FG strictly locked at 0px / scale 1.0)
      let bgScale = hasFg && !lockParallax ? 1.06 : 1.0;
      let bgTxPx = 0;
      let bgTyPx = 0;
      let fgScale = 1.0;
      let fgTxPx = 0;
      let fgTyPx = 0;
      let fgShadowOpacity = 0;

      if (lockParallax) {
        // Anti-Detached-Scalp Guard: lock FG/BG spatial delta strictly to 0px!
        bgScale = 1.0;
        fgScale = 1.0;
        bgTxPx = 0;
        bgTyPx = 0;
        fgTxPx = 0;
        fgTyPx = 0;
      } else if (arch === 'parallax_dolly') {
        if (hasFg) {
          // True 2.5D counter-parallax: BG drifts gently back-left, FG glides forward-right!
          bgScale = 1.06 + 0.025 * amp * u;
          bgTxPx = -canvasW * 0.011 * amp * u - mx * 3.5;
          bgTyPx = -my * 2.2;

          fgScale = 1.0 + 0.056 * amp * u;
          fgTxPx = canvasW * 0.017 * amp * u + mx * 6.5;
          fgTyPx = -canvasH * 0.008 * amp * u + my * 4.0;
        } else {
          // Graceful single-layer fallback: subtle one-way push (zero oscillating wobble!)
          bgScale = 1.0 + 0.032 * amp * u;
          bgTxPx = -mx * 2.5;
          bgTyPx = -my * 1.8;
        }
      } else if (arch === 'frame_break_pop') {
        if (hasFg) {
          // BG recedes subtly inside the clipped frame while FG bursts OUT past the border!
          bgScale = 1.075 - 0.022 * amp * u;
          bgTxPx = -mx * 3.5;
          bgTyPx = -my * 2.2;

          fgScale = 1.0 + 0.078 * amp * u;
          if (activePopDir === 'left') {
            fgTxPx = -Math.min(18, Math.max(8, canvasW * 0.036)) * amp * u + mx * 7.5;
            fgTyPx = -canvasH * 0.008 * amp * u + my * 4.5;
          } else if (activePopDir === 'right') {
            fgTxPx = Math.min(18, Math.max(8, canvasW * 0.036)) * amp * u + mx * 7.5;
            fgTyPx = -canvasH * 0.008 * amp * u + my * 4.5;
          } else {
            fgTxPx = canvasW * 0.008 * amp * u + mx * 7.5;
            fgTyPx = -Math.min(18, Math.max(8, canvasH * 0.036)) * amp * u + my * 4.5;
          }
          fgShadowOpacity = u;
        } else {
          bgScale = 1.0 + 0.04 * amp * u;
        }
      } else if (arch === 'atmosphere_depth') {
        // Character stays crisp & steady (gentle interactive 2.5D mouse depth only); Plane-1 VFX flows BEHIND FG!
        bgScale = hasFg ? 1.06 + 0.014 * amp * u : 1.0;
        bgTxPx = -mx * 3.0;
        bgTyPx = -my * 2.0;
        fgScale = 1.0 + 0.012 * amp * u;
        fgTxPx = mx * 5.0;
        fgTyPx = my * 3.0;
      } else if (arch === 'energy_pulse_mask') {
        // LAW 1 & Gate 5: 0.0px spatial movement — faces & ink stay 100.0% motionless!
        bgScale = 1.0;
        fgScale = 1.0;
      } else if (arch === 'kinetic_impact') {
        // LAW 1 & Gate 6: STRICTLY ONE-SHOT 140ms critically damped impulse, then 100% DEAD-STILL (0px) for t > 0.18s!
        if (!isReducedMotion && isActive && simSec < 0.18) {
          const decay = Math.exp(-20 * simSec);
          const osc = Math.sin(44 * simSec);
          const maxPx = 6.0 * amp;
          bgTxPx = maxPx * decay * osc;
          bgTyPx = maxPx * 0.45 * decay * Math.cos(44 * simSec);
          bgScale = hasFg ? 1.06 + 0.025 * decay : 1.02 + 0.022 * decay;

          fgTxPx = bgTxPx * 1.25;
          fgTyPx = bgTyPx * 1.25;
          fgScale = 1.0 + 0.048 * decay;
        } else {
          bgScale = hasFg ? 1.06 : 1.0;
          fgScale = 1.0;
        }
      }

      if (bgEl) {
        bgEl.style.transform = `translate3d(${bgTxPx.toFixed(2)}px, ${bgTyPx.toFixed(2)}px, 0) scale(${bgScale.toFixed(4)})`;
      }
    if (fgEl) {
        fgEl.style.transform = `translate3d(${fgTxPx.toFixed(2)}px, ${fgTyPx.toFixed(2)}px, 0) scale(${fgScale.toFixed(4)})`;
        if (arch === 'frame_break_pop' && hasFg && !lockParallax) {
          const shAlpha = (0.44 * fgShadowOpacity).toFixed(3);
          fgEl.style.filter = `drop-shadow(4px 9px 14px rgba(0, 0, 0, ${shAlpha}))`;
        } else {
          fgEl.style.filter = 'none';
        }
      }

      // Plane 3A: Localized Luminance-Masked Glow (`glow_mask.png`)
      if (glowEl && hasGlow) {
        if (arch === 'energy_pulse_mask') {
          // Smooth 3.2s optical luminance breathing strictly on emissive masked regions
          const wave = isReducedMotion ? 0.55 : 0.5 - 0.5 * Math.cos((simSec * Math.PI * 2) / 3.2);
          const op = isActive ? (0.08 + wave * 0.48) * amp : 0.06;
          glowEl.style.opacity = op.toFixed(3);
        } else if (arch === 'frame_break_pop' || arch === 'kinetic_impact') {
          // Crisp single-shot rim gleam settling gently
          const gleam = !isActive
            ? 0
            : isReducedMotion
              ? 0.24 * amp
              : (0.14 + 0.36 * Math.exp(-3.2 * simSec)) * amp;
          glowEl.style.opacity = gleam.toFixed(3);
        } else {
          const subtle = isReducedMotion ? 0.16 : 0.12 + 0.16 * (0.5 - 0.5 * Math.cos((simSec * Math.PI * 2) / 4.2));
          glowEl.style.opacity = (isActive ? subtle * amp : 0).toFixed(3);
        }
      }

      // Plane 3B: One-Shot Impact Flash (0–65ms ONLY on `kinetic_impact`, NEVER loops!)
      if (flashEl) {
        if (arch === 'kinetic_impact' && isActive && !isReducedMotion && simSec < 0.075) {
          const flashOp = 0.22 * amp * Math.exp(-38 * simSec);
          flashEl.style.opacity = flashOp.toFixed(3);
        } else {
          flashEl.style.opacity = '0';
        }
      }

      // Plane 3C: One-Shot Elastic Kinetic SFX Stamp (`140ms` slam -> rock-steady hold)
      if (stampEl) {
        if (
          (arch === 'kinetic_impact' || arch === 'frame_break_pop') &&
          isActive &&
          sfxStampText
        ) {
          const p = isReducedMotion ? 1 : Math.min(1, simSec / 0.14);
          const ease = easeOutCubic(p);
          const scale = 1.46 - 0.46 * ease;
          stampEl.style.opacity = Math.min(1, p * 2.2).toFixed(3);
          stampEl.style.transform = `translate3d(0, 0, 0) scale(${scale.toFixed(3)}) rotate(-4deg)`;
        } else {
          stampEl.style.opacity = '0';
        }
      }
    };

    const stopLoop = () => {
      if (rafId !== null) {
        window.cancelAnimationFrame(rafId);
        rafId = null;
      }
    };

    const tick = (ts: number) => {
      if (isHidden) {
        rafId = null;
        return;
      }
      if (startTs === 0) {
        startTs = ts;
        lastTs = ts;
      }
      const dtSec = Math.min(0.05, Math.max(0.001, (ts - lastTs) / 1000));
      lastTs = ts;
      elapsedSec = (ts - startTs) / 1000;

      if (
        !impulseNotified &&
        cfgRef.current.active &&
        (cfgRef.current.archetype === 'kinetic_impact' ||
          cfgRef.current.archetype === 'frame_break_pop')
      ) {
        impulseNotified = true;
        cfgRef.current.onImpulse?.(cfgRef.current.archetype);
      }

      applyTransforms(elapsedSec, dtSec);
      drawMidVfx(dtSec, elapsedSec);

      // Keep running smoothly when continuous VFX/glow/parallax or glide is active
      const needsContinuous =
        !isReducedMotion &&
        (showMidCanvas ||
          (cfgRef.current.archetype === 'energy_pulse_mask' && cfgRef.current.hasGlowMask) ||
          elapsedSec < cfgRef.current.durationSec + 0.35 ||
          Math.abs(mouseTargetRef.current.x - mouseSmoothRef.current.x) > 0.004 ||
          Math.abs(mouseTargetRef.current.y - mouseSmoothRef.current.y) > 0.004);

      if (needsContinuous) {
        rafId = window.requestAnimationFrame(tick);
      } else {
        rafId = null;
      }
    };

    const kickLoop = () => {
      if (isHidden) return;
      if (isReducedMotion) {
        applyTransforms(cfgRef.current.durationSec, 0.016);
        drawMidVfx(0.016, 0);
        return;
      }
      if (rafId === null) {
        lastTs = 0;
        rafId = window.requestAnimationFrame(tick);
      }
    };

    // Start fresh choreography cycle
    startTs = 0;
    lastTs = 0;
    elapsedSec = 0;
    impulseNotified = false;
    kickLoop();

    // Window pointer listener for interactive 2.5D cursor parallax (works even inside pointer-events-none overlays!)
    const onWindowPointerMove = (e: PointerEvent) => {
      if (!cfgRef.current.interactiveParallax || !cfgRef.current.active || isReducedMotion || isHidden) {
        return;
      }
      const rect = rootEl.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const padX = rect.width * 0.25;
      const padY = rect.height * 0.25;
      const inside =
        e.clientX >= rect.left - padX &&
        e.clientX <= rect.right + padX &&
        e.clientY >= rect.top - padY &&
        e.clientY <= rect.bottom + padY;

      if (inside) {
        const nx = ((e.clientX - rect.left) / rect.width - 0.5) * 2;
        const ny = ((e.clientY - rect.top) / rect.height - 0.5) * 2;
        mouseTargetRef.current.x = Math.max(-1, Math.min(1, nx));
        mouseTargetRef.current.y = Math.max(-1, Math.min(1, ny));
        kickLoop();
      } else if (mouseTargetRef.current.x !== 0 || mouseTargetRef.current.y !== 0) {
        mouseTargetRef.current.x = 0;
        mouseTargetRef.current.y = 0;
        kickLoop();
      }
    };

    const onDocumentPointerLeave = () => {
      mouseTargetRef.current.x = 0;
      mouseTargetRef.current.y = 0;
      kickLoop();
    };

    const onVisibilityChange = () => {
      isHidden = document.hidden;
      if (isHidden) stopLoop();
      else kickLoop();
    };

    const onReducedMotionChange = (ev: MediaQueryListEvent) => {
      isReducedMotion = ev.matches;
      stopLoop();
      kickLoop();
    };

    const ro =
      typeof ResizeObserver !== 'undefined'
        ? new ResizeObserver(() => {
            syncCanvasSize();
            if (isReducedMotion) {
              applyTransforms(cfgRef.current.durationSec, 0.016);
              drawMidVfx(0.016, 0);
            }
          })
        : null;
    ro?.observe(rootEl);

    window.addEventListener('pointermove', onWindowPointerMove, { passive: true });
    document.addEventListener('pointerleave', onDocumentPointerLeave);
    document.addEventListener('visibilitychange', onVisibilityChange);
    reducedMotionQuery?.addEventListener?.('change', onReducedMotionChange);

    return () => {
      stopLoop();
      ro?.disconnect();
      window.removeEventListener('pointermove', onWindowPointerMove);
      document.removeEventListener('pointerleave', onDocumentPointerLeave);
      document.removeEventListener('visibilitychange', onVisibilityChange);
      reducedMotionQuery?.removeEventListener?.('change', onReducedMotionChange);
    };
  }, [
    resolvedArchetype,
    resolvedAtmosphere,
    atmosphere,
    active,
    hasFgCutout,
    hasGlowMask,
    showMidCanvas,
    sfxStampText,
    parallaxLocked,
    resolvedPopDir,
    triggerKey,
    replayNonce,
  ]);

  const canReplay =
    showReplayTrigger &&
    active &&
    !parallaxLocked &&
    (resolvedArchetype === 'kinetic_impact' ||
      resolvedArchetype === 'frame_break_pop' ||
      resolvedArchetype === 'parallax_dolly');

  return (
    <div
      ref={rootRef}
      data-testid={`living-panel-stage-${panelId}`}
      data-archetype={resolvedArchetype}
      data-requested-archetype={requestedArchetype}
      data-has-layers={hasFgCutout ? '1' : '0'}
      data-frame-break={isFrameBreak ? '1' : '0'}
      data-frame-break-downgraded={frameBreakDowngraded ? '1' : '0'}
      data-parallax-locked={parallaxLocked ? '1' : '0'}
      data-polygon-clipped={polygonClipPath ? '1' : '0'}
      data-active={active ? '1' : '0'}
      className={`group relative select-none ${
        isFrameBreak ? 'overflow-visible z-20' : 'overflow-hidden'
      } ${className}`}
      style={style}
    >
      {/* Clipped Inner Manga Frame Container (clips Plane 0 BG, Plane 1 Mid-VFX & Plane 3 Glow to polygon_norm when provided) */}
      <div
        data-testid={`living-panel-frame-${panelId}`}
        className="absolute inset-0 overflow-hidden rounded-[inherit]"
        style={
          polygonClipPath
            ? {
                clipPath: polygonClipPath,
                WebkitClipPath: polygonClipPath,
              }
            : undefined
        }
      >
        {resolvedArchetype === 'gflow_ai_living' && clipUrl ? (
          /* Seamless Cloud AI Living Video Plane (0 local GPU VRAM) */
          <>
            {effectiveBgUrl && (
              <img
                src={effectiveBgUrl}
                alt=""
                draggable={false}
                className="absolute inset-0 w-full h-full object-cover pointer-events-none"
              />
            )}
            <video
              ref={videoRef}
              src={clipUrl}
              poster={effectiveBgUrl ?? undefined}
              muted
              loop
              playsInline
              onLoadedData={() => setVideoReady(true)}
              className={`absolute inset-0 w-full h-full object-cover transition-opacity duration-300 pointer-events-none ${
                videoReady ? 'opacity-100' : 'opacity-0'
              }`}
            />
          </>
        ) : (
          <>
            {/* PLANE 0 (z=0): Hole-Filled Clean Background Layer (`bg.png`) */}
            {effectiveBgUrl && (
              <div
                ref={bgLayerRef}
                data-plane="bg"
                className="pointer-events-none absolute inset-0 z-[0]"
                style={{
                  willChange: active ? 'transform' : 'auto',
                  filter:
                    softDepthBg &&
                    hasFgCutout &&
                    resolvedArchetype === 'parallax_dolly'
                      ? 'blur(0.65px)'
                      : undefined,
                }}
              >
                <img
                  src={effectiveBgUrl}
                  alt=""
                  draggable={false}
                  onError={() => setBgFailed(true)}
                  className="w-full h-full object-cover block"
                />
              </div>
            )}

            {/* PLANE 1 (z=1): Mid-VFX Layer — STRICTLY BEHIND Foreground Character Cutout! */}
            {showMidCanvas && (
              <canvas
                ref={midCanvasRef}
                data-plane="mid-vfx"
                aria-hidden="true"
                className="pointer-events-none absolute inset-0 w-full h-full block z-[1]"
              />
            )}

            {/* PLANE 2 (clipped path when NOT frame_break_pop): Independent RGBA Foreground Cutout */}
            {hasFgCutout && !isFrameBreak && layers.fgUrl && (
              <div
                ref={fgLayerRef}
                data-plane="fg"
                className="pointer-events-none absolute inset-0 z-[2]"
                style={{
                  willChange: active ? 'transform' : 'auto',
                }}
              >
                <img
                  src={layers.fgUrl}
                  alt=""
                  draggable={false}
                  onError={() => setFgFailed(true)}
                  className="w-full h-full object-cover block"
                />
              </div>
            )}
          </>
        )}

        {/* PLANE 3A (z=3): Localized Luminance-Masked Emissive Glow (`glow_mask.png`, 0px face movement!) */}
        {hasGlowMask && layers.glowMaskUrl && resolvedArchetype !== 'gflow_ai_living' && (
          <div
            ref={glowLayerRef}
            data-plane="glow-mask"
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 z-[3]"
            style={{
              opacity: 0,
              mixBlendMode: 'screen',
            }}
          >
            <img
              src={layers.glowMaskUrl}
              alt=""
              draggable={false}
              onError={() => setGlowFailed(true)}
              className="w-full h-full object-cover block"
              style={{
                filter: 'brightness(1.32) saturate(1.28) blur(1.2px)',
              }}
            />
          </div>
        )}

        {/* PLANE 3B (z=4): One-Shot Impact Additive Flash (0-65ms ONLY, never loops!) */}
        {resolvedArchetype === 'kinetic_impact' && (
          <div
            ref={flashLayerRef}
            data-plane="impact-flash"
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 z-[4] bg-white"
            style={{
              opacity: 0,
              mixBlendMode: 'screen',
            }}
          />
        )}
      </div>

      {/* PLANE 2 (FRAME-BREAK POP-OUT PATH): Escapes Panel Border (`overflow: visible`) with Volumetric Shadow! */}
      {isFrameBreak && layers.fgUrl && (
        <div
          ref={fgLayerRef}
          data-plane="fg-frame-break"
          className="pointer-events-none absolute inset-0 z-[20]"
          style={{
            willChange: active ? 'transform' : 'auto',
          }}
        >
          <img
            src={layers.fgUrl}
            alt=""
            draggable={false}
            onError={() => setFgFailed(true)}
            className="w-full h-full object-cover block"
          />
        </div>
      )}

      {/* PLANE 3C: One-Shot Kinetic SFX Stamp (`轰——！！` / `咔哒`, slams in once & settles steady) */}
      {sfxStampText &&
        (resolvedArchetype === 'kinetic_impact' || resolvedArchetype === 'frame_break_pop') && (
          <div
            ref={sfxStampRef}
            data-plane="sfx-stamp"
            aria-hidden="true"
            className="pointer-events-none absolute top-2.5 left-3 z-[24] font-black italic tracking-wider text-white select-none"
            style={{
              opacity: 0,
              fontSize: 'clamp(14px, 2.2vw, 24px)',
              textShadow:
                '0 2px 0 #0f172a, 2px 0 0 #0f172a, -2px 0 0 #0f172a, 0 -2px 0 #0f172a, 0 6px 18px rgba(244, 63, 94, 0.72)',
              WebkitTextStroke: '1px rgba(15, 23, 42, 0.92)',
            }}
          >
            {sfxStampText}
          </div>
        )}

      {/* PLANE 3D: Caller Overlays (Crisp Bubbles / Reader Beacons — Always 100% Razor-Sharp) */}
      {children}

      {/* Hover-Only Discreet Replay Micro-Trigger (Lets Readers Re-Feel 2.5D Pop / Impact On Demand!) */}
      {canReplay && (
        <button
          type="button"
          data-testid={`living-stage-replay-${panelId}`}
          aria-label="重播此格 2.5D 动态演出"
          title="点击重播 2.5D 动态演出"
          onClick={handleReplayClick}
          className="pointer-events-auto opacity-0 group-hover:opacity-100 focus-visible:opacity-100 transition-opacity duration-200 absolute bottom-2 right-2 z-[26] h-6 px-2 rounded-full bg-slate-950/75 hover:bg-slate-900/90 border border-white/25 text-[10px] font-semibold text-white backdrop-blur-md inline-flex items-center gap-1 shadow-md cursor-pointer"
        >
          <RotateCcw className="w-2.5 h-2.5 shrink-0" />
          <span>重播演出</span>
        </button>
      )}
    </div>
  );
};
