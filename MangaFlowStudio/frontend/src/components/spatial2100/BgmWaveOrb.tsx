import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Loader2, Music2, Pause, Play, Sparkles, VolumeX } from 'lucide-react';
import type { ThemeMode } from '../../types/studio';
import { playGlassTick } from './TactileSoundEngine';

export interface BgmPresetItem {
  id: string;
  name: string;
  mood?: string;
  bpm?: number;
  duration_sec?: number;
  preview_url?: string;
  recommended_for?: string | string[];
  accent?: string;
  description?: string;
}

export interface BgmWaveOrbProps {
  /** BGM catalog from `GET /api/workbench/bgm/catalog` (falls back to built-in 6 commercial presets). */
  presets?: BgmPresetItem[];
  /** Currently selected BGM preset ID, or null/empty for no BGM. */
  selectedPresetId?: string | null;
  /** Called when the user picks a BGM preset or toggles BGM off (`null`). */
  onSelectPreset: (presetId: string | null) => void;
  /** Base URL for audio previews (default `'/api/workbench/bgm/preview'`). */
  previewBaseUrl?: string;
  /** Optional recommended preset ID highlighted with a crisp `推荐` pill. */
  recommendedPresetId?: string | null;
  /** Include a compact `无配乐` pill to clear BGM selection (default true). */
  allowNone?: boolean;
  /** Compact density for tight modals (default false). */
  compact?: boolean;
  /** Optional explicit theme override; auto-detects `data-theme` when omitted. */
  theme?: ThemeMode;
  className?: string;
}

export const DEFAULT_BGM_PRESETS: BgmPresetItem[] = [
  {
    id: 'sunset_melancholy',
    name: '暮光钢琴',
    mood: '治愈抒情',
    bpm: 78,
    duration_sec: 16,
  },
  {
    id: 'rain_noir',
    name: '雨夜微光',
    mood: '忧郁氛围',
    bpm: 72,
    duration_sec: 16,
  },
  {
    id: 'cyber_holo',
    name: '霓虹全息',
    mood: '未来科幻',
    bpm: 112,
    duration_sec: 16,
  },
  {
    id: 'shonen_impact',
    name: '燃魂决战',
    mood: '热血打斗',
    bpm: 136,
    duration_sec: 16,
  },
  {
    id: 'comedy_deadpan',
    name: '日常吐槽',
    mood: '轻快喜剧',
    bpm: 118,
    duration_sec: 16,
  },
  {
    id: 'nostalgia_box',
    name: '时光八音盒',
    mood: '温柔回忆',
    bpm: 84,
    duration_sec: 16,
  },
];

interface OrbPalette {
  c1: [number, number, number];
  c2: [number, number, number];
  hex: string;
}

const PRESET_ORB_PALETTES: Record<string, OrbPalette> = {
  sunset_melancholy: { c1: [245, 158, 11], c2: [244, 114, 182], hex: '#f59e0b' },
  rain_noir: { c1: [56, 189, 248], c2: [99, 102, 241], hex: '#0ea5e9' },
  cyber_holo: { c1: [34, 211, 238], c2: [168, 85, 247], hex: '#22d3ee' },
  shonen_impact: { c1: [244, 63, 94], c2: [251, 146, 60], hex: '#f43f5e' },
  comedy_deadpan: { c1: [16, 185, 129], c2: [250, 204, 21], hex: '#10b981' },
  nostalgia_box: { c1: [167, 139, 250], c2: [244, 114, 182], hex: '#a78bfa' },
};

const DEFAULT_ORB_PALETTE: OrbPalette = {
  c1: [99, 102, 241],
  c2: [56, 189, 248],
  hex: '#6366f1',
};

function detectTheme(override?: ThemeMode): ThemeMode {
  if (override) return override;
  if (typeof document === 'undefined') return 'dark';
  return document.documentElement.getAttribute('data-theme') === 'light' ? 'light' : 'dark';
}

function getAudioContextCtor(): typeof AudioContext | null {
  if (typeof window === 'undefined') return null;
  if (typeof AudioContext !== 'undefined') return AudioContext;
  const win = window as Window & { webkitAudioContext?: typeof AudioContext };
  return win.webkitAudioContext ?? null;
}

function resolvePreviewUrl(preset: BgmPresetItem, previewBaseUrl: string): string {
  if (preset.preview_url) {
    if (
      preset.preview_url.startsWith('http://') ||
      preset.preview_url.startsWith('https://') ||
      preset.preview_url.startsWith('/')
    ) {
      return preset.preview_url;
    }
    const base = previewBaseUrl.replace(/\/+$/, '');
    return `${base}/${preset.preview_url.replace(/^\/+/, '')}`;
  }
  const base = previewBaseUrl.replace(/\/+$/, '');
  return `${base}/${encodeURIComponent(preset.id)}`;
}

/**
 * BgmWaveOrb — Year-2100 Procedural BGM Selector & Real-Time Audio Spectrum Orb.
 *
 * Displays a glowing circular harmonic audio-wave orb driven by live WebAudio `AnalyserNode`
 * FFT spectrum rings when previewing (with smooth idle breathing when paused), paired with
 * compact frosted preset pills consuming `/api/workbench/bgm/catalog` & `/bgm/preview/{id}`.
 */
export const BgmWaveOrb: React.FC<BgmWaveOrbProps> = ({
  presets,
  selectedPresetId,
  onSelectPreset,
  previewBaseUrl = '/api/workbench/bgm/preview',
  recommendedPresetId = null,
  allowNone = true,
  compact = false,
  theme,
  className = '',
}) => {
  const catalog = useMemo(
    () => (presets && presets.length > 0 ? presets : DEFAULT_BGM_PRESETS),
    [presets],
  );

  const activePreset = useMemo(
    () => catalog.find((p) => p.id === selectedPresetId) ?? null,
    [catalog, selectedPresetId],
  );

  const [resolvedTheme, setResolvedTheme] = useState<ThemeMode>(() => detectTheme(theme));
  const [isPlaying, setIsPlaying] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [previewHint, setPreviewHint] = useState<string | null>(null);

  const mountedRef = useRef(true);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const sourceNodeRef = useRef<MediaElementAudioSourceNode | null>(null);
  const freqDataRef = useRef<Uint8Array<ArrayBuffer> | null>(null);

  const stateRef = useRef({
    isPlaying: false,
    bpm: 92,
    palette: DEFAULT_ORB_PALETTE,
    isLight: false,
  });

  const activePalette =
    (activePreset && PRESET_ORB_PALETTES[activePreset.id]) || DEFAULT_ORB_PALETTE;
  const orbSize = compact ? 64 : 76;

  stateRef.current = {
    isPlaying,
    bpm: activePreset?.bpm ?? 92,
    palette: activePalette,
    isLight: resolvedTheme === 'light',
  };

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

  const stopPreview = useCallback(() => {
    const audio = audioRef.current;
    if (audio) {
      audio.pause();
      try {
        audio.currentTime = 0;
      } catch {
        // Ignore if stream metadata not loaded
      }
    }
    setIsPlaying(false);
    setIsLoading(false);
  }, []);

  const ensureAudioGraph = useCallback((): HTMLAudioElement | null => {
    if (typeof window === 'undefined') return null;

    if (!audioRef.current) {
      const audio = new Audio();
      audio.crossOrigin = 'anonymous';
      audio.loop = true;
      audio.preload = 'none';
      audio.volume = 0.65;
      audio.addEventListener('playing', () => {
        if (!mountedRef.current) return;
        setIsLoading(false);
        setIsPlaying(true);
        setPreviewHint(null);
      });
      audio.addEventListener('pause', () => {
        if (!mountedRef.current) return;
        setIsPlaying(false);
      });
      audio.addEventListener('ended', () => {
        if (!mountedRef.current) return;
        setIsPlaying(false);
      });
      audio.addEventListener('error', () => {
        if (!mountedRef.current) return;
        setIsLoading(false);
        setIsPlaying(false);
        setPreviewHint('配乐音频试听暂不可用');
      });
      audioRef.current = audio;
    }

    const audio = audioRef.current;

    // Lazily attach WebAudio AnalyserNode on user gesture
    if (!audioCtxRef.current) {
      const Ctor = getAudioContextCtor();
      if (Ctor) {
        try {
          const ctx = new Ctor();
          const analyser = ctx.createAnalyser();
          analyser.fftSize = 128;
          analyser.smoothingTimeConstant = 0.8;
          const source = ctx.createMediaElementSource(audio);
          source.connect(analyser);
          analyser.connect(ctx.destination);

          audioCtxRef.current = ctx;
          analyserRef.current = analyser;
          sourceNodeRef.current = source;
          freqDataRef.current = new Uint8Array(new ArrayBuffer(analyser.frequencyBinCount));
        } catch {
          // Fallback: native HTMLAudio playback with BPM-synced visual pulse
        }
      }
    }

    if (audioCtxRef.current && audioCtxRef.current.state === 'suspended') {
      void audioCtxRef.current.resume().catch(() => {});
    }

    return audio;
  }, []);

  const startPreviewForPreset = useCallback(
    async (preset: BgmPresetItem) => {
      const audio = ensureAudioGraph();
      if (!audio) return;

      const nextUrl = resolvePreviewUrl(preset, previewBaseUrl);
      setPreviewHint(null);
      setIsLoading(true);

      try {
        if (audio.getAttribute('data-src-url') !== nextUrl) {
          audio.pause();
          audio.src = nextUrl;
          audio.setAttribute('data-src-url', nextUrl);
        }
        await audio.play();
        setIsLoading(false);
        setIsPlaying(true);
      } catch {
        setIsLoading(false);
        setIsPlaying(false);
        setPreviewHint('试听流尚未就绪');
      }
    },
    [ensureAudioGraph, previewBaseUrl],
  );

  const handleTogglePlay = () => {
    playGlassTick(isPlaying ? 0.88 : 1.12);
    if (isPlaying || isLoading) {
      stopPreview();
      return;
    }
    const target = activePreset ?? catalog[0];
    if (!target) return;
    if (!activePreset) {
      onSelectPreset(target.id);
    }
    void startPreviewForPreset(target);
  };

  const handleSelectPreset = (preset: BgmPresetItem) => {
    playGlassTick(1.04);
    setPreviewHint(null);
    onSelectPreset(preset.id);
    if (isPlaying) {
      void startPreviewForPreset(preset);
    }
  };

  const handleClearPreset = () => {
    playGlassTick(0.84);
    setPreviewHint(null);
    stopPreview();
    onSelectPreset(null);
  };

  // Stop audio cleanly if selectedPresetId becomes null externally
  useEffect(() => {
    if (!selectedPresetId && isPlaying) {
      stopPreview();
    }
  }, [selectedPresetId, isPlaying, stopPreview]);

  // Teardown audio & WebAudio graph cleanly on unmount (zero leaks!)
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      const audio = audioRef.current;
      if (audio) {
        audio.pause();
        audio.removeAttribute('src');
      }
      try {
        sourceNodeRef.current?.disconnect();
        analyserRef.current?.disconnect();
      } catch {
        // Ignore disconnect errors
      }
      if (audioCtxRef.current && audioCtxRef.current.state !== 'closed') {
        void audioCtxRef.current.close().catch(() => {});
      }
      audioRef.current = null;
      audioCtxRef.current = null;
      analyserRef.current = null;
      sourceNodeRef.current = null;
      freqDataRef.current = null;
    };
  }, []);

  // 60fps High-DPI Canvas2D Harmonic Spectrum Orb renderer
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || typeof window === 'undefined') return;
    const ctx = canvas.getContext('2d', { alpha: true });
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.floor(orbSize * dpr);
    canvas.height = Math.floor(orbSize * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const reducedMotionQuery = window.matchMedia?.('(prefers-reduced-motion: reduce)') ?? null;
    let isReducedMotion = reducedMotionQuery?.matches ?? false;
    let isHidden = typeof document !== 'undefined' ? document.hidden : false;
    let rafId: number | null = null;
    let lastTs = 0;
    let simTime = 0;

    const renderOrb = () => {
      const { isPlaying: playing, bpm, palette, isLight } = stateRef.current;
      const cx = orbSize / 2;
      const cy = orbSize / 2;
      const baseR = orbSize * 0.31;

      ctx.clearRect(0, 0, orbSize, orbSize);

      const [r1, g1, b1] = palette.c1;
      const [r2, g2, b2] = palette.c2;

      // Sample live AnalyserNode FFT bins if available & playing
      const analyser = analyserRef.current;
      const freqData = freqDataRef.current;
      let energy = 0;
      if (playing && analyser && freqData) {
        analyser.getByteFrequencyData(freqData);
        let sum = 0;
        const binCount = Math.min(32, freqData.length);
        for (let i = 0; i < binCount; i += 1) {
          sum += freqData[i];
        }
        energy = sum / (binCount * 255);
      }

      // Gentle BPM-locked harmonic pulse fallback so silent/headless playback still feels alive
      const beatPhase = (simTime * (bpm / 60)) * Math.PI * 2;
      const synthPulse = playing ? 0.24 + 0.16 * (0.5 + 0.5 * Math.sin(beatPhase)) : 0;
      const combinedEnergy = playing ? Math.max(energy, synthPulse * 0.65) : 0;

      // 1) Volumetric Ambient Core Glow
      const glowR = baseR * (playing ? 1.55 + combinedEnergy * 0.32 : 1.38 + 0.08 * Math.sin(simTime * 1.9));
      const coreGrad = ctx.createRadialGradient(cx, cy, baseR * 0.2, cx, cy, glowR);
      coreGrad.addColorStop(0, `rgba(${r1}, ${g1}, ${b1}, ${(isLight ? 0.24 : 0.34) + combinedEnergy * 0.2})`);
      coreGrad.addColorStop(0.58, `rgba(${r2}, ${g2}, ${b2}, ${(isLight ? 0.12 : 0.18) + combinedEnergy * 0.12})`);
      coreGrad.addColorStop(1, `rgba(${r2}, ${g2}, ${b2}, 0)`);
      ctx.fillStyle = coreGrad;
      ctx.beginPath();
      ctx.arc(cx, cy, glowR, 0, Math.PI * 2);
      ctx.fill();

      // 2) Live 40-Spoke Radial Audio Spectrum Ring (when playing) OR Dual Breathing Rings (when idle)
      if (playing) {
        const spokes = 40;
        for (let i = 0; i < spokes; i += 1) {
          const angle = (i / spokes) * Math.PI * 2 - Math.PI / 2 + simTime * 0.25;
          let amp = 0;
          if (freqData && freqData.length > 0) {
            const binIdx = Math.floor((i / spokes) * Math.min(36, freqData.length));
            amp = freqData[binIdx] / 255;
          }
          // Blend subtle harmonic ripple if real FFT is near zero (e.g. silent audio device)
          const harmonic =
            0.16 +
            0.18 * Math.abs(Math.sin(i * 0.65 + simTime * 4.4)) +
            0.14 * Math.abs(Math.cos(i * 0.32 - beatPhase * 0.5));
          const level = Math.max(amp, harmonic * 0.72);

          const innerR = baseR + 1.5;
          const outerR = innerR + 2.5 + level * (orbSize * 0.155);
          const mix = i / spokes;
          const sr = Math.round(r1 + (r2 - r1) * mix);
          const sg = Math.round(g1 + (g2 - g1) * mix);
          const sb = Math.round(b1 + (b2 - b1) * mix);

          ctx.strokeStyle = `rgba(${sr}, ${sg}, ${sb}, ${(0.42 + level * 0.55).toFixed(3)})`;
          ctx.lineWidth = 1.65;
          ctx.lineCap = 'round';
          ctx.beginPath();
          ctx.moveTo(cx + Math.cos(angle) * innerR, cy + Math.sin(angle) * innerR);
          ctx.lineTo(cx + Math.cos(angle) * outerR, cy + Math.sin(angle) * outerR);
          ctx.stroke();
        }
      } else {
        // Serene breathing harmonic ring
        const breathe = isReducedMotion ? 0 : Math.sin(simTime * 2.1);
        const ringR = baseR + 3.5 + breathe * 1.6;

        ctx.strokeStyle = `rgba(${r1}, ${g1}, ${b1}, ${isLight ? 0.34 : 0.42})`;
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.arc(cx, cy, ringR, 0, Math.PI * 2);
        ctx.stroke();

        // Orbiting specular lunar arc
        const arcStart = isReducedMotion ? -0.9 : simTime * 0.75;
        const arcGrad = ctx.createLinearGradient(cx - ringR, cy - ringR, cx + ringR, cy + ringR);
        arcGrad.addColorStop(0, `rgba(${r1}, ${g1}, ${b1}, 0.92)`);
        arcGrad.addColorStop(1, `rgba(${r2}, ${g2}, ${b2}, 0.85)`);
        ctx.strokeStyle = arcGrad;
        ctx.lineWidth = 2.0;
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.arc(cx, cy, ringR + 2.6, arcStart, arcStart + Math.PI * 0.68);
        ctx.stroke();
      }

      // 3) Inner Machined Glass Core Rim
      ctx.strokeStyle = isLight ? 'rgba(255, 255, 255, 0.92)' : 'rgba(255, 255, 255, 0.24)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(cx, cy, baseR, 0, Math.PI * 2);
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
      const dt = Math.min(0.05, Math.max(0.001, (ts - lastTs) / 1000));
      lastTs = ts;
      simTime += dt;
      renderOrb();
      rafId = window.requestAnimationFrame(tick);
    };

    const startOrDraw = () => {
      stopLoop();
      if (isReducedMotion) {
        renderOrb();
        return;
      }
      if (!isHidden) {
        lastTs = 0;
        rafId = window.requestAnimationFrame(tick);
      }
    };

    startOrDraw();

    const onVis = () => {
      isHidden = document.hidden;
      if (isHidden) stopLoop();
      else startOrDraw();
    };
    const onRm = (e: MediaQueryListEvent) => {
      isReducedMotion = e.matches;
      startOrDraw();
    };

    document.addEventListener('visibilitychange', onVis);
    reducedMotionQuery?.addEventListener?.('change', onRm);

    return () => {
      stopLoop();
      document.removeEventListener('visibilitychange', onVis);
      reducedMotionQuery?.removeEventListener?.('change', onRm);
    };
  }, [orbSize, resolvedTheme, selectedPresetId, isPlaying]);

  const isLight = resolvedTheme === 'light';

  return (
    <div
      data-testid="bgm-wave-orb"
      className={`rounded-2xl border backdrop-blur-xl transition-colors ${
        compact ? 'p-2.5' : 'p-3'
      } ${className}`}
      style={{
        backgroundColor: isLight ? 'rgba(255, 255, 255, 0.84)' : 'rgba(15, 20, 34, 0.82)',
        borderColor: isLight ? 'rgba(15, 23, 42, 0.10)' : 'rgba(255, 255, 255, 0.11)',
        boxShadow: isLight
          ? '0 10px 26px rgba(15, 23, 42, 0.08), inset 0 1px 0 rgba(255, 255, 255, 0.96)'
          : '0 14px 34px rgba(0, 0, 0, 0.36), inset 0 1px 0 rgba(255, 255, 255, 0.10)',
      }}
    >
      <div className="flex items-center gap-3 min-w-0">
        {/* Glowing Harmonic Spectrum Orb + Inline Play/Pause Button */}
        <div
          className="relative shrink-0 flex items-center justify-center"
          style={{ width: orbSize, height: orbSize }}
        >
          <canvas
            ref={canvasRef}
            aria-hidden="true"
            className="pointer-events-none block"
            style={{ width: orbSize, height: orbSize }}
          />
          <button
            type="button"
            data-testid="bgm-orb-play-toggle"
            aria-label={isPlaying ? '暂停 BGM 试听' : '试听当前 BGM 配乐'}
            title={
              activePreset
                ? `${isPlaying ? '暂停' : '试听'}：${activePreset.name}`
                : '试听内置无版权漫画配乐'
            }
            onClick={handleTogglePlay}
            className="absolute inset-0 m-auto rounded-full flex items-center justify-center transition-transform duration-150 active:scale-90 hover:scale-105 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400"
            style={{
              width: Math.round(orbSize * 0.56),
              height: Math.round(orbSize * 0.56),
              background: isLight
                ? 'rgba(255, 255, 255, 0.88)'
                : 'rgba(13, 18, 32, 0.84)',
              border: `1px solid ${
                isPlaying
                  ? activePalette.hex
                  : isLight
                    ? 'rgba(15, 23, 42, 0.14)'
                    : 'rgba(255, 255, 255, 0.20)'
              }`,
              boxShadow: isPlaying
                ? `0 0 16px ${activePalette.hex}66, inset 0 1px 0 rgba(255,255,255,0.3)`
                : 'inset 0 1px 0 rgba(255,255,255,0.22)',
              color: isPlaying ? activePalette.hex : 'var(--text-primary)',
            }}
          >
            {isLoading ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : isPlaying ? (
              <Pause className="w-4 h-4 fill-current" />
            ) : (
              <Play className="w-4 h-4 fill-current ml-0.5" />
            )}
          </button>
        </div>

        {/* Right Header + Frosted Preset Pills */}
        <div className="flex-1 min-w-0 space-y-2">
          <div className="flex items-center justify-between gap-2 min-w-0">
            <div className="flex items-center gap-1.5 min-w-0">
              <Music2
                className="w-3.5 h-3.5 shrink-0"
                style={{ color: activePreset ? activePalette.hex : 'var(--text-muted)' }}
              />
              <span className="text-xs font-semibold text-studio-text truncate">
                {activePreset ? activePreset.name : '内置氛围原声带'}
              </span>
              {activePreset?.mood && (
                <span className="px-1.5 py-0.5 rounded-full studio-badge-neutral text-[9.5px] shrink-0">
                  {activePreset.mood}
                </span>
              )}
              {typeof activePreset?.bpm === 'number' && (
                <span className="text-[9.5px] font-mono text-studio-muted tabular-nums shrink-0">
                  {activePreset.bpm} BPM
                </span>
              )}
            </div>

            <div className="flex items-center gap-1.5 shrink-0">
              {previewHint ? (
                <span className="text-[9.5px] text-studio-muted">{previewHint}</span>
              ) : isPlaying ? (
                <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full studio-badge-emerald text-[9.5px] font-semibold">
                  <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
                  试听中
                </span>
              ) : null}
            </div>
          </div>

          {/* Compact Frosted Preset Pills */}
          <div className="flex flex-wrap gap-1.5">
            {catalog.map((preset) => {
              const selected = selectedPresetId === preset.id;
              const isRecommended = recommendedPresetId === preset.id;
              const pal = PRESET_ORB_PALETTES[preset.id] || DEFAULT_ORB_PALETTE;
              const [r, g, b] = pal.c1;

              return (
                <button
                  key={preset.id}
                  type="button"
                  data-testid={`bgm-preset-pill-${preset.id}`}
                  data-selected={selected ? '1' : '0'}
                  onClick={() => handleSelectPreset(preset)}
                  title={`${preset.name}${preset.mood ? ` · ${preset.mood}` : ''}${
                    preset.bpm ? ` · ${preset.bpm} BPM` : ''
                  }`}
                  className="inline-flex items-center gap-1.5 px-2.5 h-7 rounded-full border text-[11px] font-medium transition-all duration-150 active:scale-[0.97]"
                  style={{
                    backgroundColor: selected
                      ? `rgba(${r}, ${g}, ${b}, ${isLight ? 0.14 : 0.22})`
                      : isLight
                        ? 'rgba(241, 245, 249, 0.85)'
                        : 'rgba(23, 29, 45, 0.72)',
                    borderColor: selected
                      ? `rgba(${r}, ${g}, ${b}, ${isLight ? 0.56 : 0.68})`
                      : isLight
                        ? 'rgba(15, 23, 42, 0.10)'
                        : 'rgba(255, 255, 255, 0.10)',
                    color: selected
                      ? isLight
                        ? '#0f172a'
                        : '#f8fafc'
                      : 'var(--text-secondary)',
                    boxShadow: selected
                      ? `0 0 12px rgba(${r}, ${g}, ${b}, ${isLight ? 0.18 : 0.28}), inset 0 1px 0 rgba(255,255,255,${
                          isLight ? 0.85 : 0.22
                        })`
                      : 'none',
                  }}
                >
                  <span
                    className="w-1.5 h-1.5 rounded-full shrink-0"
                    style={{
                      backgroundColor: pal.hex,
                      boxShadow: selected ? `0 0 8px ${pal.hex}` : 'none',
                    }}
                  />
                  <span>{preset.name}</span>
                  {isRecommended && (
                    <span className="inline-flex items-center gap-0.5 px-1 py-[1px] rounded-full text-[8.5px] font-semibold studio-badge-indigo">
                      <Sparkles className="w-2.5 h-2.5" />
                      推荐
                    </span>
                  )}
                </button>
              );
            })}

            {allowNone && (
              <button
                type="button"
                data-testid="bgm-preset-pill-none"
                data-selected={!selectedPresetId ? '1' : '0'}
                onClick={handleClearPreset}
                className="inline-flex items-center gap-1 px-2.5 h-7 rounded-full border text-[11px] font-medium transition-all duration-150 active:scale-[0.97]"
                style={{
                  backgroundColor: !selectedPresetId
                    ? isLight
                      ? 'rgba(15, 23, 42, 0.08)'
                      : 'rgba(255, 255, 255, 0.12)'
                    : 'transparent',
                  borderColor: !selectedPresetId
                    ? 'var(--border-strong)'
                    : 'var(--border)',
                  color: !selectedPresetId ? 'var(--text-primary)' : 'var(--text-muted)',
                }}
              >
                <VolumeX className="w-3 h-3" />
                <span>无配乐</span>
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
