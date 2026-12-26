import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  CloudRain,
  Cog,
  Flame,
  Loader2,
  Sparkles,
  Volume2,
  VolumeX,
  Wind,
  Zap,
} from 'lucide-react';
import type { ThemeMode } from '../../types/studio';
import { playGlassTick } from './TactileSoundEngine';

export interface ComicSfxCueItem {
  id: string;
  name: string;
  category?: string;
  duration_sec?: number;
  preview_url?: string;
  trigger_hint?: string;
  description?: string;
}

export interface SfxSoundboardCardProps {
  /** Comic SFX catalog from `GET /api/workbench/sfx/catalog` (falls back to built-in 8 commercial comic cues). */
  cues?: ComicSfxCueItem[];
  /** Whether synchronized comic SFX mixing is enabled for export (default `true`). */
  enabled?: boolean;
  /** Toggle callback for binding `enable_sfx` in Export Studio. */
  onToggleEnabled?: (nextEnabled: boolean) => void;
  /** Base preview URL (default `'/api/workbench/sfx/preview'`). */
  previewBaseUrl?: string;
  /** Compact density mode for tight modals (default false). */
  compact?: boolean;
  /** Optional explicit theme override; auto-detects `data-theme` when omitted. */
  theme?: ThemeMode;
  className?: string;
}

export const DEFAULT_COMIC_SFX_CATALOG: ComicSfxCueItem[] = [
  { id: 'explosion_boom', name: '轰隆爆炸', trigger_hint: '轰——', duration_sec: 1.6 },
  { id: 'punch_impact', name: '重拳一击', trigger_hint: '砰 / 咚', duration_sec: 0.75 },
  { id: 'electric_crackle', name: '电流火花', trigger_hint: '滋啦', duration_sec: 1.1 },
  { id: 'whoosh_speed', name: '疾风破空', trigger_hint: '呼——', duration_sec: 0.65 },
  { id: 'mech_click', name: '机械咔哒', trigger_hint: '咔哒', duration_sec: 0.45 },
  { id: 'rain_patter', name: '夜雨淅沥', trigger_hint: '哗啦', duration_sec: 2.4 },
  { id: 'wind_cliff', name: '风声氛围', trigger_hint: '晚风', duration_sec: 2.2 },
  { id: 'dramatic_hit', name: '登场震撼', trigger_hint: '高光', duration_sec: 1.2 },
];

const SFX_WAVE_STYLE_ID = 'spatial2100-sfx-wave-keyframes';

function ensureSfxWaveKeyframes(): void {
  if (typeof document === 'undefined') return;
  if (document.getElementById(SFX_WAVE_STYLE_ID)) return;
  const style = document.createElement('style');
  style.id = SFX_WAVE_STYLE_ID;
  style.textContent = `
    @keyframes s2100SfxPulse {
      0%, 100% { transform: scaleY(0.28); opacity: 0.6; }
      50% { transform: scaleY(1); opacity: 1; }
    }
    .s2100-sfx-bar {
      transform-origin: center bottom;
      animation: s2100SfxPulse 0.52s ease-in-out infinite;
    }
    @media (prefers-reduced-motion: reduce) {
      .s2100-sfx-bar {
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

function resolveSfxUrl(cue: ComicSfxCueItem, previewBaseUrl: string): string {
  if (cue.preview_url) {
    if (
      cue.preview_url.startsWith('http://') ||
      cue.preview_url.startsWith('https://') ||
      cue.preview_url.startsWith('/')
    ) {
      return cue.preview_url;
    }
    const base = previewBaseUrl.replace(/\/+$/, '');
    return `${base}/${cue.preview_url.replace(/^\/+/, '')}`;
  }
  const base = previewBaseUrl.replace(/\/+$/, '');
  return `${base}/${encodeURIComponent(cue.id)}`;
}

function accentForCue(id: string): { hex: string; rgb: string } {
  switch (id) {
    case 'explosion_boom':
      return { hex: '#f97316', rgb: '249, 115, 22' };
    case 'punch_impact':
      return { hex: '#f43f5e', rgb: '244, 63, 94' };
    case 'electric_crackle':
      return { hex: '#22d3ee', rgb: '34, 211, 238' };
    case 'whoosh_speed':
      return { hex: '#38bdf8', rgb: '56, 189, 248' };
    case 'mech_click':
      return { hex: '#a78bfa', rgb: '167, 139, 250' };
    case 'rain_patter':
      return { hex: '#0ea5e9', rgb: '14, 165, 233' };
    case 'wind_cliff':
      return { hex: '#10b981', rgb: '16, 185, 129' };
    case 'dramatic_hit':
    default:
      return { hex: '#f59e0b', rgb: '245, 158, 11' };
  }
}

function iconForCue(id: string): React.ReactNode {
  switch (id) {
    case 'explosion_boom':
    case 'punch_impact':
      return <Flame className="w-3 h-3 shrink-0" />;
    case 'electric_crackle':
      return <Zap className="w-3 h-3 shrink-0" />;
    case 'whoosh_speed':
    case 'wind_cliff':
      return <Wind className="w-3 h-3 shrink-0" />;
    case 'mech_click':
      return <Cog className="w-3 h-3 shrink-0" />;
    case 'rain_patter':
      return <CloudRain className="w-3 h-3 shrink-0" />;
    case 'dramatic_hit':
    default:
      return <Sparkles className="w-3 h-3 shrink-0" />;
  }
}

const MINI_WAVE_BARS = [0.45, 0.95, 0.65, 1.0, 0.55];

/**
 * SfxSoundboardCard — Year-2100 Interactive Comic SFX Audition Bar.
 *
 * Consumes `GET /api/workbench/sfx/catalog` & `/api/workbench/sfx/preview/{id}` (8 procedural
 * comic sound effects: explosion, punch, electric crackle, speed whoosh, mechanical click,
 * rain, cliff wind, dramatic hit) with animated mini pulse waveforms and 1-click export toggle.
 */
export const SfxSoundboardCard: React.FC<SfxSoundboardCardProps> = ({
  cues,
  enabled = true,
  onToggleEnabled,
  previewBaseUrl = '/api/workbench/sfx/preview',
  compact = false,
  theme,
  className = '',
}) => {
  const catalog = useMemo(
    () => (cues && cues.length > 0 ? cues : DEFAULT_COMIC_SFX_CATALOG),
    [cues],
  );

  const [resolvedTheme, setResolvedTheme] = useState<ThemeMode>(() => detectTheme(theme));
  const [playingId, setPlayingId] = useState<string | null>(null);
  const [loadingId, setLoadingId] = useState<string | null>(null);
  const [hint, setHint] = useState<string | null>(null);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    ensureSfxWaveKeyframes();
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

  const stopAudio = useCallback(() => {
    const audio = audioRef.current;
    if (audio) {
      audio.pause();
      try {
        audio.currentTime = 0;
      } catch {
        // Ignore unloaded stream seek errors
      }
    }
    setPlayingId(null);
    setLoadingId(null);
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      const audio = audioRef.current;
      if (audio) {
        audio.pause();
        audio.removeAttribute('src');
      }
      audioRef.current = null;
    };
  }, []);

  const auditionCue = async (cue: ComicSfxCueItem) => {
    if (playingId === cue.id) {
      playGlassTick(0.86);
      stopAudio();
      return;
    }

    setHint(null);
    setLoadingId(cue.id);
    setPlayingId(null);

    if (typeof window === 'undefined') return;

    if (!audioRef.current) {
      const el = new Audio();
      el.crossOrigin = 'anonymous';
      el.preload = 'none';
      el.volume = 0.72;
      el.addEventListener('ended', () => {
        if (!mountedRef.current) return;
        setPlayingId(null);
        setLoadingId(null);
      });
      el.addEventListener('error', () => {
        if (!mountedRef.current) return;
        setPlayingId(null);
        setLoadingId(null);
        setHint('音效试听流暂未就绪');
      });
      audioRef.current = el;
    }

    const audio = audioRef.current;
    const url = resolveSfxUrl(cue, previewBaseUrl);

    try {
      audio.pause();
      audio.src = url;
      await audio.play();
      if (!mountedRef.current) return;
      setLoadingId(null);
      setPlayingId(cue.id);
    } catch {
      if (!mountedRef.current) return;
      setLoadingId(null);
      setPlayingId(null);
      setHint('音效试听流暂未就绪');
    }
  };

  const isLight = resolvedTheme === 'light';

  return (
    <div
      data-testid="sfx-soundboard-card"
      data-enabled={enabled ? '1' : '0'}
      className={`rounded-2xl border backdrop-blur-xl transition-colors ${
        compact ? 'p-2.5 space-y-2' : 'p-3 space-y-2.5'
      } ${className}`}
      style={{
        backgroundColor: isLight ? 'rgba(255, 255, 255, 0.84)' : 'rgba(15, 20, 34, 0.82)',
        borderColor: isLight ? 'rgba(15, 23, 42, 0.10)' : 'rgba(255, 255, 255, 0.11)',
        boxShadow: isLight
          ? '0 10px 26px rgba(15, 23, 42, 0.08), inset 0 1px 0 rgba(255, 255, 255, 0.96)'
          : '0 14px 34px rgba(0, 0, 0, 0.36), inset 0 1px 0 rgba(255, 255, 255, 0.10)',
      }}
    >
      {/* Header Row: Title + Auto-Trigger Info + Enable/Disable Toggle */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 min-w-0">
          {enabled ? (
            <Volume2 className="w-3.5 h-3.5 studio-amber-text shrink-0" />
          ) : (
            <VolumeX className="w-3.5 h-3.5 text-studio-muted shrink-0" />
          )}
          <span className="text-xs font-semibold text-studio-text truncate">
            漫画拟声音效 (SFX)
          </span>
          <span className="px-1.5 py-0.5 rounded-full studio-badge-neutral text-[9.5px] font-mono tabular-nums shrink-0">
            {catalog.length} 种内置
          </span>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {hint && <span className="text-[9.5px] text-studio-muted">{hint}</span>}
          {onToggleEnabled && (
            <button
              type="button"
              role="switch"
              aria-checked={enabled}
              data-testid="sfx-enable-toggle"
              onClick={() => {
                playGlassTick(enabled ? 0.88 : 1.12);
                if (enabled) stopAudio();
                onToggleEnabled(!enabled);
              }}
              className={`h-6 px-2.5 rounded-full border text-[10.5px] font-semibold transition active:scale-[0.97] ${
                enabled
                  ? 'studio-badge-emerald'
                  : 'bg-studio-surface border-studio-border text-studio-muted'
              }`}
            >
              {enabled ? '已启用卡点音效' : '已关闭音效'}
            </button>
          )}
        </div>
      </div>

      {/* 8-Cue Interactive Frosted Audition Soundboard */}
      <div
        className={`grid grid-cols-2 sm:grid-cols-4 gap-1.5 transition-opacity duration-200 ${
          enabled ? 'opacity-100' : 'opacity-55'
        }`}
      >
        {catalog.map((cue) => {
          const isPlaying = playingId === cue.id;
          const isLoading = loadingId === cue.id;
          const acc = accentForCue(cue.id);

          return (
            <button
              key={cue.id}
              type="button"
              data-testid={`sfx-cue-btn-${cue.id}`}
              data-playing={isPlaying ? '1' : '0'}
              onClick={() => void auditionCue(cue)}
              title={`${cue.name}${cue.trigger_hint ? ` · 匹配拟声词：${cue.trigger_hint}` : ''}（点击试听）`}
              className="relative h-8 px-2 rounded-xl border flex items-center justify-between gap-1.5 text-left transition-all duration-150 active:scale-[0.97] overflow-hidden"
              style={{
                backgroundColor: isPlaying
                  ? `rgba(${acc.rgb}, ${isLight ? 0.16 : 0.24})`
                  : isLight
                    ? 'rgba(241, 245, 249, 0.85)'
                    : 'rgba(23, 29, 45, 0.72)',
                borderColor: isPlaying
                  ? `rgba(${acc.rgb}, ${isLight ? 0.58 : 0.72})`
                  : isLight
                    ? 'rgba(15, 23, 42, 0.09)'
                    : 'rgba(255, 255, 255, 0.10)',
                boxShadow: isPlaying
                  ? `0 0 14px rgba(${acc.rgb}, ${isLight ? 0.2 : 0.34}), inset 0 1px 0 rgba(255,255,255,${
                      isLight ? 0.85 : 0.2
                    })`
                  : 'none',
              }}
            >
              <div className="flex items-center gap-1.5 min-w-0">
                <span style={{ color: acc.hex }} className="shrink-0">
                  {isLoading ? (
                    <Loader2 className="w-3 h-3 animate-spin" />
                  ) : (
                    iconForCue(cue.id)
                  )}
                </span>
                <span className="text-[10.5px] font-semibold text-studio-text truncate">
                  {cue.name}
                </span>
              </div>

              {isPlaying ? (
                <span aria-hidden="true" className="flex items-end gap-[1.5px] h-3 shrink-0">
                  {MINI_WAVE_BARS.map((ratio, idx) => (
                    <span
                      key={idx}
                      className="s2100-sfx-bar w-[2px] rounded-full"
                      style={{
                        height: `${Math.max(4, Math.round(ratio * 11))}px`,
                        backgroundColor: acc.hex,
                        animationDelay: `${(idx * 0.08).toFixed(2)}s`,
                      }}
                    />
                  ))}
                </span>
              ) : cue.trigger_hint ? (
                <span className="text-[9px] font-mono text-studio-muted shrink-0 truncate max-w-[36px]">
                  {cue.trigger_hint}
                </span>
              ) : null}
            </button>
          );
        })}
      </div>
    </div>
  );
};
