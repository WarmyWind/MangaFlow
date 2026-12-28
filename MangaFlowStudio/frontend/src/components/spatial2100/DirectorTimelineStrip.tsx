import React, { useEffect, useMemo, useState } from 'react';
import {
  Cloud,
  CloudRain,
  Flame,
  Layers,
  Maximize2,
  Radio,
  Snowflake,
  Sparkles,
  Sun,
  Wind,
  Zap,
} from 'lucide-react';
import type { LivingPanelEntry, LivingPanelPresetId, ThemeMode } from '../../types/studio';
import { playGlassTick, playLivingChime } from './TactileSoundEngine';

export interface DirectorTimelinePanelItem {
  id?: string;
  panel_id?: string;
  index_in_page?: number;
  role?: string;
  rect?: [number, number, number, number];
  image_url?: string;
  status?: string;
  duration_ms?: number;
  beat_summary?: string;
}

export interface DirectorTimelineStripProps {
  /** Panels on the current page (compatible with `ScenePanel[]` or `ProjectPageInfo['panels']`). */
  panels: DirectorTimelinePanelItem[];
  /** Map of `panel_id -> LivingPanelEntry` from `studioApi.listLivingPanels`. */
  livingMap?: Record<string, LivingPanelEntry | undefined>;
  /** Currently selected panel ID (highlights the active beat block & playhead caret). */
  selectedPanelId?: string | null;
  /** Called when the user clicks a beat block to jump to / select a panel. */
  onSelectPanel: (panelId: string) => void;
  /** Called when the user clicks the quick living-FX toggle button on a beat block. */
  onToggleLiving?: (
    panelId: string,
    nextActive: boolean,
    suggestedPreset: LivingPanelPresetId,
  ) => void;
  /** Optional real normalized 0..1 audio amplitude peaks per panel from `/pages/{page}/waveform`. */
  waveformMap?: Record<string, number[] | undefined>;
  /** Optional current page number for telemetry label. */
  pageNumber?: number;
  /** Compact density mode for tight vertical spaces (default false). */
  compact?: boolean;
  /** Optional explicit theme override; auto-detects `data-theme` when omitted. */
  theme?: ThemeMode;
  className?: string;
}

export interface LivingPresetVisualMeta {
  id: string;
  label: string;
  accentHex: string;
  glowRgb: string;
  darkText: string;
  lightText: string;
  pulseDurationSec: number;
}

export const LIVING_PRESET_PALETTES: Record<string, LivingPresetVisualMeta> = {
  // Milestone 8 True 2.5D Spatial Archetypes
  parallax_dolly: {
    id: 'parallax_dolly',
    label: '2.5D 景深推镜',
    accentHex: '#6366f1',
    glowRgb: '99, 102, 241',
    darkText: '#a5b4fc',
    lightText: '#3730a3',
    pulseDurationSec: 2.4,
  },
  frame_break_pop: {
    id: 'frame_break_pop',
    label: '破格而出',
    accentHex: '#f59e0b',
    glowRgb: '245, 158, 11',
    darkText: '#fcd34d',
    lightText: '#92400e',
    pulseDurationSec: 1.9,
  },
  energy_pulse_mask: {
    id: 'energy_pulse_mask',
    label: '局部能量流光',
    accentHex: '#22d3ee',
    glowRgb: '34, 211, 238',
    darkText: '#67e8f9',
    lightText: '#155e75',
    pulseDurationSec: 2.2,
  },
  atmosphere_depth: {
    id: 'atmosphere_depth',
    label: '景深氛围穿插',
    accentHex: '#0ea5e9',
    glowRgb: '14, 165, 233',
    darkText: '#7dd3fc',
    lightText: '#075985',
    pulseDurationSec: 2.0,
  },
  kinetic_impact: {
    id: 'kinetic_impact',
    label: '一击震撼演出',
    accentHex: '#f43f5e',
    glowRgb: '244, 63, 94',
    darkText: '#fda4af',
    lightText: '#9f1239',
    pulseDurationSec: 0.9,
  },
  gflow_ai_living: {
    id: 'gflow_ai_living',
    label: '云端 AI 活画格',
    accentHex: '#10b981',
    glowRgb: '16, 185, 129',
    darkText: '#6ee7b7',
    lightText: '#065f46',
    pulseDurationSec: 2.0,
  },
  // Legacy preset keys preserved for seamless backward compatibility
  sunset_shimmer: {
    id: 'sunset_shimmer',
    label: '暮光景深氛围',
    accentHex: '#f59e0b',
    glowRgb: '245, 158, 11',
    darkText: '#fcd34d',
    lightText: '#92400e',
    pulseDurationSec: 2.1,
  },
  rain_drift: {
    id: 'rain_drift',
    label: '细雨景深氛围',
    accentHex: '#0ea5e9',
    glowRgb: '14, 165, 233',
    darkText: '#7dd3fc',
    lightText: '#075985',
    pulseDurationSec: 1.45,
  },
  neon_flicker: {
    id: 'neon_flicker',
    label: '局部能量流光',
    accentHex: '#22d3ee',
    glowRgb: '34, 211, 238',
    darkText: '#67e8f9',
    lightText: '#155e75',
    pulseDurationSec: 1.8,
  },
  speed_pulse: {
    id: 'speed_pulse',
    label: '一击震撼演出',
    accentHex: '#f43f5e',
    glowRgb: '244, 63, 94',
    darkText: '#fda4af',
    lightText: '#9f1239',
    pulseDurationSec: 0.9,
  },
  breathe: {
    id: 'breathe',
    label: '2.5D 景深推镜',
    accentHex: '#6366f1',
    glowRgb: '99, 102, 241',
    darkText: '#a5b4fc',
    lightText: '#3730a3',
    pulseDurationSec: 2.6,
  },
  sakura_snow: {
    id: 'sakura_snow',
    label: '落樱景深氛围',
    accentHex: '#ec4899',
    glowRgb: '236, 72, 153',
    darkText: '#f9a8d4',
    lightText: '#9d174d',
    pulseDurationSec: 2.2,
  },
};

const TIMELINE_STYLE_ID = 'spatial2100-timeline-keyframes';

function ensureTimelineKeyframes(): void {
  if (typeof document === 'undefined') return;
  if (document.getElementById(TIMELINE_STYLE_ID)) return;
  const style = document.createElement('style');
  style.id = TIMELINE_STYLE_ID;
  style.textContent = `
    @keyframes s2100WaveBar {
      0%, 100% { transform: scaleY(0.28); opacity: 0.62; }
      50% { transform: scaleY(1); opacity: 1; }
    }
    @keyframes s2100RailScan {
      0% { transform: translateX(-100%); opacity: 0; }
      25% { opacity: 0.65; }
      75% { opacity: 0.65; }
      100% { transform: translateX(220%); opacity: 0; }
    }
    .s2100-wave-bar {
      transform-origin: center bottom;
      animation-name: s2100WaveBar;
      animation-timing-function: ease-in-out;
      animation-iteration-count: infinite;
    }
    .s2100-rail-scan {
      animation: s2100RailScan 3.4s cubic-bezier(0.4, 0, 0.2, 1) infinite;
    }
    @media (prefers-reduced-motion: reduce) {
      .s2100-wave-bar,
      .s2100-rail-scan {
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

function getPanelId(panel: DirectorTimelinePanelItem, fallbackIndex: number): string {
  return panel.id || panel.panel_id || `panel_${fallbackIndex + 1}`;
}

function inferSuggestedPreset(panel: DirectorTimelinePanelItem): LivingPanelPresetId {
  const hint = `${panel.role || ''} ${panel.beat_summary || ''}`.toLowerCase();
  if (/action|impact|fight|blast|clash|battle|punch|speed|燃|爆|冲|击|打/.test(hint)) {
    return 'speed_pulse';
  }
  if (/rain|storm|night|tears|雨|夜|泪/.test(hint)) {
    return 'rain_drift';
  }
  if (/cyber|neon|holo|city|screen|tv|霓虹|全息|赛博/.test(hint)) {
    return 'neon_flicker';
  }
  if (/sakura|petal|snow|flower|dream|樱|雪|花/.test(hint)) {
    return 'sakura_snow';
  }
  if (/hero|splash|establish|sunset|warm|horizon|夕阳|暮光|全景|主格/.test(hint)) {
    return 'sunset_shimmer';
  }
  return 'breathe';
}

function estimateBeatDurationSec(panel: DirectorTimelinePanelItem): number {
  if (typeof panel.duration_ms === 'number' && panel.duration_ms > 0) {
    return Math.max(1.2, Math.min(8.0, panel.duration_ms / 1000));
  }
  const role = (panel.role || '').toLowerCase();
  let base = 2.6;
  if (/splash|full/.test(role)) base = 4.6;
  else if (/hero|climax|reveal|key/.test(role)) base = 3.8;
  else if (/establish|wide/.test(role)) base = 3.3;
  else if (/reaction|cut|beat/.test(role)) base = 2.1;

  if (panel.rect && panel.rect.length === 4) {
    const area = Math.abs(panel.rect[2] * panel.rect[3]);
    // Normalize relative to a typical 1600x2200 manga page (~3.5M px²) or normalized 0..1 rect
    const normArea = area > 2 ? Math.min(1, area / 3_200_000) : Math.min(1, area);
    base = Math.max(1.8, Math.min(5.2, base * 0.6 + (1.6 + normArea * 3.4) * 0.4));
  }
  return Number(base.toFixed(1));
}

function renderPresetIcon(presetId: string): React.ReactNode {
  switch (presetId) {
    case 'parallax_dolly':
      return <Layers className="w-3 h-3 shrink-0" />;
    case 'frame_break_pop':
      return <Maximize2 className="w-3 h-3 shrink-0" />;
    case 'energy_pulse_mask':
    case 'neon_flicker':
      return <Zap className="w-3 h-3 shrink-0" />;
    case 'atmosphere_depth':
    case 'rain_drift':
      return <CloudRain className="w-3 h-3 shrink-0" />;
    case 'sunset_shimmer':
      return <Sun className="w-3 h-3 shrink-0" />;
    case 'kinetic_impact':
    case 'speed_pulse':
      return <Flame className="w-3 h-3 shrink-0" />;
    case 'sakura_snow':
      return <Snowflake className="w-3 h-3 shrink-0" />;
    case 'gflow_ai_living':
    case 'gflow_video':
      return <Cloud className="w-3 h-3 shrink-0" />;
    case 'breathe':
    default:
      return <Wind className="w-3 h-3 shrink-0" />;
  }
}

const ROLE_SHORT_ZH: Record<string, string> = {
  establishing: '远景',
  wide: '广角',
  scenery: '空镜',
  medium: '中景',
  closeup: '特写',
  close_up: '特写',
  impact: '高潮',
  action: '动作',
  full: '全身',
  full_body: '全身',
  insert: '细节',
  reaction: '反应',
  splash: '跨页',
  cover: '封面',
  transition: '过渡',
  dialogue: '对话',
};

function inferPanelShotLabelZh(panel: DirectorTimelinePanelItem, idx: number, total: number): string {
  const roleKey = (panel.role || '').trim().toLowerCase();
  if (roleKey && roleKey !== 'medium' && ROLE_SHORT_ZH[roleKey]) {
    return ROLE_SHORT_ZH[roleKey];
  }
  const summary = (panel.beat_summary || '').toLowerCase();
  if (/wide|panorama|establishing|horizon|远景|全景|建立|空镜/.test(summary)) return '远景';
  if (/close[\s-]?up|portrait|eyes|特写|近景/.test(summary)) return '特写';
  if (/impact|climax|explosion|burst|高潮|冲击|爆发/.test(summary)) return '高潮';
  if (panel.rect && panel.rect.length === 4 && panel.rect[2] > 0 && panel.rect[3] > 0) {
    const ar = Math.abs(panel.rect[2]) / Math.max(1, Math.abs(panel.rect[3]));
    if (ar >= 1.75) return idx === 0 ? '远景' : '宽幅';
    if (ar <= 0.62) return '竖镜';
    if (idx === total - 1 && total >= 3 && ar >= 1.15) return '主格';
  }
  return ROLE_SHORT_ZH[roleKey] || '中景';
}

const WAVE_BAR_HEIGHTS = [0.46, 0.92, 0.68, 1.0, 0.56];

/**
 * DirectorTimelineStrip — Year-2100 Living-Panel Beat & Rhythm Micro-Timeline.
 *
 * Sleek horizontal frosted-glass telemetry rail visualizing every panel on the current page
 * as an illuminated proportional beat block with live preset-tuned pulse waveforms on active
 * Living Panels, 1-click panel jump, and instant Living-FX toggle.
 */
export const DirectorTimelineStrip: React.FC<DirectorTimelineStripProps> = ({
  panels,
  livingMap = {},
  selectedPanelId,
  onSelectPanel,
  onToggleLiving,
  waveformMap,
  pageNumber,
  compact = false,
  theme,
  className = '',
}) => {
  const [resolvedTheme, setResolvedTheme] = useState<ThemeMode>(() => detectTheme(theme));

  useEffect(() => {
    ensureTimelineKeyframes();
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

  const beatItems = useMemo(() => {
    return panels.map((panel, idx) => {
      const id = getPanelId(panel, idx);
      const entry = livingMap[id];
      const mode = entry?.mode || 'static';
      const isLiving = mode !== 'static';
      const suggestedPreset = inferSuggestedPreset(panel);
      const presetKey: string =
        entry?.preset && entry.preset in LIVING_PRESET_PALETTES
          ? entry.preset
          : suggestedPreset;
      const durationSec = estimateBeatDurationSec(panel);
      const intensity =
        typeof entry?.intensity === 'number' ? Math.max(0.2, Math.min(1, entry.intensity)) : 0.6;

      return {
        id,
        panel,
        order: typeof panel.index_in_page === 'number' ? panel.index_in_page + 1 : idx + 1,
        role: panel.role || '',
        beatSummary: panel.beat_summary || '',
        entry,
        mode,
        isLiving,
        presetKey,
        suggestedPreset,
        durationSec,
        intensity,
      };
    });
  }, [panels, livingMap]);

  const stats = useMemo(() => {
    const livingCount = beatItems.filter((b) => b.isLiving).length;
    const totalSec = beatItems.reduce((acc, b) => acc + b.durationSec, 0);
    return { livingCount, totalSec };
  }, [beatItems]);

  if (!panels || panels.length === 0) {
    return null;
  }

  const isLight = resolvedTheme === 'light';

  return (
    <div
      data-testid="director-timeline-strip"
      className={`relative rounded-2xl border backdrop-blur-xl select-none transition-colors ${
        compact ? 'px-2.5 py-1.5' : 'px-3 py-2'
      } ${className}`}
      style={{
        backgroundColor: isLight ? 'rgba(255, 255, 255, 0.86)' : 'rgba(13, 17, 29, 0.84)',
        borderColor: isLight ? 'rgba(15, 23, 42, 0.11)' : 'rgba(255, 255, 255, 0.11)',
        boxShadow: isLight
          ? '0 10px 28px rgba(15, 23, 42, 0.09), inset 0 1px 0 rgba(255, 255, 255, 0.96)'
          : '0 14px 36px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.11)',
      }}
    >
      <div className="flex items-center gap-2.5 min-w-0">
        {/* Left Director Telemetry Readout */}
        <div className="flex items-center gap-2 shrink-0 pr-2 border-r border-studio-border">
          <div
            className="w-7 h-7 rounded-xl flex items-center justify-center relative"
            style={{
              backgroundColor:
                stats.livingCount > 0
                  ? isLight
                    ? 'rgba(79, 70, 229, 0.12)'
                    : 'rgba(99, 102, 241, 0.20)'
                  : isLight
                    ? 'rgba(15, 23, 42, 0.05)'
                    : 'rgba(255, 255, 255, 0.06)',
              border: `1px solid ${
                stats.livingCount > 0
                  ? isLight
                    ? 'rgba(79, 70, 229, 0.34)'
                    : 'rgba(129, 140, 248, 0.44)'
                  : isLight
                    ? 'rgba(15, 23, 42, 0.09)'
                    : 'rgba(255, 255, 255, 0.09)'
              }`,
            }}
          >
            <Radio
              className={`w-3.5 h-3.5 ${
                stats.livingCount > 0 ? 'studio-accent-text' : 'text-studio-muted'
              }`}
            />
            {stats.livingCount > 0 && (
              <span
                aria-hidden="true"
                className="absolute -top-0.5 -right-0.5 w-2 h-2 rounded-full bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.9)]"
              />
            )}
          </div>

          <div className="leading-tight">
            <div className="flex items-center gap-1.5">
              <span className="text-[10.5px] font-bold tracking-wide text-studio-text">
                {typeof pageNumber === 'number' ? `P${pageNumber} 节奏轨` : '导演节奏轨'}
              </span>
              <span
                className={`px-1.5 py-0.5 rounded-full text-[9px] font-mono font-semibold tabular-nums ${
                  stats.livingCount > 0 ? 'studio-badge-indigo' : 'studio-badge-neutral'
                }`}
              >
                {stats.livingCount}/{beatItems.length}
              </span>
            </div>
            <div className="text-[9.5px] font-mono text-studio-muted tabular-nums mt-0.5">
              约 {stats.totalSec.toFixed(1)}s · {beatItems.length} 格
            </div>
          </div>
        </div>

        {/* Proportional Beat Track */}
        <div className="flex-1 flex items-stretch gap-1.5 min-w-0 overflow-x-auto studio-scroll py-0.5">
          {beatItems.map((item, idx) => {
            const isSelected = selectedPanelId === item.id;
            const isGflow = item.mode === 'gflow_video';
            const palette =
              LIVING_PRESET_PALETTES[item.presetKey] || LIVING_PRESET_PALETTES.parallax_dolly;

            const glowRgb = isGflow ? '52, 211, 153' : palette.glowRgb;
            const accentHex = isGflow ? '#10b981' : palette.accentHex;
            const labelText = isGflow
              ? 'AI 动态格'
              : item.isLiving
                ? palette.label
                : inferPanelShotLabelZh(item.panel, idx, beatItems.length);
            const activeTextColor = isGflow
              ? isLight
                ? '#065f46'
                : '#6ee7b7'
              : isLight
                ? palette.lightText
                : palette.darkText;

            const blockBg = item.isLiving
              ? isLight
                ? `linear-gradient(135deg, rgba(${glowRgb}, 0.16) 0%, rgba(${glowRgb}, 0.06) 100%)`
                : `linear-gradient(135deg, rgba(${glowRgb}, 0.24) 0%, rgba(${glowRgb}, 0.09) 100%)`
              : isSelected
                ? isLight
                  ? 'rgba(79, 70, 229, 0.09)'
                  : 'rgba(99, 102, 241, 0.16)'
                : isLight
                  ? 'rgba(241, 245, 249, 0.85)'
                  : 'rgba(23, 29, 45, 0.72)';

            const blockBorder = isSelected
              ? isLight
                ? 'rgba(79, 70, 229, 0.65)'
                : 'rgba(129, 140, 248, 0.78)'
              : item.isLiving
                ? `rgba(${glowRgb}, ${isLight ? 0.44 : 0.48})`
                : isLight
                  ? 'rgba(15, 23, 42, 0.10)'
                  : 'rgba(255, 255, 255, 0.09)';

            return (
              <div
                key={item.id}
                role="button"
                tabIndex={0}
                data-testid={`director-beat-${item.id}`}
                data-selected={isSelected ? '1' : '0'}
                data-living={item.isLiving ? '1' : '0'}
                title={`${item.id} · ${labelText} · ${item.durationSec.toFixed(1)}s${
                  item.isLiving ? ` (${Math.round(item.intensity * 100)}%)` : ''
                }`}
                onClick={() => {
                  playGlassTick(0.95 + Math.min(idx, 8) * 0.045);
                  onSelectPanel(item.id);
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    playGlassTick(0.95 + Math.min(idx, 8) * 0.045);
                    onSelectPanel(item.id);
                  }
                }}
                className={`group relative rounded-xl border cursor-pointer overflow-hidden transition-all duration-200 outline-none focus-visible:ring-2 focus-visible:ring-indigo-400/80 ${
                  compact ? 'px-1.5 py-1 min-w-[60px] flex-1 max-w-[112px]' : 'px-2.5 py-1.5 min-w-[82px]'
                }`}
                style={{
                  flex: `${item.durationSec} 1 0%`,
                  background: blockBg,
                  borderColor: blockBorder,
                  boxShadow: isSelected
                    ? `0 0 0 1px ${isLight ? 'rgba(79,70,229,0.28)' : 'rgba(129,140,248,0.34)'}, 0 6px 16px rgba(${glowRgb}, ${
                        item.isLiving ? 0.22 : 0.12
                      })`
                    : item.isLiving
                      ? `inset 0 1px 0 rgba(255,255,255,${isLight ? 0.65 : 0.18})`
                      : 'none',
                }}
              >
                {/* Selected Playhead Top Indicator */}
                {isSelected && (
                  <div
                    aria-hidden="true"
                    className="pointer-events-none absolute top-0 inset-x-3 h-[2px] rounded-full"
                    style={{
                      backgroundColor: item.isLiving ? accentHex : 'var(--accent)',
                      boxShadow: `0 0 10px ${item.isLiving ? accentHex : 'var(--accent)'}`,
                    }}
                  />
                )}

                {/* Luminous Sweeping Scan Sheen on Active Living Beat */}
                {item.isLiving && (
                  <div
                    aria-hidden="true"
                    className="s2100-rail-scan pointer-events-none absolute inset-y-0 left-0 w-1/2"
                    style={{
                      background: `linear-gradient(90deg, transparent, rgba(${glowRgb}, ${
                        isLight ? 0.22 : 0.26
                      }), transparent)`,
                    }}
                  />
                )}

                {/* Top Row: Beat ID + Animated Waveform + Quick Toggle */}
                <div className="relative z-10 flex items-center justify-between gap-1.5">
                  <div className="flex items-center gap-1 min-w-0">
                    <span
                      className="text-[10px] font-mono font-bold tabular-nums shrink-0"
                      style={{
                        color: item.isLiving ? activeTextColor : 'var(--text-primary)',
                      }}
                    >
                      #{item.order}
                    </span>
                    <span className="text-[9.5px] font-mono text-studio-muted tabular-nums shrink-0">
                      {item.durationSec.toFixed(1)}s
                    </span>
                  </div>

                  <div className="flex items-center gap-1 shrink-0">
                    {/* Animated Pulse Waveform on Active Living Panels (uses real TTS peaks when waveformMap is provided) */}
                    {item.isLiving && (
                      <div
                        aria-hidden="true"
                        className="flex items-end gap-[2px] h-3 px-0.5"
                      >
                        {(() => {
                          const rawPeaks = waveformMap?.[item.id];
                          const bars =
                            rawPeaks && rawPeaks.length >= 5
                              ? Array.from({ length: 5 }, (_, bi) => {
                                  const srcIdx = Math.min(
                                    rawPeaks.length - 1,
                                    Math.floor((bi / 5) * rawPeaks.length),
                                  );
                                  const v = rawPeaks[srcIdx];
                                  return Number.isFinite(v) ? Math.max(0.22, Math.min(1, v)) : WAVE_BAR_HEIGHTS[bi];
                                })
                              : WAVE_BAR_HEIGHTS;
                          return bars.map((ratio, barIdx) => {
                            const barH = Math.max(
                              3,
                              Math.round((4 + ratio * 8) * (0.55 + item.intensity * 0.45)),
                            );
                            return (
                              <span
                                key={barIdx}
                                className="s2100-wave-bar w-[2px] rounded-full"
                                style={{
                                  height: `${barH}px`,
                                  backgroundColor: accentHex,
                                  animationDuration: `${(
                                    palette.pulseDurationSec *
                                    (0.85 + (barIdx % 3) * 0.14)
                                  ).toFixed(2)}s`,
                                  animationDelay: `${(barIdx * 0.11).toFixed(2)}s`,
                                }}
                              />
                            );
                          });
                        })()}
                      </div>
                    )}

                    {/* Quick 1-Click Living FX Toggle Button */}
                    {onToggleLiving && (
                      <button
                        type="button"
                        data-testid={`director-beat-toggle-${item.id}`}
                        aria-label={
                          item.isLiving
                            ? `关闭分格 ${item.id} 动态效果`
                            : `开启分格 ${item.id} 动态效果`
                        }
                        title={
                          item.isLiving
                            ? '点击关闭此格动态效果'
                            : `一键启用「${LIVING_PRESET_PALETTES[item.suggestedPreset].label}」`
                        }
                        onClick={(e) => {
                          e.stopPropagation();
                          if (!item.isLiving) {
                            playLivingChime();
                          } else {
                            playGlassTick(0.82);
                          }
                          onToggleLiving(item.id, !item.isLiving, item.suggestedPreset);
                        }}
                        className="w-5 h-5 rounded-md flex items-center justify-center transition-all active:scale-90"
                        style={{
                          backgroundColor: item.isLiving
                            ? `rgba(${glowRgb}, ${isLight ? 0.22 : 0.28})`
                            : isLight
                              ? 'rgba(15, 23, 42, 0.06)'
                              : 'rgba(255, 255, 255, 0.07)',
                          color: item.isLiving ? activeTextColor : 'var(--text-muted)',
                        }}
                      >
                        {item.isLiving ? (
                          renderPresetIcon(isGflow ? 'gflow_video' : item.presetKey)
                        ) : (
                          <Sparkles className="w-2.5 h-2.5" />
                        )}
                      </button>
                    )}
                  </div>
                </div>

                {/* Bottom Row: Preset Label / Role & Proportional Energy Hairline */}
                <div className="relative z-10 flex items-center justify-between gap-1 mt-1">
                  <span
                    className="text-[10px] font-medium truncate"
                    style={{
                      color: item.isLiving ? activeTextColor : 'var(--text-secondary)',
                    }}
                  >
                    {labelText}
                  </span>
                  <span className="text-[9px] font-mono text-studio-muted truncate max-w-[46px] opacity-80">
                    {item.id}
                  </span>
                </div>

                {/* Bottom Proportional Intensity Bar */}
                <div
                  aria-hidden="true"
                  className="pointer-events-none absolute bottom-0 inset-x-0 h-[2.5px]"
                  style={{
                    backgroundColor: isLight
                      ? 'rgba(15, 23, 42, 0.06)'
                      : 'rgba(255, 255, 255, 0.06)',
                  }}
                >
                  <div
                    className="h-full transition-all duration-300"
                    style={{
                      width: item.isLiving ? `${Math.round(item.intensity * 100)}%` : isSelected ? '100%' : '26%',
                      backgroundColor: item.isLiving
                        ? accentHex
                        : isSelected
                          ? 'var(--accent)'
                          : isLight
                            ? 'rgba(100, 116, 139, 0.35)'
                            : 'rgba(148, 163, 184, 0.25)',
                    }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
